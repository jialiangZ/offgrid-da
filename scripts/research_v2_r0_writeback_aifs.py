#!/usr/bin/env python3
"""Research V2 · R0.2 — AIFS-venv worker: native xb(t) construction and the six +6 h continuations of ONE fixed 2020 cycle (plan §4).

    CUDA_VISIBLE_DEVICES=<uuid> ANEMOI_INFERENCE_NUM_CHUNKS=32 <aifs venv python> scripts/research_v2_r0_writeback_aifs.py --stage xb --cycle 20200105T00Z --out <cycle dir>
    CUDA_VISIBLE_DEVICES=<uuid> ANEMOI_INFERENCE_NUM_CHUNKS=32 <aifs venv python> scripts/research_v2_r0_writeback_aifs.py --stage restart --cycle 20200105T00Z --out <cycle dir> --state <state npz>

Stage ``xb``:  frames [t−12 h, t−6 h] through ``ResearchBinding("research_r0_native")`` (sha vs D4.2b) → 0.25°→N320 linear (earthkit-regrid, the
               production weight matrices) → AIFS-single-1.1 +6 h with the bf16 autocast patch → NATIVE xb(t) (all 90 prognostic variables on
               N320, saved) → downscaled (N320→0.25° linear, 7×7 box mean, stride 6) to 1.5° (saved).  Then the continuation state
               {90 vars: [real t−6 h N320, xb(t)]} + constants (date t−6 h) is serialised, and in THIS process: F0, Frep, Fzero (increment
               mapping chain, zero increment), Fsurf (t2m +0.5 K on 1.5°, others 0), Fupper (t@500 +0.5 K) → +6 h each → 1.5° outputs, with
               native invariants (bitwise identity, changed fields, constant conservation) recorded.
Stage ``restart``: NEW process: load the serialised state (sha checked) → +6 h → 1.5° output (Frestart).
No ERA5 at t or t+6 h is read; no observation; no forecast beyond +6 h; the old ``writeback_check.py`` is not run (its bilinear 1.5°→0.25°
step is reproduced verbatim here, as allowed by plan §4).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

sys.path.insert(0, str(C.AIFS_EXP))
import zstd_io  # noqa: E402

SURFACE = ["10u", "10v", "2t", "msl"]; LEVEL_VARS = ["z", "u", "v", "t", "q", "w"]; PRESSURES = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LATITUDE = np.linspace(90, -90, 121); LONGITUDE = np.arange(240) * 1.5
OUT_NAMES = SURFACE + [f"{b}_{lv}" for b in LEVEL_VARS for lv in PRESSURES]                       # 82 (project npz order)
CONSTANT_NAMES = ("lsm", "z", "slor", "sdor")
SURF_DELTA_CHANNEL = "2t"; UPPER_DELTA_CHANNEL = "t_500"; DELTA_K = 0.5


def sha_file(p: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sparse_sha(m) -> str:
    csr = m.tocsr(); h = hashlib.sha256()
    h.update(np.ascontiguousarray(csr.data).tobytes()); h.update(np.ascontiguousarray(csr.indices).tobytes()); h.update(np.ascontiguousarray(csr.indptr).tobytes()); h.update(str(csr.shape).encode())
    return h.hexdigest()


def box7_stride6(a):
    """Verbatim from run_aifs_background.py: 7×7 box mean on 0.25°, stride-6 sample → 121×240 (era5_240 area-average convention)."""
    p = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge"); o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    return (o / 49).astype(np.float32)


def bilinear_upsample_1p5_to_0p25(field):
    """[121,240] (lat desc, lon 0..360) → [721,1440] bilinear, periodic in longitude, edge-clamped in latitude — verbatim from
    experiments/aifs-background/writeback_check.py (the increment-mapping step; the old script itself is never run)."""
    import torch
    import torch.nn.functional as F
    t = torch.tensor(np.asarray(field, dtype=np.float32))[None, None]   # [1,1,121,240]
    t = torch.cat([t, t[..., :1]], dim=-1)                       # periodic longitude (wrap column appended)
    up = F.interpolate(t, size=(721, 1440), mode="bilinear", align_corners=True)[0, 0]
    return up.numpy().astype(np.float32)


def input_channel_names():
    surf = ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"]
    return surf + [f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in PRESSURES]


def save15(path: Path, grid: np.ndarray, pressure: np.ndarray):
    np.savez_compressed(path, surface=grid[:4].reshape(4, 1, 121, 240), level=grid[4:].reshape(6, 13, 121, 240), latitude=LATITUDE, longitude=LONGITUDE, pressure_hpa=pressure)


def ulp32(x: np.ndarray) -> np.ndarray:
    """float32 ULP at the magnitude of |x| (x float32)."""
    a = np.abs(np.asarray(x, dtype=np.float32)); a = np.where(a == 0, np.float32(np.finfo(np.float32).tiny), a)
    return np.spacing(a).astype(np.float64)


# ---------------------------------------------------------------------------------------------- the write-back chain (the ONLY place an increment touches the native state)
def apply_increment(fields: dict, delta15: np.ndarray, z_in) -> dict:
    """``delta15`` [82,121,240] physical increment in OUT_NAMES order → bilinear to 0.25° → the same linear 0.25°→N320 matrix as the inputs →
    added to the CURRENT frame (index 1) only.  Exactly-zero increments leave the array untouched bitwise (so −0.0 and padding survive);
    the 8 non-project input variables (2d, sp, skt, tcw, stl1, stl2, swvl1, swvl2) are never corrected."""
    before = {k: v.copy() for k, v in fields.items()}
    changed = {}; conservation = {}
    for i, name in enumerate(OUT_NAMES):
        if name not in fields:                                                       # the real state always has all 90 names; a subset (tests) is honoured
            continue
        d = np.asarray(delta15[i], dtype=np.float32)
        up = bilinear_upsample_1p5_to_0p25(d)                                      # [721,1440] float32
        d320 = (z_in @ up.reshape(1, -1).T).T.reshape(-1)                           # float64 (sparse float64 weights)
        if np.any(d != 0):
            pre_err = float(np.abs(up - d[0, 0]).max()) if np.all(d == d[0, 0]) else None
            post = fields[name][1].astype(np.float64); new = (post + d320).astype(np.float32)
            err = np.abs(new.astype(np.float64) - post - d320); tol = 2 * ulp32(fields[name][1])
            conservation[name] = {"pre_constant_max_abs_err_vs_delta": pre_err, "delta_value": float(d[0, 0]) if np.all(d == d[0, 0]) else None,
                                  "post_max_abs_err": float(err.max()), "post_max_err_over_2ulp": float((err / tol).max()), "n_points_changed": int((new != fields[name][1]).sum()),
                                  "pre_ok": bool(pre_err is not None and abs(d[0, 0] - DELTA_K) <= 1e-6 and pre_err <= 1e-6), "post_ok": bool((err <= tol).all())}
            fields[name][1] = new
        changed[name] = [int(f) for f in (0, 1) if not np.array_equal(before[name][f], fields[name][f])]
    return {"changed_fields": sorted(k for k, f in changed.items() if f), "changed_frame_index": sorted({f for k in changed for f in changed[k]}), "changed_by_field": {k: f for k, f in changed.items() if f},
            "all_untouched_bitwise_identical": all(np.array_equal(before[k][f], fields[k][f]) for k in fields for f in (0, 1) if k not in changed or f not in changed[k]),
            "conservation": conservation}


# ---------------------------------------------------------------------------------------------- stages
def stage_xb(a):
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    import anemoi.inference, earthkit.regrid
    sid = a.cycle; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cyc = json.loads((out / "cycle.json").read_text()) if (out / "cycle.json").exists() else None
    b = RB.ResearchBinding("research_r0_native", run_dir=C.RUN_DIR, v1_manifest="auto")
    t = pd_timestamp(sid); t_prev = t - dt.timedelta(hours=6)
    prev_rec = json.loads((out / "xb_record.json").read_text()) if (out / "xb_record.json").exists() else None
    import io
    frames = {}; frame_sha = []
    for kind, off in (("frame_dependency", 12), ("frame", 6)):
        bd = b.bind(sid, kind, offset_h=off); raw = b.read_bytes_checked(bd); frame_sha.append(bd.extra["content_sha256"])   # sha verified vs D4.2b before decode
        frames[off] = np.load(io.BytesIO(zstd_io._CODEC.decode(raw)), allow_pickle=False); del raw                  # zstd-7 .npy.zst → [90,721,1440] float32
    bc = b.bind(sid, "constants"); consts_raw = b.read_bytes_checked(bc)
    lock = json.loads((R.RUN_DIR / "prereg/aifs_lock.json").read_text())
    if bc.sha256 != lock["constants_forcing"]["sha256"]:
        raise PermissionError("constant forcing sha differs from the R0.0 lock")
    consts = np.load(io.BytesIO(zstd_io._CODEC.decode(consts_raw)), allow_pickle=False)
    bk = b.bind(sid, "aifs_checkpoint"); ck_sha = sha_file(bk.path)
    if ck_sha != bk.sha256:
        raise PermissionError("checkpoint sha mismatch")
    if cyc and cyc["frames"]["frame_dependency"]["sha256"] != frame_sha[0]:
        raise PermissionError("frame sha differs from the prepared cycle record")
    z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear"); z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    wm = {"in_0p25_to_n320_linear": sparse_sha(z_in), "out_n320_to_0p25_linear": sparse_sha(z_025)}
    orig = _R.Runner.run

    def run_bf16(self, *x, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, *x, **k)
    _R.Runner.run = run_bf16
    t0 = time.time(); runner = SimpleRunner(str(bk.path), device="cuda"); load_s = round(time.time() - t0, 2)
    consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([v, v]) for n, v in zip(CONSTANT_NAMES, consts_n320)}
    names = input_channel_names()
    prev = np.asarray(frames[12], dtype=np.float32).reshape(90, -1); cur = np.asarray(frames[6], dtype=np.float32).reshape(90, -1); del frames
    flat = np.empty((180, 721 * 1440), dtype=np.float32); flat[0::2] = prev; flat[1::2] = cur; del prev, cur
    n320 = (z_in @ flat.T).T; del flat
    fields_xb = {n: n320[2 * i:2 * i + 2].copy() for i, n in enumerate(names)}; fields_xb.update(const_fields); del n320
    # ---- xb(t): +6 h from [t−12 h, t−6 h], init = t−6 h (reused from the saved native array when its sha matches the earlier record)
    xb_path = out / f"xb_native_{sid}.npy"; xb_sha = None
    if a.reuse_xb and prev_rec and xb_path.exists() and hashlib.sha256(xb_path.read_bytes()).hexdigest() == prev_rec["xb_native_sha256"]:
        xb90 = np.load(xb_path); xb_sha = prev_rec["xb_native_sha256"]; xb_valid = prev_rec["valid_utc"]; xb_lead = prev_rec["lead_time"]; xb_forward_s = 0.0
        if xb90.shape != (90, 542080):
            raise ValueError("saved native xb(t) has an unexpected shape")
    else:
        if a.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.time(); res = list(runner.run(input_state=dict(date=t_prev, fields=fields_xb), lead_time="6h"))[-1]
        if a.device == "cuda":
            torch.cuda.synchronize()
        xb_forward_s = round(time.time() - t1, 3)
        xb_native = {n: np.asarray(res["fields"][n], dtype=np.float32) for n in names}               # 90 prognostic vars on N320
        xb_valid = iso_utc(res.get("date")); xb_lead = str(res.get("lead_time"))
        del res
        xb90 = np.stack([xb_native[n] for n in names]); del xb_native
        if not np.isfinite(xb90).all():
            raise ValueError("non-finite native xb(t)")
        xb_sha = hashlib.sha256(xb90.tobytes()).hexdigest()
        np.save(xb_path, xb90)                                                                     # kept for the in-run checks; driver keeps sha after pruning
    # ---- 1.5° downsample of the 82 project channels (same chain as production) for the identity comparison
    arr82 = np.stack([xb90[names.index(n)] for n in OUT_NAMES])
    grid = box7_stride6((z_025 @ arr82.T).T.reshape(82, 721, 1440)); del arr82
    save15(out / f"xb15_{sid}.npz", grid, np.array(PRESSURES)); del grid
    # ---- continuation state: init = t, fields = [real ARCO t−6 h on N320 (frame 0), xb(t) native (frame 1)] + constants → +6 h → valid t+6 h
    state = {n: np.stack([fields_xb[n][0], xb90[names.index(n)]]) for n in names}; state.update(const_fields); del xb90, fields_xb
    state_path = out / f"state_{sid}.npz"; np.savez(state_path, date=np.array(t.strftime("%Y%m%dT%H%M%S")), **state)
    state_sha = sha_file(state_path); state_date = t.strftime("%Y-%m-%dT%H:%M:%SZ")

    def continuation(fields, label):
        if a.device == "cuda":
            torch.cuda.synchronize()
        t2 = time.time(); r = list(runner.run(input_state=dict(date=t, fields=fields), lead_time="6h"))[-1]
        if a.device == "cuda":
            torch.cuda.synchronize()
        secs = round(time.time() - t2, 3)
        out_fields = {n: np.asarray(r["fields"][n], dtype=np.float32) for n in OUT_NAMES}
        valid = iso_utc(r.get("date")); lead = str(r.get("lead_time")); del r
        return out_fields, valid, lead, secs

    def to15(out_fields):
        arr = np.stack([out_fields[n] for n in OUT_NAMES])
        g = box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440)); del arr
        if not np.isfinite(g).all():
            raise ValueError("non-finite continuation output")
        return g

    # F0: unmodified (every continuation rebuilds its state from the serialised file, exactly as the new-process restart does)
    with np.load(state_path) as z:
        S = {k: np.array(z[k]) for k in z.files if k != "date"}
    f0, v0, l0, s0 = continuation(S, "F0"); g0 = to15(f0); save15(out / f"F0_{sid}.npz", g0, np.array(PRESSURES))
    # Frep: same process, same unmodified state
    with np.load(state_path) as z:
        S = {k: np.array(z[k]) for k in z.files if k != "date"}
    frep, vr, lr, sr = continuation(S, "Frep"); greep = to15(frep); save15(out / f"Frep_{sid}.npz", greep, np.array(PRESSURES))
    # Fzero: increment mapping chain with a zero increment — bitwise identity of every array before / after
    with np.load(state_path) as z:
        S = {k: np.array(z[k]) for k in z.files if k != "date"}
    before = {k: v.copy() for k, v in S.items()}
    inv_zero = apply_increment(S, np.zeros((82, 121, 240), dtype=np.float32), z_in)
    inv_zero["all_bitwise_identical"] = all(np.array_equal(before[k], S[k]) for k in S) and not inv_zero["changed_fields"]
    fz, vz, lz, sz = continuation(S, "Fzero"); gz = to15(fz); save15(out / f"Fzero_{sid}.npz", gz, np.array(PRESSURES))
    # Fsurf / Fupper: engineering increments (no label, no weight, no observation)
    deltas = {"Fsurf": (SURF_DELTA_CHANNEL, OUT_NAMES.index(SURF_DELTA_CHANNEL)), "Fupper": (UPPER_DELTA_CHANNEL, OUT_NAMES.index(UPPER_DELTA_CHANNEL))}
    invs = {"Fzero": inv_zero}; cont_secs = {"F0": s0, "Frep": sr, "Fzero": sz}; valid_utc = {"F0": v0, "Frep": vr, "Fzero": vz}
    for label, (ch, idx) in deltas.items():
        with np.load(state_path) as z:
            S = {k: np.array(z[k]) for k in z.files if k != "date"}
        d = np.zeros((82, 121, 240), dtype=np.float32); d[idx] = DELTA_K
        invs[label] = apply_increment(S, d, z_in)
        f, v, l, s_ = continuation(S, label); g = to15(f); save15(out / f"{label}_{sid}.npz", g, np.array(PRESSURES)); cont_secs[label] = s_; valid_utc[label] = v
    for label, (ch, idx) in deltas.items():
        invs[label]["changed_only_target"] = invs[label]["changed_fields"] == [OUT_NAMES[idx]] and invs[label]["changed_frame_index"] == [1]
        invs[label]["constant_conservation"] = invs[label]["conservation"][OUT_NAMES[idx]]
    rec = {"label": "xb", "cycle": sid, "stamps": [cyc["frames"]["frame_dependency"]["stamp"], cyc["frames"]["frame"]["stamp"]] if cyc else None, "frame_sha256": frame_sha, "constants_sha256": bc.sha256,
           "checkpoint_sha256": ck_sha, "weight_matrices": wm, "valid_utc": xb_valid, "lead_time": xb_lead, "init_utc": t_prev.strftime("%Y-%m-%dT%H:%M:%SZ"),
           "xb_native_sha256": xb_sha, "xb_native_shape": [90, 542080], "xb15_sha256": sha_file(out / f"xb15_{sid}.npz"), "state_sha256": state_sha, "state_date": state_date,
           "forward_seconds": xb_forward_s, "model_load_s": load_s, "continuation_seconds": cont_secs, "continuations_valid_utc": valid_utc, "continuation_init_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "invariants": invs, "reused_xb": bool(a.reuse_xb and xb_forward_s == 0.0),
           "outputs": {k: {"file": f"{k}_{sid}.npz", "sha256": sha_file(out / f"{k}_{sid}.npz")} for k in ("F0", "Frep", "Fzero", "Fsurf", "Fupper")},
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "anemoi_inference": anemoi.inference.__version__, "anemoi_models": __import__("anemoi.models", fromlist=["x"]).__version__,
                   "earthkit_regrid": earthkit.regrid.__version__, "numpy": np.__version__, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
                   "bf16_autocast": True, "num_chunks": os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS"), "pid": os.getpid()}}
    (out / "xb_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n"); print(json.dumps({k: rec[k] for k in ("cycle", "valid_utc", "forward_seconds", "continuation_seconds", "xb_native_sha256")}, default=str))


def stage_restart(a):
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    import anemoi.inference, earthkit.regrid
    sid = a.cycle; out = Path(a.out); state_path = Path(a.state)
    xb = json.loads((out / "xb_record.json").read_text())
    if sha_file(state_path) != xb["state_sha256"]:
        raise PermissionError("serialised continuation state changed")
    z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    orig = _R.Runner.run

    def run_bf16(self, *x, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, *x, **k)
    _R.Runner.run = run_bf16
    bk = RB.ResearchBinding("research_r0_native", run_dir=C.RUN_DIR, v1_manifest="auto").bind(sid, "aifs_checkpoint")
    if sha_file(bk.path) != bk.sha256:
        raise PermissionError("checkpoint sha mismatch")
    with np.load(state_path) as z:
        S = {k: np.array(z[k]) for k in z.files if k != "date"}; date_str = str(z["date"])
    t_init = dt.datetime.strptime(date_str, "%Y%m%dT%H%M%S")                                  # init = t (valid t+6 h)
    runner = SimpleRunner(str(bk.path), device="cuda")
    if a.device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time(); r = list(runner.run(input_state=dict(date=t_init, fields=S), lead_time="6h"))[-1]
    if a.device == "cuda":
        torch.cuda.synchronize()
    secs = round(time.time() - t1, 3)
    arr = np.stack([np.asarray(r["fields"][n], dtype=np.float32) for n in OUT_NAMES]); valid = iso_utc(r.get("date")); lead = str(r.get("lead_time"))
    g = box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440))
    if not np.isfinite(g).all():
        raise ValueError("non-finite restart output")
    save15(out / f"Frestart_{sid}.npz", g, np.array(PRESSURES))
    rec = {"label": "restart", "cycle": sid, "state_sha256": xb["state_sha256"], "state_date": t_init.strftime("%Y-%m-%dT%H:%M:%SZ"), "init_utc": t_init.strftime("%Y-%m-%dT%H:%M:%SZ"), "valid_utc": valid, "lead_time": lead, "forward_seconds": secs,
           "weight_matrices": {"out_n320_to_0p25_linear": sparse_sha(z_025)}, "checkpoint_sha256": bk.sha256, "output": {"file": f"Frestart_{sid}.npz", "sha256": sha_file(out / f"Frestart_{sid}.npz")},
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "anemoi_inference": anemoi.inference.__version__, "earthkit_regrid": earthkit.regrid.__version__, "numpy": np.__version__, "python": platform.python_version(),
                   "gpu": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32, "bf16_autocast": True, "pid": os.getpid()}}
    (out / "restart_record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n"); print(json.dumps({k: rec[k] for k in ("cycle", "valid_utc", "forward_seconds")}))


def iso_utc(v) -> str | None:
    """Valid time from the runner result (datetime / pandas Timestamp / ISO string) as 'YYYY-MM-DDTHH:MM:SSZ'; None if absent."""
    import pandas as pd
    if v is None:
        return None
    try:
        return pd.Timestamp(v).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # noqa: BLE001
        return str(v)


def pd_timestamp(sid: str):
    import pandas as pd
    return pd.Timestamp(sid.replace("T", " ").replace("Z", ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("xb", "restart")); ap.add_argument("--cycle", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None); ap.add_argument("--device", default="cuda"); ap.add_argument("--reuse-xb", action="store_true"); a = ap.parse_args()
    {"xb": stage_xb, "restart": stage_restart}[a.stage](a)
