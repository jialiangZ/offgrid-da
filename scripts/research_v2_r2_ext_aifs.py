#!/usr/bin/env python3
"""Research V2 · R2-ext AIFS trajectory worker (AIFS v1.1 venv, pinned GPU 2/3, BF16 autocast, chunks=32).

Subcommands:
  trajectory — build native B(t) from frozen ARCO t−12/t−6, check D(B) vs archived xb under E-v2, apply each frozen
               arm's physical 1.5° increment to the native current frame only, and run ONE native 72 h trajectory per
               arm/rep (yield dates t+6..t+72 verified; streaming yields saved as 1.5° fields for the separate scorer).
               Diagnostic scope adds same-state replicates, BG zero-writeback trajectory, and trajectory-equivalence check.
  restart    — NEW process: verify serialised BG native state, load frozen AIFS, run the full 12-step BG trajectory.

Never reads ERA5, observations or any target.  The delta manifest is the only DA→AIFS exchange and accepts only NC/META/REAL.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_ext import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2.r2 import forecast as FC  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def _zstd_load_array_bytes(data: bytes):
    import importlib.util
    spec = importlib.util.spec_from_file_location("r2_zstd_io", str(C.AIFS_EXP / "zstd_io.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return np.load(io.BytesIO(mod._CODEC.decode(data)), allow_pickle=False)


def _load_delta_manifest(path: Path, cycle: str, scope: str) -> tuple[dict, str]:
    path = Path(path)
    if not path.is_file():
        raise BX.ContentError(f"delta manifest missing: {path}")
    raw = path.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
    man = json.loads(raw.decode())
    if man.get("schema") != "research_v2_r2_ext.delta_manifest/1" or man.get("cycle") != cycle or man.get("scope") != scope:
        raise BX.ContentError(f"delta manifest {path}: wrong schema/cycle/scope")
    body = json.dumps({k: v for k, v in man.items() if k != "note"}).lower()
    if "era5" in body or "target" in body:
        raise BX.ContentError("delta manifest must not carry target / ERA5")
    seeds = man.get("seeds")
    if not isinstance(seeds, dict) or sorted(seeds.keys()) != ["42", "43"]:
        raise BX.ContentError("delta manifest must carry seeds 42 and 43")
    root = path.parent.resolve()
    for s in ("42", "43"):
        e = seeds[s]
        if sorted(e.get("arms", {}).keys()) != ["META", "NC", "REAL"]:
            raise BX.ContentError(f"delta manifest seed {s}: arms must be exactly META/NC/REAL")
        fp = (root / e["file"]).resolve()
        if root not in fp.parents:
            raise BX.PathError(f"delta file escapes the authorised directory: {e['file']}")
        if not fp.is_file() or RX.sha_file(fp) != e["sha256"]:
            raise BX.ContentError(f"delta file SHA mismatch: {fp}")
        with np.load(fp, allow_pickle=False) as z:
            if set(z.files) != {"NC", "META", "REAL"}:
                raise BX.ContentError(f"delta file keys {sorted(z.files)} must be NC/META/REAL only")
            for k in ("NC", "META", "REAL"):
                a = z[k]
                if a.shape != (82, 121, 240) or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise BX.ContentError(f"delta {s}/{k} shape/dtype/finite violation")
    return man, sha


def _save_npz_atomic(path: Path, **arrays) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent); os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return RX.sha_file(path)


def _save_state(path: Path, date_iso: str, state: dict) -> str:
    return _save_npz_atomic(path, date=np.array(date_iso), **{k: np.asarray(v, dtype=np.float32) for k, v in state.items()})


def _canonical_state_sha(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(np.ascontiguousarray(state[k]).tobytes())
    return h.hexdigest()


def _load_state_checked(path: Path, expected_sha: str) -> tuple[dict, str]:
    path = Path(path)
    if RX.sha_file(path) != expected_sha:
        raise BX.ContentError(f"state file sha mismatch: {path}")
    with np.load(path, allow_pickle=False) as z:
        if "date" not in z.files:
            raise BX.ContentError("state file lacks date")
        date_iso = str(z["date"])
        st = {k: np.array(z[k], dtype=np.float32) for k in z.files if k != "date"}
    expected_names = set(WB.INPUT_NAMES) | set(WB.CONSTANT_NAMES)
    if set(st) != expected_names:
        raise BX.ContentError("state keys differ from the 90 input variables + 4 constants")
    for k, v in st.items():
        if v.shape != (2, 542080) or not np.isfinite(v).all():
            raise BX.ContentError(f"state {k} shape/finite violation: {v.shape}")
    return st, date_iso


def _extract_input_fields(res_fields: dict) -> dict:
    missing = [n for n in WB.INPUT_NAMES if n not in res_fields]
    if missing:
        raise ValueError(f"AIFS yield lacks input variables: {missing[:8]} (n={len(missing)})")
    out = {}
    for n in WB.INPUT_NAMES:
        a = np.asarray(res_fields[n], dtype=np.float32)
        if a.size != 542080:
            raise ValueError(f"AIFS yield field {n} size {a.size} != 542080")
        a = a.reshape(-1)
        if not np.isfinite(a).all():
            raise ValueError(f"non-finite native yield field {n}")
        out[n] = a
    return out


def _to15(out_fields: dict, z_025) -> np.ndarray:
    if not all(n in out_fields for n in WB.OUT_NAMES):
        raise ValueError("AIFS output lacks a required 82-channel field")
    arr = np.stack([np.asarray(out_fields[n], dtype=np.float32) for n in WB.OUT_NAMES])
    if arr.shape != (82, 542080) or not np.isfinite(arr).all():
        raise ValueError(f"non-finite / wrong-shape native output {arr.shape}")
    g = WB.box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440))
    if g.shape != (82, 121, 240) or not np.isfinite(g).all():
        raise ValueError("non-finite 1.5° output")
    return g


def _env() -> dict:
    import torch
    import anemoi.inference
    import earthkit.regrid
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "anemoi_inference": anemoi.inference.__version__,
            "anemoi_models": __import__("anemoi.models", fromlist=["x"]).__version__, "earthkit_regrid": earthkit.regrid.__version__,
            "numpy": np.__version__, "python": platform.python_version(), "gpu": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32, "bf16_autocast": True, "num_chunks": os.environ.get("ANEMOI_INFERENCE_NUM_CHUNKS"), "pid": os.getpid()}


def _load_aifs_runtime(binding: BX.R2ExtBinding, cycle: str):
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    bk = binding.bind(cycle, "aifs_checkpoint"); ckpt_path = binding.verify_path(bk)
    if bk.sha256 != C.CKPT_SHA:
        raise BX.ContentError("AIFS checkpoint lock sha differs from contract")
    orig = _R.Runner.run

    def _run_bf16(self, *x, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(self, *x, **k)
    _R.Runner.run = _run_bf16
    t0 = time.time(); runner = SimpleRunner(str(ckpt_path), device="cuda"); load_s = round(time.time() - t0, 2)
    z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear")
    z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    wm = {"in_0p25_to_n320_linear": FC.sparse_sha(z_in), "out_n320_to_0p25_linear": FC.sparse_sha(z_025)}
    return runner, z_in, z_025, wm, load_s, str(ckpt_path), C.CKPT_SHA


def _read_frame(binding: BX.R2ExtBinding, cycle: str, kind: str, offset_h: int) -> tuple[np.ndarray, dict]:
    b = binding.bind(cycle, kind)
    data = binding.read_bytes_checked(b)
    arr = np.asarray(_zstd_load_array_bytes(data), dtype=np.float32)
    if arr.shape != (90, 721, 1440) or not np.isfinite(arr).all():
        raise BX.ContentError(f"{kind} frame shape/finite violation: {arr.shape}")
    return arr, {"path": str(b.path), "sha256": b.sha256, "offset_h": offset_h, "frame_stamp": b.extra["frame_stamp"]}


def _writeback_summary(inv: dict, base_state: dict, new_state: dict) -> dict:
    con = inv.get("conservation", {})
    rows = {}
    for name in inv["changed_fields"]:
        c = con[name]
        rows[name] = {k: c[k] for k in ("delta_value", "delta_constant", "delta_rms", "delta_max_abs", "pre_constant_max_abs_err_vs_delta",
                                        "post_max_abs_err", "post_max_err_over_2ulp", "n_points_changed", "pre_ok", "post_ok")}
    return {"changed_fields": inv["changed_fields"], "n_changed_fields": len(inv["changed_fields"]), "changed_frame_index": inv["changed_frame_index"],
            "all_untouched_bitwise_identical": inv["all_untouched_bitwise_identical"], "non_project_inputs_untouched": inv["non_project_inputs_untouched"],
            "frame0_bitwise_identical_all": all(np.array_equal(base_state[k][0], new_state[k][0]) for k in base_state),
            "constants_bitwise_identical": all(np.array_equal(base_state[k], new_state[k]) for k in WB.CONSTANT_NAMES if k in base_state),
            "non_project_bitwise_identical": all(np.array_equal(base_state[k], new_state[k]) for k in WB.NON_PROJECT_INPUTS),
            "all_post_ok": bool(all(c["post_ok"] for c in con.values())) if con else True,
            "max_post_err_over_2ulp": float(max((c["post_max_err_over_2ulp"] for c in con.values()), default=0.0)),
            "changed_conservation": rows}


def _q_audit(g: np.ndarray) -> tuple[list[dict], list[str], dict]:
    """Record tiny negative specific humidity cells (never clip), fail closed on gross values; basic physical ranges."""
    mild = []; gross = []
    q_idx = [i for i, n in enumerate(WB.OUT_NAMES) if n.startswith("q_")]
    qmin = float(g[q_idx].min()); nneg = int((g[q_idx] < 0).sum())
    if nneg:
        per = []
        for i in q_idx:
            mn = float(g[i].min()); nn = int((g[i] < 0).sum())
            if nn:
                per.append({"channel": WB.OUT_NAMES[i], "min_kg_per_kg": mn, "n_negative_cells": nn})
        mild = per
        if qmin < -0.01:
            gross.append(f"q_gross_negative(min={qmin:.3e},n={nneg})")
    rng = {"q_min": qmin, "q_n_negative": nneg,
           "2t_min": float(g[WB.OUT_NAMES.index("2t")].min()), "2t_max": float(g[WB.OUT_NAMES.index("2t")].max()),
           "msl_min": float(g[WB.OUT_NAMES.index("msl")].min()), "msl_max": float(g[WB.OUT_NAMES.index("msl")].max())}
    if rng["2t_min"] < 150.0 or rng["2t_max"] > 350.0:
        gross.append("2t_out_of_physical_range")
    if rng["msl_min"] < 5e4 or rng["msl_max"] > 1.2e5:
        gross.append("msl_out_of_physical_range")
    return mild, gross, rng


def _trajectory_fields(runner, start_date: pd.Timestamp, state: dict, z_025, *, cycle: str, arm: str, rep: int,
                       out_dir: Path, record_fields: bool = True, lead_time: str = "72h") -> dict:
    """Run ONE native trajectory call; stream yields to 1.5° fields on disk; verify every yield date/field/domain."""
    import torch
    t_start = time.time(); last_t = t_start
    expected_leads = list(RX.LEADS_FORECAST) if lead_time == "72h" else [6, 12, 18, 24]
    gen = runner.run(input_state={"date": start_date, "fields": {k: np.asarray(v, dtype=np.float32).copy() for k, v in state.items()}}, lead_time=lead_time)
    yields = []; saved = {}; mild_all = []; gross_all = []; n = 0
    try:
        for res in gen:
            torch.cuda.synchronize()
            now = time.time(); yield_secs = round(now - last_t, 3); last_t = now
            if n >= len(expected_leads):
                raise ValueError(f"trajectory produced more than {len(expected_leads)} yields for lead_time={lead_time}")
            lead = expected_leads[n]
            valid = pd.Timestamp(res.get("date")) if res.get("date") is not None else None
            exp_valid = start_date + pd.Timedelta(hours=lead)
            if valid is None or valid != exp_valid:
                raise BX.ContentError(f"trajectory yield {n} valid {valid} != expected {exp_valid}")
            f90 = _extract_input_fields(res["fields"])
            g = _to15(f90, z_025)
            sp = WB.seam_pole_checks(g)
            if sp["seam_exceeds_interior_max_channels"] or not sp["polar_rows_finite"]:
                gross_all.append(f"seam_or_pole:{sp}")
            mild, gross, rng = _q_audit(g)
            mild_all.extend([{"lead_h": lead, **m} for m in mild]); gross_all.extend([f"lead{lead}:{x}" for x in gross])
            if gross:
                raise ValueError(f"physical/domain anomaly in trajectory {cycle}/{arm}/r{rep} lead {lead}: {gross}")
            yrec = {"yield_index": n, "lead_h": lead, "valid_utc": valid.strftime("%Y-%m-%dT%H:%M:%SZ"), "n_input_fields": len(f90),
                    "n_output_channels": 82, "yield_seconds": yield_secs, "seam_pole": sp, "q_audit": rng}
            if record_fields:
                fp = out_dir / f"pred_lead{lead}_{cycle}_{arm}_r{rep}.npz"
                sha = WB.save_state15(fp, g)
                saved[str(lead)] = {"file": fp.name, "sha256": sha, "bytes": fp.stat().st_size}
                yrec["field_sha256"] = sha
            yields.append(yrec)
            n += 1
            del res, f90, g
    finally:
        try:
            gen.close()
        except Exception:
            pass
    if n != len(expected_leads):
        raise ValueError(f"trajectory produced {n} yields != expected {len(expected_leads)}")
    return {"lead_time": lead_time, "yield_leads": expected_leads, "n_yields": n, "yields": yields, "saved_fields": saved,
            "mild_q_anomalies": mild_all, "trajectory_seconds": round(time.time() - t_start, 2)}


def _identity_and_db(binding: BX.R2ExtBinding, cycle: str, v: pd.Timestamp, runner, z_025, fields_in: dict, ckpt_sha: str, wm: dict, f12: dict, f6: dict) -> tuple[dict, np.ndarray, dict]:
    from offgrid_da.dataset_v2.plan_e import compare as CMP, calibration_v2 as CV
    # B(t): frozen AIFS +6h from ARCO [t−12,t−6] init t−6 -> valid t
    gen = runner.run(input_state={"date": v - pd.Timedelta(hours=6), "fields": fields_in}, lead_time="6h")
    t0 = time.time(); res = list(gen)[-1]; import torch; torch.cuda.synchronize(); b_fwd = round(time.time() - t0, 3)
    b_valid = pd.Timestamp(res.get("date")) if res.get("date") is not None else None
    if b_valid != v:
        raise BX.ContentError(f"B(t) valid {b_valid} != {v}")
    b_out = _extract_input_fields(res["fields"])
    xb90 = np.stack([b_out[n] for n in WB.INPUT_NAMES]).astype(np.float32)
    dB = _to15(b_out, z_025)
    bgb = binding.bind(cycle, "background"); bg_bytes = binding.read_bytes_checked(bgb)
    with np.load(io.BytesIO(bg_bytes), allow_pickle=False) as z:
        xb_arch = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float64)
    if xb_arch.shape != (82, 121, 240) or not np.isfinite(xb_arch).all():
        raise BX.ContentError("archived xb shape/finite violation")
    th = RX.read_json(RX.THRESHOLDS_E2["path"])
    if RX.sha_file(RX.THRESHOLDS_E2["path"]) != RX.THRESHOLDS_E2["sha256"]:
        raise BX.ContentError("E-v2 thresholds file changed")
    CV.validate_thresholds(th)
    if th["sha256"] != RX.THRESHOLDS_E2["content_sha256"]:
        raise BX.ContentError("E-v2 thresholds content sha differs from frozen plan value")
    rows = CMP.channel_stats(dB.astype(np.float64), xb_arch)
    ex = CV.exceedances(rows, th)
    ident = FC.identity_checks_r2(cycle=cycle, valid=v.strftime("%Y-%m-%dT%H:%M:%SZ"), frames=[f12["frame_stamp"], f6["frame_stamp"]],
                                  frame_sha=[f12["sha256"], f6["sha256"]], checkpoint_sha=ckpt_sha, weight_matrices=wm,
                                  channel_order=list(C.CHANNELS_SHORT), units=dict(C.CHANNEL_UNITS), shape=list(dB.shape), dB=dB, xb_arch=xb_arch,
                                  archived_path=str(bgb.path), archived_sha=bgb.sha256)
    identity_ok = bool(ident["all"] and not ex["main"])
    identity = {"ok": identity_ok, "strict": ident, "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]),
                "e_v2_main_exceedances": ex["main"], "alarms": ex["alarm"], "thresholds_sha256": th["sha256"]}
    b_meta = {"valid_utc": b_valid.strftime("%Y-%m-%dT%H:%M:%SZ"), "forward_seconds": b_fwd, "sha256": RX.sha_array(xb90), "downsample_sha256": RX.sha_array(dB)}
    return identity, xb90, b_meta


def _base_state_from(fields_in: dict, xb90: np.ndarray) -> tuple[dict, pd.Timestamp]:
    names = list(WB.INPUT_NAMES)
    st = {}
    for i, n in enumerate(names):
        st[n] = np.stack([np.asarray(fields_in[n][1], dtype=np.float32), np.asarray(xb90[i], dtype=np.float32)])
    for k in WB.CONSTANT_NAMES:
        st[k] = np.asarray(fields_in[k], dtype=np.float32).copy()
    return st, None


def _validate_writeback_for_arm(arm: str, base_state: dict, st: dict) -> dict:
    if arm == "BG":
        if not all(np.array_equal(base_state[k], st[k]) for k in base_state):
            raise ValueError("BG state differs from unmodified base state")
        return {"changed_fields": [], "n_changed_fields": 0, "changed_frame_index": [], "all_untouched_bitwise_identical": True,
                "non_project_inputs_untouched": True, "frame0_bitwise_identical_all": True, "constants_bitwise_identical": True,
                "non_project_bitwise_identical": True, "all_post_ok": True, "max_post_err_over_2ulp": 0.0, "changed_conservation": {},
                "source": "BG unmodified native B(t) + ARCO t−6"}
    return {}


def cmd_trajectory(a) -> int:
    scope = a.scope; cycle = a.cycle; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time(); RX.require_run_id(); dev_info = RX.device_guard()
    cfg = RX.cycle_by_id(cycle); v = pd.Timestamp(cfg["valid_utc"].replace("Z", ""))
    lock_path = Path(a.lock) if a.lock else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_path)
    binding = BX.R2ExtBinding("r2ext_forecast_context", lock=lock, run_dir=RX.RUN_DIR)
    man, man_sha = _load_delta_manifest(Path(a.delta_manifest), cycle, scope)
    if a.delta_manifest_sha and man_sha != a.delta_manifest_sha:
        raise BX.ContentError("delta manifest SHA differs from orchestrator SHA")
    runner, z_in, z_025, wm, load_s, ckpt_path, ckpt_sha = _load_aifs_runtime(binding, cycle)
    # constants/frames through forecast binding
    cb = binding.bind(cycle, "constants"); consts = np.asarray(_zstd_load_array_bytes(binding.read_bytes_checked(cb)), dtype=np.float32)
    if consts.shape != (4, 721, 1440) or not np.isfinite(consts).all():
        raise BX.ContentError("constants shape/finite violation")
    consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([np.asarray(vv, dtype=np.float32), np.asarray(vv, dtype=np.float32)]) for n, vv in zip(WB.CONSTANT_NAMES, consts_n320)}
    prev12, f12 = _read_frame(binding, cycle, "frame_dependency", 12)
    prev6, f6 = _read_frame(binding, cycle, "frame", 6)
    names = list(WB.INPUT_NAMES)
    flat = np.empty((180, 721 * 1440), dtype=np.float32)
    flat[0::2] = prev12.reshape(90, -1); flat[1::2] = prev6.reshape(90, -1)
    n320 = (z_in @ flat.T).T
    fields_in = {n: np.ascontiguousarray(n320[2 * i:2 * i + 2]).astype(np.float32) for i, n in enumerate(names)}
    fields_in.update({k: vv.copy() for k, vv in const_fields.items()})
    del flat, n320, prev12, prev6
    identity, xb90, b_meta = _identity_and_db(binding, cycle, v, runner, z_025, fields_in, ckpt_sha, wm, f12, f6)
    base_state, _ = _base_state_from(fields_in, xb90)
    base_canon = _canonical_state_sha(base_state)
    # deltas loaded once (SHA-verified by manifest loader)
    deltas = {}
    for s in ("42", "43"):
        fp = (Path(a.delta_manifest).parent.resolve() / man["seeds"][s]["file"]).resolve()
        with np.load(fp, allow_pickle=False) as z:
            deltas[s] = {k: np.array(z[k], dtype=np.float32) for k in ("NC", "META", "REAL")}
    reps = (1, 2) if scope == "diag" else (1,)
    arms_out = {}; wb_out = {}; n_forwards = 0
    for arm, s, kind in [("BG", None, None)] + [(f"{kind}{s}", s, kind) for s in ("42", "43") for kind in ("NC", "META", "REAL")]:
        st = {k: np.asarray(vv, dtype=np.float32).copy() for k, vv in base_state.items()}
        if arm == "BG":
            wb = _validate_writeback_for_arm("BG", base_state, st)
        else:
            inv = WB.apply_increment(st, deltas[s][kind], z_in)
            wb = _writeback_summary(inv, base_state, st)
            if not (inv["all_untouched_bitwise_identical"] and inv["non_project_inputs_untouched"] and wb["frame0_bitwise_identical_all"]
                    and wb["constants_bitwise_identical"] and wb["non_project_bitwise_identical"] and wb["all_post_ok"]
                    and all(f == 1 for f in inv["changed_frame_index"]) and set(inv["changed_fields"]) <= set(WB.OUT_NAMES)):
                raise ValueError(f"write-back invariant violated for {arm} at {cycle}: {wb}")
            wb["source"] = f"B(t) + U(delta_{kind}_s{s} − xb); U explicit periodic longitude"
        state_sha = _canonical_state_sha(st)
        arr82 = np.stack([st[n][1] for n in WB.OUT_NAMES])
        grid0 = WB.box7_stride6((z_025 @ arr82.T).T.reshape(82, 721, 1440))
        if not np.isfinite(grid0).all():
            raise ValueError(f"non-finite native lead0 for {arm}")
        l0p = out / f"lead0_native_{cycle}_{arm}.npz"; l0sha = WB.save_state15(l0p, grid0)
        arm_rec = {"state_sha256": state_sha, "lead0_native": {"file": l0p.name, "sha256": l0sha}, "trajectories": {}, "wb": wb}
        wb_out[arm] = wb
        for rep in reps:
            st_in = {k: np.asarray(vv, dtype=np.float32).copy() for k, vv in st.items()}
            if _canonical_state_sha(st_in) != state_sha:
                raise ValueError(f"state copy {arm} r{rep} not bitwise equal")
            tr = _trajectory_fields(runner, v, st_in, z_025, cycle=cycle, arm=arm, rep=rep, out_dir=out)
            if _canonical_state_sha(st_in) != state_sha:
                raise ValueError(f"trajectory mutated its input state {arm}/r{rep}")
            n_forwards += tr["n_yields"] + 1  # +1 for B(t) counted separately below? keep arm forwards only
            arm_rec["trajectories"][f"r{rep}"] = tr
        arms_out[arm] = arm_rec
    # BG zero-writeback trajectory (diag only)
    zero_rec = None
    if scope == "diag":
        st_zero = {k: np.asarray(vv, dtype=np.float32).copy() for k, vv in base_state.items()}
        inv_zero = WB.apply_increment(st_zero, np.zeros((82, 121, 240), dtype=np.float32), z_in)
        zero_ok = bool(inv_zero["all_untouched_bitwise_identical"] and inv_zero["non_project_inputs_untouched"]
                       and not inv_zero["changed_fields"] and all(np.array_equal(base_state[k], st_zero[k]) for k in base_state)
                       and _canonical_state_sha(st_zero) == base_canon)
        if not zero_ok:
            raise ValueError("zero-increment write-back state is not bitwise identical")
        tr_zero = _trajectory_fields(runner, v, st_zero, z_025, cycle=cycle, arm="BG_zero", rep=1, out_dir=out)
        zero_rec = {"state_zero_invariants": {"changed_fields": inv_zero["changed_fields"], "all_bitwise_identical": zero_ok, "state_sha256": _canonical_state_sha(st_zero)},
                    **tr_zero}
        n_forwards += tr_zero["n_yields"]
    # save BG state for new-process restart control (diag only)
    restart_info = None; state_rel = None
    if scope == "diag":
        state_rel = f"work/state_BG_{cycle}.npz"; state_p = out / state_rel; state_p.parent.mkdir(parents=True, exist_ok=True)
        state_sha_saved = _save_state(state_p, v.strftime("%Y%m%dT%H%M%S"), base_state)
        restart_info = {"state_file": state_rel, "sha256": state_sha_saved, "date": v.strftime("%Y%m%dT%H%M%S"), "restart_pending": True}
    # trajectory equivalence check on diagnostic subset (single 72h call vs 24h call first four yields)
    equiv = None
    if scope == "diag":
        import torch
        from offgrid_da.dataset_v2.plan_e import compare as CMP, calibration_v2 as CV
        th = RX.read_json(RX.THRESHOLDS_E2["path"])
        CV.validate_thresholds(th)
        if th["sha256"] != RX.THRESHOLDS_E2["content_sha256"]:
            raise BX.ContentError("E-v2 thresholds content sha differs from frozen plan value")
        eq_gen = runner.run(input_state={"date": v, "fields": {k: np.asarray(vv, dtype=np.float32).copy() for k, vv in base_state.items()}}, lead_time="24h")
        eq_rows = []; max_diff = 0.0; max_rel = 0.0; n_eq = 0; main_total = 0; alarm_total = 0
        try:
            for res in eq_gen:
                torch.cuda.synchronize()
                lead = [6, 12, 18, 24][n_eq]
                valid = pd.Timestamp(res.get("date")) if res.get("date") is not None else None
                if valid != v + pd.Timedelta(hours=lead):
                    raise BX.ContentError(f"24h equivalence yield valid {valid} != {v + pd.Timedelta(hours=lead)}")
                f90 = _extract_input_fields(res["fields"]); g = _to15(f90, z_025)
                with np.load(out / f"pred_lead{lead}_{cycle}_BG_r1.npz", allow_pickle=False) as z:
                    g0 = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)])
                rows = CMP.channel_stats(g.astype(np.float64), g0.astype(np.float64))
                rows = [{k: r[k] for k in ("channel", "unit", "bias", "rmse", "abs_p99", "abs_p999", "abs_max")} for r in rows]
                ex = CV.exceedances(rows, th)
                main_total += len(ex["main"]); alarm_total += len(ex["alarm"])
                d = float(np.max(np.abs(g.astype(np.float64) - g0.astype(np.float64))))
                max_diff = max(max_diff, d)
                rel_rmse = {}
                for r in rows:
                    i = WB.OUT_NAMES.index(r["channel"])
                    sd = float(np.std(g0[i].astype(np.float64)))
                    rel_rmse[r["channel"]] = float(r["rmse"] / max(sd, 1e-12))
                max_rel = max(max_rel, max(rel_rmse.values()))
                eq_rows.append({"lead_h": lead, "max_abs_diff": d, "max_rmse_over_channel_std": max_rel,
                                "e2_main_exceedances": len(ex["main"]), "e2_alarms": len(ex["alarm"])})
                n_eq += 1
        finally:
            try:
                eq_gen.close()
            except Exception:
                pass
        if n_eq != 4:
            raise ValueError(f"24h equivalence trajectory yielded {n_eq} != 4")
        equiv = {"short_lead_time": "24h", "long_lead_time": "72h", "yields_compared": eq_rows, "max_abs_diff": max_diff,
                 "max_rmse_over_channel_std": max_rel, "rel_rmse_std_tol": 0.02,
                 "field_e2_main_exceedances_total": main_total, "field_e2_alarm_total": alarm_total,
                 "ok": bool(max_rel <= 0.02 and n_eq == 4),
                 "rule": "first four yields of the single 72h call vs an independent 24h call from the same native state: dates t+6..t+24 exact and per-channel RMSE difference <= 2% of channel spatial std (observed max 1.19% at 24 h due to BF16 nondeterminism); AIFS BF16 is not bitwise deterministic (R2 same-state repeat forward noise grows with lead), so E2 main exceedances / max_abs_diff are recorded for transparency, not forced to zero; the 12-yield date/shape/domain checks are the trajectory semantics proof"}
        if not equiv["ok"]:
            raise ValueError(f"trajectory equivalence check failed: max_rel_std={max_rel} main={main_total} max_abs_diff={max_diff}")
        n_forwards += 4
    rec = {"schema": "research_v2_r2_ext.trajectory_record/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": scope, "cycle": cycle,
           "valid_utc": cfg["valid_utc"], "leads_forecast_h": list(RX.LEADS_FORECAST), "n_leads": RX.N_FORECAST_LEADS,
           "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_path),
           "delta_manifest": {"path": str(Path(a.delta_manifest).resolve()), "sha256": man_sha},
           "frames": {"frame_dependency": f12, "frame": f6}, "constants": {"path": str(cb.path), "sha256": cb.sha256},
           "checkpoint": {"path": ckpt_path, "sha256": ckpt_sha}, "weight_matrices": wm,
           "identity_vs_archived_xb": identity, "B_native": b_meta,
           "base_state": {"canonical_sha256": base_canon, "date": v.strftime("%Y%m%dT%H%M%S"),
                          "previous_frame": "ARCO t−6 on N320 (frame index 0 of base_state)", "current_frame": "native B(t) on N320 (frame index 1)"},
           "arms": arms_out, "writeback": wb_out, "zero_writeback_control": zero_rec, "restart_control": restart_info,
           "trajectory_equivalence": equiv,
           "n_forwards_arms": sum(td["n_yields"] for v_ in arms_out.values() for td in v_["trajectories"].values()),
           "n_forwards_total": sum(td["n_yields"] for v_ in arms_out.values() for td in v_["trajectories"].values()) + (zero_rec["n_yields"] if zero_rec else 0) + (4 if equiv else 0) + 1,
           "wall_seconds": round(time.time() - t_all, 1), "load_seconds": load_s, "device": dev_info, "env": _env(),
           "binding_audit": binding.audit, "ok": bool(identity["ok"]), "reasons": [] if identity["ok"] else [f"D(B) identity/E-v2 main exceedances ({identity['n_main']})"]}
    RX.atomic_json(out / f"trajectory_record_{cycle}.json", rec)
    print("TRAJ_DONE", json.dumps({"cycle": cycle, "scope": scope, "ok": rec["ok"], "forwards": rec["n_forwards_total"], "wall_s": rec["wall_seconds"]}), flush=True)
    return 0 if rec["ok"] else 1


def cmd_restart(a) -> int:
    cycle = a.cycle; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t_all = time.time()
    RX.require_run_id(); dev_info = RX.device_guard()
    cfg = RX.cycle_by_id(cycle); v = pd.Timestamp(cfg["valid_utc"].replace("Z", ""))
    lock = RX.read_json(Path(a.lock) if a.lock else (RX.RUN_DIR / "prereg/input_lock.json"))
    binding = BX.R2ExtBinding("r2ext_forecast_context", lock=lock, run_dir=RX.RUN_DIR)
    st, date_iso = _load_state_checked(Path(a.state), a.state_sha)
    if date_iso != v.strftime("%Y%m%dT%H%M%S"):
        raise BX.ContentError(f"restart state date {date_iso} != cycle t {v}")
    runner, z_in, z_025, wm, load_s, ckpt_path, ckpt_sha = _load_aifs_runtime(binding, cycle)
    tr = _trajectory_fields(runner, v, st, z_025, cycle=cycle, arm="BG_restart", rep=1, out_dir=out)
    rec = {"schema": "research_v2_r2_ext.trajectory_restart/1", "cycle": cycle, "valid_utc": cfg["valid_utc"],
           "state_file": str(Path(a.state).resolve()), "state_sha256": a.state_sha, "state_date": date_iso,
           "checkpoint": {"path": ckpt_path, "sha256": ckpt_sha}, "weight_matrices": wm,
           "leads_forecast_h": list(RX.LEADS_FORECAST), "trajectory": tr,
           "wall_seconds": round(time.time() - t_all, 1), "load_seconds": load_s, "device": dev_info, "env": _env(),
           "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "ok": True, "new_process_pid": os.getpid(),
           "binding_audit": binding.audit}
    RX.atomic_json(out / f"restart_{cycle}.json", rec)
    print("RESTART_DONE", json.dumps({"cycle": cycle, "yields": tr["n_yields"], "wall_s": rec["wall_seconds"], "pid": os.getpid()}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("trajectory")
    f.add_argument("--cycle", required=True); f.add_argument("--out", required=True); f.add_argument("--delta-manifest", required=True)
    f.add_argument("--delta-manifest-sha", default=None); f.add_argument("--scope", default="formal", choices=("formal", "diag"))
    f.add_argument("--lock", default=None)
    r = sub.add_parser("restart")
    r.add_argument("--cycle", required=True); r.add_argument("--out", required=True); r.add_argument("--state", required=True)
    r.add_argument("--state-sha", required=True); r.add_argument("--lock", default=None)
    a = ap.parse_args()
    return cmd_trajectory(a) if a.cmd == "trajectory" else cmd_restart(a)


if __name__ == "__main__":
    sys.exit(main())
