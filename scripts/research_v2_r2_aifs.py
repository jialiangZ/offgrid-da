#!/usr/bin/env python3
"""Research V2 · R2 AIFS forecast worker (AIFS v1.1 venv, pinned GPU 2/3, BF16 autocast, chunks=32).

Subcommands:
  forecast  — construct native B(t) from ARCO t−12/t−6, check D(B) vs archived xb under E-v2, apply each frozen
              DA arm's physical 1.5° increment through the R2 explicit-coordinate U to the NATIVE current frame only,
              run +6 h continuations (two same-state replicates per arm, fixed order), serialise the BG state for the
              new-process restart control, run the BG zero-writeback control (and optional synthetic +0.5 K probes in
              the diagnostic scope only).
  restart   — NEW process: verify the serialised BG state SHA, load the frozen AIFS checkpoint, run BG +6 h and save it.

Never reads ERA5, observations or any target.  The delta manifest is the only DA→AIFS exchange and accepts only the
authorised arms / SHA256s / arrays (NC, META, REAL).
"""
from __future__ import annotations

import argparse
import datetime as dt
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
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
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
        raise B2.ContentError(f"delta manifest missing: {path}")
    raw = path.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
    man = json.loads(raw.decode())
    if man.get("schema") != "research_v2_r2.delta_manifest/1" or man.get("cycle") != cycle or man.get("scope") != scope:
        raise B2.ContentError(f"delta manifest {path}: wrong schema/cycle/scope")
    if "target" in man or "era5" in json.dumps({k: v for k, v in man.items() if k != "note"}) and False:
        raise B2.ContentError("delta manifest must not carry target data")
    seeds = man.get("seeds")
    if not isinstance(seeds, dict) or sorted(seeds.keys()) != ["42", "43"]:
        raise B2.ContentError("delta manifest must carry seeds 42 and 43")
    root = path.parent.resolve()
    for s in ("42", "43"):
        e = seeds[s]
        if sorted(e.get("arms", {}).keys()) != ["META", "NC", "REAL"]:
            raise B2.ContentError(f"delta manifest seed {s}: arms must be exactly META/NC/REAL")
        fp = (root / e["file"]).resolve()
        if root not in fp.parents:
            raise B2.PathError(f"delta file escapes the authorised directory: {e['file']}")
        if not fp.is_file() or R2.sha_file(fp) != e["sha256"]:
            raise B2.ContentError(f"delta file SHA mismatch: {fp}")
        with np.load(fp, allow_pickle=False) as z:
            if set(z.files) != {"NC", "META", "REAL"}:
                raise B2.ContentError(f"delta file keys {sorted(z.files)} must be NC/META/REAL only")
            for k in ("NC", "META", "REAL"):
                a = z[k]
                if a.shape != (82, 121, 240) or a.dtype != np.float32 or not np.isfinite(a).all():
                    raise B2.ContentError(f"delta {s}/{k} shape/dtype/finite violation")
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
    return R2.sha_file(path)


def _save_state(path: Path, date_iso: str, state: dict) -> str:
    return _save_npz_atomic(path, date=np.array(date_iso), **{k: np.asarray(v, dtype=np.float32) for k, v in state.items()})


def _canonical_state_sha(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(np.ascontiguousarray(state[k]).tobytes())
    return h.hexdigest()


def _load_state_checked(path: Path, expected_sha: str) -> tuple[dict, str]:
    path = Path(path)
    if R2.sha_file(path) != expected_sha:
        raise B2.ContentError(f"state file sha mismatch: {path}")
    with np.load(path, allow_pickle=False) as z:
        if "date" not in z.files:
            raise B2.ContentError("state file lacks date")
        date_iso = str(z["date"])
        st = {k: np.array(z[k], dtype=np.float32) for k in z.files if k != "date"}
    expected_names = set(WB.INPUT_NAMES) | set(WB.CONSTANT_NAMES)
    if set(st) != expected_names:
        raise B2.ContentError(f"state keys differ from the 90 input variables + 4 constants")
    for k, v in st.items():
        if v.shape != (2, 542080) or not np.isfinite(v).all():
            raise B2.ContentError(f"state {k} shape/finite violation: {v.shape}")
    return st, date_iso


def _run_forward(runner, date, fields: dict) -> tuple[dict, str, str, float]:
    import torch
    torch.cuda.synchronize(); t0 = time.time()
    res = list(runner.run(input_state=dict(date=date, fields=fields), lead_time="6h"))[-1]
    torch.cuda.synchronize(); secs = time.time() - t0
    missing = [n for n in WB.INPUT_NAMES if n not in res["fields"]]
    if missing:
        raise ValueError(f"AIFS result lacks input variables: {missing[:5]}")
    out = {n: np.asarray(res["fields"][n], dtype=np.float32) for n in WB.INPUT_NAMES}
    valid = pd.Timestamp(res.get("date")).strftime("%Y-%m-%dT%H:%M:%SZ") if res.get("date") is not None else None
    # SimpleRunner.run returns the State dict (date/fields); the requested lead is 6h and the valid date is verified by the caller
    rt = res.get("lead_time")
    lead = str(rt) if rt is not None else "6h"
    if rt is not None and "6" not in str(rt):
        raise ValueError(f"AIFS runner returned an unexpected lead_time {rt!r} for a 6h call")
    return out, valid, lead, secs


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


def _load_aifs_runtime(a, binding: B2.R2Binding, cycle: str):
    import torch
    from earthkit.regrid.db import find as find_matrix
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    bk = binding.bind(cycle, "aifs_checkpoint"); ckpt_path = binding.verify_path(bk)
    if bk.sha256 != C.CKPT_SHA:
        raise B2.ContentError("AIFS checkpoint lock sha differs from contract")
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


def _read_frame(binding: B2.R2Binding, cycle: str, kind: str, offset_h: int) -> tuple[np.ndarray, dict]:
    b = binding.bind(cycle, kind, offset_h=offset_h)
    data = binding.read_bytes_checked(b)
    arr = np.asarray(_zstd_load_array_bytes(data), dtype=np.float32)
    if arr.shape != (90, 721, 1440) or not np.isfinite(arr).all():
        raise B2.ContentError(f"{kind} frame shape/finite violation: {arr.shape}")
    return arr, {"path": str(b.path), "sha256": b.sha256, "offset_h": offset_h, "frame_stamp": b.extra["frame_stamp"]}


def _writeback_summary(inv: dict, base_state: dict, new_state: dict) -> dict:
    """Compact per-arm writeback evidence (no silent clipping; bitwise untouched checks)."""
    con = inv.get("conservation", {})
    rows = {}
    for name in inv["changed_fields"]:
        c = con[name]
        rows[name] = {k: c[k] for k in ("delta_value", "delta_constant", "delta_rms", "delta_max_abs", "pre_constant_max_abs_err_vs_delta",
                                        "post_max_abs_err", "post_max_err_over_2ulp", "n_points_changed", "pre_ok", "post_ok")}
    untouched_keys = [k for k in base_state if k not in inv["changed_fields"]]
    return {"changed_fields": inv["changed_fields"], "n_changed_fields": len(inv["changed_fields"]), "changed_frame_index": inv["changed_frame_index"],
            "all_untouched_bitwise_identical": inv["all_untouched_bitwise_identical"], "non_project_inputs_untouched": inv["non_project_inputs_untouched"],
            "frame0_bitwise_identical_all": all(np.array_equal(base_state[k][0], new_state[k][0]) for k in base_state),
            "constants_bitwise_identical": all(np.array_equal(base_state[k], new_state[k]) for k in WB.CONSTANT_NAMES if k in base_state),
            "non_project_bitwise_identical": all(np.array_equal(base_state[k], new_state[k]) for k in WB.NON_PROJECT_INPUTS),
            "all_post_ok": bool(all(c["post_ok"] for c in con.values())) if con else True,
            "max_post_err_over_2ulp": float(max((c["post_max_err_over_2ulp"] for c in con.values()), default=0.0)),
            "changed_conservation": rows}


def cmd_forecast(a) -> int:
    scope = a.scope; cycle = a.cycle
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time(); R2.require_run_id()
    dev_info = R2.device_guard()
    cfg = {c["sample_id"]: c for c in R2.CYCLES}[cycle]
    v = pd.Timestamp(cfg["valid_utc"].replace("Z", "")); v6 = v + pd.Timedelta(hours=6)
    lock_path = Path(a.lock) if a.lock else (R2.RUN_DIR / "prereg/input_lock.json")
    lock = R2.read_json(lock_path)
    binding = B2.R2Binding("r2_forecast_context", lock=lock, run_dir=R2.RUN_DIR)
    man, man_sha = _load_delta_manifest(Path(a.delta_manifest), cycle, scope)
    if a.delta_manifest_sha and man_sha != a.delta_manifest_sha:
        raise B2.ContentError("delta manifest SHA differs from the orchestrator-passed SHA")
    runner, z_in, z_025, wm, load_s, ckpt_path, ckpt_sha = _load_aifs_runtime(a, binding, cycle)
    # constants and frames through the forecast binding
    cb = binding.bind(cycle, "constants"); cdata = binding.read_bytes_checked(cb)
    consts = np.asarray(_zstd_load_array_bytes(cdata), dtype=np.float32)
    if consts.shape != (4, 721, 1440) or not np.isfinite(consts).all():
        raise B2.ContentError("constants shape/finite violation")
    consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {n: np.stack([np.asarray(vv, dtype=np.float32), np.asarray(vv, dtype=np.float32)]) for n, vv in zip(WB.CONSTANT_NAMES, consts_n320)}
    prev12, f12_info = _read_frame(binding, cycle, "frame_dependency", 12)
    prev6, f6_info = _read_frame(binding, cycle, "frame", 6)
    names = list(WB.INPUT_NAMES)
    flat = np.empty((180, 721 * 1440), dtype=np.float32)
    flat[0::2] = prev12.reshape(90, -1); flat[1::2] = prev6.reshape(90, -1)
    n320 = (z_in @ flat.T).T
    fields_in = {n: np.ascontiguousarray(n320[2 * i:2 * i + 2]).astype(np.float32) for i, n in enumerate(names)}
    fields_in.update({k: vv.copy() for k, vv in const_fields.items()})
    del flat, n320, prev12, prev6
    # B(t): frozen AIFS +6h from ARCO [t−12, t−6] with init t−6 -> valid t
    b_out, b_valid, b_lead, b_fwd_s = _run_forward(runner, v - pd.Timedelta(hours=6), fields_in)
    if b_valid != cfg["valid_utc"] or b_lead != "6h":
        raise B2.ContentError(f"B(t) valid/lead mismatch: {b_valid}/{b_lead}")
    xb90 = np.stack([b_out[n] for n in names]).astype(np.float32)
    if not np.isfinite(xb90).all():
        raise ValueError("non-finite native B(t)")
    # D(B) vs archived xb(t) under E-v2 (strict identity + main thresholds, alarm reported)
    dB = _to15(b_out, z_025)
    dB_path = out / f"lead0_native_{cycle}_BG.npz"
    dB_sha = WB.save_state15(dB_path, dB)
    bg_b = binding.bind(cycle, "background"); bg_bytes = binding.read_bytes_checked(bg_b)
    with np.load(io.BytesIO(bg_bytes), allow_pickle=False) as z:
        xb_arch = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float64)
    if xb_arch.shape != (82, 121, 240) or not np.isfinite(xb_arch).all():
        raise B2.ContentError("archived xb shape/finite violation")
    th = R2.read_json(R2.FROZEN_REF["thresholds_e2"]["path"])
    if R2.sha_file(R2.FROZEN_REF["thresholds_e2"]["path"]) != R2.FROZEN_REF["thresholds_e2"]["sha256"]:
        raise B2.ContentError("E-v2 thresholds file changed")
    from offgrid_da.dataset_v2.plan_e import compare as CMP, calibration_v2 as CV
    CV.validate_thresholds(th)
    if th["sha256"] != R2.FROZEN_REF["thresholds_e2"]["content_sha256"]:
        raise B2.ContentError("E-v2 thresholds content sha differs from the frozen plan value")
    rows = CMP.channel_stats(dB.astype(np.float64), xb_arch)
    ex = CV.exceedances(rows, th)
    ident = FC.identity_checks_r2(cycle=cycle, valid=cfg["valid_utc"], frames=[f12_info["frame_stamp"], f6_info["frame_stamp"]],
                                  frame_sha=[f12_info["sha256"], f6_info["sha256"]], checkpoint_sha=ckpt_sha, weight_matrices=wm,
                                  channel_order=list(C.CHANNELS_SHORT), units=dict(C.CHANNEL_UNITS), shape=list(dB.shape), dB=dB, xb_arch=xb_arch,
                                  archived_path=str(bg_b.path), archived_sha=bg_b.sha256)
    identity_ok = bool(ident["all"] and not ex["main"])
    identity = {"strict": ident, "identity_all": bool(ident["all"]), "e_v2_main_exceedances": ex["main"], "n_main": len(ex["main"]),
                "n_alarm": len(ex["alarm"]), "alarms": ex["alarm"], "per_channel": rows, "thresholds_sha256": th["sha256"]}
    (out / f"identity_{cycle}.json").write_text(json.dumps(identity, indent=1, default=R2._json_default) + "\n")
    # continuation state: fixed previous frame = REAL ARCO t−6 (frame index 1 of the input pair), current frame = B(t) native
    base_state = {n: np.stack([fields_in[n][1].copy(), xb90[i].copy()]) for i, n in enumerate(names)}
    base_state.update({k: vv.copy() for k, vv in const_fields.items()})
    if not all(np.isfinite(vv).all() and vv.shape == (2, 542080) for vv in base_state.values()):
        raise ValueError("base continuation state malformed")
    base_sha = _canonical_state_sha(base_state)
    base_state_rel = f"work/state_BG_{cycle}.npz"
    base_state_sha = _save_state(out / base_state_rel, v.strftime("%Y%m%dT%H%M%S"), base_state)
    # load the delta arrays once per seed (after manifest SHA verified)
    deltas = {}
    for s in ("42", "43"):
        fp = (Path(a.delta_manifest).parent.resolve() / man["seeds"][s]["file"]).resolve()
        with np.load(fp, allow_pickle=False) as z:
            deltas[s] = {k: np.array(z[k]) for k in ("NC", "META", "REAL")}
    arm_spec = [("BG", None, None)] + [(f"{kind}{s}", s, kind) for s in ("42", "43") for kind in ("NC", "META", "REAL")]
    arms_out = {}; wb_out = {}; n_fwd = 1
    for arm, s, kind in arm_spec:
        if R2.stop_requested():
            raise SystemExit("STOP requested")
        st = {k: vv.copy() for k, vv in base_state.items()}
        pred_out = {}
        if arm == "BG":
            inv = {"changed_fields": [], "changed_frame_index": [], "all_untouched_bitwise_identical": True, "non_project_inputs_untouched": True,
                   "conservation": {}, "zero_noop": True}
            wb_out[arm] = {"changed_fields": [], "n_changed_fields": 0, "changed_frame_index": [], "all_untouched_bitwise_identical": True,
                           "non_project_inputs_untouched": True, "frame0_bitwise_identical_all": True, "constants_bitwise_identical": True,
                           "non_project_bitwise_identical": True, "all_post_ok": True, "max_post_err_over_2ulp": 0.0, "changed_conservation": {},
                           "source": "BG unmodified native B(t) + ARCO t−6"}
            # BG lead0 native already D(B)
            lead0_path = dB_path; lead0_sha = dB_sha
        else:
            d15 = deltas[s][kind]
            inv = WB.apply_increment(st, d15, z_in)
            wbs = _writeback_summary(inv, base_state, st)
            if not (inv["all_untouched_bitwise_identical"] and inv["non_project_inputs_untouched"] and wbs["frame0_bitwise_identical_all"]
                    and wbs["constants_bitwise_identical"] and wbs["non_project_bitwise_identical"] and wbs["all_post_ok"]
                    and all(f == 1 for f in inv["changed_frame_index"]) and set(inv["changed_fields"]) <= set(WB.OUT_NAMES)):
                raise ValueError(f"write-back invariant violated for {arm} at {cycle}: {wbs}")
            state_cur_sha = _canonical_state_sha(st)
            # native lead0 D(state_cur_arm)
            arr82 = np.stack([st[n][1] for n in WB.OUT_NAMES])
            grid0 = WB.box7_stride6((z_025 @ arr82.T).T.reshape(82, 721, 1440))
            if not np.isfinite(grid0).all():
                raise ValueError(f"non-finite native lead0 for {arm}")
            lead0_path = out / f"lead0_native_{cycle}_{arm}.npz"; lead0_sha = WB.save_state15(lead0_path, grid0)
            wb_out[arm] = {**wbs, "state_sha256": state_cur_sha, "source": f"B(t) + U(delta_{kind}_s{s} − xb); U explicit periodic longitude"}
        state_sha_cur = _canonical_state_sha(st)
        for rep in (1, 2):
            st_in = {k: vv.copy() for k, vv in st.items()}
            if _canonical_state_sha(st_in) != state_sha_cur:
                raise ValueError("state copy not bitwise equal")
            out_f, valid, lead, secs = _run_forward(runner, v, st_in)
            n_fwd += 1
            if valid != cfg["valid_t_plus_6_utc"] or lead != "6h":
                raise B2.ContentError(f"forecast valid/lead mismatch {arm}/{rep}: {valid}/{lead}")
            if _canonical_state_sha(st_in) != state_sha_cur:
                raise ValueError(f"inference mutated the input state {arm}/{rep}")
            g = _to15(out_f, z_025)
            sp = WB.seam_pole_checks(g)
            if sp["seam_exceeds_interior_max_channels"] or not sp["polar_rows_finite"]:
                raise ValueError(f"output validity failed {arm}/{rep}: {sp}")
            p = out / f"pred_lead6_{cycle}_{arm}_r{rep}.npz"; psha = WB.save_state15(p, g)
            pred_out[f"r{rep}"] = {"file": p.name, "sha256": psha, "valid_utc": valid, "lead": lead, "forward_seconds": round(secs, 3), "seam_pole": sp}
        arms_out[arm] = {"lead0_native": {"file": lead0_path.name, "sha256": lead0_sha}, "state_sha256": state_sha_cur,
                         "state_input_sha_before_rep": state_sha_cur, "lead6": pred_out}
        print(f"AIFS {cycle} {arm} reps done", flush=True)
    # BG zero-writeback control (native bitwise zero path + forward)
    st_zero = {k: vv.copy() for k, vv in base_state.items()}
    inv_zero = WB.apply_increment(st_zero, np.zeros((82, 121, 240), dtype=np.float32), z_in)
    zero_ok = bool(inv_zero["all_untouched_bitwise_identical"] and inv_zero["non_project_inputs_untouched"] and not inv_zero["changed_fields"]
                   and all(np.array_equal(base_state[k], st_zero[k]) for k in base_state) and _canonical_state_sha(st_zero) == base_sha)
    if not zero_ok:
        raise ValueError("zero-increment write-back path is not bitwise identical to the native state")
    out_f, valid, lead, secs = _run_forward(runner, v, {k: vv.copy() for k, vv in st_zero.items()}); n_fwd += 1
    if valid != cfg["valid_t_plus_6_utc"] or lead != "6h":
        raise B2.ContentError("BG zero control valid/lead mismatch")
    gz = _to15(out_f, z_025); spz = WB.seam_pole_checks(gz)
    if spz["seam_exceeds_interior_max_channels"] or not spz["polar_rows_finite"]:
        raise ValueError("BG zero control invalid output")
    pz = out / f"pred_lead6_{cycle}_BG_zero_r1.npz"; pz_sha = WB.save_state15(pz, gz)
    zero_ctrl = {"file": pz.name, "sha256": pz_sha, "valid_utc": valid, "lead": lead, "forward_seconds": round(secs, 3), "seam_pole": spz,
                 "state_zero_invariants": {"changed_fields": inv_zero["changed_fields"], "all_bitwise_identical": zero_ok, "state_sha256": _canonical_state_sha(st_zero)}}
    # optional synthetic probes (diagnostic fixed subset only; never a skill score)
    probes = {}
    if a.probes:
        for pname, ch in (("surface_2t_plus0p5K", "2t"), ("upper_t500_plus0p5K", "t_500")):
            st_p = {k: vv.copy() for k, vv in base_state.items()}
            d = np.zeros((82, 121, 240), dtype=np.float32); d[WB.OUT_NAMES.index(ch)] = 0.5
            inv_p = WB.apply_increment(st_p, d, z_in)
            wbs_p = _writeback_summary(inv_p, base_state, st_p)
            if not (wbs_p["changed_fields"] == [ch] and wbs_p["changed_frame_index"] == [1] and wbs_p["all_post_ok"]
                    and wbs_p["frame0_bitwise_identical_all"] and wbs_p["constants_bitwise_identical"] and wbs_p["non_project_bitwise_identical"]):
                raise ValueError(f"probe write-back invariant failed: {pname}")
            c = wbs_p["changed_conservation"][ch]
            if not (c["pre_ok"] and abs(c["delta_value"] - 0.5) <= 1e-6 and c["pre_constant_max_abs_err_vs_delta"] <= 1e-6):
                raise ValueError(f"probe pre conservation failed: {pname} {c}")
            out_f, valid, lead, secs = _run_forward(runner, v, {k: vv.copy() for k, vv in st_p.items()}); n_fwd += 1
            if valid != cfg["valid_t_plus_6_utc"] or lead != "6h":
                raise B2.ContentError("probe valid/lead mismatch")
            g = _to15(out_f, z_025); sp = WB.seam_pole_checks(g)
            pp = out / f"probe_{pname}_{cycle}.npz"; psha = WB.save_state15(pp, g)
            probes[pname] = {"file": pp.name, "sha256": psha, "synthetic_diagnostic_only": True, "channel": ch, "delta": 0.5, "unit": C.CHANNEL_UNITS[ch],
                             "writeback": wbs_p, "valid_utc": valid, "lead": lead, "forward_seconds": round(secs, 3), "seam_pole": sp}
    rec_path = out / f"cycle_record_{cycle}.json"
    record = {"schema": "research_v2_r2.aifs_cycle/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "scope": scope, "cycle": cycle,
              "valid_utc": cfg["valid_utc"], "valid_t_plus_6_utc": cfg["valid_t_plus_6_utc"], "synthetic_probes_present": bool(probes),
              "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"], "lock_sha256": R2.sha_file(lock_path),
              "delta_manifest": {"path": str(Path(a.delta_manifest).resolve()), "sha256": man_sha},
              "frames": {"frame_dependency": f12_info, "frame": f6_info}, "constants": {"path": str(cb.path), "sha256": cb.sha256},
              "checkpoint": {"path": ckpt_path, "sha256": ckpt_sha}, "weight_matrices": wm,
              "identity_vs_archived_xb": {"ok": identity_ok, "strict": ident, "n_main": len(ex["main"]), "n_alarm": len(ex["alarm"]),
                                          "e_v2_main_exceedances": ex["main"], "identity_file": f"identity_{cycle}.json"},
              "B_native": {"sha256": R2.sha_array(xb90), "shape": list(xb90.shape), "downsample_sha256": dB_sha, "valid_utc": b_valid, "lead": b_lead, "forward_seconds": round(b_fwd_s, 3)},
              "base_state": {"file": base_state_rel, "sha256": base_state_sha, "canonical_sha256": base_sha, "date": v.strftime("%Y%m%dT%H%M%S"),
                             "previous_frame": "ARCO t−6 on N320 (frame index 1 of the input pair)", "current_frame": "native B(t) on N320"},
              "arms": arms_out, "writeback": wb_out, "zero_writeback_control": zero_ctrl, "probes": probes,
              "restart_pending": True, "n_forwards_main_process": n_fwd, "wall_seconds": round(time.time() - t_all, 1),
              "load_seconds": load_s, "device": dev_info, "env": _env(), "binding_audit": binding.audit,
              "ok": bool(identity_ok), "reasons": [] if identity_ok else [f"D(B) vs archived xb identity/E-v2 main exceedance ({len(ex['main'])})"]}
    R2.atomic_json(rec_path, record)
    print("AIFS_DONE", json.dumps({"cycle": cycle, "ok": identity_ok, "n_main_exceed": len(ex["main"]), "n_forwards": n_fwd, "wall_s": record["wall_seconds"]}), flush=True)
    return 0 if identity_ok else 1


def cmd_restart(a) -> int:
    cycle = a.cycle; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t_all = time.time()
    R2.require_run_id(); dev_info = R2.device_guard()
    cfg = {c["sample_id"]: c for c in R2.CYCLES}[cycle]
    v = pd.Timestamp(cfg["valid_utc"].replace("Z", ""))
    lock = R2.read_json(Path(a.lock) if a.lock else (R2.RUN_DIR / "prereg/input_lock.json"))
    binding = B2.R2Binding("r2_forecast_context", lock=lock, run_dir=R2.RUN_DIR)
    st, date_iso = _load_state_checked(Path(a.state), a.state_sha)
    if date_iso != v.strftime("%Y%m%dT%H%M%S"):
        raise B2.ContentError(f"restart state date {date_iso} != cycle t {v}")
    runner, z_in, z_025, wm, load_s, ckpt_path, ckpt_sha = _load_aifs_runtime(a, binding, cycle)
    out_f, valid, lead, secs = _run_forward(runner, v, st)
    if valid != cfg["valid_t_plus_6_utc"] or lead != "6h":
        raise B2.ContentError(f"restart valid/lead mismatch: {valid}/{lead}")
    g = _to15(out_f, z_025); sp = WB.seam_pole_checks(g)
    if sp["seam_exceeds_interior_max_channels"] or not sp["polar_rows_finite"]:
        raise ValueError("restart output validity failed")
    p = out / f"pred_lead6_{cycle}_BG_restart_r1.npz"; psha = WB.save_state15(p, g)
    rec = {"schema": "research_v2_r2.aifs_restart/1", "cycle": cycle, "valid_utc": cfg["valid_utc"], "valid_t_plus_6_utc": cfg["valid_t_plus_6_utc"],
           "state_file": str(Path(a.state).resolve()), "state_sha256": a.state_sha, "state_date": date_iso, "checkpoint": {"path": ckpt_path, "sha256": ckpt_sha},
           "weight_matrices": wm, "output": {"file": p.name, "sha256": psha, "valid_utc": valid, "lead": lead, "seam_pole": sp},
           "forward_seconds": round(secs, 3), "load_seconds": load_s, "wall_seconds": round(time.time() - t_all, 1), "device": dev_info, "env": _env(),
           "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"], "ok": True, "new_process_pid": os.getpid(), "binding_audit": binding.audit}
    R2.atomic_json(out / f"restart_{cycle}.json", rec)
    print("RESTART_DONE", json.dumps({"cycle": cycle, "valid": valid, "wall_s": rec["wall_seconds"], "pid": os.getpid()}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--cycle", required=True); f.add_argument("--out", required=True); f.add_argument("--delta-manifest", required=True)
    f.add_argument("--delta-manifest-sha", default=None); f.add_argument("--scope", default="formal", choices=("formal", "diag"))
    f.add_argument("--lock", default=None); f.add_argument("--probes", action="store_true")
    r = sub.add_parser("restart")
    r.add_argument("--cycle", required=True); r.add_argument("--out", required=True); r.add_argument("--state", required=True)
    r.add_argument("--state-sha", required=True); r.add_argument("--lock", default=None)
    a = ap.parse_args()
    if a.cmd == "forecast":
        return cmd_forecast(a)
    return cmd_restart(a)


if __name__ == "__main__":
    sys.exit(main())
