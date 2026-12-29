#!/usr/bin/env python3
"""Research V2 · R2.5 DA analysis process (reuses frozen R2 candidate/context contract on independent run root) (repo venv, pinned GPU 2/3, eval/no_grad).

Reads ONLY context artefacts through R2ExtBinding("r2ext_da_context"): V1 assembled background at t, V1.0.1 context views
(METAR/ACARS/Drifter, t−6h<obs≤t, receipt≤t+30min), and frozen candidate weights/statistics/static.  NEVER reads ERA5,
raw forecast frames or targets.  Computes archived-xb analysis fields xc / xmeta / xreal (physical 1.5° 82ch) and the
native-writeback increments delta_arm = x_arm − xb for the frozen dual-seed candidates.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_5 import actions as AC  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def _save_npz(path: Path, **arrays) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".npz.tmp", dir=path.parent); os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return RX.sha_file(path)


def _save_npz_compressed(path: Path, **arrays) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent); os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return RX.sha_file(path)


def _load_bg_bytes(data: bytes, path: str) -> np.ndarray:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if not {"latitude", "longitude", "pressure_hpa", "surface", "level"} <= set(z.files):
            raise BX.ContentError(f"{path}: not a V1 background state")
        if not (np.array_equal(z["latitude"], np.linspace(90, -90, 121)) and np.array_equal(z["longitude"], np.arange(240) * 1.5)
                and np.array_equal(z["pressure_hpa"], C.PRESSURES)):
            raise BX.ContentError(f"{path}: background coordinates differ")
        bg = np.concatenate([z["surface"][:, 0], z["level"].reshape(78, 121, 240)]).astype(np.float32)
    if bg.shape != (82, 121, 240) or not np.isfinite(bg).all():
        raise BX.ContentError(f"{path}: background shape {bg.shape} or non-finite")
    return bg


def _load_obs_stats(data: bytes, seed: int) -> dict:
    st = json.loads(data.decode())
    if st.get("schema") != "research_v2_r1b.obs_stats/1" or st.get("seed") != seed or st.get("heldout_included") is not False or st.get("n_cycles") != 288:
        raise PermissionError(f"obs stats for seed {seed} are not the locked 288-cycle train-only record")
    if D.obs_stats_sha(st) != st.get("sha256") or st.get("sha256") != RX.CANDIDATES[seed]["obs_stats"]["content_sha256"]:
        raise PermissionError(f"obs stats content sha mismatch for seed {seed}")
    if st.get("required_support_missing"):
        raise PermissionError("obs stats has required support missing")
    return st


def load_u(binding: BX.R2ExtBinding, seed: int, kind: str, static: ST.StaticFields, obs_stats: dict, device) -> tuple[M.ObsIncrement, dict]:
    p, sha = binding.frozen_path_verified(f"{kind.lower()}_{seed}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck.get("seed") != seed or ck.get("mode") != kind:
        raise PermissionError(f"checkpoint {p} seed/mode {ck.get('seed')}/{ck.get('mode')} != {seed}/{kind}")
    if "ema" not in ck or "shadow" not in ck["ema"]:
        raise PermissionError(f"checkpoint {p} lacks the EMA shadow selection weights")
    st = ST.decade_stats()
    u = M.ObsIncrement(static.raw, obs_stats, seed, st["mean"], st["std"]).to(device)
    u.load_state_dict({k: v.clone() for k, v in ck["ema"]["shadow"].items()}, strict=True)
    u.eval()
    for p_ in u.parameters():
        p_.requires_grad_(False)
    return u, {"path": str(p), "sha256": sha, "step": int(ck.get("step", 0)), "best_step": int(ck.get("best_step", -1)),
               "best_score_recorded": float(ck["best"]) if "best" in ck else None, "mode": ck.get("mode"), "seed": ck.get("seed"),
               "n_u_tensors": len(ck["ema"]["shadow"]), "params": int(sum(x.numel() for x in u.parameters()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=(42, 43))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock", default=None)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--scope", default="formal", choices=("formal", "diag"))
    a = ap.parse_args()
    seed = int(a.seed); RX.require_run_id()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lock_path = Path(a.lock) if a.lock else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_path)
    t0 = time.time()
    dev_info = RX.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    det = TR.enable_deterministic()
    binding = BX.R25Binding("r25_da_context", lock=lock, run_dir=RX.RUN_DIR)
    stats = ST.decade_stats(); static = ST.StaticFields(); strata = static.strata()
    obs = _load_obs_stats(binding.frozen_bytes(f"obs_stats_{seed}"), seed)
    candidates = {k: RX.verify_candidate(seed, k) for k in ("A0", "META", "REAL")}
    obs_info = RX.verify_candidate(seed, "obs_stats")
    base_path, base_sha = binding.frozen_path_verified(f"a0_{seed}")
    base, base_info = B.load_a0_ema(seed, device, checkpoint_path=base_path)
    meta_u, meta_info = load_u(binding, seed, "META", static, obs, device)
    real_u, real_info = load_u(binding, seed, "REAL", static, obs, device)
    for u_ in (meta_u, real_u):
        if u_.obs_stats_sha256 != obs["sha256"]:
            raise PermissionError("U branch obs_stats binding mismatch")
    g = static.tensor().to(device)
    mean_t = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[None, :, None, None]
    std_t = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[None, :, None, None]
    ids = list(a.ids) if a.ids else list(RX.FIXED_IDS)
    valid_meta = {c["sample_id"]: c for c in RX.CYCLES}
    out.mkdir(parents=True, exist_ok=True)
    per = []; gpu_s = 0.0
    with torch.inference_mode():
        for ci, sid in enumerate(ids):
            if RX.stop_requested():
                raise SystemExit("STOP requested")
            c = valid_meta[sid]
            b = binding.bind(sid, "background")
            bg_bytes = binding.read_bytes_checked(b)
            bg = _load_bg_bytes(bg_bytes, str(b.path))
            toks = {}
            for src in X.SOURCES:
                kind = BX.VIEW_KIND_OF_SOURCE[src]
                vb = binding.bind(sid, kind); data = binding.read_bytes_checked(vb)
                z = np.load(io.BytesIO(data), allow_pickle=True)
                try:
                    toks[src] = OB.build_tokens(src, z, b.valid)
                finally:
                    z.close()
                if src == "metar" and ("station_name" in toks[src] or "station_gid" in toks[src]):
                    raise PermissionError("held-out identity leaked into context tokens")
            xb_norm = ST.normalize(bg, stats["mean"], stats["std"])
            if not np.isfinite(xb_norm).all():
                raise ValueError(f"non-finite normalised background at {sid}")
            x = torch.from_numpy(np.ascontiguousarray(xb_norm)).to(device)[None]
            torch.cuda.synchronize(); t1 = time.time()
            a0 = B.a0_forward(base, x, g)
            xc_norm = a0["xc_norm"]; xc_phys = xc_norm * std_t + mean_t
            prep = M.prepare_batch(toks, device, meta_u.static_raw, meta_u.q_unit)
            o_meta = meta_u(a0["features"], xc_norm, xc_phys, prep, "META")
            o_real = real_u(a0["features"], xc_norm, xc_phys, prep, "REAL")
            torch.cuda.synchronize(); gpu_s += time.time() - t1
            for name, o_ in (("META", o_meta), ("REAL", o_real)):
                if not torch.isfinite(o_["analysis"]).all():
                    raise ValueError(f"non-finite {name} analysis output at {sid}")
            phys = lambda t_: (t_ * std_t + mean_t)
            xc_p = phys(xc_norm)[0].detach().cpu().numpy().astype(np.float32)
            xm_p = phys(o_meta["analysis"])[0].detach().cpu().numpy().astype(np.float32)
            xr_p = phys(o_real["analysis"])[0].detach().cpu().numpy().astype(np.float32)
            if not all(np.isfinite(a_).all() and a_.shape == (82, 121, 240) for a_ in (xc_p, xm_p, xr_p)):
                raise ValueError(f"non-finite physical analysis at {sid}")
            # domain / physical-anomaly audit (never clip, never drop)
            rng = {ch: {"min": float(a_[MT.IDX[ch]].min()), "max": float(a_[MT.IDX[ch]].max())} for a_ in (xc_p, xm_p, xr_p) for ch in ("2t", "msl", "q_700", "q_925", "w_1000")}
            anomalies = []; mild = []
            for tag, a_ in (("NC", xc_p), ("META", xm_p), ("REAL", xr_p)):
                for ch in ("q_700", "q_925"):
                    arr = a_[MT.IDX[ch]]; qmin = float(arr.min()); nneg = int((arr < 0).sum())
                    if qmin < 0:
                        mild.append({"arm": tag, "channel": ch, "min_kg_per_kg": qmin, "n_negative_cells": nneg})
                    if qmin < -0.01:
                        anomalies.append(f"{tag}:{ch}:gross_negative_specific_humidity(min={qmin:.3e})")
                if float(a_[MT.IDX["msl"]].min()) < 5e4 or float(a_[MT.IDX["msl"]].max()) > 1.2e5:
                    anomalies.append(f"{tag}:msl_out_of_physical_range")
                if float(a_[MT.IDX["2t"]].min()) < 150.0 or float(a_[MT.IDX["2t"]].max()) > 350.0:
                    anomalies.append(f"{tag}:2t_out_of_physical_range")
            if anomalies:
                raise PermissionError(f"gross physical anomaly at {sid}: {anomalies}")
            bg64 = bg.astype(np.float64)
            xs = {"NC": xc_p, "META": xm_p, "REAL": xr_p}
            deltas = {k: (v_.astype(np.float64) - bg64).astype(np.float32) for k, v_ in xs.items()}
            for k, d_ in deltas.items():
                if not np.isfinite(d_).all():
                    raise ValueError(f"non-finite delta {k} at {sid}")
            # delta additivity identity in the float32 contract: delta_NC + (x_arm - x_NC) == delta_arm (= x_arm - xb)
            rel = {}
            for k in ("META", "REAL"):
                obs_k = xs[k].astype(np.float64) - xc_p.astype(np.float64)
                lhs = deltas["NC"].astype(np.float64) + obs_k
                rhs = deltas[k].astype(np.float64)
                diff = np.abs(lhs - rhs)
                tol = 2.0 * WB.ulp32(deltas[k]) + 2.0 * WB.ulp32(deltas["NC"])
                rel[k] = {"max_abs_diff": float(diff.max()), "max_diff_over_tol": float((diff / tol).max()), "ok": bool((diff <= tol).all())}
                if not rel[k]["ok"]:
                    raise ValueError(f"delta additivity violated for {k} at {sid}: {rel[k]}")
            # R2.5: explicit candidate increments on the physical 1.5° grid (c + sum alpha_j u_j)
            cand = AC.build_candidate_deltas(bg, xc_p, xr_p)
            checks = cand["checks"]
            if not checks.get("endpoint_tol_ok"):
                raise PermissionError(f"candidate endpoint contract failed at {sid} s{seed}: {checks}")
            cands = cand["candidates"]
            # physical check for every candidate analysis field (E5 must pass its pre-run physical check)
            phys = {}
            for act in RX.ACTION_ORDER:
                x_arch = AC.archived_field_from_delta(bg, cands[act])
                pc = AC.physical_check(x_arch, f"{sid}/s{seed}/{act}")
                phys[act] = pc
                if not pc["ok"]:
                    raise PermissionError(f"non-physical candidate {act} at {sid} s{seed}: {pc['gross']}")
                if act == "E5" and pc["gross"]:
                    raise PermissionError("E5 non-physical: STOP")
            dpath = out / f"candidates_{sid}_s{seed}.npz"
            dsha = _save_npz_compressed(dpath, NC=cands["E1"], META=deltas["META"], REAL=cands["E2"],
                                       E4=cands["E4"], E5=cands["E5"], E6=cands["E6"], E7=cands["E7"], E8=cands["E8"], E9=cands["E9"], P3=cands["P3"])
            # diag: archived lead0 bitwise equality vs old R2-ext archived fields (new DA deterministic reproduction)
            arch_cmp = None
            if sid in RX.DIAG_IDS:
                refs_all = RX.read_json(binding.frozen_path_verified("r2ext_da_refs")[0])
                ent = refs_all["formal"][f"{sid}|s{seed}"]["archived_lead0_file"]
                oldp = Path(ent["path"])
                if RX.sha_file(oldp) != ent["sha256"]:
                    raise PermissionError(f"old R2-ext archived lead0 sha mismatch: {oldp}")
                with np.load(oldp, allow_pickle=False) as zo:
                    old_arr = {k: np.ascontiguousarray(zo[k]) for k in ("NC", "META", "REAL")}
                arch_cmp = {k: {"bitwise_equal": bool(np.array_equal(old_arr[k], xs[k])),
                                "max_abs_diff": float(np.max(np.abs(old_arr[k].astype(np.float64) - xs[k].astype(np.float64))))}
                            for k in ("NC", "META", "REAL")}
                if not all(v["bitwise_equal"] for v in arch_cmp.values()):
                    raise PermissionError(f"new DA archived lead0 not bitwise equal old R2-ext at {sid} s{seed}: {arch_cmp}")
            tok_sum = OB.token_summary(toks)
            meta = {
                "sample_id": sid, "valid_utc": b.valid.strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": seed, "scope": a.scope,
                "candidates": {"A0": candidates["A0"], "META": candidates["META"], "REAL": candidates["REAL"], "obs_stats": obs_info,
                               "base_loaded": {k: base_info[k] for k in ("seed", "sha256", "base_state_sha256", "params", "step", "best_score_recorded")},
                               "META_u": meta_info, "REAL_u": real_info},
                "obs_stats": {"content_sha256": obs["sha256"], "ids_sha256": obs["ids_sha256"], "n_cycles": obs["n_cycles"]},
                "background": {"path": str(b.path), "sha256": b.sha256}, "candidate_delta_file": {"path": str(dpath), "sha256": dsha},
                "candidate_keys": ["NC", "META", "REAL", "E4", "E5", "E6", "E7", "E8", "E9", "P3"],
                "candidate_checks": checks, "candidate_physical_checks": phys, "archived_lead0_bitwise_vs_r2ext": arch_cmp,
                "delta_rms_by_channel": {k: np.sqrt(np.mean(v_.astype(np.float64) ** 2, axis=(1, 2))).astype(float).tolist() for k, v_ in deltas.items()},
                "delta_max_abs_by_channel": {k: np.max(np.abs(v_), axis=(1, 2)).astype(float).tolist() for k, v_ in deltas.items()},
                "delta_additivity": rel, "physical_range_key_channels": rng, "anomalies": anomalies, "mild_physical_anomalies_recorded_unclipped": mild,
                "physical_anomaly_note": "raw frozen candidate outputs never clipped; tiny negative q recorded; gross anomalies fail closed",
                "token_summary": tok_sum, "any_observation": bool(o_meta.get("any_observation")),
                "coverage": {s: float(prep[s].has_any.float().mean()) if prep[s].n else 0.0 for s in X.SOURCES},
                "source_status": {s: str(toks[s].get("status")) for s in X.SOURCES},
                "input_reads": [x_ for x_ in binding.audit if x_.get("sample_id") == sid],
                "device": dev_info, "code_sha256": RX.code_sha256()["sha256"], "at": RX.timestamp(),
            }
            RX.atomic_json(out / f"meta_{sid}_s{seed}.json", meta)
            per.append({"sample_id": sid, "meta": str(out / f"meta_{sid}_s{seed}.json"), "meta_sha256": RX.sha_file(out / f"meta_{sid}_s{seed}.json"),
                        "candidate_delta": str(dpath), "candidate_delta_sha256": dsha,
                        "candidate_checks": checks, "e5_physical_ok": bool(phys["E5"]["ok"]),
                        "delta_rms_T2M": float(np.sqrt(np.mean(deltas["REAL"][MT.IDX["2t"]].astype(np.float64) ** 2))),
                        "status": meta["source_status"], "n_tokens": {s: int(toks[s].get("n", 0)) for s in X.SOURCES}})
            print(f"DA s{seed} {ci + 1}/{len(ids)} {sid} gpu={gpu_s:.1f}s", flush=True)
    # save read audit and manifest
    audit_p = out / f"read_audit_s{seed}.jsonl"
    with audit_p.open("w") as f:
        for e in binding.audit:
            f.write(json.dumps(e, default=str) + "\n")
    manifest = {
        "schema": "research_v2_r2_5.da_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": a.scope, "seed": seed,
        "ids": ids, "n_cycles": len(ids), "git_head": RX.git_head(), "code_sha256": RX.code_sha256(), "at": RX.timestamp(),
        "lock_sha256": RX.sha_file(lock_path), "binding_purpose": "r25_da_context", "read_audit": str(audit_p), "read_audit_sha256": RX.sha_file(audit_p),
        "candidates": candidates, "obs_stats": obs_info, "base": base_info, "META_u": meta_info, "REAL_u": real_info,
        "static": {"standardized_sha256": static.standardized_sha256, "npz_sha256": static.npz_sha256},
        "stats": {"state_stats_sha256": stats["state_stats_sha256"], "loss_weights_sha256": stats["loss_weights_sha256"]},
        "cycles": per, "device": dev_info, "deterministic": det, "gpu_seconds_in_forward": round(gpu_s, 2), "wall_seconds": round(time.time() - t0, 1),
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__, "python": sys.version.split()[0], "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
    }
    RX.atomic_json(out / f"manifest_s{seed}.json", manifest)
    print("DA_DONE", json.dumps({"seed": seed, "cycles": len(per), "wall_s": manifest["wall_seconds"], "gpu_forward_s": round(gpu_s, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
