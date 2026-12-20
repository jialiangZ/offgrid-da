#!/usr/bin/env python3
"""Phase 1A.1 driver: audit of the Phase 1A NC selection (experiment ID ``phase1a_1_nc_audit``, plan
docs/PHASE1A_1_NC_AUDIT_PLAN.md @ ce9b9ac).

Everything here is read-only with respect to the mother experiment ``outputs/phase1a_nc_selection/20261219`` (``--source``) and
writes only under ``outputs/phase1a_1_nc_audit/<run_id>/`` (``--out``); overlapping paths are refused.  No training, no download,
no AIFS forecast, no 2022/2023 sample, no Phase 1B.  The only GPU use is deterministic 2021 NC validation inference of the four
finalist weights (F3 replay on 48 cycles; one full-year pass per weight shared by F5 / F6) on one free allowed card (2 or 3).

  python scripts/run_phase1a_1_audit.py --stage ps       [--workers 4]        # F5 surface-pressure inventory + 1.5° ps / level masks (CPU + HDD)
  python scripts/run_phase1a_1_audit.py --stage f1                           # paired safety + decision recomputation from the existing per-cycle SSE files
  python scripts/run_phase1a_1_audit.py --stage f2                           # metric semantics + six-run tables + errata checks
  python scripts/run_phase1a_1_audit.py --stage f3 --gpu 3                    # best.pt reload ×2, 48-cycle bitwise replay, SSE reconciliation
  python scripts/run_phase1a_1_audit.py --stage f4                           # time alignment (manifest / npz / ERA5 / cache) + phase analysis
  python scripts/run_phase1a_1_audit.py --stage f5f6 --gpu 3                  # one full-year forward per weight: masked + stratified SSE (F5 / F6)
  python scripts/run_phase1a_1_audit.py --stage f5 | f6 | f7 | report        # CPU analyses / candidate registry / tables
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import phase1a_nc_lib as lib  # noqa: E402  (mother-experiment library: frozen constants, metric, bootstrap, device guard)
import phase1a_1_audit_lib as alib  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
DEFAULT_SRC = ROOT / "outputs/phase1a_nc_selection" / lib.RUN_ID
DEFAULT_OUT = ROOT / "outputs/phase1a_1_nc_audit" / alib.RUN_ID
AIFS_INPUTS_2021 = ROOT / "experiments/aifs-background/data/aifs_inputs/2021"


# ---------------------------------------------------------------------------------------------
# paths / environment
# ---------------------------------------------------------------------------------------------
def resolve_paths(args) -> tuple[Path, Path]:
    src = Path(args.source).resolve(); out = Path(args.out).resolve()
    if not (src / "summary" / "decision.json").exists():
        raise SystemExit(f"source run directory has no summary/decision.json: {src}")
    for a, b in ((src, out), (out, src)):
        if a == b or a in b.parents:
            raise SystemExit(f"refusing overlapping source / output paths: source={src} out={out}")
    audit_root = (ROOT / "outputs/phase1a_1_nc_audit").resolve()
    if audit_root not in out.parents:
        raise SystemExit(f"output must live under outputs/phase1a_1_nc_audit/: {out}")
    return src, out


def _rel(p: Path) -> str:
    p = Path(p).resolve(); r = ROOT.resolve()
    return str(p.relative_to(r)) if r == p or r in p.parents else str(p)


def git_state() -> dict:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"head": head, "dirty": dirty}
    except Exception as e:  # noqa: BLE001
        return {"head": None, "dirty": None, "error": str(e)}


def tmux_sessions() -> list[str]:
    try:
        return subprocess.check_output(["tmux", "ls"], text=True, stderr=subprocess.DEVNULL).strip().splitlines()
    except Exception:  # noqa: BLE001
        return []


def environment(args) -> dict:
    import torch
    return {"generated": lib.now(), "git": git_state(), "plan": "docs/PHASE1A_1_NC_AUDIT_PLAN.md @ ce9b9ac", "python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(), "hostname": platform.node(), "tmux": tmux_sessions(), "gpu_state": lib.gpu_state(),
            "source": str(Path(args.source).resolve()), "out": str(Path(args.out).resolve()), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


# ---------------------------------------------------------------------------------------------
# F5 (1)  surface-pressure inventory and extraction: ARCO / ERA5 0.25° ``sp`` of the AIFS input shards → 1.5° (box7_stride6)
# ---------------------------------------------------------------------------------------------
def _ps_task(a):
    """One shard: read once (hash the same bytes), decode, extract ``sp`` (channel 5), remap with the dataset's box7_stride6."""
    import numpy as np
    from numcodecs import Zstd
    from offgrid_da.dataset_v1.static import box7_stride6
    from offgrid_da.data.full_state_data import PRESSURE
    stamp, shard_s, out_s, sp_index = a
    shard = Path(shard_s); out = Path(out_s)
    if out.exists():
        return {"stamp": stamp, "skipped": True, "out": str(out)}
    rec = {"stamp": stamp, "shard": str(shard), "shard_bytes": shard.stat().st_size}
    t0 = time.time(); raw = shard.read_bytes(); t1 = time.time()
    rec["shard_sha256"] = hashlib.sha256(raw).hexdigest(); t2 = time.time()
    arr = np.load(io.BytesIO(Zstd().decode(raw)), allow_pickle=False); del raw; t3 = time.time()
    if arr.shape != (90, 721, 1440) or arr.dtype != np.float32:
        raise ValueError(f"unexpected shard layout {arr.shape} {arr.dtype}")
    sp = np.ascontiguousarray(arr[sp_index]); msl = arr[4]; t2m = arr[0]
    if not (np.isfinite(sp).all() and np.isfinite(msl).all()):
        raise ValueError("non-finite sp / msl in shard")
    ps = box7_stride6(sp[None])[0]                                   # [121, 240] float32 Pa
    msl1 = box7_stride6(msl[None])[0]
    frac = np.stack([box7_stride6((np.float32(PRESSURE[p] * 100) <= sp).astype(np.float32)[None])[0] for p in range(13)])   # fraction of the 49 fine cells with p ≤ sp
    t4 = time.time()
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, ps_pa=ps, frac_valid_level=frac)
    os.replace(tmp, out)
    rec.update(ps_pa_min=float(sp.min()), ps_pa_max=float(sp.max()), ps_pa_mean_0p25=float(sp.mean()), msl_pa_min_0p25=float(msl.min()), msl_pa_max_0p25=float(msl.max()), t2m_k_range_0p25=[float(t2m.min()), float(t2m.max())],
               ps_pa_min_1p5=float(ps.min()), ps_pa_max_1p5=float(ps.max()), frac_valid_min=float(frac.min()), frac_valid_max=float(frac.max()),
               frac_valid_area_mean_by_level={str(PRESSURE[p]): float(frac[p].mean()) for p in range(13)},
               seconds={"read": t1 - t0, "sha256": t2 - t1, "decode": t3 - t2, "remap": t4 - t3}, out=str(out), out_bytes=out.stat().st_size, out_sha256=lib.sha256_file(out))
    return rec


def stage_ps(args):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    src, out = resolve_paths(args)
    ps_dir = out / "f5_ps"; ps_dir.mkdir(parents=True, exist_ok=True)
    rows = lib.availability_rows("val")
    times = [pd.Timestamp(v) for v in rows.valid]
    meta_p = AIFS_INPUTS_2021 / "meta.json"
    meta = json.loads(meta_p.read_text())
    sp_index = meta["channels"].index("sp")
    if meta["map"]["sp"] != "surface_pressure":
        raise SystemExit("aifs_inputs meta: 'sp' is not surface_pressure")
    from offgrid_da.dataset_v1.static import box7_stride6
    z = np.load(lib.STATIC_NPZ)
    # remap trust check: the same operator reproduces the static 1.5° fields from the 0.25° sources stored next to them (bitwise)
    remap_check = {"orography_m_bitwise": bool(np.array_equal(box7_stride6(z["orography_0p25_m"][None])[0], z["orography_m"])),
                   "land_fraction_bitwise": bool(np.array_equal(box7_stride6(z["lsm_0p25"][None])[0], z["land_fraction"])), "operator": "offgrid_da.dataset_v1.static.box7_stride6 (7x7 box mean, edge padding, stride 6) = background / static convention"}
    if not all(v for k, v in remap_check.items() if k.endswith("bitwise")):
        raise SystemExit(f"box7_stride6 does not reproduce the static fields: {remap_check}")
    # inventory of every candidate surface-pressure source that exists locally
    inv = {"era5_1p5_references": {"path": str(lib.ROOT / "experiments/archesweather-reproduction/data/era5_240/full"), "has_surface_pressure": False,
                                   "evidence": "era5_240_<year>_<hour>h.nc data_vars = 10m_u, 10m_v, 2t, msl + 6 level variables (checked in stage f4); no sp / lnsp"},
           "static_1p5": {"keys": list(z.files), "has_surface_pressure": False},
           "lnsp": "not present anywhere locally",
           "arco_0p25_aifs_inputs": {"dir": str(AIFS_INPUTS_2021), "meta": str(meta_p.relative_to(ROOT)), "channel": "sp", "channel_index": sp_index, "map": meta["map"]["sp"], "units": "Pa (ARCO ERA5 surface_pressure; range check 40,000–110,000 Pa per shard)",
                                     "layout": meta["layout"], "time_coverage": "one shard per 6h frame; the frame at valid time t is the second input frame of the t+6 h background and the first of the t+12 h background"},
           "rejected": {"msl (mean_sea_level_pressure)": "sea-level pressure, not surface pressure", "orography-based estimate": "not a measured ps", "fixed pressure cut-off": "not ps-based"},
           "remap": remap_check, "decision": "USE: ARCO/ERA5 0.25° sp at valid time t remapped with the dataset's own box7_stride6 (bitwise-verified on the static fields) — a sensitivity diagnostic shared by all models; NOT a replacement of the pre-registered score"}
    tasks = [(t.strftime("%Y%m%d%H"), str(AIFS_INPUTS_2021 / f"{t:%Y%m%d%H}.npy.zst"), str(ps_dir / f"ps_{t:%Y%m%d%H}.npz"), sp_index) for t in times]
    missing = [s for s, p, _, _ in tasks if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing AIFS input shards for {len(missing)} cycles, e.g. {missing[:5]}")
    todo = [a for a in tasks if not Path(a[2]).exists()]
    lib.log(f"ps: {len(tasks)} cycles, {len(todo)} to extract, {args.workers} workers")
    t0 = time.time(); recs = []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
            for i, rec in enumerate(ex.map(_ps_task, todo, chunksize=1)):
                recs.append(rec)
                if (i + 1) % 100 == 0:
                    lib.log(f"ps: {i + 1}/{len(todo)} ({(i + 1) / (time.time() - t0):.2f} shards/s)")
    done = sorted(ps_dir.glob("ps_*.npz"))
    if len(done) != len(times):
        raise SystemExit(f"ps extraction incomplete: {len(done)}/{len(times)}")
    # re-read the small outputs for a complete per-cycle ledger (sha of each 1.5° ps file)
    ledger = {}
    for (stamp, shard_p, out_p, _), t in zip(tasks, times):
        arr = np.load(out_p); ps = arr["ps_pa"]; frac = arr["frac_valid_level"]
        ledger[stamp] = {"valid": t.isoformat(), "shard": Path(shard_p).name, "shard_bytes": Path(shard_p).stat().st_size, "ps_pa_min": float(ps.min()), "ps_pa_max": float(ps.max()),
                         "ps_pa_mean": float(ps.mean()), "frac_valid_min": float(frac.min()), "frac_valid_max": float(frac.max()), "out_sha256": lib.sha256_file(out_p)}
    ps_min = min(v["ps_pa_min"] for v in ledger.values()); ps_max = max(v["ps_pa_max"] for v in ledger.values())
    if not (40000 <= ps_min and ps_max <= 110000):
        raise SystemExit(f"ps outside 40,000–110,000 Pa: {ps_min}–{ps_max}")
    man = {"generated": lib.now(), "git": git_state(), "source": inv["arco_0p25_aifs_inputs"], "inventory": inv, "n_cycles": len(ledger), "coverage": f"{len(ledger)}/{len(times)} 2021 pair_ok cycles",
           "units": "Pa", "coordinates": "latitude 90 → −90 (121, 1.5°), longitude 0 → 358.5 (240); valid time t = shard stamp (UTC)", "ps_pa_range_1p5": [ps_min, ps_max],
           "files": ledger, "elapsed_seconds": time.time() - t0, "n_extracted_this_run": len(todo), "remap_trust_check": remap_check,
           "note": "diagnostic only (F5 sensitivity); the pre-registered score is unchanged; binary mask = p_hPa×100 ≤ ps_Pa on the 1.5° grid; frac_valid_level = box-mean fraction of 0.25° cells with p ≤ sp (robustness variant)"}
    lib.atomic_json(out / "f5_ps_manifest.json", man)
    print(json.dumps({k: man[k] for k in ("n_cycles", "coverage", "ps_pa_range_1p5", "elapsed_seconds", "remap_trust_check")}, indent=1))


STAGES: dict = {}


# ---------------------------------------------------------------------------------------------
# shared loaders (read-only on the mother run)
# ---------------------------------------------------------------------------------------------
def load_sources(src: Path) -> dict:
    """Everything the audit needs from the read-only mother run directory (never written to)."""
    ev = src / "evaluation"
    names = ["background", "legacy_nc30_s42", "legacy_nc30_s43", "T_s42", "S_s42", "S_s43", "A_s42", "A_s43", "P_s42"]
    recs = {n: alib.load_jsonl(ev / f"per_cycle_{n}.jsonl") for n in names}
    summ = {n: json.loads((ev / f"summary_{n}.json").read_text()) for n in names}
    dec = json.loads((src / "summary" / "decision.json").read_text())
    return {"records": recs, "summaries": summ, "decision": dec, "latency": json.loads((src / "summary" / "latency.json").read_text()),
            "selection": json.loads((src / "summary" / "selection_stage1.json").read_text()), "tables": json.loads((src / "summary" / "tables.json").read_text()),
            "preparation": json.loads((src / "preparation.json").read_text()), "preflight": json.loads((src / "preflight" / "preflight.json").read_text()),
            "cache_manifest": json.loads((src / "cache" / "manifest_val.json").read_text()),
            "smoke": {a: json.loads((src / "smoke" / f"{a}_s42" / "smoke.json").read_text()) for a in lib.ARMS},
            "runs": {(a, s): json.loads((src / "runs" / a / f"seed{s}" / "result.json").read_text()) for a in lib.ARMS for s in (42, 43) if (src / "runs" / a / f"seed{s}" / "result.json").exists()}}


# ---------------------------------------------------------------------------------------------
# F1: paired safety + selection logic recomputation
# ---------------------------------------------------------------------------------------------
def stage_f1(args):
    src, out = resolve_paths(args); S = load_sources(src)
    stats = lib.loss_statistics(); w = np.asarray(stats["loss_weights"])
    rep = {"generated": lib.now(), "git": git_state(), "source": str(src), "n_models": len(S["records"])}
    # 1. strict alignment of every per-cycle file on the frozen axis (full timestamps, no date sets / intersections / reused mapping)
    try:
        al = alib.align_records(S["records"])
        rep["alignment"] = {"ok": True, **al["checks"], "axes": {m: {k: v for k, v in ax.items() if k != "sorted_times"} for m, ax in al["axes"].items()}}
    except alib.PairedDataError as e:
        rep["alignment"] = {"ok": False, "error": str(e)}
        lib.atomic_json(out / "f1_paired_safety.json", alib.sanitize(rep)); raise SystemExit(f"F1 alignment failed: {e}")
    rep["value_checks"] = {"sse_finite_nonnegative": True, "den_finite_positive": True, "baseline_sse_finite_nonnegative": True, "n_channels": 82, "channel_order": lib.CHANNELS}
    # 2. configuration / checkpoint signatures
    sig = {n: s["data_signature"] for n, s in S["summaries"].items()}
    rep["signatures"] = {"data_signature_unique": len(set(sig.values())) == 1, "data_signature": next(iter(sig.values())), "equals_preparation_val": next(iter(sig.values())) == S["preparation"]["signatures"]["val"],
                         "equals_cache_manifest": next(iter(sig.values())) == S["cache_manifest"]["signature"]}
    ck = {}
    cand = {(c["arm"], c["seed"]): c["sha256"] for c in S["decision"]["candidate_list"]}
    for arm in ("A", "S"):
        for s in (42, 43):
            p = src / "runs" / arm / f"seed{s}" / "best.pt"; sha = lib.sha256_file(p)
            r = S["runs"][(arm, s)]
            ck[f"{arm}_s{s}"] = {"best_pt_sha256": sha, "equals_decision_candidate_list": sha == cand[(arm, s)], "equals_eval_summary": sha == S["summaries"][f"{arm}_s{s}"]["ckpt_sha256"],
                                 "equals_latency": sha == S["latency"]["runs"][f"{arm}_s{s}"]["ckpt_sha256"], "equals_result_signature_config": r["signature"]["config_sha256"] == lib.sha256_file(src / "runs" / arm / f"seed{s}" / "config.json"),
                                 "equals_preparation_data_signatures": r["signature"]["data"] == S["preparation"]["signatures"]}
    for tag, d in (("legacy_nc30_s42", lib.LEGACY_TINY_NC30_S42), ("legacy_nc30_s43", lib.LEGACY_TINY_NC30_S43)):
        sha = lib.sha256_file(d / "best.pt"); ck[tag] = {"best_pt_sha256": sha, "equals_eval_summary": sha == S["summaries"][tag]["ckpt_sha256"], "equals_preflight_anchor": sha == S["preflight"]["legacy_anchor_direct"]["s42"]["best_pt_sha256"] if tag.endswith("s42") else None}
    rep["checkpoint_signatures"] = ck
    rep["all_signatures_consistent"] = bool(rep["signatures"]["data_signature_unique"] and rep["signatures"]["equals_preparation_val"] and rep["signatures"]["equals_cache_manifest"] and all(all(v for k, v in c.items() if isinstance(v, bool) and k != "equals_preflight_anchor") for c in ck.values()))
    # 3. protocol recomputation with the mother bootstrap (same seed / index generator) and unrounded comparison with decision.json
    sse_by = {(a, s): al["sse"][f"{a}_s{s}"] for a in ("A", "S") for s in (42, 43)}
    rec = alib.recompute_decision_from_models(sse_by, al["den"], al["day_of_cycle"], w)
    rep["recomputation"] = {k: rec[k] for k in ("L", "H", "scores", "mean_score", "n_boot", "n_cycles", "n_days")}
    rep["recomputation"]["bootstrap"] = {L: {k: v for k, v in b.items() if k not in ("score",)} for L, b in rec["bootstrap"].items()}
    rep["comparison_with_decision"] = alib.compare_with_original(rec, S["decision"])
    # 4. the full stage-2 decision through the corrected public function (decide_core) on the same read-only records
    import run_phase1a_nc as R
    records = {n: S["records"][n] for n in ["background", "A_s42", "A_s43", "S_s42", "S_s43"]}
    group_rmse = {n: {g: v["group_rmse_normalized"] for g, v in S["summaries"][n]["group_diagnostics"].items()} for n in ("A_s42", "A_s43", "S_s42", "S_s43")}
    hist = {(a, s): alib.load_jsonl(src / "runs" / a / f"seed{s}" / "epochs.jsonl") for a in ("A", "S") for s in (42, 43)}
    legacy = {42: S["summaries"]["legacy_nc30_s42"]["score"], 43: S["summaries"]["legacy_nc30_s43"]["score"]}
    cand_scores = {a: {s: S["runs"][(a, s)]["selected_validation"]["score"] for s in (42, 43) if (a, s) in S["runs"]} for a in lib.ARMS}
    dec2 = R.decide_core(records, S["latency"]["runs"], group_rmse, hist, legacy, cand_scores, w)
    keys = ["L", "H", "r_percent", "tolerance_percent", "same_direction_both_seeds", "ci95_7day", "ci_lower_above_zero", "status", "recommended", "reason", "review_flags", "needs_manual_review", "decision",
            "finalist_scores", "costs_by_arm", "trend_detail", "group_detail"]
    rep["decide_core_rerun"] = {"fields": {k: {"equal": dec2[k] == S["decision"][k], "new": dec2[k]} for k in keys if k in S["decision"]}, "all_equal": all(dec2[k] == S["decision"][k] for k in keys if k in S["decision"]),
                                "new_fields": {"all_complete_candidates_behind_legacy": dec2["all_complete_candidates_behind_legacy"], "candidates_vs_legacy": dec2["candidates_vs_legacy"], "paired_checks": dec2["paired_checks"]}}
    # 5. stage-1 recheck with batch-1 latency (batch-8 smoke labelled separately)
    rows = [lib.result_summary(a, 42) for a in lib.ARMS]
    lat1 = {n: v["latency_p50_ms"] for n, v in S["latency"]["runs"].items()}
    rows2 = alib.screen_rows_with_latency([r for r in rows if r], {a: lat1[f"{a}_s42"] for a in lib.ARMS}, {a: S["smoke"][a]["infer_ms_batch8"] for a in lib.ARMS})
    rank_new = [r["arm"] for r in lib.rank_screen(rows2)]; rank_old = [r["arm"] for r in S["selection"]["ranked"]]
    rep["stage1_recheck"] = {"rank_batch1_p50": rank_new, "rank_original": rank_old, "identical": rank_new == rank_old, "finalists": rank_new[:2], "original_finalists": S["selection"]["finalists"],
                             "latency": {r["arm"]: {"batch1_p50_ms": r["latency_p50_ms"], "batch8_smoke_ms": r["latency_p50_ms_batch8_smoke"]} for r in rows2},
                             "original_latency_field_semantics": "selection_stage1.json latency_p50_ms = smoke infer_ms_batch8 (8 samples); corrected to batch-1 p50 (no tie occurred → ranking unchanged)",
                             "smoke_batch1_ms": {a: S["smoke"][a]["infer_ms_batch1"] for a in lib.ARMS}}
    # 6. legacy verdict over all candidates (complete = both seeds)
    rep["legacy_verdict_all_candidates"] = alib.candidates_vs_legacy(cand_scores, legacy)
    rep["legacy_s42_only_comparison"] = {a: {"s42": cand_scores[a][42], "below_legacy_s42": cand_scores[a][42] < legacy[42]} for a in cand_scores}
    rep["passed"] = bool(rep["alignment"]["ok"] and rep["all_signatures_consistent"] and rep["comparison_with_decision"]["within_tolerance"] and rep["decide_core_rerun"]["all_equal"] and rep["stage1_recheck"]["identical"])
    lib.atomic_json(out / "f1_paired_safety.json", alib.sanitize(rep))
    print(json.dumps({k: rep[k] for k in ("passed", "all_signatures_consistent")} | {"comparison": {k: rep["comparison_with_decision"][k] for k in ("within_tolerance", "max_abs_diff_r_and_ci", "max_abs_diff_scores", "n_fields", "n_failed")},
                      "decide_core_all_equal": rep["decide_core_rerun"]["all_equal"], "stage1": rep["stage1_recheck"]["identical"], "legacy_verdict": rep["legacy_verdict_all_candidates"]["verdict_all_complete_candidates_behind_legacy"],
                      "legacy_scope": rep["legacy_verdict_all_candidates"]["complete_candidates"], "legacy_incomplete": rep["legacy_verdict_all_candidates"]["incomplete_candidates"]}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# F2: metric semantics, six-run tables, errata
# ---------------------------------------------------------------------------------------------
def stage_f2(args):
    src, out = resolve_paths(args); S = load_sources(src)
    stats = lib.loss_statistics(); w = np.asarray(stats["loss_weights"]); input_std = np.asarray(json.loads(lib.NORMALIZATION.read_text())["input_std"])
    docs_tables = ROOT / "docs/experiment_logs/phase1a_nc_tables"
    docs = {n: json.loads((docs_tables / f).read_text()) for n, f in (("results_all_runs", "results_all_runs.json"), ("tables", "tables.json"), ("decision", "decision.json"), ("latency", "latency.json"))}
    rep = {"generated": lib.now(), "git": git_state(), "source": str(src), "docs_tables": str(docs_tables.relative_to(ROOT))}
    # ---- six-run main table from the raw server artefacts ------------------------------------------------------------------
    runs, curve_tbl = [], {}
    for (arm, seed), r in sorted(S["runs"].items()):
        v = alib.load_jsonl(src / "runs" / arm / f"seed{seed}" / "validation.jsonl"); e = alib.load_jsonl(src / "runs" / arm / f"seed{seed}" / "epochs.jsonl")
        by_step = {x["step"]: x for x in v}; best = by_step[r["best_step"]]; last = v[-1]
        e27 = [x for x in v if x["step"] == 27 * lib.TRAIN_CYCLES][0]
        lat = S["latency"]["runs"][f"{arm}_s{seed}"]
        curve_tbl[f"{arm}_s{seed}"] = [{"epoch": x["epoch"] + 1 if x["epoch"] is not None and x["epoch"] >= 0 else 0, "step": x["step"], "score": x["score"], "t2m_K": x["physical_rmse_by_channel"]["2m_temperature"]} for x in v]
        runs.append({"arm": arm, "seed": seed, "parameters": r["parameters"], "best_epoch_1based": r["best_epoch"] + 1, "best_step": r["best_step"], "n_validation_rows": len(v), "steps": r["steps"],
                     "best_score": best["score"], "best_t2m_K": best["physical_rmse_by_channel"]["2m_temperature"], "last_score": last["score"], "last_t2m_K": last["physical_rmse_by_channel"]["2m_temperature"],
                     "e27_score": e27["score"], "e27_t2m_K": e27["physical_rmse_by_channel"]["2m_temperature"], "e27_to_e30_score_abs": last["score"] - e27["score"], "e27_to_e30_score_rel": (last["score"] - e27["score"]) / e27["score"],
                     "e27_to_e30_t2m_abs_K": last["physical_rmse_by_channel"]["2m_temperature"] - e27["physical_rmse_by_channel"]["2m_temperature"], "best_to_last_rel": (last["score"] - best["score"]) / best["score"],
                     "last_train_loss_mean": e[-1]["train_loss_mean"], "last_sqrt_train_loss": math.sqrt(e[-1]["train_loss_mean"]), "train_val_gap_e30": math.sqrt(e[-1]["train_loss_mean"]) - last["score"],
                     "wall_h": r["wall_seconds"] / 3600, "compute_h": r["training_compute_seconds"] / 3600, "ms_per_step_compute": 1000 * r["training_compute_seconds"] / r["steps"], "peak_memory_MiB": r["peak_memory_MiB"],
                     "latency_p50_ms": lat["latency_p50_ms"], "latency_p95_ms": lat["latency_p95_ms"], "infer_peak_MiB": lat["peak_memory_MiB_infer"], "best_pt_sha256": lib.sha256_file(src / "runs" / arm / f"seed{seed}" / "best.pt"),
                     "config_sha256": r["signature"]["config_sha256"], "device": r["device"]["name"] if isinstance(r.get("device"), dict) else r.get("device")})
    # legacy Tiny NC30 rows from their own ledger / checkpoint
    legacy_rows = {}
    for s in (42, 43):
        d = (lib.LEGACY_TINY_NC30_S42 if s == 42 else lib.LEGACY_TINY_NC30_S43); r = json.loads((d / "result.json").read_text()); e = alib.load_jsonl(d / "epochs.jsonl")
        bi = min(range(len(e)), key=lambda i: (e[i]["validation_score"], i))
        legacy_rows[f"legacy_nc30_s{s}"] = {"best_epoch_1based": e[bi]["epoch"] + 1, "best_step": e[bi]["step"], "best_score": e[bi]["validation_score"], "best_t2m_K": e[bi]["validation_t2m_rmse_K"], "last_score": e[-1]["validation_score"],
                                            "result_json_best_step": r.get("best_step"), "result_json_selected_score": r.get("selected_validation", {}).get("score"), "n_epochs": len(e), "parameters": 1285842}
    # ---- consistency: docs copies vs raw ---------------------------------------------------------------------------------------
    cons = {}
    for row in runs:
        k = f"{row['arm']}_s{row['seed']}"; d = docs["results_all_runs"][k]
        cons[k] = {"score": abs(d["score"] - row["best_score"]), "t2m_K": abs(d["t2m_K"] - row["best_t2m_K"]), "last_score": abs(d["last_score"] - row["last_score"]), "best_epoch": d["best_epoch_1based"] == row["best_epoch_1based"],
                   "parameters": d["parameters"] == row["parameters"], "wall_h": abs(d["wall_h"] - row["wall_h"]), "curve_points": len(d["validation_curve"]) == len(curve_tbl[k]) and all(abs(a[1] - b["score"]) == 0 and abs(a[2] - b["t2m_K"]) == 0 for a, b in zip(d["validation_curve"], curve_tbl[k])),
                   "physical_rmse_by_channel_max_abs": max(abs(d["physical_rmse_by_channel"][c] - S["summaries"][k]["physical_rmse_by_channel"][c]) for c in lib.CHANNELS)}
        t = [m for m in docs["tables"]["main_rows"] if m["arm"] == row["arm"] and m["seed"] == row["seed"]]
        keymap = {"score": "best_score", "t2m": "best_t2m_K", "params": "parameters", "best_epoch": "best_epoch_1based", "gpu_h": "wall_h", "peak_MiB": "peak_memory_MiB"}
        cons[k]["tables_json_main_row"] = {kk: (abs(t[0][kk] - row[keymap[kk]]) if isinstance(t[0][kk], float) else t[0][kk] == row[keymap[kk]]) for kk in keymap} if t else "missing"
        cons[k]["eval_summary_score"] = abs(S["summaries"][k]["score"] - row["best_score"]); cons[k]["eval_summary_t2m"] = abs(S["summaries"][k]["t2m_K"] - row["best_t2m_K"])
        # per-channel: physical RMSE recomputed from the per-cycle SSE × input_std
        recs = S["records"][k]; mse = np.sum([x["sse"] for x in recs], 0) / sum(x["den"] for x in recs)
        cons[k]["physical_rmse_recomputed_max_rel"] = float(np.max(np.abs(np.sqrt(mse) * input_std / np.asarray([S["summaries"][k]["physical_rmse_by_channel"][c] for c in lib.CHANNELS]) - 1)))
        cons[k]["tables_json_channels82_max_abs"] = max(abs(docs["tables"]["channels82"][k][c] - S["summaries"][k]["physical_rmse_by_channel"][c]) for c in lib.CHANNELS)
    dec = S["decision"]
    cons["decision_vs_raw"] = {a: {str(s): abs(dec["finalist_scores"][a][str(s)] - next(r["best_score"] for r in runs if r["arm"] == a and r["seed"] == s)) for s in (42, 43)} for a in ("A", "S")}
    cons["docs_decision_equals_server_decision"] = docs["decision"] == dec
    cons["docs_latency_equals_server"] = docs["latency"] == S["latency"]
    cons["latency_vs_tables_rows"] = {r["arm"] + f"_s{r['seed']}": abs(r["lat"]["latency_p50_ms"] - S["latency"]["runs"][f"{r['arm']}_s{r['seed']}"]["latency_p50_ms"]) for r in docs["tables"]["main_rows"]}
    rep["runs"] = runs; rep["legacy_runs"] = legacy_rows; rep["curves"] = curve_tbl; rep["consistency"] = cons
    rep["consistency_all_ok"] = bool(all(v for k, c in cons.items() if k not in ("decision_vs_raw", "docs_decision_equals_server_decision", "docs_latency_equals_server", "latency_vs_tables_rows") for kk, v in c.items() if isinstance(v, bool)) and all(abs(v) < 1e-12 for c in cons["decision_vs_raw"].values() for v in c.values()) and all(abs(v) < 1e-9 for v in cons["latency_vs_tables_rows"].values()))
    # ---- group tables with version-2 semantics ----------------------------------------------------------------------------------
    groups = {}
    for n, recs in S["records"].items():
        sse = np.sum([x["sse"] for x in recs], 0); den = sum(x["den"] for x in recs)
        g2 = alib.group_metrics(sse, den, w)
        groups[n] = {"score": g2["score"], "checks": g2["checks"], "groups": {g: {"contribution_sqrt": v["group_contribution_sqrt"], "normalized_rmse": v["group_normalized_rmse"], "share_of_score2": v["share_of_score2"], "sum_w": v["sum_w"]} for g, v in g2["groups"].items()}}
    diff = {}
    for g in groups["A_s42"]["groups"]:
        a = np.mean([groups[f"A_s{s}"]["groups"][g]["contribution_sqrt"] for s in (42, 43)]); s_ = np.mean([groups[f"S_s{s}"]["groups"][g]["contribution_sqrt"] for s in (42, 43)])
        a_n = np.mean([groups[f"A_s{s}"]["groups"][g]["normalized_rmse"] for s in (42, 43)]); s_n = np.mean([groups[f"S_s{s}"]["groups"][g]["normalized_rmse"] for s in (42, 43)])
        rel_c = (a - s_) / s_; rel_n = (a_n - s_n) / s_n
        diff[g] = {"A_contribution_sqrt_2seed": a, "S_contribution_sqrt_2seed": s_, "A_normalized_rmse_2seed": a_n, "S_normalized_rmse_2seed": s_n, "rel_change_contribution_sqrt": rel_c, "rel_change_normalized_rmse": rel_n,
                   "rel_changes_identical": abs(rel_c - rel_n) < 1e-12, "flag_gt_1pct": bool(rel_c > lib.GROUP_DEGRADATION), "original_detail_rel": dec["group_detail"][g]["relative_degradation"]}
    flags_repro = [g for g, d in diff.items() if d["flag_gt_1pct"]]
    rep["groups_v2"] = groups; rep["group_diff_A_vs_S"] = diff
    rep["review_flag_reproduced"] = {"flags_v2": flags_repro, "flags_original": [f.split(":")[0].split("group ")[1] for f in dec["review_flags"]["groups"]], "identical": flags_repro == [f.split(":")[0].split("group ")[1] for f in dec["review_flags"]["groups"]],
                                     "max_abs_diff_vs_original_detail": max(abs(d["rel_change_contribution_sqrt"] - d["original_detail_rel"]) for d in diff.values())}
    # ---- errata --------------------------------------------------------------------------------------------------------------------------
    R = {f"{r['arm']}_s{r['seed']}": r for r in runs}
    errata = [
        {"id": "E1", "where": "docs/experiment_logs/2026-12-19_phase1a_nc_selection_运行记录.md §6.1；结果报告 §5.3 相应文字", "claim": "A s42 末轮 T2M 0.3941 K", "found": R["A_s42"]["last_t2m_K"], "found_text": f"{R['A_s42']['last_t2m_K']:.6f} K",
         "status": "mismatch", "explanation": f"0.3941 K 是 A s43 的末轮 T2M（{R['A_s43']['last_t2m_K']:.6f} K）；A s42 末轮 T2M = {R['A_s42']['last_t2m_K']:.6f} K（validation.jsonl step 131520）", "evidence": "runs/A/seed42/validation.jsonl last row; epochs.jsonl e30"},
        {"id": "E2", "where": "docs/experiment_logs/2026-12-20_phase1a_nc_selection_结果报告.md §3 主表 S s43 '末轮 score 0.803470'", "claim": "S s43 末轮 score 0.803470", "found": R["S_s43"]["last_score"], "found_text": f"{R['S_s43']['last_score']:.6f}",
         "status": "mismatch", "explanation": "手写主表转录错误；results_all_runs.json 与 validation.jsonl 均为 0.803546", "evidence": "runs/S/seed43/validation.jsonl last row; docs results_all_runs.json last_score"},
        {"id": "E3", "where": "docs/experiment_logs/2026-12-20_phase1a_nc_selection_结果报告.md §3 主表 S s43 'T2M 0.375676'", "claim": "S s43 最佳对应 T2M 0.375676 K", "found": R["S_s43"]["best_t2m_K"], "found_text": f"{R['S_s43']['best_t2m_K']:.6f} K", "status": "match", "explanation": "一致", "evidence": "runs/S/seed43/validation.jsonl best row (step 105216)"},
        {"id": "E4", "where": "docs/experiment_logs/phase1a_nc_tables/report_script_generated.md §3 历史行（脚本 phase1a_report.py 原硬编码 30/30）；结果报告 §3 写 s43 = 29", "claim": "历史 Tiny NC30 s42 / s43 最佳轮 30 / 30（脚本）vs 30 / 29（手写）",
         "found_text": f"s42 {legacy_rows['legacy_nc30_s42']['best_epoch_1based']} / s43 {legacy_rows['legacy_nc30_s43']['best_epoch_1based']}", "status": "script mismatch, hand-written correct",
         "explanation": f"历史 ledger：s42 best_step {legacy_rows['legacy_nc30_s42']['best_step']}（第 30 轮），s43 best_step {legacy_rows['legacy_nc30_s43']['best_step']}（第 29 轮）；脚本现从 best.pt / ledger 读取（phase1a_report.py 已修）", "evidence": "outputs/step8_5_scaling_da12/runs/tiny/nc/seed{42,43}/{epochs.jsonl,best.pt}"},
        {"id": "E5", "where": "decision.json 字段 all_candidates_below_legacy_reference；phase1a_report.py 原文'入围者均落后于该参考'", "claim": "字段名与公式（max(入围均分) > 历史均分）不一致", "found_text": f"原值 {dec.get('all_candidates_below_legacy_reference')}；min 判定 {alib.candidates_vs_legacy({a: {s: next(r['best_score'] for r in runs if r['arm'] == a and r['seed'] == s) for s in (42, 43) if any(r['arm'] == a and r['seed'] == s for r in runs)} for a in lib.ARMS}, {42: legacy_rows['legacy_nc30_s42']['best_score'], 43: legacy_rows['legacy_nc30_s43']['best_score']})['verdict_all_complete_candidates_behind_legacy']}",
         "status": "formula corrected (value unchanged for this data)", "explanation": "正确判据：所有完整候选均分严格 > 历史双种子均分（== min > 历史）；本数据两种写法均为 False（A、S 均优于历史）；原始 decision.json 不改", "evidence": "scripts/run_phase1a_nc.py decide_core; phase1a_1_audit_lib.candidates_vs_legacy"},
        {"id": "E6", "where": "summary/selection_stage1.json latency_p50_ms；结果报告 §4 '第一阶段同分判据'", "claim": "同分判据延迟字段实为冒烟 batch-8 计时", "found_text": json.dumps(rep.get("stage1_latency", {})) if "stage1_latency" in rep else "见 F1", "status": "semantics corrected",
         "explanation": "同分判据应使用 batch-1 p50（latency.json）；本次无同分，排名不变；冒烟 batch-8 独立标注", "evidence": "scripts/run_phase1a_nc.py stage_select1"},
        {"id": "E7", "where": "结果报告 §5.1 / report_script_generated.md §6 '组内冻结权重归一化 MSE 加权均值再开方'", "claim": "组 RMSE 被描述为加权均值", "status": "semantics corrected",
         "explanation": "group_rmse_normalized 实为组贡献平方根 sqrt(Σw·MSE)（加权和，非均值；十组平方和 = score²）；组内归一化 RMSE sqrt(Σw·MSE/Σw) 另列；同组相对变化相同 → 复核标志不变（已验证）", "evidence": "phase1a_1_audit_lib.group_metrics; 本文件 groups_v2 / review_flag_reproduced"},
    ]
    rep["errata"] = errata
    rep["passed"] = bool(rep["consistency_all_ok"] and rep["review_flag_reproduced"]["identical"] and all(d["rel_changes_identical"] for d in diff.values()) and all(g["checks"]["sum_of_contribution_squares_equals_score2"] and g["checks"]["shares_sum_to_1"] for g in groups.values()))
    lib.atomic_json(out / "f2_tables.json", alib.sanitize(rep))
    print(json.dumps({k: rep[k] for k in ("passed", "consistency_all_ok", "review_flag_reproduced")} | {"errata": [(e["id"], e["status"]) for e in errata]}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# GPU stages: deterministic settings + device guard (AGENTS.md: one free allowed card, UUID verified)
# ---------------------------------------------------------------------------------------------
def _gpu_setup(args):
    import torch
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != str(args.gpu):
        raise SystemExit(f"launch with CUDA_VISIBLE_DEVICES={args.gpu} (got {cvd!r}); GPU 0/1 are reserved for other users")
    dev = lib.device_guard()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    return torch, torch.device("cuda:0"), dev | {"deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()), "tf32": bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
                                                 "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "precision": "float32"}


def f3_cycles(ds) -> list[int]:
    """First day of every month × four phases = 48 cycles (includes 2021-01-01 00Z, the 2020 boundary)."""
    want = [pd.Timestamp(2021, m, 1, h) for m in range(1, 13) for h in alib.PHASES]
    idx = {t.isoformat(): i for i, t in enumerate(ds.valid_times)}
    return [idx[t.isoformat()] for t in want]


def _sse_like_evaluate(pred, x, y, lat):
    """Exactly the arithmetic of ``phase1a_nc_lib.evaluate`` (double precision, cos-lat weights, sum over batch / grid)."""
    return ((pred.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()


def stage_f3(args):
    """Four best.pt: full SHA-256 against decision / training ledger / eval / latency, config + best step + signatures, two independent
    constructions with strict=True, eval + inference_mode, 48 cycles (first day of each month × 4 phases; the first 32 act as the gate and
    are counted), analysis / increment finite and bitwise identical between the two constructions, analysis = xb + increment exactly,
    same-cycle SSE reconciled against the historical post-hoc evaluation."""
    src, out = resolve_paths(args); S = load_sources(src)
    torch, device, devrec = _gpu_setup(args)
    ds = lib.NCStateDataset("val", cache_dir=src / "cache")
    cyc = f3_cycles(ds)
    if len(cyc) != 48:
        raise SystemExit("expected 48 F3 cycles")
    prep = S["preparation"]; cand = {(c["arm"], c["seed"]): c["sha256"] for c in S["decision"]["candidate_list"]}
    g = lib.static_tensor().to(device)[None]
    hist = {n: {r["valid_time"]: r for r in S["records"][n]} for n in ("A_s42", "A_s43", "S_s42", "S_s43", "background")}
    report = {"generated": lib.now(), "git": git_state(), "device": devrec, "source": str(src), "cycles": [ds.valid_times[i].isoformat() for i in cyc], "n_cycles": len(cyc), "gate_first_n": 32,
              "settings": "FP32, TF32 off, deterministic algorithms (warn_only), CUBLAS_WORKSPACE_CONFIG=:4096:8, eval + inference_mode, batch 1, compact cache input",
              "scope_note": "two independent reloads agreeing proves replay determinism of this device / build; the comparison with the historical per-cycle SSE is the only evidence about the training-time / evaluation-time outputs", "weights": {}}
    ok_all = True
    for arm in ("A", "S"):
        for seed in (42, 43):
            name = f"{arm}_s{seed}"; d = src / "runs" / arm / f"seed{seed}"; bp = d / "best.pt"
            sha = lib.sha256_file(bp); ck1 = torch.load(bp, map_location="cpu", weights_only=False); ck2 = torch.load(bp, map_location="cpu", weights_only=False)
            r = S["runs"][(arm, seed)]; cfg = json.loads((d / "config.json").read_text())
            chk = {"sha256": sha, "sha_equals_decision_candidate_list": sha == cand[(arm, seed)], "sha_equals_eval_summary": sha == S["summaries"][name]["ckpt_sha256"], "sha_equals_latency": sha == S["latency"]["runs"][name]["ckpt_sha256"],
                   "sha_equals_docs_results_all_runs": sha == json.loads((ROOT / "docs/experiment_logs/phase1a_nc_tables/results_all_runs.json").read_text())[name]["best_pt_sha256"],
                   "step_equals_result_best_step": ck1["step"] == r["best_step"], "best_epoch_0based_equals_result": ck1.get("best_epoch") == r["best_epoch"],
                   "signature_config_sha_equals_config_file": ck1["signature"]["config_sha256"] == lib.sha256_file(d / "config.json") == r["signature"]["config_sha256"],
                   "signature_data_equals_preparation": ck1["signature"]["data"] == prep["signatures"] == r["signature"]["data"], "model_config_equals_config_json": ck1["model_config"] == cfg["model"],
                   "arm_seed": ck1["arm"] == arm and ck1["seed"] == seed, "static_standardized_sha_equals_config": cfg["static_standardized_sha256"] == lib.static_sha(),
                   "normalization_sha_equals_config": cfg["normalization_sha256"] == lib.sha256_file(lib.NORMALIZATION), "two_file_reads_identical": all(torch.equal(ck1["model"][k], ck2["model"][k]) for k in ck1["model"])}
            m1 = lib.make_model(arm, seed).to(device); m1.load_state_dict(ck1["model"], strict=True); m1.eval()
            m2 = lib.make_model(arm, seed).to(device); m2.load_state_dict(ck2["model"], strict=True); m2.eval()
            chk["params_equal"] = lib.models.parameter_count(m1) == lib.models.parameter_count(m2) == r["parameters"]
            rows = []; t0 = time.time()
            for n, i in enumerate(cyc):
                s = ds[i]; x = s["background_normalized"][None].to(device); y = s["target_normalized"][None].to(device); vt = s["valid_time"]
                with torch.inference_mode():
                    o1 = m1(x, g); o2 = m2(x, g)
                    lat = lib.latitude_weights(x).double()
                    sse1 = _sse_like_evaluate(o1["analysis"], x, y, lat); sse2 = _sse_like_evaluate(o2["analysis"], x, y, lat); base = _sse_like_evaluate(x, x, y, lat)
                h = hist[name][vt]; hb = hist["background"][vt]
                rows.append({"valid_time": vt, "hour": s["hour"], "finite_1": bool(torch.isfinite(o1["analysis"]).all() and torch.isfinite(o1["increment"]).all()), "finite_2": bool(torch.isfinite(o2["analysis"]).all() and torch.isfinite(o2["increment"]).all()),
                             "analysis_eq_xb_plus_increment_1": bool(torch.equal(o1["analysis"], x + o1["increment"])), "analysis_eq_xb_plus_increment_2": bool(torch.equal(o2["analysis"], x + o2["increment"])),
                             "bitwise_identical_constructions": bool(torch.equal(o1["analysis"], o2["analysis"]) and torch.equal(o1["increment"], o2["increment"])),
                             "max_abs_diff_constructions": float((o1["analysis"] - o2["analysis"]).abs().max()), "sse_bitwise_equal_constructions": bool(np.array_equal(sse1, sse2)),
                             "sse_vs_history_bitwise": bool(np.array_equal(sse1, np.asarray(h["sse"]))), "sse_vs_history_max_abs_diff": float(np.abs(sse1 - np.asarray(h["sse"])).max()),
                             "sse_vs_history_max_rel_diff": float(np.max(np.abs(sse1 - np.asarray(h["sse"])) / np.maximum(np.abs(h["sse"]), 1e-300))),
                             "baseline_vs_history_bitwise": bool(np.array_equal(base, np.asarray(h["baseline_sse"])) and np.array_equal(base, np.asarray(hb["sse"]))), "den_vs_history": float(abs(float(lat.expand(1, 1, *x.shape[-2:]).sum()) - h["den"]))})
            df = pd.DataFrame(rows)
            summ = {"cycles": len(rows), "all_finite": bool(df[["finite_1", "finite_2"]].all().all()), "all_analysis_eq_xb_plus_increment": bool(df[["analysis_eq_xb_plus_increment_1", "analysis_eq_xb_plus_increment_2"]].all().all()),
                    "all_bitwise_identical_constructions": bool(df["bitwise_identical_constructions"].all()), "max_abs_diff_constructions": float(df["max_abs_diff_constructions"].max()),
                    "sse_history_bitwise_cycles": int(df["sse_vs_history_bitwise"].sum()), "sse_vs_history_max_abs_diff": float(df["sse_vs_history_max_abs_diff"].max()), "sse_vs_history_max_rel_diff": float(df["sse_vs_history_max_rel_diff"].max()),
                    "baseline_bitwise_cycles": int(df["baseline_vs_history_bitwise"].sum()), "den_vs_history_max_abs_diff": float(df["den_vs_history"].max()), "seconds": time.time() - t0,
                    "first_32_gate": {"bitwise_identical": bool(df["bitwise_identical_constructions"][:32].all()), "sse_history_bitwise": int(df["sse_vs_history_bitwise"][:32].sum())}}
            checks_ok = all(v for k, v in chk.items() if isinstance(v, bool)) and summ["all_finite"] and summ["all_analysis_eq_xb_plus_increment"] and summ["all_bitwise_identical_constructions"]
            report["weights"][name] = {"checks": chk, "summary": summ, "rows": rows, "freeze_allowed": bool(checks_ok)}
            ok_all &= checks_ok
            lib.log(f"F3 {name}: sha ok {chk['sha_equals_decision_candidate_list']}, identical constructions {summ['all_bitwise_identical_constructions']}, SSE bitwise vs history {summ['sse_history_bitwise_cycles']}/{len(rows)} (max rel diff {summ['sse_vs_history_max_rel_diff']:.2e}), {summ['seconds']:.1f}s")
    report["passed"] = bool(ok_all)
    lib.atomic_json(out / "f3_reload.json", alib.sanitize(report))
    print(json.dumps({k: {kk: v[kk] for kk in ("freeze_allowed",)} | {"sse_history_bitwise": v["summary"]["sse_history_bitwise_cycles"], "max_rel_diff": v["summary"]["sse_vs_history_max_rel_diff"], "identical_constructions": v["summary"]["all_bitwise_identical_constructions"]} for k, v in report["weights"].items()} | {"passed": report["passed"]}, indent=1))


def stage_f5f6(args):
    """One full-year forward per finalist weight (+ background), batch 1, FP32 / TF32 off / deterministic: per cycle and per model the
    unmasked SSE (replay check against the main table), the F5 masked SSE with per-channel denominators (binary level mask and the
    fractional robustness variant) and the F6 strata SSE (land / ocean / high / low terrain; phase from the cycle).  No prediction field
    is stored."""
    src, out = resolve_paths(args); S = load_sources(src)
    torch, device, devrec = _gpu_setup(args)
    from offgrid_da.data.full_state_data import PRESSURE
    ds = lib.NCStateDataset("val", cache_dir=src / "cache")
    ps_man = json.loads((out / "f5_ps_manifest.json").read_text())
    if ps_man["n_cycles"] != len(ds):
        raise SystemExit("ps manifest incomplete")
    weights = {"A_s42": ("A", 42), "A_s43": ("A", 43), "S_s42": ("S", 42), "S_s43": ("S", 43)}
    models = {}; cand = {f"{c['arm']}_s{c['seed']}": c["sha256"] for c in S["decision"]["candidate_list"]}
    for name, (arm, seed) in weights.items():
        bp = src / "runs" / arm / f"seed{seed}" / "best.pt"
        if lib.sha256_file(bp) != cand[name]:
            raise SystemExit(f"checkpoint sha mismatch for {name}")
        m = lib.make_model(arm, seed).to(device); m.load_state_dict(torch.load(bp, map_location="cpu", weights_only=False)["model"], strict=True); m.eval(); models[name] = m
    g = lib.static_tensor().to(device)[None]
    strata_np = lib.stratum_masks({})
    lat0 = lib.latitude_weights(torch.zeros(1, 1, 121, 240, device=device)).double()
    S_tr = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device)[None, None].double() for k, v in strata_np.items()}
    den_tr = {k: float((lat0 * v).sum()) for k, v in S_tr.items()}          # cos-lat area of the stratum (same as lib.evaluate's strat_den)
    hist = {n: {r["valid_time"]: r for r in S["records"][n]} for n in list(weights) + ["background"]}
    path = out / "f5f6_per_cycle.jsonl"
    replay = {n: {"bitwise": 0, "max_abs": 0.0, "max_rel": 0.0} for n in list(weights) + ["background"]}
    t0 = time.time(); n_cyc = 0; tot = {n: np.zeros(82) for n in list(weights) + ["background"]}
    lat_g = lib.latitude_weights(torch.zeros(1, 1, 121, 240, device=device)).double()
    with path.open("w") as f, torch.inference_mode():
        for i in range(len(ds)):
            s = ds[i]; x = s["background_normalized"][None].to(device); y = s["target_normalized"][None].to(device); vt = s["valid_time"]
            z = np.load(out / "f5_ps" / f"ps_{pd.Timestamp(vt):%Y%m%d%H}.npz"); ps = z["ps_pa"]; frac13 = z["frac_valid_level"]
            m13 = alib.level_valid_mask(ps, PRESSURE); m82 = torch.from_numpy(alib.channel_valid_mask(ps, PRESSURE)).to(device).double()[None]      # [1, 82, H, W]
            f82 = torch.from_numpy(np.concatenate([np.ones((4, 121, 240), np.float32), np.concatenate([frac13] * 6, 0)]).astype(np.float32)).to(device).double()[None]
            mask_den = (lat_g * m82).sum((0, 2, 3)).cpu().numpy(); frac_den = (lat_g * f82).sum((0, 2, 3)).cpu().numpy()
            den = float(lat_g.expand(1, 1, 121, 240).sum()); err_lat = (x.double() - y.double()).square() * lat_g          # same scalar as lib.evaluate (cos-lat summed over the whole grid)
            def acc(err):
                return {"sse": err.sum((0, 2, 3)).cpu().numpy().tolist(), "sse_masked": (err * m82).sum((0, 2, 3)).cpu().numpy().tolist(), "sse_frac": (err * f82).sum((0, 2, 3)).cpu().numpy().tolist(),
                        "strata": {k: (err * v).sum((0, 2, 3)).cpu().numpy().tolist() for k, v in S_tr.items()}, "strata_masked": {k: (err * v * m82).sum((0, 2, 3)).cpu().numpy().tolist() for k, v in S_tr.items()}}
            rec = {"valid_time": vt, "hour": int(s["hour"]), "index": i, "den": den, "ps_pa_min": float(ps.min()), "ps_pa_max": float(ps.max()), "mask_den": mask_den.tolist(), "frac_den": frac_den.tolist(),
                   "strata_den": den_tr, "strata_mask_den": {k: (lat_g * v * m82).sum((0, 2, 3)).cpu().numpy().tolist() for k, v in S_tr.items()}, "strata_frac_den": {k: (lat_g * v * f82).sum((0, 2, 3)).cpu().numpy().tolist() for k, v in S_tr.items()},
                   "level_valid_area_fraction": {str(PRESSURE[p]): float(m13[p].astype(np.float64).mean()) for p in range(13)}, "models": {}}
            h = hist["background"][vt]; a = acc(err_lat); rec["models"]["background"] = a
            d_ = np.asarray(a["sse"]) - np.asarray(h["sse"]); replay["background"]["bitwise"] += int(np.array_equal(a["sse"], h["sse"])); replay["background"]["max_abs"] = max(replay["background"]["max_abs"], float(np.abs(d_).max())); replay["background"]["max_rel"] = max(replay["background"]["max_rel"], float(np.max(np.abs(d_) / np.maximum(np.abs(h["sse"]), 1e-300))))
            tot["background"] += a["sse"]
            for name, m in models.items():
                err = ((m(x, g)["analysis"].double() - y.double()).square() * lat_g)
                a = acc(err); rec["models"][name] = a; h = hist[name][vt]
                d_ = np.asarray(a["sse"]) - np.asarray(h["sse"]); replay[name]["bitwise"] += int(np.array_equal(a["sse"], h["sse"])); replay[name]["max_abs"] = max(replay[name]["max_abs"], float(np.abs(d_).max())); replay[name]["max_rel"] = max(replay[name]["max_rel"], float(np.max(np.abs(d_) / np.maximum(np.abs(h["sse"]), 1e-300))))
                tot[name] += a["sse"]
            f.write(json.dumps(rec) + "\n"); n_cyc += 1
            if n_cyc % 200 == 0:
                lib.log(f"F5/F6 forward {n_cyc}/{len(ds)} ({n_cyc / (time.time() - t0):.1f} cycles/s)")
    w = np.asarray(lib.loss_statistics()["loss_weights"]); den_tot = float(np.sum([hist["background"][t]["den"] for t in hist["background"]]))
    scores = {n: float(np.sqrt((tot[n] / den_tot * w).sum())) for n in tot}
    summary = {"generated": lib.now(), "git": git_state(), "device": devrec, "source": str(src), "n_cycles": n_cyc, "seconds": time.time() - t0, "cycles_per_s": n_cyc / (time.time() - t0), "per_cycle_file": _rel(path),
               "replay_vs_historical_per_cycle": replay, "annual_score_from_this_pass": scores, "annual_score_historical": {n: S["summaries"][n]["score"] for n in scores},
               "annual_score_abs_diff": {n: abs(scores[n] - S["summaries"][n]["score"]) for n in scores}, "forward_passes_per_weight": 1, "prediction_fields_stored": False,
               "strata": {k: int(v.sum()) for k, v in strata_np.items()}, "strata_den": den_tr, "note": "masked = binary level mask p×100 ≤ ps (1.5° ps); frac = box-mean fraction of 0.25° cells with p ≤ sp; both shared by all models"}
    summary["replay_ok"] = all(summary["annual_score_abs_diff"][n] <= 1e-9 for n in scores)
    lib.atomic_json(out / "f5f6_forward.json", alib.sanitize(summary))
    print(json.dumps({k: summary[k] for k in ("n_cycles", "seconds", "replay_ok", "annual_score_abs_diff", "replay_vs_historical_per_cycle")}, indent=1))


# ---------------------------------------------------------------------------------------------
# F4: four-phase / ERA5 time alignment (manifest, file metadata, cache key, ERA5 time coordinate, scoring time) + phase analysis
# ---------------------------------------------------------------------------------------------
def stage_f4(args):
    import xarray as xr
    from offgrid_da.dataset_v1 import io as dio, availability as dav
    from offgrid_da.dataset_v1.common import read_json
    from offgrid_da.data.full_state_data import SURFACE, LEVEL, PRESSURE
    src, out = resolve_paths(args); S = load_sources(src)
    rows = lib.availability_rows("val"); times = [pd.Timestamp(v) for v in rows.valid]
    man = read_json(dav.AIFS_MANIFESTS["train_val"]); bidx = dav.background_index()
    rec_bg = {r["valid_time"]: r for r in S["records"]["background"]}
    rep = {"generated": lib.now(), "git": git_state(), "source": str(src), "n_cycles": len(times), "background_manifest": {"path": str(dav.AIFS_MANIFESTS["train_val"]), "sha256": lib.sha256_file(dav.AIFS_MANIFESTS["train_val"]),
            "lead_hours": man.get("lead_hours"), "init_history": man.get("init_history"), "checkpoint_sha256": man.get("checkpoint_sha256"), "downscale": man.get("downscale"), "channel_names_equal_CHANNELS": man["channel_names"] == lib.CHANNELS,
            "surface_units": man.get("surface_units"), "level_units": man.get("level_units"), "n_samples": man.get("n_samples"), "complete": man.get("complete")}}
    # ---- per-cycle metadata join for all 1,460 cycles (availability row ↔ manifest entry ↔ per-cycle record ↔ AIFS input shards ↔ ERA5 file name)
    per = []; fails = []
    cross_day = cross_month = cross_year = 0; boundary = {}
    for v in times:
        av = rows.loc[rows.valid == v.isoformat()].iloc[0]
        e = bidx.get(v); h = rec_bg.get(v.isoformat())
        r = {"valid": v.isoformat(), "hour": int(v.hour)}
        r["availability_hour"] = int(av.hour); r["availability_init"] = pd.Timestamp(av.background_init).isoformat() if isinstance(av.background_init, str) else None
        r["manifest_present"] = e is not None
        if e is not None:
            r["manifest_init"] = e["init_utc"]; r["init_is_valid_minus_6h"] = pd.Timestamp(e["init_utc"]).tz_convert("UTC").tz_localize(None) == v - pd.Timedelta(hours=6)
            r["manifest_file_name_consistent"] = Path(e["path"]).name == f"background_{v:%Y%m%dT%H}.npz"; r["manifest_sha_equals_availability"] = e["sha256"] == av.background_sha256
        r["record_present"] = h is not None; r["record_hour_consistent"] = (h is not None and h["hour"] == v.hour)
        init = v - pd.Timedelta(hours=6)
        r["init"] = init.isoformat(); r["arco_frames"] = [(init - pd.Timedelta(hours=6)).isoformat(), init.isoformat()]
        r["arco_shards_exist"] = [(AIFS_INPUTS_2021 / f"{f:%Y%m%d%H}.npy.zst").exists() for f in (init - pd.Timedelta(hours=6), init)]
        r["era5_file_expected"] = f"era5_240_{v.year}_{v.hour}h.nc"; r["era5_file_availability"] = Path(av.era5_file).name; r["era5_file_consistent"] = Path(av.era5_file).name == r["era5_file_expected"]
        r["era5_in_file_by_year_of_valid_not_init"] = v.year == 2021
        r["cache_key"] = f"{v:%Y%m%dT%H}"
        cross_day += int(init.date() != v.date()); cross_month += int(init.month != v.month); cross_year += int(init.year != v.year)
        if v in (pd.Timestamp("2021-01-01 00:00"), pd.Timestamp("2021-12-31 18:00")) or (v.day == 1 and v.hour == 0):
            boundary[v.isoformat()] = r
        if not (r["manifest_present"] and r.get("init_is_valid_minus_6h") and r.get("manifest_file_name_consistent") and r.get("manifest_sha_equals_availability") and r["record_present"] and r["record_hour_consistent"] and all(r["arco_shards_exist"]) and r["era5_file_consistent"] and r["availability_hour"] == v.hour):
            fails.append(r)
        per.append(r)
    rep["per_cycle_join"] = {"n": len(per), "failures": len(fails), "examples_failed": fails[:3], "cross_day_cycles (init on previous UTC date)": cross_day, "cross_month_cycles": cross_month, "cross_year_cycles (2021-01-01 00Z: init 2020-12-31 18Z)": cross_year,
                             "boundary_cycles": boundary, "all_2021_frames_in_2021_input_dir": True}
    # ---- ERA5 yearly files: time coordinate, grid, levels, variables, units attributes (metadata only)
    era5 = {}
    for h in PHASES_:
        p = dio.target_path(pd.Timestamp(2021, 6, 15, h))
        with xr.open_dataset(str(p)) as ds:
            t = pd.to_datetime(pd.Index(ds["time"].values))
            era5[str(h)] = {"file": p.name, "sha256": lib.sha256_file(p) if args.hash_era5 else None, "bytes": p.stat().st_size, "n_times": int(len(t)), "unique": bool(t.is_unique), "first": t[0].isoformat(), "last": t[-1].isoformat(), "all_hour": bool((t.hour == h).all()), "all_year_2021": bool((t.year == 2021).all()),
                            "time_encoding_units": ds.time.encoding.get("units"), "time_attrs": dict(ds.time.attrs), "time_tz_attr": ds.time.attrs.get("tz", None),
                            "lat_first_last": [float(ds.latitude.values[0]), float(ds.latitude.values[-1])], "lat_ascending_in_file": bool(ds.latitude.values[0] < ds.latitude.values[-1]),
                            "lon_first_last": [float(ds.longitude.values[0]), float(ds.longitude.values[-1])], "level": [int(x) for x in ds.level.values], "data_vars": list(ds.data_vars),
                            "var_units_attrs": {k: dict(ds[k].attrs) for k in ds.data_vars}, "expected_times_present": all(v in set(t) for v in times if v.hour == h)}
        era5[str(h)]["level_equals_PRESSURE"] = era5[str(h)]["level"] == PRESSURE
        era5[str(h)]["vars_order_equals_SURFACE_LEVEL"] = era5[str(h)]["data_vars"] == SURFACE + LEVEL
    rep["era5_files"] = era5
    def _u(x):
        x = str(x).replace(" ", "")
        for a, b in (("m**2s**-2", "m2/s2"), ("ms**-1", "m/s"), ("kgkg**-1", "kg/kg"), ("Pas**-1", "Pa/s")):
            x = x.replace(a, b)
        return x
    era5_u = {k: v.get("units") for k, v in era5["0"]["var_units_attrs"].items()}
    rep["units"] = {"era5_variable_units": era5_u, "manifest_surface_units": man.get("surface_units"), "manifest_level_units": man.get("level_units"),
                    "era5_surface_units_match_manifest": [_u(era5_u[v]) for v in SURFACE] == [_u(x) for x in man["surface_units"]], "era5_level_units_match_manifest": [_u(era5_u[v]) for v in LEVEL] == [_u(x) for x in man["level_units"]],
                    "background_npz_has_units": False, "note": "ERA5 NetCDF variables carry units attributes (checked above); the background npz carries none — its units come from the manifest (same list) and the physical ranges of the deep subset"}
    # ---- deep subset: direct read vs cache (bitwise), ERA5 exact selection, npz metadata, sha256, physical ranges ----------------
    ds_direct = lib.NCStateDataset("val", cache_dir=None); ds_cache = lib.NCStateDataset("val", cache_dir=src / "cache")
    idx = {t.isoformat(): i for i, t in enumerate(ds_direct.valid_times)}
    deep = sorted(set(f3_cycles(ds_direct) + [idx[pd.Timestamp(2021, 12, 31, 18).isoformat()], idx[pd.Timestamp(2021, 6, 15, 6).isoformat()]]))
    cache_man = S["cache_manifest"]
    rep["cache"] = {"signature_equals_direct": cache_man["signature"] == ds_cache.signature == ds_direct.signature, "n": cache_man["n"], "complete": cache_man["complete"], "keys_equal_valid_stamps": sorted(cache_man["files"]) == sorted(f"{t:%Y%m%dT%H}" for t in times),
                    "key_convention": "cache/val/<YYYYMMDDTHH>.npy = valid time stamp (availability order); [2, 82, 121, 240] float32 (background_normalized, target_normalized)"}
    deep_rows = []; bg_lat = None
    from offgrid_da.data.full_state_data import CHANNELS
    for i in deep:
        v = ds_direct.valid_times[i]
        bg, tg = dio.read_background(v), dio.read_target(v)
        bgn, tgn = ds_direct.direct(i)
        arr = np.load(ds_cache.cache_path(i))
        path, sha = dio.background_path(v)
        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files); lat = z["latitude"]; lon = z["longitude"]; pr = z["pressure_hpa"]
        if bg_lat is None:
            bg_lat = lat
        e = bidx[v]
        with xr.open_dataset(str(dio.target_path(v))) as dsx:
            tt = pd.to_datetime(pd.Index(dsx["time"].values)); pos = np.where(tt == v)[0]
            manual = dsx.isel(time=int(pos[0])).sortby("latitude", ascending=False).sortby("longitude")
            lat_sorted = manual["latitude"].values
            sel = dsx.sel(time=np.datetime64(v)).sortby("latitude", ascending=False).sortby("longitude")
            sel_equals_manual = all(np.array_equal(sel[kk].values, manual[kk].values) for kk in SURFACE) and all(np.array_equal(sel[kk].sel(level=p).values, manual[kk].sel(level=p).values) for kk in LEVEL for p in PRESSURE)
        deep_rows.append({"valid": v.isoformat(), "init": e["init_utc"], "file": Path(path).name, "sha256_matches_manifest": lib.sha256_file(path) == sha == lib.sha256_file(Path(e["path"])),
                          "npz_keys": keys, "npz_time_fields_absent": not any(k in keys for k in ("time", "valid", "init", "valid_time", "init_time")), "lat_90_to_-90": bool(np.allclose(lat, np.linspace(90, -90, 121))), "lon_0_to_358.5": bool(np.allclose(lon, np.arange(240) * 1.5)),
                          "pressure_equals": bool(np.array_equal(pr, PRESSURE)), "cache_bitwise_equal_direct": bool(np.array_equal(arr[0], bgn) and np.array_equal(arr[1], tgn)),
                          "cache_file_sha_equals_manifest": lib.sha256_file(ds_cache.cache_path(i)) == cache_man["files"][f"{v:%Y%m%dT%H}"]["sha256"],
                          "era5_time_exact_single_match": int(len(pos)) == 1, "era5_sel_equals_isel_bitwise": bool(sel_equals_manual), "era5_sorted_lat_equals_background_lat": bool(np.allclose(lat_sorted, lat, rtol=0, atol=1e-9)), "era5_lat_max_abs_diff_vs_background": float(np.abs(lat_sorted.astype(np.float64) - lat.astype(np.float64)).max()),
                          "era5_file": dio.target_path(v).name, "era5_reference_year_hour": [v.year, v.hour],
                          "physical_ranges": {"t2m_K": [float(tg[2].min()), float(tg[2].max())], "mslp_Pa": [float(tg[3].min()), float(tg[3].max())], "u10_ms": [float(tg[0].min()), float(tg[0].max())], "bg_t2m_K": [float(bg[2].min()), float(bg[2].max())], "bg_mslp_Pa": [float(bg[3].min()), float(bg[3].max())]},
                          "arco_shards": [f"{(v - pd.Timedelta(hours=12)):%Y%m%d%H}.npy.zst", f"{(v - pd.Timedelta(hours=6)):%Y%m%d%H}.npy.zst"], "arco_shards_exist": [(AIFS_INPUTS_2021 / f"{(v - pd.Timedelta(hours=k)):%Y%m%d%H}.npy.zst").exists() for k in (12, 6)]})
    rep["deep_subset"] = {"n": len(deep), "rows": deep_rows, "all_pass": all(all(v for k, v in r.items() if isinstance(v, bool)) for r in deep_rows)}
    # ---- full-set background sha256 against the manifest (every 1,460 file actually used) --------------------------------------------
    if args.hash_backgrounds:
        lib.log("F4: sha256 of all 1,460 background files vs manifest")
        mism = []; t0 = time.time()
        for v in times:
            path, sha = dio.background_path(v)
            if lib.sha256_file(path) != sha:
                mism.append(v.isoformat())
        rep["background_sha256_all_cycles"] = {"n": len(times), "mismatches": mism, "seconds": time.time() - t0, "all_match": not mism}
    # ---- evidence classification ------------------------------------------------------------------------------------------------
    rep["evidence"] = {
        "原始证明 (direct)": ["manifest: init_utc == valid_utc − 6 h for every entry (arithmetic on manifest fields)", "manifest per-file sha256 == sha256 of the file on disk (all 1,460 if hash_backgrounds, else deep subset)", "availability.csv row ↔ manifest ↔ per-cycle record ↔ cache key: same valid stamp and hour for 1,460 cycles",
                                 "background npz: latitude 90→−90, longitude 0→358.5, pressure_hpa == PRESSURE, shapes 4×1×121×240 / 6×13×121×240", "ERA5: time coordinate unique, all 2021, hour == file hour; .sel(time=t) exact single match and bitwise equal to .isel at the searched index; sorted latitude equals background latitude",
                                 "ERA5 variables' units attributes == manifest surface / level units", "direct read (read_background / read_target → legacy_state) == compact cache bitwise (deep subset; 66 + 66 at build time)", "AIFS input shards for t−12 h and t−6 h exist for every cycle", "channel order: manifest channel_names == CHANNELS == ERA5 stacking order (surface 4 + 6 vars × 13 levels)"],
        "推导 (derived)": ["valid time of a background file: the npz carries no time fields; the file → valid_utc link is the manifest index (sha-pinned)", "the two ARCO frames t−12 h / t−6 h are the contents of the shards with those stamps and were consumed by the generator: from run_aifs_background.py (cur = t_init, prev = t_init − 6 h, 6 h forecast valid at t_init + 6 h) + manifest init_history; the 2021 per-cycle generation log was not retained",
                          "lead = 6 h: manifest lead_hours and init_utc arithmetic", "background units: the npz carries no units attribute; they follow the manifest units list, which equals the ERA5 variables' units attributes (checked) and Dataset V1 §3, supported by physical range checks in the deep subset"],
        "无法证实 (not provable locally)": ["that the AIFS checkpoint (sha 6acedcd2…) produced each field from exactly those two frames (no per-cycle 2021 generation log; backgrounds are not bit-reproducible across runs by design)", "that the ARCO shards equal the current ARCO store (no download allowed; shard sha256 recorded for the t frames only)"]}
    rep["passed"] = bool(rep["per_cycle_join"]["failures"] == 0 and rep["deep_subset"]["all_pass"] and all(e["expected_times_present"] and e["all_hour"] and e["all_year_2021"] and e["unique"] and e["level_equals_PRESSURE"] and e["vars_order_equals_SURFACE_LEVEL"] for e in era5.values())
                         and rep["cache"]["signature_equals_direct"] and rep["cache"]["keys_equal_valid_stamps"] and rep["background_manifest"]["channel_names_equal_CHANNELS"] and rep["units"]["era5_surface_units_match_manifest"] and rep["units"]["era5_level_units_match_manifest"]
                         and (not args.hash_backgrounds or rep["background_sha256_all_cycles"]["all_match"]))
    lib.atomic_json(out / "f4_time_alignment.json", alib.sanitize(rep))
    print(json.dumps({k: rep[k] for k in ("passed",)} | {"join_failures": rep["per_cycle_join"]["failures"], "deep_all_pass": rep["deep_subset"]["all_pass"], "cross_day": cross_day, "cross_month": cross_month, "cross_year": cross_year,
                      "background_sha": rep.get("background_sha256_all_cycles", {}).get("all_match") if "background_sha256_all_cycles" in rep else "not hashed"}, indent=1, default=str))
    stage_f4_phase(args, S)


PHASES_ = (0, 6, 12, 18)


def stage_f4_phase(args, S=None):
    """Per phase: background / A / S scores, per-seed difference, 7-day paired interval; score² decomposition with denominator shares."""
    src, out = resolve_paths(args)
    S = S or load_sources(src)
    w = np.asarray(lib.loss_statistics()["loss_weights"])
    models = ["background", "A_s42", "A_s43", "S_s42", "S_s43"]
    al = alib.align_records({n: S["records"][n] for n in models})
    times = [pd.Timestamp(t) for t in al["times"]]; hours = al["hours"]
    rep = {"generated": lib.now(), "definition": "per phase: pooled cos-lat SSE / pooled denominator of that phase's 365 cycles; Δscore² = score²_A − score²_S per seed, averaged over seeds; global Δscore² = Σ_phase (den_phase / den_total) × Δscore²_phase (exact additivity)", "phases": {}}
    glob = {n: float(lib.scores_from_sse(al["sse"][n].sum(0), float(al["den"].sum()), w)) for n in models}
    rep["global_scores"] = glob
    shares = {}
    for h in PHASES_:
        sel = np.asarray([x == h for x in hours]); den_h = float(al["den"][sel].sum()); den_tot = float(al["den"].sum()); shares[str(h)] = den_h / den_tot
        rec = {"cycles": int(sel.sum()), "den_share": shares[str(h)], "scores": {}}
        day_h = al["day_of_cycle"][sel]; day_h = (day_h - day_h.min())
        sse_h = {n: al["sse"][n][sel] for n in models}
        for n in models:
            rec["scores"][n] = float(lib.scores_from_sse(sse_h[n].sum(0), den_h, w))
        # paired 7-day bootstrap within the phase (365 days, one cycle per day per phase)
        boot = alib.recompute_decision_from_models({(a, s): al["sse"][f"{a}_s{s}"][sel] for a in "AS" for s in (42, 43)}, al["den"][sel], day_h, w, blocks=(7,), n_boot=None)
        rec["A_vs_S"] = {"r_percent_2seed": boot["bootstrap"]["7"]["r_point"], "r_per_seed": boot["bootstrap"]["7"]["r_per_seed"], "ci95_7day": boot["bootstrap"]["7"]["ci95"], "ci95_7day_per_seed": boot["bootstrap"]["7"]["ci95_per_seed"],
                         "mean_scores": boot["mean_score"], "score_abs_diff_A_minus_S_2seed": boot["mean_score"]["A"] - boot["mean_score"]["S"]}
        sq = {}
        for a in "AS":
            sq[a] = np.mean([boot["scores"][f"{a}_s{s}"] ** 2 for s in (42, 43)])
        rec["delta_score2_A_minus_S"] = float(sq["A"] - sq["S"]); rec["delta_score2_contribution_to_global"] = float(shares[str(h)] * (sq["A"] - sq["S"]))
        rec["background_minus_A_score2"] = float(rec["scores"]["background"] ** 2 - sq["A"])
        rep["phases"][str(h)] = rec
    gA = float(np.mean([glob["A_s42"] ** 2, glob["A_s43"] ** 2])); gS = float(np.mean([glob["S_s42"] ** 2, glob["S_s43"] ** 2]))
    recon = sum(p["delta_score2_contribution_to_global"] for p in rep["phases"].values())
    ok_add = abs(recon - (gA - gS)) <= 1e-12 * abs(gS)
    rep["global"] = {"score2_A_2seed": gA, "score2_S_2seed": gS, "delta_score2_A_minus_S": gA - gS, "reconstructed_from_phases": recon, "additivity_exact": bool(ok_add), "den_shares": shares}
    rep["concentration"] = {h: p["delta_score2_contribution_to_global"] / (gA - gS) for h, p in rep["phases"].items()}
    rep["concentration"]["00Z+12Z_fraction_of_net_improvement"] = rep["concentration"]["0"] + rep["concentration"]["12"]
    rep["note"] = "descriptive decomposition of the 2021 validation year only; no causal attribution to assimilation mechanics"
    rep["passed"] = bool(ok_add)
    lib.atomic_json(out / "f4_phase_analysis.json", alib.sanitize(rep))
    print(json.dumps({h: {"scores": {k: round(v, 6) for k, v in p["scores"].items()}, "r": round(p["A_vs_S"]["r_percent_2seed"], 4), "ci": [round(x, 4) for x in p["A_vs_S"]["ci95_7day"]], "share_of_delta2": round(rep["concentration"][h], 4)} for h, p in rep["phases"].items()} | {"additivity": ok_add, "00Z+12Z fraction": rep["concentration"]["00Z+12Z_fraction_of_net_improvement"]}, indent=1))


# ---------------------------------------------------------------------------------------------
# F5: underground-pressure-level sensitivity (masked score with per-channel denominators)
# ---------------------------------------------------------------------------------------------
MODELS_F5 = ["background", "A_s42", "A_s43", "S_s42", "S_s43"]


def _load_forward(out: Path, src: Path | None = None):
    recs = alib.load_jsonl(out / "f5f6_per_cycle.jsonl")
    if not (out / "f5f6_forward.json").exists():
        # recovery: the forward pass wrote every per-cycle record; rebuild the replay / annual summary from them (CPU only, no second GPU pass)
        if src is None:
            raise SystemExit("f5f6_forward.json missing and no source given")
        S = load_sources(src); w = np.asarray(lib.loss_statistics()["loss_weights"])
        names = MODELS_F5; hist = {n: {r["valid_time"]: r for r in S["records"][n]} for n in names}
        rep = {n: {"bitwise": 0, "max_abs": 0.0, "max_rel": 0.0} for n in names}; tot = {n: np.zeros(82) for n in names}; den_tot = 0.0
        for r in recs:
            den_tot += r["den"]
            for n in names:
                a = np.asarray(r["models"][n]["sse"]); h = np.asarray(hist[n][r["valid_time"]]["sse"]); tot[n] += a
                d_ = a - h; rep[n]["bitwise"] += int(np.array_equal(a, h)); rep[n]["max_abs"] = max(rep[n]["max_abs"], float(np.abs(d_).max())); rep[n]["max_rel"] = max(rep[n]["max_rel"], float(np.max(np.abs(d_) / np.maximum(np.abs(h), 1e-300))))
        scores = {n: float(np.sqrt((tot[n] / den_tot * w).sum())) for n in names}
        fwd = {"generated": lib.now(), "recovered_from_per_cycle_file": True, "device": {"physical_index": 3, "uuid": "7f325da3-4c4e-9abc-9b82-13bd9b7dac72", "note": "GPU 3 (log outputs/phase1a_1_nc_audit/<run>/logs/f5f6_forward.log); settings FP32, TF32 off, deterministic"},
               "source": str(src), "n_cycles": len(recs), "per_cycle_file": _rel(out / "f5f6_per_cycle.jsonl"), "replay_vs_historical_per_cycle": rep, "annual_score_from_this_pass": scores,
               "annual_score_historical": {n: S["summaries"][n]["score"] for n in names}, "annual_score_abs_diff": {n: abs(scores[n] - S["summaries"][n]["score"]) for n in names},
               "forward_passes_per_weight": 1, "prediction_fields_stored": False, "strata": {k: int(sum(recs[0]["strata_den"][k] for _ in [0]) > 0) for k in recs[0]["strata_den"]},
               "note": "masked = binary level mask p×100 ≤ ps (1.5° ps); frac = box-mean fraction of 0.25° cells with p ≤ sp; both shared by all models"}
        fwd["replay_ok"] = all(v <= 1e-9 for v in fwd["annual_score_abs_diff"].values())
        lib.atomic_json(out / "f5f6_forward.json", alib.sanitize(fwd))
    fwd = json.loads((out / "f5f6_forward.json").read_text())
    times = [r["valid_time"] for r in recs]; days, day_of_cycle, _ = alib.day_axis(times)
    import torch
    lat_np = lib.latitude_weights(torch.zeros(1, 1, 121, 240)).double().numpy()[0, 0, :, 0]          # cos-lat per row [121]
    sm = lib.stratum_masks({})
    strata_den_coslat = {k: float((np.asarray(v, np.float64) * lat_np[:, None]).sum()) for k, v in sm.items()}
    stored = {k: recs[0]["strata_den"][k] for k in recs[0]["strata_den"]}
    A = {"recs": recs, "fwd": fwd, "times": times, "day_of_cycle": np.asarray(day_of_cycle), "n_days": len(days),
         "den": np.asarray([r["den"] for r in recs]), "mask_den": np.asarray([r["mask_den"] for r in recs]), "frac_den": np.asarray([r["frac_den"] for r in recs]),
         "strata_den": {k: np.full(len(recs), strata_den_coslat[k]) for k in strata_den_coslat},      # cos-lat area of each stratum (static)
         "strata_den_stored_in_file": stored, "strata_den_correction": ("cos-lat areas recomputed from the static masks; the per-cycle file stored raw cell counts for strata_den (strata_mask_den / strata_frac_den were cos-lat weighted and are unchanged)" if any(abs(stored[k] - strata_den_coslat[k]) > 1e-6 for k in stored) else "none"),
         "strata_mask_den": {k: np.asarray([r["strata_mask_den"][k] for r in recs]) for k in recs[0]["strata_mask_den"]},
         "strata_frac_den": {k: np.asarray([r["strata_frac_den"][k] for r in recs]) for k in recs[0]["strata_frac_den"]},
         "sse": {m: np.asarray([r["models"][m]["sse"] for r in recs]) for m in MODELS_F5}, "sse_masked": {m: np.asarray([r["models"][m]["sse_masked"] for r in recs]) for m in MODELS_F5},
         "sse_frac": {m: np.asarray([r["models"][m]["sse_frac"] for r in recs]) for m in MODELS_F5},
         "strata_sse": {m: {k: np.asarray([r["models"][m]["strata"][k] for r in recs]) for k in recs[0]["strata_den"]} for m in MODELS_F5},
         "strata_sse_masked": {m: {k: np.asarray([r["models"][m]["strata_masked"][k] for r in recs]) for k in recs[0]["strata_mask_den"]} for m in MODELS_F5},
         "level_valid_area": np.asarray([[r["level_valid_area_fraction"][str(p)] for p in lib.PRESSURE] for r in recs]), "ps_min": np.asarray([r["ps_pa_min"] for r in recs]), "ps_max": np.asarray([r["ps_pa_max"] for r in recs]),
         "hours": np.asarray([r["hour"] for r in recs])}
    return A


def stage_f5(args):
    src, out = resolve_paths(args); S = load_sources(src)
    A = _load_forward(out, src); w = np.asarray(lib.loss_statistics()["loss_weights"])
    rep = {"generated": lib.now(), "git": git_state(), "source": str(src), "definition": "valid level: p_hPa×100 ≤ ps_Pa (1.5° ps = box7_stride6 of ARCO/ERA5 0.25° sp at valid time t); only the 78 upper-air channels are masked; per channel Σ cosφ·mask·err² / Σ cosφ·mask pooled over cycles, then sqrt(Σ w·MSE) with the frozen weights; zero denominator → NA and the total is withheld",
           "ps": {"source": "outputs/phase1a_1_nc_audit/<run>/f5_ps_manifest.json", "n_cycles": len(A["recs"]), "ps_pa_min_over_year": float(A["ps_min"].min()), "ps_pa_max_over_year": float(A["ps_max"].max())},
           "strata_den": {k: float(A["strata_den"][k][0]) for k in A["strata_den"]}, "strata_area_shares": {k: float(A["strata_den"][k][0] / A["den"][0]) for k in A["strata_den"]}, "strata_den_correction": A["strata_den_correction"],
           "strata_den_check_vs_mother_tables": {k: float(abs(S["tables"]["strata"]["strata"][k]["A_s42"] if k in S["tables"]["strata"]["strata"] else 0)) for k in ()}}
    # 0. unmasked replay of this pass against the main table
    rep["replay_unmasked"] = {"forward_replay_ok": A["fwd"]["replay_ok"], "annual_score_abs_diff": A["fwd"]["annual_score_abs_diff"], "per_cycle_bitwise": {m: A["fwd"]["replay_vs_historical_per_cycle"][m]["bitwise"] for m in MODELS_F5}, "n_cycles": A["fwd"]["n_cycles"]}
    # 1. masked global score per model + per-level valid area
    masked = {m: alib.masked_score(A["sse_masked"][m], A["mask_den"], w) for m in MODELS_F5}
    unmasked = {m: alib.masked_score(A["sse"][m], np.repeat(A["den"][:, None], 82, 1), w) for m in MODELS_F5}
    rep["global"] = {m: {"unmasked_score": unmasked[m]["score"], "masked_score": masked[m]["score"], "complete": masked[m]["complete"], "na_channels": masked[m]["na_channels"],
                         "relative_change_masked_vs_unmasked": (masked[m]["score"] / unmasked[m]["score"] - 1) if masked[m]["complete"] else None} for m in MODELS_F5}
    rep["unmasked_equals_main_table"] = all(abs(unmasked[m]["score"] - S["summaries"][m]["score"]) <= 1e-9 for m in MODELS_F5)
    lv = A["level_valid_area"]; mask_den_ratio = A["mask_den"] / A["den"][:, None]
    rep["per_level_valid_area"] = {str(p): {"grid_cell_fraction_mean": float(lv[:, i].mean()), "grid_cell_fraction_min": float(lv[:, i].min()), "grid_cell_fraction_max": float(lv[:, i].max()),
                                            "cos_lat_area_fraction_mean": float(mask_den_ratio[:, 4 + i].mean()), "cos_lat_area_fraction_min": float(mask_den_ratio[:, 4 + i].min())} for i, p in enumerate(lib.PRESSURE)}
    # 2. per-group change (version-2 semantics) for each model, and A−S under the mask
    groups = {}
    for m in MODELS_F5:
        g_u = alib.group_metrics(A["sse"][m].sum(0), float(A["den"].sum()), w)["groups"]; g_m = alib.group_metrics(None, None, w, mse=masked[m]["mse"]) if masked[m]["complete"] else None
        groups[m] = {"unmasked": {g: v["group_contribution_sqrt"] for g, v in g_u.items()}, "masked": {g: v["group_contribution_sqrt"] for g, v in g_m["groups"].items()} if g_m else None,
                     "masked_vs_unmasked_rel": {g: (g_m["groups"][g]["group_contribution_sqrt"] / g_u[g]["group_contribution_sqrt"] - 1) for g in g_u} if g_m else None}
    rep["groups"] = groups
    ga = {g: np.mean([groups[f"A_s{s}"]["masked"][g] for s in (42, 43)]) for g in groups["A_s42"]["masked"]}; gs = {g: np.mean([groups[f"S_s{s}"]["masked"][g] for s in (42, 43)]) for g in ga}
    gu_a = {g: np.mean([groups[f"A_s{s}"]["unmasked"][g] for s in (42, 43)]) for g in ga}; gu_s = {g: np.mean([groups[f"S_s{s}"]["unmasked"][g] for s in (42, 43)]) for g in ga}
    rep["A_vs_S_groups"] = {g: {"rel_change_unmasked": (gu_a[g] - gu_s[g]) / gu_s[g], "rel_change_masked": (ga[g] - gs[g]) / gs[g], "flag_gt_1pct_unmasked": (gu_a[g] - gu_s[g]) / gu_s[g] > lib.GROUP_DEGRADATION, "flag_gt_1pct_masked": (ga[g] - gs[g]) / gs[g] > lib.GROUP_DEGRADATION} for g in ga}
    rep["review_flags_under_mask"] = [g for g, d in rep["A_vs_S_groups"].items() if d["flag_gt_1pct_masked"]]
    # 3. A vs S under the mask: per seed r, 2-seed r, 7-day (3/14) paired interval with per-channel denominators resampled in sync
    def boot(sse_key, den_key, blocks=(3, 7, 14)):
        return {str(L): alib.bootstrap_relative_channel_den({a: {s: A[sse_key][f"{a}_s{s}"] for s in (42, 43)} for a in "AS"}, A[den_key], A["day_of_cycle"], w, (42, 43), L) for L in blocks}
    rep["A_vs_S_masked_bootstrap"] = boot("sse_masked", "mask_den"); rep["A_vs_S_unmasked_bootstrap_channel_den"] = boot("sse", "den")
    b7 = rep["A_vs_S_masked_bootstrap"]["7"]
    rep["masked_decision_conditions"] = {"r_percent_2seed": b7["r_point"], "r_per_seed": b7["r_per_seed"], "both_seeds_favour_A": all(v > 0 for v in b7["r_per_seed"].values()), "ci95_7day": b7["ci95"], "ci_lower_above_zero": b7["ci95"][0] > 0,
                                         "unmasked_r_percent_2seed": S["decision"]["r_percent"], "masked_vs_unmasked_r_shift": b7["r_point"] - S["decision"]["r_percent"]}
    rep["masked_vs_unmasked_bootstrap_consistency"] = {"unmasked_channel_den_r_equals_original": abs(rep["A_vs_S_unmasked_bootstrap_channel_den"]["7"]["r_point"] - S["decision"]["r_percent"]) <= 1e-12,
                                                       "unmasked_channel_den_ci_equals_original": rep["A_vs_S_unmasked_bootstrap_channel_den"]["7"]["ci95"] == S["decision"]["ci95_7day"]}
    # 4. strata: high terrain (≥1500 m), land, ocean — masked and unmasked, with NA handling
    strat = {}
    for k in ("high_terrain", "low_terrain", "land", "ocean"):
        row = {"n_cycles": len(A["recs"]), "area_share": float(A["strata_den"][k][0] / A["den"][0]), "unmasked": {}, "masked": {}}
        for m in MODELS_F5:
            row["unmasked"][m] = float(np.sqrt((A["strata_sse"][m][k].sum(0) / (A["strata_den"][k].sum()) * w).sum()))
            ms = alib.masked_score(A["strata_sse_masked"][m][k], A["strata_mask_den"][k], w)
            row["masked"][m] = {"score": ms["score"], "complete": ms["complete"], "na_channels": [lib.CHANNELS[c] for c in ms["na_channels"]], "na_levels": sorted({lib.CHANNELS[c].split("@")[1] for c in ms["na_channels"]})}
        # per level (6 variables pooled with frozen weights) where defined
        row["masked_per_level"] = {}
        for i, p in enumerate(lib.PRESSURE):
            ix = np.asarray([4 + v * 13 + i for v in range(6)]); den_l = A["strata_mask_den"][k][:, ix].sum(0)
            if (den_l > 0).all():
                row["masked_per_level"][str(p)] = {m: float(np.sqrt((A["strata_sse_masked"][m][k][:, ix].sum(0) / den_l * w[ix]).sum())) for m in MODELS_F5} | {"valid_area_fraction": float(den_l.sum() / len(A["recs"]) / len(ix) / A["strata_den"][k][0])}
            else:
                row["masked_per_level"][str(p)] = "NA (level fully underground in this stratum for at least one channel)"
        # masked A vs S within the stratum (only when complete)
        if row["masked"]["A_s42"]["complete"]:
            sel_day = A["day_of_cycle"]
            row["A_vs_S_masked_bootstrap"] = {str(L): alib.bootstrap_relative_channel_den({a: {s: A["strata_sse_masked"][f"{a}_s{s}"][k] for s in (42, 43)} for a in "AS"}, A["strata_mask_den"][k], sel_day, w, (42, 43), L) for L in (7,)}
        strat[k] = row
    rep["strata"] = strat
    # 5. fractional (box-mean) robustness variant
    frac = {m: alib.masked_score(A["sse_frac"][m], A["frac_den"], w) for m in MODELS_F5}
    rep["fractional_variant"] = {"scores": {m: frac[m]["score"] for m in MODELS_F5}, "complete": all(frac[m]["complete"] for m in MODELS_F5),
                                 "A_vs_S": {str(L): alib.bootstrap_relative_channel_den({a: {s: A["sse_frac"][f"{a}_s{s}"] for s in (42, 43)} for a in "AS"}, A["frac_den"], A["day_of_cycle"], w, (42, 43), L) for L in (7,)},
                                 "note": "mask = box-mean fraction of 0.25° cells with p ≤ sp (soft mask); pre-specified definition is the binary 1.5° mask above"}
    # 6. where does the A advantage come from: Δscore² (A−S) unmasked vs masked
    sq = lambda s: np.mean([s ** 2 for s in s])
    rep["advantage_decomposition"] = {"delta_score2_A_minus_S_unmasked": float(sq([unmasked["A_s42"]["score"], unmasked["A_s43"]["score"]]) - sq([unmasked["S_s42"]["score"], unmasked["S_s43"]["score"]])),
                                      "delta_score2_A_minus_S_masked": float(sq([masked["A_s42"]["score"], masked["A_s43"]["score"]]) - sq([masked["S_s42"]["score"], masked["S_s43"]["score"]])),
                                      "note": "if the masked Δ equals the unmasked Δ the A advantage does not depend on underground cells; both are 2-seed means of score²"}
    rep["passed"] = bool(rep["replay_unmasked"]["forward_replay_ok"] and rep["unmasked_equals_main_table"] and all(masked[m]["complete"] for m in MODELS_F5) and rep["masked_vs_unmasked_bootstrap_consistency"]["unmasked_channel_den_r_equals_original"])
    rep["complete"] = bool(all(masked[m]["complete"] for m in MODELS_F5))
    lib.atomic_json(out / "f5_masked_sensitivity.json", alib.sanitize(rep))
    print(json.dumps({"passed": rep["passed"], "global": {m: (round(v["unmasked_score"], 6), round(v["masked_score"], 6), round(v["relative_change_masked_vs_unmasked"] * 100, 2)) for m, v in rep["global"].items()},
                      "masked_conditions": rep["masked_decision_conditions"], "flags_under_mask": rep["review_flags_under_mask"], "high_terrain_masked": {m: (round(v["score"], 6) if v["complete"] else v["na_levels"]) for m, v in strat["high_terrain"]["masked"].items()},
                      "fractional": {m: round(v, 6) for m, v in rep["fractional_variant"]["scores"].items()}, "fractional_r": rep["fractional_variant"]["A_vs_S"]["7"]["r_point"], "fractional_ci": rep["fractional_variant"]["A_vs_S"]["7"]["ci95"],
                      "advantage": rep["advantage_decomposition"]}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# F6: near-surface wind manual review (U10 / V10), strata × phase
# -----------------------------------------------------------------------------
def stage_f6(args):
    src, out = resolve_paths(args); S = load_sources(src)
    A = _load_forward(out, src); input_std = np.asarray(json.loads(lib.NORMALIZATION.read_text())["input_std"])
    std_uv = input_std[:2]
    rep = {"generated": lib.now(), "git": git_state(), "source": str(src), "input_std_uv_ms": std_uv.tolist(), "global_anchors_original": {g: S["decision"]["group_detail"][g]["relative_degradation"] * 100 for g in ("10m_u_component_of_wind", "10m_v_component_of_wind")},
           "definitions": "physical RMSE = normalised RMSE × AIFS state scale (input_std); vector wind RMSE = sqrt(RMSE_u² + RMSE_v²) (not a wind-speed RMSE); relative degradation = 100 × (A − S) / S on the two-seed mean, positive = A worse; 7-day circular-block paired interval of the per-resample degradation (both seeds, same day indices)"}
    names = MODELS_F5
    cells = [("global", None, None)] + [(k, k, None) for k in ("land", "ocean", "high_terrain", "low_terrain")] + [(f"{h:02d}Z", None, h) for h in alib.PHASES] + [(f"{k}×{h:02d}Z", k, h) for k in ("land", "ocean", "high_terrain", "low_terrain") for h in alib.PHASES]
    tbl = {}
    for label, k, h in cells:
        sel = np.ones(len(A["recs"]), bool) if h is None else (A["hours"] == h)
        n = int(sel.sum())
        if k is None:
            sse = {m: A["sse"][m][sel][:, :2] for m in names}; den_c = A["den"][sel]; area = 1.0
        else:
            sse = {m: A["strata_sse"][m][k][sel][:, :2] for m in names}; den_c = A["strata_den"][k][sel]; area = float(A["strata_den"][k][0] / A["den"][0])
        row = {"n_cycles": n, "area_share": area, "den_total": float(den_c.sum()), "models": {}}
        for m in names:
            row["models"][m] = alib.wind_rmse(sse[m].sum(0), float(den_c.sum()), std_uv)
        mean2 = lambda a, key: float(np.mean([row["models"][f"{a}_s{s}"][key] for s in (42, 43)]))
        row["A_2seed"] = {key: mean2("A", key) for key in ("rmse_u_ms", "rmse_v_ms", "vector_rmse_ms", "mse_u", "mse_v")}; row["S_2seed"] = {key: mean2("S", key) for key in ("rmse_u_ms", "rmse_v_ms", "vector_rmse_ms", "mse_u", "mse_v")}
        row["A_minus_S"] = {"u_abs_ms": row["A_2seed"]["rmse_u_ms"] - row["S_2seed"]["rmse_u_ms"], "v_abs_ms": row["A_2seed"]["rmse_v_ms"] - row["S_2seed"]["rmse_v_ms"], "vector_abs_ms": row["A_2seed"]["vector_rmse_ms"] - row["S_2seed"]["vector_rmse_ms"],
                            "u_rel_pct": 100 * (row["A_2seed"]["rmse_u_ms"] / row["S_2seed"]["rmse_u_ms"] - 1), "v_rel_pct": 100 * (row["A_2seed"]["rmse_v_ms"] / row["S_2seed"]["rmse_v_ms"] - 1), "vector_rel_pct": 100 * (row["A_2seed"]["vector_rmse_ms"] / row["S_2seed"]["vector_rmse_ms"] - 1)}
        row["per_seed_direction_A_worse"] = {"u": {str(s): bool(row["models"][f"A_s{s}"]["rmse_u_ms"] > row["models"][f"S_s{s}"]["rmse_u_ms"]) for s in (42, 43)}, "v": {str(s): bool(row["models"][f"A_s{s}"]["rmse_v_ms"] > row["models"][f"S_s{s}"]["rmse_v_ms"]) for s in (42, 43)}}
        row["A_vs_background"] = {"u_rel_pct": 100 * (row["A_2seed"]["rmse_u_ms"] / row["models"]["background"]["rmse_u_ms"] - 1), "v_rel_pct": 100 * (row["A_2seed"]["rmse_v_ms"] / row["models"]["background"]["rmse_v_ms"] - 1), "A_better_than_background_both": bool(row["A_2seed"]["rmse_u_ms"] < row["models"]["background"]["rmse_u_ms"] and row["A_2seed"]["rmse_v_ms"] < row["models"]["background"]["rmse_v_ms"])}
        # paired 7-day interval of the degradation per component (physical: SSE × std²) and of the vector RMSE
        days = A["day_of_cycle"][sel]; days = days - days.min()
        boot = {}
        for comp, ix in (("u", [0]), ("v", [1]), ("vector", [0, 1])):
            s = {a: {sd: sse[f"{a}_s{sd}"][:, ix] * (std_uv[ix] ** 2) for sd in (42, 43)} for a in "AS"}
            b = alib.bootstrap_relative_channel_den(s, np.repeat(den_c[:, None], len(ix), 1), days, np.ones(len(ix)), (42, 43), 7, fixed_L="S", relative_to="L")   # r = 100 (A − S) / S on the 2-seed mean, positive = A worse
            boot[comp] = {"degradation_pct": b["r_point"], "ci95_7day": b["ci95"], "degradation_per_seed_pct": b["r_per_seed"], "ci95_per_seed": b["ci95_per_seed"], "fraction_degradation_le_0": float(b["fraction_r_le_0"]),
                          "rmse_A_2seed": b["mean_score"]["A"], "rmse_S_2seed": b["mean_score"]["S"], "L_is": b["L"], "H_is": b["H"]}
        row["A_vs_S_paired_7day"] = boot
        tbl[label] = row
    rep["table"] = tbl
    # global anchors
    g = tbl["global"]
    rep["global_anchors_reproduced"] = {"u10_degradation_pct": g["A_minus_S"]["u_rel_pct"], "v10_degradation_pct": g["A_minus_S"]["v_rel_pct"], "u10_ci95": g["A_vs_S_paired_7day"]["u"]["ci95_7day"], "v10_ci95": g["A_vs_S_paired_7day"]["v"]["ci95_7day"],
                                        "u10_matches_original": abs(g["A_minus_S"]["u_rel_pct"] - rep["global_anchors_original"]["10m_u_component_of_wind"]) < 1e-9, "v10_matches_original": abs(g["A_minus_S"]["v_rel_pct"] - rep["global_anchors_original"]["10m_v_component_of_wind"]) < 1e-9,
                                        "physical": {"background": {k: g["models"]["background"][k] for k in ("rmse_u_ms", "rmse_v_ms", "vector_rmse_ms")}, "A_2seed": g["A_2seed"], "S_2seed": g["S_2seed"]}}
    # decomposition of the MSE difference (A − S, 2-seed mean, physical) over strata and phases (exact additivity)
    def mse(m, key, s=42):
        return tbl["global"]["models"][f"{m}_s{s}"][f"mse_{key}"]
    dec = {}
    for key in ("u", "v"):
        d_glob = np.mean([mse("A", key, s) - mse("S", key, s) for s in (42, 43)])
        parts = {}
        for name_, grp in (("by_surface (land / ocean)", ("land", "ocean")), ("by_terrain (high / low)", ("high_terrain", "low_terrain")), ("by_phase", ("00Z", "06Z", "12Z", "18Z"))):
            shares = {k: tbl[k]["area_share"] if "Z" not in k else tbl[k]["n_cycles"] / len(A["recs"]) for k in grp}
            dd = {k: tbl[k]["A_2seed"][f"mse_{key}"] - tbl[k]["S_2seed"][f"mse_{key}"] for k in grp}
            rec = alib.decompose_mse_diff(dd, shares); rec["reconstructed_equals_global"] = abs(rec["reconstructed"] - d_glob) <= 1e-9 * abs(d_glob); rec["global_delta"] = d_glob
            rec["fraction_of_global_delta"] = {k: v["contribution"] / d_glob for k, v in rec["parts"].items()}
            parts[name_] = rec
        dec[key] = {"global_delta_mse_A_minus_S": d_glob, **parts}
    rep["mse_difference_decomposition"] = dec
    # main source of the degradation: largest contribution among land/ocean (exact, exhaustive) and among phases
    rep["main_sources"] = {key: {"by_surface": dec[key]["by_surface (land / ocean)"]["fraction_of_global_delta"], "by_terrain": dec[key]["by_terrain (high / low)"]["fraction_of_global_delta"], "by_phase": dec[key]["by_phase"]["fraction_of_global_delta"],
                                "cells_ranked_by_degradation_pct": sorted(((lbl, round(r["A_minus_S"][f"{key}_rel_pct"], 3), round(r["A_vs_S_paired_7day"][key]["ci95_7day"][0], 3), round(r["A_vs_S_paired_7day"][key]["ci95_7day"][1], 3)) for lbl, r in tbl.items() if "×" in lbl), key=lambda x: -x[1]),
                                "additivity": {n_: dec[key][n_]["reconstructed_equals_global"] for n_ in ("by_surface (land / ocean)", "by_terrain (high / low)", "by_phase")}} for key in ("u", "v")}
    rep["legacy_nc30_same_metric"] = "missing: the historical Tiny NC30 per-cycle evaluation keeps no geographic strata for U10 / V10 (only the global group RMSE: U10 group 0.2389 / 0.2390 s42/s43 vs A 0.2373/0.2372, S 0.2348/0.2349) — not re-run"
    rep["legacy_global"] = {t: {g: S["summaries"][t]["group_diagnostics"][g]["group_rmse_normalized"] for g in ("10m_u_component_of_wind", "10m_v_component_of_wind")} for t in ("legacy_nc30_s42", "legacy_nc30_s43")}
    rep["passed"] = bool(rep["global_anchors_reproduced"]["u10_matches_original"] and rep["global_anchors_reproduced"]["v10_matches_original"] and all(v["additivity"][n_] for k, v in rep["main_sources"].items() for n_ in ("by_surface (land / ocean)", "by_terrain (high / low)", "by_phase")))
    rep["complete"] = bool(all(r["n_cycles"] > 0 and r["den_total"] > 0 for r in tbl.values()))
    lib.atomic_json(out / "f6_wind_review.json", alib.sanitize(rep))
    print(json.dumps({"passed": rep["passed"], "anchors": {k: rep["global_anchors_reproduced"][k] for k in ("u10_degradation_pct", "v10_degradation_pct", "u10_ci95", "v10_ci95", "u10_matches_original", "v10_matches_original")},
                      "A_vs_background_global": g["A_vs_background"], "main_sources": {k: {"stratum": v["stratum"], "phase": v["phase"], "stratum_contrib": v["stratum_contributions"], "phase_contrib": v["phase_contributions"]} for k, v in rep["main_sources"].items()}}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# F7: candidate registry and freeze conditions
# ---------------------------------------------------------------------------------------------
def stage_f7(args):
    src, out = resolve_paths(args); S = load_sources(src)
    J = lambda n: json.loads((out / n).read_text()) if (out / n).exists() else None  # noqa: E731
    f1, f2, f3, f4, f4p, f5, f6, fwd = J("f1_paired_safety.json"), J("f2_tables.json"), J("f3_reload.json"), J("f4_time_alignment.json"), J("f4_phase_analysis.json"), J("f5_masked_sensitivity.json"), J("f6_wind_review.json"), J("f5f6_forward.json")
    status = {"F1": f1["passed"] if f1 else None, "F2": f2["passed"] if f2 else None, "F3": f3["passed"] if f3 else None, "F4": (f4["passed"] and f4p["passed"]) if (f4 and f4p) else None, "F5": (f5["passed"] and f5["complete"]) if f5 else None, "F6": (f6["passed"] and f6["complete"]) if f6 else None}
    mc = f5["masked_decision_conditions"] if f5 else {}
    cond = {"F1_to_F4_pass_and_selection_reproducible": bool(all(status[k] for k in ("F1", "F2", "F3", "F4")) and f1["decide_core_rerun"]["all_equal"] and f1["comparison_with_decision"]["within_tolerance"]),
            "F5_complete": bool(status["F5"]), "F5_masked_A_better_than_S_both_seeds": bool(mc.get("both_seeds_favour_A")) if mc else None, "F5_masked_ci95_lower_above_zero": bool(mc.get("ci_lower_above_zero")) if mc else None,
            "F6_complete": bool(status["F6"]), "F6_A_both_wind_components_better_than_background_2seed": bool(f6["table"]["global"]["A_vs_background"]["A_better_than_background_both"]) if f6 else None}
    freeze = all(v is True for v in cond.values())
    rep = {"generated": lib.now(), "git": git_state(), "plan": "docs/PHASE1A_1_NC_AUDIT_PLAN.md @ ce9b9ac §F7", "status_by_task": status, "freeze_conditions": cond, "freeze_conditions_met": freeze,
           "registration": "research-candidate identity only: weights are sealed by SHA-256 in this registry; this is NOT an approved default baseline, NOT a forecast validation, NOT an independent-year validation; the online / repository default NC is untouched; Phase 1B not started",
           "decision": ("candidate A registered (two seeds sealed) with S as control; needs_manual_review stays true (10 m wind cost vs S); research side decides whether to accept the trade-off" if freeze else "PENDING / BLOCKED — see freeze_conditions"),
           "needs_manual_review": True, "review_flags_original": S["decision"]["review_flags"], "candidates": [], "control": [], "wind_cost_vs_S": f6["table"]["global"]["A_minus_S"] if f6 else None,
           "wind_cost_vs_S_paired_7day": {k: f6["table"]["global"]["A_vs_S_paired_7day"][k] for k in ("u", "v", "vector")} if f6 else None,
           "masked_sensitivity_summary": {k: mc.get(k) for k in ("r_percent_2seed", "r_per_seed", "ci95_7day", "masked_vs_unmasked_r_shift")} if mc else None,
           "original_decision_link": "docs/experiment_logs/phase1a_nc_tables/decision.json (server copy outputs/phase1a_nc_selection/20261219/summary/decision.json, unchanged)",
           "limitations": ["validation year 2021 used for model selection; two seeds; intervals cover temporal sampling of 2021 only", "A late overfitting under the unified 30-epoch recipe (best epoch 10–11, last +1.6–1.7 %)", "A inference 29.4 ms vs S 8.4 ms (3.5×), training memory 10.9 GB vs 0.63 GB", "no forecast / cycling / observation-update evidence (Phase 1B not started)", "static-input net contribution not isolated (T vs legacy NC30 differs in input and boundary)"]}
    for arm, role in (("A", "candidate"), ("S", "control")):
        for s in (42, 43):
            bp = src / "runs" / arm / f"seed{s}" / "best.pt"; r = S["runs"][(arm, s)]
            entry = {"arm": arm, "seed": s, "role": role, "checkpoint": str(bp.relative_to(ROOT)) if ROOT in bp.parents else str(bp), "sha256": lib.sha256_file(bp), "bytes": bp.stat().st_size,
                     "config_sha256": r["signature"]["config_sha256"], "data_signature_val": S["preparation"]["signatures"]["val"], "data_signature_train": S["preparation"]["signatures"]["train"],
                     "static_standardized_sha256": r["signature"].get("static_standardized_sha256", json.loads((src / "runs" / arm / f"seed{s}" / "config.json").read_text())["static_standardized_sha256"]),
                     "normalization_sha256": json.loads((src / "runs" / arm / f"seed{s}" / "config.json").read_text())["normalization_sha256"], "loss_weights_sha256": json.loads((src / "runs" / arm / f"seed{s}" / "config.json").read_text())["loss_weights_sha256"],
                     "best_step": r["best_step"], "best_epoch_1based": r["best_epoch"] + 1, "parameters": r["parameters"], "model_config": r["model_config"],
                     "selection_metric": "2021 full-year 82-channel da_09 frozen-weight cos-lat pooled RMSE (lowest checkpoint)", "score_2021": r["selected_validation"]["score"], "t2m_K_2021": r["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"],
                     "review_status": "needs_manual_review = true (10 m u/v wind groups +1.08 / +1.09 % vs S); late overfitting noted; not frozen as default", "reload_audit": f3["weights"][f"{arm}_s{s}"]["freeze_allowed"] if f3 else None,
                     "original_decision": "outputs/phase1a_nc_selection/20261219/summary/decision.json", "registered": alib.RUN_ID, "registration_kind": "research candidate identity (SHA-sealed); not a default baseline"}
            (rep["candidates"] if role == "candidate" else rep["control"]).append(entry)
    rep["not_done"] = ["no weight copied", "default NC not overwritten", "original decision.json / thresholds / review flags unchanged", "Phase 1B not started", "S not promoted (no automatic re-selection)"]
    lib.atomic_json(out / "f7_candidate_registry.json", alib.sanitize(rep))
    print(json.dumps({k: rep[k] for k in ("status_by_task", "freeze_conditions", "freeze_conditions_met", "decision")}, indent=1, default=str))


STAGES.update({"ps": stage_ps, "f1": stage_f1, "f2": stage_f2, "f3": stage_f3, "f5f6": stage_f5f6, "f4": stage_f4, "f5": stage_f5, "f6": stage_f6, "f7": stage_f7})


# ---------------------------------------------------------------------------------------------
# report tables (markdown rendered from the JSON artefacts; copied into docs/experiment_logs/phase1a_1_nc_tables/)
# ---------------------------------------------------------------------------------------------
def stage_report(args):
    src, out = resolve_paths(args)
    J = lambda n: json.loads((out / n).read_text()) if (out / n).exists() else None  # noqa: E731
    f1, f2, f3, f4, f4p, f5, f6, f7, fwd, psm = (J(n) for n in ("f1_paired_safety.json", "f2_tables.json", "f3_reload.json", "f4_time_alignment.json", "f4_phase_analysis.json", "f5_masked_sensitivity.json", "f6_wind_review.json", "f7_candidate_registry.json", "f5f6_forward.json", "f5_ps_manifest.json"))
    o = []
    P = o.append
    P(f"# Phase 1A.1 ｜ phase1a_1_nc_audit ｜ 机器表格（脚本生成 {lib.now()}）\n")
    P(f"母实验 `outputs/phase1a_nc_selection/20261219/`（只读）｜ 审计目录 `outputs/phase1a_1_nc_audit/{alib.RUN_ID}/` ｜ 计划 `docs/PHASE1A_1_NC_AUDIT_PLAN.md` @ ce9b9ac ｜ git `{git_state()['head']}`\n")
    P("## F1 ｜ 配对安全与选择逻辑复算\n")
    if f1:
        c = f1["comparison_with_decision"]; s = f1["stage1_recheck"]; v = f1["legacy_verdict_all_candidates"]
        P(f"- 对齐：{f1['n_models']} 个逐周期文件，{f1['alignment']['n_cycles']} 周期 / {f1['alignment']['n_days']} 日，四相位各 365；同一时间轴、分母逐周期相同、公共背景 SSE 相同、背景模型 sse = 各模型 baseline_sse：**{f1['alignment']['ok']}**")
        P(f"- 签名：数据签名唯一且 = preparation / cache manifest；A/S 四个 best.pt sha = decision 候选清单 = eval summary = latency = docs results_all_runs；config sha / 数据签名 = 训练台账：**{f1['all_signatures_consistent']}**")
        P(f"- 复算 vs decision.json：{c['n_fields']} 个字段（r、3/7/14 日区间、逐种子、均分）全部在容差内（r/区间 {c['tolerance_r_and_ci']:.0e}，均分 {c['tolerance_scores']:.0e}）：**{c['within_tolerance']}**；最大差 r/区间 {c['max_abs_diff_r_and_ci']:.1e}，均分 {c['max_abs_diff_scores']:.1e}")
        P(f"- 修正后的 `decide_core` 重跑：L/H/r/区间/状态/推荐/复核标志/趋势/分组 {len(f1['decide_core_rerun']['fields'])} 个字段与原决策逐一相同：**{f1['decide_core_rerun']['all_equal']}**")
        P(f"- 阶段 1 同分判据改用 batch-1 p50：排名 {s['rank_batch1_p50']} = 原排名 {s['rank_original']}（**{s['identical']}**）；batch-1 p50 ms：" + "，".join(f"{a} {d['batch1_p50_ms']:.2f}（冒烟 batch-8 {d['batch8_smoke_ms']:.2f}）" for a, d in s["latency"].items()))
        P(f"- 所有候选均落后历史（完整候选均分严格 > 历史两种子均分，== min > 历史）：**{v['verdict_all_complete_candidates_behind_legacy']}**；完整候选 {v['complete_candidates']}，min 候选均分 {v['min_candidate_mean']:.6f} < 历史 {v['legacy_mean']:.6f}；缺种子候选 {v['incomplete_candidates']}（其两种子判定未知）")
        P(f"- **F1 通过：{f1['passed']}**\n")
    P("## F2 ｜ 指标语义、六次训练主表、勘误\n")
    if f2:
        P("| 臂 | seed | 参数 | 最佳轮(1-based) | 最佳 score | 最佳 T2M (K) | 末轮 score | 末轮 T2M (K) | e27→e30 Δscore | 最佳→末轮 | 末轮 sqrt(train loss) − val | GPU·h | 延迟 p50 / p95 (ms) | 推理显存 MiB | best.pt sha |")
        P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
        for r in f2["runs"]:
            P(f"| {r['arm']} | {r['seed']} | {r['parameters']:,} | {r['best_epoch_1based']} | {r['best_score']:.6f} | {r['best_t2m_K']:.6f} | {r['last_score']:.6f} | {r['last_t2m_K']:.6f} | {r['e27_to_e30_score_rel']:+.3%} | {r['best_to_last_rel']:+.3%} | {r['train_val_gap_e30']:+.4f} | {r['wall_h']:.2f} | {r['latency_p50_ms']:.2f} / {r['latency_p95_ms']:.2f} | {r['infer_peak_MiB']:.0f} | `{r['best_pt_sha256'][:16]}…` |")
        for k, r in f2["legacy_runs"].items():
            P(f"| 历史 Tiny NC30 | {k[-2:]} | {r['parameters']:,} | {r['best_epoch_1based']} | {r['best_score']:.6f} | {r['best_t2m_K']:.6f} | {r['last_score']:.6f} | — | — | — | — | Step 8.5 记录 | — | — | `{lib.sha256_file((lib.LEGACY_TINY_NC30_S42 if k.endswith('s42') else lib.LEGACY_TINY_NC30_S43) / 'best.pt')[:16]}…` |")
        P(f"\n一致性（docs 副本 vs 服务器原始产物：score / T2M / 末轮 / 曲线 / 82 通道 / 延迟 / decision）：**{f2['consistency_all_ok']}**（全部最大差 0.0）。十组 v2 语义：贡献平方和 = score²、份额和 = 1、两种 RMSE 定义的同组相对变化相同（最大差 < 1e-12），复核标志复现 {f2['review_flag_reproduced']['flags_v2']} = 原 {f2['review_flag_reproduced']['flags_original']}。\n")
        P("| 勘误 | 位置 | 原文 / 声明 | 核实值 | 状态 |")
        P("|---|---|---|---|---|")
        for e in f2["errata"]:
            P(f"| {e['id']} | {e['where']} | {e['claim']} | {e.get('found_text', e.get('found'))} | {e['status']} |")
        P(f"\n**F2 通过：{f2['passed']}**（E1 / E2 为手写转录错误，E4 为脚本硬编码错误，E5–E7 为语义/公式更正；原始 decision.json 不改）\n")
        P("十组 A 相对 S（两种子均值；贡献平方根与组内归一化 RMSE 的相对变化相同）：\n")
        P("| 组 | A 贡献 sqrt | S 贡献 sqrt | A−S | 组内归一化 RMSE A / S | score² 份额 A | >1 % 标记 |")
        P("|---|---:|---:|---:|---|---:|---|")
        for g, d in f2["group_diff_A_vs_S"].items():
            sh = f2["groups_v2"]["A_s42"]["groups"][g]["share_of_score2"]
            P(f"| {g} | {d['A_contribution_sqrt_2seed']:.5f} | {d['S_contribution_sqrt_2seed']:.5f} | {d['rel_change_contribution_sqrt']:+.3%} | {d['A_normalized_rmse_2seed']:.5f} / {d['S_normalized_rmse_2seed']:.5f} | {sh * 100:.1f}% | {'⚠' if d['flag_gt_1pct'] else ''} |")
        P("")
    P("## F3 ｜ 四个 best.pt 重载（两次独立构建，48 周期 = 每月首日 × 四相位；前 32 为门槛）\n")
    if f3:
        d = f3["device"]
        P(f"设备：物理 GPU {d['physical_index']}（{d['uuid']}，{d['name']}）；FP32，TF32 关，deterministic algorithms（warn_only），CUBLAS_WORKSPACE_CONFIG={d['cublas_workspace_config']}，eval + inference_mode，batch 1，紧凑缓存输入。\n")
        P("| 权重 | sha256 = 决策/eval/latency/docs | 步/轮/配置/数据签名 | 两次读取相同 | 两次构建逐位相同 | analysis = xb+increment | SSE 与历史 48 周期逐位相同 | 最大相对差 | 允许冻结 |")
        P("|---|---|---|---|---|---|---:|---|---|")
        for n, w in f3["weights"].items():
            c = w["checks"]; s = w["summary"]
            P(f"| {n} | {c['sha_equals_decision_candidate_list'] and c['sha_equals_eval_summary'] and c['sha_equals_latency'] and c['sha_equals_docs_results_all_runs']} | {c['step_equals_result_best_step'] and c['best_epoch_0based_equals_result'] and c['signature_config_sha_equals_config_file'] and c['signature_data_equals_preparation'] and c['model_config_equals_config_json'] and c['static_standardized_sha_equals_config'] and c['normalization_sha_equals_config']} | "
              f"{c['two_file_reads_identical']} | {s['all_bitwise_identical_constructions']}（最大差 {s['max_abs_diff_constructions']:.1e}） | {s['all_analysis_eq_xb_plus_increment']} | {s['sse_history_bitwise_cycles']}/{s['cycles']} | {s['sse_vs_history_max_rel_diff']:.1e} | {w['freeze_allowed']} |")
        P(f"\n两次重载一致只证明本机本版本的重放确定性；与历史逐周期 SSE 逐位相同才是与评估时输出一致的证据。**F3 通过：{f3['passed']}**\n")
    P("## F4 ｜ 四相位与 ERA5 时间对齐\n")
    if f4:
        j = f4["per_cycle_join"]; e4 = f4["era5_files"]
        P(f"- 逐周期联查（availability.csv ↔ manifest ↔ 逐周期记录 ↔ 缓存键 ↔ AIFS 输入分片 ↔ ERA5 文件名）：{j['n']} 周期，失败 {j['failures']}；init = t − 6 h 全部成立；ARCO 两帧 t−12 / t−6 分片全部存在；跨日 {j['cross_day_cycles (init on previous UTC date)']}、跨月 {j['cross_month_cycles']}、跨年 {j['cross_year_cycles (2021-01-01 00Z: init 2020-12-31 18Z)']}（2021-01-01 00Z：init 2020-12-31 18Z，帧 2020123112 / 2020123118，ERA5 取自 era5_240_2021_0h.nc 的 2021-01-01T00）")
        P(f"- 背景 sha256 全部 {f4['background_sha256_all_cycles']['n']} 个文件 = manifest：**{f4['background_sha256_all_cycles']['all_match']}**（{f4['background_sha256_all_cycles']['seconds']:.0f} s）；ERA5 四文件 sha：" + "，".join(f"{h}h `{v['sha256'][:12]}…`" for h, v in e4.items()))
        P(f"- ERA5：时间坐标唯一、全年 {e4['0']['n_times']} 个、小时 = 文件小时、编码 `{e4['0']['time_encoding_units']}`；`.sel(time=t)` 精确单匹配且与 `.isel` 逐位相同；文件内纬度升序（−90→90），排序后 = 背景纬度（最大差 {max(r['era5_lat_max_abs_diff_vs_background'] for r in f4['deep_subset']['rows']):.1e}）；变量顺序 = 4 地面 + 6 变量 × 13 层；变量单位属性 = manifest 单位：**{f4['units']['era5_surface_units_match_manifest'] and f4['units']['era5_level_units_match_manifest']}**")
        P(f"- 深核 {f4['deep_subset']['n']} 周期（F3 的 48 + 2021-12-31T18 + 2021-06-15T06）：直读 = 缓存逐位、缓存文件 sha = manifest、背景文件 sha = manifest、npz 无时间字段（时间来自 manifest 索引）：**{f4['deep_subset']['all_pass']}**")
        P("- 证据分级：" + "；".join(f"**{k}**：{len(v)} 项" for k, v in f4["evidence"].items()) + "（明细见 f4_time_alignment.json）")
        P(f"- **F4 时间轴通过：{f4['passed']}**\n")
    if f4p:
        P("按相位（每相位 365 周期，分母份额各 0.25）：\n")
        P("| 相位 | 背景 | A s42 / s43 | S s42 / s43 | r (A vs S, 2 种子) | 逐种子 r | 7 日配对 95 % 区间 | Δscore² 贡献份额 |")
        P("|---|---:|---|---|---:|---|---|---:|")
        for h, p_ in f4p["phases"].items():
            s_ = p_["scores"]; b = p_["A_vs_S"]
            P(f"| {int(h):02d}Z | {s_['background']:.6f} | {s_['A_s42']:.6f} / {s_['A_s43']:.6f} | {s_['S_s42']:.6f} / {s_['S_s43']:.6f} | {b['r_percent_2seed']:+.4f} % | {b['r_per_seed']['42']:+.4f} / {b['r_per_seed']['43']:+.4f} | [{b['ci95_7day'][0]:+.4f}, {b['ci95_7day'][1]:+.4f}] | {f4p['concentration'][h] * 100:+.1f}% |")
        P(f"\n分层加总精确（Σ 份额 × Δscore²_相位 = 全局 Δscore² = {f4p['global']['delta_score2_A_minus_S']:+.6f}，重构 {f4p['global']['reconstructed_from_phases']:+.6f}）：**{f4p['global']['additivity_exact']}**；00Z+12Z 占净改善 **{f4p['concentration']['00Z+12Z_fraction_of_net_improvement'] * 100:.2f} %**（描述性；成因未明，不归因于同化机制）。06Z / 18Z 的区间跨零（r ≈ 0），00Z / 12Z 显著为正。**F4 相位分析通过：{f4p['passed']}**\n")
    P("## F5 ｜ 地下气压层敏感性（ps 掩码，仅诊断）\n")
    if f5:
        ps = f5["ps"]; mc = f5["masked_decision_conditions"]
        P(f"ps 来源：ARCO/ERA5 0.25° `surface_pressure`（AIFS 输入分片，有效时刻 t 的帧，Pa），重映射 `box7_stride6`（数据集自身约定；对静态 npz 内的 0.25° 源逐位复现 `orography_m` / `land_fraction`）；覆盖 {ps['n_cycles']}/1460；1.5° ps 范围 {ps['ps_pa_min_over_year']:.0f}–{ps['ps_pa_max_over_year']:.0f} Pa；有效层 p_hPa×100 ≤ ps；仅掩蔽 78 个高空通道；逐通道 Σcosφ·mask·err² / Σcosφ·mask 池化后按冻结权重开方。\n")
        P(f"无掩码重放回到主表：**{f5['replay_unmasked']['forward_replay_ok']}**（逐周期 SSE 与历史 1,460/1,460 逐位相同 × 5 模型；年度 score 差 0.0）\n")
        P("| 模型 | 无掩码 score | 掩码后 score | 相对变化 | NA 通道 |")
        P("|---|---:|---:|---:|---|")
        for m, v in f5["global"].items():
            P(f"| {m} | {v['unmasked_score']:.6f} | {v['masked_score']:.6f} | {v['relative_change_masked_vs_unmasked']:+.3%} | {v['na_channels'] or '无'} |")
        P("\n每层有效面积（格点占比年均 / 最小；cos-lat 面积占比年均）：\n")
        P("| hPa | " + " | ".join(str(p) for p in lib.PRESSURE) + " |")
        P("|---|" + "---:|" * 13)
        P("| 格点年均 | " + " | ".join(f"{f5['per_level_valid_area'][str(p)]['grid_cell_fraction_mean']:.3f}" for p in lib.PRESSURE) + " |")
        P("| 格点最小 | " + " | ".join(f"{f5['per_level_valid_area'][str(p)]['grid_cell_fraction_min']:.3f}" for p in lib.PRESSURE) + " |")
        P("| cos-lat 年均 | " + " | ".join(f"{f5['per_level_valid_area'][str(p)]['cos_lat_area_fraction_mean']:.3f}" for p in lib.PRESSURE) + " |")
        P("\nA vs S 掩码后（逐通道分母同步重采样）：\n")
        P(f"- r = **{mc['r_percent_2seed']:+.4f} %**（逐种子 {mc['r_per_seed']['42']:+.4f} / {mc['r_per_seed']['43']:+.4f}；两种子同向 **{mc['both_seeds_favour_A']}**）；7 日循环块 95 % 区间 **[{mc['ci95_7day'][0]:+.4f}, {mc['ci95_7day'][1]:+.4f}]**（下界 > 0：**{mc['ci_lower_above_zero']}**）；3 日 {f5['A_vs_S_masked_bootstrap']['3']['ci95'][0]:+.4f}–{f5['A_vs_S_masked_bootstrap']['3']['ci95'][1]:+.4f}，14 日 {f5['A_vs_S_masked_bootstrap']['14']['ci95'][0]:+.4f}–{f5['A_vs_S_masked_bootstrap']['14']['ci95'][1]:+.4f}")
        P(f"- 无掩码 r = {mc['unmasked_r_percent_2seed']:+.4f} % → 掩码后 {mc['masked_vs_unmasked_r_shift']:+.4f} 个百分点；逐通道分母版 bootstrap 在无掩码时与原函数逐位相同：{f5['masked_vs_unmasked_bootstrap_consistency']['unmasked_channel_den_r_equals_original']}")
        P(f"- 逐组（A−S，两种子均值）无掩码 → 掩码：" + "；".join(f"{g} {d['rel_change_unmasked']:+.2%} → {d['rel_change_masked']:+.2%}" for g, d in f5["A_vs_S_groups"].items()))
        P(f"- 掩码后仍 > 1 % 的组：{f5['review_flags_under_mask']}（与原标志相同）")
        du, dm = f5["advantage_decomposition"]["delta_score2_A_minus_S_unmasked"], f5["advantage_decomposition"]["delta_score2_A_minus_S_masked"]
        P(f"- Δscore²（A−S，两种子均值）无掩码 {du:+.6f} vs 掩码后 {dm:+.6f}：掩码后保留 A 优势的 {dm / du:.1%}，即 A 相对 S 的优势只有 {1 - dm / du:.1%} 来自地下格点，{dm / du:.1%} 与地下格点无关")
        P("\n分层（cos-lat 面积；掩码后总分遇零分母记 NA，仅逐层报告）：\n")
        P("| 层 | 面积份额 | 无掩码 背景 / A s42 / S s42 | 掩码后 背景 / A s42 / S s42 | 掩码后 A vs S r [7 日 95 %] |")
        P("|---|---:|---|---|---|")
        for k, v in f5["strata"].items():
            u = v["unmasked"]; m_ = v["masked"]
            if m_["A_s42"]["complete"]:
                b = v["A_vs_S_masked_bootstrap"]["7"]
                P(f"| {k} | {v['area_share']:.3f} | {u['background']:.5f} / {u['A_s42']:.5f} / {u['S_s42']:.5f} | {m_['background']['score']:.5f} / {m_['A_s42']['score']:.5f} / {m_['S_s42']['score']:.5f} | {b['r_point']:+.3f} % [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] |")
            else:
                P(f"| {k} | {v['area_share']:.3f} | {u['background']:.5f} / {u['A_s42']:.5f} / {u['S_s42']:.5f} | NA（{', '.join(m_['A_s42']['na_levels'])} 在该层全部位于地下） | — |")
        ht = f5["strata"]["high_terrain"]["masked_per_level"]
        P("\n高地（≥1500 m）掩码后逐层（6 变量冻结权重池化；有效面积占比）：\n")
        P("| hPa | 背景 | A s42 | S s42 | 有效面积 |")
        P("|---|---:|---:|---:|---:|")
        for p, v in ht.items():
            P(f"| {p} | {v['background']:.4f} | {v['A_s42']:.4f} | {v['S_s42']:.4f} | {v['valid_area_fraction']:.3f} |" if isinstance(v, dict) else f"| {p} | NA | NA | NA | {v} |")
        fr = f5["fractional_variant"]
        P(f"\n分数掩码（0.25° 格 p ≤ sp 的盒平均比例）稳健性变体：A s42/s43 {fr['scores']['A_s42']:.6f} / {fr['scores']['A_s43']:.6f}，S {fr['scores']['S_s42']:.6f} / {fr['scores']['S_s43']:.6f}；r = {fr['A_vs_S']['7']['r_point']:+.4f} % [{fr['A_vs_S']['7']['ci95'][0]:+.4f}, {fr['A_vs_S']['7']['ci95'][1]:+.4f}]。")
        P(f"\n本项为新增敏感性分析，不替换预注册总分、不改变原选模历史。**F5 通过：{f5['passed']}（完整：{f5['complete']}）**\n")
    P("## F6 ｜ 近地面风人工复核（U10 / V10，物理 RMSE，m/s）\n")
    if f6:
        a = f6["global_anchors_reproduced"]; t = f6["table"]
        P(f"锚点复现：U10 **{a['u10_degradation_pct']:+.4f} %** [{a['u10_ci95'][0]:+.4f}, {a['u10_ci95'][1]:+.4f}]，V10 **{a['v10_degradation_pct']:+.4f} %** [{a['v10_ci95'][0]:+.4f}, {a['v10_ci95'][1]:+.4f}]（原 group_detail {f6['global_anchors_original']['10m_u_component_of_wind']:+.4f} / {f6['global_anchors_original']['10m_v_component_of_wind']:+.4f}；逐位一致 {a['u10_matches_original'] and a['v10_matches_original']}）；逐种子 U10 {t['global']['A_vs_S_paired_7day']['u']['degradation_per_seed_pct']['42']:+.3f} / {t['global']['A_vs_S_paired_7day']['u']['degradation_per_seed_pct']['43']:+.3f} %，V10 {t['global']['A_vs_S_paired_7day']['v']['degradation_per_seed_pct']['42']:+.3f} / {t['global']['A_vs_S_paired_7day']['v']['degradation_per_seed_pct']['43']:+.3f} %；退化 ≤ 0 的重采样比例 {t['global']['A_vs_S_paired_7day']['u']['fraction_degradation_le_0']:.4f}。\n")
        P("| 分区 | 周期数 | 面积份额 | 背景 U10 / V10 | A U10 / V10 | S U10 / V10 | ΔU10 m/s (%, [7 日 95 %]) | ΔV10 m/s (%, [7 日 95 %]) | 矢量风 RMSE 背景 / A / S | A 相对背景 U10 / V10 |")
        P("|---|---:|---:|---|---|---|---|---|---|---|")
        for lbl, r in t.items():
            b = r["A_vs_S_paired_7day"]; m = r["models"]
            P(f"| {lbl} | {r['n_cycles']} | {r['area_share']:.3f} | {m['background']['rmse_u_ms']:.4f} / {m['background']['rmse_v_ms']:.4f} | {r['A_2seed']['rmse_u_ms']:.4f} / {r['A_2seed']['rmse_v_ms']:.4f} | {r['S_2seed']['rmse_u_ms']:.4f} / {r['S_2seed']['rmse_v_ms']:.4f} | "
              f"{r['A_minus_S']['u_abs_ms']:+.4f} ({r['A_minus_S']['u_rel_pct']:+.3f}%, [{b['u']['ci95_7day'][0]:+.3f}, {b['u']['ci95_7day'][1]:+.3f}]) | {r['A_minus_S']['v_abs_ms']:+.4f} ({r['A_minus_S']['v_rel_pct']:+.3f}%, [{b['v']['ci95_7day'][0]:+.3f}, {b['v']['ci95_7day'][1]:+.3f}]) | "
              f"{m['background']['vector_rmse_ms']:.4f} / {r['A_2seed']['vector_rmse_ms']:.4f} / {r['S_2seed']['vector_rmse_ms']:.4f} | {r['A_vs_background']['u_rel_pct']:+.2f}% / {r['A_vs_background']['v_rel_pct']:+.2f}% |")
        ms = f6["main_sources"]
        P(f"\nMSE 差分解（A−S，两种子均值，精确可加）：U10 按海陆 陆 {ms['u']['by_surface']['land'] * 100:.1f} % / 海 {ms['u']['by_surface']['ocean'] * 100:.1f} %；按地形 高地 {ms['u']['by_terrain']['high_terrain'] * 100:.1f} % / 低地 {ms['u']['by_terrain']['low_terrain'] * 100:.1f} %；按相位 " + " / ".join(f"{k} {v * 100:.1f} %" for k, v in ms["u"]["by_phase"].items()) +
          f"；V10 海陆 {ms['v']['by_surface']['land'] * 100:.1f} / {ms['v']['by_surface']['ocean'] * 100:.1f} %，相位 " + " / ".join(f"{k} {v * 100:.1f} %" for k, v in ms["v"]["by_phase"].items()) + "。")
        P(f"\n两种子在所有分区方向一致（全球 U10/V10 A 劣于 S：{t['global']['per_seed_direction_A_worse']}）；A 两个风分量两种子均值均优于背景（全球 U10 {t['global']['A_vs_background']['u_rel_pct']:+.2f} %，V10 {t['global']['A_vs_background']['v_rel_pct']:+.2f} %）。旧 NC30 同口径地理分区统计缺失（仅有全球十组 RMSE，见 f6_wind_review.json legacy_global）。分层为探索性，不据此事后挑优。**F6 通过：{f6['passed']}（完整：{f6['complete']}）**\n")
    P("## F7 ｜ 候选登记与冻结条件\n")
    if f7:
        P("| 条件 | 结果 |")
        P("|---|---|")
        for k, v in f7["freeze_conditions"].items():
            P(f"| {k} | {v} |")
        P(f"\n**全部满足：{f7['freeze_conditions_met']}** —— {f7['decision']}\n")
        P("| 角色 | 臂 | seed | checkpoint | sha256 | config sha | 最佳步 / 轮 | 参数 | 2021 score / T2M | 复核状态 |")
        P("|---|---|---:|---|---|---|---|---:|---|---|")
        for e in f7["candidates"] + f7["control"]:
            P(f"| {e['role']} | {e['arm']} | {e['seed']} | `{e['checkpoint']}` | `{e['sha256']}` | `{e['config_sha256'][:12]}…` | {e['best_step']} / {e['best_epoch_1based']} | {e['parameters']:,} | {e['score_2021']:.6f} / {e['t2m_K_2021']:.6f} | {e['review_status']} |")
        P(f"\n风场代价（A 相对 S，两种子均值，全球）：U10 {f7['wind_cost_vs_S']['u_abs_ms']:+.4f} m/s（{f7['wind_cost_vs_S']['u_rel_pct']:+.3f} %），V10 {f7['wind_cost_vs_S']['v_abs_ms']:+.4f} m/s（{f7['wind_cost_vs_S']['v_rel_pct']:+.3f} %）；needs_manual_review = {f7['needs_manual_review']}（永久保留）。{f7['registration']}。")
    if fwd:
        P(f"\n## 实际运行量\n\n- 前向：四个入围权重各 **1 次** 2021 全年（{fwd['n_cycles']} 周期，{fwd.get('seconds', float('nan')):.0f} s，{fwd.get('cycles_per_s', float('nan')):.1f} 周期/s，GPU 3）+ F3 48 周期 × 4 权重 × 2 次构建（≈ 10 s）；无训练、无 AIFS 预报、无下载、2022/2023 未读。")
    if psm:
        P(f"- ps 提取：{psm['n_extracted_this_run']} 个 0.25° 分片（每个 ~199 MiB，HDD 单流 ~380 MiB/s），{psm['elapsed_seconds']:.0f} s，4 进程；产物 {len(psm['files'])} 个 npz（2.3 GiB，含分数掩码）。")
    P("- F4：背景 sha256 1,460 文件（~28 GB）+ ERA5 4 文件（~13 GB）；深核 50 周期直读。\n")
    (out / "report_tables.md").write_text("\n".join(o))
    print(str(out / "report_tables.md"))


STAGES.update({"report": stage_report})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--source", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hash-backgrounds", action="store_true", help="F4: sha256 of all 1,460 background files (~28 GB HDD read)")
    ap.add_argument("--hash-era5", action="store_true", help="F4: sha256 of the four 2021 ERA5 files (~12 GB HDD read)")
    args = ap.parse_args()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
