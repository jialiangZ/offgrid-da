#!/usr/bin/env python3
"""Collect cost accounting for every arm (runtime, iterations, model steps, memory).

Sources:
- runs/var3d_<year>/solver_diagnostics.jsonl + run_summary.json
- runs/letkf_<year>/letkf_frozen_v1/ensemble_diagnostics.jsonl + run_summary.json
- wall time for the neural arms from the runner logs
- LETKF shard wall time from run_summary.json (wall_seconds covers a shard)

Peak GPU memory is reported only when it was instrumented; otherwise the entry
says so instead of guessing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/traditional_da_v1"


def jsonl(path):
    """Read a diagnostics JSONL, keeping the last row per cycle time.

    Runs are resumable and were externally interrupted a few times, so a cycle
    can appear more than once (a partially written pass followed by a re-run).
    The last row per timestamp is the authoritative one.
    """
    rows = {}
    p = Path(path)
    if not p.exists():
        return []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r.get("time", len(rows))] = r
    return list(rows.values())


def _stamp(t):
    return str(t).replace(":", "").replace("-", "").replace(" ", "T")


def var3d_cost(year):
    """Cost accounting from the per-cycle records, enriched by the solver log.

    The per-cycle npz always stores `extra_iterations` / `extra_solver_seconds`
    (written atomically with the score, so exactly one per cycle), while the
    append-only JSONL can lose rows when a pass is killed. Iterations and time
    therefore come from the npz; termination reason and the final relative
    gradient (not stored per cycle) come from the JSONL where it exists, and the
    count of cycles without a diagnostic row is reported instead of hidden.
    """
    d = BASE / f"runs/var3d_{year}"
    files = sorted((d / "cycles").glob("*.npz"))
    if not files:
        return None
    it, sec = [], []
    for p in files:
        with np.load(p) as z:
            if "extra_iterations" not in z.files:
                continue
            it.append(float(z["extra_iterations"]))
            sec.append(float(z["extra_solver_seconds"]))
    if not it:
        return None
    diag = {_stamp(x["time"]): x for x in jsonl(d / "solver_diagnostics.jsonl")}
    term, grads = {}, []
    for x in diag.values():
        term[x["termination"]] = term.get(x["termination"], 0) + 1
        if x.get("final_relative_grad") is not None:
            grads.append(x["final_relative_grad"])
    obsn = [x["n_obs"] for x in diag.values()]
    it_a = np.array(it, dtype=float)
    return {
        "cycles": len(it),
        "cycles_with_solver_log": len(diag),
        "mean_iterations": float(it_a.mean()),
        "median_iterations": float(np.median(it_a)),
        "max_iterations": int(it_a.max()),
        "mean_seconds_per_cycle": float(np.mean(sec)),
        "total_solver_seconds": float(np.sum(sec)),
        "mean_context_observations_assimilated": float(np.mean(obsn)) if obsn else None,
        "terminations": term,
        "final_relative_gradient_mean": float(np.mean(grads)) if grads else None,
        "model_steps": 0,
        "dense_matrix_built": False,
    }


def letkf_cost(year):
    """Cost/consistency from the per-cycle records themselves.

    The npz records carry the same ensemble diagnostics as the JSONL
    (`extra_local_obs_max`, `extra_spread_rms_all`, `extra_error_rms_all`,
    `extra_n_obs`, `extra_seed`) and are the complete set (one file per cycle,
    rewritten atomically), whereas the JSONL is append-only and lost rows in the
    early passes that were killed. Prefer the npz; keep the JSONL only for the
    T2M-specific spread/error ratio, which is not stored in the npz.
    """
    d = BASE / f"runs/letkf_{year}/letkf_frozen_v1"
    files = sorted((d / "cycles").glob("*.npz"))
    if not files:
        return None
    rows = []
    for p in files:
        with np.load(p) as z:
            if "extra_spread_rms_all" not in z.files:
                continue
            rows.append({"spread_error_ratio": float(z["extra_spread_rms_all"])
                         / max(float(z["extra_error_rms_all"]), 1e-12),
                         "local_obs_max": int(z["extra_local_obs_max"]),
                         "n_obs": int(z["extra_n_obs"]),
                         "seed": int(z["extra_seed"])})
    if not rows:
        return None
    cfg = json.loads((d / "run_summary.json").read_text()) if (d / "run_summary.json").exists() else {}
    ratio = np.array([r["spread_error_ratio"] for r in rows], dtype=float)
    t2m_rows = jsonl(d / "ensemble_diagnostics.jsonl")
    t2m = np.array([r["spread_error_ratio_t2m"] for r in t2m_rows], dtype=float) if t2m_rows else None
    # the ratio is bimodal by UTC phase (diurnal cycle of both spread and error),
    # so a single global number hides the real behaviour
    phase = {}
    for p in files:
        with np.load(p) as z:
            if "extra_spread_rms_all" not in z.files:
                continue
            hh = str(z["time"])[11:13] + "Z"
            phase.setdefault(hh, []).append(
                float(z["extra_spread_rms_all"]) / max(float(z["extra_error_rms_all"]), 1e-12))
    out = {
        "cycles": len(rows),
        "k": cfg.get("config", {}).get("k"),
        "mean_local_obs_max": float(np.mean([r["local_obs_max"] for r in rows])),
        "max_local_obs_max": int(max(r["local_obs_max"] for r in rows)),
        "mean_n_obs": float(np.mean([r["n_obs"] for r in rows])),
        "median_spread_error_ratio_all_channels": float(np.median(ratio)),
        "median_spread_error_ratio_by_utc_phase": {
            k: float(np.median(v)) for k, v in sorted(phase.items())},
        "p5_spread_error_ratio_all_channels": float(np.percentile(ratio, 5)),
        "p95_spread_error_ratio_all_channels": float(np.percentile(ratio, 95)),
        "t2m_spread_error_ratio_cycles_with_diagnostics": int(len(t2m)) if t2m is not None else 0,
        "median_spread_error_ratio_t2m": float(np.median(t2m)) if t2m is not None else None,
        "forecast_wall_seconds_per_shard": cfg.get("wall_seconds"),
        "propagation_cycles_per_shard": cfg.get("propagation_cycles"),
        "model_steps": cfg.get("model_steps"),
        "config": cfg.get("config"),
        "note": "one propagator step per cycle for all k members; k=16 reuses the first 16; "
                "all-channel spread/error is computed from the complete set of per-cycle records",
    }
    return out


def log_wall(path):
    p = Path(path)
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        if line.startswith("DONE "):
            return line.strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "final/cost.json"))
    args = ap.parse_args()
    out = {}
    for year in (2021, 2022):
        v = var3d_cost(year)
        if v:
            out[f"var3d_{year}"] = v
        lk = letkf_cost(year)
        if lk:
            out[f"letkf_{year}"] = lk
        w = log_wall(BASE / f"rerun_neural_{year}.log") or log_wall(BASE / f"runs_neural_{year}.log")
        if w:
            out[f"neural_{year}"] = {"log": w, "model_steps_are_inference_only": True}
    out["peak_gpu_memory"] = {
        "propagation_batch_of_8_members_GiB": 7,
        "batch_of_16_members": "OOM on 24 GiB card; batch fixed at 8",
        "instrumented_per_process_peak_RSS": False,
        "note": "no per-process peak RSS counter was recorded; states are streamed and only small per-cycle npz records are written",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
