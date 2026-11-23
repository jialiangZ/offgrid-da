#!/usr/bin/env python3
"""Summarise the sensitivity checks that must NOT enter the main comparison.

1. Dewpoint masking: the neural DA (da_11, seed 42) re-run with the dewpoint
   token removed at inference time, scored on the frozen 122-cycle 2021 tuning
   subset. Comparing it with the same group scored on the same cycles (dewpoint
   present) isolates the information contributed by the fifth variable.
2. Ensemble consistency of the frozen LETKF configuration (spread/error ratio),
   which is diagnostic, not a score.

Output: outputs/traditional_da_v1/sensitivity/summary.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402
from offgrid_da.traditional.cycledata import tuning_subset_2021  # noqa: E402

BASE = ROOT / "outputs/traditional_da_v1"
LOSS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"


def frames(root, group):
    recs = {}
    for p in sorted(Path(root, "cycles").glob("*.npz")):
        with np.load(p) as z:
            names = list(z["groups"])
            gi, bi = names.index(group), names.index("background")
            recs[p.stem] = {
                "arm": z["sse"][gi].copy(), "bg": z["sse"][bi].copy(),
                "den": float(z["den"]),
                **{k: z[k][[bi, gi]].copy() for k in
                   ("sse_season", "sse_latband", "sse_region", "sse_dist", "sse_station")},
                "den_season": z["den_season"].copy(),
                "den_latband": z["den_latband"].copy(),
                "den_region": z["den_region"].copy(),
                "den_dist": z["den_dist"].copy(),
                "station_n": z["station_n"].copy(),
            }
    return recs


def summarize(recs, times, stats):
    names = ["background", "arm"]
    n = len(times)
    ref = recs[times[0]]
    frame = {
        "times": np.array(times), "groups": names,
        "sse": np.stack([np.stack([recs[t]["bg"], recs[t]["arm"]]) for t in times]),
        "den": np.array([recs[t]["den"] for t in times]),
        "den_season": sum(recs[t]["den_season"] for t in times),
        "den_latband": sum(recs[t]["den_latband"] for t in times),
        "den_region": sum(recs[t]["den_region"] for t in times),
        "den_dist": sum(recs[t]["den_dist"] for t in times),
        "station_n": sum(recs[t]["station_n"] for t in times),
    }
    del ref
    for key in ("sse_season", "sse_latband", "sse_region", "sse_dist", "sse_station"):
        frame[key] = np.stack([np.stack([recs[t][key][0], recs[t][key][1]]) for t in times])
    return ev.summarize(frame, stats["loss_weights"], stats["physical_std"], CHANNELS), frame


def main():
    stats = json.loads(LOSS.read_text())
    want = {str(t).replace(":", "").replace("-", "").replace(" ", "T")
            for t in tuning_subset_2021()}
    out = {"tuning_subset_cycles": len(want)}

    masked_root = BASE / "sensitivity/da11_s42_no_dewpoint_2021_tuning"
    if masked_root.exists():
        masked = frames(masked_root, "da11_s42")
        full_root = BASE / "runs/neural_2021"
        full = frames(full_root, "da11_s42") if full_root.exists() else {}
        common = sorted((set(masked) & set(full)) & want)
        out["dewpoint"] = {"cycles": len(common)}
        if common:
            s_masked, _ = summarize(masked, common, stats)
            s_full, _ = summarize(full, common, stats)
            t_mask = s_masked["surface_rmse"]["arm"]["t2m"]
            t_full = s_full["surface_rmse"]["arm"]["t2m"]
            out["dewpoint"].update({
                "da11_s42_with_dewpoint_t2m": t_full,
                "da11_s42_no_dewpoint_t2m": t_mask,
                "delta_t2m": t_mask - t_full,
                "background_t2m": s_full["surface_rmse"]["background"]["t2m"],
                "note": "Same 122-cycle 2021 tuning subset, inference-only masking (no retraining). "
                        "Sensitivity check; not part of the main comparison.",
            })

    # ensemble consistency of the frozen LETKF
    diag = {}
    for year in (2021, 2022):
        rows = {}
        p = BASE / f"runs/letkf_{year}/letkf_frozen_v1/ensemble_diagnostics.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r["time"]] = r
        if rows:
            ratio = np.array([r["spread_error_ratio_t2m"] for r in rows.values()])
            diag[str(year)] = {
                "cycles": len(rows),
                "median_spread_error_ratio_t2m": float(np.median(ratio)),
                "p5": float(np.percentile(ratio, 5)), "p95": float(np.percentile(ratio, 95)),
                "mean_local_obs_max": float(np.mean([r["local_obs_max"] for r in rows.values()])),
            }
    out["letkf_consistency"] = diag

    p = BASE / "sensitivity/summary.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
