#!/usr/bin/env python3
"""Repair `station_n` in saved per-cycle records.

Why this is needed
------------------
`cycle_metrics` accumulates the station SSE numerator over whatever observation
set it is given. Every arm passes the FULL context set, so the numerator is
always over all context stations. `save_cycle` derives the *denominator*
`station_n` from its `obs` argument, and the 3D-Var / LETKF / climatology runners
were passing the THINNED assimilation input instead of the full context set. The
result: their context-station RMSE was inflated by sqrt(N_full / N_thinned)
~ 1.97, which broke cross-arm comparability of the station layer while leaving
every global/stratified metric untouched (those use the area-weight denominator
stored in `den*` arrays).

This script recomputes the correct context/held-out counts from the frozen cycle
data and rewrites only `station_n` in each record. Numerators are untouched, so
no model output is recomputed and nothing else in the record changes.

Usage:
  fix_station_n.py --run runs/letkf_2021/letkf_frozen_v1 [--run ...] [--dry-run]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional.cycledata import CycleData, context_fourvar  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="run directory containing cycles/*.npz")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cd = CycleData()
    truth = {}
    for year in (2021, 2022):
        for item in cd.rows(year):
            valid = cd.valid_time(item[1])
            stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
            sample = cd.observation_sample(valid)
            truth[stamp] = (len(context_fourvar(sample)["lat"]),
                            len(sample["heldout_obs_locations"]))

    for run in args.run:
        run_dir = Path(run)
        if not run_dir.is_absolute():
            run_dir = ROOT / "outputs/traditional_da_v1" / run_dir
        files = sorted((run_dir / "cycles").glob("*.npz"))
        changed = skipped = missing = 0
        for p in files:
            want = truth.get(p.stem)
            if want is None:
                missing += 1
                continue
            with np.load(p) as z:
                payload = {k: z[k] for k in z.files}
            saved = payload["station_n"]
            if int(saved[0]) == want[0] and int(saved[1]) == want[1]:
                skipped += 1
                continue
            payload["station_n"] = np.array(want, dtype=np.int64)
            if not args.dry_run:
                np.savez_compressed(p, **payload)
            changed += 1
        print(f"{run_dir}: files={len(files)} fixed={changed} already_ok={skipped} "
              f"no_cycle_data={missing}")


if __name__ == "__main__":
    main()
