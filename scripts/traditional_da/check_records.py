#!/usr/bin/env python3
"""Consistency audit of the saved per-cycle records (no recomputation).

Checks, for every arm and every cycle record:
  1. the file is readable and contains the required arrays;
  2. the region denominators are non-zero (guards the region-mask defect);
  3. the station denominators (context, held-out) equal the true counts for that
     valid time, i.e. the numerator set and the denominator set agree
     (guards the thinned-vs-full station-count defect);
  4. all SSE values are finite and non-negative;
  5. the background numerator recorded by different arms is bit-identical for the
     same cycle (all arms score the same cached background).

Usage:
  check_records.py [--require-complete]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional.cycledata import CycleData, context_fourvar  # noqa: E402

BASE = ROOT / "outputs/traditional_da_v1"
ARMS = {
    "letkf_2021": "runs/letkf_2021/letkf_frozen_v1",
    "letkf_2022": "runs/letkf_2022/letkf_frozen_v1",
    "neural_2021": "runs/neural_2021",
    "neural_2022": "runs/neural_2022",
    "var3d_2021": "runs/var3d_2021",
    "var3d_2022": "runs/var3d_2022",
    "clim_2021": "runs/climatology_2021",
    "clim_2022": "runs/climatology_2022",
}
REQUIRED = ("time", "groups", "den", "den_region", "den_season", "den_latband",
            "den_dist", "sse", "sse_season", "sse_latband", "sse_region",
            "sse_dist", "sse_station", "station_n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-complete", action="store_true",
                    help="fail if any arm has fewer than 1460 cycles")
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

    problems, counts = [], {}
    bg_ref = {}
    for name, rel in ARMS.items():
        files = sorted((BASE / rel / "cycles").glob("*.npz"))
        counts[name] = len(files)
        if args.require_complete and len(files) != 1460:
            problems.append(f"{name}: only {len(files)}/1460 cycles")
        for p in files:
            try:
                with np.load(p) as z:
                    rec = {k: z[k].copy() for k in z.files}
            except Exception as exc:  # pragma: no cover - diagnostic path
                problems.append(f"{name}/{p.name}: unreadable ({exc})")
                continue
            missing = [k for k in REQUIRED if k not in rec]
            if missing:
                problems.append(f"{name}/{p.name}: missing {missing}")
                continue
            if float(rec["den_region"][0, 0]) <= 0:
                problems.append(f"{name}/{p.name}: region denominator is zero")
            want = truth.get(p.stem)
            if want is not None:
                got = tuple(int(v) for v in rec["station_n"])
                if got != want:
                    problems.append(f"{name}/{p.name}: station_n {got} != {want}")
            sse = rec["sse"]
            if not np.isfinite(sse).all() or (sse < 0).any():
                problems.append(f"{name}/{p.name}: non-finite/negative sse")
            if not np.isfinite(rec["sse_station"]).all():
                problems.append(f"{name}/{p.name}: non-finite sse_station")
            groups = list(rec["groups"])
            if "background" in groups:
                bg = sse[groups.index("background")].copy()
                prev = bg_ref.get(p.stem)
                if prev is None:
                    bg_ref[p.stem] = (name, bg)
                elif not np.array_equal(prev[1], bg):
                    problems.append(
                        f"{p.stem}: background SSE differs between {prev[0]} and {name} "
                        f"(max diff {np.abs(prev[1] - bg).max():.3e})")

    for name, n in counts.items():
        print(f"{name:12s} {n:5d} cycles")
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for q in problems[:40]:
            print("  -", q)
        sys.exit(1)
    print("\nRECORD AUDIT PASSED")


if __name__ == "__main__":
    main()
