#!/usr/bin/env python3
"""Generate LETKF tuning grids from the propagated-ensemble design (PROTOCOL §8).

Stage A: member count / localization radius / inflation at gamma=1, block=2.
Stage B: gamma and thinning for the best (k, r_loc, inflation).
The 32-member ensemble is propagated once; k=16 is the first-16 nested subset, so
both member counts see identical perturbations and no extra model cost.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/traditional_da_v1/tuning/letkf/grids"
OUT.mkdir(parents=True, exist_ok=True)


def c(name, k, r_loc, inflation, gamma=1.0, block=2, mslp_hi=1.0):
    return {"name": name, "k": k, "r_loc_km": r_loc, "inflation": inflation,
            "gamma": gamma, "thinning_block": block, "mslp_high_elevation_factor": mslp_hi}


stage_a = []
for k in (16, 32):
    for r in (800.0, 1200.0, 1800.0):
        for inf in (1.0, 1.4):
            stage_a.append(c(f"a_k{k}_r{int(r)}_i{inf}", k, r, inf))
# keep within the declared 40-config budget
if len(stage_a) > 24:
    raise SystemExit("stage A too large")

stage_b = []
for gamma in (0.7, 1.0, 2.0):
    for block in (1, 2, 3):
        stage_b.append(c(f"b_g{gamma}_blk{block}", 32, 1200.0, 1.0, gamma=gamma, block=block))

for name, grid in (("stage_a.json", stage_a), ("stage_b.json", stage_b)):
    (OUT / name).write_text(json.dumps(grid, indent=1) + "\n")
    print(name, len(grid))
