#!/usr/bin/env python3
"""Generate the pre-declared 3D-Var tuning grids (PROTOCOL §8 + Amendment 1)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/traditional_da_v1/tuning/var3d/grids"
OUT.mkdir(parents=True, exist_ok=True)


def cfg(name, ls, lu, alpha=0.1, gamma=1.0, block=2, std_scale=1.0, mslp_hi=1.0):
    return {"name": name, "alpha": alpha, "length_surface_km": ls, "length_upper_km": lu,
            "gamma": gamma, "thinning_block": block, "std_scale": std_scale,
            "mslp_high_elevation_factor": mslp_hi, "zonal_std": True}


stage_a = [cfg(f"a_ls{ls}_lu{lu}", ls, lu) for ls in (150.0, 300.0, 600.0) for lu in (600.0, 1200.0)]
stage_a.append(cfg("a_full_density_control", 300.0, 600.0, block=1))

stage_b = []
for gamma in (0.7, 1.0, 1.5, 2.2):
    for block in (1, 2, 3):
        stage_b.append(cfg(f"b_g{gamma}_blk{block}", 150.0, 600.0, gamma=gamma, block=block))

stage_c = []
for alpha in (0.02, 0.1, 0.3):
    for scale in (0.7, 1.0, 1.3):
        stage_c.append(cfg(f"c_a{alpha}_s{scale}", 150.0, 600.0, alpha=alpha, std_scale=scale))

stage_d = [cfg("d_mslp_hi1", 150.0, 600.0, mslp_hi=1.0),
           cfg("d_mslp_hi4", 150.0, 600.0, mslp_hi=4.0)]

for name, grid in (("stage_a.json", stage_a), ("stage_b.json", stage_b),
                   ("stage_c.json", stage_c), ("stage_d.json", stage_d)):
    (OUT / name).write_text(json.dumps(grid, indent=1) + "\n")
    print(name, len(grid))
