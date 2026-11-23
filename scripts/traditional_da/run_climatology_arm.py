#!/usr/bin/env python3
"""Labelled supplementary arm: static training-climatology bias map.

Applies the 2018-2020 mean background error (x_b - x_ref) as a fixed correction
to the background, optionally followed by the frozen 3D-Var analysis. This is NOT
the main 3D-Var arm (PROTOCOL §5 requires a bias-free main arm); it quantifies how
much of the neural no-observation correction (NC) can be reproduced by a trivial
climatological bias map, which is essential for interpreting the neural advantage.

Arms produced here:
  clim        : x_b + bias_2018_2020
  var3d_clim  : x_b + bias + frozen 3D-Var increment around x_b + bias
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional import evaluation as ev  # noqa: E402
from offgrid_da.traditional.analysis_driver import build_r_diag  # noqa: E402
from offgrid_da.traditional.background_error import BackgroundErrorModel  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar, tuning_subset_2021  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402
from offgrid_da.traditional.thinning import thin_observations  # noqa: E402
from offgrid_da.traditional.torchbackend import (  # noqa: E402
    TorchBackgroundError, TorchObsOperator, TorchThreeDVar)

CAL = ROOT / "outputs/traditional_da_v1/calibration"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--cycles", default="all", choices=("all", "tuning", "first"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-var3d", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(8)
    cfg = json.loads(Path(args.config).read_text())
    rcal = json.loads((CAL / "r_calibration.json").read_text())
    bias = np.load(CAL / "bias_field_2018_2020.npz")["bias"].astype(np.float64)
    device = torch.device(args.device)
    lengths = [cfg["length_surface_km"]] + [cfg["length_upper_km"]] * 6
    bmodel = BackgroundErrorModel.from_statistics(
        CAL / "b_statistics.npz", lengths, alpha=cfg["alpha"],
        cache_dir="/tmp/opencode/legendre_cache",
        zonal_std=bool(cfg.get("zonal_std", True)),
        std_scale=float(cfg.get("std_scale", 1.0)))
    b_t = TorchBackgroundError(bmodel, device)

    cd = CycleData()
    if args.cycles == "tuning":
        wanted = set(tuning_subset_2021())
        cycles = [it for it in cd.rows(args.year) if cd.valid_time(it[1]) in wanted]
    elif args.cycles == "first":
        cycles = cd.rows(args.year)[: args.limit or 1]
    else:
        cycles = cd.rows(args.year)[: args.limit] if args.limit else cd.rows(args.year)
    out = Path(args.out)
    (out / "cycles").mkdir(parents=True, exist_ok=True)
    print(f"climatology arm {len(cycles)} cycles", flush=True)
    t0 = time.perf_counter()
    n = 0
    for item in cycles:
        valid = cd.valid_time(item[1])
        stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
        target = out / "cycles" / f"{stamp}.npz"
        if target.exists():
            n += 1
            continue
        bg = cd.background(item)
        ref = np.asarray(cd.reference(valid), dtype=np.float64)
        corrected = bg.astype(np.float64) + bias
        groups = {"clim": corrected, "background": bg}
        obs_all = context_fourvar(cd.observation_sample(valid))
        if not args.no_var3d:
            obs = thin_observations(obs_all, int(cfg.get("thinning_block", 2)))
            rd = build_r_diag(obs, rcal, cfg["gamma"], float(cfg.get("mslp_high_elevation_factor", 1.0)))
            H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
            solver = TorchThreeDVar(b_t, TorchObsOperator(H, device), 1.0 / rd,
                                    corrected.astype(np.float32), obs["values"], tol=1e-4, max_iter=150)
            xa, _, _ = solver.minimize()
            groups["var3d_clim"] = xa.cpu().numpy().astype(np.float64)
        else:
            obs = obs_all
        held = cd.observation_sample(valid)
        held4 = {"lat": held["heldout_obs_locations"].numpy()[:, 0],
                 "lon": held["heldout_obs_locations"].numpy()[:, 1]}
        den = ev.denominators_at(valid, obs_all)
        records = ev.cycle_metrics(valid, groups, ref, den, obs_all, held4)
        ev.save_cycle(out, valid, records, den, obs_all, held4)
        n += 1
        if n % 40 == 0:
            print(f"{n}/{len(cycles)} {time.perf_counter()-t0:.0f}s", flush=True)
    print(f"DONE {n} cycles -> {out}", flush=True)


if __name__ == "__main__":
    main()
