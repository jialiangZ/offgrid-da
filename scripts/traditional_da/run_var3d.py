#!/usr/bin/env python3
"""Static 3D-Var runner (tuning subset and full-period evaluation).

The reference field is used ONLY for scoring after the analysis is produced; it
is never passed to the solver. Context observations are the only observations
used. Configuration (B hyperparameters, R scaling) is supplied explicitly so that
tuning and frozen runs use the identical code path.

Outputs per cycle: cycles/<stamp>.npz through the shared evaluation module, plus
a solver-diagnostics JSONL (J trajectory summary, iterations, termination).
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

from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402
from offgrid_da.traditional.analysis_driver import build_r_diag  # noqa: E402
from offgrid_da.traditional.background_error import BackgroundErrorModel  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar, tuning_subset_2021  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402
from offgrid_da.traditional.thinning import thin_observations  # noqa: E402
from offgrid_da.traditional.torchbackend import (  # noqa: E402
    TorchBackgroundError, TorchObsOperator, TorchThreeDVar)

CAL = ROOT / "outputs/traditional_da_v1/calibration"


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    lengths = [cfg["length_surface_km"]] + [cfg["length_upper_km"]] * 6
    b = BackgroundErrorModel.from_statistics(
        CAL / "b_statistics.npz", lengths, alpha=cfg["alpha"],
        cache_dir="/tmp/opencode/legendre_cache",
        zonal_std=bool(cfg.get("zonal_std", True)),
        std_scale=float(cfg.get("std_scale", 1.0)))
    rcal = json.loads((CAL / "r_calibration.json").read_text())
    return cfg, b, rcal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--cycles", default="all", choices=("all", "tuning", "first"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=200)
    args = ap.parse_args()
    torch.set_num_threads(8)

    cfg, b_np, rcal = load_config(args.config)
    device = torch.device(args.device)
    b_t = TorchBackgroundError(b_np, device)
    out = Path(args.out)
    (out / "cycles").mkdir(parents=True, exist_ok=True)
    diag_path = out / "solver_diagnostics.jsonl"

    cd = CycleData()
    if args.cycles == "tuning":
        wanted = set(tuning_subset_2021())
        cycles = [it for it in cd.rows(args.year) if cd.valid_time(it[1]) in wanted]
    elif args.cycles == "first":
        cycles = cd.rows(args.year)[: args.limit or 1]
    else:
        cycles = cd.rows(args.year)[: args.limit] if args.limit else cd.rows(args.year)
    print(f"3D-Var {len(cycles)} cycles cfg={cfg}", flush=True)

    t0 = time.perf_counter()
    n_done = 0
    n_solved = 0
    total_iters, total_solver_s = 0, 0.0
    with diag_path.open("a") as diagf:
        for item in cycles:
            valid = cd.valid_time(item[1])
            stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
            target = out / "cycles" / f"{stamp}.npz"
            if target.exists():
                n_done += 1
                continue
            bg = cd.background(item)
            ref = cd.reference(valid)
            obs_all = context_fourvar(cd.observation_sample(valid))
            obs = thin_observations(obs_all, int(cfg.get("thinning_block", 1)))
            held = cd.observation_sample(valid)
            held4 = {"lat": held["heldout_obs_locations"].numpy()[:, 0],
                     "lon": held["heldout_obs_locations"].numpy()[:, 1]}
            r_diag = build_r_diag(obs, rcal, gamma=cfg["gamma"],
                                  mslp_hi_factor=cfg.get("mslp_high_elevation_factor", 1.0))
            H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
            Ht = TorchObsOperator(H, device)
            solver = TorchThreeDVar(b_t, Ht, 1.0 / r_diag, bg, obs["values"],
                                    tol=args.tol, max_iter=args.max_iter)
            xa, _, diag = solver.minimize()
            xa = xa.cpu().numpy()
            if not np.isfinite(xa).all():
                raise ValueError(f"nonfinite analysis at {valid}")
            # stratification uses the FULL context set for every arm so that
            # distance bins and station counts are comparable across methods
            den = ev.denominators_at(valid, obs_all)
            records = ev.cycle_metrics(valid, {"var3d": xa, "background": bg}, ref, den, obs_all, held4)
            # save_cycle derives station_n from the `obs` argument; it must be the
            # same set that produced the station SSE numerator (obs_all), NOT the
            # thinned assimilation input.
            ev.save_cycle(out, valid, records, den, obs_all, held4,
                          extra={"iterations": diag["iterations"],
                                 "solver_seconds": diag["wall_seconds"]})
            n_solved += 1
            total_iters += diag["iterations"]
            total_solver_s += diag["wall_seconds"]
            diagf.write(json.dumps({"time": str(valid), "iterations": diag["iterations"],
                                    "termination": diag["termination"],
                                    "J0": diag["J0"], "J_final": diag.get("J_final"),
                                    "final_relative_grad": diag.get("final_relative_grad"),
                                    "solver_seconds": diag["wall_seconds"],
                                    "n_obs": int(len(obs["values"])),
                                    "n_context_dewpoint_excluded": 0}) + "\n")
            n_done += 1
            if n_done % 20 == 0:
                print(f"{n_done}/{len(cycles)} {time.perf_counter()-t0:.0f}s "
                      f"solved={n_solved} mean_iters={total_iters/max(n_solved,1):.1f}",
                      flush=True)
    summary = {"config": cfg, "cycles": n_done, "cycles_solved_this_process": n_solved,
               "mean_iterations": total_iters / max(n_solved, 1),
               "solver_seconds_total": total_solver_s,
               "wall_seconds_total": time.perf_counter() - t0,
               "out": str(out)}
    (out / "run_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
