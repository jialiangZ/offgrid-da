#!/usr/bin/env python3
"""Validation-subset hyperparameter tuning for static 3D-Var.

Each cycle's background/reference/observations are loaded once and every
candidate configuration is solved on that same cycle, so candidates share data
and differ only in B/R hyperparameters. Pooled cos-latitude SSE gives the
selection metric (PROTOCOL §8: minimum pooled T2M RMSE; ties -> simpler/more
conservative configuration).

Candidates are supplied as a JSON list (see generate_tuning_grid.py). All results
are recorded, including the untuned initial configuration.

Outputs: outputs/traditional_da_v1/tuning/var3d/<stage>.json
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


def make_bmodel(cfg):
    lengths = [cfg["length_surface_km"]] + [cfg["length_upper_km"]] * 6
    return BackgroundErrorModel.from_statistics(
        CAL / "b_statistics.npz", lengths, alpha=cfg["alpha"],
        cache_dir="/tmp/opencode/legendre_cache",
        zonal_std=bool(cfg.get("zonal_std", True)),
        std_scale=float(cfg.get("std_scale", 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=150)
    args = ap.parse_args()
    torch.set_num_threads(8)
    grid = json.loads(Path(args.grid).read_text())
    rcal = json.loads((CAL / "r_calibration.json").read_text())
    device = torch.device(args.device)

    models = {}
    for i, cfg in enumerate(grid):
        key = json.dumps({k: cfg[k] for k in ("alpha", "length_surface_km", "length_upper_km",
                                              "zonal_std", "std_scale") if k in cfg}, sort_keys=True)
        if key not in models:
            models[key] = TorchBackgroundError(make_bmodel(cfg), device)
        cfg["_bmodel_key"] = key

    cd = CycleData()
    wanted = set(tuning_subset_2021())
    cycles = [it for it in cd.rows(2021) if cd.valid_time(it[1]) in wanted]
    if args.limit:
        cycles = cycles[: args.limit]
    print(f"tuning stage {args.stage}: {len(cycles)} cycles x {len(grid)} configs", flush=True)

    sse = {i: np.zeros(82) for i in range(len(grid))}
    den = 0.0
    iters = {i: 0 for i in range(len(grid))}
    nobs = {i: 0 for i in range(len(grid))}
    bg_sse = np.zeros(82)
    t0 = time.perf_counter()
    for n, item in enumerate(cycles):
        valid = cd.valid_time(item[1])
        bg = cd.background(item)
        ref = np.asarray(cd.reference(valid), dtype=np.float64)
        obs0 = context_fourvar(cd.observation_sample(valid))
        latw = ev.COSW[:, None]
        bg_sse += ((bg.astype(np.float64) - ref) ** 2 * latw).sum((1, 2))
        thinned = {}
        for i, cfg in enumerate(grid):
            block = int(cfg.get("thinning_block", 1))
            if block not in thinned:
                thinned[block] = thin_observations(obs0, block)
            obs = thinned[block]
            nobs[i] += len(obs["values"])
            rd = build_r_diag(obs, rcal, cfg["gamma"], float(cfg.get("mslp_high_elevation_factor", 1.0)))
            H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
            solver = TorchThreeDVar(models[cfg["_bmodel_key"]], TorchObsOperator(H, device),
                                    1.0 / rd, bg, obs["values"], tol=args.tol,
                                    max_iter=args.max_iter)
            xa_t, _, diag = solver.minimize()
            xa = xa_t.cpu().numpy().astype(np.float64)
            e2 = (xa - ref) ** 2
            sse[i] += (e2 * latw).sum((1, 2))
            iters[i] += diag["iterations"]
        den += float(latw.sum()) * 240
        if (n + 1) % 10 == 0:
            print(f"{n+1}/{len(cycles)} {time.perf_counter()-t0:.0f}s", flush=True)

    def summarize(v):
        r = np.sqrt(v / den)
        return {"t2m": float(r[2]), "u10": float(r[0]), "v10": float(r[1]), "mslp": float(r[3])}

    results = {"stage": args.stage, "cycles": len(cycles), "grid_file": args.grid,
               "configs": [], "background": summarize(bg_sse),
               "wall_seconds": time.perf_counter() - t0}
    for i, cfg in enumerate(grid):
        cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
        row = dict(cfg)
        row.update(summarize(sse[i]))
        row["mean_iterations"] = iters[i] / max(len(cycles), 1)
        row["mean_obs_per_cycle"] = nobs[i] / max(len(cycles), 1)
        row["delta_t2m_vs_background"] = row["t2m"] - results["background"]["t2m"]
        results["configs"].append(row)
    results["configs"].sort(key=lambda r: r["t2m"])
    out = ROOT / f"outputs/traditional_da_v1/tuning/var3d/{args.stage}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({k: results[k] for k in ("stage", "cycles", "background")}, indent=1))
    for r in results["configs"][:10]:
        print(f"  T2M {r['t2m']:.5f} ({r['delta_t2m_vs_background']:+.5f}) "
              f"U10 {r['u10']:.4f} V10 {r['v10']:.4f} MSLP {r['mslp']:.3f} "
              f"| Ls {r['length_surface_km']:.0f} Lu {r['length_upper_km']:.0f} "
              f"alpha {r['alpha']} gamma {r['gamma']} block {r.get('thinning_block',1)} "
              f"mslp_hi {r.get('mslp_high_elevation_factor',1)} it {r['mean_iterations']:.0f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
