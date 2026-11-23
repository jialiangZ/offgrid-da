#!/usr/bin/env python3
"""LETKF production/tuning run: propagate ensemble + local analysis in ONE pass.

Why one pass: the comparison protocol forbids storing unnecessary full-year
member fields. Propagation is the expensive step; the analysis is repeated for a
list of candidate configurations on the same in-memory ensemble (tuning) or once
(frozen evaluation). Only per-cycle metric records and diagnostics are written.

Ensemble protocol (PROTOCOL §6, frozen):
- history perturbations from the training-period B square root, rho=0.8 lag
  correlation, per-cycle seed 20261116+index;
- k=32 members propagated by the frozen ArchesWeather-250k (fp32, TF32 off);
- prescribed background centering (LETKF-pbc): X = inflation * (x_m^raw - mean);
- k=16 candidates reuse the first 16 members (nested, so both member counts see
  identical perturbations and no extra model cost);
- LETKF-nat variant (natural ensemble mean as prior) is optional and separate.

Config file: JSON list of {name, k, inflation, r_loc_km, gamma,
mslp_high_elevation_factor, thinning_block}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional import evaluation as ev  # noqa: E402
from offgrid_da.traditional.analysis_driver import build_r_diag  # noqa: E402
from offgrid_da.traditional.background_error import BackgroundErrorModel  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar, tuning_subset_2021  # noqa: E402
from offgrid_da.traditional.ensemble import (BASE_ENSEMBLE_SEED, RHO_HISTORY,  # noqa: E402
                                            generate_history_perturbations)
from offgrid_da.traditional.letkf import LETKF, LETKFNeighborhood  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402
from offgrid_da.traditional.thinning import thin_observations  # noqa: E402

CAL = ROOT / "outputs/traditional_da_v1/calibration"
K_MAX = 32
SEED_EPOCH = pd.Timestamp("2018-01-01 00:00:00")


def stable_cycle_seed(valid):
    """Seed from the absolute 6-hour cycle index since the training-period start.

    Independent of subsetting, sharding and resume order, so a sharded or
    restarted run reproduces exactly the same perturbations for a given cycle.
    """
    idx = int((pd.Timestamp(valid) - SEED_EPOCH) / pd.Timedelta(hours=6))
    return int(BASE_ENSEMBLE_SEED + idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--cycles", default="all", choices=("all", "tuning", "first"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--length-surface", type=float, default=200.0)
    ap.add_argument("--length-upper", type=float, default=600.0)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--natural-mean", action="store_true")
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--backend", default="numpy", choices=("numpy", "torch"))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--pert-threads", type=int, default=8,
                    help="threads for the per-member B square-root (deterministic: bitwise "
                         "identical to the serial loop; ~7 s -> ~1.6 s of the cycle)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    configs = json.loads(Path(args.configs).read_text())
    for c in configs:
        if c["k"] > K_MAX:
            raise ValueError("k exceeds propagated ensemble size")

    from offgrid_da.traditional.forecast import FrozenArchesForecast, load_era5_state
    import pandas as pd

    rcal = json.loads((CAL / "r_calibration.json").read_text())
    bmodel = BackgroundErrorModel.from_statistics(
        CAL / "b_statistics.npz", [args.length_surface] + [args.length_upper] * 6,
        alpha=args.alpha, cache_dir="/tmp/opencode/legendre_cache", zonal_std=True)
    cd = CycleData()
    if args.cycles == "tuning":
        wanted = set(tuning_subset_2021())
        cycles = [it for it in cd.rows(args.year) if cd.valid_time(it[1]) in wanted]
    elif args.cycles == "first":
        cycles = cd.rows(args.year)[: args.limit or 1]
    else:
        cycles = cd.rows(args.year)[: args.limit] if args.limit else cd.rows(args.year)
    if args.nshards > 1:
        cycles = cycles[args.shard::args.nshards]
        print(f"shard {args.shard}/{args.nshards}: {len(cycles)} cycles", flush=True)
    out_dirs = {c["name"]: Path(args.out) / c["name"] for c in configs}
    for d in out_dirs.values():
        (d / "cycles").mkdir(parents=True, exist_ok=True)
    diag_jsonl = {n: (d / "ensemble_diagnostics.jsonl").open("a") for n, d in out_dirs.items()}

    print(f"LETKF {len(cycles)} cycles, {len(configs)} configs, k_max={K_MAX}, "
          f"beta={args.beta}, Ls={args.length_surface}, Lu={args.length_upper}", flush=True)
    forecast = FrozenArchesForecast(device=args.device, batch_size=args.batch_size)
    latw = ev.COSW[:, None]
    w = np.broadcast_to(latw, (121, 240))
    t_start = time.perf_counter()
    n_prop = 0
    # streaming ERA5 state cache: cycles advance 6h, so init/prev are earlier
    # cycle states already read once (avoids re-reading 82 channels from netCDF)
    era5_cache = {}

    def era5_state(t):
        if t not in era5_cache:
            if len(era5_cache) > 6:
                era5_cache.pop(sorted(era5_cache)[0])
            era5_cache[t] = cd.era5.read(t)
        return era5_cache[t]

    # Ensemble perturbations are the largest CPU phase of a cycle (~7.5 s serial,
    # ~1.7 s threaded, vs ~8.5 s of GPU work). They depend ONLY on the cycle time,
    # so they are computed one cycle ahead on a background thread and simply
    # awaited when needed: the GPU no longer idles during that phase. Determinism
    # is unaffected (per-member results are bitwise identical to the serial loop).
    from concurrent.futures import ThreadPoolExecutor
    prefetch = ThreadPoolExecutor(max_workers=1)
    pert_futs = {}

    def submit_pert(ci):
        if ci < 0 or ci >= len(cycles):
            return
        v = cd.valid_time(cycles[ci][1])
        stamp_i = str(v).replace(":", "").replace("-", "").replace(" ", "T")
        if stamp_i in pert_futs:
            return
        if all((out_dirs[c["name"]] / "cycles" / f"{stamp_i}.npz").exists() for c in configs):
            return  # skipped cycle: never compute its perturbations
        pert_futs[stamp_i] = prefetch.submit(
            generate_history_perturbations, bmodel, K_MAX, stable_cycle_seed(v),
            args.beta, RHO_HISTORY, args.pert_threads)

    submit_pert(0)
    for ci, item in enumerate(cycles):
        valid = cd.valid_time(item[1])
        stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
        pending = [c for c in configs if not (out_dirs[c["name"]] / "cycles" / f"{stamp}.npz").exists()]
        submit_pert(ci + 1)   # keep one cycle of CPU work in flight
        if not pending:
            pert_futs.pop(stamp, None)   # never retain perturbations for skipped cycles
            continue
        bg = cd.background(item)
        ref = np.asarray(cd.reference(valid), dtype=np.float64)
        obs0 = context_fourvar(cd.observation_sample(valid))
        held = cd.observation_sample(valid)
        held4 = {"lat": held["heldout_obs_locations"].numpy()[:, 0],
                 "lon": held["heldout_obs_locations"].numpy()[:, 1]}
        seed = stable_cycle_seed(valid)
        init = valid - pd.Timedelta(hours=6)
        prev = valid - pd.Timedelta(hours=12)
        d_prev, d_state = pert_futs.pop(stamp).result()
        s_prev = era5_state(prev)
        s_init = era5_state(init)
        members = forecast.propagate(
            s_prev[None] + d_prev.astype(np.float32),
            s_init[None] + d_state.astype(np.float32),
            int(init.timestamp()))
        n_prop += 1
        mean = members.mean(axis=0, dtype=np.float64)
        anom = members.astype(np.float64) - mean[None]
        nat_diff = np.sqrt((((mean - bg) ** 2) * w).sum((1, 2)) / w.sum())
        nb_cache = {}
        for c in pending:
            k = int(c["k"])
            X = anom[:k] * float(c["inflation"])
            prior = mean if args.natural_mean else bg.astype(np.float64)
            obs = thin_observations(obs0, int(c.get("thinning_block", 1)))
            r_diag = build_r_diag(obs, rcal, c["gamma"], float(c.get("mslp_high_elevation_factor", 1.0)))
            H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
            nb_key = (float(c["r_loc_km"]), int(c.get("thinning_block", 1)))
            if nb_key not in nb_cache:
                nb_cache[nb_key] = LETKFNeighborhood(obs["lat"], obs["lon"], float(c["r_loc_km"]))
            nb = nb_cache[nb_key]
            if args.backend == "torch":
                from offgrid_da.traditional.torchletkf import TorchLETKF
                tdev = torch.device(args.device)
                hb = H.forward(prior)
                Yobs = np.stack([H.forward(prior + X[m]) for m in range(k)], axis=-1) - hb[:, None]
                filt = TorchLETKF(nb, obs["values"], r_diag, tdev, chunk=args.chunk)
                xa, Xa, dl = filt.analyze(prior, X, Yobs, hb)
            else:
                filt = LETKF(H, obs["values"], r_diag, nb, chunk=args.chunk)
                xa, Xa, dl = filt.analyze(prior, X, return_ensemble=True)
            if not np.isfinite(xa).all():
                raise ValueError(f"nonfinite analysis at {valid} {c['name']}")
            den = ev.denominators_at(valid, obs0)
            records = ev.cycle_metrics(valid, {"letkf": xa, "background": bg}, ref, den, obs0, held4)
            post_spread = Xa.var(axis=0)
            spread_rms = float(np.sqrt((post_spread * w).sum() / (w.sum() * 82)))
            err_rms = float(np.sqrt((((xa - ref) ** 2) * w).sum() / (w.sum() * 82)))
            err_t2m = float(np.sqrt((((xa - ref) ** 2)[2] * w).sum() / (w.sum() * 240)))
            spread_t2m = float(np.sqrt((post_spread[2] * w).sum() / (w.sum() * 240)))
            ev.save_cycle(out_dirs[c["name"]], valid, records, den, obs0, held4,
                          extra={"local_obs_max": dl["local_obs_max"],
                                 "spread_rms_all": spread_rms, "error_rms_all": err_rms,
                                 "n_obs": len(obs["values"]), "seed": seed})
            diag_jsonl[c["name"]].write(json.dumps({
                "time": str(valid), "n_obs": int(len(obs["values"])),
                "local_obs_max": int(dl["local_obs_max"]), "k": k, "seed": seed,
                "inflation": c["inflation"], "r_loc_km": c["r_loc_km"],
                "spread_rms_all": spread_rms, "error_rms_all": err_rms,
                "spread_error_ratio": spread_rms / max(err_rms, 1e-12),
                "prior_mean_minus_background_rms_t2m": float(
                    np.sqrt((((prior - bg) ** 2)[2] * w).sum() / w.sum())),
                "post_spread_t2m_rms": spread_t2m, "error_t2m_rms": err_t2m,
                "spread_error_ratio_t2m": spread_t2m / max(err_t2m, 1e-12),
            }) + "\n")
        if n_prop % 10 == 0:
            dt = time.perf_counter() - t_start
            print(f"{n_prop} propagated, cycle {ci+1}/{len(cycles)}, {dt:.0f}s "
                  f"({dt/max(n_prop,1):.1f}s/cycle)", flush=True)
    for f in diag_jsonl.values():
        f.close()
    prefetch.shutdown(wait=True)
    for c in configs:
        (out_dirs[c["name"]] / "run_summary.json").write_text(json.dumps({
            "config": c, "cycles": len(cycles), "year": args.year,
            "beta": args.beta, "length_surface_km": args.length_surface,
            "length_upper_km": args.length_upper, "alpha": args.alpha,
            "variant": "nat" if args.natural_mean else "pbc",
            "propagation_cycles": n_prop,
            "wall_seconds": time.perf_counter() - t_start,
            "model_steps": forecast.n_steps,
        }, indent=1) + "\n")
    print(f"LETKF DONE {n_prop} propagations, {len(configs)} configs, "
          f"{time.perf_counter()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
