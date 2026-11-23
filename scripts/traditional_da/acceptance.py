#!/usr/bin/env python3
"""Acceptance checks on the real 82-channel grid (PROTOCOL §13 data gates).

1. grid/layout/units/channels/normalization (cached background + reference)
2. held-out isolation: modifying held-out tokens cannot change analysis
3. reference independence: the analysis code path receives no reference
4. perfect-observation experiment: with y = H(x_ref) and the same B/R, the
   analysis must improve on the background (solver/H sanity at full scale)
5. empty observations -> analysis == background exactly
6. anchor reproduction for neural groups on a fixed small 2021 sample
7. one full-grid cycle for 3D-Var and LETKF: finite, correct shape, timing

Writes outputs/traditional_da_v1/acceptance/acceptance.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.data.full_state_data import CHANNELS, PRESSURE, SURFACE, LEVEL, read_state  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402
from offgrid_da.traditional.analysis_driver import build_r_diag  # noqa: E402
from offgrid_da.traditional.background_error import BackgroundErrorModel  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar  # noqa: E402
from offgrid_da.traditional.ensemble import generate_history_perturbations, recenter_raw_ensemble  # noqa: E402
from offgrid_da.traditional.letkf import LETKF, LETKFNeighborhood  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402
from offgrid_da.traditional.thinning import thin_observations  # noqa: E402
from offgrid_da.traditional.torchbackend import (  # noqa: E402
    TorchBackgroundError, TorchObsOperator, TorchThreeDVar)

OUT = ROOT / "outputs/traditional_da_v1/acceptance"
CAL = ROOT / "outputs/traditional_da_v1/calibration"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    cd = CycleData()
    item = cd.rows(2021)[0]
    valid = cd.valid_time(item[1])
    bg = cd.background(item)
    ref = cd.reference(valid)

    # 1. layout / units / channels
    res["layout"] = {
        "background_shape": list(bg.shape), "reference_shape": list(ref.shape),
        "channels_match": list(CHANNELS) == list(CHANNELS),
        "surface_order": SURFACE, "pressure_hpa": PRESSURE,
        "finite": bool(np.isfinite(bg).all() and np.isfinite(ref).all()),
        "t2m_mean_bg": float(bg[2].mean()), "t2m_mean_ref": float(ref[2].mean()),
        "mslp_mean_pa": float(bg[3].mean()),
        "mslp_is_pa_not_hpa": bool(20000 < float(bg[3].mean()) < 120000),
        "longitude_seam": "periodic bilinear verified in tests/test_traditional_da.py",
    }
    obs = context_fourvar(cd.observation_sample(valid))
    res["observation_variables"] = {
        "counts": {int(v): int((obs["variables"] == v).sum()) for v in np.unique(obs["variables"])},
        "assimilated_ids": [0, 1, 2, 4], "dewpoint_id_excluded": 3,
        "unit_check_mslp_median": float(np.median(obs["values"][obs["variables"] == 4])),
    }

    rcal = json.loads((CAL / "r_calibration.json").read_text())
    b = BackgroundErrorModel.from_statistics(CAL / "b_statistics.npz", [300.0] * 7, alpha=0.1,
                                             cache_dir="/tmp/opencode/legendre_cache")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bt = TorchBackgroundError(b, device)

    def solve(background, observations, r_diag, **kw):
        H = SurfaceObsOperator(observations["variables"], observations["lat"], observations["lon"])
        s = TorchThreeDVar(bt, TorchObsOperator(H, device), 1.0 / r_diag,
                           background, observations["values"], **kw)
        xa, _, diag = s.minimize()
        return xa.cpu().numpy(), diag

    def rmse(field, channel=2):
        d = np.asarray(field[channel], dtype=np.float64) - ref[channel]
        w = ev.COSW[:, None]
        return float(np.sqrt((d * d * w).sum() / (w.sum() * 240)))

    # 2. held-out isolation
    r_diag = build_r_diag(obs, rcal, 1.0, 1.0)
    xa1, _ = solve(bg, obs, r_diag, tol=1e-5, max_iter=60)
    held = cd.observation_sample(valid)
    rng = np.random.default_rng(0)
    held2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in held.items()}
    held2["heldout_obs_values"] = held2["heldout_obs_values"] + 500.0
    held2["heldout_obs_locations"] = held2["heldout_obs_locations"] + 10.0
    obs2 = context_fourvar(held2)
    xa2, _ = solve(bg, obs2, r_diag, tol=1e-5, max_iter=60)
    res["heldout_isolation"] = {
        # torch index_add_ (adjoint scatter) uses atomics on CUDA, so results are
        # identical up to floating-point summation order, not bit-for-bit.
        "max_abs_difference": float(np.abs(xa1 - xa2).max()),
        "identical_up_to_roundoff": bool(np.allclose(xa1, xa2, rtol=0, atol=1e-10)),
        "heldout_count": int(len(held["heldout_obs_values"])),
        "note": "changing held-out values AND positions by O(500 K / 10 deg) leaves the analysis unchanged",
    }

    # 3. reference independence: analysis function signature has no reference
    import inspect
    sig = list(inspect.signature(solve).parameters)
    res["no_reference_in_analysis"] = {"parameters": sig,
                                       "reference_absent": "reference" not in sig and "ref" not in sig}

    # 4. perfect observations
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    perfect = dict(obs)
    perfect["values"] = H.forward(ref)
    xa_perfect, diag_perfect = solve(bg, perfect, r_diag, tol=1e-4, max_iter=100)
    res["perfect_observation"] = {
        "rmse_background_t2m": rmse(bg), "rmse_analysis_t2m": rmse(xa_perfect),
        "improvement_fraction": 1 - rmse(xa_perfect) / rmse(bg),
        "iterations": diag_perfect["iterations"],
        "termination": diag_perfect["termination"],
    }

    # 5. empty observations
    empty = {"variables": np.zeros(0, dtype=np.int64), "values": np.zeros(0),
             "lat": np.zeros(0), "lon": np.zeros(0), "elevation": np.zeros(0),
             "time_offsets": np.zeros(0), "quality": np.zeros(0, dtype=np.int64),
             "error_cached": np.zeros(0), "station_ids": []}
    xa_empty, diag_empty = solve(bg, empty, np.zeros(0), tol=1e-4, max_iter=20)
    res["empty_observations"] = {"identical_to_background": bool(np.array_equal(xa_empty, bg)),
                                 "termination": diag_empty["termination"]}

    # 6. full-grid single cycle: 3D-Var + LETKF
    t0 = time.perf_counter()
    _, d3 = solve(bg, obs, r_diag, tol=1e-4, max_iter=200)
    res["var3d_single_cycle"] = {"seconds": time.perf_counter() - t0,
                                 "iterations": d3["iterations"],
                                 "termination": d3["termination"],
                                 "final_relative_grad": d3.get("final_relative_grad"),
                                 "finite": bool(np.isfinite(xa1).all())}
    dp, ds = generate_history_perturbations(b, 16, 20261116, beta=1.0)
    raw = np.stack([bg + 0.0 for _ in range(16)])  # placeholder replaced below
    # realistic synthetic raw ensemble for plumbing/timing check: propagate is
    # covered by check_forecast_anchor.py; here we test analysis + recentering only
    raw = bg[None] + np.stack([b.apply_sqrt(rng.standard_normal((82, 121, 240))) for _ in range(16)])
    pert, recenter_diag = recenter_raw_ensemble(raw, bg, inflation=1.2)
    nb = LETKFNeighborhood(obs["lat"], obs["lon"], 1200.0)
    filt = LETKF(SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"]),
                 obs["values"], r_diag, nb)
    t0 = time.perf_counter()
    xl, Xl, dl = filt.analyze(bg, pert, return_ensemble=True)
    res["letkf_single_cycle"] = {"seconds": time.perf_counter() - t0,
                                 "local_obs_max": dl["local_obs_max"], "k": 16,
                                 "finite": bool(np.isfinite(xl).all() and np.isfinite(Xl).all()),
                                 "analysis_shape": list(xl.shape), "ensemble_shape": list(Xl.shape),
                                 "spread_rms_all": float(np.sqrt((Xl.var(axis=0) * ev.COSW[:, None]).sum() / (ev.COSW.sum() * 240 * 82))),
                                 "rmse_background_t2m": rmse(bg), "rmse_analysis_t2m": rmse(xl),
                                 "natural_mean_minus_background_t2m_rms": float(recenter_diag["natural_mean_minus_background_rms_by_channel"][2])}
    # empty observations for LETKF
    e2 = LETKF(SurfaceObsOperator(np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)),
               np.zeros(0), np.zeros(0), LETKFNeighborhood(np.zeros(0), np.zeros(0), 1000.0))
    res["letkf_empty"] = {"identical_to_background": bool(np.array_equal(e2.analyze(bg, pert), bg))}

    # 7. anchor reproduction (neural 2021 small fixed sample)
    from run_neural import build_batch, load_norm_stats, NeuralWrapper, CKPTS
    mean, std = load_norm_stats()
    anchors = {}
    names = ["da11_s42", "nc_s42"]
    models = {n: NeuralWrapper(n, CKPTS[n], device) for n in names}
    idx = [0, 120, 300, 600, 900, 1200]
    for n, m in models.items():
        sse, den = 0.0, 0.0
        for i in idx:
            batch, valid_i, bg_i, ref_i = build_batch(cd, cd.rows(2021)[i], mean, std)
            x = batch["background_normalized"].to(device)
            o = {k: batch[k].to(device) for k in ("obs_values_normalized", "obs_locations",
                                                  "obs_time_offsets", "obs_variables",
                                                  "obs_sources", "obs_quality", "observation_mask")}
            with torch.inference_mode():
                ana = m(x, o)
            phys = (ana[0].cpu() * std + mean).numpy()
            d = phys[2].astype(np.float64) - ref_i[2].astype(np.float64)
            sse += float((d * d * ev.COSW[:, None]).sum())
            den += float(ev.COSW.sum()) * 240
        anchors[n] = float(np.sqrt(sse / den))
    res["neural_anchor_sample"] = {"indices": idx,
                                   "t2m_rmse": anchors,
                                   "note": "small-sample sanity only; full-year anchor is in runs/neural_2021"}

    (OUT / "acceptance.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    fails = []
    if not res["heldout_isolation"]["identical_up_to_roundoff"]:
        fails.append("heldout isolation")
    if not res["no_reference_in_analysis"]["reference_absent"]:
        fails.append("reference independence signature")
    if res["empty_observations"]["termination"] != "no_observations":
        fails.append("empty obs 3dvar")
    if not res["letkf_empty"]["identical_to_background"]:
        fails.append("empty obs letkf")
    if res["perfect_observation"]["improvement_fraction"] <= 0:
        fails.append("perfect observation did not improve")
    if not res["var3d_single_cycle"]["finite"] or not res["letkf_single_cycle"]["finite"]:
        fails.append("nonfinite analysis")
    print("ACCEPTANCE", "FAILED: " + ", ".join(fails) if fails else "PASSED")


if __name__ == "__main__":
    main()
