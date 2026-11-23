"""Ensemble perturbation generation for LETKF (training-period statistics only).

Predeclared mechanism (PROTOCOL §6):
- structure: the same training-period B square root L used by 3D-Var;
- amplitude beta (validation-tuned);
- temporal consistency between the two history states (t-12h, t-6h):
      d_prev  = beta * L v1
      d_state = beta * L (rho v1 + sqrt(1-rho^2) v2),  rho = 0.8 fixed;
- v1, v2 ~ N(0, I), seeded per cycle (ensemble seed, reported separately from
  model seeds 42/43). No reference field at the analysis time is ever used.

After model propagation the raw ensemble is re-centered on the cached background
(prescribed background centering, LETKF-pbc) by recenter_raw_ensemble().
"""
from __future__ import annotations

import numpy as np

RHO_HISTORY = 0.8
BASE_ENSEMBLE_SEED = 20261116


def cycle_seed(cycle_index: int, base: int = BASE_ENSEMBLE_SEED) -> int:
    return int(base + cycle_index)


def generate_history_perturbations(bmodel, k, seed, beta, rho=RHO_HISTORY, threads=1):
    """Return (d_prev, d_state), each [k,82,121,240] float32, in physical units.

    threads>1 evaluates the per-member B square-root applications on a thread
    pool. Each member is computed by exactly the same sequence of numpy calls,
    so the result is BITWISE identical to the serial loop (verified); the speedup
    matters because this is the largest CPU phase of a LETKF cycle (~7 s of a
    17 s cycle) and the GPU sits idle while it runs.
    """
    if not 0 <= rho <= 1:
        raise ValueError("rho in [0,1]")
    rng = np.random.default_rng(seed)
    v1 = rng.standard_normal((k, 82, 121, 240))
    v2 = rng.standard_normal((k, 82, 121, 240))
    mix = rho * v1 + np.sqrt(1 - rho ** 2) * v2
    d_prev = np.empty((k, 82, 121, 240), dtype=np.float32)
    d_state = np.empty((k, 82, 121, 240), dtype=np.float32)

    def one(m, src, dest):
        dest[m] = (beta * bmodel.apply_sqrt(src[m])).astype(np.float32)

    if int(threads) > 1 and k > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(int(threads)) as pool:
            list(pool.map(lambda m: one(m, v1, d_prev), range(k)))
            list(pool.map(lambda m: one(m, mix, d_state), range(k)))
    else:
        for m in range(k):
            one(m, v1, d_prev)
            one(m, mix, d_state)
    return d_prev, d_state


def recenter_raw_ensemble(raw_members, background, inflation=1.0):
    """Prescribed background centering (LETKF-pbc).

    raw_members [k,82,H,W]: model-propagated perturbed histories.
    Returns (perturbations [k,82,H,W] around background, diagnostics dict).
    perturbations = inflation * (raw - mean(raw)); ensemble = background + perturbations.
    """
    raw = np.asarray(raw_members, dtype=np.float64)
    xb = np.asarray(background, dtype=np.float64)
    mean = raw.mean(axis=0)
    pert = (inflation * (raw - mean)).astype(np.float64)
    diff = mean - xb
    latw = np.maximum(np.cos(np.deg2rad(np.linspace(90, -90, 121))), 0)
    w = latw[None, :, None]
    diag = {
        "natural_mean_minus_background_rms_by_channel":
            np.sqrt((diff ** 2 * w).sum(axis=(1, 2)) / (w.sum() * 240)).tolist(),
        "natural_mean_minus_background_max_abs": float(np.abs(diff).max()),
        "raw_spread_rms_by_channel":
            np.sqrt((raw.var(axis=0) * w).sum(axis=(1, 2)) / (w.sum() * 240)).tolist(),
        "inflation": float(inflation),
    }
    return pert, diag
