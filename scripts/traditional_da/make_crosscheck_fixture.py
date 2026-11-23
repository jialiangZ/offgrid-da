#!/usr/bin/env python3
"""Stage-1 fixture for the pyPDAF cross-check (run in the main project env).

Writes one real cycle's ensemble, background, grid-point observations and the
analysis produced by our ensemble-space update. The pyPDAF environment then runs
PDAF's global ETKF on the same arrays and compares (stage 2), so the two codes
never need to share a Python environment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.traditional.background_error import BackgroundErrorModel  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar  # noqa: E402
from offgrid_da.traditional.ensemble import cycle_seed, generate_history_perturbations  # noqa: E402
from offgrid_da.traditional.letkf import LETKF, LETKFNeighborhood  # noqa: E402
from offgrid_da.traditional.obsops import SurfaceObsOperator  # noqa: E402

NLAT, NLON, NCH, K, POBS = 121, 240, 82, 8, 200
OUT = ROOT / "outputs/traditional_da_v1/crosscheck"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261116)
    cd = CycleData()
    item = cd.rows(2021)[0]
    valid = cd.valid_time(item[1])
    bg = cd.background(item).astype(np.float64)
    obs0 = context_fourvar(cd.observation_sample(valid))

    li = np.clip(np.round((90.0 - obs0["lat"]) / 1.5).astype(int), 0, NLAT - 1)
    lj = np.mod(np.round(obs0["lon"] / 1.5).astype(int), NLON)
    seen, keep = set(), np.zeros(len(li), dtype=bool)
    for n, (v, i, j) in enumerate(zip(obs0["variables"], li, lj)):
        key = (int(v), int(i), int(j))
        if key not in seen:
            seen.add(key)
            keep[n] = True
    sel = np.flatnonzero(keep)
    sel = sel[np.linspace(0, len(sel) - 1, min(POBS, len(sel)), dtype=int)]
    variables = obs0["variables"][sel].astype(np.int64)
    lat = 90.0 - 1.5 * li[sel]
    lon = 1.5 * lj[sel]
    y = obs0["values"][sel].astype(np.float64)
    r_diag = np.full(len(y), 4.0)

    H = SurfaceObsOperator(variables, lat, lon)
    # physical, training-period B-based perturbations (same generator as LETKF):
    # white noise in v-space would give non-physical amplitudes per channel and
    # an ill-conditioned observation-space ensemble covariance.
    bmodel = BackgroundErrorModel.from_statistics(
        ROOT / "outputs/traditional_da_v1/calibration/b_statistics.npz",
        [150.0] + [300.0] * 6, alpha=0.1, cache_dir="/tmp/opencode/legendre_cache")
    _, X = generate_history_perturbations(bmodel, K, cycle_seed(0), 1.0)
    X = X.astype(np.float64)
    X -= X.mean(axis=0)
    xa = np.asarray(LETKF(H, y, r_diag, LETKFNeighborhood(lat, lon, None),
                          chunk=4096).analyze(bg, X))
    np.savez_compressed(
        OUT / "fixture.npz", cycle=str(valid),
        background=bg.astype(np.float32), ensemble=(bg[None] + X).astype(np.float32),
        xa_ours=xa.astype(np.float32), y=y, r_diag=r_diag,
        variables=variables, grid_i=li[sel], grid_j=lj[sel], k=K)
    print(f"wrote {OUT/'fixture.npz'}: cycle {valid}, k={K}, p={len(y)}")
    print("background T2M rms", float(np.sqrt((bg[2] ** 2).mean())))


if __name__ == "__main__":
    main()
