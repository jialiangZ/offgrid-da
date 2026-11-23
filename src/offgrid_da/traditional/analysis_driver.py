"""Single-cycle analysis drivers for the traditional methods.

These functions take ONLY (background, context observations, frozen config).
The reference field is never an argument: inference cannot read it. Held-out
observations are never consumed (context_fourvar reads only obs_* arrays).
"""
from __future__ import annotations

import numpy as np

from .obsops import SurfaceObsOperator
from .var3d import ThreeDVar
from .letkf import LETKF, LETKFNeighborhood


def build_r_diag(obs, r_calibration, gamma=1.0, mslp_hi_factor=1.0):
    """Diagonal R in physical units^2 from calibrated effective errors.

    gamma: scalar or per-variable dict {var_id: factor} (validation-tuned).
    mslp_hi_factor: extra variance factor for MSLP stations above 1500 m.
    """
    sig = {}
    for v in (0, 1, 2, 4):
        if isinstance(gamma, dict):
            g = gamma[str(v)] if str(v) in gamma else gamma[v]
        else:
            g = gamma
        sig[v] = (float(g) * r_calibration[str(v)]["sigma_effective"]) ** 2
    r = np.array([sig[int(v)] for v in obs["variables"]], dtype=np.float64)
    if mslp_hi_factor != 1.0:
        m = (obs["variables"] == 4) & (obs["elevation"] > 1500.0)
        r[m] *= float(mslp_hi_factor)
    return r


def analyze_cycle_var3d(background, obs, bmodel, r_diag, tol=1e-4, max_iter=200,
                        backend="numpy", device=None, torch_bmodel=None, torch_obs=None):
    """Static 3D-Var analysis. Returns (analysis [82,121,240], diagnostics)."""
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    if backend == "torch":
        from .torchbackend import TorchThreeDVar
        solver = TorchThreeDVar(torch_bmodel, torch_obs, r_diag, background, obs["values"],
                                tol=tol, max_iter=max_iter)
        analysis_t, _, diag = solver.minimize()
        return analysis_t.cpu().numpy(), diag
    solver = ThreeDVar(bmodel, H, r_diag, background, obs["values"], tol=tol, max_iter=max_iter)
    analysis, _, diag = solver.minimize()
    return analysis, diag


def analyze_cycle_letkf(background, perturbations, obs, r_diag, cutoff_km,
                        neighborhood=None, chunk=256, return_ensemble=False):
    """LETKF analysis (perturbations already centered on background and inflated).

    Returns analysis, or (analysis, analysis_perturbations, diagnostics).
    """
    H = SurfaceObsOperator(obs["variables"], obs["lat"], obs["lon"])
    if neighborhood is None:
        neighborhood = LETKFNeighborhood(obs["lat"], obs["lon"], cutoff_km)
    filt = LETKF(H, obs["values"], r_diag, neighborhood, chunk=chunk)
    return filt.analyze(background, perturbations, return_ensemble=return_ensemble)
