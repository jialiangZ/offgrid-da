"""R0.1 — the one metric of Research V2 (plan §7): cos-lat weighted per-channel SSE pooled over cycles, ONE denominator, then
normalisation by the decade scale, the frozen 10-group weights and a single square root.  Never a mean of daily RMSEs, never mixed units.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import common as R
from ..dataset_v2.plan_e import common as C

LAT = np.linspace(90, -90, 121)
LAT_W = np.cos(np.deg2rad(LAT)).clip(min=0.0)                     # un-normalised cos-lat per row (da_09 / D5 convention)
N_LON = 240
DEN_UNIT = float(LAT_W.sum() * N_LON)                             # cos-lat denominator of one cycle
GROUPS = [(str(i), [i]) for i in range(4)] + [(str(i), list(range(i, i + 13))) for i in range(4, 82, 13)]   # 10 groups: 4 surface + 6 level variables (error_balanced.GROUPS)
GROUP_NAME = {str(i): n for i, n in enumerate(C.SURFACE_ORDER)} | {str(4 + 13 * k): v for k, v in enumerate(C.LEVEL_ORDER)}
IDX = {c: i for i, c in enumerate(C.CHANNELS_SHORT)}


def lat_weights(device=None, dtype=torch.float64) -> torch.Tensor:
    return torch.as_tensor(LAT_W, dtype=dtype, device=device)[None, None, :, None]


def sse_channels(pred: torch.Tensor, target: torch.Tensor, latw: torch.Tensor | None = None) -> torch.Tensor:
    """[B,82,121,240] → [82] cos-lat weighted SSE (float64), summed over the batch."""
    latw = latw if latw is not None else lat_weights(pred.device)
    return ((pred.double() - target.double()).square() * latw).sum(dim=(0, 2, 3))


def sse_masked(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, latw: torch.Tensor | None = None) -> torch.Tensor:
    latw = latw if latw is not None else lat_weights(pred.device)
    m = (mask.to(pred.device).double() > 0)[None, None]
    return ((pred.double() - target.double()).square() * latw * m).sum(dim=(0, 2, 3))


def den_of_mask(mask, latw: torch.Tensor | None = None, batch: int = 1) -> float:
    """cos-lat denominator restricted to a [121,240] boolean mask (Σ cosφ over the masked cells), times the number of cycles.
    (Fixed 2026-12-24: the earlier latw[0,0,:,None] gave a [121,1,1] weight → a 121× too large denominator for every stratum;
    relative comparisons were unaffected, absolute stratum RMSEs were √121 too small.)"""
    latw = latw if latw is not None else lat_weights()
    m = torch.as_tensor(np.asarray(mask, dtype=bool), device=latw.device).double()[None, :, :]
    return float((latw[0, 0, :, 0][:, None] * m).sum()) * batch


def score_from_sse(sse: np.ndarray, den: float, weights: np.ndarray, std: np.ndarray) -> float:
    """score = sqrt(Σ_c w_c · (SSE_c / den) / σ_c²)."""
    mse_n = np.asarray(sse, np.float64) / float(den) / np.asarray(std, np.float64) ** 2
    return float(np.sqrt((mse_n * np.asarray(weights, np.float64)).sum()))


def metrics_from_sse(sse: np.ndarray, den: float, weights: np.ndarray, std: np.ndarray) -> dict:
    sse = np.asarray(sse, np.float64); weights = np.asarray(weights, np.float64); std = np.asarray(std, np.float64)
    mse_n = sse / float(den) / std ** 2                  # SSE is accumulated on decade-normalised fields → normalised MSE, then rescaled
    contrib = {GROUP_NAME[g]: float((mse_n[ix] * weights[ix]).sum()) for g, ix in GROUPS}
    total = float((mse_n * weights).sum())
    return {"score": math.sqrt(total), "group_weighted_mse": contrib, "group_fraction": {k: v / max(total, 1e-30) for k, v in contrib.items()},
            "group_rmse_normalized": {k: math.sqrt(v) for k, v in contrib.items()},
            "physical_rmse_by_channel": {c: float(np.sqrt(mse_n[i]) * std[i]) for i, c in enumerate(C.CHANNELS_SHORT)},      # sqrt(mse_norm) × σ_c → the channel's physical unit
            "normalized_rmse_by_channel": {c: float(np.sqrt(mse_n[i])) for i, c in enumerate(C.CHANNELS_SHORT)}, "den": float(den),
            "unit": "score dimensionless (decade-normalised, 10-group weighted RMSE); per-channel RMSE in the channel's physical unit"}


def group_table(mse_n: np.ndarray, weights: np.ndarray) -> dict:
    """Group-internal weighted RMS (weights normalised inside the group — distinct from the score² contribution)."""
    out = {}
    for g, ix in GROUPS:
        w = weights[ix]; out[GROUP_NAME[g]] = float(np.sqrt((mse_n[ix] * w).sum() / w.sum()))
    return out


def relative_pct(new: float, ref: float) -> float:
    """100 × (ref − new) / ref  (positive = improvement)."""
    return 100.0 * (ref - new) / ref


# ---------------------------------------------------------------------------------------------- strata
PHASES = (0, 6, 12, 18)


def season_of(month: int) -> str:
    return {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[month]


def strata_masks(static) -> dict[str, np.ndarray]:
    s = static.strata(); out = {k: v for k, v in s.items()}
    out["ocean_06_18"] = s["ocean"]; out["land_06_18"] = s["land"]
    return out


def wind_vector_rmse(mse_u: float, mse_v: float) -> float:
    return math.sqrt(0.5 * (mse_u + mse_v))
