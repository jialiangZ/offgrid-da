"""Independent observation-source branch for the multi-source analysis model (plan §C0, switches A = ACARS, D = drifting buoys).

One branch per source: its own token encoder (LayerNorm → MLP → LayerNorm, like ``RadiosondeEncoder``), its own radius-limited
cross-attention with its own neighbour budget (``max_tokens`` per grid query), applied as a residual on the grid features.  The
METAR path (80 neighbours, temporal encoder) is untouched and never shares a budget with these branches.

Numeric masking (the Meta / Wind / Full ablations of plan §C1):
  ``full``  : all features visible
  ``meta``  : every numeric dimension (values and innovations, declared by ``numeric_dims`` in the cache) zeroed; metadata
              (position, age, bands, validity flags, source flags) kept — the branch cannot read the measurement by any path
              because the zeroing happens on the feature tensor before the encoder
  ``wind``  : the dims listed in ``wind_mask_dims`` zeroed (ACARS: T and its innovation; drifters: T, MSLP and theirs)
  ``off``   : the branch is skipped entirely (contribution exactly zero; output equals the H6 model with the same weights)
An empty source (no tokens or all masked) contributes exactly zero: the attention returns zero updates when no valid token lies
within the radius (``MultisourceAnalysisModel._attend``), and no NaN arises for fully masked inputs.
"""
from __future__ import annotations

import torch
from torch import nn


class SourceBranch(nn.Module):
    def __init__(self, dim: int, heads: int, in_features: int, numeric_dims, wind_mask_dims, radius_km: float = 1000.0, max_tokens: int = 12):
        super().__init__()
        self.in_features = int(in_features); self.radius_km = float(radius_km); self.max_tokens = int(max_tokens)
        self.register_buffer("numeric_mask", torch.zeros(self.in_features, dtype=torch.bool), persistent=False)
        self.register_buffer("wind_mask", torch.zeros(self.in_features, dtype=torch.bool), persistent=False)
        self.numeric_mask[list(numeric_dims)] = True
        self.wind_mask[list(wind_mask_dims)] = True
        self.proj = nn.Sequential(nn.LayerNorm(self.in_features), nn.Linear(self.in_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def apply_mode(self, features: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "full":
            return features
        if mode == "meta":
            return features.masked_fill(self.numeric_mask, 0.)
        if mode == "wind":
            return features.masked_fill(self.wind_mask, 0.)
        raise ValueError(f"unknown source mode {mode!r}")

    def encode(self, features: torch.Tensor, mask: torch.Tensor, mode: str = "full"):
        """features [B, R, F], mask [B, R] -> tokens [B, R, dim] (zero where invalid), mask."""
        if features.ndim != 3 or mask.shape != features.shape[:2] or features.shape[-1] != self.in_features:
            raise ValueError(f"features [B, R, {self.in_features}] and mask [B, R] required")
        mask = mask.bool() & torch.isfinite(features).all(-1)
        safe = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))
        safe = self.apply_mode(safe, mode)
        return self.norm(self.proj(safe)).masked_fill(~mask.unsqueeze(-1), 0.), mask
