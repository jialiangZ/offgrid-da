"""Radiosonde segment encoder (plan B2): one token per (profile, pressure band) with log-p / variable / position
/ age encodings and validity masks; a separate attention branch consumes them (max 12 tokens, radius 1000 km).

Segment feature vector (all already normalised by the caller, missing -> 0 with a validity flag):
  logp (mean log-p of the band, normalised at 500 hPa), xyz (3), elevation/1000, age_hours/6, T_norm, u_norm, v_norm,
  n_levels/20, valid_T, valid_uv, band one-hot (3)  -> 15 features.
An empty source (no segments, or all masked) must produce exactly zero contribution downstream: the encoder
returns tokens whose invalid rows are zeroed, and the analysis model's attention returns zero updates when no
valid token lies within the radius.
"""
from __future__ import annotations

import torch
from torch import nn

FEATURES = 15


class RadiosondeEncoder(nn.Module):
    def __init__(self, dim: int, in_features: int = FEATURES):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(in_features), nn.Linear(in_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, features: torch.Tensor, mask: torch.Tensor):
        """features [B, R, F], mask [B, R] -> tokens [B, R, dim] (zero where invalid), mask."""
        if features.ndim != 3 or mask.shape != features.shape[:2]:
            raise ValueError("features [B, R, F] and mask [B, R] required")
        mask = mask.bool() & torch.isfinite(features).all(-1)
        safe = torch.where(mask.unsqueeze(-1), features, torch.zeros_like(features))
        return self.norm(self.proj(safe)).masked_fill(~mask.unsqueeze(-1), 0.), mask
