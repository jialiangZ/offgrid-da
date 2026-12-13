"""Temporal encoder for per-(station, variable) METAR hour-bin sequences (plan B1).

Input: ``values`` [B, S, T] (normalised, latest qualifying report per hourly bin k = 1..T, k = 1 the most
recent), ``mask`` [B, S, T], ``age_hours`` [B, S, T] (t - obs_time, real minutes / 60), ``variables`` [B, S].
Shared scalar encoding + true time-delta embedding + one small causal self-attention layer; the hidden state
of the LAST VALID step is taken and compressed back to one token per (station, variable).  Sequences with no
valid step are skipped explicitly: their output is exactly zero and their validity flag is False, so adding
the output to the token of an L6/M1 sample changes nothing.  No NaN for fully masked or padded inputs.

The attention is written out with ``scaled_dot_product_attention`` so the combined per-sequence causal /
padding mask can be applied exactly; ``nn.MultiheadAttention`` would either merge masks incorrectly for rows
whose keys are all padding (NaN) or reject a [B*S, T, T] boolean mask.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def causal_mask(T: int, device) -> torch.Tensor:
    """[T, T] boolean; True = query row t may NOT attend to key column."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


def combined_mask(mask: torch.Tensor) -> torch.Tensor:
    """[N, T, T] additive float mask from padding [N, T]: causal | padding; rows with every key blocked keep only the
    diagonal (garbage but finite; never read because only the last valid step is used)."""
    N, T = mask.shape
    att = causal_mask(T, mask.device)[None] | (~mask)[:, None, :]
    all_blocked = att.all(-1)
    att = att.clone()
    att[all_blocked] = True
    bi, ti = all_blocked.nonzero(as_tuple=True)
    att[bi, ti, ti] = False
    return torch.zeros(att.shape, device=mask.device, dtype=torch.float32).masked_fill(att, float("-inf"))


class TemporalEncoder(nn.Module):
    def __init__(self, dim: int, max_steps: int = 24, heads: int = 4, num_variables: int = 32, age_scale_hours: float = 6.0):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.max_steps = int(max_steps); self.age_scale_hours = float(age_scale_hours); self.heads = int(heads)
        self.value = nn.Linear(1, dim)
        self.age = nn.Sequential(nn.Linear(1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.variable = nn.Embedding(num_variables, dim)
        self.q = nn.Linear(dim, dim); self.k = nn.Linear(dim, dim); self.v = nn.Linear(dim, dim); self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, values: torch.Tensor, mask: torch.Tensor, age_hours: torch.Tensor, variables: torch.Tensor):
        """Returns (tokens [B, S, dim], valid [B, S])."""
        if values.ndim != 3 or mask.shape != values.shape or age_hours.shape != values.shape:
            raise ValueError("values/mask/age_hours must be [B, S, T]")
        B, S, T = values.shape
        if T > self.max_steps:
            raise ValueError(f"sequence length {T} exceeds max_steps {self.max_steps}")
        mask = mask.bool() & torch.isfinite(values) & torch.isfinite(age_hours)
        if S == 0:  # source gap: no tokens at all -> no temporal contribution
            return values.new_zeros((B, 0, self.value.out_features)), mask.new_zeros((B, 0))
        valid_seq = mask.any(-1)  # [B, S]
        safe_values = torch.where(mask, values, torch.zeros_like(values))
        safe_age = torch.where(mask, age_hours, torch.zeros_like(age_hours))
        x = self.value(safe_values.unsqueeze(-1)) + self.age((safe_age / self.age_scale_hours).unsqueeze(-1))
        x = x + self.variable(variables.long().clamp(0, self.variable.num_embeddings - 1))[:, :, None, :]
        x = x.reshape(B * S, T, -1)
        H, dh = self.heads, x.shape[-1] // self.heads
        q = self.q(x).view(B * S, T, H, dh).transpose(1, 2)
        k = self.k(x).view(B * S, T, H, dh).transpose(1, 2)
        v = self.v(x).view(B * S, T, H, dh).transpose(1, 2)
        att = combined_mask(mask.reshape(B * S, T))[:, None, :, :]
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=att).transpose(1, 2).reshape(B * S, T, -1)
        h = self.norm(self.out(h))
        idx = torch.arange(T, device=x.device)
        m = mask.reshape(B * S, T)
        last = torch.where(m, idx[None, :], torch.full_like(idx[None, :], -1, dtype=torch.long)).max(-1).values.clamp_min(0)
        out = h[torch.arange(B * S, device=x.device), last] * m.any(-1, keepdim=True).to(h.dtype)
        return out.reshape(B, S, -1), m.any(-1).reshape(B, S)
