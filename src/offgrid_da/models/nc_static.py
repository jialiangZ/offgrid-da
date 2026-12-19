"""Phase 1A static background-correction networks (experiment ``phase1a_nc_selection``).

Four arms, all of the form ``xc = xb + C(xb, g)`` with ``xb`` the 82-channel background and ``g`` the 8 static fields, both in the
frozen input space (state: ``legacy_state`` normalisation, ``data.full_state_data.CHANNELS`` order; static: per-field standardisation
recorded in the experiment).  The output head of every arm is zero-initialised, so every arm starts as the identity.

====  ==========================================================================================================
T    TinyCNN  — Step 8.5 residual CNN (128×4), input convolution 82 + 8 static → 90 features, output 82.
S    SmallCNN — same implementation, 192×6.
A    ArchesWeather-style — explicit pressure levels (14 column tokens: surface + 13 levels), per-level horizontal shifted-window
     attention and per-column cross-level attention alternating, two-scale encoder / decoder with skip connections, separate
     surface / upper-air heads.  Lightweight rewrite, no pretrained weights.
P    Aurora-style — per-column Perceiver resampler compressing the 13 levels into 3 latents (4 hidden levels with the surface),
     3D shifted-window U-Net, 13 pressure-level queries read the hidden levels back, separate surface head.
====  ==========================================================================================================

Grid conventions shared by all four arms (recorded differences from the historical CNN, which zero-pads all four sides):

* longitude is periodic (the 0/360 seam is a true neighbour) — CNN: circular padding; windowed models: rolled windows;
* latitude is **not** periodic: the 121 rows are zero-padded to the operator's multiple (122 for the 2×2 patch grid → 61 patch
  rows; 66 / 36 patch rows for the 6-row windows at the two scales).  Padded positions are masked as attention keys and cropped
  before the output, so no token ever attends across the pole;
* the 2×2 patch grid is 61 × 120 (122 × 240 cells), output is cropped back to 121 × 240;
* upper-air tokens follow ``dataset_v1.io.split_state`` (upper[p, var]) and the increment is flattened with the inverse of
  ``flatten_state`` (variable-major, level-minor), unit-tested against the numpy reference.

Windowed attention uses ``F.scaled_dot_product_attention`` (exact, not approximate) with Swin-style learned relative position
bias; windows are grouped by padding pattern so the additive mask is a single broadcastable [1, 1, S, S] tensor per group.
"""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

GRID_H, GRID_W = 121, 240
N_SURFACE, N_LEVEL_VARS, N_LEVELS, N_STATIC, N_TOKENS_PER_COLUMN = 4, 6, 13, 8, 14
PATCH = 2
PATCH_H, PATCH_W = (GRID_H + PATCH - 1) // PATCH, GRID_W // PATCH      # 61 × 120 (the 121st row is padded to 122 cells)
PRESSURE = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
_LOGP = torch.log(torch.tensor(PRESSURE, dtype=torch.float32))
LOGP_MEAN, LOGP_STD = float(_LOGP.mean()), float(_LOGP.std(unbiased=False))


def _norm_logp() -> torch.Tensor:
    return ((_LOGP - LOGP_MEAN) / LOGP_STD).reshape(N_LEVELS, 1)


# ---------------------------------------------------------------------------------------------
# boundary-condition helpers
# ---------------------------------------------------------------------------------------------
class PeriodicConv2d(nn.Conv2d):
    """3×3 convolution, periodic in longitude (last spatial dim), zero-padded in latitude."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(in_channels, out_channels, kernel_size=3, stride=1, padding=0)

    def forward(self, x):  # noqa: D102
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1), mode="constant", value=0.)
        return F.conv2d(x, self.weight, self.bias)


def pad_latitude(x: torch.Tensor, rows: int) -> torch.Tensor:
    """Zero-pad cell rows at the south-pole side from 121 to ``rows`` (dim -2)."""
    if rows < x.shape[-2]:
        raise ValueError("rows must be >= current height")
    return F.pad(x, (0, 0, 0, rows - x.shape[-2])) if rows != x.shape[-2] else x


def torch_split_state(state: torch.Tensor):
    """[B, 82, H, W] → surface [B, 4, H, W], upper [B, 13, 6, H, W] (same semantics as dataset_v1.io.split_state)."""
    B = state.shape[0]
    return state[:, :4], state[:, 4:].reshape(B, N_LEVEL_VARS, N_LEVELS, *state.shape[2:]).permute(0, 2, 1, 3, 4)


def torch_flatten_state(surface: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """Inverse of ``torch_split_state`` (variable-major, level-minor), same semantics as dataset_v1.io.flatten_state."""
    B = surface.shape[0]
    return torch.cat([surface, upper.permute(0, 2, 1, 3, 4).reshape(B, N_LEVEL_VARS * N_LEVELS, *surface.shape[2:])], dim=1)


# ---------------------------------------------------------------------------------------------
# shifted-window partition with explicit padding mask
# ---------------------------------------------------------------------------------------------
class WindowPartition:
    """Fixed index map for a (shifted) window partition of a ``D``-dimensional token grid.

    ``sizes`` axis lengths, ``window`` window per axis, ``shift`` shift per axis, ``cyclic`` whether an axis wraps (longitude).
    Non-cyclic axes are zero-padded (``pad_start = shift``, ``pad_end`` to the next multiple) so the windows tile exactly;
    padded positions are invalid (masked as keys, dropped after attention).  Cyclic axes must be divisible by the window and
    are rolled by ``shift``.  Windows are ordered so that windows sharing a padding pattern are contiguous; windows with no
    valid position are dropped.
    """

    def __init__(self, sizes: Sequence[int], window: Sequence[int], shift: Sequence[int], cyclic: Sequence[bool]):
        self.sizes, self.window, self.shift, self.cyclic = tuple(int(s) for s in sizes), tuple(int(w) for w in window), tuple(int(s) for s in shift), tuple(bool(c) for c in cyclic)
        D = len(self.sizes)
        if not (len(self.window) == len(self.shift) == len(self.cyclic) == D):
            raise ValueError("sizes / window / shift / cyclic must have the same length")
        self.pad_start, self.pad_end, self.padded = [], [], []
        for n, w, s, c in zip(self.sizes, self.window, self.shift, self.cyclic):
            if w < 1 or not (0 <= s < w):
                raise ValueError("need window >= 1 and 0 <= shift < window")
            if c:
                if n % w:
                    raise ValueError("cyclic axis length must be divisible by its window")
                self.pad_start.append(0); self.pad_end.append(0); self.padded.append(n)
            else:
                ps, pe = s, (-(n + s)) % w
                self.pad_start.append(ps); self.pad_end.append(pe); self.padded.append(n + ps + pe)
                if self.padded[-1] % w:
                    raise ValueError("internal error: padded axis not divisible by window")
        self.D, self.S = D, int(np.prod(self.window))
        self.n_win_axes = [p // w for p, w in zip(self.padded, self.window)]
        self.n_pad = int(np.prod(self.padded))
        idx_list, valid_list = [], []
        for jw in itertools.product(*[range(n) for n in self.n_win_axes]):
            ranges = [range(j * w, (j + 1) * w) for j, w in zip(jw, self.window)]
            pos = list(itertools.product(*ranges))
            valid = [all(c or (ps <= p < ps + n) for p, n, ps, c in zip(po, self.sizes, self.pad_start, self.cyclic)) for po in pos]
            if not any(valid):
                continue
            idx_list.append([int(np.ravel_multi_index(po, self.padded)) for po in pos])
            valid_list.append(valid)
        groups_by_sig: dict[tuple[bool, ...], list[int]] = {}
        for k, v in enumerate(valid_list):
            groups_by_sig.setdefault(tuple(v), []).append(k)
        order = sorted(groups_by_sig, key=lambda sig: (sum(sig) != len(sig), sig))      # fully-valid windows first
        perm = [k for sig in order for k in groups_by_sig[sig]]
        idx = torch.tensor([idx_list[k] for k in perm], dtype=torch.long)               # [n_win, S]
        valid = torch.tensor([valid_list[k] for k in perm], dtype=torch.bool)            # [n_win, S]
        self.groups: list[tuple[int, int, torch.Tensor | None]] = []
        for sig in order:
            start = sum(len(groups_by_sig[s2]) for s2 in order[:order.index(sig)])
            n_g = len(groups_by_sig[sig])
            if sum(sig) == len(sig):
                self.groups.append((start, n_g, None))
            else:
                m = torch.zeros(self.S, self.S, dtype=torch.float32)
                m[:, ~torch.tensor(sig, dtype=torch.bool)] = float("-inf")               # padded keys never attended
                self.groups.append((start, n_g, m))
        self.register = {"idx": idx, "valid": valid}
        self.n_win = int(idx.shape[0])

    def describe(self) -> dict:
        return {"sizes": self.sizes, "window": self.window, "shift": self.shift, "cyclic": self.cyclic, "pad_start": self.pad_start, "pad_end": self.pad_end,
                "padded": self.padded, "n_windows": self.n_win, "S": self.S, "n_valid_positions": int(self.register["valid"].sum()),
                "groups": [{"n_windows": n, "fully_valid": m is None} for _, n, m in self.groups]}

    def partition(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """[B, *sizes, d] → [B, n_win, S, d] (padded / rolled frame)."""
        B = x.shape[0]
        for a, (s, c) in enumerate(zip(self.shift, self.cyclic)):
            if c and s:
                x = torch.roll(x, shifts=-s, dims=a + 1)
        if any(self.pad_start) or any(self.pad_end):
            spec: list[int] = [0, 0]                                              # the trailing feature axis is never padded
            for a in reversed(range(self.D)):
                spec += [self.pad_start[a], self.pad_end[a]]
            x = F.pad(x, spec)
        return x.reshape(B, self.n_pad, -1).index_select(1, idx.reshape(-1)).reshape(B, self.n_win, self.S, -1)

    def unpartition(self, w: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """[B, n_win, S, d] → [B, *sizes, d] (inverse of ``partition``)."""
        B, d = w.shape[0], w.shape[-1]
        flat = w.new_zeros(B, self.n_pad, d)
        flat.index_copy_(1, idx.reshape(-1), w.reshape(B, -1, d))
        x = flat.reshape(B, *self.padded, d)
        slices = [slice(ps, ps + n) for ps, n in zip(self.pad_start, self.sizes)]
        x = x[(slice(None), *slices)]
        for a, (s, c) in enumerate(zip(self.shift, self.cyclic)):
            if c and s:
                x = torch.roll(x, shifts=s, dims=a + 1)
        return x


def relative_position_index(window: Sequence[int]) -> torch.Tensor:
    """[S, S] index into a table of shape prod(2w−1) (Swin convention)."""
    coords = torch.tensor(list(itertools.product(*[range(w) for w in window])))
    rel = coords[:, None, :] - coords[None, :, :]
    table_size = [2 * w - 1 for w in window]
    idx = torch.zeros(rel.shape[0], rel.shape[1], dtype=torch.long)
    for a, (w, t) in enumerate(zip(window, table_size)):
        idx = idx * t + (rel[..., a] + w - 1)
    return idx


# ---------------------------------------------------------------------------------------------
# transformer components
# ---------------------------------------------------------------------------------------------
def _init_linear(module: nn.Module, std: float = 0.02) -> None:
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.Conv2d, nn.Conv1d)):
        nn.init.trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, std=std)


class MLP(nn.Module):
    def __init__(self, d: int, ratio: int):
        super().__init__()
        self.fc1 = nn.Linear(d, ratio * d); self.act = nn.GELU(); self.fc2 = nn.Linear(ratio * d, d)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LayerNorm(nn.Module):
    """LayerNorm over the last dimension for [..., d] tokens (channels-last, no permute)."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(x)


class WindowedAttention(nn.Module):
    """Multi-head self-attention inside shifted windows of a D-dimensional token grid with learned relative position bias.

    ``forward(x)`` takes ``x`` of shape [B, *sizes, d] and returns the same shape (residual added by the caller)."""

    def __init__(self, d: int, heads: int, sizes: Sequence[int], window: Sequence[int], shift: Sequence[int], cyclic: Sequence[bool], rel_bias: bool = True):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d, self.heads, self.dh = d, heads, d // heads
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.P = WindowPartition(sizes, window, shift, cyclic)
        self.register_buffer("idx", self.P.register["idx"], persistent=False)
        self.register_buffer("valid", self.P.register["valid"], persistent=False)
        self.register_buffer("group_starts", torch.tensor([s for s, _, _ in self.P.groups]), persistent=False)
        self.register_buffer("group_sizes", torch.tensor([n for _, n, _ in self.P.groups]), persistent=False)
        for g, (_, _, m) in enumerate(self.P.groups):
            if m is not None:
                self.register_buffer(f"group_mask_{g}", m[None], persistent=False)
        self.rel_bias = rel_bias
        if rel_bias:
            self.table_size = int(np.prod([2 * w - 1 for w in window]))
            self.bias_table = nn.Parameter(torch.zeros(self.table_size, heads))
            nn.init.trunc_normal_(self.bias_table, std=0.02)
            self.register_buffer("rel_index", relative_position_index(window), persistent=False)   # [S, S]
        self.group_mask_names = [None if m is None else f"group_mask_{g}" for g, (_, _, m) in enumerate(self.P.groups)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        w = self.P.partition(x, self.idx)                                  # [B, n_win, S, d]
        n_win, S = w.shape[1], w.shape[2]
        qkv = self.qkv(w).view(B, n_win, S, 3, self.heads, self.dh).permute(3, 0, 1, 4, 2, 5)
        qkv = qkv.reshape(3, B * n_win, self.heads, S, self.dh)           # 4-D so the fused exact kernels are eligible
        q, k, v = qkv[0], qkv[1], qkv[2]                                   # [B*n_win, h, S, dh]
        bias = None
        if self.rel_bias:
            bias = self.bias_table[self.rel_index].permute(2, 0, 1)[None]           # [1, h, S, S]
        outs = []
        for (start, n_g, _), name in zip(self.P.groups, self.group_mask_names):
            if n_g == 0:
                continue
            mask = None if name is None else getattr(self, name)           # registered buffer: follows .to(device)
            am = bias if mask is None else (mask if bias is None else bias + mask)
            s0, s1 = start * B, (start + n_g) * B
            outs.append(F.scaled_dot_product_attention(q[s0:s1], k[s0:s1], v[s0:s1], attn_mask=am))
        o = torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]
        o = o.reshape(B, n_win, self.heads, S, self.dh).permute(0, 1, 3, 2, 4).reshape(B, n_win, S, self.d)
        return self.P.unpartition(self.proj(o), self.idx)

    def extra_repr(self) -> str:
        return f"d={self.d}, heads={self.heads}, sizes={self.P.sizes}, window={self.P.window}, shift={self.P.shift}, cyclic={self.P.cyclic}"


class WindowedBlock(nn.Module):
    """Pre-norm block: x + attn(LN(x)); x + mlp(LN(x)) on a windowed token grid."""

    def __init__(self, d: int, heads: int, sizes, window, shift, cyclic, mlp_ratio: int = 4, rel_bias: bool = True):
        super().__init__()
        self.norm1 = LayerNorm(d); self.attn = WindowedAttention(d, heads, sizes, window, shift, cyclic, rel_bias=rel_bias)
        self.norm2 = LayerNorm(d); self.mlp = MLP(d, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class SetAttention(nn.Module):
    """Multi-head attention over a set axis of size L for every position (shared weights): x [B, N, L, d] → same."""

    def __init__(self, d: int, heads: int, L: int, learned_bias: bool = True):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d, self.heads, self.dh, self.L = d, heads, d // heads, L
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        if learned_bias:
            self.bias = nn.Parameter(torch.zeros(heads, L, L))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, _ = x.shape
        qkv = self.qkv(x).view(B, N, L, 3, self.heads, self.dh).permute(3, 0, 1, 4, 2, 5).reshape(3, B * N, self.heads, L, self.dh)
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=None if self.bias is None else self.bias[None])
        return self.proj(o.reshape(B, N, self.heads, L, self.dh).permute(0, 1, 3, 2, 4).reshape(B, N, L, self.d))


class SetBlock(nn.Module):
    """Pre-norm set-attention block on x [B, N, L, d] (residual inside)."""

    def __init__(self, d: int, heads: int, L: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = LayerNorm(d); self.attn = SetAttention(d, heads, L)
        self.norm2 = LayerNorm(d); self.mlp = MLP(d, mlp_ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CrossAttention(nn.Module):
    """Queries attend over keys/values with shared weights: q [B, N, Lq, d], kv [B, N, Lk, d] → [B, N, Lq, d]."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d, self.heads, self.dh = d, heads, d // heads
        self.q = nn.Linear(d, d); self.kv = nn.Linear(d, 2 * d); self.proj = nn.Linear(d, d)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, N, Lq, _ = q_in.shape
        Lk = kv_in.shape[2]
        q = self.q(q_in).view(B, N, Lq, self.heads, self.dh).permute(0, 1, 3, 2, 4).reshape(B * N, self.heads, Lq, self.dh)
        kv = self.kv(kv_in).view(B, N, Lk, 2, self.heads, self.dh).permute(3, 0, 1, 4, 2, 5).reshape(2, B * N, self.heads, Lk, self.dh)
        o = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.proj(o.reshape(B, N, self.heads, Lq, self.dh).permute(0, 1, 3, 2, 4).reshape(B, N, Lq, self.d))


class CrossBlock(nn.Module):
    """Pre-norm cross-attention + MLP with residual on the queries."""

    def __init__(self, d: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm_q = LayerNorm(d); self.norm_kv = LayerNorm(d); self.attn = CrossAttention(d, heads)
        self.norm2 = LayerNorm(d); self.mlp = MLP(d, mlp_ratio)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        q = q_in + self.attn(self.norm_q(q_in), self.norm_kv(kv_in))
        return q + self.mlp(self.norm2(q))


# ---------------------------------------------------------------------------------------------
# patch embedding / scale change (shared by A and P)
# ---------------------------------------------------------------------------------------------
class LevelPatchEmbed(nn.Module):
    """Per horizontal 2×2 patch: a surface token from the 4 surface variables + 8 static fields (own map), 13 upper-air tokens
    from one map shared across levels (input = the 6 level variables, ``split_state`` order), plus a learned level embedding
    (index 0 = independent surface marker) and a log-p projection for the 13 pressure levels."""

    def __init__(self, d: int, grid: tuple[int, int] = (GRID_H, GRID_W)):
        super().__init__()
        self.d = d
        self.grid = (int(grid[0]), int(grid[1]))
        self.ph, self.pw = -(-self.grid[0] // PATCH), self.grid[1] // PATCH
        self.surface = nn.Conv2d(N_SURFACE + N_STATIC, d, PATCH, stride=PATCH)
        self.upper = nn.Conv2d(N_LEVEL_VARS, d, PATCH, stride=PATCH)
        self.level = nn.Embedding(N_TOKENS_PER_COLUMN, d)
        self.logp = nn.Linear(1, d)
        self.register_buffer("logp_norm", _norm_logp(), persistent=False)       # [13, 1]
        self.register_buffer("level_index", torch.arange(N_TOKENS_PER_COLUMN), persistent=False)

    def forward(self, xb: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """xb [B, 82, H, W], g [B, 8, H, W] → [B, 14, ceil(H/2), W/2, d] (default grid 121×240 → 61×120)."""
        B = xb.shape[0]
        H, W, ph, pw = self.grid[0], self.grid[1], self.ph, self.pw
        surf_in = pad_latitude(torch.cat([xb[:, :N_SURFACE], g], dim=1), ph * PATCH)
        upper_in = xb[:, N_SURFACE:].reshape(B, N_LEVEL_VARS, N_LEVELS, H, W).permute(0, 2, 1, 3, 4).reshape(B * N_LEVELS, N_LEVEL_VARS, H, W)
        upper_in = pad_latitude(upper_in, ph * PATCH)
        surf = self.surface(surf_in).permute(0, 2, 3, 1)                                    # [B, ph, pw, d]
        up = self.upper(upper_in).reshape(B, N_LEVELS, self.d, ph, pw).permute(0, 1, 3, 4, 2)   # [B, 13, ph, pw, d]
        emb = self.level(self.level_index)                                                    # [14, d]
        logp_emb = torch.cat([torch.zeros(1, self.d, dtype=xb.dtype, device=xb.device), self.logp(self.logp_norm)], dim=0)   # [14, d]
        return torch.cat([surf[:, None], up], dim=1) + (emb + logp_emb)[None, :, None, None, :]


class PatchMerge(nn.Module):
    """Horizontal 2× downsample per level: 2×2 neighbouring patches → concat → LN → Linear(4d → d_out). x [B, L, H, W, d]."""

    def __init__(self, d: int, d_out: int):
        super().__init__()
        self.d, self.d_out = d, d_out
        self.norm = LayerNorm(4 * d); self.red = nn.Linear(4 * d, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, H, W, d = x.shape
        if H % 2:
            x = F.pad(x, (0, 0, 0, 0, 0, 1))                                                  # zero-pad one patch row at the south
            H += 1
        x = x.reshape(B, L, H // 2, 2, W // 2, 2, d).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, L, H // 2, W // 2, 4 * d)
        return self.red(self.norm(x))


class PatchExpand(nn.Module):
    """Inverse of PatchMerge (patch expanding): Linear(d_in → 4 d_out) → [B, L, 2H, 2W, d_out]; rows are cropped by the caller."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.d_out = d_out
        self.exp = nn.Linear(d_in, 4 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, H, W, _ = x.shape
        x = self.exp(x).reshape(B, L, H, W, 2, 2, self.d_out).permute(0, 1, 2, 4, 3, 5, 6).reshape(B, L, 2 * H, 2 * W, self.d_out)
        return x


class SkipFuse(nn.Module):
    """Concatenate upsampled decoder features with the encoder skip (both d) → LN → Linear(2d → d)."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = LayerNorm(2 * d); self.red = nn.Linear(2 * d, d)

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.red(self.norm(torch.cat([dec, skip], dim=-1)))


class OutputHeads(nn.Module):
    """Separate zero-initialised heads for the surface token and the 13 upper-air tokens: [B, L, 61, 120, d] → increment [B, 82, 121, 240]
    in ``CHANNELS`` order (surface 4, then variable-major / level-minor upper air)."""

    def __init__(self, d: int, grid: tuple[int, int] = (GRID_H, GRID_W)):
        super().__init__()
        self.grid = (int(grid[0]), int(grid[1]))
        self.ph, self.pw = -(-self.grid[0] // PATCH), self.grid[1] // PATCH
        self.surface = nn.Linear(d, N_SURFACE * PATCH * PATCH)
        self.upper = nn.Linear(d, N_LEVEL_VARS * PATCH * PATCH)
        nn.init.zeros_(self.surface.weight); nn.init.zeros_(self.surface.bias)
        nn.init.zeros_(self.upper.weight); nn.init.zeros_(self.upper.bias)

    def forward(self, surface_tok: torch.Tensor, upper_tok: torch.Tensor) -> torch.Tensor:
        """surface_tok [B, ph, pw, d], upper_tok [B, 13, ph, pw, d] → increment [B, 82, H, W] (rows cropped back to H)."""
        B, H, W, ph, pw = surface_tok.shape[0], self.grid[0], self.grid[1], self.ph, self.pw
        s = self.surface(surface_tok).reshape(B, ph, pw, N_SURFACE, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(B, N_SURFACE, ph * PATCH, pw * PATCH)
        u = self.upper(upper_tok).reshape(B, N_LEVELS, ph, pw, N_LEVEL_VARS, PATCH, PATCH).permute(0, 1, 4, 2, 5, 3, 6)
        u = u.reshape(B, N_LEVELS, N_LEVEL_VARS, ph * PATCH, pw * PATCH)          # level-major [B, 13, 6, H', W']
        return torch_flatten_state(s[:, :, :H], u[:, :, :, :H])                    # → flat 78: for each variable its 13 levels (CHANNELS order)


def _run_blocks(blocks: nn.ModuleList, x: torch.Tensor, checkpoint: bool) -> torch.Tensor:
    if not checkpoint:
        for b in blocks:
            x = b(x)
        return x
    from torch.utils.checkpoint import checkpoint as _ckpt
    for b in blocks:
        x = _ckpt(b, x, use_reentrant=False)
    return x


# ---------------------------------------------------------------------------------------------
# arm A — ArchesWeather-style
# ---------------------------------------------------------------------------------------------
class ArchesPair(nn.Module):
    """One 'pair' per scale: [horizontal shifted-window attention per level + MLP] → [full-column attention + MLP].
    x [B, 14, H, W, d]: horizontal attention is applied to each of the 14 levels separately with shared weights (the level axis is
    folded into the batch); column attention is applied to each of the H×W columns over the 14 tokens with shared weights."""

    def __init__(self, d: int, heads: int, H: int, W: int, window, shift, mlp_ratio: int = 4):
        super().__init__()
        self.H, self.W = H, W
        self.horizontal = WindowedBlock(d, heads, (H, W), window, shift, cyclic=(False, True), mlp_ratio=mlp_ratio)
        self.column = SetBlock(d, heads, N_TOKENS_PER_COLUMN, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, H, W, d = x.shape
        x = self.horizontal(x.reshape(B * L, H, W, d)).reshape(B, L, H, W, d)
        x = x.permute(0, 2, 3, 1, 4).reshape(B, H * W, L, d)
        x = self.column(x)
        return x.reshape(B, H, W, L, d).permute(0, 3, 1, 2, 4)


class ArchesStyleNC(nn.Module):
    """Arm A.  Two scales (fine ``d`` on the 61×120 patch grid, coarse ``2d`` on 31×60), ``n_enc`` / ``n_coarse`` / ``n_dec`` pairs,
    alternating window shift between consecutive pairs at each scale, skip connection from the fine encoder to the fine decoder,
    separate surface / upper-air heads."""

    def __init__(self, d: int = 96, heads: int = 4, n_enc: int = 3, n_coarse: int = 3, n_dec: int = 3, mlp_ratio: int = 4,
                 window_fine=(6, 8), window_coarse=(6, 10), checkpoint: bool = False, grid: tuple[int, int] = (GRID_H, GRID_W)):
        super().__init__()
        self.d, self.d_coarse, self.checkpoint = d, 2 * d, bool(checkpoint)
        self.config = {"d": d, "heads": heads, "n_enc": n_enc, "n_coarse": n_coarse, "n_dec": n_dec, "mlp_ratio": mlp_ratio,
                       "window_fine": tuple(window_fine), "window_coarse": tuple(window_coarse), "heads_coarse": 2 * heads, "grid": tuple(grid)}
        ph, pw = -(-grid[0] // PATCH), grid[1] // PATCH
        self.ph, self.pw = ph, pw
        self.embed = LevelPatchEmbed(d, grid)
        sf, sc = tuple(window_fine), tuple(window_coarse)
        self.enc = nn.ModuleList([ArchesPair(d, heads, ph, pw, sf, (0, 0) if i % 2 == 0 else (sf[0] // 2, sf[1] // 2), mlp_ratio) for i in range(n_enc)])
        self.down = PatchMerge(d, self.d_coarse)
        self.coarse = nn.ModuleList([ArchesPair(self.d_coarse, 2 * heads, (ph + 1) // 2, pw // 2, sc, (0, 0) if i % 2 == 0 else (sc[0] // 2, sc[1] // 2), mlp_ratio) for i in range(n_coarse)])
        self.up = PatchExpand(self.d_coarse, d)
        self.fuse = SkipFuse(d)
        self.dec = nn.ModuleList([ArchesPair(d, heads, ph, pw, sf, (0, 0) if i % 2 == 0 else (sf[0] // 2, sf[1] // 2), mlp_ratio) for i in range(n_dec)])
        self.heads_out = OutputHeads(d, grid)
        self.apply(_init_linear)
        self.heads_out.apply(lambda m: _init_linear(m, std=1e-6))                           # then zero the heads explicitly
        nn.init.zeros_(self.heads_out.surface.weight); nn.init.zeros_(self.heads_out.surface.bias)
        nn.init.zeros_(self.heads_out.upper.weight); nn.init.zeros_(self.heads_out.upper.bias)

    def forward(self, xb: torch.Tensor, g: torch.Tensor) -> dict:
        x = self.embed(xb, g)                                                   # [B, 14, ph, pw, d]
        x = _run_blocks(self.enc, x, self.checkpoint)
        skip = x
        x = self.down(x)                                                        # [B, 14, ph/2, pw/2, 2d]
        x = _run_blocks(self.coarse, x, self.checkpoint)
        x = self.up(x)[:, :, :self.ph]                                          # [B, 14, ph, pw, d]
        x = self.fuse(x, skip)
        x = _run_blocks(self.dec, x, self.checkpoint)
        inc = self.heads_out(x[:, 0], x[:, 1:])                                  # [B, 82, 121, 240]
        return {"analysis": xb + inc, "increment": inc, "features": x}


# ---------------------------------------------------------------------------------------------
# arm P — Aurora-style
# ---------------------------------------------------------------------------------------------
class PerceiverResampler(nn.Module):
    """Per-column resampler: ``n_latent`` learnable queries cross-attend over the 13 upper-air tokens of the same column
    (shared weights across columns).  upper [B, 13, H, W, d] → latents [B, n_latent, H, W, d]."""

    def __init__(self, d: int, heads: int, n_latent: int = 3, mlp_ratio: int = 4):
        super().__init__()
        self.n_latent = n_latent
        self.queries = nn.Parameter(torch.randn(n_latent, d) * 0.02)
        self.block = CrossBlock(d, heads, mlp_ratio)

    def forward(self, upper: torch.Tensor) -> torch.Tensor:
        B, L, H, W, d = upper.shape
        kv = upper.permute(0, 2, 3, 1, 4).reshape(B, H * W, L, d)
        q = self.queries[None, None].expand(B, H * W, -1, -1)
        return self.block(q, kv).reshape(B, H, W, self.n_latent, d).permute(0, 3, 1, 2, 4)


class LevelReadout(nn.Module):
    """13 pressure-level queries (learned embedding + log-p coordinate) cross-attend over the hidden levels of each column
    and are mapped back to the 13 upper-air tokens.  hidden [B, Lh, H, W, d] → [B, 13, H, W, d]."""

    def __init__(self, d: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.level = nn.Embedding(N_LEVELS, d)
        self.logp = nn.Linear(1, d)
        self.register_buffer("logp_norm", _norm_logp(), persistent=False)
        self.register_buffer("level_index", torch.arange(N_LEVELS), persistent=False)
        self.block = CrossBlock(d, heads, mlp_ratio)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        B, Lh, H, W, d = hidden.shape
        q = (self.level(self.level_index) + self.logp(self.logp_norm))[None, None].expand(B, H * W, -1, -1)
        kv = hidden.permute(0, 2, 3, 1, 4).reshape(B, H * W, Lh, d)
        return self.block(q, kv).reshape(B, H, W, N_LEVELS, d).permute(0, 3, 1, 2, 4)


class Swin3DBlock(WindowedBlock):
    """3D shifted-window block on x [B, Lh, H, W, d]: the level axis is never cyclic (padded / masked), longitude is cyclic."""


class AuroraStyleNC(nn.Module):
    """Arm P.  Patch embedding as arm A → per-column Perceiver resampler (13 → 3 latents) → hidden levels = [surface, 3 latents]
    (4) → two-scale 3D shifted-window U-Net (fine ``d`` on 61×120, coarse ``2d`` on 31×60) with skip → 13 level queries read the
    hidden levels back → separate surface / upper-air heads."""

    def __init__(self, d: int = 128, heads: int = 4, n_enc: int = 3, n_coarse: int = 3, n_dec: int = 3, mlp_ratio: int = 4, n_latent: int = 3,
                 window_fine=(2, 6, 8), window_coarse=(2, 6, 10), checkpoint: bool = False, grid: tuple[int, int] = (GRID_H, GRID_W)):
        super().__init__()
        self.d, self.d_coarse, self.checkpoint, self.n_latent = d, 2 * d, bool(checkpoint), n_latent
        self.config = {"d": d, "heads": heads, "n_enc": n_enc, "n_coarse": n_coarse, "n_dec": n_dec, "mlp_ratio": mlp_ratio, "n_latent": n_latent,
                       "window_fine": tuple(window_fine), "window_coarse": tuple(window_coarse), "heads_coarse": 2 * heads, "grid": tuple(grid)}
        Lh = 1 + n_latent
        self.Lh = Lh
        ph, pw = -(-grid[0] // PATCH), grid[1] // PATCH
        self.ph, self.pw = ph, pw
        self.embed = LevelPatchEmbed(d, grid)
        self.resampler = PerceiverResampler(d, heads, n_latent, mlp_ratio)
        self.hidden_level = nn.Embedding(Lh, d)
        self.register_buffer("hidden_index", torch.arange(Lh), persistent=False)
        wf, wc = tuple(window_fine), tuple(window_coarse)
        self.enc = nn.ModuleList([Swin3DBlock(d, heads, (Lh, ph, pw), wf, (0, 0, 0) if i % 2 == 0 else (1, wf[1] // 2, wf[2] // 2), cyclic=(False, False, True), mlp_ratio=mlp_ratio) for i in range(n_enc)])
        self.down = PatchMerge(d, self.d_coarse)
        self.coarse = nn.ModuleList([Swin3DBlock(self.d_coarse, 2 * heads, (Lh, (ph + 1) // 2, pw // 2), wc, (0, 0, 0) if i % 2 == 0 else (1, wc[1] // 2, wc[2] // 2), cyclic=(False, False, True), mlp_ratio=mlp_ratio) for i in range(n_coarse)])
        self.up = PatchExpand(self.d_coarse, d)
        self.fuse = SkipFuse(d)
        self.dec = nn.ModuleList([Swin3DBlock(d, heads, (Lh, ph, pw), wf, (0, 0, 0) if i % 2 == 0 else (1, wf[1] // 2, wf[2] // 2), cyclic=(False, False, True), mlp_ratio=mlp_ratio) for i in range(n_dec)])
        self.readout = LevelReadout(d, heads, mlp_ratio)
        self.heads_out = OutputHeads(d, grid)
        self.apply(_init_linear)
        nn.init.zeros_(self.heads_out.surface.weight); nn.init.zeros_(self.heads_out.surface.bias)
        nn.init.zeros_(self.heads_out.upper.weight); nn.init.zeros_(self.heads_out.upper.bias)

    def forward(self, xb: torch.Tensor, g: torch.Tensor) -> dict:
        x = self.embed(xb, g)                                                   # [B, 14, ph, pw, d]
        lat = self.resampler(x[:, 1:])                                          # [B, n_latent, ph, pw, d]
        h = torch.cat([x[:, :1], lat], dim=1) + self.hidden_level(self.hidden_index)[None, :, None, None, :]   # [B, 4, ph, pw, d]
        h = _run_blocks(self.enc, h, self.checkpoint)
        skip = h
        h = self.down(h)                                                        # [B, 4, 31, 60, 2d]
        h = _run_blocks(self.coarse, h, self.checkpoint)
        h = self.up(h)[:, :, :self.ph]
        h = self.fuse(h, skip)
        h = _run_blocks(self.dec, h, self.checkpoint)
        upper = self.readout(h[:, 1:])                                          # [B, 13, ph, pw, d]
        surf = h[:, 0]
        inc = self.heads_out(surf, upper)
        return {"analysis": xb + inc, "increment": inc, "features": h}


# ---------------------------------------------------------------------------------------------
# arms T / S — residual CNN with static input
# ---------------------------------------------------------------------------------------------
class StaticCNN(nn.Module):
    """Step 8.5 residual CNN (``dim`` × ``depth``) with the 8 static fields concatenated to the 82 input channels (input conv
    82 + 8 → 90 features).  Longitude-periodic 3×3 convolutions (see module docstring); zero-initialised 1×1 output head."""

    def __init__(self, dim: int = 128, depth: int = 4):
        super().__init__()
        self.config = {"dim": dim, "depth": depth}
        self.input = PeriodicConv2d(82 + N_STATIC, dim)
        self.blocks = nn.ModuleList([nn.Sequential(PeriodicConv2d(dim, dim), nn.GELU(), PeriodicConv2d(dim, dim)) for _ in range(depth)])
        self.output = nn.Conv2d(dim, 82, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, xb: torch.Tensor, g: torch.Tensor) -> dict:
        x = self.input(torch.cat([xb, g], dim=1))
        for block in self.blocks:
            x = x + block(x)
        inc = self.output(x)
        return {"analysis": xb + inc, "increment": inc, "features": x}


class LegacyCNN(nn.Module):
    """Historical Step 8.5 / da_12 ``BackgroundCorrection`` layout (82 input channels, zero padding on all four sides) — used only
    to evaluate the frozen Tiny NC30 anchor through the Phase 1A data adapter.  Not one of the four arms."""

    def __init__(self, dim: int = 128, depth: int = 4):
        super().__init__()
        self.input = nn.Conv2d(82, dim, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 3, padding=1)) for _ in range(depth)])
        self.output = nn.Conv2d(dim, 82, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, xb: torch.Tensor, g=None) -> dict:
        x = self.input(xb)
        for block in self.blocks:
            x = x + block(x)
        inc = self.output(x)
        return {"analysis": xb + inc, "increment": inc, "features": x}


# ---------------------------------------------------------------------------------------------
ARM_BUILDERS = {
    "T": lambda **kw: StaticCNN(128, 4),
    "S": lambda **kw: StaticCNN(192, 6),
    "A": ArchesStyleNC,
    "P": AuroraStyleNC,
}


def make_arm(arm: str, seed: int, **overrides):
    """Build an arm with ``torch.manual_seed(seed)`` immediately before construction (so the sample order / init of the same
    (arm, seed) pair is reproducible)."""
    if arm not in ARM_BUILDERS:
        raise ValueError(f"unknown arm {arm!r}")
    torch.manual_seed(int(seed))
    return ARM_BUILDERS[arm](**overrides)


def parameter_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parameter_report(model: nn.Module) -> dict:
    modules = {n: int(sum(p.numel() for p in m.parameters())) for n, m in model.named_children()}
    total = parameter_count(model)
    return {"total": total, "by_module": modules, "by_module_sum": int(sum(modules.values()))}
