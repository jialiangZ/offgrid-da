"""R1b · B2 — the one model of this round: a query-aligned sparse observation-increment branch U on the frozen A0 base (plan §3).

    xa = xc + U(F, O, M),   xc = xb + C_{θ0}(xb, g)

``F`` are the detached decoder features of the frozen A0 ([B, 14, 61, 120, 96]; token 0 surface, 1..13 pressure), ``xc`` the frozen
normalised analysis.  Every horizontal 2×2 patch is one query (centre of its real cells); for each source the K nearest compliant
tokens within 1,000 km are retrieved from the tokens' POSITIONS ONLY (index / mask never depend on values); each source has its own
encoder and its own 4-head local cross-attention with a learned per-head additive bias on r / 1000 km (zero-initialised); the three
local contexts are fused with the frozen features per token and written by zero-initialised patch heads in exactly the ``OutputHeads``
layout.  A patch without any neighbour writes delta = 0 and returns the NC output bitwise; a cycle with no observation at all returns
the NC output bitwise (normalised / physical / increment).

REAL / META: same architecture, parameters, initial values, tokens and neighbour indices; META carries every non-measurement field
(positions, variables, slots, age, latency, validity masks, platform class, pressure / terrain flags and the common background
equivalent H(xc)) and has every MEASUREMENT numeric (y, d, slot history values) set to zero in the normalised domain before the
encoder.  Nothing else differs.  Td has no operator → its numeric dims are zero in BOTH arms (metadata only).

Fixed physical / geometric scales (never fitted): age / 6 h, latency / 60 min, elevation and orography / 1000 m, log-p over the
frozen 13 levels, unit-vector positions, land fraction.  The observation statistics (mean / std of y and d per source × variable,
288 fixed 2018–2020 cycles) and the decade state scale are the only normalisations.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import common as X
from ...models.nc_static import N_TOKENS_PER_COLUMN, N_LEVEL_VARS, N_SURFACE, PATCH, PRESSURE, LOGP_MEAN, LOGP_STD, _norm_logp, torch_flatten_state

EARTH_RADIUS_KM = 6371.0
GRID_LAT = np.linspace(90, -90, 121); GRID_LON = np.arange(240) * 1.5
SURF_CH = {"T2M": 2, "U10": 0, "V10": 1, "MSLP": 3}                                                   # decade channel order 10u 10v 2t msl
LEVEL_VAR_IDX = {"z": 0, "u": 1, "v": 2, "t": 3, "q": 4, "w": 5}
LEVEL_CH = {v: [N_SURFACE + LEVEL_VAR_IDX[v] * 13 + k for k in range(13)] for v in LEVEL_VAR_IDX}
METAR_VARS = ("T2M", "U10", "V10", "Td", "MSLP"); ACARS_VARS = ("T", "U", "V"); DRIFTER_VARS = ("T2M", "MSLP")
CFG = X.R1B["model"]; K_OF = CFG["K"]; RADIUS_KM = CFG["radius_km"]; D = CFG["d"]; HEADS = CFG["heads"]; MLP_H = CFG["mlp_hidden"]
SURFACE_CLAMP_HPA = CFG["surface_clamp_hpa"]; METAR_SLOTS = CFG["metar_slots"]; Q_CHUNK = CFG["knn_query_chunk"]
TIE_EPS = 1e-12
ATT_CHUNK = 1024                                                                                       # query chunk of the local attention: transient [h, c, N] scores, never a resident [Q, N] matrix                                                                                          # sub-millimetre near-ties resolve toward the lower token index
PH, PW = 61, 120; Q = PH * PW


# ---------------------------------------------------------------------------------------------- geometry
def unit_vectors(lat_deg, lon_deg) -> torch.Tensor:
    la = torch.as_tensor(np.deg2rad(np.asarray(lat_deg, np.float64))); lo = torch.as_tensor(np.deg2rad(np.asarray(lon_deg, np.float64)))
    return torch.stack([torch.cos(la) * torch.cos(lo), torch.cos(la) * torch.sin(lo), torch.sin(la)], dim=-1)   # float64 [N, 3]


def patch_centres() -> tuple[np.ndarray, np.ndarray]:
    """Lat / lon of the real-cell centre of every 2×2 patch (rows 0..60 × columns 0..119); the last row has one real cell (lat −90)."""
    lat = np.array([89.25 - 3.0 * i if i < PH - 1 else -90.0 for i in range(PH)]); lon = 3.0 * np.arange(PW) + 0.75
    return np.repeat(lat[:, None], PW, 1), np.repeat(lon[None, :], PH, 0)


def great_circle_km(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Great-circle distance (km) between unit vectors [..., 3] (float64 arithmetic)."""
    return EARTH_RADIUS_KM * torch.arccos((u.double() * v.double()).sum(-1).clamp(-1.0, 1.0))


def knn_chunked(q_unit: torch.Tensor, t_unit: torch.Tensor, k: int, radius_km: float = RADIUS_KM, chunk: int = Q_CHUNK) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """K nearest tokens per query within ``radius_km`` from positions only.  Queries are processed in chunks of ≤ ``chunk`` (the dense
    [queries, tokens] matrix is never resident); exact great-circle dot products in float64; stable tie-break toward the lower token
    index.  Returns idx [Q, k] (0 where invalid), dist_km [Q, k] (inf where invalid), valid [Q, k]."""
    nq = q_unit.shape[0]; N = t_unit.shape[0]
    if N == 0 or k == 0:
        return (torch.zeros(nq, 0, dtype=torch.long, device=q_unit.device), torch.full((nq, 0), float("inf"), device=q_unit.device), torch.zeros(nq, 0, dtype=torch.bool, device=q_unit.device))
    kk = min(k, N); ar = torch.arange(N, device=q_unit.device, dtype=torch.float64); idx_all, dist_all = [], []
    for s in range(0, nq, chunk):
        q = q_unit[s:s + chunk]
        dot = (q[:, None, :] * t_unit[None, :, :]).sum(-1)                                            # [c, N]
        top = torch.topk(dot - ar[None, :] * TIE_EPS, kk, dim=1, sorted=True)
        dv = torch.gather(dot, 1, top.indices); dist = EARTH_RADIUS_KM * torch.arccos(dv.clamp(-1.0, 1.0))
        ok = dist <= radius_km
        idx_all.append(top.indices); dist_all.append(torch.where(ok, dist, torch.full_like(dist, float("inf"))))
    idx = torch.cat(idx_all, 0); dist = torch.cat(dist_all, 0); valid = torch.isfinite(dist)
    idx = torch.where(valid, idx, torch.zeros_like(idx))                                                # invalid slots carry index 0 and are masked
    if kk < k:
        idx = torch.cat([idx, torch.zeros(nq, k - kk, dtype=torch.long, device=idx.device)], 1)
        dist = torch.cat([dist, torch.full((nq, k - kk), float("inf"), device=dist.device)], 1)
        valid = torch.cat([valid, torch.zeros(nq, k - kk, dtype=torch.bool, device=valid.device)], 1)
    return idx, dist, valid


# ---------------------------------------------------------------------------------------------- observation operator (torch port of dataset_v1.operator)
class Points:
    """Interpolation indices of a set of points: periodic-longitude bilinear (surface) and log-p between the bracketing levels with the
    frozen 1050 hPa surface clamp (level quantities) — the same arithmetic as ``dataset_v1.operator`` (float64 reference in the tests)."""

    def __init__(self, lat, lon, p_hpa=None, device=None):
        lat = np.asarray(lat, np.float64); lon = np.mod(np.asarray(lon, np.float64), 360.0); self.n = len(lat)
        fi = (GRID_LAT[0] - lat) / (GRID_LAT[0] - GRID_LAT[1]); fj = (lon - GRID_LON[0]) / (GRID_LON[1] - GRID_LON[0])
        i0 = np.floor(fi).astype(np.int64); j0 = np.floor(fj).astype(np.int64)
        self.inside = (lat >= GRID_LAT[-1]) & (lat <= GRID_LAT[0])
        self.wi = fi - i0; self.wj = fj - np.floor(fj)
        arrs = {"i0": np.clip(i0, 0, 120), "i1": np.clip(i0 + 1, 0, 120), "j0": j0 % 240, "j1": (j0 + 1) % 240, "wi": self.wi, "wj": self.wj, "inside": self.inside}
        self.has_p = p_hpa is not None
        if p_hpa is not None:
            p = np.asarray(p_hpa, np.float64); clamped = (p > PRESSURE[-1]) & (p <= SURFACE_CLAMP_HPA); p_in = np.where(clamped, PRESSURE[-1], p)
            lv = np.log(np.asarray(PRESSURE, np.float64)); lp = np.log(p_in); exact = np.isin(lp, lv)
            k_lo = np.clip(np.searchsorted(lv, lp, side="right") - 1, 0, len(lv) - 2); k_hi = k_lo + 1
            w = np.where(lv[k_hi] != lv[k_lo], (lv[k_hi] - lp) / (lv[k_hi] - lv[k_lo]), 0.0); k_exact = np.searchsorted(lv, lp)
            k_lo = np.where(exact, k_exact, k_lo); k_hi = np.where(exact, k_exact, k_hi); w = np.where(exact, 0.0, w)
            arrs.update({"k_lo": k_lo, "k_hi": k_hi, "w": w, "inside_p": ((lp > lv[0]) & (lp < lv[-1]) & np.isfinite(lp)) | exact, "clamped": clamped})
        dev = device or torch.device("cpu")
        for k_, v in arrs.items():
            setattr(self, k_, torch.as_tensor(np.ascontiguousarray(v), device=dev))

    def _corners(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """f [..., 121, 240] → the four corner values [..., N] (advanced indexing on the last two axes)."""
        return f[..., self.i0, self.j0], f[..., self.i1, self.j0], f[..., self.i0, self.j1], f[..., self.i1, self.j1]

    def bilinear(self, f: torch.Tensor) -> torch.Tensor:
        """f [..., 121, 240] → [..., N] (arithmetic in the field's dtype)."""
        a, b, c, d = self._corners(f); wi = self.wi.to(f.dtype); wj = self.wj.to(f.dtype)
        return a * (1 - wi) * (1 - wj) + b * wi * (1 - wj) + c * (1 - wi) * wj + d * wi * wj

    def surface(self, state: torch.Tensor, ch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """state [B, 82, 121, 240] → ([B, N], valid [B, N]) of a surface channel."""
        v = self.bilinear(state[:, ch]); ok = self.inside[None] & torch.isfinite(v)
        return v, ok

    def level(self, state: torch.Tensor, chs: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """log-p interpolation of one level variable (13 channels ``chs``) → (value [B, N], valid [B, N], clamped [B, N])."""
        stack = state[:, chs]                                                                            # [B, 13, 121, 240]
        v_all = self.bilinear(stack)                                                                     # [B, 13, N]
        B = v_all.shape[0]
        v_lo = torch.gather(v_all, 1, self.k_lo.view(1, 1, -1).expand(B, 1, self.n))[:, 0, :]              # level k_lo[n] at point n
        v_hi = torch.gather(v_all, 1, self.k_hi.view(1, 1, -1).expand(B, 1, self.n))[:, 0, :]
        w = self.w.to(v_all.dtype)
        value = torch.where(w > 0, w * v_lo + (1 - w) * v_hi, v_hi)
        valid = self.inside_p[None] & self.inside[None] & torch.isfinite(value) & torch.isfinite(v_lo) & torch.isfinite(v_hi)
        return value, valid, self.clamped[None].expand(B, -1)


# ---------------------------------------------------------------------------------------------- token preparation (positions only; REAL / META identical)
def _t(x, device, dtype=None):
    return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)


class PreparedSource:
    """Device tensors of one source of one cycle: positions / times / masks / flags, the physical measurement values (REAL only), the
    K-neighbour indices and the static fields at the points.  Built from the loader's numpy token table; no normalisation here."""

    def __init__(self, src: str, toks: dict | None, device, static_raw: torch.Tensor, q_unit: torch.Tensor, knn: bool = True):
        """``knn=False`` skips the 7,320-query neighbour search (operator-only use: statistics audits need the interpolation points only)."""
        self.src = src; toks = toks or {}; self.n = int(toks.get("n", 0)); self.status = toks.get("status", "view_missing"); self.device = device
        if self.n == 0:
            self.unit = torch.zeros(0, 3, dtype=torch.float64, device=device); self.points = None
            self.idx = torch.zeros(Q, 0, dtype=torch.long, device=device); self.dist = torch.full((Q, 0), float("inf"), device=device); self.valid = torch.zeros(Q, 0, dtype=torch.bool, device=device)
            self.has_any = torch.zeros(Q, dtype=torch.bool, device=device); self.funnel = toks.get("funnel_summary", {}); return
        lat = np.asarray(toks["lat"], np.float64); lon = np.asarray(toks["lon"], np.float64)
        self.unit = unit_vectors(lat, lon).to(device)
        p = np.asarray(toks["p_hpa"], np.float64) if src == "aircraft" else None
        self.points = Points(lat, lon, p, device)
        if knn:
            self.idx, self.dist, self.valid = knn_chunked(q_unit, self.unit, K_OF[src])
        else:                                                                                                           # operator-only: no neighbour indices (never used by an encoder)
            self.idx = torch.zeros(Q, 0, dtype=torch.long, device=device); self.dist = torch.full((Q, 0), float("inf"), device=device); self.valid = torch.zeros(Q, 0, dtype=torch.bool, device=device)
        self.has_any = self.valid.any(-1)
        self.land = self.points.bilinear(static_raw[0][None])[0].float(); self.orog = self.points.bilinear(static_raw[1][None])[0].float()
        la = torch.as_tensor(np.deg2rad(lat), dtype=torch.float32, device=device); lo = torch.as_tensor(np.deg2rad(lon), dtype=torch.float32, device=device)
        self.sin_lat, self.cos_lat, self.sin_lon, self.cos_lon = torch.sin(la), torch.cos(la), torch.sin(lo), torch.cos(lo)
        self.age = _t(toks["age_h"], device, torch.float32) / 6.0; self.latency = _t(toks["latency_min"], device, torch.float32) / 60.0
        self.funnel = toks.get("funnel_summary", {})
        for k in ("age_h", "latency_min", "lat", "lon"):
            if not np.isfinite(np.asarray(toks[k], np.float64)).all():
                raise ValueError(f"{src}: non-finite {k} — data STOP (plan §2.3 strict finite check)")
        if src == "metar":
            self.var = F.one_hot(_t(toks["variable"], device, torch.long), 5).float(); self.var_idx = _t(toks["variable"], device, torch.long)
            e_raw = _t(toks["elev_m"], device, torch.float32); self.elev_ok = torch.isfinite(e_raw).float(); self.elev = torch.nan_to_num(e_raw, nan=0.0) / 1000.0
            self.slot_mask = _t(toks["slot_mask"], device); self.slot_age = _t(toks["slot_age_h"], device, torch.float32) / 6.0
            self.slot_latency = _t(toks["slot_latency_min"], device, torch.float32) / 60.0; self.slot_values = _t(toks["slot_values"], device, torch.float32)
            if not torch.isfinite(self.slot_values).all() or not torch.isfinite(self.slot_age).all():
                raise ValueError("metar: non-finite measurement value / age — data STOP (plan §2.3 strict finite check; zero-fill then mask is the data layer's rule)")
        elif src == "aircraft":
            self.p_ratio = ((_t(toks["p_hpa"], device).double().log() - LOGP_MEAN) / LOGP_STD).float()
            self.p_source = F.one_hot(_t(toks["p_source_code"], device, torch.long).clamp(0, 5), 6).float()
            self.p_gt_1000 = _t(toks["p_gt_1000"], device, torch.float32)[:, None]
            ialt = _t(toks["ialt_m"], device, torch.float32); self.ialt_ok = torch.isfinite(ialt).float()[:, None]; self.below_orog = ((ialt < self.orog) & torch.isfinite(ialt)).float()[:, None]
            self.ialt_orog = ((torch.nan_to_num(ialt, nan=0.0) - self.orog) / 1000.0 * self.ialt_ok[:, 0])[:, None]
            self.masks = {v: _t(toks["masks"][v], device) for v in ACARS_VARS}; self.values = {v: _t(toks["values"][v], device, torch.float32) for v in ACARS_VARS}
            if not all(torch.isfinite(v_).all() for v_ in self.values.values()) or not torch.isfinite(self.p_ratio).all():
                raise ValueError("aircraft: non-finite measurement value / pressure — data STOP (plan §2.3 strict finite check)")
        else:
            e_raw = _t(toks["elev_m"], device, torch.float32); self.elev_ok = torch.isfinite(e_raw).float()[:, None]; self.elev = torch.nan_to_num(e_raw, nan=0.0) / 1000.0
            self.masks = {v: _t(toks["masks"][v], device) for v in DRIFTER_VARS}; self.values = {v: _t(toks["values"][v], device, torch.float32) for v in DRIFTER_VARS}
            if not all(torch.isfinite(v_).all() for v_ in self.values.values()):
                raise ValueError("drifter: non-finite measurement value — data STOP (plan §2.3 strict finite check)")

    def knn_summary(self) -> dict:
        if self.n == 0:
            return {"n_tokens": 0, "status": self.status, "patches_with_neighbour": 0, "coverage_fraction": 0.0, "mean_neighbours": 0.0, "truncation_fraction": None}
        k = self.valid.shape[1]; cnt = self.valid.sum(-1)
        return {"n_tokens": self.n, "status": self.status, "K": k, "patches_with_neighbour": int(self.has_any.sum()), "coverage_fraction": float(self.has_any.float().mean()),
                "mean_neighbours": float(cnt.float().mean()), "mean_neighbours_where_any": float(cnt[self.has_any].float().mean()) if self.has_any.any() else 0.0,
                "truncation_fraction": float((cnt == k).float().mean()), "dist_km_median_where_any": float(self.dist[self.valid].median()) if self.valid.any() else None}


def prepare_batch(obs: dict, device, static_raw: torch.Tensor, q_unit: torch.Tensor) -> dict:
    return {src: PreparedSource(src, obs.get(src), device, static_raw, q_unit) for src in X.SOURCES}


# ---------------------------------------------------------------------------------------------- building blocks
def _init(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class MLP2(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__(); self.fc1 = nn.Linear(d_in, d_hidden); self.act = nn.GELU(); self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MaskedSelfAttention(nn.Module):
    """4-head self-attention over a set axis with a key-padding mask (invalid keys never attended); pre-norm use by the caller."""

    def __init__(self, d, heads):
        super().__init__(); self.h = heads; self.dh = d // heads; self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)

    def forward(self, x, pad):                                                                        # x [B, N, L, d], pad [N, L] bool
        B, N, L, d = x.shape
        qkv = self.qkv(x).view(B, N, L, 3, self.h, self.dh).permute(3, 0, 1, 4, 2, 5)
        q, k, v = qkv[0].reshape(B * N, self.h, L, self.dh), qkv[1].reshape(B * N, self.h, L, self.dh), qkv[2].reshape(B * N, self.h, L, self.dh)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad).view(B * N, 1, 1, L))              # exact math kernel under the deterministic settings; invalid keys never attended
        return self.proj(o.reshape(B, N, self.h, L, self.dh).permute(0, 1, 3, 2, 4).reshape(B, N, L, d))


class _LocalAttentionFn(torch.autograd.Function):
    """Exact local cross-attention over the K gathered neighbours of each query, computed chunk-wise with DENSE matmuls over all N tokens
    masked to the selected neighbours (one-hot [c, N] mask built from the index table).  Forward: scores = q·kᵀ/√dh, the learned distance
    bias added at the selected positions, masked softmax, out = w·v.  Backward recomputes the chunk and obtains every gradient from
    matmuls (d(w) = g·vᵀ, d(v) = wᵀ·g, d(sc) = w⊙(dw − Σ dw·w), d(q) = d(sc)·k, d(k) = d(sc)ᵀ·q, d(bias) = Σ d(sc)_sel·r) — only the
    narrow [c, K] score / bias scatters remain; the wide [Q, K, h, dh] key / value gather (whose scatter backward dominated the step
    time) is never formed.  B = 1 (one cycle per batch in this round)."""

    @staticmethod
    def forward(ctx, q, k, v, idx, dr, valid, dist_bias, mask, scale, chunk):
        """Forward through the gathered neighbours (K-long softmax, cheap); the backward recomputes chunk-wise with dense matmuls."""
        h, Q, dh = q.shape; N = k.shape[1]; K = idx.shape[1]
        has = valid.any(-1)
        k_sel = k[:, idx]; v_sel = v[:, idx]                                                                # [h, Q, K, dh]
        att = torch.matmul(q[:, :, None, :], k_sel.transpose(-1, -2))[:, :, 0, :] * scale + dist_bias.view(1, h, 1, 1)[0] * dr[None]
        att = att.masked_fill(~valid[None], float("-inf"))
        w = torch.softmax(att, dim=-1); w = torch.where(has[None, :, None], w, torch.zeros_like(w))
        out = torch.matmul(w[:, :, None, :], v_sel)[:, :, 0, :]
        ctx.save_for_backward(q, k, v, idx, dr, valid, dist_bias, mask, has); ctx.scale = scale; ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, gout):
        q, k, v, idx, dr, valid, dist_bias, mask, has = ctx.saved_tensors; scale = ctx.scale; chunk = ctx.chunk
        h, Q, dh = q.shape; K = idx.shape[1]
        gq = torch.empty_like(q); gk = torch.zeros_like(k); gv = torch.zeros_like(v); gb = torch.zeros_like(dist_bias)
        for s0 in range(0, Q, chunk):
            e = min(Q, s0 + chunk); c = e - s0; ix = idx[s0:e]
            sc = torch.bmm(q[:, s0:e], k.transpose(1, 2)) * scale
            sel = sc.gather(2, ix[None].expand(h, c, K)) + dist_bias.view(1, h, 1, 1)[0] * dr[s0:e][None]
            sc = sc.scatter(2, ix[None].expand(h, c, K), sel).masked_fill(~mask[s0:e][None], float("-inf"))
            w = torch.softmax(sc, dim=-1); w = torch.where(has[s0:e][None, :, None], w, torch.zeros_like(w))
            dw = torch.bmm(gout[:, s0:e], v.transpose(1, 2))                                                 # [h, c, N]
            gv += torch.bmm(w.transpose(1, 2), gout[:, s0:e])                                               # d(v) = wᵀ·g
            dsc = w * (dw - (dw * w).sum(-1, keepdim=True))                                                  # softmax backward (zero where w = 0)
            gb += (dsc.gather(2, ix[None].expand(h, c, K)) * dr[s0:e][None]).sum((1, 2))                     # d(bias_h) = Σ d(sc)_sel · r
            gq[:, s0:e] = torch.bmm(dsc, k) * scale                                                          # d(q) = d(sc)·k
            gk += torch.bmm(dsc.transpose(1, 2), q[:, s0:e]) * scale                                         # d(k) = d(sc)ᵀ·q
        return gq, gk, gv, None, None, None, gb, None, None, None


class LocalCrossAttention(nn.Module):
    """Queries attend over their K gathered neighbours of ONE source: 4 heads, learned per-head additive bias on the fixed r / 1000 km
    distance (zero-initialised), key-padding mask; a query without any valid neighbour yields exactly zero.  ``gathered`` (reference
    implementation: forms the [Q, K, h, dh] key / value gather) and the default dense-masked path are the same function."""

    def __init__(self, d, heads):
        super().__init__(); self.h = heads; self.dh = d // heads
        self.q = nn.Linear(d, d); self.kv = nn.Linear(d, 2 * d); self.proj = nn.Linear(d, d); self.dist_bias = nn.Parameter(torch.zeros(heads))
        self.gathered = False; self.chunk = ATT_CHUNK

    def forward(self, q_in, tok, idx, dist, valid):                                                   # q [B, Q, d], tok [B, N, d], idx / dist / valid [Q, K]
        B, nq, d = q_in.shape; N = tok.shape[1]; K = idx.shape[1]
        if N == 0 or K == 0:
            return torch.zeros_like(q_in)
        if B != 1:
            raise NotImplementedError("the local attention of this round is written for one cycle per batch")
        q = self.q(q_in).view(nq, self.h, self.dh).transpose(0, 1)                                      # [h, Q, dh]
        kv = self.kv(tok).view(N, 2, self.h, self.dh)
        has = valid.any(-1)
        if self.gathered:
            sel = kv[idx]                                                                                    # [Q, K, 2, h, dh]
            k = sel[:, :, 0].permute(2, 0, 1, 3)                                                            # [h, Q, K, dh]
            v = sel[:, :, 1].permute(2, 0, 1, 3)
            att = torch.matmul(q[:, :, None, :], k.transpose(-1, -2))[:, :, 0, :] / math.sqrt(self.dh)
            att = att + self.dist_bias[:, None, None] * (torch.nan_to_num(dist, posinf=0.0) / RADIUS_KM).to(att.dtype)[None]
            att = att.masked_fill(~valid[None], float("-inf"))
            w = torch.softmax(att, dim=-1); w = torch.where(has[None, :, None], w, torch.zeros_like(w))
            o = torch.matmul(w[:, :, None, :], v)[:, :, 0, :]
        else:
            k = kv[:, 0].transpose(0, 1).contiguous(); v = kv[:, 1].transpose(0, 1).contiguous()           # [h, N, dh]
            dr = torch.nan_to_num(dist, posinf=0.0).to(q.dtype) / RADIUS_KM * valid                        # r / 1000 km, 0 where invalid
            mask = torch.zeros(nq, N, dtype=torch.bool, device=q.device)
            rows = torch.arange(nq, device=q.device)[:, None].expand(nq, K)
            mask[rows[valid], idx[valid]] = True                                                           # one-hot [Q, N] of the VALID neighbours only (invalid slots carry idx 0 and must not overwrite a real neighbour)
            o = _LocalAttentionFn.apply(q, k, v, idx, dr, valid, self.dist_bias, mask, 1.0 / math.sqrt(self.dh), self.chunk)
        o = self.proj(o.transpose(0, 1).reshape(nq, d)[None])
        return o * has[None, :, None].to(o.dtype)


# ---------------------------------------------------------------------------------------------- the branch
class ObsIncrement(nn.Module):
    """The U branch.  Only its parameters train; the frozen A0 is held by the caller (eval / no_grad) and never registered here."""

    METAR_IN, ACARS_IN, DRIFTER_IN = 25, 30, 18

    def __init__(self, static_raw: np.ndarray, obs_stats: dict, seed: int, state_mean: np.ndarray, state_std: np.ndarray):
        super().__init__()
        torch.manual_seed(int(seed))                                                                     # identical initial values for REAL and META of a seed
        qlat, qlon = patch_centres()
        self.register_buffer("q_unit", unit_vectors(qlat.ravel(), qlon.ravel()), persistent=False)      # [Q, 3] float64
        self.register_buffer("static_raw", torch.as_tensor(np.ascontiguousarray(static_raw), dtype=torch.float32), persistent=False)
        self.register_buffer("logp_ratio", torch.cat([torch.zeros(1, 1), _norm_logp()]), persistent=False)   # [14, 1] (surface 0)
        self.register_buffer("state_mean", torch.as_tensor(np.asarray(state_mean, np.float32)), persistent=False)
        self.register_buffer("state_std", torch.as_tensor(np.asarray(state_std, np.float32)), persistent=False)
        self.obs_stats = {k: {"y": (float(v["y"]["mean"]), float(v["y"]["std"]) if v["y"]["std"] > 0 else 1.0), "d": (float(v["d"]["mean"]), float(v["d"]["std"]) if v["d"]["std"] > 0 else 1.0),
                              "supported": bool(v["supported"]), "innovation_valid": bool(v["innovation_valid"])} for k, v in obs_stats["keys"].items()}
        self.obs_stats_sha256 = obs_stats["sha256"]; self.seed = int(seed); self.mode_is_input = True
        self.query = nn.Linear(2 * D, D)
        self.metar_slot = MLP2(self.METAR_IN, MLP_H, D)
        self.metar_norm1 = nn.LayerNorm(D); self.metar_attn = MaskedSelfAttention(D, HEADS); self.metar_norm2 = nn.LayerNorm(D); self.metar_mlp = MLP2(D, MLP_H, D)
        self.acars_enc = MLP2(self.ACARS_IN, MLP_H, D); self.drifter_enc = MLP2(self.DRIFTER_IN, MLP_H, D)
        self.cross = nn.ModuleDict({s: LocalCrossAttention(D, HEADS) for s in X.SOURCES})
        self.fuse = nn.Sequential(nn.Linear(3 * D, D), nn.GELU())
        self.head_surface = nn.Sequential(nn.Linear(2 * D + 1, MLP_H), nn.GELU(), nn.Linear(MLP_H, N_SURFACE * PATCH * PATCH))
        self.head_upper = nn.Sequential(nn.Linear(2 * D + 1, MLP_H), nn.GELU(), nn.Linear(MLP_H, N_LEVEL_VARS * PATCH * PATCH))
        self.apply(_init)
        for h in (self.head_surface, self.head_upper):
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
        for c in self.cross.values():
            nn.init.zeros_(c.dist_bias)
        self.config = {**CFG, "seed": int(seed), "inputs": {"metar_slot": self.METAR_IN, "aircraft": self.ACARS_IN, "drifter": self.DRIFTER_IN},
                       "nullable_statics": "station / platform elevation and aircraft IALT altitude: validity flag kept, missing value written as 0 (never imputed)",
                       "obs_stats_sha256": self.obs_stats_sha256, "earth_radius_km": EARTH_RADIUS_KM, "tie_eps": TIE_EPS, "surface_clamp_hpa": SURFACE_CLAMP_HPA,
                       "td_numeric_dims": "zero in both arms (no operator)", "distance_feature": "r / 1000 km, learned per-head additive bias (zero init)",
                       "innovation_contract": X.R1BFIX["innovation_contract"], "innovation": "d_norm = (y_phys − H(xc_phys) − μ_d)/σ_d (support-masked); h_norm = H(xc_norm) is the background-condition feature only",
                       "query": "Linear(192, 96) of concat(F_surface, mean over the 14 column tokens) per 2×2 patch", "precision": "float32 (TF32 off), deterministic kernels"}

    def param_report(self) -> dict:
        mods = {n: int(sum(p.numel() for p in m.parameters())) for n, m in self.named_children()}
        return {"total": int(sum(p.numel() for p in self.parameters())), "by_module": mods, "trainable": int(sum(p.numel() for p in self.parameters() if p.requires_grad))}

    def train_parameters(self):
        return list(self.parameters())

    # ---- background equivalent of the corrected state at the points (common to both arms) ----------------------------
    # R1b-fix (F0.1, plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md): TWO named equivalents with explicit units.
    #   _hxc      → h_norm = H(xc_norm): the original R1b implementation, kept BITWISE (normalise the physical state with the decade
    #               mean/std per level, then interpolate) — only the background-condition feature dimension.
    #   _hxc_phys → h_phys = H(xc_phys): the same V1 interpolation (periodic-longitude bilinear, ACARS log-p, 1050 hPa clamp) on the
    #               PHYSICAL state, K / Pa / m s⁻¹ — the ONLY quantity a physical observation may be subtracted from:
    #               d_norm = (y_phys − h_phys − μ_d) / σ_d.  (The original R1b subtracted h_norm from y_phys — unit mismatch.)
    def _hxc(self, xc_phys: torch.Tensor, ps: PreparedSource) -> dict:
        """{var: (normalised background equivalent [B, N] float32, valid [B, N])} of the corrected state at the points (both arms)."""
        out = {}; mean = self.state_mean.view(1, 82, 1, 1); std = self.state_std.view(1, 82, 1, 1); xcn = (xc_phys - mean) / std
        if ps.src == "metar" or ps.src == "drifter":
            for var in (METAR_VARS if ps.src == "metar" else DRIFTER_VARS):
                if var == "Td":
                    out[var] = (torch.zeros(xc_phys.shape[0], ps.n, device=ps.device), torch.zeros(xc_phys.shape[0], ps.n, dtype=torch.bool, device=ps.device)); continue
                v = ps.points.bilinear(xcn[:, SURF_CH[var]]); ok = ps.points.inside[None] & torch.isfinite(v)
                out[var] = (v.float(), ok)
        else:
            for var in ACARS_VARS:
                v, ok, _ = ps.points.level(xcn, LEVEL_CH[{"T": "t", "U": "u", "V": "v"}[var]]); out[var] = (v.float(), ok)
        return out

    def _hxc_phys(self, xc_phys: torch.Tensor, ps: PreparedSource) -> dict:
        """{var: (PHYSICAL background equivalent [B, N] float32 in the channel's unit, valid [B, N])} — same interpolation as ``_hxc``
        applied to the physical state; Td has no operator (zeros / invalid)."""
        out = {}
        if ps.src == "metar" or ps.src == "drifter":
            for var in (METAR_VARS if ps.src == "metar" else DRIFTER_VARS):
                if var == "Td":
                    out[var] = (torch.zeros(xc_phys.shape[0], ps.n, device=ps.device), torch.zeros(xc_phys.shape[0], ps.n, dtype=torch.bool, device=ps.device)); continue
                v = ps.points.bilinear(xc_phys[:, SURF_CH[var]]); ok = ps.points.inside[None] & torch.isfinite(v)
                out[var] = (v.float(), ok)
        else:
            for var in ACARS_VARS:
                v, ok, _ = ps.points.level(xc_phys, LEVEL_CH[{"T": "t", "U": "u", "V": "v"}[var]]); out[var] = (v.float(), ok)
        return out

    # ---- encoders ---------------------------------------------------------------------------------------------
    def _encode_metar(self, ps: PreparedSource, hxc: dict, real: bool, hxc_phys: dict | None = None) -> torch.Tensor:
        x = self._metar_inputs(ps, hxc, real, hxc_phys)
        return self._metar_encode(ps, x)

    def _metar_inputs(self, ps: PreparedSource, hxc: dict, real: bool, hxc_phys: dict | None = None) -> torch.Tensor:
        """The exact feature tensor fed to the METAR slot encoder [N, 6, 25]: y_norm, d_norm, slot age, slot latency, valid, slot one-hot (6),
        h_norm, var one-hot (5), sin/cos lat/lon (4), elev, elev−orog, elev_ok, land."""
        N = ps.n; st = self.obs_stats; y = ps.slot_values                                                    # [N, 6] physical
        yn = torch.zeros(N, METAR_SLOTS, device=ps.device); dn = torch.zeros(N, METAR_SLOTS, device=ps.device); hcol = torch.zeros(N, device=ps.device)
        for vid, var in enumerate(METAR_VARS):
            sel = ps.var[:, vid] > 0                                                                   # [N]
            if var != "Td":                                                                            # Td: numeric dims zero in both arms (no operator)
                my, sy = st[f"metar/{var}"]["y"]; yn = yn + sel[:, None] * ((y - my) / sy)
                h, ok = hxc[var]; hcol = hcol + sel * h[0] * ok[0].float()                            # background-condition feature: h_norm (unchanged)
                if st[f"metar/{var}"]["innovation_valid"]:
                    md, sd = st[f"metar/{var}"]["d"]; hp, okp = hxc_phys[var]
                    dn = dn + sel[:, None] * ((y - hp[0][:, None] - md) / sd) * ps.slot_mask * okp[0][:, None].float()   # physical innovation, support-masked
        if not real:
            yn = torch.zeros_like(yn); dn = torch.zeros_like(dn)
        valid = ps.slot_mask.float()
        ex = lambda t: t[:, None, :].expand(-1, METAR_SLOTS, -1) if t.dim() == 2 else t[:, None].expand(-1, METAR_SLOTS)   # noqa: E731
        x = torch.cat([yn[..., None], dn[..., None], ps.slot_age[..., None], ps.slot_latency[..., None], valid[..., None], torch.eye(METAR_SLOTS, device=ps.device)[None].expand(N, -1, -1),
                       ex(hcol)[..., None], ex(ps.var), ex(torch.stack([ps.sin_lat, ps.cos_lat, ps.sin_lon, ps.cos_lon], 1)), ex(ps.elev)[..., None],
                       ex(ps.elev - ps.orog / 1000.0)[..., None], ex(ps.elev_ok)[..., None], ex(ps.land)[..., None]], dim=-1)   # 25 dims (elev_ok: station height available)
        if not torch.isfinite(x).all():
            raise ValueError("metar: non-finite encoder input — data STOP (plan §2.3 strict finite check)")
        return x

    def _metar_encode(self, ps: PreparedSource, x: torch.Tensor) -> torch.Tensor:
        valid = ps.slot_mask.float(); N = ps.n
        h = (self.metar_slot(x) * valid[..., None])[None]                                               # [1, N, 6, 96]
        pad = ~ps.slot_mask																	        # [N, 6]
        h = h + self.metar_attn(self.metar_norm1(h), pad)
        h = h + self.metar_mlp(self.metar_norm2(h)) * valid[None, ..., None]
        return ((h * valid[None, ..., None]).sum(2) / valid.sum(1, keepdim=True).clamp(min=1.0)[None])   # valid-slot mean → [1, N, 96]

    def _encode_reports(self, ps: PreparedSource, hxc: dict, real: bool, vars_: tuple, enc: nn.Module, extra: list, hxc_phys: dict | None = None) -> torch.Tensor:
        return enc(self._report_inputs(ps, hxc, real, vars_, extra, hxc_phys))[None]                     # [1, N, 96]

    def _report_inputs(self, ps: PreparedSource, hxc: dict, real: bool, vars_: tuple, extra: list, hxc_phys: dict | None = None) -> torch.Tensor:
        """The exact feature tensor fed to an ACARS / drifter report encoder [N, ·]: per variable y_norm, d_norm, h_norm, valid; then the
        source extras, age, latency, sin/cos lat/lon, land."""
        st = self.obs_stats; cols = []
        for var in vars_:
            m = ps.masks[var]; my, sy = st[f"{ps.src}/{var}"]["y"]; h, ok = hxc[var]
            yn = ((ps.values[var] - my) / sy) * m if real else torch.zeros_like(ps.values[var])
            md, sd = st[f"{ps.src}/{var}"]["d"]; hp, okp = hxc_phys[var]
            dn = (((ps.values[var] - hp[0] - md) / sd) * (m & okp[0])) if real else torch.zeros_like(ps.values[var])   # physical innovation, support-masked
            cols += [yn[:, None], dn[:, None], (h[0] * ok[0])[..., None], m.float()[:, None]]
        x = torch.cat(cols + extra + [ps.age[:, None], ps.latency[:, None], torch.stack([ps.sin_lat, ps.cos_lat, ps.sin_lon, ps.cos_lon], 1), ps.land[:, None]], dim=1)
        if not torch.isfinite(x).all():
            raise ValueError(f"{ps.src}: non-finite encoder input — data STOP (plan §2.3 strict finite check)")
        return x

    def _encode_acars(self, ps, hxc, real, hxc_phys=None):
        return self._encode_reports(ps, hxc, real, ACARS_VARS, self.acars_enc, [ps.p_ratio[:, None], ps.p_source, ps.p_gt_1000, ps.below_orog, ps.ialt_orog, ps.ialt_ok], hxc_phys)

    def _encode_drifter(self, ps, hxc, real, hxc_phys=None):
        return self._encode_reports(ps, hxc, real, DRIFTER_VARS, self.drifter_enc, [ps.elev[:, None], (ps.elev - ps.orog / 1000.0)[:, None], ps.elev_ok], hxc_phys)

    # ---- the forward -----------------------------------------------------------------------------------------
    def forward(self, features: torch.Tensor, xc_norm: torch.Tensor, xc_phys: torch.Tensor, prep: dict, mode: str, want_diagnostics: bool = False) -> dict:
        if mode not in ("REAL", "META"):
            raise ValueError(f"mode must be REAL or META, got {mode!r}")
        real = mode == "REAL"; B = features.shape[0]
        if features.shape[1:] != (N_TOKENS_PER_COLUMN, PH, PW, D):
            raise ValueError(f"features must be [B, 14, 61, 120, 96], got {tuple(features.shape)}")
        f = features.reshape(B, N_TOKENS_PER_COLUMN, Q, D)
        q_feat = self.query(torch.cat([f[:, 0], f.mean(1)], dim=-1))                                    # [B, Q, 96]
        ctxs, has = [], []; diag = {}
        for src, enc in (("metar", self._encode_metar), ("aircraft", self._encode_acars), ("drifter", self._encode_drifter)):
            ps = prep[src]
            if ps.n == 0:
                ctxs.append(torch.zeros(B, Q, D, device=features.device)); has.append(ps.has_any); continue
            hxc = self._hxc(xc_phys, ps); hxc_phys = self._hxc_phys(xc_phys, ps)
            tok = enc(ps, hxc, real, hxc_phys)                                                          # [1, N, 96] (B = 1: the loader yields one cycle)
            if B != 1:
                tok = tok.expand(B, -1, -1)
            ctxs.append(self.cross[src](q_feat, tok, ps.idx, ps.dist, ps.valid)); has.append(ps.has_any)
        has_any = torch.stack(has, 0).any(0)                                                             # [Q]
        ctx = self.fuse(torch.cat(ctxs, dim=-1)) * has_any[None, :, None].to(q_feat.dtype)
        inp = torch.cat([ctx[:, None].expand(-1, N_TOKENS_PER_COLUMN, -1, -1), f, self.logp_ratio[None, :, :, None].expand(B, -1, Q, -1).to(ctx.dtype)], dim=-1)   # [B, 14, Q, 193]
        s = self.head_surface(inp[:, 0]).reshape(B, PH, PW, N_SURFACE, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(B, N_SURFACE, PH * PATCH, PW * PATCH)
        u = self.head_upper(inp[:, 1:]).reshape(B, N_TOKENS_PER_COLUMN - 1, PH, PW, N_LEVEL_VARS, PATCH, PATCH)
        u = u.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, N_TOKENS_PER_COLUMN - 1, N_LEVEL_VARS, PH * PATCH, PW * PATCH)
        delta = torch_flatten_state(s[:, :, :121], u[:, :, :, :121, :])                                # [B, 82, 121, 240]
        has_cells = has_any.view(1, PH, 1, PW, 1).expand(B, PH, PATCH, PW, PATCH).reshape(B, PH * PATCH, PW * PATCH)[:, :121]   # [B, 121, 240]: patch (i, j) → cells (2i+a, 2j+b)
        hc = has_cells[:, None]
        delta = torch.where(hc, delta, torch.zeros_like(delta))
        any_obs = has_any.any()
        analysis = torch.where(any_obs, xc_norm + delta, xc_norm)                                         # bitwise NC when the cycle has no observation
        out = {"nc_analysis": xc_norm, "obs_increment": delta, "analysis": analysis, "has_any_patch": has_any, "any_observation": bool(any_obs), "mode": mode}
        if want_diagnostics:
            out["diagnostics"] = {"knn": {s: prep[s].knn_summary() for s in X.SOURCES}, "increment_rms_norm": float(delta.detach().square().mean().sqrt()) if any_obs else 0.0,
                                  "ctx_rms": float(ctx.detach().square().mean().sqrt()), "n_tokens": {s: int(prep[s].n) for s in X.SOURCES}, "status": {s: prep[s].status for s in X.SOURCES}}
        return out

