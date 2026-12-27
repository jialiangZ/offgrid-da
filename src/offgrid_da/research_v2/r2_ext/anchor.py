"""R2-ext pre-registered anchor contract helpers.

Archived lead0: bitwise equal SSE/WS10 vs old R2/S43 records and bitwise equal archived arrays.
Native lead0 and +6 h: new vs old R2 fields must satisfy (a) E-v2 main threshold exceedances <= cap per cycle-arm
(absolute physical per-channel gate; AIFS BF16 is not bitwise deterministic and the new B(t) adds one initial forward),
and (b) the deterministic Cauchy bound implied by the observed field difference:
    |SSE_new - SSE_old| <= 2 sqrt(SSE_old * ||delta_field||_w^2) + ||delta_field||_w^2
with ||delta_field||_w^2 = CMP_rmse^2 * DEN_UNIT for the same channel/cycle/arm; WS10 uses the paired 10u/10v field
difference modulus bound.  This avoids dividing by near-zero-error channels (e.g. q_100 with RMSE ~1e-7 kg/kg).
"""
from __future__ import annotations

import numpy as np

from . import common as RX
from .. import metrics as MT


def sse_rel_error(new_sse, old_sse) -> float:
    new = np.asarray(new_sse, dtype=np.float64); old = np.asarray(old_sse, dtype=np.float64)
    if new.shape != old.shape:
        raise ValueError(f"SSE shape differs: {new.shape} vs {old.shape}")
    return float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1e-300)))


def anchor_native_contract(new_sse, old_sse, field_main_exceedances: int, *, field_rmse, ws_new: float, ws_old: float,
                           ws_field_rmse_u: float, ws_field_rmse_v: float, max_main: int = RX.ANCHOR_E2_MAIN_MAX,
                           abs_rel_tol: float = RX.ANCHOR_CAUCHY_ABS_REL) -> dict:
    """Pre-registered native lead0/+6 anchor check from field differences and old/new SSE/WS10."""
    new = np.asarray(new_sse, dtype=np.float64); old = np.asarray(old_sse, dtype=np.float64)
    if new.shape != old.shape:
        raise ValueError(f"SSE shape differs: {new.shape} vs {old.shape}")
    fr = np.asarray(field_rmse, dtype=np.float64)
    if fr.shape != old.shape:
        raise ValueError(f"field_rmse shape {fr.shape} != SSE shape {old.shape}")
    fld_sse = fr ** 2 * float(MT.DEN_UNIT)                       # weighted L2 field difference per channel
    bound = 2.0 * np.sqrt(np.maximum(old, 0.0) * fld_sse) + fld_sse
    tol = abs_rel_tol * np.maximum(1.0, np.maximum(np.abs(old), np.abs(new)))
    diff = np.abs(new - old)
    ok_ch = diff <= bound + tol
    ratios = diff / np.maximum(bound + tol, 1e-300)
    ws_fld_sse = (float(ws_field_rmse_u) ** 2 + float(ws_field_rmse_v) ** 2) * float(MT.DEN_UNIT)
    ws_old = float(ws_old); ws_new = float(ws_new)
    ws_bound = 2.0 * np.sqrt(max(ws_old, 0.0) * ws_fld_sse) + ws_fld_sse
    ws_tol = abs_rel_tol * max(1.0, abs(ws_old), abs(ws_new))
    ws_diff = abs(ws_new - ws_old)
    ws_ok = bool(ws_diff <= ws_bound + ws_tol)
    ok = bool(int(field_main_exceedances) <= int(max_main) and bool(np.all(ok_ch)) and ws_ok)
    return {"ok": ok, "field_main_exceedances": int(field_main_exceedances), "max_main": int(max_main),
            "n_channels_ok": int(ok_ch.sum()), "n_channels": int(ok_ch.size),
            "max_cauchy_excess_ratio": float(ratios.max()) if ratios.size else 0.0,
            "ws10_ok": ws_ok, "ws10_abs_diff": float(ws_diff), "ws10_bound": float(ws_bound + ws_tol),
            "ws10_excess_ratio": float(ws_diff / max(ws_bound + ws_tol, 1e-300))}


def anchor_archived_bitwise(new_sse, old_sse, new_ws10: float | None = None, old_ws10: float | None = None) -> dict:
    new = np.asarray(new_sse, dtype=np.float64); old = np.asarray(old_sse, dtype=np.float64)
    if new.shape != old.shape:
        raise ValueError(f"SSE shape differs: {new.shape} vs {old.shape}")
    sse_bit = bool(np.array_equal(new, old))
    ws_bit = True if old_ws10 is None else bool(new_ws10 is not None and float(new_ws10) == float(old_ws10))
    return {"ok": bool(sse_bit and ws_bit), "sse_bitwise_equal": sse_bit, "ws10_bitwise_equal": ws_bit,
            "max_abs_diff": float(np.max(np.abs(new - old))) if new.size else 0.0}
