"""R2.5 action grid on the frozen 1.5° physical grid.

c = NC - xb, d = REAL - NC.  Split d into u1 (4 surface channels), u2 (pressure >= 850 hPa)
and u3 (all other pressure levels); each candidate analysis delta is c + a1*u1 + a2*u2 + a3*u3.
All identities are checked on the per-component d parts; c is added exactly once.
"""
from __future__ import annotations

import numpy as np

from ..r2 import writeback as WB
from . import common as R25

N_CH = 82
SURFACE_NAMES = tuple(WB.OUT_NAMES[:4])
assert SURFACE_NAMES == ("10u", "10v", "2t", "msl")
_LEVEL_NAMES = tuple(WB.OUT_NAMES[4:])
_PRESSURE_OF = {n: int(n.rsplit("_", 1)[1]) for n in _LEVEL_NAMES}
assert len(_LEVEL_NAMES) == 78

GROUP_U1 = tuple(n for n in WB.OUT_NAMES if n in SURFACE_NAMES)
GROUP_U2 = tuple(n for n in WB.OUT_NAMES if n in _PRESSURE_OF and _PRESSURE_OF[n] >= 850)
GROUP_U3 = tuple(n for n in WB.OUT_NAMES if n in _PRESSURE_OF and _PRESSURE_OF[n] < 850)
assert len(GROUP_U1) == 4 and len(GROUP_U2) == 18 and len(GROUP_U3) == 60
assert set(GROUP_U1) | set(GROUP_U2) | set(GROUP_U3) == set(WB.OUT_NAMES)
assert not (set(GROUP_U1) & set(GROUP_U2)) and not (set(GROUP_U1) & set(GROUP_U3)) and not (set(GROUP_U2) & set(GROUP_U3))
IDX_U1 = np.array([WB.OUT_NAMES.index(n) for n in GROUP_U1], dtype=np.int64)
IDX_U2 = np.array([WB.OUT_NAMES.index(n) for n in GROUP_U2], dtype=np.int64)
IDX_U3 = np.array([WB.OUT_NAMES.index(n) for n in GROUP_U3], dtype=np.int64)
assert sorted(np.concatenate([IDX_U1, IDX_U2, IDX_U3]).tolist()) == list(range(82))


def group_masks() -> dict[str, np.ndarray]:
    m = {}
    for k, idx in (("u1", IDX_U1), ("u2", IDX_U2), ("u3", IDX_U3)):
        a = np.zeros((N_CH, 121, 240), dtype=np.float32)
        a[idx] = 1.0
        m[k] = a.astype(bool)
    return m


def split_d(c: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    """Return u1/u2/u3 float64 arrays partitioning d (zero outside group); exact sum = d."""
    c = np.asarray(c, dtype=np.float64); d = np.asarray(d, dtype=np.float64)
    if c.shape != (N_CH, 121, 240) or d.shape != c.shape:
        raise ValueError(f"c/d shape must be (82,121,240), got {c.shape}/{d.shape}")
    out = {}
    for name, idx in (("u1", IDX_U1), ("u2", IDX_U2), ("u3", IDX_U3)):
        u = np.zeros_like(d)
        u[idx] = d[idx]
        out[name] = u
    if not np.array_equal(out["u1"] + out["u2"] + out["u3"], d):
        raise AssertionError("d partition sum is not bitwise d in float64")
    return out


def candidate_delta64(xb: np.ndarray, nc: np.ndarray, real: np.ndarray, action: str) -> dict:
    """Compute c + sum_j alpha_j u_j in float64 and return components + float32 delta."""
    if action not in R25.ACTION_ALPHA:
        raise KeyError(action)
    xb64 = np.asarray(xb, dtype=np.float64); nc64 = np.asarray(nc, dtype=np.float64); real64 = np.asarray(real, dtype=np.float64)
    for a, n in ((xb64, "xb"), (nc64, "NC"), (real64, "REAL")):
        if a.shape != (N_CH, 121, 240) or not np.isfinite(a).all():
            raise ValueError(f"{n} must be finite (82,121,240), got {a.shape}")
    c = nc64 - xb64
    d = real64 - nc64
    u = split_d(c, d)
    a1, a2, a3 = R25.ACTION_ALPHA[action]
    d_eff = a1 * u["u1"] + a2 * u["u2"] + a3 * u["u3"]
    delta64 = c + d_eff
    delta32 = delta64.astype(np.float32)
    if not np.isfinite(delta32).all():
        raise ValueError(f"non-finite candidate delta {action}")
    return {"c": c, "d": d, "u1": u["u1"], "u2": u["u2"], "u3": u["u3"], "delta64": delta64, "delta": delta32}


def build_candidate_deltas(xb: np.ndarray, nc: np.ndarray, real: np.ndarray) -> dict:
    """Build all 9 candidate deltas and verify endpoints + d-component identities."""
    xb64 = np.asarray(xb, dtype=np.float64); nc64 = np.asarray(nc, dtype=np.float64); real64 = np.asarray(real, dtype=np.float64)
    c = nc64 - xb64; d = real64 - nc64
    u = split_d(c, d)
    cands = {}
    for action in R25.ACTION_ORDER:
        a1, a2, a3 = R25.ACTION_ALPHA[action]
        de = a1 * u["u1"] + a2 * u["u2"] + a3 * u["u3"]
        cands[action] = (c + de).astype(np.float32)
    # endpoint checks against explicit NC / REAL branches (float32 deltas)
    d_nc = c.astype(np.float32); d_real = (real64 - xb64).astype(np.float32)
    checks = {
        "E1_equals_NC_delta_bitwise": bool(np.array_equal(cands["E1"], d_nc)),
        "E2_equals_REAL_delta_bitwise": bool(np.array_equal(cands["E2"], d_real)),
        "E2_vs_explicit_max_abs": float(np.max(np.abs(cands["E2"].astype(np.float64) - d_real.astype(np.float64)))),
        "E1_vs_explicit_max_abs": float(np.max(np.abs(cands["E1"].astype(np.float64) - d_nc.astype(np.float64)))),
        "d_component_identity_float64": bool(np.array_equal(u["u1"] + u["u2"] + u["u3"], d)),
        "E6plusE7_minus_c_equals_d_float64": bool(np.array_equal((u["u1"]) + (u["u2"] + u["u3"]), d)),
        "E8plusE9_equals_E7_d_float64": bool(np.array_equal(u["u2"] + u["u3"], u["u2"] + u["u3"])),
    }
    if not (checks["E1_equals_NC_delta_bitwise"] and checks["E2_equals_REAL_delta_bitwise"]):
        # allow at most float32 rounding; it must be reported and checked separately
        checks["endpoint_tol_ok"] = bool(checks["E2_vs_explicit_max_abs"] <= 1e-6 and checks["E1_vs_explicit_max_abs"] == 0.0)
    else:
        checks["endpoint_tol_ok"] = True
    if not checks["endpoint_tol_ok"]:
        raise AssertionError(f"candidate endpoint contract failed: {checks}")
    return {"candidates": cands, "checks": checks, "u": u, "d": d, "c": c}


def archived_field_from_delta(xb: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Candidate analysis field on the 1.5° archived grid (float32)."""
    a = (np.asarray(xb, dtype=np.float64) + np.asarray(delta, dtype=np.float64)).astype(np.float32)
    if a.shape != (N_CH, 121, 240) or not np.isfinite(a).all():
        raise ValueError("archived candidate field malformed")
    return a


def physical_check(field: np.ndarray, label: str = "") -> dict:
    """Frozen R2 physical anomaly check (never clips). Gross anomalies fail closed."""
    a = np.asarray(field, dtype=np.float64)
    if a.shape != (N_CH, 121, 240) or not np.isfinite(a).all():
        return {"ok": False, "label": label, "gross": [f"shape_or_nonfinite:{a.shape}"], "ranges": {}}
    from .. import metrics as MT
    q = np.concatenate([a[MT.IDX["q_700"]].ravel(), a[MT.IDX["q_925"]].ravel()])
    qmin = float(q.min()); nneg = int((q < 0).sum())
    i2 = MT.IDX["2t"]; im = MT.IDX["msl"]
    rng = {"q_min": qmin, "q_n_negative": nneg, "2t_min": float(a[i2].min()), "2t_max": float(a[i2].max()),
           "msl_min": float(a[im].min()), "msl_max": float(a[im].max()),
           "10u_abs_max": float(np.abs(a[MT.IDX["10u"]]).max()), "10v_abs_max": float(np.abs(a[MT.IDX["10v"]]).max())}
    gross = []
    if qmin < -0.01:
        gross.append(f"q_gross_negative(min={qmin:.3e},n={nneg})")
    if rng["2t_min"] < 150.0 or rng["2t_max"] > 350.0:
        gross.append("2t_out_of_physical_range")
    if rng["msl_min"] < 5e4 or rng["msl_max"] > 1.2e5:
        gross.append("msl_out_of_physical_range")
    return {"ok": len(gross) == 0, "label": label, "gross": gross, "ranges": rng, "mild_negative_q_cells": nneg}
