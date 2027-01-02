"""R3.0 frozen features (plan §3): time features T, increment-difference features D and their combinations.

Every quantity on the 1.5° physical grid (82, 121, 240) in the channel's native unit (K, Pa, m s⁻¹, m² s⁻², kg kg⁻¹, Pa s⁻¹):
d = REAL − NC, m = META − NC, r = REAL −META  (candidate analysis *deltas* = analysis − background of the R2.5 write-back, so
xb cancels in every difference).  Per channel c the cos-lat weighted RMS  sqrt(Σ_g cosφ_g · f_c(g)² / DEN_UNIT)  is divided by the
frozen decade physical σ_c (R2.5 82-channel std contract) and averaged with equal weight inside each group
u1 = 4 surface, u2 = 6 variables × {850, 925, 1000} hPa, u3 = the remaining 10 levels.  Different physical units are therefore never
summed.  Nine D features + four T features (sin/cos of month and UTC hour); no sample id, fold or seed is a feature.
"""
from __future__ import annotations

import numpy as np

from . import common as RX
from ..r2_5 import actions as AC
from .. import metrics as MT

IDX_U1, IDX_U2, IDX_U3 = AC.IDX_U1, AC.IDX_U2, AC.IDX_U3
GROUP_IDX = {"u1": IDX_U1, "u2": IDX_U2, "u3": IDX_U3}
GROUP_OF_ACTION = {"E1": (), "E2": ("u1", "u2", "u3"), "E4": ("u1", "u2", "u3"), "E5": ("u1", "u2", "u3"), "E6": ("u1",),
                   "E7": ("u2", "u3"), "E8": ("u2",), "E9": ("u3",), "P3": ("u1", "u2")}
LAT_W = np.asarray(MT.LAT_W, dtype=np.float64)             # [121] cos(lat) clipped ≥ 0, lat 90 → −90
DEN_UNIT = float(MT.DEN_UNIT)
EPS32 = float(np.finfo(np.float32).eps); EPS64 = float(np.finfo(np.float64).eps)


def time_features(months, hours) -> tuple[np.ndarray, dict]:
    """[sin, cos] of angle 2π(month−1)/12 and 2π·hour/24 → (n, 4); order sin_month, cos_month, sin_hour, cos_hour."""
    months = np.asarray(months); hours = np.asarray(hours)
    if months.shape != hours.shape or months.ndim != 1:
        raise ValueError("months/hours must be 1-D of equal length")
    if not (np.isin(months, np.arange(1, 13)).all() and np.isin(hours, (0, 6, 12, 18)).all()):
        raise ValueError("months must be 1..12 and hours one of 0/6/12/18")
    am = 2.0 * np.pi * (months - 1) / 12.0; ah = 2.0 * np.pi * hours / 24.0
    X = np.stack([np.sin(am), np.cos(am), np.sin(ah), np.cos(ah)], axis=1).astype(np.float64)
    return X, {"angles": "2π(month−1)/12, 2π·hour/24", "names": list(RX.TIME_NAMES), "shape": list(X.shape)}


def channel_rms(field: np.ndarray) -> np.ndarray:
    """cos-lat weighted RMS per channel on the global 1.5° grid: sqrt(Σ_g cosφ_g f_c(g)² / DEN_UNIT) → [82] (native unit)."""
    f = np.asarray(field, dtype=np.float64)
    if f.shape != (RX.N_CH, RX.N_LAT, RX.N_LON) or not np.isfinite(f).all():
        raise ValueError(f"field must be finite (82,121,240), got {f.shape}")
    return np.sqrt((LAT_W[:, None] * (f * f)).sum(axis=(1, 2)) / DEN_UNIT)


def group_scalar(rms: np.ndarray, std: np.ndarray, idx: np.ndarray) -> float:
    """Equal-weight mean over the group's channels of RMS_c / σ_c (dimensionless)."""
    std = np.asarray(std, dtype=np.float64)
    if std.shape != (RX.N_CH,) or not (std > 0).all():
        raise ValueError("frozen physical std must be 82 positive values")
    return float(np.mean(np.asarray(rms, dtype=np.float64)[idx] / std[idx]))


def _f32_tol(*arrays: np.ndarray) -> np.ndarray:
    """Per-channel float32 rounding scale: 8·eps32·max|value| over the channel and the given arrays → [82]."""
    m = np.zeros(RX.N_CH)
    for a in arrays:
        m = np.maximum(m, np.abs(np.asarray(a, dtype=np.float64)).reshape(RX.N_CH, -1).max(axis=1))
    return 8.0 * EPS32 * m


def check_candidate_identities(arrays: dict[str, np.ndarray]) -> dict:
    """Verify the stored R2.5 candidate deltas against the frozen action grid read-only (float32 storage tolerances).

    Within an action's support groups the stored delta equals REAL bitwise (same float64 sum cast once); outside it equals NC
    bitwise; E4/E5 equal NC + 0.5·d / NC + 2·d within float32 rounding; d = m + r within float64 rounding; 850 hPa lies in u2 and
    700 hPa in u3; four surface channels in u1.
    """
    for k in RX.NPZ_KEYS:
        a = arrays.get(k)
        if a is None or a.shape != (RX.N_CH, RX.N_LAT, RX.N_LON) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"candidate array {k} malformed")
    NC, META, REAL = (np.asarray(arrays[k], dtype=np.float64) for k in ("NC", "META", "REAL"))
    d = REAL - NC; m = META - NC; r = REAL - META
    inside = {k: np.zeros(RX.N_CH, dtype=bool) for k in GROUP_IDX}
    for k, idx in GROUP_IDX.items():
        inside[k][idx] = True
    support = {a: np.logical_or.reduce([inside[g] for g in gs]) if gs else np.zeros(RX.N_CH, dtype=bool) for a, gs in GROUP_OF_ACTION.items()}
    checks = {}
    # bitwise identities on / off the support
    for act in ("E6", "E7", "E8", "E9", "P3"):
        st = arrays[act]
        checks[f"{act}_eq_REAL_on_support_bitwise"] = bool(np.array_equal(st[support[act]], arrays["REAL"][support[act]]))
        checks[f"{act}_eq_NC_off_support_bitwise"] = bool(np.array_equal(st[~support[act]], arrays["NC"][~support[act]]))
    # 850 / 700 membership and surface membership (by channel index, read from the frozen action module)
    from ...dataset_v2.plan_e import common as C
    names = list(C.CHANNELS_SHORT)
    checks["surface_channels_in_u1"] = sorted(names[i] for i in IDX_U1) == ["10u", "10v", "2t", "msl"]
    checks["850_in_u2_700_in_u3"] = all(names.index(f"{v}_850") in set(IDX_U2.tolist()) and names.index(f"{v}_700") in set(IDX_U3.tolist())
                                        for v in ("z", "u", "v", "t", "q", "w"))
    checks["groups_partition_82"] = sorted(np.concatenate([IDX_U1, IDX_U2, IDX_U3]).tolist()) == list(range(82))
    # E4 / E5 amplitude combinations within float32 rounding
    for act, alpha in (("E4", 0.5), ("E5", 2.0)):
        rec = NC + alpha * d; st = np.asarray(arrays[act], dtype=np.float64)
        tol = _f32_tol(arrays["NC"], arrays["REAL"], arrays[act]); diff = np.abs(st - rec)
        checks[f"{act}_max_abs_diff_vs_NC_plus_{alpha}d"] = float(diff.max())
        checks[f"{act}_within_f32_rounding"] = bool((diff <= tol[:, None, None]).all())
        checks[f"{act}_max_ratio_to_f32_tol"] = float((diff / np.maximum(tol, 1e-300)[:, None, None]).max())
    # d = m + r within float64 rounding
    tol64 = 4.0 * EPS64 * np.maximum(np.maximum(np.abs(REAL), np.abs(NC)), np.abs(META)).reshape(RX.N_CH, -1).max(axis=1)
    diff64 = np.abs(d - (m + r))
    checks["d_eq_m_plus_r_within_f64"] = bool((diff64 <= tol64[:, None, None]).all())
    checks["d_eq_m_plus_r_max_abs"] = float(diff64.max())
    checks["ok"] = bool(all(v for k, v in checks.items() if k.endswith("bitwise") or k.startswith("surface") or k.startswith("850") or k.startswith("groups")
                            or k.endswith("within_f32_rounding") or k == "d_eq_m_plus_r_within_f64"))
    return checks


def diff_features(arrays: dict[str, np.ndarray], std: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (D[9] in order d_u1,d_u2,d_u3,m_u1,m_u2,m_u3,r_u1,r_u2,r_u3; per-channel rms[3,82]; checks)."""
    checks = check_candidate_identities(arrays)
    if not checks["ok"]:
        raise ValueError(f"candidate identities failed: {checks}")
    NC, META, REAL = (np.asarray(arrays[k], dtype=np.float64) for k in ("NC", "META", "REAL"))
    fields = {"d": REAL - NC, "m": META - NC, "r": REAL - META}
    rms = np.stack([channel_rms(fields[f]) for f in RX.DIFF_FIELDS], axis=0)        # [3,82]
    D = np.array([group_scalar(rms[j], std, GROUP_IDX[g]) for j, f in enumerate(RX.DIFF_FIELDS) for g, _ in RX.GROUPS], dtype=np.float64)
    if D.shape != (9,) or not np.isfinite(D).all():
        raise ValueError("D features malformed")
    return D, rms, checks


def feature_names(fs: str) -> tuple[str, ...]:
    return tuple(RX.FEATURE_SETS[fs])


def assemble(XT: np.ndarray, D: np.ndarray) -> dict[str, np.ndarray]:
    """XT[..., 4] time features, D[..., 9] → dict of T (4), Td (7: T + d_u1,d_u2,d_u3) and TD (13)."""
    XT = np.asarray(XT, dtype=np.float64); D = np.asarray(D, dtype=np.float64)
    if XT.shape[-1] != 4 or D.shape[-1] != 9 or XT.shape[:-1] != D.shape[:-1]:
        raise ValueError(f"shape mismatch XT {XT.shape} D {D.shape}")
    return {"T": XT, "Td": np.concatenate([XT, D[..., 0:3]], axis=-1), "TD": np.concatenate([XT, D], axis=-1)}


META_INFERENCE_DEPENDENCY = {"T": [], "Td": [], "TD": ["META"]}     # TD needs the META arm (m, r) at inference time
