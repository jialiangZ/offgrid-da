"""R2-ext streaming mechanism arithmetic (plan E3): for e = REF − ERA5, d = REAL − REF,
SSE_REF − SSE_REAL = −2⟨e,d⟩_w − ||d||²_w per cycle / lead / component / region.
Scalars use one channel; WV850 uses paired u/v components with one vector sum.  Pure float64 numpy helpers
used by the streaming scorer and device-independent tests (analytic identity + wrong-sign / missing-norm counterexamples).
"""
from __future__ import annotations

import numpy as np

from ...dataset_v2.plan_e import common as C

# selected physical components; vector pairs are summed over their paired channels (no 0.5)
COMPONENTS = (
    ("T2M", ("2t",)),
    ("Z500", ("z_500",)),
    ("MSLP", ("msl",)),
    ("WV850", ("u_850", "v_850")),
    ("T850", ("t_850",)),
    ("Q700", ("q_700",)),
)
REGIONS = ("global", "land", "ocean")


def component_sse(component: tuple[str, tuple[str, ...]], pred: np.ndarray, target: np.ndarray,
                  weight: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Per-channel/vector SSE on [C,121,240] float32 with weight broadcastable to [1,121,240] and optional [121,240] mask."""
    chs = component[1]
    out = 0
    for ch in chs:
        i = C.CHANNELS_SHORT.index(ch)
        d = pred[i].astype(np.float64) - target[i].astype(np.float64)
        term = d * d * weight
        if mask is not None:
            term = term * mask
        out = out + term.sum()
    return np.asarray(out, dtype=np.float64)


def mechanism_components(ref: np.ndarray, real: np.ndarray, target: np.ndarray, weight: np.ndarray,
                         masks: dict[str, np.ndarray], den: dict[str, float], *, comparison: str = "META_vs_REAL") -> list[dict]:
    """Compute component rows for one cycle/lead and all selected regions.  ``masks`` has global/land/ocean bool [121,240].
    ``den`` is sum(weight*mask) per region (scalar cos-lat area).  All arrays float32 [82,121,240]; arithmetic float64.
    """
    rows = []
    for name, chs in COMPONENTS:
        for region in REGIONS:
            mask = masks[region]
            idxs = [C.CHANNELS_SHORT.index(ch) for ch in chs]
            e = {ch: ref[C.CHANNELS_SHORT.index(ch)].astype(np.float64) - target[C.CHANNELS_SHORT.index(ch)].astype(np.float64) for ch in chs}
            d = {ch: real[C.CHANNELS_SHORT.index(ch)].astype(np.float64) - ref[C.CHANNELS_SHORT.index(ch)].astype(np.float64) for ch in chs}
            wm = weight * mask
            sse_ref = float(sum((e[ch] ** 2 * wm).sum() for ch in chs))
            sse_real = float(sum(((e[ch] + d[ch]) ** 2 * wm).sum() for ch in chs))
            sse_actual_diff = sse_ref - sse_real
            ed = float(sum((e[ch] * d[ch] * wm).sum() for ch in chs))
            dd = float(sum((d[ch] ** 2 * wm).sum() for ch in chs))
            recomputed = -2.0 * ed - dd
            scale = max(1.0, abs(sse_ref), abs(sse_real))
            identity_abs_diff = abs(sse_actual_diff - recomputed)
            identity_ok = bool(identity_abs_diff <= 1e-9 * scale)
            den_r = float(den[region])
            if den_r <= 0:
                raise ValueError(f"non-positive denominator for region {region}")
            norm = float(np.sqrt(max(0.0, dd * sse_ref)))
            cos = float(-ed / norm) if norm > 0 and dd > 0 and sse_ref > 0 else None
            rows.append({
                "comparison": comparison, "component": name, "channels": list(chs), "region": region,
                "sse_ref": sse_ref, "sse_real": sse_real, "sse_diff_actual": sse_actual_diff,
                "part_ed": -2.0 * ed, "part_dd": -dd, "sse_diff_recomputed": recomputed,
                "identity_abs_diff": identity_abs_diff, "identity_ok": identity_ok,
                "sse_diff_over_den": sse_actual_diff / den_r, "part_ed_over_den": (-2.0 * ed) / den_r, "part_dd_over_den": (-dd) / den_r,
                "e_rms": float(np.sqrt(sse_ref / den_r)), "d_rms": float(np.sqrt(dd / den_r)),
                "cos_d_vs_minus_e": cos, "d_zero_norm": bool(dd == 0.0), "den": den_r,
            })
    return rows
