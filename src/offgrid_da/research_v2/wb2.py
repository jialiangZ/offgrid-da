"""WeatherBench-2-style headline metrics on the pooled cos-lat SSE (docs/AI4DA_EVALUATION_METRICS.md §1–§2).

Seven headline quantities — Z500 (``z_500``, m²/s²), T850 (``t_850``, K), T2M (``2t``, K), WS10 (the 10 m speed modulus
sqrt(10u² + 10v²) at EVERY grid point, m/s), MSLP (``msl``, Pa), Q700 (``q_700``, kg/kg) and WV850 (the WB2 wind-vector RMSE of
``u_850`` / ``v_850``, m/s).  Every scalar RMSE pools the float64 cos-lat SSE over cycles and grid points with ONE denominator and takes
a single square root afterwards; no J normalisation and no group weights are applied.

WS10 is a non-linear function of the PAIRED U / V grids.  It is only ever read from its own saved per-point speed-modulus SSE (the
optional ``sse_extra.ws10`` of a per-cycle record / ``physical_rmse_extra.ws10`` of the summary); the U / V component SSE do not determine it —
two fields with identical component SSE can have speed errors 0 and 6 m/s (tests/test_research_v2_wb2.py).  Without a saved speed SSE the status is
``NOT_COMPUTABLE_FROM_SAVED_SSE``; sqrt(RMSE_u² + RMSE_v²) and its /sqrt(2) variant are never reported as WS10.
WV850 = sqrt((SSE_u + SSE_v) / D) under the common denominator — no factor 0.5 (``metrics.wind_vector_rmse`` is a different component-mean
RMS kept unchanged for its historical callers).

Bootstrap: ``circular_block_resamples`` is the preregistered decide() sampler (``research_v2_r1b_fix_score._resamples``: random start days,
blocks of L consecutive days mod n_days, 5,000 draws @ seed 20261223).  The same day blocks are applied to every arm, variable and
comparison, so the gains stay paired; SSE and denominator are pooled first, the square root is taken afterwards.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

from . import metrics as MT
from ..dataset_v2.plan_e import common as C

G_STD = 9.80665                                   # m/s², standard gravity: geopotential (m²/s²) → geopotential height (gpm), a reporting conversion only
WS10_MISSING = "NOT_COMPUTABLE_FROM_SAVED_SSE"
N_CHANNELS = len(MT.IDX)

# name → (channels whose cos-lat SSE are summed, native unit, definition)
SEVEN = {
    "Z500": (("z_500",), "m2/s2", "geopotential at 500 hPa"),
    "T850": (("t_850",), "K", "temperature at 850 hPa"),
    "T2M": (("2t",), "K", "2 m temperature"),
    "WS10": (("10u", "10v"), "m/s", "10 m wind speed modulus sqrt(u²+v²) at every grid point — read from its own saved SSE, never from the components"),
    "MSLP": (("msl",), "Pa", "mean sea-level pressure"),
    "Q700": (("q_700",), "kg/kg", "specific humidity at 700 hPa"),
    "WV850": (("u_850", "v_850"), "m/s", "850 hPa wind-vector RMSE sqrt((SSE_u + SSE_v)/D), no 0.5"),
}
for _chs in SEVEN.values():
    for _c in _chs[0]:
        assert _c in MT.IDX, _c
# reporting conversions (the same factor for every arm and the truth; gains are invariant to them)
DISPLAY = {"Z500": ("gpm", 1.0 / G_STD), "T850": ("K", 1.0), "T2M": ("K", 1.0), "WS10": ("m/s", 1.0), "MSLP": ("hPa", 1e-2), "Q700": ("g/kg", 1e3), "WV850": ("m/s", 1.0)}
assert set(DISPLAY) == set(SEVEN) and all(C.CHANNEL_UNITS[c] == SEVEN[m][1] for m in SEVEN for c in SEVEN[m][0])


# ---------------------------------------------------------------------------------------------- definitions
def scalar_rmse(sse, den: float) -> float:
    """sqrt(Σ cosφ·e² / Σ cosφ): the SSE is pooled in float64 first, ONE square root afterwards; a non-positive denominator is refused."""
    den = float(den)
    if not den > 0.0:
        raise ValueError(f"non-positive denominator {den!r}")
    return math.sqrt(float(np.sum(np.asarray(sse, dtype=np.float64))) / den)


def wind_vector_rmse_wb2(sse_u, sse_v, den: float) -> float:
    """WB2 deterministic wind-vector RMSE sqrt((SSE_u + SSE_v) / D); equals sqrt(RMSE_u² + RMSE_v²) only because both share the denominator D."""
    return scalar_rmse(np.asarray(sse_u, dtype=np.float64) + np.asarray(sse_v, dtype=np.float64), den)


def speed_sse(u_p, v_p, u_t, v_t, latw) -> np.ndarray:
    """Per-point speed-modulus SSE, cos-lat weighted: Σ_g a_g (sqrt(u_p² + v_p²) − sqrt(u_t² + v_t²))² over the two trailing grid axes of
    [..., 121, 240] arrays (``latw`` broadcastable to the grid).  The modulus is taken BEFORE the subtraction — the defining property of WS10."""
    u_p, v_p, u_t, v_t = (np.asarray(a, dtype=np.float64) for a in (u_p, v_p, u_t, v_t))
    e = np.sqrt(u_p * u_p + v_p * v_p) - np.sqrt(u_t * u_t + v_t * v_t)
    return (e * e * latw).sum(axis=(-2, -1))


def gain_pct(rmse_new: float, rmse_ref: float) -> float:
    """100 × (RMSE_ref − RMSE_new) / RMSE_ref; positive = the new arm improves on the reference.  Fixed by argument name, never by sort order."""
    rmse_ref = float(rmse_ref)
    if not rmse_ref > 0.0:
        raise ValueError(f"non-positive reference RMSE {rmse_ref!r}")
    return 100.0 * (rmse_ref - float(rmse_new)) / rmse_ref


def circular_block_resamples(n_days: int, L: int, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """Circular block bootstrap over the day axis — the preregistered decide() sampler: n_blocks = ceil(n_days / L) random start days per draw,
    each followed by L − 1 consecutive days modulo n_days.  Returns (n_boot, n_blocks·L) day indices (block-major, as decide concatenates them)."""
    n_blocks = math.ceil(n_days / L)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    return ((starts[:, :, None] + np.arange(L)[None, None, :]) % n_days).reshape(n_boot, -1)


def summarize(a, lo: float = 2.5, hi: float = 97.5) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, lo)), "hi": float(np.percentile(a, hi)), "frac_le_0": float((a <= 0).mean()), "n": int(len(a))}


# ---------------------------------------------------------------------------------------------- alignment (the decide() contract)
def align_records(per: list[dict], arms, n_cycles: int, den_unit: float, year: int = 2021) -> tuple[list[str], dict, np.ndarray]:
    """Sort the per-cycle records by ``sample_id`` and refuse: duplicates, a wrong count, a cycle outside ``year``, a per-cycle denominator other
    than ``den_unit``, an arm with a missing / wrongly sized / non-finite / negative SSE.  Returns (ids, sse[arm] → (cycles, 82) float64,
    days → day-of-year index (cycles,))."""
    ids = [r["sample_id"] for r in per]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample_id in the per-cycle records")
    ids = sorted(ids)
    if len(ids) != n_cycles:
        raise ValueError(f"{len(ids)} cycles, expected {n_cycles}")
    rec = {r["sample_id"]: r for r in per}
    days = []
    for s in ids:
        d = dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        if d.year != year:
            raise ValueError(f"cycle {s} is outside {year}")
        days.append((d - dt.date(year, 1, 1)).days)
    sse = {}
    for k in arms:
        rows = []
        for s in ids:
            r = rec[s]
            if float(r["den"]) != float(den_unit):
                raise ValueError(f"per-cycle denominator of {s} is {r['den']!r}, expected the common {den_unit!r}")
            rows.append(r["sse"][k])
        try:
            arr = np.asarray(rows, dtype=np.float64)
        except ValueError as exc:                                   # inhomogeneous rows (a wrong channel count) — still a contract violation
            raise ValueError(f"arm {k}: SSE must be finite, non-negative and (cycles, {N_CHANNELS}); inhomogeneous rows ({exc})") from exc
        if arr.shape != (n_cycles, N_CHANNELS) or not np.isfinite(arr).all() or (arr < 0).any():
            raise ValueError(f"arm {k}: SSE must be finite, non-negative and (cycles, {N_CHANNELS}); got {arr.shape}")
        sse[k] = arr
    return ids, sse, np.asarray(days, dtype=np.int64)


def index_sets(days: np.ndarray, n_days: int, resamples: np.ndarray) -> list[np.ndarray]:
    """Cycle indices of every resample: the cycles of its selected days in block order (exactly how decide() concatenates them)."""
    day_idx = [np.flatnonzero(days == d) for d in range(n_days)]
    return [np.concatenate([day_idx[d] for d in dsel]) for dsel in resamples]


# ---------------------------------------------------------------------------------------------- the seven table
def headline_rmse(fin: dict, sse: dict, den: float, arms) -> dict:
    """Physical RMSE of the seven headline quantities per arm from TWO independent paths that must agree to 1e-12 relative:
    (a) the F3 pass's own ``physical_rmse_by_channel`` (its accumulated float64 SSE) and (b) the pooled per-cycle SSE of the jsonl records.
    WS10 is read from the optional speed-modulus SSE keys; with neither key present its status is NOT_COMPUTABLE_FROM_SAVED_SSE; with only one
    of them the artefact is inconsistent and refused."""
    out = {}
    for m, (chs, unit, definition) in SEVEN.items():
        ix = [MT.IDX[c] for c in chs]
        if m == "WS10":
            # the component SSE cannot determine the speed-modulus SSE; headline_from_records() fills the row only from saved speed SSE
            row = {"unit": unit, "channels": list(chs), "definition": definition, "status": WS10_MISSING, "rmse": None,
                   "note": "only the 10u / 10v component SSE were saved; the per-point speed modulus needs the paired U/V grids — NOT approximated from the components"}
            if (fin.get("physical_rmse_extra") or {}).get("ws10") is not None:
                row["status"] = "SUMMARY_ONLY_NEEDS_PER_CYCLE_SPEED_SSE"
            out[m] = row
            continue
        row = {"unit": unit, "channels": list(chs), "definition": definition, "status": "COMPUTED", "path_a": {}, "path_b": {}, "rmse": {}}
        for k in arms:
            r = fin["physical_rmse_by_channel"][k]
            if len(ix) == 1:
                pa = float(r[chs[0]]); pb = scalar_rmse(sse[k][:, ix[0]], den)
            else:
                pa = math.sqrt(sum(float(r[c]) ** 2 for c in chs)); pb = wind_vector_rmse_wb2(sse[k][:, ix[0]], sse[k][:, ix[1]], den)
            if not math.isclose(pa, pb, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"{m}/{k}: summary RMSE {pa!r} and pooled per-cycle RMSE {pb!r} disagree (rel {abs(pa - pb) / pb:.3e})")
            row["path_a"][k] = pa; row["path_b"][k] = pb; row["rmse"][k] = pb
        row["max_rel_diff_paths"] = max(abs(row["path_a"][k] - row["path_b"][k]) / row["path_b"][k] for k in arms)
        out[m] = row
    return out


def headline_from_records(fin: dict, per: list[dict], arms, n_cycles: int, den_unit: float, year: int = 2021) -> dict:
    """align_records + the WS10 speed-SSE check + headline_rmse.  WS10 is computed only when EVERY record carries ``sse_extra.ws10[arm]`` for every arm
    AND the summary carries ``physical_rmse_extra.ws10[arm]``; the two paths must then agree like the other six."""
    ids, sse, days = align_records(per, arms, n_cycles, den_unit, year)
    order = sorted(per, key=lambda r: r["sample_id"])
    per_has = all(k in (r.get("sse_extra") or {}).get("ws10", {}) for r in order for k in arms)
    fin_has = all(k in (fin.get("physical_rmse_extra") or {}).get("ws10", {}) for k in arms)
    if per_has != fin_has:
        raise ValueError("WS10: the summary and the per-cycle speed-modulus SSE must both be present or both be absent")
    table = headline_rmse(fin, sse, float(n_cycles) * float(den_unit), arms)
    if per_has:
        row = table["WS10"]; den = float(n_cycles) * float(den_unit); row["path_a"] = {}; row["path_b"] = {}; row["rmse"] = {}
        for k in arms:
            pa = float(fin["physical_rmse_extra"]["ws10"][k]); pb = scalar_rmse([float(r["sse_extra"]["ws10"][k]) for r in order], den)
            if not math.isclose(pa, pb, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(f"WS10/{k}: summary RMSE {pa!r} and pooled per-cycle RMSE {pb!r} disagree")
            row["path_a"][k] = pa; row["path_b"][k] = pb; row["rmse"][k] = pb
        row["status"] = "COMPUTED"; row["note"] = "per-point speed-modulus SSE saved by the evaluation pass (sse_extra.ws10)"
        row["max_rel_diff_paths"] = max(abs(row["path_a"][k] - row["path_b"][k]) / row["path_b"][k] for k in arms)
    return {"ids": ids, "days": days, "sse": sse, "table": table, "ws10_per_cycle_sse_present": per_has, "ws10_summary_present": fin_has}


# ---------------------------------------------------------------------------------------------- bootstrap
def metric_gain_series(sse_new: np.ndarray, sse_ref: np.ndarray, idx_sets: list[np.ndarray], den_unit: float, chs) -> np.ndarray:
    """Per resample: both arms' RMSE from the pooled SSE over the SAME selected cycles and the SAME denominator, then gain% = 100 (ref − new)/ref.
    ``chs``: channel names whose cos-lat SSE are summed (one for a scalar, u+v for a wind vector); ``"ws10"``: the per-cycle speed-modulus SSE (1-D arrays,
    ``sse_extra.ws10`` of the records)."""
    if chs == "ws10":
        return sse1d_gain_series(sse_new, sse_ref, idx_sets, den_unit)
    ix = [MT.IDX[c] for c in chs]
    out = np.empty(len(idx_sets), dtype=np.float64)
    for i, idx in enumerate(idx_sets):
        den = len(idx) * float(den_unit)
        out[i] = gain_pct(scalar_rmse(sse_new[idx][:, ix].sum(axis=1), den), scalar_rmse(sse_ref[idx][:, ix].sum(axis=1), den))
    return out


def sse1d_gain_series(sse_new: np.ndarray, sse_ref: np.ndarray, idx_sets: list[np.ndarray], den_unit: float) -> np.ndarray:
    """The same paired gain for a quantity whose per-cycle SSE is one number (WS10's per-point speed-modulus SSE): pooled over the selected cycles, one denominator."""
    sse_new = np.asarray(sse_new, dtype=np.float64); sse_ref = np.asarray(sse_ref, dtype=np.float64); out = np.empty(len(idx_sets), dtype=np.float64)
    for i, idx in enumerate(idx_sets):
        den = len(idx) * float(den_unit)
        out[i] = gain_pct(scalar_rmse(sse_new[idx], den), scalar_rmse(sse_ref[idx], den))
    return out


def j_gain_series(sse_new: np.ndarray, sse_ref: np.ndarray, idx_sets: list[np.ndarray], den_unit: float, weights, std) -> np.ndarray:
    """The preregistered J (``metrics.score_from_sse``) gain of every resample — the exact decide() formula, used to prove the day blocks are the same."""
    out = np.empty(len(idx_sets), dtype=np.float64)
    for i, idx in enumerate(idx_sets):
        den = len(idx) * float(den_unit)
        jn = MT.score_from_sse(sse_new[idx].sum(0), den, weights, std); jr = MT.score_from_sse(sse_ref[idx].sum(0), den, weights, std)
        out[i] = 100.0 * (jr - jn) / jr
    return out


def headline_gains(table: dict, sse: dict, idxs_by_block: dict, pairs: dict, den_unit: float, primary=("REAL_vs_META", "REAL_vs_NC"), bonferroni=(1.25, 98.75), extra_sse: dict | None = None) -> tuple[dict, list[dict]]:
    """Paired relative gains of every COMPUTED headline metric: point estimate, a 95 % summary on every block length of ``idxs_by_block`` ({7: …, 3: …, 14: …})
    and a Bonferroni interval over the two ``primary`` comparisons on the main (first) block length.  Each comparison binds its OWN two arms by name — a
    sensitivity column that silently reused another comparison's arms is the counter-example in the tests.  ``extra_sse`` = {"ws10": {arm: per-cycle
    speed-modulus SSE (cycles,)}} serves WS10 (``sse[arm]`` carries channels only).  Returns (gains, flat rows for the CSV)."""
    blocks = list(idxs_by_block); main_L = blocks[0]
    extra_sse = extra_sse or {}
    gains, rows = {}, []
    for m, row in table.items():
        if row["status"] != "COMPUTED":
            continue
        chs = "ws10" if m == "WS10" else row["channels"]
        if m == "WS10" and not all(k in extra_sse.get("ws10", {}) for k in sse):
            raise ValueError("WS10 needs the per-cycle speed-modulus SSE of every arm (extra_sse['ws10'][arm])")
        src = extra_sse["ws10"] if m == "WS10" else sse
        g = {"unit": row["unit"], "channels": list(row["channels"])}
        g["point_pct"] = {p: gain_pct(row["rmse"][a], row["rmse"][b]) for p, (a, b) in pairs.items()}
        for L in blocks:
            g[f"block_{L}d"] = {p: summarize(metric_gain_series(src[a], src[b], idxs_by_block[L], den_unit, chs)) for p, (a, b) in pairs.items()}
        g["bonferroni"] = {"level": f"{bonferroni[1] - bonferroni[0]:g}%", "block_days": main_L,
                           "pairs": {p: summarize(metric_gain_series(src[pairs[p][0]], src[pairs[p][1]], idxs_by_block[main_L], den_unit, chs), *bonferroni) for p in primary}}
        gains[m] = g
        for p, (a, b) in pairs.items():
            r_ = {"metric": m, "unit": row["unit"], "comparison": p, "rmse_new": row["rmse"][a], "rmse_ref": row["rmse"][b], "gain_pct": g["point_pct"][p], "n_boot": g[f"block_{main_L}d"][p]["n"], "block_days": main_L}
            for L in blocks:
                s_ = g[f"block_{L}d"][p]
                r_.update({f"ci95_lo": s_["lo"], "ci95_hi": s_["hi"], "boot_mean": s_["mean"], "frac_le_0": s_["frac_le_0"]} if L == main_L else {f"ci95_lo_{L}d": s_["lo"], f"ci95_hi_{L}d": s_["hi"]})
            if p in g["bonferroni"]["pairs"]:
                r_.update({"ci_bonferroni_lo": g["bonferroni"]["pairs"][p]["lo"], "ci_bonferroni_hi": g["bonferroni"]["pairs"][p]["hi"], "ci_bonferroni_level": g["bonferroni"]["level"]})
            rows.append(r_)
    return gains, rows
