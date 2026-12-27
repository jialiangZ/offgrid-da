"""R2 statistics (plan §5): season-stratified 12-date-cluster bootstrap (3 clusters with replacement per season,
keeping all 4 phases), pooled float64 SSE before sqrt, joint two-seed mean of per-seed gains, η / η* and the
pre-registered pilot verdict.  Pure functions; hypotheses are evaluated on the same shared clusters across arms/seeds.
"""
from __future__ import annotations

import math

import numpy as np

from .. import metrics as MT
from .. import wb2 as W
from . import common as R2

SEVEN = ("Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850")
METRIC_KIND = {
    "Z500": "scalar", "T850": "scalar", "T2M": "scalar", "MSLP": "scalar", "Q700": "scalar",
    "WS10": "ws10", "WV850": "wind", "J": "J",
}
METRIC_CHANNELS = {
    "Z500": ("z_500",), "T850": ("t_850",), "T2M": ("2t",), "MSLP": ("msl",), "Q700": ("q_700",),
    "WV850": ("u_850", "v_850"), "WS10": (),
}


def metric_values_from_sums(metric: str, sse_sum: np.ndarray, ws_sum: np.ndarray | None, den, weights=None, std=None) -> np.ndarray:
    """Vectorised pooled values from already pooled per-resample/representation sums (leading dims arbitrary):
    scalar metrics sqrt(Σ SSE / den); WV850 sqrt((Σu+Σv)/den); WS10 sqrt(Σspeed_SSE/den); J = MT.score_from_sse."""
    s = np.asarray(sse_sum, dtype=np.float64); d = np.asarray(den, dtype=np.float64)
    if np.any(d <= 0):
        raise ValueError("non-positive denominator")
    if metric == "J":
        if weights is None or std is None:
            raise ValueError("J needs weights/std")
        w = np.asarray(weights, dtype=np.float64); sd = np.asarray(std, dtype=np.float64)
        mse_n = s / d[..., None] / (sd ** 2)
        return np.sqrt((mse_n * w).sum(axis=-1))
    if metric == "WS10":
        if ws_sum is None:
            raise ValueError("WS10 needs speed-modulus SSE sums")
        return np.sqrt(np.asarray(ws_sum, dtype=np.float64) / d)
    if metric not in METRIC_CHANNELS:
        raise ValueError(f"unknown metric {metric!r}")
    chs = METRIC_CHANNELS[metric]
    if len(chs) == 1:
        return np.sqrt(s[..., MT.IDX[chs[0]]] / d)
    return np.sqrt((s[..., MT.IDX[chs[0]]] + s[..., MT.IDX[chs[1]]]) / d)


def gain_from_values(new: np.ndarray, ref: np.ndarray) -> np.ndarray:
    new = np.asarray(new, dtype=np.float64); ref = np.asarray(ref, dtype=np.float64)
    if np.any(ref <= 0):
        raise ValueError("non-positive reference value")
    return 100.0 * (ref - new) / ref


def gain_from_sums(metric: str, sse_new, sse_ref, ws_new, ws_ref, den, weights=None, std=None) -> np.ndarray:
    return gain_from_values(metric_values_from_sums(metric, sse_new, ws_new, den, weights, std),
                            metric_values_from_sums(metric, sse_ref, ws_ref, den, weights, std))


def season_cluster_draws(season_of_cluster: dict[int, str], n_boot: int = 5000, seed: int = 20261223) -> np.ndarray:
    """(n_boot, 12) cluster indices.  For every fixed season (DJF, MAM, JJA, SON) sample 3 of its 3 date clusters WITH
    replacement (3 draws per season); all phases of a chosen date cluster enter together.  Deterministic RNG stream."""
    by_season = {s: sorted([c for c, ss in season_of_cluster.items() if ss == s]) for s in R2.SEASONS}
    for s, cs in by_season.items():
        if len(cs) != 3:
            raise ValueError(f"season {s} must have exactly 3 date clusters, got {cs}")
    rng = np.random.default_rng(int(seed)); out = np.empty((int(n_boot), 12), dtype=np.int64)
    for b in range(int(n_boot)):
        pos = 0
        for s in R2.SEASONS:
            cs = by_season[s]; picks = rng.integers(0, len(cs), size=3)
            out[b, pos:pos + 3] = np.asarray(cs)[picks]; pos += 3
    return out


def cycle_indices_for_draw(cluster_of_cycle: np.ndarray, draw: np.ndarray) -> np.ndarray:
    """Concatenate all cycle indices of each chosen date cluster (all 4 phases), preserving draw order and multiplicity."""
    out = []
    for c in draw:
        out.extend(np.flatnonzero(cluster_of_cycle == int(c)).tolist())
    return np.asarray(out, dtype=np.int64)


def gain_series(metric: str, sse_new: np.ndarray, sse_ref: np.ndarray, ws_new: np.ndarray | None, ws_ref: np.ndarray | None,
                idx_sets: list[np.ndarray], den_unit: float, weights=None, std=None) -> np.ndarray:
    """Per-resample relative gain % = 100 (RMSE_ref − RMSE_new)/RMSE_ref on the SAME selected cycles and denominator."""
    if metric == "J":
        if weights is None or std is None:
            raise ValueError("J gain needs weights and std")
        return W.j_gain_series(np.asarray(sse_new), np.asarray(sse_ref), idx_sets, den_unit, weights, std)
    if metric == "WS10":
        if ws_new is None or ws_ref is None:
            raise ValueError("WS10 gain needs per-cycle speed-modulus SSE")
        return W.sse1d_gain_series(np.asarray(ws_new), np.asarray(ws_ref), idx_sets, den_unit)
    if metric not in METRIC_CHANNELS:
        raise ValueError(f"unknown metric {metric!r}")
    return W.metric_gain_series(np.asarray(sse_new), np.asarray(sse_ref), idx_sets, den_unit, METRIC_CHANNELS[metric])


def pooled_metric_rmse(metric: str, sse_cycles: np.ndarray, ws_cycles: np.ndarray | None, den: float, weights=None, std=None) -> float:
    """Point pooled value from per-cycle records: sum SSE over cycles in float64, ONE denominator, sqrt afterwards."""
    den = float(den)
    if not den > 0:
        raise ValueError("non-positive denominator")
    s = np.asarray(sse_cycles, dtype=np.float64)
    if metric == "J":
        if weights is None or std is None:
            raise ValueError("J needs weights/std")
        return float(MT.score_from_sse(s.sum(0), den, weights, std))
    if metric == "WS10":
        if ws_cycles is None:
            raise ValueError("WS10 needs speed-modulus SSE")
        return W.scalar_rmse(np.asarray(ws_cycles, dtype=np.float64).sum(), den)
    if metric not in METRIC_CHANNELS:
        raise ValueError(f"unknown metric {metric!r}")
    chs = METRIC_CHANNELS[metric]
    if len(chs) == 1:
        return W.scalar_rmse(s[:, MT.IDX[chs[0]]].sum(), den)
    return W.wind_vector_rmse_wb2(s[:, MT.IDX[chs[0]]].sum(), s[:, MT.IDX[chs[1]]].sum(), den)


def point_gain(metric: str, sse_new: np.ndarray, sse_ref: np.ndarray, ws_new, ws_ref, den_unit: float, weights=None, std=None) -> float:
    n = np.asarray(sse_new).shape[0]
    return float(gain_series(metric, sse_new, sse_ref, ws_new, ws_ref, [np.arange(n)], den_unit, weights, std)[0])


def noise_envelope(gains_rs: dict[tuple[int, int], float]) -> float:
    """η = max_{r,s∈{1,2}} |G(ref^r, new^s) − G(ref^1, new^1)| (percentage points)."""
    if (1, 1) not in gains_rs or not gains_rs:
        raise ValueError("η needs G(1,1)")
    base = float(gains_rs[(1, 1)])
    return float(max(abs(float(v) - base) for v in gains_rs.values()))


def eta_star(eta_rep: float, control_gains: dict[str, float]) -> float:
    """η* = max(η_rep, max over BG zero-writeback / new-process restart of |gain vs BG repeat1|)."""
    ctrl = max([abs(float(v)) for v in control_gains.values()] or [0.0])
    return float(max(abs(float(eta_rep)), ctrl))


def decide_pilot_verdict(*, engineering_ok: bool, complete_48: bool, control_gate_ok: bool, data_ok: bool,
                         primary: dict, screen_min_pct: float = R2.SCREEN_MIN_PCT) -> dict:
    """Pre-registered R2 pilot decision (plan §5.2) on the TWO +6 h T2M primary comparisons (REAL vs META / NC).

    ``primary[c]`` fields: point, ci95_lo, ci95_hi, eta_star, seed_gains (42/43, rep1), rep_seed_gains ({(seed,rep): gain}),
    jackknife_min, jackknife_any_sign_flip, positive_signal etc.
    Returns {verdict, subreason, checks}; engineering/data gate failure -> R2_BLOCKED; never upgrades a risky result to POSITIVE.
    """
    gates = {"engineering_ok": bool(engineering_ok), "complete_48": bool(complete_48), "data_ok": bool(data_ok)}
    if not all(gates.values()):
        bad = [k for k, v in gates.items() if not v]
        return {"verdict": "R2_BLOCKED", "subreason": "GATE:" + ",".join(bad), "checks": {**gates, "control_gate_ok": bool(control_gate_ok)}}
    if not control_gate_ok:
        return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "CONTROL_THRESHOLD_ANOMALY", "checks": {**gates, "control_gate_ok": False}}
    req = ("REAL_vs_META", "REAL_vs_NC")
    if set(req) - set(primary):
        raise ValueError("primary verdict needs REAL_vs_META and REAL_vs_NC")
    p = {c: primary[c] for c in req}
    all_seed_rep_positive = all(all(float(v) > 0 for v in p[c].get("rep_seed_gains", {}).values()) and p[c].get("rep_seed_gains") for c in req)
    no_jack_flip = all((not p[c].get("jackknife_any_sign_flip", False)) and float(p[c].get("jackknife_min", -1.0)) > 0 for c in req)
    point_ok = all(float(p[c]["point"]) >= float(screen_min_pct) for c in req)
    ci_lo_over_eta = all(float(p[c]["ci95_lo"]) > max(0.0, float(p[c]["eta_star"])) for c in req)
    risk = any(bool(p[c].get("protection_risk", False)) for c in req)
    positive = bool(point_ok and ci_lo_over_eta and all_seed_rep_positive and no_jack_flip and not risk)
    checks = {"point_ge_screen": point_ok, "ci_lo_gt_eta_star": ci_lo_over_eta, "all_seed_rep_direction_positive": all_seed_rep_positive,
              "leave_one_day_no_flip": no_jack_flip, "no_unresolved_protection_risk": not risk}
    if positive:
        return {"verdict": "R2_PILOT_POSITIVE", "subreason": "PREREGISTERED_CRITERIA_MET", "checks": checks}
    neg_ci = []
    for c in req:
        seeds = p[c].get("seed_gains", {})
        both_neg = bool(len(seeds) == 2 and all(float(v) < 0 for v in seeds.values()))
        neg_ci.append(bool(float(p[c]["ci95_hi"]) < -float(p[c]["eta_star"]) and both_neg))
    stable_degrade = any(bool(p[c].get("clear_stable_dynamical_degradation", False)) for c in req)
    if any(neg_ci) or stable_degrade:
        return {"verdict": "R2_PILOT_NEGATIVE", "subreason": "CI_UPPER_BELOW_MINUS_ETA_OR_STABLE_DEGRADATION" if any(neg_ci) else "CLEAR_STABLE_DYNAMICAL_DEGRADATION",
                "checks": {**checks, "negative_ci_both_seeds_neg": neg_ci, "stable_degradation": stable_degrade}}
    # inconclusive subreasons
    if risk:
        return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "MANUAL_REVIEW:PROTECTION_RISK", "checks": checks}
    within_noise = any(float(p[c]["ci95_lo"]) <= float(p[c]["eta_star"]) or abs(float(p[c]["point"])) <= float(p[c]["eta_star"]) for c in req)
    inconsistent = (not all_seed_rep_positive) or (not no_jack_flip)
    if within_noise:
        return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "NOISE_LIMITED", "checks": checks}
    if inconsistent:
        return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "MANUAL_REVIEW:SEED_REPLICATE_OR_LEAVE_DAY_INCONSISTENT", "checks": checks}
    if not point_ok:
        return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "GAIN_BELOW_SCREEN", "checks": checks}
    return {"verdict": "R2_PILOT_INCONCLUSIVE", "subreason": "CRITERIA_NOT_MET", "checks": checks}
