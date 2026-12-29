"""R2.5 pure decision/statistics helpers (device-independent, CPU).

Implements the frozen action-selection, oracle-gap, leave-one-month-out, interaction, near-noise and
delta-threshold definitions of docs/RESEARCH_V2_R2_5_INCREMENT_DECISION_PLAN.md.
"""
from __future__ import annotations

import math
import numpy as np


def metric_sse(metric: str, sse82, ws_sum, weights, std) -> float:
    """Named metric numerator in native physical units squared (J effective weighted normalised SSE)."""
    from ..r2 import stats as RS
    from .. import metrics as MT
    s = np.asarray(sse82, dtype=np.float64)
    if metric == "WS10":
        if ws_sum is None:
            raise ValueError("WS10 requires saved speed-modulus SSE")
        val = float(ws_sum)
    elif metric == "J":
        val = float((s / np.asarray(std, dtype=np.float64) ** 2 * np.asarray(weights, dtype=np.float64)).sum())
    else:
        val = float(s[[MT.IDX[c] for c in RS.METRIC_CHANNELS[metric]]].sum())
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"invalid metric SSE {metric}")
    return val


def metric_rmse(metric: str, sse82, ws_sum, den: float, weights, std) -> float:
    from ..r2 import stats as RS
    return float(RS.metric_values_from_sums(metric, np.asarray(sse82, dtype=np.float64), ws_sum, den, weights, std))


def oracle_gap_summary(losses_mse: np.ndarray, action_order: list[str]) -> dict:
    """Per-seed analysis for one lead/region/metric.

    losses_mse: [n_cycles, n_actions] per-cycle MSE (SSE/D).  Ties are resolved by action_order.
    """
    L = np.asarray(losses_mse, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] != len(action_order) or not np.isfinite(L).all() or np.any(L < 0):
        raise ValueError("losses_mse must be finite non-negative [n_cycles, n_actions]")
    pooled = L.mean(axis=0)
    fixed_idx = int(np.argmin(pooled))                      # np.argmin picks first = table order
    fixed_action = action_order[fixed_idx]
    fixed_mse = float(pooled[fixed_idx])
    order_pooled = np.sort(pooled, kind="stable")
    second_gap = float(order_pooled[1] - order_pooled[0]) if len(order_pooled) > 1 else None
    best_idx_each = np.argmin(L, axis=1)                    # tie -> first in action_order
    oracle_mse = float(L[np.arange(L.shape[0]), best_idx_each].mean())
    oracle_gap = float(fixed_mse - oracle_mse)
    rel_gain_pct = float(100.0 * (1.0 - math.sqrt(oracle_mse) / math.sqrt(fixed_mse))) if fixed_mse > 0 else 0.0
    best_set_each = L <= (L.min(axis=1, keepdims=True) + 0.0)
    win_rate = float(np.mean([bool(best_set_each[i, fixed_idx]) for i in range(L.shape[0])]))
    freq = {a: float((best_idx_each == j).mean()) for j, a in enumerate(action_order)}
    anybest_freq = {a: float(best_set_each[:, j].mean()) for j, a in enumerate(action_order)}
    return {"fixed_action": fixed_action, "fixed_action_index": fixed_idx, "fixed_mse": fixed_mse, "oracle_mse": oracle_mse,
            "oracle_gap_mse": oracle_gap, "oracle_gap_rel_rmse_gain_pct": rel_gain_pct,
            "best_second_pooled_mse_gap": second_gap, "fixed_win_rate_cycle_oracle_tie": win_rate,
            "oracle_argmin_freq": freq, "oracle_anybest_freq": anybest_freq,
            "per_cycle_oracle_actions": [action_order[i] for i in best_idx_each]}


def near_tie_rate(losses_mse: np.ndarray, eta_pct: float, den: float = 1.0) -> float:
    """Fraction of cycles where >=2 actions are within eta% relative RMSE of the per-cycle best."""
    L = np.asarray(losses_mse, dtype=np.float64)
    if eta_pct < 0 or not np.isfinite(eta_pct):
        raise ValueError("eta_pct must be finite non-negative")
    rm = np.sqrt(np.maximum(L, 0.0) / den)
    best = rm.min(axis=1, keepdims=True)
    within = rm <= best * (1.0 + eta_pct / 100.0) + 1e-15
    return float(np.mean(within.sum(axis=1) >= 2))


def lomo_cv(an_losses_mse: np.ndarray, fc_losses_mse: np.ndarray, clusters: np.ndarray, action_order: list[str],
            e1_index: int = 0, e2_index: int = 1) -> dict:
    """Leave-one-month-cluster-out selection and out-of-fold scoring (per seed, one lead).

    an_losses_mse: [n_cycles, n_actions] analysis-time (native lead0) MSE used for an-fixed selection.
    fc_losses_mse: [n_cycles, n_actions] target-h MSE used for fc-fixed selection and held-out scoring.
    """
    A = np.asarray(an_losses_mse, dtype=np.float64); F = np.asarray(fc_losses_mse, dtype=np.float64)
    cl = np.asarray(clusters)
    if A.shape != F.shape or A.ndim != 2 or A.shape[1] != len(action_order) or len(cl) != A.shape[0]:
        raise ValueError("shape mismatch")
    folds = sorted(set(cl.tolist()))
    oof = {"an": np.zeros(A.shape[0]), "fc": np.zeros(A.shape[0]), "oracle": np.zeros(A.shape[0]), "E1": np.zeros(A.shape[0]), "E2": np.zeros(A.shape[0])}
    fold_rows = []
    for m in folds:
        te = cl == m; tr = ~te
        an_tr = A[tr].mean(axis=0); fc_tr = F[tr].mean(axis=0)
        ia = int(np.argmin(an_tr)); iff = int(np.argmin(fc_tr))
        # oracle on held-out cycles is selected with test truth (post-hoc)
        io = np.argmin(F[te], axis=1)
        oof["an"][te] = F[te, ia]; oof["fc"][te] = F[te, iff]
        oof["oracle"][te] = F[te][np.arange(te.sum()), io]
        oof["E1"][te] = F[te, e1_index]; oof["E2"][te] = F[te, e2_index]
        fold_rows.append({"fold_cluster": int(m) if float(m).is_integer() else m, "an_action": action_order[ia], "fc_action": action_order[iff],
                          "selection_reversed": bool(action_order[ia] != action_order[iff]),
                          "an_rank_of_fc": int(np.argsort(np.argsort(an_tr))[iff] + 1),
                          "fc_rank_of_an": int(np.argsort(np.argsort(fc_tr))[ia] + 1),
                          "heldout_n": int(te.sum()),
                          "heldout_an_mse": float(F[te, ia].mean()), "heldout_fc_mse": float(F[te, iff].mean()),
                          "heldout_oracle_mse": float(F[te][np.arange(te.sum()), io].mean())})
    n = A.shape[0]
    an_m = float(oof["an"].mean()); fc_m = float(oof["fc"].mean()); or_m = float(oof["oracle"].mean())
    e1m = float(oof["E1"].mean()); e2m = float(oof["E2"].mean())
    rel = lambda a, b: (float(100.0 * (1.0 - math.sqrt(a) / math.sqrt(b))) if b > 0 else 0.0)  # noqa: E731
    return {"folds": fold_rows, "n_cycles": n,
            "oof_an_fixed_mse": an_m, "oof_fc_fixed_mse": fc_m, "oof_oracle_mse": or_m,
            "oof_an_minus_fc_mse": float(an_m - fc_m),
            "oof_fc_minus_oracle_mse": float(fc_m - or_m),
            "oof_fc_vs_E1_rel_rmse_gain_pct": rel(fc_m, e1m), "oof_fc_vs_E2_rel_rmse_gain_pct": rel(fc_m, e2m),
            "oof_E1_mse": e1m, "oof_E2_mse": e2m,
            "oracle_vs_fc_rel_rmse_gain_pct": rel(or_m, fc_m),
            "selection_reversal_rate": float(np.mean([f["selection_reversed"] for f in fold_rows])),
            "oof_an_vs_fc_rel_rmse_gain_pct": rel(an_m, fc_m),
            "oof_fc_vs_E1_abs_rmse_diff": float(math.sqrt(fc_m) - math.sqrt(e1m)),
            "oof_fc_vs_E2_abs_rmse_diff": float(math.sqrt(fc_m) - math.sqrt(e2m))}


def interactions(losses_by_action_mse: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """V(a)=L(E1)-L(a); I1=V(E2)-V(E6)-V(E7), I2=V(P3)-V(E6)-V(E8), I3=V(E7)-V(E8)-V(E9)."""
    L = {k: np.asarray(v, dtype=np.float64) for k, v in losses_by_action_mse.items()}
    V = {a: L["E1"] - L[a] for a in L}
    return {"V": V, "I1_E2_E6_E7": V["E2"] - V["E6"] - V["E7"],
            "I2_P3_E6_E8": V["P3"] - V["E6"] - V["E8"],
            "I3_E7_E8_E9": V["E7"] - V["E8"] - V["E9"]}


def delta_threshold(eta_pct: float) -> dict:
    if not math.isfinite(eta_pct) or eta_pct < 0:
        raise ValueError("eta_pct must be finite non-negative")
    delta = max(0.05, 2.0 * float(eta_pct))
    return {"eta_pct": float(eta_pct), "delta_pct": float(delta), "rule": "max(0.05, 2*eta)"}
