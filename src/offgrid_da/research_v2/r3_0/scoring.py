"""R3.0 scoring (plan §2, §4): paired out-of-fold evaluation at all leads, gains, capture, shared-cluster bootstrap (refit and
fixed-prediction variants), leave-one-cluster-out refits, protections, seven-metric risk and switch diagnostics.

Every pooled number is one named denominator: global D = 48·DEN_UNIT, land / ocean D = 48·Σcosφ(mask); per seed the SSE is pooled
before the square root; the joint gain is the equal-weight mean of the two seed gains (never concatenated).  The oracle is
computed here only (post-hoc per-cycle argmin) and never feeds a feature, threshold or action choice.
"""
from __future__ import annotations

import math

import numpy as np

from . import common as RX
from . import models as M
from .labels import metric_numerator
from ..r2 import stats as RS
from .. import metrics as MT
from ...dataset_v2.plan_e import common as C

ACTIONS = RX.ACTION_ORDER; LEADS = RX.LEADS_FORECAST; SEEDS = RX.SEEDS
STRAT = ("E1", "E2", "E6", "fc-fixed", "Calendar", "FVL-Ridge", "FVL-Ridge-Td", "Pairwise", "Oracle", "Oracle+6h")
FIXED_DEC = {"E1": 0, "E2": 1, "E6": 4}


def fixed_decisions() -> dict[str, dict[str, np.ndarray]]:
    return {k: {str(s): np.full(RX.N_CYCLES, v, dtype=np.int64) for s in SEEDS} for k, v in FIXED_DEC.items()}


def oracle_decisions_per_lead(L: np.ndarray) -> dict[int, dict[str, np.ndarray]]:
    """Post-hoc per-lead argmin over actions for every seed: {lead: {seed: action_idx[cycle]}} (scoring role only)."""
    out = {}
    for hi, h in enumerate(LEADS):
        out[h] = {str(s): M.oracle_actions(L[si][:, :, hi]) for si, s in enumerate(SEEDS)}
    return out


def oracle_plus6_persisted(L: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Decisions = post-hoc +6h argmin, applied unchanged to all leads (diagnostic: persistence of the +6h oracle)."""
    return {"Oracle+6h": {str(s): M.oracle_actions(L[si][:, :, RX.PRIMARY_LEAD_INDEX]) for si, s in enumerate(SEEDS)}}


def cycle_losses(dec: dict[str, np.ndarray], L: np.ndarray) -> np.ndarray:
    """L[seed, cycle, action, lead], dec[str(seed)][cycle] (one decision for all leads) → L_sel[seed, cycle, lead]."""
    n = L.shape[1]
    out = np.empty((L.shape[0], n, L.shape[3]))
    for si, s in enumerate(SEEDS):
        out[si] = L[si][np.arange(n), dec[str(s)], :]
    return out


def cycle_losses_per_lead(dec_pl: dict[int, dict[str, np.ndarray]], L: np.ndarray) -> np.ndarray:
    """Per-lead decisions {lead: {seed: action_idx[cycle]}} → L_sel[seed, cycle, lead]."""
    n = L.shape[1]
    out = np.empty((L.shape[0], n, L.shape[3]))
    for hi, h in enumerate(LEADS):
        for si, s in enumerate(SEEDS):
            out[si, :, hi] = L[si][np.arange(n), dec_pl[h][str(s)], hi]
    return out


def pooled_mse(L_sel: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """L_sel [..., cycle, lead] with optional weights [..., cycle] → pooled MSE [..., lead] (one denominator)."""
    if w is None:
        return L_sel.mean(axis=-2)
    w = np.asarray(w, dtype=np.float64)
    return (w[..., None] * L_sel).sum(axis=-2) / w.sum(axis=-1, keepdims=True)


def rmse_from_mse(mse: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(mse, 0.0))


def gain_pct(rmse_new: np.ndarray, rmse_ref: np.ndarray) -> np.ndarray:
    rmse_new = np.asarray(rmse_new, dtype=np.float64); rmse_ref = np.asarray(rmse_ref, dtype=np.float64)
    if (rmse_ref <= 0).any():
        raise ValueError("non-positive reference RMSE")
    return 100.0 * (1.0 - rmse_new / rmse_ref)


def joint_mean(x: np.ndarray) -> np.ndarray:
    """Equal-weight mean over the leading seed axis (axis 0)."""
    return np.mean(x, axis=0)


def summ(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)), "frac_le_0": float((a <= 0).mean())}


# ---------------------------------------------------------------------------------------------- numerators for every metric / region
def region_numerators(sse: np.ndarray, ws10: np.ndarray, strata_sse: np.ndarray, strata_ws10: np.ndarray, weights: np.ndarray, std: np.ndarray) -> dict:
    """num[region][lead, arm, cycle, metric] SSE numerator (native units) for global / land / ocean and the eight metrics."""
    from .. import stats as ST
    static = ST.StaticFields(); masks = static.strata()
    den = {"global": float(MT.DEN_UNIT), "land": float(MT.den_of_mask(masks["land"], MT.lat_weights())), "ocean": float(MT.den_of_mask(masks["ocean"], MT.lat_weights()))}
    num = {}
    for reg in RX.REGIONS:
        if reg == "global":
            S, W = sse, ws10
        else:
            S, W = strata_sse[:, RX.STRATA.index(reg)], strata_ws10[:, RX.STRATA.index(reg)]
        cols = [metric_numerator(S, W, m, weights, std) for m in RX.ALL_METRICS]          # each [lead, arm, cycle]
        num[reg] = np.stack(cols, axis=-1)                                               # [lead, arm, cycle, metric]
    return {"num": num, "den_unit": den}


def strategy_numerators(num: dict[str, np.ndarray], arm_of_cycle: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Gather per-cycle numerators of the chosen arms: arm_of_cycle[cycle] (index into ARMS) → [lead, cycle, metric] per region."""
    out = {}
    for reg, arr in num.items():
        out[reg] = arr[:, arm_of_cycle, np.arange(RX.N_CYCLES), :]                        # [lead, cycle, metric]
    return out


def arm_index_of_decisions(dec: np.ndarray, seed: int) -> np.ndarray:
    from ..r2_5 import common as R25
    return np.array([RX.ARMS.index(R25.action_arm(ACTIONS[int(a)], seed)) for a in dec], dtype=np.int64)


def metric_rmse_from_num(num_sel: np.ndarray, den_unit: float, w: np.ndarray | None = None) -> np.ndarray:
    """num_sel [..., cycle, metric] → RMSE [..., metric] with denominator Σw·den_unit."""
    if w is None:
        return np.sqrt(np.maximum(num_sel, 0.0).sum(axis=-2) / (num_sel.shape[-2] * den_unit))
    w = np.asarray(w, dtype=np.float64)
    return np.sqrt(np.maximum((w[..., None] * num_sel).sum(axis=-2), 0.0) / (w.sum(axis=-1, keepdims=True) * den_unit))


# ---------------------------------------------------------------------------------------------- capture and oracle
def capture(mse_s: np.ndarray, mse_e6: np.ndarray, mse_or: np.ndarray, eta_pct: float) -> dict:
    """(L_E6 − L_s)/(L_E6 − L_oracle) per seed; NA when the denominator is ≤ 0 or its relative-RMSE scale ≤ η.  Negative allowed, never clipped."""
    out = []
    for si in range(len(SEEDS)):
        den = float(mse_e6[si] - mse_or[si])
        rel = 100.0 * (1.0 - math.sqrt(mse_or[si] / mse_e6[si])) if mse_e6[si] > 0 and mse_or[si] >= 0 else float("nan")
        if den <= 0 or not math.isfinite(rel) or rel <= eta_pct:
            out.append({"seed": SEEDS[si], "capture": None, "den_mse": den, "den_rel_rmse_pct": rel, "na_reason": "denominator ≤ 0 or at/below η noise scale"})
        else:
            out.append({"seed": SEEDS[si], "capture": float((mse_e6[si] - mse_s[si]) / den), "den_mse": den, "den_rel_rmse_pct": rel, "na_reason": None})
    caps = [o["capture"] for o in out if o["capture"] is not None]
    joint = float(np.mean(caps)) if len(caps) == len(SEEDS) else None
    return {"per_seed": out, "joint": joint, "eta_pct": eta_pct, "max_allowed": 1.0 + RX.TOL["oracle_capture_tol"]}


# ---------------------------------------------------------------------------------------------- bootstrap / LOCO refits
def cluster_multiset_weights(draws: np.ndarray, clusters: np.ndarray, exclude_cluster_per_row: np.ndarray | None) -> np.ndarray:
    """draws [B,12] → W [B, n]: weight = multiplicity of the cycle's cluster in the draw, zero for the held-out cluster of each row."""
    B = draws.shape[0]
    mult = np.stack([(draws == c).sum(axis=1) for c in range(RX.N_CLUSTERS)], axis=1).astype(np.float64)   # [B,12]
    W = mult[:, clusters]                                                                  # [B,n]
    if exclude_cluster_per_row is not None:
        W = W.copy(); W[clusters[None, :] == np.asarray(exclude_cluster_per_row)[:, None]] = 0.0
    return W, mult


def cycles_of_cluster(m: int, clusters: np.ndarray) -> np.ndarray:
    return np.flatnonzero(clusters == m)


def bootstrap_refit_decisions(X_fs: dict[str, np.ndarray], L6: np.ndarray, draws: np.ndarray, clusters: np.ndarray, seed_index: int, lam: float) -> dict:
    """Per position p (12) the held-out cluster is draws[:, p]; training weights = draw multiplicities with every copy of that cluster
    excluded; evaluate the held-out month's four cycles once per copy.  Returns dec[strategy][B, cycle] and the per-row multiplicity."""
    B = draws.shape[0]
    dec = {st: np.zeros((B, RX.N_CYCLES), dtype=np.int64) for st in ("fc-fixed",) + RX.LEARNED}
    for p in range(RX.N_CLUSTERS):
        m = draws[:, p]                                                    # [B]
        test_idx = np.stack([cycles_of_cluster(int(mm), clusters) for mm in m])          # [B,4]
        W, mult = cluster_multiset_weights(draws, clusters, m)
        out = M.refit_decisions({fs: X[seed_index] for fs, X in X_fs.items()}, L6[seed_index], {fs: W for fs in X_fs}, test_idx, lam)
        for st in dec:
            dec[st][np.arange(B)[:, None], test_idx] = out[st]
    _, mult = cluster_multiset_weights(draws, clusters, None)
    return {"dec": dec, "mult": mult}


def loco_refit_decisions(X_fs: dict[str, np.ndarray], L6: np.ndarray, clusters: np.ndarray, seed_index: int, lam: float) -> dict:
    """Leave-one-cluster-out: for each dropped cluster c, LOMO over the other 11 → OOF decisions for the 44 remaining cycles."""
    out = {}
    for c in range(RX.N_CLUSTERS):
        keep = np.flatnonzero(clusters != c); months = np.unique(clusters[keep])
        test_idx = np.stack([cycles_of_cluster(int(m), clusters) for m in months])          # [11,4]
        W = np.zeros((len(months), RX.N_CYCLES))
        for b, m in enumerate(months):
            W[b, keep] = 1.0; W[b, clusters == m] = 0.0
        res = M.refit_decisions({fs: X[seed_index] for fs, X in X_fs.items()}, L6[seed_index], {fs: W for fs in X_fs}, test_idx, lam)
        dec = {st: np.full(RX.N_CYCLES, -1, dtype=np.int64) for st in res}
        for st in res:
            dec[st][test_idx] = res[st]
            if (dec[st][keep] < 0).any():
                raise ValueError("LOCO decisions incomplete")
        out[c] = {st: dec[st] for st in dec}
    return out


def weighted_pooled_rmse(L_sel_b: np.ndarray, mult_b: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """L_sel_b [B, cycle, lead]; weights = multiplicity of the cycle's cluster in draw b → RMSE [B, lead] (denominator 12·4 per draw)."""
    w = mult_b[:, clusters]
    return rmse_from_mse((w[:, :, None] * L_sel_b).sum(axis=1) / (RX.N_CLUSTERS * 4.0))


# ---------------------------------------------------------------------------------------------- protections (inherited R2 same-seed NC rule)
def protection_flags(sse_a: np.ndarray, ws_a: float, strata_sse_a: dict, strata_ws_a: dict, sse_n: np.ndarray, ws_n: float, strata_sse_n: dict, strata_ws_n: dict,
                     weights: np.ndarray, std: np.ndarray, den_point: float, strata_den: dict, hours_init: np.ndarray, lead_h: int, fidelity: dict | None) -> dict:
    """Same-seed NC protection diagnostics for one pooled selection (a) versus NC (n); ocean 06/18 wind at init and valid phase.
    Flags are reported risks, never automatic deletions."""
    def metric_rmse(sse, ws):
        return {m: float(RS.metric_values_from_sums(m, sse, ws, den_point, weights, std)) for m in RX.ALL_METRICS}
    ra, rn = metric_rmse(sse_a, ws_a), metric_rmse(sse_n, ws_n)
    seven = {m: 100.0 * (ra[m] - rn[m]) / rn[m] for m in RX.SEVEN}
    surf = {}
    for ch in ("2t", "10u", "10v", "msl"):
        i = MT.IDX[ch]; surf[ch] = 100.0 * (math.sqrt(sse_a[i] / den_point) - math.sqrt(sse_n[i] / den_point)) / math.sqrt(sse_n[i] / den_point)
    ga = MT.group_table(sse_a / den_point / std ** 2, weights); gn = MT.group_table(sse_n / den_point / std ** 2, weights)
    groups = {g: float(100.0 * (ga[g] - gn[g]) / gn[g]) for g in ga}
    adj = []
    for v_ in ("z", "u", "v", "t", "q", "w"):
        seq = [100.0 * (math.sqrt(sse_a[MT.IDX[f"{v_}_{p}"]] / den_point) - math.sqrt(sse_n[MT.IDX[f"{v_}_{p}"]] / den_point)) / math.sqrt(sse_n[MT.IDX[f"{v_}_{p}"]] / den_point) for p in C.PRESSURES]
        start = None
        for k, val in enumerate(seq + [0.0]):
            if val > 1.0 and start is None:
                start = k
            if (val <= 1.0 or k == len(seq)) and start is not None:
                if k - start >= 3:
                    adj.append({"var": v_, "levels": list(C.PRESSURES)[start:k], "deg": seq[start:k]})
                start = None
    oc = {}
    hours_valid = (hours_init + lead_h) % 24
    for label, sel in (("init", np.isin(hours_init, (6, 18))), ("valid", np.isin(hours_valid, (6, 18)))):
        if not sel.any():
            oc[label] = None
        else:
            den_o = int(sel.sum()) * strata_den["ocean"]; vals = {}
            for ch in ("10u", "10v"):
                i = MT.IDX[ch]
                sa = strata_sse_a["ocean"][sel][:, i].sum(); sn = strata_sse_n["ocean"][sel][:, i].sum()
                vals[ch] = 100.0 * (math.sqrt(sa / den_o) - math.sqrt(sn / den_o)) / math.sqrt(sn / den_o)
            oc[label] = vals
    oc_max = max([v for ph in oc.values() if ph for v in ph.values()] or [-1e9])
    wi = MT.IDX["w_1000"]; w_deg = 100.0 * (math.sqrt(sse_a[wi] / den_point) - math.sqrt(sse_n[wi] / den_point)) / math.sqrt(sse_n[wi] / den_point)
    native = bool(fidelity is not None and ((fidelity.get("t2m_inc_corr_median") is not None and fidelity["t2m_inc_corr_median"] < 0.5)
                                            or (fidelity.get("t2m_map_rmse_median") is not None and fidelity["t2m_map_rmse_median"] > 0.5)))
    flags = {"surface_gt_0p5": any(v > 0.5 for v in surf.values()), "seven_gt_1": any(v > 1.0 for v in seven.values()),
             "groups_gt_1": any(v > 1.0 for v in groups.values()), "adjacent_3lvl_gt_1": bool(adj),
             "ocean_06_18_wind_gt_1": bool(oc_max > 1.0), "w1000_gt_1": bool(w_deg > 1.0 or not np.isfinite(w_deg)), "native_initial_distortion": native}
    return {"surface": surf, "surface_max_pct": max(surf.values()), "seven": seven, "seven_max_pct": max(seven.values()), "groups": groups, "groups_max_pct": max(groups.values()),
            "adjacent_runs": adj, "ocean_06_18": oc, "ocean_06_18_max_pct": float(oc_max), "w1000_pct": float(w_deg), "flags": flags, "any_flag": any(flags.values())}


def fidelity_summary(rows: list[dict], arms_used: list[str]) -> dict | None:
    """Median native T2M increment correlation / map RMSE over the chosen (cycle, arm) fidelity rows."""
    vals = [r for r in rows if r["arm"] in arms_used and r["channel"] == "2t"]
    if not vals:
        return None
    corr = np.array([float(r["t2m_inc_corr"]) for r in vals if r.get("t2m_inc_corr") not in (None, "")], dtype=np.float64)
    mr = np.array([float(r["t2m_map_rmse"]) for r in vals if r.get("t2m_map_rmse") not in (None, "")], dtype=np.float64)
    return {"t2m_inc_corr_median": float(np.median(corr)) if corr.size else None, "t2m_map_rmse_median": float(np.median(mr)) if mr.size else None, "n": len(vals)}
