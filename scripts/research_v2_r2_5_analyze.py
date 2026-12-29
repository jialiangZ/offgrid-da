#!/usr/bin/env python3
"""Research V2 · R2.5 E3 analysis (CPU only, no model forward, no target decode).

Reads the unified formal score records (new actions + verified reused old R2-ext arms), computes:
- per-action/per-lead absolute metrics and comparisons vs NC/META/REAL with shared-cluster bootstrap;
- fixed-best vs post-hoc oracle on global T2M (all 9 actions and V2 8-action sensitivity), frequencies/gaps/near-ties;
- leave-one-month-cluster-out selection (an-fixed by native lead0, fc-fixed by target h) and rank reversals;
- E6/E7/P3 interaction terms and META-NC/REAL-META same-denominator MSE decompositions;
- R2 same-seed NC protections per action/lead; figures; decision under frozen delta threshold.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import actions as AC  # noqa: E402
from offgrid_da.research_v2.r2_5 import analysis as A  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

CONDS = ["0_archived", "0_native"] + [str(l) for l in RX.LEADS_FORECAST]
METRICS = list(RX.ALL_METRICS)
REGIONS = ("global", "land", "ocean")
DISPLAY = {"Z500": ("gpm", 1.0 / 9.80665), "T850": ("K", 1.0), "T2M": ("K", 1.0), "WS10": ("m/s", 1.0),
           "MSLP": ("hPa", 1e-2), "Q700": ("g/kg", 1e3), "WV850": ("m/s", 1.0), "J": ("dimensionless", 1.0)}


def _summ(a):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)), "frac_le_0": float((a <= 0).mean())}


def _coeffs(metric, weights, std):
    c = np.zeros(82, dtype=np.float64)
    if metric == "WS10":
        return c, 1.0
    if metric == "J":
        return np.asarray(weights, dtype=np.float64) / np.asarray(std, dtype=np.float64) ** 2, 0.0
    for ch in RS.METRIC_CHANNELS[metric]:
        c[MT.IDX[ch]] = 1.0
    return c, 0.0


def load_data(run: Path):
    recs = RX.read_jsonl(run / "formal/score/records.jsonl")
    l0 = RX.read_jsonl(run / "formal/score/lead0_records.jsonl")
    ids = list(RX.FIXED_IDS); ix = {s: i for i, s in enumerate(ids)}
    arms_expected = ["BG"] + [RX.action_arm("META", s) for s in RX.SEEDS] + [RX.action_arm(a_, s) for a_ in RX.ACTION_ORDER for s in RX.SEEDS]
    data = {c: {a_: {"sse": np.full((48, 82), np.nan), "ws": np.full(48, np.nan),
                     "strata_sse": {r: np.full((48, 82), np.nan) for r in ("land", "ocean", "high_terrain", "low_terrain")},
                     "strata_ws": {r: np.full(48, np.nan) for r in ("land", "ocean", "high_terrain", "low_terrain")}}
                 for a_ in arms_expected} for c in CONDS}
    for r in recs + l0:
        cond = r["lead"] if str(r["lead"]).startswith("0_") else str(r["lead_h"])
        arm = r["arm"]
        if cond not in data or arm not in data[cond]:
            continue
        i = ix[r["sample_id"]]
        d = data[cond][arm]
        d["sse"][i] = np.asarray(r["sse"], dtype=np.float64); d["ws"][i] = float(r["sse_extra"]["ws10"])
        for reg in ("land", "ocean", "high_terrain", "low_terrain"):
            st = r["strata"][reg]
            d["strata_sse"][reg][i] = np.asarray(st["sse"], dtype=np.float64); d["strata_ws"][reg][i] = float(st["ws10_sse"])
    for c in CONDS:
        for a_ in arms_expected:
            d = data[c][a_]
            if np.isnan(d["sse"]).any() or np.isnan(d["ws"]).any() or any(np.isnan(d["strata_sse"][r]).any() or np.isnan(d["strata_ws"][r]).any() for r in ("land", "ocean")):
                raise SystemExit(f"incomplete records cond={c} arm={a_}")
    return data, ids


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--figures", action="store_true"); a = ap.parse_args()
    run = Path(a.run_dir) if a.run_dir else RX.RUN_DIR
    if run is None:
        raise SystemExit("run dir required")
    out = Path(a.out) if a.out else (run / "formal/analysis"); out.mkdir(parents=True, exist_ok=True)
    sc = RX.read_json(run / "formal/score/score_summary.json")
    if not sc.get("ok"):
        raise SystemExit("formal score summary not ok — refusing analysis")
    thr_p = run / "prereg/decision_thresholds.json"
    if not thr_p.is_file():
        raise SystemExit("decision_thresholds.json missing — eta/delta not frozen before analysis")
    thr = RX.read_json(thr_p)
    eta = float(thr["eta_pct"]); delta = float(thr["delta_pct"])
    if abs(delta - max(0.05, 2.0 * eta)) > 1e-12:
        raise SystemExit("frozen delta does not equal max(0.05, 2*eta)")
    data, ids = load_data(run)
    stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]
    strata_den = {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in ST.StaticFields().strata().items()}
    den_unit_region = {"global": float(MT.DEN_UNIT), "land": strata_den["land"], "ocean": strata_den["ocean"]}
    den_point_region = {r: 48.0 * u for r, u in den_unit_region.items()}
    draws = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=RX.BOOT["n"], seed=RX.BOOT["seed"])
    clusters_vec = np.repeat(np.arange(12), 4)
    arms_all = ["BG"] + [RX.action_arm("META", s) for s in RX.SEEDS] + [RX.action_arm(a_, s) for a_ in RX.ACTION_ORDER for s in RX.SEEDS]
    action_arm_idx = {(act, s): RX.action_arm(act, s) for act in RX.ACTION_ORDER for s in RX.SEEDS}
    meta_arm_idx = {s: RX.action_arm("META", s) for s in RX.SEEDS}
    # precompute per-cycle scalar SSE and cluster sums for all cond/region/metric/arm
    scalar = {}   # (cond,region,metric,arm) -> [48]
    cluster = {}  # -> [12]
    coeff_cache = {m: _coeffs(m, weights, std) for m in METRICS}
    for cond in CONDS:
        for arm in arms_all:
            d = data[cond][arm]
            for reg in REGIONS:
                if reg == "global":
                    sse = d["sse"]; ws = d["ws"]
                else:
                    sse = d["strata_sse"][reg]; ws = d["strata_ws"][reg]
                for metric in METRICS:
                    cc, wcoef = coeff_cache[metric]
                    val = (sse @ cc) + wcoef * ws
                    scalar[(cond, reg, metric, arm)] = val
                    cluster[(cond, reg, metric, arm)] = val.reshape(12, 4).sum(axis=1)
    # draw RMSE array per cond/region/metric: [n_arms, 5000]
    def draw_rmse(cond, reg, metric, arm):
        cl = cluster[(cond, reg, metric, arm)]
        sd = cl[draws].sum(axis=1)
        return np.sqrt(np.maximum(sd, 0.0) / den_point_region[reg])
    def point_rmse(cond, reg, metric, arm):
        return float(np.sqrt(max(scalar[(cond, reg, metric, arm)].sum(), 0.0) / den_point_region[reg]))
    def point_sse(cond, reg, metric, arm):
        return float(scalar[(cond, reg, metric, arm)].sum())
    # ------------------------------------------------------------------ absolute metrics/css rows
    abs_rows = []; comp_rows = []
    for cond in CONDS:
        for reg in REGIONS:
            for metric in METRICS:
                # cache draw arrays and point rmse for all arms
                d_draw = {arm: draw_rmse(cond, reg, metric, arm) for arm in arms_all}
                p_rmse = {arm: point_rmse(cond, reg, metric, arm) for arm in arms_all}
                p_sse = {arm: point_sse(cond, reg, metric, arm) for arm in arms_all}
                fac = DISPLAY[metric][1]; du = DISPLAY[metric][0]
                for arm in arms_all:
                    if arm == "BG":
                        groups = [("BG", None)]
                    elif arm.startswith("META"):
                        groups = [(arm, RX.OLD_ARM_INFO[arm]["seed"])]
                    else:
                        groups = [(arm, RX.OLD_ARM_INFO.get(arm, {}).get("seed"))]
                    for gname, gseed in groups:
                        if gname in [x[0] for x in groups]:
                            pass
                # absolute rows: per seed arms + joint action rows + META joint + BG
                for act in RX.ACTION_ORDER:
                    for s in RX.SEEDS:
                        arm = action_arm_idx[(act, s)]
                        sm = _summ(d_draw[arm])
                        abs_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                                         "region": reg, "metric": metric, "action": act, "group": str(s), "arm": arm,
                                         "rmse": p_rmse[arm], "rmse_display": p_rmse[arm] * fac, "display_unit": du,
                                         "rmse_ci95_lo": sm["lo"], "rmse_ci95_hi": sm["hi"], "den": den_point_region[reg], "n_cycles": 48})
                    # joint
                    for s in RX.SEEDS:
                        arm = action_arm_idx[(act, s)]
                    arms_s = [action_arm_idx[(act, s)] for s in RX.SEEDS]
                    pj = float(np.mean([p_rmse[x_] for x_ in arms_s]))
                    dj = 0.5 * (d_draw[arms_s[0]] + d_draw[arms_s[1]])
                    sj = _summ(dj)
                    abs_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                                     "region": reg, "metric": metric, "action": act, "group": "joint", "arm": act,
                                     "rmse": pj, "rmse_display": pj * fac, "display_unit": du,
                                     "rmse_ci95_lo": sj["lo"], "rmse_ci95_hi": sj["hi"], "den": den_point_region[reg], "n_cycles": 48})
                # controls META joint and BG
                meta_arms = [RX.action_arm("META", s) for s in RX.SEEDS]
                pj = float(np.mean([p_rmse[x_] for x_ in meta_arms])); dj = 0.5 * (d_draw[meta_arms[0]] + d_draw[meta_arms[1]])
                sj = _summ(dj)
                abs_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                                 "region": reg, "metric": metric, "action": "META", "group": "joint", "arm": "META",
                                 "rmse": pj, "rmse_display": pj * fac, "display_unit": du, "rmse_ci95_lo": sj["lo"], "rmse_ci95_hi": sj["hi"],
                                 "den": den_point_region[reg], "n_cycles": 48})
                sj = _summ(d_draw["BG"])
                abs_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                                 "region": reg, "metric": metric, "action": "BG", "group": "BG", "arm": "BG",
                                 "rmse": p_rmse["BG"], "rmse_display": p_rmse["BG"] * fac, "display_unit": du,
                                 "rmse_ci95_lo": sj["lo"], "rmse_ci95_hi": sj["hi"], "den": den_point_region[reg], "n_cycles": 48})
                # comparisons vs NC, META, REAL
                refs = {"NC": RX.action_arm("E1", None) if False else None, "META": meta_arms, "REAL": [RX.action_arm("E2", s) for s in RX.SEEDS]}
                for refname in ("NC", "META", "REAL"):
                    for act in RX.ACTION_ORDER:
                        for grp in ("42", "43", "joint"):
                            if grp == "joint":
                                new_arms = [action_arm_idx[(act, s)] for s in RX.SEEDS]
                                if refname == "NC":
                                    ref_arms = [action_arm_idx[("E1", s)] for s in RX.SEEDS]
                                elif refname == "REAL":
                                    ref_arms = [action_arm_idx[("E2", s)] for s in RX.SEEDS]
                                else:
                                    ref_arms = meta_arms
                                rn = float(np.mean([p_rmse[x_] for x_ in new_arms])); rr = float(np.mean([p_rmse[x_] for x_ in ref_arms]))
                                sn = float(np.mean([p_sse[x_] for x_ in new_arms])); sr = float(np.mean([p_sse[x_] for x_ in ref_arms]))
                                gains = 100.0 * (1.0 - np.mean([d_draw[x_] for x_ in new_arms], axis=0) / np.mean([d_draw[x_] for x_ in ref_arms], axis=0))
                                absd = np.mean([d_draw[x_] for x_ in new_arms], axis=0) - np.mean([d_draw[x_] for x_ in ref_arms], axis=0)
                            else:
                                s = int(grp)
                                an = action_arm_idx[(act, s)]
                                ar = action_arm_idx[("E1", s)] if refname == "NC" else action_arm_idx[("E2", s)] if refname == "REAL" else RX.action_arm("META", s)
                                rn, rr = p_rmse[an], p_rmse[ar]; sn, sr = p_sse[an], p_sse[ar]
                                gains = 100.0 * (1.0 - d_draw[an] / d_draw[ar]); absd = d_draw[an] - d_draw[ar]
                            sg = _summ(gains); sa = _summ(absd)
                            comp_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond),
                                              "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "region": reg, "metric": metric,
                                              "action": act, "comparison": f"vs_{refname}", "group": grp,
                                              "point_gain_pct": float(100.0 * (1.0 - rn / rr)) if rr > 0 else 0.0,
                                              "boot_mean_gain_pct": sg["mean"], "ci95_lo_gain_pct": sg["lo"], "ci95_hi_gain_pct": sg["hi"],
                                              "frac_le_0": sg["frac_le_0"], "rmse_new_point": rn, "rmse_ref_point": rr,
                                              "rmse_abs_diff_new_minus_ref": float(rn - rr),
                                              "rmse_diff_ci95_lo": sa["lo"], "rmse_diff_ci95_hi": sa["hi"],
                                              "sse_new_point": sn, "sse_ref_point": sr, "sse_diff_new_minus_ref": float(sn - sr),
                                              "rmse_display_new": rn * fac, "rmse_display_ref": rr * fac, "display_unit": du,
                                              "den": den_point_region[reg], "n_cycles": 48})
    pd.DataFrame(abs_rows).to_csv(out / "metrics_by_lead_action.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "comparisons_by_lead.csv", index=False)
    # ------------------------------------------------------------------ oracle gap primary T2M global / all conditions
    oracle_rows = []; oracle_boot_json = {}; loo_rows = []
    def oracle_full(cond, action_list, action_set_label):
        action_sub = list(action_list)
        per_seed = {}
        for s in RX.SEEDS:
            arms = [action_arm_idx[(act, s)] for act in action_sub]
            # cycle losses MSE
            L = np.stack([scalar[(cond, "global", "T2M", arm)] / den_unit_region["global"] for arm in arms], axis=1)
            summary = A.oracle_gap_summary(L, action_sub)
            # bootstrap draws
            cl_sse = np.stack([cluster[(cond, "global", "T2M", arm)] for arm in arms], axis=0)  # [A,12]
            draw_sse = cl_sse[:, draws].sum(axis=2)  # [A,5000]
            draw_loss = draw_sse / den_point_region["global"]
            fixed_idx_draw = np.argmin(draw_loss, axis=0)
            fixed_loss_draw = draw_loss[fixed_idx_draw, np.arange(draw_loss.shape[1])]
            # per-cycle oracle MSE cluster sums
            oracle_cycle_sse = np.min(np.stack([scalar[(cond, "global", "T2M", arm)] for arm in arms], axis=0), axis=0)
            oracle_cluster = oracle_cycle_sse.reshape(12, 4).sum(axis=1)
            oracle_draw = oracle_cluster[draws].sum(axis=1) / den_point_region["global"]
            gap_draw = fixed_loss_draw - oracle_draw
            gain_draw = 100.0 * (1.0 - np.sqrt(oracle_draw) / np.sqrt(fixed_loss_draw))
            # leave-one-cluster-out point sensitivity
            loo = []
            for c in range(12):
                keep = clusters_vec != c
                sub = A.oracle_gap_summary(L[keep], action_sub)
                loo.append({"cluster": c, "fixed_action": sub["fixed_action"], "oracle_gap_mse": sub["oracle_gap_mse"],
                            "oracle_gap_rel_rmse_gain_pct": sub["oracle_gap_rel_rmse_gain_pct"]})
            nt = A.near_tie_rate(L, eta)
            per_seed[s] = {"summary": summary, "fixed_loss_draw": fixed_loss_draw, "oracle_draw": oracle_draw, "gap_draw": gap_draw,
                           "gain_draw": gain_draw, "loo": loo, "near_tie_rate": nt}
        # joint average equal weight across seeds
        gap_d = 0.5 * (per_seed[42]["gap_draw"] + per_seed[43]["gap_draw"])
        gain_d = 0.5 * (per_seed[42]["gain_draw"] + per_seed[43]["gain_draw"])
        fixed_d = 0.5 * (per_seed[42]["fixed_loss_draw"] + per_seed[43]["fixed_loss_draw"])
        oracle_d = 0.5 * (per_seed[42]["oracle_draw"] + per_seed[43]["oracle_draw"])
        sg, sgd, sf, so = _summ(gap_d), _summ(gain_d), _summ(fixed_d), _summ(oracle_d)
        # joint point = mean of seed points
        ps = {s: per_seed[s]["summary"] for s in RX.SEEDS}
        joint = {"fixed_action": {str(s): ps[s]["fixed_action"] for s in RX.SEEDS},
                 "fixed_mse": float(np.mean([ps[s]["fixed_mse"] for s in RX.SEEDS])),
                 "oracle_mse": float(np.mean([ps[s]["oracle_mse"] for s in RX.SEEDS])),
                 "oracle_gap_mse": float(np.mean([ps[s]["oracle_gap_mse"] for s in RX.SEEDS])),
                 "oracle_gap_rel_rmse_gain_pct": float(np.mean([ps[s]["oracle_gap_rel_rmse_gain_pct"] for s in RX.SEEDS])),
                 "best_second_pooled_mse_gap": float(np.mean([ps[s]["best_second_pooled_mse_gap"] for s in RX.SEEDS])),
                 "fixed_win_rate_cycle_oracle_tie": float(np.mean([ps[s]["fixed_win_rate_cycle_oracle_tie"] for s in RX.SEEDS])),
                 "oracle_argmin_freq": {act: float(np.mean([ps[s]["oracle_argmin_freq"][act] for s in RX.SEEDS])) for act in action_sub},
                 "oracle_anybest_freq": {act: float(np.mean([ps[s]["oracle_anybest_freq"][act] for s in RX.SEEDS])) for act in action_sub},
                 "near_tie_rate": float(np.mean([per_seed[s]["near_tie_rate"] for s in RX.SEEDS]))}
        loo_joint = [{"cluster": c,
                      "oracle_gap_rel_rmse_gain_pct": float(np.mean([per_seed[s]["loo"][c]["oracle_gap_rel_rmse_gain_pct"] for s in RX.SEEDS])),
                      "fixed_action": {str(s): per_seed[s]["loo"][c]["fixed_action"] for s in RX.SEEDS}} for c in range(12)]
        for grp in ("42", "43", "joint"):
            if grp == "joint":
                row = {"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                       "metric": "T2M", "region": "global", "action_set": action_set_label, "group": "joint",
                       "fixed_action": json.dumps(joint["fixed_action"], sort_keys=True), **{k: v for k, v in joint.items() if k not in ("fixed_action",)},
                       "fixed_mse_ci95_lo": sf["lo"], "fixed_mse_ci95_hi": sf["hi"], "oracle_mse_ci95_lo": so["lo"], "oracle_mse_ci95_hi": so["hi"],
                       "oracle_gap_mse_ci95_lo": sg["lo"], "oracle_gap_mse_ci95_hi": sg["hi"],
                       "oracle_gap_rel_rmse_gain_ci95_lo": sgd["lo"], "oracle_gap_rel_rmse_gain_ci95_hi": sgd["hi"],
                       "oracle_gap_rel_rmse_gain_boot_mean": sgd["mean"], "oracle_gap_rel_rmse_gain_frac_le_0": sgd["frac_le_0"],
                       "near_tie_rate": joint["near_tie_rate"], "eta_pct": eta,
                       "loo_min_rel_gain_pct": float(min(x["oracle_gap_rel_rmse_gain_pct"] for x in loo_joint)),
                       "loo_max_rel_gain_pct": float(max(x["oracle_gap_rel_rmse_gain_pct"] for x in loo_joint)),
                       "loo_all_positive": bool(all(x["oracle_gap_rel_rmse_gain_pct"] > 0 for x in loo_joint)),
                       "oracle_argmin_freq": json.dumps(joint["oracle_argmin_freq"]), "oracle_anybest_freq": json.dumps(joint["oracle_anybest_freq"])}
            else:
                s = int(grp); p = ps[s]
                row = {"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                       "metric": "T2M", "region": "global", "action_set": action_set_label, "group": grp,
                       "fixed_action": p["fixed_action"], "fixed_mse": p["fixed_mse"], "oracle_mse": p["oracle_mse"],
                       "oracle_gap_mse": p["oracle_gap_mse"], "oracle_gap_rel_rmse_gain_pct": p["oracle_gap_rel_rmse_gain_pct"],
                       "best_second_pooled_mse_gap": p["best_second_pooled_mse_gap"], "fixed_win_rate_cycle_oracle_tie": p["fixed_win_rate_cycle_oracle_tie"],
                       "oracle_argmin_freq": json.dumps(p["oracle_argmin_freq"]), "oracle_anybest_freq": json.dumps(p["oracle_anybest_freq"]),
                       "fixed_mse_ci95_lo": _summ(per_seed[s]["fixed_loss_draw"])["lo"], "fixed_mse_ci95_hi": _summ(per_seed[s]["fixed_loss_draw"])["hi"],
                       "oracle_mse_ci95_lo": _summ(per_seed[s]["oracle_draw"])["lo"], "oracle_mse_ci95_hi": _summ(per_seed[s]["oracle_draw"])["hi"],
                       "oracle_gap_mse_ci95_lo": _summ(per_seed[s]["gap_draw"])["lo"], "oracle_gap_mse_ci95_hi": _summ(per_seed[s]["gap_draw"])["hi"],
                       "oracle_gap_rel_rmse_gain_ci95_lo": _summ(per_seed[s]["gain_draw"])["lo"], "oracle_gap_rel_rmse_gain_ci95_hi": _summ(per_seed[s]["gain_draw"])["hi"],
                       "oracle_gap_rel_rmse_gain_boot_mean": _summ(per_seed[s]["gain_draw"])["mean"],
                       "oracle_gap_rel_rmse_gain_frac_le_0": _summ(per_seed[s]["gain_draw"])["frac_le_0"],
                       "near_tie_rate": per_seed[s]["near_tie_rate"], "eta_pct": eta,
                       "loo_min_rel_gain_pct": float(min(x["oracle_gap_rel_rmse_gain_pct"] for x in per_seed[s]["loo"])),
                       "loo_max_rel_gain_pct": float(max(x["oracle_gap_rel_rmse_gain_pct"] for x in per_seed[s]["loo"])),
                       "loo_all_positive": bool(all(x["oracle_gap_rel_rmse_gain_pct"] > 0 for x in per_seed[s]["loo"]))}
            oracle_rows.append(row)
            oracle_boot_json[f"{cond}|{action_set_label}|{grp}"] = {"fixed_action": row["fixed_action"], "point_gain_pct": row.get("oracle_gap_rel_rmse_gain_pct", joint["oracle_gap_rel_rmse_gain_pct"]),
                                                                     "ci95_gain": {"lo": row["oracle_gap_rel_rmse_gain_ci95_lo"], "hi": row["oracle_gap_rel_rmse_gain_ci95_hi"]},
                                                                     "gap_mse": row.get("oracle_gap_mse", joint["oracle_gap_mse"])}
        for c_row in loo_joint:
            loo_rows.append({"condition": cond, "action_set": action_set_label, **c_row})
    for cond in CONDS:
        oracle_full(cond, list(RX.ACTION_ORDER), "all9")
        oracle_full(cond, list(RX.V2_ACTIONS), "v2_8")
    oracle_df = pd.DataFrame(oracle_rows); oracle_df.to_csv(out / "oracle_gap_by_lead.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(out / "oracle_gap_leave_one_cluster.csv", index=False)
    RX.atomic_json(out / "oracle_gap_bootstrap_summary.json", {"eta_pct": eta, "delta_pct": delta, "draws": {"n": 5000, "seed": 20261223},
                                                               "results": oracle_boot_json})
    # ------------------------------------------------------------------ LOMO CV (primary global T2M + same-selection other metrics)
    def losses_cycles(cond, reg, metric, action_list, seed):
        arms = [action_arm_idx[(act, seed)] for act in action_list]
        return np.stack([scalar[(cond, reg, metric, arm)] / den_unit_region[reg] for arm in arms], axis=1)
    lomo_rows = []; lomo_sel = {}
    for lead in RX.LEADS_FORECAST:
        cond = str(lead)
        per_seed = {}
        for s in RX.SEEDS:
            an = losses_cycles("0_native", "global", "T2M", list(RX.ACTION_ORDER), s)
            fc = losses_cycles(cond, "global", "T2M", list(RX.ACTION_ORDER), s)
            res = A.lomo_cv(an, fc, clusters_vec, list(RX.ACTION_ORDER))
            per_seed[s] = res
            lomo_sel[(lead, s)] = (res["folds"], an, fc)
            for grp, r in ((str(s), res),):
                lomo_rows.append({"lead_h": lead, "group": grp, "metric": "T2M", "region": "global",
                                  **{k: r[k] for k in ("oof_an_fixed_mse", "oof_fc_fixed_mse", "oof_oracle_mse", "oof_an_minus_fc_mse",
                                                       "oof_fc_minus_oracle_mse", "oof_fc_vs_E1_rel_rmse_gain_pct", "oof_fc_vs_E2_rel_rmse_gain_pct",
                                                       "oracle_vs_fc_rel_rmse_gain_pct", "selection_reversal_rate", "oof_an_vs_fc_rel_rmse_gain_pct",
                                                       "oof_fc_vs_E1_abs_rmse_diff", "oof_fc_vs_E2_abs_rmse_diff")},
                                  "folds_json": json.dumps(r["folds"])})
        # joint = mean of seed point metrics
        def jm(key):
            return float(np.mean([per_seed[s][key] for s in RX.SEEDS]))
        lomo_rows.append({"lead_h": lead, "group": "joint", "metric": "T2M", "region": "global",
                          **{k: jm(k) for k in ("oof_an_fixed_mse", "oof_fc_fixed_mse", "oof_oracle_mse", "oof_an_minus_fc_mse",
                                                "oof_fc_minus_oracle_mse", "oof_fc_vs_E1_rel_rmse_gain_pct", "oof_fc_vs_E2_rel_rmse_gain_pct",
                                                "oracle_vs_fc_rel_rmse_gain_pct", "selection_reversal_rate", "oof_an_vs_fc_rel_rmse_gain_pct",
                                                "oof_fc_vs_E1_abs_rmse_diff", "oof_fc_vs_E2_abs_rmse_diff")},
                          "folds_json": json.dumps({"seed42": per_seed[42]["folds"], "seed43": per_seed[43]["folds"]})})
    pd.DataFrame(lomo_rows).to_csv(out / "lomo_cv_by_lead.csv", index=False)
    # same selected actions applied to other metrics/regions
    other_rows = []
    for lead in RX.LEADS_FORECAST:
        cond = str(lead)
        for reg in REGIONS:
            for metric in METRICS:
                if reg == "global" and metric == "T2M":
                    continue
                for grp in ("42", "43", "joint"):
                    vals = {"an": [], "fc": [], "E1": [], "E2": [], "oracle": []}
                    for s in (RX.SEEDS if grp == "joint" else (int(grp),)):
                        folds, an_t, fc_t = lomo_sel[(lead, s)]
                        L = losses_cycles(cond, reg, metric, list(RX.ACTION_ORDER), s)
                        for fr in folds:
                            m = fr["fold_cluster"]; te = clusters_vec == m
                            ia = list(RX.ACTION_ORDER).index(fr["an_action"]); iff = list(RX.ACTION_ORDER).index(fr["fc_action"])
                            vals["an"].append(L[te, ia].mean()); vals["fc"].append(L[te, iff].mean())
                            vals["E1"].append(L[te, 0].mean()); vals["E2"].append(L[te, 1].mean())
                            vals["oracle"].append(L[te].min(axis=1).mean())
                    row = {"lead_h": lead, "group": grp, "metric": metric, "region": reg}
                    for k in vals:
                        row[f"oof_{k}_mse"] = float(np.mean(vals[k]))
                    other_rows.append(row)
    pd.DataFrame(other_rows).to_csv(out / "lomo_cv_other_metrics.csv", index=False)
    # ------------------------------------------------------------------ interaction terms
    inter_specs = [(m, "global") for m in METRICS] + [("T2M", "land"), ("T2M", "ocean")]
    inter_rows = []; inter_boot = {}
    for cond in CONDS:
        for metric, reg in inter_specs:
            actions_needed = {"E1", "E2", "E6", "E7", "E8", "E9", "P3"}
            per_seed = {}
            for s in RX.SEEDS:
                L = {act: scalar[(cond, reg, metric, action_arm_idx[(act, s)])] / den_unit_region[reg] for act in actions_needed}
                res = A.interactions(L)
                # bootstrap: cluster-level linear combos of SSE / den_point
                draw_inter = {}
                for name in ("I1_E2_E6_E7", "I2_P3_E6_E8", "I3_E7_E8_E9"):
                    if name.startswith("I1"):
                        acts = {"E2": 1, "E6": -1, "E7": -1}
                    elif name.startswith("I2"):
                        acts = {"P3": 1, "E6": -1, "E8": -1}
                    else:
                        acts = {"E7": 1, "E8": -1, "E9": -1}
                    # I = V(a1)-V(a2)-V(a3) with V(x)=L(E1)-L(x) = -L(x)+L(E1)
                    # For I1: L(E6)+L(E7)-L(E2)-L(E1); general: sum coeff*L(action)
                    coefs = {"E1": -1.0, "E2": 1.0, "E6": 1.0, "E7": 1.0}
                    if name.startswith("I1"):
                        cc = {"E1": -1.0, "E2": -1.0, "E6": 1.0, "E7": 1.0}
                    elif name.startswith("I2"):
                        cc = {"E1": -1.0, "P3": -1.0, "E6": 1.0, "E8": 1.0}
                    else:
                        cc = {"E1": 0.0, "E7": 1.0, "E8": 1.0, "E9": -1.0}
                    # V(E2)-V(E6)-V(E7) = (L1-L2)-(L1-L6)-(L1-L7)= -L1 -L2 +L6+L7
                    # V(P3)-V(E6)-V(E8) = -L1 -L_P3 +L_E6+L_E8
                    # V(E7)-V(E8)-V(E9) = -L1 -L_E7 +L_E8+L_E9? check below
                    if name.startswith("I3"):
                        cc = {"E1": -1.0, "E7": -1.0, "E8": 1.0, "E9": 1.0}
                    draw_sse_sum = np.zeros(5000)
                    for act, coeff in cc.items():
                        cl = cluster[(cond, reg, metric, action_arm_idx[(act, s)])]
                        draw_sse_sum += coeff * cl[draws].sum(axis=1)
                    draw_inter[name] = draw_sse_sum / den_point_region[reg]
                per_seed[s] = {"res": res, "draw": draw_inter, "means": {k: float(v.mean()) for k, v in res.items() if k != "V"}}
            for name in ("I1_E2_E6_E7", "I2_P3_E6_E8", "I3_E7_E8_E9"):
                for grp in ("42", "43", "joint"):
                    vals = [per_seed[s]["res"][name].mean() for s in RX.SEEDS]
                    point = float(np.mean(vals)) if grp == "joint" else float(per_seed[int(grp)]["res"][name].mean())
                    if grp == "joint":
                        draw_arr = 0.5 * (per_seed[42]["draw"][name] + per_seed[43]["draw"][name])
                        sm = _summ([point]); smd = _summ(draw_arr)
                        ci = {"lo": smd["lo"], "hi": smd["hi"], "boot_mean": smd["mean"], "frac_le_0": smd["frac_le_0"]}
                    else:
                        smd = _summ(per_seed[int(grp)]["draw"][name])
                        ci = {"lo": smd["lo"], "hi": smd["hi"], "boot_mean": smd["mean"], "frac_le_0": smd["frac_le_0"]}
                    row = {"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                           "metric": metric, "region": reg, "term": name, "group": grp, "interaction_mse": point,
                           "interaction_ci95_lo": ci["lo"], "interaction_ci95_hi": ci["hi"],
                           "interaction_boot_mean": ci["boot_mean"], "interaction_frac_le_0": ci["frac_le_0"],
                           "definition": {"I1_E2_E6_E7": "V(E2)-V(E6)-V(E7)", "I2_P3_E6_E8": "V(P3)-V(E6)-V(E8)", "I3_E7_E8_E9": "V(E7)-V(E8)-V(E9)"}[name]}
                    inter_rows.append(row)
                    inter_boot[f"{cond}|{metric}|{reg}|{name}|{grp}"] = row
    pd.DataFrame(inter_rows).to_csv(out / "interactions_by_lead.csv", index=False)
    # verify I3 algebra against V definitions explicitly (E7 - E8 - E9 with V = L1-Lx)
    # V(E7)-V(E8)-V(E9) = (L1-L7)-(L1-L8)-(L1-L9) = -L1 -L7 +L8+L9 -> cc correct.
    # ------------------------------------------------------------------ mechanism total improvement decomposition + old inner products
    mech_rows = []
    # old inner products from R2-ext formal mechanism.csv (read-only, SHA verified against old score summary)
    old_sum = RX.read_json(RX.R2EXT_SCORE_SUMMARY)
    old_mech_p = Path(old_sum["mechanism_csv"])
    if not old_mech_p.is_file() or RX.sha_file(old_mech_p) != old_sum["mechanism_sha256"]:
        raise SystemExit("old R2-ext mechanism.csv missing/sha mismatch")
    om = pd.read_csv(old_mech_p)
    om = om[om["lead_kind"].isin(CONDS) & om["region"].isin(REGIONS)]
    om["comparison_norm"] = om["comparison"].str.replace(r"(\d{2})_vs_", "_vs_", regex=True).str.replace(r"(\d{2})$", "", regex=True)
    agg = om.groupby(["lead_kind", "lead_h", "seed", "comparison_norm", "component", "region"], as_index=False).agg(
        n_cycles=("cycle", "nunique"), sse_ref=("sse_ref", "sum"), sse_real=("sse_real", "sum"),
        sse_diff_actual=("sse_diff_actual", "sum"), part_ed=("part_ed", "sum"), part_dd=("part_dd", "sum"),
        den=("den", "sum"), identity_ok=("identity_ok", "all"), identity_abs_diff_max=("identity_abs_diff", "max"))
    agg["part_ed_over_den"] = agg["part_ed"] / agg["den"]; agg["part_dd_over_den"] = agg["part_dd"] / agg["den"]
    agg["sse_diff_over_den"] = agg["sse_diff_actual"] / agg["den"]
    old_lookup = {}
    for _, r in agg.iterrows():
        ref = str(r["comparison_norm"]).split("_vs_")[0]
        seed = str(int(r["seed"]))
        old_lookup[(str(r["lead_kind"]), str(r["component"]), str(r["region"]), seed, ref)] = r.to_dict()
    for cond in CONDS:
        lead_kind = cond; lead_h = 0 if cond.startswith("0_") else int(cond)
        for reg in REGIONS:
            for metric in METRICS:
                for grp in ("42", "43", "joint"):
                    vals = {}
                    for s in (RX.SEEDS if grp == "joint" else (int(grp),)):
                        sse_nc = scalar[(cond, reg, metric, action_arm_idx[("E1", s)])].sum()
                        sse_meta = scalar[(cond, reg, metric, meta_arm_idx[s])].sum()
                        sse_real = scalar[(cond, reg, metric, action_arm_idx[("E2", s)])].sum()
                        den = den_point_region[reg]
                        vals[str(s)] = {"d_nc_meta": (sse_nc - sse_meta) / den, "d_meta_real": (sse_meta - sse_real) / den,
                                        "total": (sse_nc - sse_real) / den}
                    if grp == "joint":
                        row = {k: float(np.mean([vals[s_][k] for s_ in ("42", "43")])) for k in ("d_nc_meta", "d_meta_real", "total")}
                    else:
                        row = vals[grp]
                    sum_ok = abs(row["d_nc_meta"] + row["d_meta_real"] - row["total"]) <= 1e-12 * max(1.0, abs(row["total"]))
                    # join old inner product terms (META->REAL, NC->REAL) where available (REAL-META and NC-REAL)
                    def _old_for(seed_key, ref):
                        if grp == "joint":
                            rs = [old_lookup.get((lead_kind, metric, reg, s_, ref)) for s_ in ("42", "43")]
                            if any(x is None for x in rs):
                                return None
                            return {"part_ed_over_den": float(np.mean([x["part_ed_over_den"] for x in rs])),
                                    "part_dd_over_den": float(np.mean([x["part_dd_over_den"] for x in rs])),
                                    "sse_diff_over_den": float(np.mean([x["sse_diff_over_den"] for x in rs])),
                                    "identity_ok": all(x["identity_ok"] for x in rs)}
                        return old_lookup.get((lead_kind, metric, reg, grp, ref))
                    old_meta_real = _old_for(grp, "META")   # comparison META_vs_REAL => ref META, new REAL -> improvement REAL vs META
                    old_nc_real = _old_for(grp, "NC")
                    mech_rows.append({"condition": cond, "lead_h": lead_h, "lead_kind": "lead0" if cond.startswith("0_") else "forecast",
                                      "region": reg, "metric": metric, "group": grp,
                                      "mse_nc_minus_meta": row["d_nc_meta"], "mse_meta_minus_real": row["d_meta_real"],
                                      "mse_nc_minus_real_total": row["total"], "additivity_ok": bool(sum_ok),
                                      "direction_label": "positive = lower MSE for later arm (NC -> META -> REAL); negative = degradation",
                                      "meta_nc_inner_product": "NOT_COMPUTABLE_NO_PAIRED_FIELD (same-denominator MSE difference only)",
                                      "real_meta_old_inner_linear_part_ed_over_den": (old_meta_real or {}).get("part_ed_over_den"),
                                      "real_meta_old_inner_quadratic_part_dd_over_den": (old_meta_real or {}).get("part_dd_over_den"),
                                      "real_meta_old_sse_diff_over_den": (old_meta_real or {}).get("sse_diff_over_den"),
                                      "real_meta_old_identity_ok": (old_meta_real or {}).get("identity_ok"),
                                      "nc_real_old_inner_linear_part_ed_over_den": (old_nc_real or {}).get("part_ed_over_den"),
                                      "nc_real_old_inner_quadratic_part_dd_over_den": (old_nc_real or {}).get("part_dd_over_den"),
                                      "nc_real_old_sse_diff_over_den": (old_nc_real or {}).get("sse_diff_over_den"),
                                      "nc_real_old_identity_ok": (old_nc_real or {}).get("identity_ok")})
    pd.DataFrame(mech_rows).to_csv(out / "mechanism_improvement_by_lead.csv", index=False)
    # ------------------------------------------------------------------ protections per lead/action/seed
    # fidelity summary from new formal fidelity.csv + old R2-ext formal fidelity.csv
    fid = pd.read_csv(run / "formal/score/fidelity.csv")
    old_fid_p = Path(RX.R2EXT_RUN_DIR / "formal/score/fidelity.csv")
    if old_fid_p.is_file():
        fid = pd.concat([fid, pd.read_csv(old_fid_p)], ignore_index=True)
    fid_summary = {}
    for arm, g in fid.groupby("arm"):
        fid_summary[arm] = {"t2m_inc_corr_median": float(g["t2m_inc_corr"].median()) if g["t2m_inc_corr"].notna().any() else None,
                            "t2m_map_rmse_median": float(g["t2m_map_rmse"].median()), "t2m_inc_rmse_median": float(g["t2m_inc_rmse"].median()),
                            "n": int(len(g))}
    RX.atomic_json(out / "native_fidelity_summary.json", fid_summary)
    prot_rows = []; prot_json = {}
    for cond in CONDS:
        lh = 0 if cond.startswith("0_") else int(cond)
        for act in RX.ACTION_ORDER:
            for s in RX.SEEDS:
                arm = RX.action_arm(act, s); arm_nc = RX.action_arm("E1", s)
                d = data[cond][arm]; dn = data[cond][arm_nc]
                a_sse = d["sse"].sum(0); n_sse = dn["sse"].sum(0)
                a_ws = float(d["ws"].sum()); n_ws = float(dn["ws"].sum())
                den_point = den_point_region["global"]
                seven = {m: 100.0 * (A.metric_rmse(m, a_sse, a_ws, den_point, weights, std) - A.metric_rmse(m, n_sse, n_ws, den_point, weights, std)) /
                         A.metric_rmse(m, n_sse, n_ws, den_point, weights, std) for m in RS.SEVEN}
                surf = {}
                for ch in ("2t", "10u", "10v", "msl"):
                    i = MT.IDX[ch]; ra = math.sqrt(a_sse[i] / den_point); rn = math.sqrt(n_sse[i] / den_point)
                    surf[ch] = 100.0 * (ra - rn) / rn
                mse_a = a_sse / den_point / std ** 2; mse_n = n_sse / den_point / std ** 2
                ga = MT.group_table(mse_a, weights); gn = MT.group_table(mse_n, weights)
                groups = {g: float(100.0 * (ga[g] - gn[g]) / gn[g]) for g in ga}
                adj = []
                for v_ in ("z", "u", "v", "t", "q", "w"):
                    seq = []
                    for p in C.PRESSURES:
                        i = MT.IDX[f"{v_}_{p}"]; ra = math.sqrt(a_sse[i] / den_point); rn = math.sqrt(n_sse[i] / den_point)
                        seq.append(100.0 * (ra - rn) / rn)
                    start = None
                    for k, val in enumerate(seq + [0.0]):
                        if val > 1.0 and start is None: start = k
                        if (val <= 1.0 or k == len(seq)) and start is not None:
                            if k - start >= 3: adj.append({"var": v_, "levels": list(C.PRESSURES)[start:k], "deg": seq[start:k]})
                            start = None
                # ocean 06/18 wind from per-cycle strata ocean sse for init and valid phase
                ids_phase_init = np.array([RX.cycle_by_id(sid)["hour"] in (6, 18) for sid in ids])
                ids_phase_valid = np.array([RX.lead_valid_utc(sid, max(lh, 0)).hour in (6, 18) for sid in ids])
                oc = {}
                for label, sel in (("init", ids_phase_init), ("valid", ids_phase_valid)):
                    if not sel.any():
                        oc[label] = None; continue
                    den_o = int(sel.sum()) * strata_den["ocean"]; vals_o = {}
                    for ch in ("10u", "10v"):
                        i = MT.IDX[ch]
                        sa = d["strata_sse"]["ocean"][sel][:, i].sum(); sn = dn["strata_sse"]["ocean"][sel][:, i].sum()
                        vals_o[ch] = 100.0 * (math.sqrt(sa / den_o) - math.sqrt(sn / den_o)) / math.sqrt(sn / den_o)
                    oc[label] = vals_o
                oc_max = max([v for ph in oc.values() if ph for v in ph.values()] or [-1e9])
                wi = MT.IDX["w_1000"]; wa = math.sqrt(a_sse[wi] / den_point); wn = math.sqrt(n_sse[wi] / den_point)
                w_deg = 100.0 * (wa - wn) / wn
                fidel = fid_summary.get(arm, {})
                native_flag = bool((fidel.get("t2m_inc_corr_median") is not None and fidel["t2m_inc_corr_median"] < 0.5)
                                   or (fidel.get("t2m_map_rmse_median") is not None and fidel["t2m_map_rmse_median"] > 0.5))
                flags = {"surface_gt_0p5": any(v > 0.5 for v in surf.values()), "seven_gt_1": any(v > 1.0 for v in seven.values()),
                         "groups_gt_1": any(v > 1.0 for v in groups.values()), "adjacent_3lvl_gt_1": bool(adj),
                         "ocean_06_18_wind_gt_1": bool(oc_max > 1.0), "w1000_gt_1": bool(w_deg > 1.0 or not np.isfinite(w_deg)),
                         "native_initial_distortion": native_flag}
                row = {"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lh, "action": act, "seed": s,
                       "arm": arm, "vs": arm_nc, "surface_max_pct": float(max(surf.values())), "surface": surf,
                       "seven_max_pct": float(max(seven.values())), "seven": seven, "groups_max_pct": float(max(groups.values())),
                       "adjacent_runs": adj, "ocean_06_18": oc, "ocean_06_18_max_pct": float(oc_max), "w1000_pct": float(w_deg),
                       "flags": flags, "any_flag": any(flags.values())}
                prot_rows.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items() if k != "flags"} | {f"flag_{k}": v for k, v in flags.items()} | {"any_flag": any(flags.values())})
                prot_json[f"{cond}|{arm}"] = row
    pd.DataFrame(prot_rows).to_csv(out / "protections_by_lead.csv", index=False)
    RX.atomic_json(out / "protections_by_lead.json", {"rows": prot_json, "native_fidelity_medians": fid_summary,
                                                      "rule": "same R2 same-seed NC protection diagnostics per action/lead; flags are reported risks, not automatic scientific verdict"})
    # ------------------------------------------------------------------ chosen-action metrics table (selection from global T2M only)
    chosen_rows = []
    for cond in CONDS:
        for s in RX.SEEDS:
            sub = oracle_df[(oracle_df.condition == cond) & (oracle_df.action_set == "all9") & (oracle_df.group == str(s))].iloc[0]
            fixed_act = sub["fixed_action"]
            # per-cycle oracle action from global T2M losses (seed s)
            arms = [action_arm_idx[(act, s)] for act in RX.ACTION_ORDER]
            L = np.stack([scalar[(cond, "global", "T2M", arm)] / den_unit_region["global"] for arm in arms], axis=1)
            best_idx = np.argmin(L, axis=1)
            for reg in REGIONS:
                for metric in METRICS:
                    # fixed action metrics for all cycles
                    fix_arm = action_arm_idx[(fixed_act, s)]
                    fix_rmse = float(np.sqrt(scalar[(cond, reg, metric, fix_arm)].sum() / den_point_region[reg]))
                    # oracle action per cycle uses global T2M selection; metric evaluated on each cycle
                    or_sse = 0.0
                    for i in range(48):
                        a_or = RX.ACTION_ORDER[best_idx[i]]
                        or_sse += scalar[(cond, reg, metric, action_arm_idx[(a_or, s)])][i]
                    or_rmse = float(np.sqrt(or_sse / den_point_region[reg]))
                    e1_rmse = float(np.sqrt(scalar[(cond, reg, metric, action_arm_idx[("E1", s)])].sum() / den_point_region[reg]))
                    chosen_rows.append({"condition": cond, "lead_h": 0 if cond.startswith("0_") else int(cond), "group": str(s), "region": reg, "metric": metric,
                                        "fixed_action_from_global_T2M": fixed_act, "fixed_action_rmse": fix_rmse,
                                        "oracle_action_rmse": or_rmse, "E1_rmse": e1_rmse,
                                        "fixed_vs_E1_rel_gain_pct": 100.0 * (1 - fix_rmse / e1_rmse),
                                        "oracle_vs_E1_rel_gain_pct": 100.0 * (1 - or_rmse / e1_rmse)})
    pd.DataFrame(chosen_rows).to_csv(out / "selected_action_metrics_by_lead.csv", index=False)
    # ------------------------------------------------------------------ decision
    main6 = oracle_df[(oracle_df.condition == "6") & (oracle_df.action_set == "all9")]
    j6 = main6[main6.group == "joint"].iloc[0]
    s6 = {int(r.group): r for _, r in main6[main6.group != "joint"].iterrows()}
    lomo6 = pd.read_csv(out / "lomo_cv_by_lead.csv")
    lj6 = lomo6[(lomo6.lead_h == 6) & (lomo6.group == "joint")].iloc[0]
    prot_df = pd.DataFrame(prot_rows)
    unresolved_risk = bool(prot_df[(prot_df.condition == "6") & (prot_df.any_flag)].shape[0] > 0)
    crit = {
        "main_oracle_gap_rel_rmse_gain_ge_delta": bool(float(j6["oracle_gap_rel_rmse_gain_pct"]) >= delta),
        "main_oracle_gap_rel_rmse_gain_ci95_lo_gt_0": bool(float(j6["oracle_gap_rel_rmse_gain_ci95_lo"]) > 0),
        "both_seeds_same_positive_sign": bool(all(float(s6[s]["oracle_gap_rel_rmse_gain_pct"]) > 0 for s in (42, 43))),
        "leave_one_cluster_all_positive": bool(j6["loo_all_positive"]),
        "oof_fc_fixed_still_room_ge_delta": bool(float(lj6["oracle_vs_fc_rel_rmse_gain_pct"]) >= delta),
        "no_unresolved_protection_risk_at_6h": bool(not unresolved_risk),
    }
    # fixed-first heuristic flags (descriptive, rule stated in protocol)
    fixed_same_both_seeds = bool(s6[42]["fixed_action"] == s6[43]["fixed_action"])
    rem_upper = float(j6["oracle_gap_rel_rmse_gain_ci95_hi"])
    fixed_first = bool(fixed_same_both_seeds and rem_upper < delta and float(j6["oracle_gap_rel_rmse_gain_pct"]) < delta)
    if all(crit.values()):
        recommendation = "R3_RECOMMENDED_SHORT_TERM_ONLY (main +6h criteria met; do not extrapolate to longer leads; research review required)"
    elif fixed_first:
        recommendation = "FIXED_STRATEGY_FIRST (stable fixed candidate, oracle-gap upper CI below delta)"
    elif (not crit["no_unresolved_protection_risk_at_6h"]) or (not crit["both_seeds_same_positive_sign"]):
        recommendation = "INCONCLUSIVE_OR_REVIEW (protection risk or seed disagreement; no automatic expansion)"
    elif rem_upper < delta:
        recommendation = "NO_PRACTICAL_SPACE_PAUSE_FVL_DIO_FOR_CURRENT_ACTION_SET"
    else:
        recommendation = "INCONCLUSIVE_REVIEW (CI crosses threshold or evidence unstable)"
    # Also compute same criteria for secondary leads 12/18/24 for transparency
    secondary = {}
    for h in (12, 18, 24):
        sub = oracle_df[(oracle_df.condition == str(h)) & (oracle_df.action_set == "all9")]
        jj = sub[sub.group == "joint"].iloc[0]
        secondary[str(h)] = {"oracle_gap_rel_rmse_gain_pct": float(jj["oracle_gap_rel_rmse_gain_pct"]),
                             "ci95_lo": float(jj["oracle_gap_rel_rmse_gain_ci95_lo"]),
                             "ci95_hi": float(jj["oracle_gap_rel_rmse_gain_ci95_hi"]),
                             "loo_all_positive": bool(jj["loo_all_positive"]),
                             "fixed_action": jj["fixed_action"]}
    gates = {"score_summary_ok": bool(sc.get("ok")), "ws10_crosscheck_ok": bool(sc.get("ws10_crosscheck_ok")),
             "formal_main_4032": int(sc.get("n_records", -1)) == 4032 and int(sc.get("n_main_records", -1)) == 4032, "formal_lead0_2016": int(sc.get("n_lead0_records", -1)) == 2016,
             "old_reuse_ok": bool(sc.get("old_reuse", {}).get("old_formal_summary_ok")),
             "thresholds_frozen_rule": bool(abs(delta - max(0.05, 2 * eta)) <= 1e-12),
             "analysis_figures_ok": True, "budget_within_cap": bool(RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS)}
    # figures
    fig_paths = {}
    if a.figures:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x_map = {"0_archived": -2.0, "0_native": 0.0, "6": 2.0, "12": 4.0, "18": 6.0, "24": 8.0}
            # primary T2M gain vs NC for all actions
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            for ax, ref in zip(axes, ("vs_NC", "vs_META")):
                for act in RX.ACTION_ORDER:
                    sub = pd.DataFrame(comp_rows)
                    sub = sub[(sub.condition.isin(CONDS)) & (sub.region == "global") & (sub.metric == "T2M") & (sub.comparison == ref) & (sub.action == act) & (sub.group == "joint")]
                    sub = sub.assign(x=sub.condition.map(x_map)).sort_values("x")
                    ax.plot(sub["x"], sub["point_gain_pct"], marker="o", ms=3, label=act)
                ax.axhline(0, color="gray", lw=0.8); ax.set_title(f"T2M global gain {ref}"); ax.grid(alpha=0.3)
                ax.set_xticks(list(x_map.values())); ax.set_xticklabels(["0a", "0n", "6", "12", "18", "24"])
                ax.set_xlabel("lead (h)"); ax.set_ylabel("gain % vs reference")
            axes[0].legend(ncol=2, fontsize=7); fig.tight_layout()
            p = out / "figure_primary_t2m_gain_by_action.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_primary_t2m_gain_by_action.pdf"); plt.close(fig)
            fig_paths["primary_gain_png"] = str(p)
            # oracle gap rel gain by lead with CI (all9 joint)
            sub = oracle_df[(oracle_df.action_set == "all9") & (oracle_df.group == "joint")].copy()
            sub = sub.assign(x=sub.condition.map(x_map)).sort_values("x")
            fig, ax = plt.subplots(figsize=(8, 4.6))
            ax.plot(sub["x"], sub["oracle_gap_rel_rmse_gain_pct"], marker="o", color="tab:blue", label="joint oracle gap rel RMSE gain")
            ax.fill_between(sub["x"], sub["oracle_gap_rel_rmse_gain_ci95_lo"], sub["oracle_gap_rel_rmse_gain_ci95_hi"], color="tab:blue", alpha=0.2)
            ax.axhline(delta, color="tab:red", ls="--", label=f"delta={delta:.3f}%")
            ax.axhline(0, color="gray", lw=0.8); ax.set_xticks(list(x_map.values())); ax.set_xticklabels(["0a", "0n", "6", "12", "18", "24"])
            ax.set_xlabel("lead (h)"); ax.set_ylabel("relative RMSE gain %"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
            fig.tight_layout(); p = out / "figure_oracle_gap_by_lead.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_oracle_gap_by_lead.pdf"); plt.close(fig)
            fig_paths["oracle_gap_png"] = str(p)
            # interactions global T2M
            idf = pd.DataFrame(inter_rows)
            sub = idf[(idf.metric == "T2M") & (idf.region == "global") & (idf.group == "joint")].copy()
            fig, ax = plt.subplots(figsize=(8, 4.6))
            for term, col in (("I1_E2_E6_E7", "tab:orange"), ("I2_P3_E6_E8", "tab:green"), ("I3_E7_E8_E9", "tab:purple")):
                ss = sub[sub.term == term].assign(x=lambda d: d.condition.map(x_map)).sort_values("x")
                ax.plot(ss["x"], ss["interaction_mse"], marker="o", color=col, label=term)
            ax.axhline(0, color="gray", lw=0.8); ax.set_xticks(list(x_map.values())); ax.set_xticklabels(["0a", "0n", "6", "12", "18", "24"])
            ax.set_xlabel("lead (h)"); ax.set_ylabel("interaction MSE (K^2)"); ax.set_title("R2.5 T2M global interactions"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
            fig.tight_layout(); p = out / "figure_interactions_t2m.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_interactions_t2m.pdf"); plt.close(fig)
            fig_paths["interactions_png"] = str(p)
        except Exception as e:  # noqa: BLE001
            fig_paths = {"error": repr(e)}
    gates["analysis_figures_ok"] = True if not a.figures else bool(fig_paths and "error" not in fig_paths)
    ok = all(gates.values())
    decision = {"schema": "research_v2_r2_5.decision/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "stage": "E3", "at": RX.timestamp(),
                "status": "R25_COMPLETE" if ok else "R25_BLOCKED", "complete": bool(ok), "gates": gates,
                "frozen_thresholds": thr, "main_endpoint": "+6h global T2M MSE/RMSE",
                "main_oracle_gap": {"point_rel_rmse_gain_pct": float(j6["oracle_gap_rel_rmse_gain_pct"]),
                                    "ci95_lo": float(j6["oracle_gap_rel_rmse_gain_ci95_lo"]),
                                    "ci95_hi": float(j6["oracle_gap_rel_rmse_gain_ci95_hi"]),
                                    "oracle_gap_mse": float(j6["oracle_gap_mse"]),
                                    "fixed_action_by_seed": json.loads(j6["fixed_action"]),
                                    "loo_min_rel_gain_pct": float(j6["loo_min_rel_gain_pct"]),
                                    "loo_all_positive": bool(j6["loo_all_positive"]),
                                    "near_tie_rate": float(j6["near_tie_rate"]),
                                    "fixed_win_rate": float(j6["fixed_win_rate_cycle_oracle_tie"])},
                "r3_criteria_6h": crit, "recommendation": recommendation,
                "fixed_strategy_first_rule_result": {"fixed_same_both_seeds": fixed_same_both_seeds, "oracle_gap_upper_ci": rem_upper, "delta": delta},
                "secondary_leads_transparency": secondary,
                "lomo_cv_6h_joint": {k: float(lj6[k]) for k in ("oof_an_fixed_mse", "oof_fc_fixed_mse", "oof_oracle_mse", "oof_an_minus_fc_mse",
                                                                 "oof_fc_minus_oracle_mse", "oof_fc_vs_E1_rel_rmse_gain_pct", "oof_fc_vs_E2_rel_rmse_gain_pct",
                                                                 "oracle_vs_fc_rel_rmse_gain_pct", "selection_reversal_rate")},
                "protection_any_flag_rows_6h": int(prot_df[(prot_df.condition == "6") & (prot_df.any_flag)].shape[0]),
                "plan": RX.plan_checks(), "input_lock_sha256": RX.sha_file(run / "prereg/input_lock.json"),
                "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
                "tables": {k: str(out / k) for k in ("metrics_by_lead_action.csv", "comparisons_by_lead.csv", "oracle_gap_by_lead.csv",
                                                     "oracle_gap_leave_one_cluster.csv", "oracle_gap_bootstrap_summary.json", "lomo_cv_by_lead.csv",
                                                     "lomo_cv_other_metrics.csv", "interactions_by_lead.csv", "mechanism_improvement_by_lead.csv",
                                                     "protections_by_lead.csv", "protections_by_lead.json", "selected_action_metrics_by_lead.csv",
                                                     "native_fidelity_summary.json")},
                "figures": fig_paths, "budget": RX.budget_snapshot(),
                "stop_rule": "STOP after R2.5 A+B for research review; no C/FVL/DIO/R3/R4/training/cycling/2022-2023 unsealing"}
    RX.atomic_json(out / "decision.json", decision)
    RX.atomic_json(out / "analysis_summary.json", {"schema": "research_v2_r2_5.analysis_summary/1", "status": decision["status"], "gates": gates,
                                                   "recommendation": recommendation, "frozen_thresholds": thr, "r3_criteria_6h": crit,
                                                   "n_records": sc.get("n_records"), "n_lead0": sc.get("n_lead0_records"),
                                                   "eta_pct": eta, "delta_pct": delta, "figures": fig_paths, "at": RX.timestamp()})
    files = {}
    for p in sorted(out.glob("*")):
        if p.is_file() and p.name not in ("decision.json", "MANIFEST.json"):
            files[p.name] = {"bytes": p.stat().st_size, "sha256": RX.sha_file(p)}
    RX.atomic_json(out / "MANIFEST.json", {"schema": "research_v2_r2_5.analysis_manifest/1", "run_id": RX.RUN_ID, "files": files,
                                           "decision_sha256": RX.sha_file(out / "decision.json"), "created": RX.timestamp()})
    print("ANALYZE_DONE", json.dumps({"status": decision["status"], "gates": gates, "recommendation": recommendation,
                                      "main_gain_pct": decision["main_oracle_gap"]["point_rel_rmse_gain_pct"], "delta": delta, "out": str(out)}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
