#!/usr/bin/env python3
"""Research V2 · R2-ext E3 CPU analysis (no model forward, no target decode).

Reads the formal + diagnostic streaming score records, builds per-lead absolute RMSE / gain tables, shared
season-stratified date-cluster bootstrap (same draws across all arms/seeds/leads/metrics), per-seed/season/phase/
leave-one-cluster, per-lead protections and T2M land/ocean/global panels, diagnostic per-lead score/field noise,
streaming mechanism summary, curves and the R2EXT_COMPLETE / R2EXT_BLOCKED engineering decision.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

METRICS = tuple(RS.SEVEN) + ("J",)
DISPLAY = {"Z500": ("gpm", 1.0 / 9.80665, "m2/s2"), "T850": ("K", 1.0, "K"), "T2M": ("K", 1.0, "K"), "WS10": ("m/s", 1.0, "m/s"),
           "MSLP": ("hPa", 1e-2, "Pa"), "Q700": ("g/kg", 1e3, "kg/kg"), "WV850": ("m/s", 1.0, "m/s"), "J": ("dimensionless", 1.0, "dimensionless")}
CONDITIONS = ["0_archived", "0_native"] + [str(l) for l in RX.LEADS_FORECAST]
COMPARISONS = ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC", "REAL_vs_BG", "NC_vs_BG", "META_vs_BG")
STRATA = ("land", "ocean", "high_terrain", "low_terrain")


def arm_name(kind: str, seed: int) -> str:
    return "BG" if kind == "BG" else f"{kind}{seed}"


def comp_arms(comp: str) -> tuple[str, str]:
    return RX.PAIRS[comp]["ref"], RX.PAIRS[comp]["new"]


def lead_h_of(cond: str) -> int:
    return 0 if cond in ("0_archived", "0_native") else int(cond)


def metric_rmse(metric: str, sse_sum: np.ndarray, ws_sum: float | None, den: float, weights: np.ndarray, std: np.ndarray) -> float:
    return float(RS.metric_values_from_sums(metric, sse_sum, ws_sum, den, weights, std))



def metric_point_fields(metric: str, sse_sum: np.ndarray, ws_sum: float | None, den: float,
                        weights: np.ndarray, std: np.ndarray) -> tuple[float, float]:
    """Return (RMSE, its own numerator) for one seed and the common denominator.

    The exported numerator must carry the named metric's units, not a sum of
    heterogeneous physical channels. WS10 uses its saved speed SSE; WV850
    selects just u/v at 850 hPa; J is the effective weighted normalised SSE.
    """
    s = np.asarray(sse_sum, dtype=np.float64)
    if s.shape != (len(MT.IDX),) or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("invalid pooled channel SSE")
    if not math.isfinite(den) or den <= 0:
        raise ValueError("invalid metric denominator")
    rmse = metric_rmse(metric, s, ws_sum, den, weights, std)
    if metric == "WS10":
        numerator = float(ws_sum)
    elif metric == "J":
        numerator = float((s / np.asarray(std, dtype=np.float64) ** 2
                           * np.asarray(weights, dtype=np.float64)).sum())
    else:
        numerator = float(s[[MT.IDX[c] for c in RS.METRIC_CHANNELS[metric]]].sum())
    if (not math.isfinite(numerator) or numerator < 0
            or not math.isclose(numerator, den * rmse ** 2, rel_tol=2e-12, abs_tol=0.0)):
        raise ValueError(f"metric numerator/RMSE contract failed: {metric}")
    return rmse, numerator


def gain_arrays(metric: str, new_sse, ref_sse, new_ws, ref_ws, den, weights, std):
    return RS.gain_from_sums(metric, new_sse, ref_sse, new_ws, ref_ws, den, weights, std)


def summarize(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)), "frac_le_0": float((a <= 0).mean()), "n": int(len(a))}


def _load_conditions(formal_dir: Path) -> tuple[dict, dict]:
    """Return cond_data[cond][arm] = {'sse': [48,82], 'ws': [48]} and records dict for main forecast conds."""
    recs = RX.read_jsonl(formal_dir / "score/records.jsonl")
    lead0 = RX.read_jsonl(formal_dir / "score/lead0_records.jsonl")
    ids = list(RX.FIXED_IDS); id_ix = {s: i for i, s in enumerate(ids)}
    cond_data = {c: {} for c in CONDITIONS}
    by_cond_rec = {c: {} for c in CONDITIONS}
    for r in recs:
        cond = str(r["lead_h"])
        arm = r["arm"]
        cond_data[cond].setdefault(arm, {"sse": np.full((48, 82), np.nan), "ws": np.full(48, np.nan)})
        i = id_ix[r["sample_id"]]
        cond_data[cond][arm]["sse"][i] = np.asarray(r["sse"], dtype=np.float64)
        cond_data[cond][arm]["ws"][i] = float(r["sse_extra"]["ws10"])
        by_cond_rec[cond][(r["sample_id"], arm, 1)] = r
    for r in lead0:
        cond = r["lead"]
        arm = r["arm"]
        cond_data[cond].setdefault(arm, {"sse": np.full((48, 82), np.nan), "ws": np.full(48, np.nan)})
        i = id_ix[r["sample_id"]]
        cond_data[cond][arm]["sse"][i] = np.asarray(r["sse"], dtype=np.float64)
        cond_data[cond][arm]["ws"][i] = float(r["sse_extra"]["ws10"])
        by_cond_rec[cond][(r["sample_id"], arm, 1)] = r
    for cond in CONDITIONS:
        for arm, d in cond_data[cond].items():
            if np.isnan(d["sse"]).any() or np.isnan(d["ws"]).any():
                raise SystemExit(f"incomplete formal records cond={cond} arm={arm}")
    return cond_data, by_cond_rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None); ap.add_argument("--out", default=None); ap.add_argument("--scope", default="formal", choices=("formal", "diag"))
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir) if a.run_dir else RX.RUN_DIR
    if run is None:
        raise SystemExit("run dir required")
    out = Path(a.out) if a.out else (run / "formal/analysis"); out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    formal_dir = run / "formal"
    if a.scope == "formal":
        sc = RX.read_json(formal_dir / "score/score_summary.json")
        if not sc.get("ok"):
            raise SystemExit("formal score summary not ok — refusing analysis")
        cond_data, by_cond_rec = _load_conditions(formal_dir)
    else:
        cond_data, by_cond_rec = {}, {}
    # common denominators
    stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]
    den_unit = float(MT.DEN_UNIT); den_point = 48.0 * den_unit
    strata_den = {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in ST.StaticFields().strata().items()}
    draws = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=RX.BOOT["n"], seed=RX.BOOT["seed"])
    den_draw = draws.shape[1] * 4 * den_unit
    # cluster sums / draw summaries per cond+arm
    cluster = {}
    for cond in CONDITIONS:
        cluster[cond] = {}
        for arm, d in cond_data[cond].items():
            cs = np.stack([d["sse"][i * 4:(i + 1) * 4].sum(0) for i in range(12)])
            cw = np.stack([d["ws"][i * 4:(i + 1) * 4].sum() for i in range(12)])
            cluster[cond][arm] = {"cs": cs, "cw": cw, "draw_sse": cs[draws].sum(1), "draw_ws": cw[draws].sum(1)}
    # ------------------------------------------------------------------ absolute RMSE by lead/arm/metric
    rmse_rows = []
    for cond in CONDITIONS:
        for metric in METRICS:
            # per actual arm per seed
            for arm in RX.ARMS:
                seed = RX.ARM_INFO[arm]["seed"]
                d = cond_data[cond][arm]; cs = cluster[cond][arm]["cs"]
                val = metric_rmse(metric, cs.sum(0), float(cluster[cond][arm]["cw"].sum()), den_point, weights, std)
                rmse_rows.append({"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond),
                                  "metric": metric, "arm": arm, "seed": seed, "group": str(seed), "rmse": val,
                                  "rmse_display": val * DISPLAY[metric][1], "display_unit": DISPLAY[metric][0], "den": den_point, "n_cycles": 48})
            for kind in ("NC", "META", "REAL"):
                vals = [metric_rmse(metric, cluster[cond][f"{kind}{s}"]["cs"].sum(0), float(cluster[cond][f"{kind}{s}"]["cw"].sum()), den_point, weights, std) for s in RX.SEEDS]
                rmse_rows.append({"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond),
                                  "metric": metric, "arm": kind, "seed": -1, "group": "joint", "rmse": float(np.mean(vals)),
                                  "rmse_display": float(np.mean(vals)) * DISPLAY[metric][1], "display_unit": DISPLAY[metric][0], "den": den_point, "n_cycles": 48})
    pd.DataFrame(rmse_rows).to_csv(out / "rmse_by_lead_arm.csv", index=False)
    # ------------------------------------------------------------------ gains + bootstrap all cond/metric/comparison/group
    gain_rows = []; boot_json = {}
    for cond in CONDITIONS:
        for metric in METRICS:
            for comp in COMPARISONS:
                rk, nk = comp_arms(comp)
                per = {}
                for s in RX.SEEDS:
                    ra, na = arm_name(rk, s), arm_name(nk, s)
                    if ra not in cluster[cond] or na not in cluster[cond]:
                        continue
                    cr = cluster[cond][ra]; cn = cluster[cond][na]
                    gd = gain_arrays(metric, cn["draw_sse"], cr["draw_sse"], cn["draw_ws"], cr["draw_ws"], den_draw, weights, std)
                    rn, sn = metric_point_fields(metric, cn["cs"].sum(0), float(cn["cw"].sum()), den_point, weights, std)
                    rr, sr = metric_point_fields(metric, cr["cs"].sum(0), float(cr["cw"].sum()), den_point, weights, std)
                    pt = 100.0 * (rr - rn) / rr
                    per[s] = {"draw": gd, "point": float(pt), "rmse_new": rn, "rmse_ref": rr,
                              "sse_new": sn, "sse_ref": sr}
                if not per:
                    continue
                groups = {"42": (per[42]["draw"], per[42]["point"], per[42]["rmse_new"], per[42]["rmse_ref"], per[42]["sse_new"], per[42]["sse_ref"]),
                          "43": (per[43]["draw"], per[43]["point"], per[43]["rmse_new"], per[43]["rmse_ref"], per[43]["sse_new"], per[43]["sse_ref"]),
                          "joint": (0.5 * (per[42]["draw"] + per[43]["draw"]), 0.5 * (per[42]["point"] + per[43]["point"]),
                                    0.5 * (per[42]["rmse_new"] + per[43]["rmse_new"]), 0.5 * (per[42]["rmse_ref"] + per[43]["rmse_ref"]),
                                    0.5 * (per[42]["sse_new"] + per[43]["sse_new"]), 0.5 * (per[42]["sse_ref"] + per[43]["sse_ref"]))}
                for grp, (gd, pt, rn, rr, sn, sr) in groups.items():
                    sm = summarize(gd)
                    row = {"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond), "metric": metric,
                           "comparison": comp, "group": grp, "point_gain_pct": float(pt), "boot_mean": sm["mean"], "ci95_lo": sm["lo"], "ci95_hi": sm["hi"],
                           "frac_le_0": sm["frac_le_0"], "rmse_new_point": float(rn), "rmse_ref_point": float(rr), "rmse_abs_diff_new_minus_ref": float(rn - rr),
                           "sse_new_point": float(sn), "sse_ref_point": float(sr), "sse_diff_new_minus_ref": float(sn - sr),
                           "rmse_display_new": float(rn) * DISPLAY[metric][1], "rmse_display_ref": float(rr) * DISPLAY[metric][1],
                           "rmse_aggregation": "mean_seed_rmse" if grp == "joint" else "seed_rmse",
                           "sse_aggregation": "mean_seed_metric_sse" if grp == "joint" else "seed_metric_sse",
                           "n_boot": 5000, "n_clusters": 12,
                           "n_cycles": 48, "den": den_point, "den_unit": den_unit}
                    gain_rows.append(row)
                    boot_json[f"{cond}|{metric}|{comp}|{grp}"] = {"point": float(pt), "ci95": sm, "rmse_new": float(rn), "rmse_ref": float(rr),
                                                                   "rmse_abs_diff": float(rn - rr), "sse_diff": float(sn - sr),
                                                                   "sse_aggregation": "mean_seed_metric_sse" if grp == "joint" else "seed_metric_sse"}
    gains_df = pd.DataFrame(gain_rows); gains_df.to_csv(out / "gains_by_lead.csv", index=False)
    RX.atomic_json(out / "bootstrap_summary.json", {"schema": "research_v2_r2_ext.bootstrap/1", "bootstrap": {**RX.BOOT, "n_cycles": 48, "den_unit": den_unit, "den_per_draw": den_draw,
                                                                                                               "rule": "12 R2 date clusters grouped by season (3/season), sample 3 of 3 with replacement per season keeping all 4 phases; 5000 draws RNG 20261223; same draw indices shared across all arms/seeds/leads/metrics; per draw per seed pool float64 SSE then sqrt; joint = equal-weight mean of two seed gains; point CI is not a simultaneous curve band"},
                                                    "results": boot_json, "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"]})
    # ------------------------------------------------------------------ T2M strata (global/land/ocean + high/low) gain + bootstrap
    strata_sse = {}
    for cond in CONDITIONS:
        strata_sse[cond] = {}
        for arm in RX.ARMS:
            strata_sse[cond][arm] = {}
            rows = [by_cond_rec[cond][(sid, arm, 1)] for sid in RX.FIXED_IDS]
            for st in STRATA:
                sse_arr = np.stack([np.asarray(r["strata"][st]["sse"], dtype=np.float64) for r in rows])
                ws_arr = np.asarray([float(r["strata"][st]["ws10_sse"]) for r in rows], dtype=np.float64)
                cs = np.stack([sse_arr[i * 4:(i + 1) * 4].sum(0) for i in range(12)])
                cw = np.stack([ws_arr[i * 4:(i + 1) * 4].sum() for i in range(12)])
                strata_sse[cond][arm][st] = {"cs": cs, "cw": cw, "draw_sse": cs[draws].sum(1), "draw_ws": cw[draws].sum(1)}
    strata_gain_rows = []; strata_all_rows = []
    for cond in CONDITIONS:
        for st in STRATA:
            den_st = 48.0 * strata_den[st]
            for metric in METRICS:
                for arm in RX.ARMS:
                    seed = RX.ARM_INFO[arm]["seed"]; cs = strata_sse[cond][arm][st]["cs"]; cw = strata_sse[cond][arm][st]["cw"]
                    val = metric_rmse(metric, cs.sum(0), float(cw.sum()), den_st, weights, std)
                    strata_all_rows.append({"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond),
                                            "stratum": st, "metric": metric, "arm": arm, "seed": seed, "rmse": val, "den": den_st})
                for kind in ("NC", "META", "REAL"):
                    vals = []
                    for s in RX.SEEDS:
                        arm = f"{kind}{s}"; vals.append(metric_rmse(metric, strata_sse[cond][arm][st]["cs"].sum(0), float(strata_sse[cond][arm][st]["cw"].sum()), den_st, weights, std))
                    strata_all_rows.append({"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond),
                                            "stratum": st, "metric": metric, "arm": kind, "seed": -1, "rmse": float(np.mean(vals)), "den": den_st})
            # T2M bootstrap vs META/NC for all regions
            for comp in ("REAL_vs_META", "REAL_vs_NC"):
                rk, nk = comp_arms(comp)
                per = {}
                for s in RX.SEEDS:
                    ra, na = arm_name(rk, s), arm_name(nk, s)
                    cr = strata_sse[cond][ra][st]; cn = strata_sse[cond][na][st]
                    gd = gain_arrays("T2M", cn["draw_sse"], cr["draw_sse"], cn["draw_ws"], cr["draw_ws"], den_st, weights, std)
                    rn = metric_rmse("T2M", cn["cs"].sum(0), float(cn["cw"].sum()), den_st, weights, std)
                    rr = metric_rmse("T2M", cr["cs"].sum(0), float(cr["cw"].sum()), den_st, weights, std)
                    per[s] = (gd, 100.0 * (rr - rn) / rr, rn, rr)
                for grp, (gd, pt, rn, rr) in {"joint": (0.5 * (per[42][0] + per[43][0]), 0.5 * (per[42][1] + per[43][1]), 0.5 * (per[42][2] + per[43][2]), 0.5 * (per[42][3] + per[43][3])),
                                              "42": per[42], "43": per[43]}.items():
                    sm = summarize(gd)
                    strata_gain_rows.append({"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lead_h_of(cond),
                                             "stratum": st, "metric": "T2M", "comparison": comp, "group": grp, "point_gain_pct": float(pt),
                                             "ci95_lo": sm["lo"], "ci95_hi": sm["hi"], "frac_le_0": sm["frac_le_0"], "rmse_new_point": float(rn),
                                             "rmse_ref_point": float(rr), "rmse_abs_diff": float(rn - rr), "n_boot": 5000, "den": den_st})
    pd.DataFrame(strata_all_rows).to_csv(out / "strata_metrics_by_lead.csv", index=False)
    strata_gain_df = pd.DataFrame(strata_gain_rows); strata_gain_df.to_csv(out / "t2m_strata_gains.csv", index=False)
    # ------------------------------------------------------------------ season/phase point metrics (main arms, seed/joint)
    season_rows = []
    ids = list(RX.FIXED_IDS)
    def _sel_group(cond, gtype, gval):
        if gtype == "season":
            return np.array([RX.season_of(RX.cycle_by_id(s)["month"]) == gval for s in ids])
        if gtype == "phase":
            return np.array([RX.cycle_by_id(s)["hour"] == gval for s in ids])
        if gtype == "valid_phase":
            lh_ = lead_h_of(cond)
            return np.array([RX.lead_valid_utc(s, lh_).hour == gval for s in ids])
        return np.zeros(48, dtype=bool)
    for cond in CONDITIONS:
        lh = lead_h_of(cond)
        for gtype, vals in (("season", list(RX.SEASONS)), ("phase", [0, 6, 12, 18]), ("valid_phase", [0, 6, 12, 18])):
            for gv in vals:
                sel = _sel_group(cond, gtype, gv)
                if not sel.any():
                    continue
                den_g = int(sel.sum()) * den_unit
                for metric in METRICS:
                    for arm in RX.ARMS:
                        sse_sum = cond_data[cond][arm]["sse"][sel].sum(0); ws_sum = float(cond_data[cond][arm]["ws"][sel].sum())
                        val = metric_rmse(metric, sse_sum, ws_sum, den_g, weights, std)
                        season_rows.append({"condition": cond, "lead_h": lh, "group_type": gtype, "group_value": str(gv), "metric": metric,
                                            "arm": arm, "seed": RX.ARM_INFO[arm]["seed"], "rmse": val, "n_cycles": int(sel.sum()), "den": den_g})
    pd.DataFrame(season_rows).to_csv(out / "season_phase_metrics.csv", index=False)
    # ------------------------------------------------------------------ cluster & leave-one-cluster T2M
    cluster_rows = []; loo_rows = []; jk_json = {}
    for cond in CONDITIONS:
        for comp in ("REAL_vs_META", "REAL_vs_NC"):
            rk, nk = comp_arms(comp)
            for grp in ("42", "43", "joint"):
                per_c = []; per_loo = []
                for c in range(12):
                    vals = {}
                    for s in RX.SEEDS:
                        ra, na = arm_name(rk, s), arm_name(nk, s)
                        cr = cluster[cond][ra]; cn = cluster[cond][na]
                        gd = gain_arrays("T2M", cn["cs"][c], cr["cs"][c], float(cn["cw"][c]), float(cr["cw"][c]), 4 * den_unit, weights, std)
                        vals[s] = float(gd)
                    gval = vals[42] if grp == "42" else vals[43] if grp == "43" else 0.5 * (vals[42] + vals[43])
                    per_c.append(gval)
                    cluster_rows.append({"condition": cond, "lead_h": lead_h_of(cond), "comparison": comp, "group": grp, "cluster": c,
                                         "cluster_date": f"2021-{c + 1:02d}-05", "gain_pct": gval})
                for c in range(12):
                    vals = {}
                    for s in RX.SEEDS:
                        ra, na = arm_name(rk, s), arm_name(nk, s)
                        cr = cluster[cond][ra]; cn = cluster[cond][na]
                        gd = gain_arrays("T2M", cn["cs"].sum(0) - cn["cs"][c], cr["cs"].sum(0) - cr["cs"][c],
                                         float(cn["cw"].sum() - cn["cw"][c]), float(cr["cw"].sum() - cr["cw"][c]), 44 * den_unit, weights, std)
                        vals[s] = float(gd)
                    gval = vals[42] if grp == "42" else vals[43] if grp == "43" else 0.5 * (vals[42] + vals[43])
                    per_loo.append(gval)
                    loo_rows.append({"condition": cond, "lead_h": lead_h_of(cond), "comparison": comp, "group": grp, "left_out_cluster": c,
                                     "left_out_date": f"2021-{c + 1:02d}-05", "loo_gain_pct": gval})
                key = f"{cond}|{comp}|{grp}"
                jk_json[key] = {"per_day_gain_pct": per_c, "leave_one_out_gain_pct": per_loo, "min": float(min(per_loo)), "max": float(max(per_loo)),
                                "per_day_min": float(min(per_c)), "per_day_max": float(max(per_c)),
                                "sign_flip": bool((np.all(np.array(per_loo) > 0) is False and np.all(np.array(per_loo) < 0) is False) or (min(per_loo) < 0 < max(per_loo)))}
    pd.DataFrame(cluster_rows).to_csv(out / "cluster_gains_T2M.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(out / "leave_one_cluster_T2M.csv", index=False)
    RX.atomic_json(out / "leave_one_cluster_T2M_summary.json", jk_json)
    # ------------------------------------------------------------------ protections per lead (same-seed NC)
    # native fidelity medians from formal score fidelity.csv
    fid_p = formal_dir / "score/fidelity.csv"
    fid_summary = {}
    if fid_p.is_file():
        fdf = pd.read_csv(fid_p)
        for arm, g in fdf.groupby("arm"):
            fid_summary[arm] = {"t2m_inc_corr_median": float(g["t2m_inc_corr"].median()) if g["t2m_inc_corr"].notna().any() else None,
                                "t2m_map_rmse_median": float(g["t2m_map_rmse"].median()), "t2m_inc_rmse_median": float(g["t2m_inc_rmse"].median()),
                                "n": int(len(g))}
        RX.atomic_json(out / "native_fidelity_summary.json", fid_summary)
    prot_rows = []; prot_json = {}
    for cond in CONDITIONS:
        lh = lead_h_of(cond)
        valid_phase = np.array([RX.lead_valid_utc(s, lh).hour for s in ids])
        init_phase = np.array([RX.cycle_by_id(s)["hour"] for s in ids])
        for s in RX.SEEDS:
            arm_n = f"NC{s}"
            for kind in ("REAL", "META"):
                arm = f"{kind}{s}"
                a_sse = cond_data[cond][arm]["sse"].sum(0); n_sse = cond_data[cond][arm_n]["sse"].sum(0)
                a_ws = float(cond_data[cond][arm]["ws"].sum()); n_ws = float(cond_data[cond][arm_n]["ws"].sum())
                seven = {m: 100.0 * (metric_rmse(m, a_sse, a_ws, den_point, weights, std) - metric_rmse(m, n_sse, n_ws, den_point, weights, std)) /
                         metric_rmse(m, n_sse, n_ws, den_point, weights, std) for m in RS.SEVEN}
                surf = {}
                for ch in ("2t", "10u", "10v", "msl"):
                    i = MT.IDX[ch]; ra = math.sqrt(a_sse[i] / den_point); rn = math.sqrt(n_sse[i] / den_point)
                    surf[ch] = 100.0 * (ra - rn) / rn
                # groups
                mse_a = a_sse / den_point / std ** 2; mse_n = n_sse / den_point / std ** 2
                ga = MT.group_table(mse_a, weights); gn = MT.group_table(mse_n, weights)
                groups = {g: float(100.0 * (ga[g] - gn[g]) / gn[g]) for g in ga}
                # adjacent levels
                adj = []
                for v_ in ("z", "u", "v", "t", "q", "w"):
                    seq = []
                    for p in C.PRESSURES:
                        i = MT.IDX[f"{v_}_{p}"]; ra = math.sqrt(a_sse[i] / den_point); rn = math.sqrt(n_sse[i] / den_point)
                        seq.append(100.0 * (ra - rn) / rn)
                    start = None
                    for k, val in enumerate(seq + [0.0]):
                        if val > 1.0 and start is None:
                            start = k
                        if (val <= 1.0 or k == len(seq)) and start is not None:
                            if k - start >= 3:
                                adj.append({"var": v_, "levels": list(C.PRESSURES)[start:k], "deg": seq[start:k]})
                            start = None
                # ocean 06/18 wind (init and valid phase, worst; phase-specific ocean SSE from per-cycle records)
                oc = {}
                for label, keyname in (("init", "init_phase"), ("valid", "valid_phase")):
                    sel = np.array([(by_cond_rec[cond][(sid, arm, 1)][keyname] if keyname == "init_phase" else by_cond_rec[cond][(sid, arm, 1)]["valid_phase"]) in (6, 18) for sid in ids])
                    if not sel.any():
                        oc[label] = None; continue
                    den_o = int(sel.sum()) * strata_den["ocean"]
                    vals = {}
                    for ch in ("10u", "10v"):
                        i = MT.IDX[ch]
                        sa = sum(float(by_cond_rec[cond][(ids[j], arm, 1)]["strata"]["ocean"]["sse"][i]) for j in range(48) if sel[j])
                        sn = sum(float(by_cond_rec[cond][(ids[j], arm_n, 1)]["strata"]["ocean"]["sse"][i]) for j in range(48) if sel[j])
                        vals[ch] = 100.0 * (math.sqrt(sa / den_o) - math.sqrt(sn / den_o)) / math.sqrt(sn / den_o)
                    oc[label] = vals
                oc_max = max([v for ph in oc.values() if ph for v in ph.values()] or [-1e9])
                w_i = MT.IDX["w_1000"]; wa = math.sqrt(a_sse[w_i] / den_point); wn = math.sqrt(n_sse[w_i] / den_point)
                w_deg = 100.0 * (wa - wn) / wn
                fidel = fid_summary.get(arm, {})
                native_flag = bool((fidel.get("t2m_inc_corr_median") is not None and fidel["t2m_inc_corr_median"] < 0.5)
                                   or (fidel.get("t2m_map_rmse_median") is not None and fidel["t2m_map_rmse_median"] > 0.5))
                flags = {"surface_gt_0p5": any(v > 0.5 for v in surf.values()), "seven_gt_1": any(v > 1.0 for v in seven.values()),
                         "groups_gt_1": any(v > 1.0 for v in groups.values()), "adjacent_3lvl_gt_1": bool(adj),
                         "ocean_06_18_wind_gt_1": bool(oc_max > 1.0), "w1000_gt_1": bool(w_deg > 1.0 or not np.isfinite(w_deg)),
                         "native_initial_distortion": native_flag}
                row = {"condition": cond, "lead_kind": "lead0" if cond.startswith("0_") else "forecast", "lead_h": lh, "arm": arm, "vs": arm_n,
                       "surface_max_pct": float(max(surf.values())), "surface": surf, "seven_max_pct": float(max(seven.values())), "seven": seven,
                       "groups_max_pct": float(max(groups.values())), "adjacent_runs": adj, "ocean_06_18": oc, "ocean_06_18_max_pct": float(oc_max),
                       "w1000_pct": float(w_deg), "flags": flags, "any_flag": any(flags.values())}
                prot_rows.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items() if k != "flags"}
                                 | {f"flag_{k}": v for k, v in flags.items()} | {"any_flag": any(flags.values())})
                prot_json[f"{cond}|{arm}"] = row
    pd.DataFrame(prot_rows).to_csv(out / "protections_by_lead.csv", index=False)
    RX.atomic_json(out / "protections_by_lead.json", {"rows": prot_json, "native_fidelity_medians": fid_summary,
                                                      "rule": "same R2 same-seed NC protection diagnostics applied per lead; flags are reported risks, not an automatic scientific verdict"})
    # ------------------------------------------------------------------ diagnostic per-lead score/field noise
    diag_dir = run / "diag/score"; diag_summary = {}
    if (diag_dir / "records_diag.jsonl").is_file():
        drecs = RX.read_jsonl(diag_dir / "records_diag.jsonl")
        dmap = {}
        for r in drecs:
            dmap[(r["lead"], r["arm"], r["replicate"], r["sample_id"])] = r
        dids = list(RX.DIAG_IDS)
        noise_rows = []; ctrl_rows = []
        for lead in [str(l) for l in RX.LEADS_FORECAST]:
            for arm in RX.ARMS:
                for metric in METRICS:
                    vals = {}
                    for rep in (1, 2):
                        rows = [dmap.get((lead, arm, rep, sid)) for sid in dids]
                        if any(r is None for r in rows):
                            continue
                        sse_sum = sum(np.asarray(r["sse"], dtype=np.float64) for r in rows)
                        ws_sum = sum(float(r["sse_extra"]["ws10"]) for r in rows)
                        vals[rep] = metric_rmse(metric, sse_sum, ws_sum, 4 * den_unit, weights, std)
                    if 1 in vals and 2 in vals:
                        noise_rows.append({"lead_h": int(lead), "arm": arm, "metric": metric, "rmse_rep1": vals[1], "rmse_rep2": vals[2],
                                           "abs_diff": vals[2] - vals[1], "abs_rel_pct": abs(100.0 * (vals[2] - vals[1]) / vals[1]) if vals[1] else None})
            for ctrl in ("BG_zero", "BG_restart"):
                for metric in METRICS:
                    rows1 = [dmap.get((lead, "BG", 1, sid)) for sid in dids]
                    rowsc = [dmap.get((lead, ctrl, 1, sid)) for sid in dids]
                    if any(r is None for r in rows1 + rowsc):
                        continue
                    def pv(rows):
                        return metric_rmse(metric, sum(np.asarray(r["sse"], dtype=np.float64) for r in rows),
                                           sum(float(r["sse_extra"]["ws10"]) for r in rows), 4 * den_unit, weights, std)
                    r1, rc = pv(rows1), pv(rowsc)
                    ctrl_rows.append({"lead_h": int(lead), "control": ctrl, "metric": metric, "rmse_bg_r1": r1, "rmse_control": rc,
                                      "gain_pct_control_vs_bg_r1": 100.0 * (r1 - rc) / r1, "abs_rmse_diff": rc - r1})
        pd.DataFrame(noise_rows).to_csv(out / "diag_noise_by_lead.csv", index=False)
        pd.DataFrame(ctrl_rows).to_csv(out / "diag_controls_by_lead.csv", index=False)
        cc = RX.read_json(diag_dir / "control_checks.json") if (diag_dir / "control_checks.json").is_file() else []
        fc_rows = []
        for c in cc:
            fc_rows.append({"lead_h": c["lead_h"], "cycle": c["cycle"], "pair": c["pair"], "n_main": c["n_main"], "n_alarm": c["n_alarm"]})
        pd.DataFrame(fc_rows).to_csv(out / "diag_field_controls_by_lead.csv", index=False)
        ndf = pd.DataFrame(noise_rows)
        diag_summary = {"n_diag_records": len(drecs), "n_noise_rows": len(noise_rows), "max_abs_rel_pct_rep2_vs_rep1": float(ndf["abs_rel_pct"].max()) if len(ndf) else None,
                        "field_control_main_exceedances_total": int(sum(c["n_main"] for c in cc)),
                        "field_control_alarm_total": int(sum(c["n_alarm"] for c in cc)),
                        "note": "4-cycle fixed diagnostic only; per-lead descriptive noise, not a full-48 upper bound; field noise != skill score noise"}
        RX.atomic_json(out / "diagnostic_noise_summary.json", diag_summary)
    # ------------------------------------------------------------------ mechanism aggregate + identity verification
    mech_p = formal_dir / "score/mechanism.csv"; mech_summary = {}
    if mech_p.is_file():
        mdf = pd.read_csv(mech_p)
        def _bool_str(x): return str(x).strip().lower() in ("true", "1")
        id_ok = bool(mdf["identity_ok"].map(_bool_str).all()) if len(mdf) else False
        max_id = float(mdf["identity_abs_diff"].max()) if len(mdf) else None
        ag = mdf.groupby(["lead_kind", "lead_h", "seed", "comparison", "component", "region"], as_index=False).agg(
            n_cycles=("cycle", "nunique"), sse_ref=("sse_ref", "sum"), sse_real=("sse_real", "sum"),
            sse_diff_actual=("sse_diff_actual", "sum"), part_ed=("part_ed", "sum"), part_dd=("part_dd", "sum"),
            den=("den", "sum"), identity_ok=("identity_ok", "all"), identity_abs_diff_max=("identity_abs_diff", "max"))
        ag["sse_diff_over_den"] = ag["sse_diff_actual"] / ag["den"]
        ag["part_ed_over_den"] = ag["part_ed"] / ag["den"]
        ag["part_dd_over_den"] = ag["part_dd"] / ag["den"]
        ag["e_rms"] = np.sqrt(np.maximum(ag["sse_ref"], 0) / ag["den"])
        dd = -ag["part_dd"]
        ag["d_rms"] = np.sqrt(np.maximum(dd, 0) / ag["den"])
        ag["cos_d_vs_minus_e"] = np.where((dd > 0) & (ag["sse_ref"] > 0), (ag["part_ed"] / 2.0) / np.sqrt(np.maximum(dd * ag["sse_ref"], 1e-300)), np.nan)
        ag["d_zero_norm"] = dd == 0.0
        ag.to_csv(out / "mechanism_by_lead.csv", index=False)
        sel = ag[ag["component"].isin(["T2M", "Z500", "MSLP", "WV850"]) & (ag["region"].isin(["global", "land", "ocean"]))]
        mech_summary = {"identity_all_ok": id_ok, "identity_abs_diff_max": max_id, "n_raw_rows": int(len(mdf)), "n_agg_rows": int(len(ag)),
                        "note": "e=REF-ERA5 (REF=META or NC), d=REAL-REF; SSE_REF-SSE_REAL=-2<e,d>_w-||d||^2_w; descriptive, not causal; WV850 uses paired u/v vector"}
        RX.atomic_json(out / "mechanism_summary.json", mech_summary)
        # compact selected mechanism table csv
        sel.to_csv(out / "mechanism_selected_by_lead.csv", index=False)
    # ------------------------------------------------------------------ figures
    fig_paths = {}
    if a.figures and a.scope == "formal":
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            # x positions: -3 archived, 0 native, 6..72 forecast
            def x_of(cond):
                return -3.0 if cond == "0_archived" else 0.0 if cond == "0_native" else float(int(cond))
            mean_arm_rmse = {}
            for cond in CONDITIONS:
                for metric in METRICS:
                    d = {}
                    for kind in ("BG", "NC", "META", "REAL"):
                        if kind == "BG":
                            d[kind] = next(r for r in rmse_rows if r["condition"] == cond and r["metric"] == metric and r["arm"] == "BG" and r["group"] == "0")["rmse"]
                        else:
                            d[kind] = next(r for r in rmse_rows if r["condition"] == cond and r["metric"] == metric and r["arm"] == kind and r["group"] == "joint")["rmse"]
                    mean_arm_rmse[(cond, metric)] = d
            fig, axes = plt.subplots(2, 4, figsize=(19, 9))
            for ax, metric in zip(axes.ravel(), METRICS):
                u, fac, _ = DISPLAY[metric]
                for kind, color, marker in (("BG", "black", "o"), ("NC", "tab:blue", "s"), ("META", "tab:orange", "^"), ("REAL", "tab:green", "D")):
                    xs = [x_of(c) for c in CONDITIONS]
                    ys = [mean_arm_rmse[(c, metric)][kind] * fac for c in CONDITIONS]
                    ax.plot(xs, ys, color=color, marker=marker, ms=4, lw=1.5, label=kind)
                ax.set_title(f"{metric}" + (f" [{u}]" if u != "dimensionless" else "")); ax.grid(alpha=0.3)
                ax.set_xticks([-3, 0, 6, 18, 30, 42, 54, 66, 72]); ax.set_xticklabels(["0a", "0n", "6", "18", "30", "42", "54", "66", "72"], fontsize=7)
                if metric == "T2M":
                    ax.legend(fontsize=7)
            fig.supxlabel("lead (h); 0a = archived lead0, 0n = native lead0"); fig.supylabel("RMSE (display unit)")
            fig.suptitle("R2-ext: absolute physical RMSE across 0–72 h (two-seed mean; BG shared)", fontsize=12)
            fig.tight_layout(); p = out / "figure_seven_metrics_rmse.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_seven_metrics_rmse.pdf"); plt.close(fig)
            fig_paths["rmse_png"] = str(p)
            # gain curves with CI
            fig, axes = plt.subplots(2, 4, figsize=(19, 9))
            for ax, metric in zip(axes.ravel(), METRICS):
                for comp, color in (("REAL_vs_META", "tab:orange"), ("REAL_vs_NC", "tab:blue")):
                    sub = gains_df[(gains_df["metric"] == metric) & (gains_df["comparison"] == comp) & (gains_df["group"] == "joint") & (gains_df["lead_kind"] == "forecast")].sort_values("lead_h")
                    x = sub["lead_h"].values.astype(float); y = sub["point_gain_pct"].values; lo = sub["ci95_lo"].values; hi = sub["ci95_hi"].values
                    ax.plot(x, y, color=color, marker="o", ms=3, label=comp); ax.fill_between(x, lo, hi, color=color, alpha=0.15)
                ax.axhline(0, color="gray", lw=0.8); ax.set_title(metric); ax.grid(alpha=0.3); ax.set_xticks([6, 18, 30, 42, 54, 66, 72]); ax.tick_params(labelsize=7)
                if metric == "T2M":
                    ax.legend(fontsize=7)
            fig.supxlabel("lead (h), formal +6..72 h; shaded 95% pointwise date-cluster bootstrap CI (not simultaneous)")
            fig.supylabel("gain % = 100*(RMSE_ref-RMSE_REAL)/RMSE_ref")
            fig.suptitle("R2-ext: relative gain vs META/NC across +6..72 h", fontsize=12)
            fig.tight_layout(); p = out / "figure_seven_metrics_gain.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_seven_metrics_gain.pdf"); plt.close(fig)
            fig_paths["gain_png"] = str(p)
            # T2M global/land/ocean vs META/NC including lead0 archived/native
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
            for ax, st in zip(axes, ("global", "land", "ocean")):
                if st == "global":
                    sub_all = gains_df
                else:
                    sub_all = strata_gain_df
                for comp, color in (("REAL_vs_META", "tab:orange"), ("REAL_vs_NC", "tab:blue")):
                    if st == "global":
                        sub = sub_all[(sub_all["metric"] == "T2M") & (sub_all["comparison"] == comp) & (sub_all["group"] == "joint")].copy()
                        sub = sub.sort_values("lead_h")
                        x = [x_of(c) for c in sub["condition"]]
                    else:
                        sub = sub_all[(sub_all["stratum"] == st) & (sub_all["comparison"] == comp) & (sub_all["group"] == "joint")].copy()
                        sub = sub.sort_values("lead_h")
                        x = [x_of(c) for c in sub["condition"]]
                    y = sub["point_gain_pct"].values; lo = sub["ci95_lo"].values; hi = sub["ci95_hi"].values
                    ax.plot(x, y, color=color, marker="o", ms=3, label=comp); ax.fill_between(x, lo, hi, color=color, alpha=0.15)
                ax.axhline(0, color="gray", lw=0.8); ax.set_title(f"T2M vs META/NC — {st}"); ax.grid(alpha=0.3)
                ax.set_xticks([-3, 0, 6, 18, 30, 42, 54, 66, 72]); ax.set_xticklabels(["0a", "0n", "6", "18", "30", "42", "54", "66", "72"], fontsize=7)
                ax.set_xlabel("lead (h)"); ax.legend(fontsize=7)
            axes[0].set_ylabel("gain %")
            fig.suptitle("R2-ext: T2M global / land / ocean gain across 0–72 h (joint two-seed mean, 95% pointwise CI)", fontsize=10)
            fig.tight_layout(); p = out / "figure_t2m_global_land_ocean.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_t2m_global_land_ocean.pdf"); plt.close(fig)
            fig_paths["t2m_strata_png"] = str(p)
            # negative-effect panels
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
            for ax, metric in zip(axes, ("Z500", "MSLP", "WV850")):
                for comp, color in (("REAL_vs_META", "tab:orange"), ("REAL_vs_NC", "tab:blue")):
                    sub = gains_df[(gains_df["metric"] == metric) & (gains_df["comparison"] == comp) & (gains_df["group"] == "joint")].sort_values("lead_h")
                    x = [x_of(c) for c in sub["condition"]]
                    ax.plot(x, sub["point_gain_pct"].values, color=color, marker="o", ms=3, label=comp)
                    ax.fill_between(x, sub["ci95_lo"].values, sub["ci95_hi"].values, color=color, alpha=0.15)
                ax.axhline(0, color="gray", lw=0.8); ax.set_title(metric); ax.grid(alpha=0.3)
                ax.set_xticks([-3, 0, 6, 18, 30, 42, 54, 66, 72]); ax.set_xticklabels(["0a", "0n", "6", "18", "30", "42", "54", "66", "72"], fontsize=7)
                ax.legend(fontsize=7)
            fig.suptitle("R2-ext: Z500 / MSLP / WV850 gain vs META/NC (check persistence / inversion of small negative effects)", fontsize=10)
            fig.tight_layout(); p = out / "figure_negative_effects.png"; fig.savefig(p, dpi=150); fig.savefig(out / "figure_negative_effects.pdf"); plt.close(fig)
            fig_paths["negative_effects_png"] = str(p)
        except Exception as e:  # noqa: BLE001
            fig_paths = {"error": repr(e)}
    # ------------------------------------------------------------------ decision / summary / manifest
    gates = {"score_summary_ok": bool(sc.get("ok")), "anchor_cycles_ok": bool(sc.get("anchor_cycles_ok")), "anchor_s43_ok": bool(sc.get("anchor_s43_ok")),
             "ws10_two_paths_ok": bool(sc.get("ws10_crosscheck_ok")), "main_records_4032": int(sc.get("n_records", -1)) == 4032,
             "lead0_records_672": int(sc.get("n_lead0_records", -1)) == 672, "mechanism_identity_ok": bool(mech_summary.get("identity_all_ok", False)),
             "analysis_figures_ok": (True if not a.figures else bool(fig_paths and "error" not in fig_paths)), "budget_within_cap": bool(RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS)}
    diag_p = run / "diag/diagnostic_summary.json"
    gates["diag_summary_ok"] = bool(diag_p.is_file() and RX.read_json(diag_p).get("ok"))
    ok = all(gates.values())
    # descriptive advisory evidence flags (no automatic scientific verdict)
    advisory = {}
    t2m_long = gains_df[(gains_df["metric"] == "T2M") & (gains_df["group"] == "joint") & (gains_df["lead_kind"] == "forecast")]
    def _persist(metric, comp, sign="neg", min_frac=0.75):
        sub = gains_df[(gains_df["metric"] == metric) & (gains_df["comparison"] == comp) & (gains_df["group"] == "joint") & (gains_df["lead_kind"] == "forecast")].sort_values("lead_h")
        if sign == "neg":
            return bool((sub["point_gain_pct"] < 0).mean() >= min_frac and (sub["ci95_hi"] < 0).mean() >= min_frac)
        return bool((sub["point_gain_pct"] > 0).mean() >= min_frac and (sub["ci95_lo"] > 0).mean() >= min_frac)
    advisory = {"t2m_vs_meta_positive_frac_leads": float((t2m_long[t2m_long["comparison"] == "REAL_vs_META"]["point_gain_pct"] > 0).mean()),
                "t2m_vs_nc_positive_frac_leads": float((t2m_long[t2m_long["comparison"] == "REAL_vs_NC"]["point_gain_pct"] > 0).mean()),
                "t2m_vs_meta_ci_lo_gt0_frac": float((t2m_long[t2m_long["comparison"] == "REAL_vs_META"]["ci95_lo"] > 0).mean()),
                "t2m_vs_nc_ci_lo_gt0_frac": float((t2m_long[t2m_long["comparison"] == "REAL_vs_NC"]["ci95_lo"] > 0).mean()),
                "persistent_negative": {f"{m}_vs_{c}": _persist(m, c, "neg") for m in ("Z500", "MSLP", "WV850") for c in ("REAL_vs_META", "REAL_vs_NC")},
                "note": "advisory evidence summary only; research side decides FVL/DIO/pause; no automatic algorithm selection or pass/fail threshold"}
    for st in ("global", "land", "ocean"):
        sub = strata_gain_df[(strata_gain_df["stratum"] == st) & (strata_gain_df["comparison"] == "REAL_vs_META") & (strata_gain_df["group"] == "joint") & (strata_gain_df["lead_h"] == 72)]
        if len(sub):
            advisory[f"t2m_{st}_vs_META_at_72h"] = float(sub["point_gain_pct"].iloc[0])
    summary = {"schema": "research_v2_r2_ext.analysis_summary/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "at": RX.timestamp(),
               "status": "R2EXT_COMPLETE" if ok else "R2EXT_BLOCKED", "gates": gates, "advisory_only": advisory, "n_conditions": len(CONDITIONS),
               "n_gain_rows": len(gain_rows), "n_rmse_rows": len(rmse_rows), "n_protection_rows": len(prot_rows), "figures": fig_paths,
               "bootstrap": {"n": 5000, "seed": 20261223, "n_clusters": 12, "rule": "shared draws across all arms/seeds/leads/metrics; pointwise 95% CI only"},
               "mechanism_summary": mech_summary, "diagnostic_noise_summary": diag_summary,
               "protections_any_flag_counts": {k: int(sum(1 for r in prot_json.values() if r["flags"].get(k))) for k in list(next(iter(prot_json.values()))["flags"].keys())} if prot_json else {},
               "budget": RX.budget_snapshot(), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"]}
    RX.atomic_json(out / "analysis_summary.json", summary)
    decision = {"schema": "research_v2_r2_ext.decision/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "stage": "E3", "at": RX.timestamp(),
                "status": "R2EXT_COMPLETE" if ok else "R2EXT_BLOCKED", "complete": bool(ok), "gates": gates, "advisory_only": advisory,
                "plan": RX.plan_checks(), "input_lock_sha256": RX.sha_file(run / "prereg/input_lock.json"),
                "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256, "n_cycles": 48, "n_main_records": 4032, "n_lead0_records": 672,
                "tables": {k: str(out / k) for k in ("rmse_by_lead_arm.csv", "gains_by_lead.csv", "bootstrap_summary.json", "strata_metrics_by_lead.csv",
                                                      "t2m_strata_gains.csv", "season_phase_metrics.csv", "cluster_gains_T2M.csv", "leave_one_cluster_T2M.csv",
                                                      "protections_by_lead.csv", "protections_by_lead.json", "mechanism_by_lead.csv", "mechanism_selected_by_lead.csv",
                                                      "diag_noise_by_lead.csv", "diag_controls_by_lead.csv", "diag_field_controls_by_lead.csv")},
                "figures": fig_paths, "budget": RX.budget_snapshot(),
                "stop_rule": "STOP after R2-ext report; no training, no R3/FVL/DIO, no longer lead, no cycling, no 2022/2023 unsealing"}
    files = {}
    for p in sorted(out.glob("*")):
        if p.is_file() and p.name not in ("decision.json", "MANIFEST.json"):
            files[p.name] = {"bytes": p.stat().st_size, "sha256": RX.sha_file(p)}
    decision["tables_sha256"] = files
    RX.atomic_json(out / "decision.json", decision)
    RX.atomic_json(out / "MANIFEST.json", {"schema": "research_v2_r2_ext.analysis_manifest/1", "run_id": RX.RUN_ID, "status": decision["status"],
                                           "files": {**files, "decision.json": {"bytes": (out / "decision.json").stat().st_size, "sha256": RX.sha_file(out / "decision.json")}}})
    print("ANALYZE_DONE", json.dumps({"status": decision["status"], "gates": gates, "out": str(out), "wall_s": round(time.time() - t_all, 1)}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
