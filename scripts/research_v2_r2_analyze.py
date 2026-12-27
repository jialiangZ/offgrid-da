#!/usr/bin/env python3
"""Research V2 · R2 R2.3 analysis & decision (CPU only; reads saved scoring records / small-field evidence).

Computes the seven WB2-style physical RMSEs + J for lead0 (archived and native-regenerated) and +6 h forecasts,
the season-stratified 12-date-cluster paired bootstrap (3 date clusters with replacement per season, 5,000 draws,
RNG 20261223; seed-wise pooled SSE, equal-weight two-seed mean of gains), replicate score-noise η, BG zero/restart
control perturbation and η*, protections vs same-seed NC, fidelity/mechanism diagnostics, the pre-registered R2 pilot
verdict, figures and small tables.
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
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

ARMS = R2.ARMS
CONTROLS = ("BG_zero", "BG_restart")
COMPARISONS = ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC", "REAL_vs_BG", "NC_vs_BG", "META_vs_BG")
METRICS = RS.SEVEN + ("J",)
DISPLAY = {"Z500": ("gpm", 1.0 / W.G_STD, "m2/s2"), "T850": ("K", 1.0, "K"), "T2M": ("K", 1.0, "K"), "WS10": ("m/s", 1.0, "m/s"),
           "MSLP": ("hPa", 1e-2, "Pa"), "Q700": ("g/kg", 1e3, "kg/kg"), "WV850": ("m/s", 1.0, "m/s"), "J": ("dimensionless", 1.0, "dimensionless")}


def arm_name(kind: str, seed: int) -> str:
    return "BG" if kind == "BG" else f"{kind}{seed}"


def comp_arm_seed(comp: str) -> tuple[str, str]:
    return R2.PAIRS[comp]["ref"], R2.PAIRS[comp]["new"]


def summarize(a, lo=2.5, hi=97.5):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "lo": float(np.percentile(a, lo)), "hi": float(np.percentile(a, hi)), "frac_le_0": float((a <= 0).mean()), "n": int(len(a))}


def load_records(path: Path, ids: list[str]) -> dict:
    recs = R2.read_jsonl(path)
    out = {}
    for r in recs:
        key = (r["lead"], r["arm"], int(r["replicate"]))
        if r["sample_id"] not in ids:
            raise ValueError(f"record outside cohort: {r['sample_id']}")
        out.setdefault(key, {})[r["sample_id"]] = r
    return out, recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scope", default="formal", choices=("formal", "diag"))
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir) if a.run_dir else R2.RUN_DIR
    if run is None:
        raise SystemExit("run dir required")
    scope = a.scope
    out = Path(a.out) if a.out else (run / scope / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    ids = list(R2.FIXED_IDS) if scope == "formal" else list(R2.DIAG_IDS)
    score_dir = run / scope / "score"
    score_sum = R2.read_json(score_dir / "score_summary.json")
    raw, records = load_records(score_dir / "records.jsonl", ids)
    cfg_by = {c["sample_id"]: c for c in R2.CYCLES}
    stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]
    den_unit = float(MT.DEN_UNIT); n = len(ids); den_point = n * den_unit
    cluster_of = np.array([cfg_by[s]["cluster"] for s in ids], dtype=np.int64)
    draws = RS.season_cluster_draws({c: R2.season_of(c + 1) for c in range(12)}, n_boot=R2.BOOT["n"], seed=R2.BOOT["seed"])
    den_draw = draws.shape[1] * 4 * den_unit
    # validate completeness and build arrays
    expected = {}
    for lead in ("0_archived", "0_native"):
        for arm in ARMS:
            expected[(lead, arm, 1)] = ids
    for arm in ARMS:
        for rep in (1, 2):
            expected[("6", arm, rep)] = ids
    for arm in CONTROLS:
        expected[("6", arm, 1)] = ids
    missing = [k for k in expected if k not in raw or sorted(raw[k]) != sorted(ids)]
    if missing:
        raise SystemExit(f"incomplete score records: {missing[:10]} (n={len(missing)})")
    sse = {}; ws = {}; strata_sse = {}; strata_ws = {}
    for key in expected:
        arr = np.stack([np.asarray(raw[key][sid]["sse"], dtype=np.float64) for sid in ids])
        wv = np.asarray([float(raw[key][sid]["sse_extra"]["ws10"]) for sid in ids], dtype=np.float64)
        if arr.shape != (n, 82) or not np.isfinite(arr).all() or (arr < 0).any() or not np.isfinite(wv).all() or (wv < 0).any():
            raise ValueError(f"malformed SSE records for {key}")
        for sid in ids:
            if abs(float(raw[key][sid]["den"]) - den_unit) > 1e-9:
                raise ValueError(f"denominator mismatch {key} {sid}")
        sse[key] = arr; ws[key] = wv
        for m in ("land", "ocean", "high_terrain", "low_terrain"):
            strata_sse[(key, m)] = np.stack([np.asarray(raw[key][sid]["strata"][m]["sse"], dtype=np.float64) for sid in ids])
            strata_ws[(key, m)] = np.asarray([float(raw[key][sid]["strata"][m]["ws10_sse"]) for sid in ids], dtype=np.float64)
    # cluster-level sums for bootstrap
    cluster_sse = {}; cluster_ws = {}; draw_sse = {}; draw_ws = {}
    for key in expected:
        cs = np.stack([sse[key][cluster_of == c].sum(0) for c in range(12)])
        cw = np.stack([ws[key][cluster_of == c].sum(0) for c in range(12)])
        cluster_sse[key] = cs; cluster_ws[key] = cw
        draw_sse[key] = cs[draws].sum(1)
        draw_ws[key] = cw[draws].sum(1)

    def point_val(metric, key):
        return float(RS.metric_values_from_sums(metric, cluster_sse[key].sum(0), cluster_ws[key].sum(0), den_point, weights, std))

    def combo_key(comp, group, ref_arm, new_arm):
        return (comp, group)

    # ---------------------------------------------------------------- headline RMSE table (all conditions)
    head_rows = []
    conditions = [("0_archived", 1), ("0_native", 1), ("6", 1), ("6", 2)]
    for lead, rep in conditions:
        arms_here = list(ARMS) + (list(CONTROLS) if (lead == "6" and rep == 1) else [])
        for arm in arms_here:
            key = (lead, arm, rep)
            seed = R2.ARM_INFO.get(arm, {"seed": 0})["seed"]
            for metric in METRICS:
                val = point_val(metric, key)
                disp_unit, factor, native_unit = DISPLAY[metric]
                head_rows.append({"lead": lead, "replicate": rep, "arm": arm, "seed": seed, "metric": metric, "unit": native_unit,
                                  "rmse_native": val, "display_unit": disp_unit, "rmse_display": val * factor})
    pd.DataFrame(head_rows).to_csv(out / "headline_rmse_by_arm.csv", index=False)

    # ---------------------------------------------------------------- bootstrap gains (conditions incl lead6 rep2)
    gain_rows = []; boot_json = {}
    for lead, rep in conditions:
        for metric in METRICS:
            for comp in COMPARISONS:
                rk, nk = comp_arm_seed(comp)
                per = {}
                for s in R2.SEEDS:
                    kr = (lead, arm_name(rk, s), rep); kn = (lead, arm_name(nk, s), rep)
                    if kr not in draw_sse or kn not in draw_sse:
                        continue
                    gd = RS.gain_from_sums(metric, draw_sse[kn], draw_sse[kr], draw_ws[kn], draw_ws[kr], den_draw, weights, std)
                    pt = 100.0 * (point_val(metric, kr) - point_val(metric, kn)) / point_val(metric, kr)
                    per[s] = {"draw": gd, "point": float(pt), "rmse_new": point_val(metric, kn), "rmse_ref": point_val(metric, kr)}
                if not per:
                    continue
                joint_draw = 0.5 * (per[42]["draw"] + per[43]["draw"])
                joint_point = 0.5 * (per[42]["point"] + per[43]["point"])
                groups = {"42": (per[42]["draw"], per[42]["point"], per[42]["rmse_new"], per[42]["rmse_ref"]),
                          "43": (per[43]["draw"], per[43]["point"], per[43]["rmse_new"], per[43]["rmse_ref"]),
                          "joint": (joint_draw, joint_point, 0.5 * (per[42]["rmse_new"] + per[43]["rmse_new"]), 0.5 * (per[42]["rmse_ref"] + per[43]["rmse_ref"]))}
                for grp, (gd, pt, rn, rr) in groups.items():
                    s95 = summarize(gd, 2.5, 97.5); s975 = summarize(gd, 1.25, 98.75)
                    row = {"lead": lead, "replicate": rep, "metric": metric, "comparison": comp, "group": grp, "point_gain_pct": pt,
                           "boot_mean": s95["mean"], "ci95_lo": s95["lo"], "ci95_hi": s95["hi"], "frac_le_0": s95["frac_le_0"],
                           "ci97p5_lo": s975["lo"], "ci97p5_hi": s975["hi"], "rmse_new_point": rn, "rmse_ref_point": rr,
                           "rmse_aggregation": "mean_seed_rmse" if grp == "joint" else "seed_rmse", "n_boot": 5000, "n_clusters": 12,
                           "cluster_sampling": "season-stratified 3 of 3 date clusters with replacement per season (all 4 phases kept)",
                           "n_cycles": n, "den": den_point, "den_unit": den_unit}
                    gain_rows.append(row)
                boot_json[f"{lead}|r{rep}|{metric}|{comp}"] = {
                    "point_gain_pct": {"42": per[42]["point"], "43": per[43]["point"], "joint": joint_point},
                    "ci95": {k: summarize(v[0], 2.5, 97.5) for k, v in groups.items()},
                    "ci97p5_primary": {k: summarize(v[0], 1.25, 98.75) for k, v in groups.items()} if comp in R2.PRIMARY_PAIRS else None,
                }
    gains_df = pd.DataFrame(gain_rows); gains_df.to_csv(out / "headline_gains.csv", index=False)
    R2.atomic_json(out / "bootstrap_summary.json", {"bootstrap": {**R2.BOOT, "n_cycles": n, "den_unit": den_unit, "den_per_draw": den_draw,
                                                                  "rule": "per draw: sample 3 of the 3 date clusters of each season with replacement (4 phases kept per cluster); per seed pool float64 SSE on the selected cycles and divide by |selected cycles|·DEN_UNIT; gain=100(ref-new)/ref; joint = equal-weight mean of the two seed gains (never concatenate seeds)"},
                                                    "results": boot_json, "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"]})

    # ---------------------------------------------------------------- score noise & η* / η
    def gain_point(metric, comp, group, ref_rep, new_rep):
        rk, nk = comp_arm_seed(comp)
        vals = []
        for s in R2.SEEDS:
            kr = ("6", arm_name(rk, s), ref_rep); kn = ("6", arm_name(nk, s), new_rep)
            vals.append(RS.gain_from_sums(metric, cluster_sse[kn].sum(0), cluster_sse[kr].sum(0), cluster_ws[kn].sum(0), cluster_ws[kr].sum(0), den_point, weights, std))
        return float(vals[0] if group == "42" else vals[1] if group == "43" else 0.5 * (vals[0] + vals[1]))

    noise_rows = []; noise_json = {}
    for metric in METRICS:
        # control perturbations relative to BG repeat1
        bg_r1 = point_val(metric, ("6", "BG", 1)); bg_r2 = point_val(metric, ("6", "BG", 2))
        ctrl_vals = {c: point_val(metric, ("6", c, 1)) for c in CONTROLS}
        gain_repeat = 100.0 * (bg_r1 - bg_r2) / bg_r1
        gain_zero = 100.0 * (bg_r1 - ctrl_vals["BG_zero"]) / bg_r1
        gain_restart = 100.0 * (bg_r1 - ctrl_vals["BG_restart"]) / bg_r1
        delta_ctrl = max(abs(gain_zero), abs(gain_restart))
        for comp in COMPARISONS:
            for group in ("42", "43", "joint"):
                combos = {}
                for rr in (1, 2):
                    for rs in (1, 2):
                        combos[(rr, rs)] = gain_point(metric, comp, group, rr, rs)
                eta_rep = RS.noise_envelope(combos)
                eta_s = RS.eta_star(eta_rep, {"BG_zero": gain_zero, "BG_restart": gain_restart})
                row = {"metric": metric, "comparison": comp, "group": group,
                       "G_11": combos[(1, 1)], "G_12": combos[(1, 2)], "G_21": combos[(2, 1)], "G_22": combos[(2, 2)],
                       "eta_rep": eta_rep, "BG_repeat2_vs_1_gain_pct": gain_repeat, "BG_zero_vs_1_gain_pct": gain_zero,
                       "BG_restart_vs_1_gain_pct": gain_restart, "delta_control": delta_ctrl, "eta_star": eta_s}
                noise_rows.append(row)
                noise_json[f"{metric}|{comp}|{group}"] = row
    noise_df = pd.DataFrame(noise_rows); noise_df.to_csv(out / "noise_envelope.csv", index=False)
    # per-arm score fluctuations rep1 vs rep2
    sn_rows = []
    for metric in METRICS:
        for arm in ARMS:
            r1 = point_val(metric, ("6", arm, 1)); r2 = point_val(metric, ("6", arm, 2))
            sn_rows.append({"metric": metric, "arm": arm, "rmse_rep1": r1, "rmse_rep2": r2, "abs_diff": abs(r2 - r1),
                            "rel_pct": 100.0 * (r2 - r1) / r1 if r1 else None, "abs_rel_pct": abs(100.0 * (r2 - r1) / r1) if r1 else None})
    sn_df = pd.DataFrame(sn_rows); sn_df.to_csv(out / "score_noise_by_arm.csv", index=False)
    R2.atomic_json(out / "score_noise_summary.json", {"definition": "η = max_{r,s∈{1,2}} |G(ref^r,new^s) − G(1,1)|; BG control perturbation = max(|gain(BG_zero vs BG_r1)|, |gain(BG_restart vs BG_r1)|); η* = max(η, control perturbation); percentage points",
                                                       "noise_envelope": noise_json, "per_arm_score_noise_max_abs_rel_pct": float(sn_df[sn_df.metric != "J"]["abs_rel_pct"].max()),
                                                       "per_arm_J_score_noise_max_abs_diff": float(sn_df[sn_df.metric == "J"]["abs_diff"].max())})

    # ---------------------------------------------------------------- day/cluster effects & leave-one-cluster-out jackknife (primary T2M)
    cluster_dates = [f"2021-{c + 1:02d}-05" for c in range(12)]
    eff_rows = []; jk_json = {}
    for comp in R2.PRIMARY_PAIRS:
        rk, nk = comp_arm_seed(comp)
        per_day = {g: [] for g in ("42", "43", "joint")}; jack = {g: [] for g in ("42", "43", "joint")}
        for c in range(12):
            vals = {}
            for s in R2.SEEDS:
                kr = ("6", arm_name(rk, s), 1); kn = ("6", arm_name(nk, s), 1)
                gd = RS.gain_from_sums("T2M", cluster_sse[kn][c], cluster_sse[kr][c], cluster_ws[kn][c], cluster_ws[kr][c], 4 * den_unit, weights, std)
                vals[s] = float(gd)
            per_day["42"].append(vals[42]); per_day["43"].append(vals[43]); per_day["joint"].append(0.5 * (vals[42] + vals[43]))
            vals = {}
            for s in R2.SEEDS:
                kr = ("6", arm_name(rk, s), 1); kn = ("6", arm_name(nk, s), 1)
                gd = RS.gain_from_sums("T2M", cluster_sse[kn].sum(0) - cluster_sse[kn][c], cluster_sse[kr].sum(0) - cluster_sse[kr][c],
                                       cluster_ws[kn].sum(0) - cluster_ws[kn][c], cluster_ws[kr].sum(0) - cluster_ws[kr][c], 44 * den_unit, weights, std)
                vals[s] = float(gd)
            jack["42"].append(vals[42]); jack["43"].append(vals[43]); jack["joint"].append(0.5 * (vals[42] + vals[43]))
        point = gain_point("T2M", comp, "joint", 1, 1)
        for grp in ("42", "43", "joint"):
            PT = gain_point("T2M", comp, grp, 1, 1)
            flip = bool((PT > 0 and min(jack[grp]) < 0) or (PT < 0 and max(jack[grp]) > 0))
            jk_json[f"{comp}|{grp}"] = {"point_gain_pct": PT, "per_day_gain_pct": per_day[grp], "per_day_dates": cluster_dates,
                                        "leave_one_out_gain_pct": jack[grp], "jackknife_min": float(min(jack[grp])), "jackknife_max": float(max(jack[grp])),
                                        "jackknife_any_sign_flip": flip, "n_clusters": 12}
            for c in range(12):
                eff_rows.append({"comparison": comp, "group": grp, "cluster": c, "cluster_date": cluster_dates[c],
                                 "per_day_gain_pct": per_day[grp][c], "leave_one_cluster_out_gain_pct": jack[grp][c]})
    pd.DataFrame(eff_rows).to_csv(out / "cluster_effects_T2M.csv", index=False)
    R2.atomic_json(out / "jackknife_T2M.json", jk_json)

    # ---------------------------------------------------------------- fidelity summaries
    fid_summary = {}
    def _read_csv(path):
        return pd.read_csv(path) if Path(path).is_file() else pd.DataFrame()
    regen = _read_csv(score_sum["fidelity_files"]["fidelity_regeneration"])
    if len(regen):
        reg_s = regen.groupby(["channel"]).agg(rmse_median=("rmse", "median"), rmse_max=("rmse", "max"), bias_median=("bias", "median"), abs_p99_median=("abs_p99", "median"), abs_max_max=("abs_max", "max")).reset_index()
        reg_s.to_csv(out / "fidelity_regeneration_summary.csv", index=False)
        fid_summary["D_B_minus_xb"] = {"channels_median_rmse": {r.channel: float(r.rmse_median) for r in reg_s.itertuples()},
                                       "key_channels": {ch: {k: (float(regen[regen.channel == ch][k].median()) if k in ("rmse", "bias", "abs_p99") else float(regen[regen.channel == ch][k].max())) for k in ("rmse", "bias", "abs_p99", "abs_max")}
                                                        for ch in ("2t", "10u", "10v", "msl", "z_500", "t_850", "q_700")}}
    mapping = _read_csv(score_sum["fidelity_files"]["fidelity_mapping"])
    if len(mapping):
        m_s = mapping.groupby(["arm", "channel"]).agg(rmse_median=("rmse", "median"), rmse_max=("rmse", "max"), bias_median=("bias", "median"), abs_p99_median=("abs_p99", "median"), abs_max_max=("abs_max", "max")).reset_index()
        m_s.to_csv(out / "fidelity_mapping_summary.csv", index=False)
    incdiff = _read_csv(score_sum["fidelity_files"]["fidelity_increment_diff"])
    if len(incdiff):
        i_s = incdiff.groupby(["arm", "channel"]).agg(rmse_median=("rmse", "median"), rmse_max=("rmse", "max"), bias_median=("bias", "median"), abs_p99_median=("abs_p99", "median")).reset_index()
        i_s.to_csv(out / "fidelity_increment_diff_summary.csv", index=False)
    fidcorr = _read_csv(score_sum["fidelity_files"]["fidelity_summary"])
    if len(fidcorr):
        f_s = fidcorr.groupby(["arm", "channel", "scope"]).agg(corr_median=("corr", "median"), corr_min=("corr", "min"), corr_max=("corr", "max"),
                                                               std_ratio_median=("std_ratio_native_over_archived", "median"), rmse_median=("rmse", "median"), rmse_max=("rmse", "max"),
                                                               bias_mean=("bias", "mean")).reset_index()
        f_s.to_csv(out / "fidelity_increment_corr_summary_agg.csv", index=False)
        t2m_real = f_s[(f_s.channel == "2t") & f_s.arm.str.startswith("REAL") & (f_s.scope == "all")]
        fid_summary["T2M_increment_native_vs_archived"] = {"REAL_corr_median_all": (float(t2m_real["corr_median"].median()) if len(t2m_real) and np.isfinite(t2m_real["corr_median"].median()) else None),
                                                           "REAL_std_ratio_median": (float(t2m_real["std_ratio_median"].median()) if len(t2m_real) and np.isfinite(t2m_real["std_ratio_median"].median()) else None),
                                                           "REAL_rmse_median": (float(t2m_real["rmse_median"].median()) if len(t2m_real) and np.isfinite(t2m_real["rmse_median"].median()) else None)}
        fid_summary["T2M_increment_stratified_median_rmse"] = {f"{r.arm}|{r.scope}": float(r.rmse_median) for r in f_s[(f_s.channel == "2t")].itertuples()}
    R2.atomic_json(out / "fidelity_summary.json", fid_summary)

    # ---------------------------------------------------------------- field noise summary
    fn_rep = _read_csv(score_sum["fidelity_files"]["field_noise_rep"])
    fn_ctrl = _read_csv(score_sum["fidelity_files"]["field_noise_controls"])
    fn_rows = []
    for label, df in (("rep", fn_rep), ("controls", fn_ctrl)):
        if not len(df):
            continue
        for pair, g in df.groupby("pair"):
            fn_rows.append({"set": label, "pair": pair, "rows": int(len(g)), "median_rmse": float(g.rmse.median()), "max_rmse": float(g.rmse.max()),
                            "median_abs_p99": float(g.abs_p99.median()), "max_abs_p99": float(g.abs_p99.max()), "median_abs_p999": float(g.abs_p999.median()),
                            "max_abs_p999": float(g.abs_p999.max()), "median_abs_max": float(g.abs_max.median()), "max_abs_max": float(g.abs_max.max()),
                            "n_main_exceedances_E2": None})
    fn_df = pd.DataFrame(fn_rows); fn_df.to_csv(out / "field_noise_summary.csv", index=False)
    ctrl_checks = score_sum.get("control_checks", [])
    ctrl_agg = {}
    for c in ctrl_checks:
        d = ctrl_agg.setdefault(c["pair"], {"cycles": 0, "n_main_exceedances": 0, "n_alarm": 0, "cycles_with_main": 0})
        d["cycles"] += 1; d["n_main_exceedances"] += c["n_main"]; d["n_alarm"] += c["n_alarm"]; d["cycles_with_main"] += int(c["n_main"] > 0)
    R2.atomic_json(out / "field_noise_summary.json", {"field_noise_by_pair": fn_rows, "control_gate_E2": ctrl_agg, "control_gate_ok": bool(score_sum.get("control_gate_ok")),
                                                      "criterion": "per-cycle 82-channel E-v2 main thresholds (bias/RMSE/abs_P99/abs_P999; max is alarm only) on BG repeat2 / BG zero-writeback / BG new-process restart vs BG repeat1; zero main exceedances required"})

    # ---------------------------------------------------------------- protections vs same-seed NC (+6 h, rep1)
    strata_den = score_sum["strata_den"]
    prot_details = {}; risk_flag_by_arm = {"REAL": False, "META": False}
    for s in R2.SEEDS:
        for arm in ("REAL", "META"):
            armn = f"{arm}{s}"; ncn = f"NC{s}"
            key_a = ("6", armn, 1); key_n = ("6", ncn, 1)
            rm_a_full = np.sqrt(cluster_sse[key_a].sum(0) / den_point); rm_n_full = np.sqrt(cluster_sse[key_n].sum(0) / den_point)
            deg = 100.0 * (rm_a_full - rm_n_full) / rm_n_full
            d = {"arm": armn, "seed": s, "vs": ncn, "metric_degradation_pct": {}, "channel_degradation_pct": {c: float(deg[i]) for i, c in enumerate(C.CHANNELS_SHORT)}}
            # surface >0.5%
            surf = {c: float(deg[MT.IDX[c]]) for c in ("2t", "10u", "10v", "msl")}
            surface_flag = any(v > 0.5 for v in surf.values())
            # seven metrics >1%
            seven = {m: float(100.0 * (point_val(m, key_a) - point_val(m, key_n)) / point_val(m, key_n)) for m in RS.SEVEN}
            seven_flag = any(v > 1.0 for v in seven.values())
            # 10 groups >1%
            mse_a = cluster_sse[key_a].sum(0) / den_point / std ** 2; mse_n = cluster_sse[key_n].sum(0) / den_point / std ** 2
            ga = MT.group_table(mse_a, weights); gn = MT.group_table(mse_n, weights)
            groups = {g: float(100.0 * (ga[g] - gn[g]) / gn[g]) for g in ga}
            group_flag = any(v > 1.0 for v in groups.values())
            # adjacent levels >=3 consecutive >1%
            adj_runs = []
            for v_ in ("z", "u", "v", "t", "q", "w"):
                levels = list(C.PRESSURES); seq = [float(deg[MT.IDX[f"{v_}_{p}"]]) for p in levels]
                start = None
                for k, val in enumerate(seq + [0.0]):
                    if val > 1.0 and start is None:
                        start = k
                    if (val <= 1.0 or k == len(seq)) and start is not None:
                        if k - start >= 3:
                            adj_runs.append({"variable": v_, "levels_hpa": levels[start:k], "degradation_pct": seq[start:k], "n_levels": k - start})
                        start = None
            adjacent_flag = bool(adj_runs)
            # ocean 06/18Z wind >1% (both init phase and valid phase, worst reported/flagged)
            oc = {}
            for ph_name, phase_key in (("init", "phase"), ("valid", "valid_phase")):
                sel = np.array([int(raw[key_a][sid][phase_key]) in (6, 18) for sid in ids])
                if not sel.any():
                    oc[ph_name] = None; continue
                oc[ph_name] = {}
                den_o = int(sel.sum()) * strata_den["ocean"]
                for ch in ("10u", "10v"):
                    sa = strata_sse[(key_a, "ocean")][sel].sum(0)[MT.IDX[ch]]; sn = strata_sse[(key_n, "ocean")][sel].sum(0)[MT.IDX[ch]]
                    r_a = math.sqrt(sa / den_o); r_n = math.sqrt(sn / den_o)
                    oc[ph_name][ch] = float(100.0 * (r_a - r_n) / r_n)
            ocean_vals = [v for ph in oc.values() if ph for v in ph.values()]
            ocean_flag = any(v > 1.0 for v in ocean_vals)
            # w1000 anomaly
            w_idx = MT.IDX["w_1000"]; w_deg = float(deg[w_idx]); w_rmse_a = float(rm_a_full[w_idx]); w_rmse_n = float(rm_n_full[w_idx])
            w_flag = bool(w_deg > 1.0 or not np.isfinite(w_deg))
            # native initial distortion flag from fidelity
            t2m_f = fid_summary.get("T2M_increment_native_vs_archived", {}).get("REAL_corr_median_all")
            map_t2m = mapping[(mapping.arm == armn) & (mapping.channel == "2t")] if len(mapping) else pd.DataFrame()
            map_rmse = float(map_t2m.rmse.median()) if len(map_t2m) else None
            native_flag = bool((t2m_f is not None and t2m_f < 0.5) or (map_rmse is not None and map_rmse > 0.5))
            flags = {"surface_T2M_U10_V10_MSLP_gt_0.5pct": bool(surface_flag), "seven_metrics_gt_1pct": bool(seven_flag), "ten_groups_gt_1pct": bool(group_flag),
                     "adjacent_3levels_gt_1pct": adjacent_flag, "ocean_06_18_wind_gt_1pct": bool(ocean_flag), "w1000_anomaly": w_flag,
                     "native_initial_distortion": native_flag}
            d.update({"surface_degradation_pct": surf, "seven_metric_degradation_pct": seven, "group_degradation_pct": groups,
                      "adjacent_level_runs": adj_runs, "ocean_06_18_degradation_pct": oc, "w1000": {"rmse_arm": w_rmse_a, "rmse_nc": w_rmse_n, "degradation_pct": w_deg},
                      "native_fidelity": {"T2M_increment_corr_median_real_all_seeds": t2m_f, "native_vs_archived_T2M_rmse_median": map_rmse},
                      "flags": flags, "any_flag": any(flags.values())})
            prot_details[armn] = d
            risk_flag_by_arm[arm] = risk_flag_by_arm[arm] or d["any_flag"]
    R2.atomic_json(out / "protections.json", {"arm_flags": risk_flag_by_arm, "details": prot_details,
                                              "rule": "protection diagnostics vs same-seed NC at +6 h (rep1): surface T2M/U10/V10/MSLP >0.5%; any of seven metrics or ten groups >1%; >=3 adjacent pressure levels >1%; ocean 06/18Z U/V10 >1% (init and valid phase both reported, worst flagged); w1000 anomaly; unexplained native initial distortion. Risk is reported and does not automatically yield POSITIVE."})
    prot_rows = []
    for armn, d in prot_details.items():
        for k, v in d["flags"].items():
            prot_rows.append({"arm": armn, "check": k, "flag": bool(v), "detail": json.dumps(d.get(k.replace("_gt_0.5pct", "").replace("_gt_1pct", ""), "") if k in d else {}, default=str)[:500]})
    pd.DataFrame(prot_rows).to_csv(out / "protections.csv", index=False)

    # ---------------------------------------------------------------- strata / grouped / neighbourhood metrics
    def metric_from_strata(metric, rows_sse, rows_ws, den):
        return float(RS.metric_values_from_sums(metric, rows_sse.sum(0), rows_ws.sum(0), den, weights, std))
    strata_rows = []
    for lead, rep in (("0_archived", 1), ("0_native", 1), ("6", 1)):
        for m in ("land", "ocean", "high_terrain", "low_terrain"):
            den = len(ids) * strata_den[m]
            for arm in ARMS:
                key = (lead, arm, rep)
                for metric in METRICS:
                    val = float(RS.metric_values_from_sums(metric, strata_sse[(key, m)].sum(0), strata_ws[(key, m)].sum(0), den, weights, std))
                    strata_rows.append({"lead": lead, "replicate": rep, "stratum": m, "arm": arm, "seed": R2.ARM_INFO[arm]["seed"], "metric": metric,
                                        "rmse": val, "den": den, "n_cycles": n})
    pd.DataFrame(strata_rows).to_csv(out / "strata_metrics.csv", index=False)
    # phase/season/ACARS groups for lead6 rep1
    grp_rows = []
    for gtype, field_name in (("phase", "phase"), ("valid_phase", "valid_phase"), ("season", "season"), ("acars_status", "acars_status")):
        vals = sorted({str(raw[("6", "BG", 1)][sid][field_name]) for sid in ids})
        for gv in vals:
            sel = np.array([str(raw[("6", "BG", 1)][sid][field_name]) == gv for sid in ids])
            if not sel.any():
                continue
            den = int(sel.sum()) * den_unit
            for arm in ARMS:
                key = ("6", arm, 1)
                for metric in METRICS:
                    val = float(RS.metric_values_from_sums(metric, sse[key][sel].sum(0), ws[key][sel].sum(), den, weights, std))
                    grp_rows.append({"group_type": gtype, "group_value": gv, "arm": arm, "seed": R2.ARM_INFO[arm]["seed"], "metric": metric,
                                     "rmse": val, "n_cycles": int(sel.sum()), "den": den})
    pd.DataFrame(grp_rows).to_csv(out / "grouped_metrics.csv", index=False)
    # neighbourhood
    nb_rows = []
    for arm in ARMS:
        recs = [raw[("6", arm, 1)][sid] for sid in ids]
        for label in ("with", "without"):
            sse_sum = np.stack([np.asarray(r["neigh"][f"{label}_sse"]) for r in recs]).sum(0)
            ws_sum = float(sum(float(r["neigh"][f"{label}_ws10_sse"]) for r in recs))
            den = float(sum(float(r["neigh"][f"cells_{label}_coslat"]) for r in recs))
            for metric in METRICS:
                val = float(RS.metric_values_from_sums(metric, sse_sum, ws_sum, den, weights, std))
                nb_rows.append({"lead": "6", "arm": arm, "seed": R2.ARM_INFO[arm]["seed"], "neighbourhood": label, "metric": metric, "rmse": val, "den": den, "n_cycles": n})
    pd.DataFrame(nb_rows).to_csv(out / "neighbourhood.csv", index=False)

    # ---------------------------------------------------------------- mechanism summary
    mech = _read_csv(score_sum["fidelity_files"]["mechanism"])
    if len(mech):
        m_agg = mech.groupby(["lead", "seed", "channel"]).agg(rms_NC_BG_median=("rms_NC_BG", "median"), rms_META_BG_median=("rms_META_BG", "median"),
                                                              rms_REAL_BG_median=("rms_REAL_BG", "median"), rms_REAL_NC_median=("rms_REAL_NC", "median"),
                                                              rms_META_NC_median=("rms_META_NC", "median"), cos_REAL_NC_vs_META_NC_median=("cos_REAL_NC_vs_META_NC", "median"),
                                                              ratio_REAL_over_META_rms_median=("ratio_REAL_over_META_increment_rms", "median")).reset_index()
        m_agg.to_csv(out / "mechanism_summary.csv", index=False)
        R2.atomic_json(out / "mechanism_summary.json", {"note": "same physical variable reported; forecast response RMS/cosine between REAL−NC and META−NC increments are descriptive and NOT cross-variable causal evidence",
                                                         "median_RMS_ratio_REAL_over_META_at_lead6": {r.channel: float(r.ratio_REAL_over_META_rms_median) for r in m_agg[(m_agg.lead == "6") & (m_agg.seed == 42)].itertuples() if pd.notna(r.ratio_REAL_over_META_rms_median)},
                                                         "median_cos_REAL_NC_vs_META_NC_at_lead6": {r.channel: float(r.cos_REAL_NC_vs_META_NC_median) for r in m_agg[(m_agg.lead == "6") & (m_agg.seed == 42)].itertuples() if pd.notna(r.cos_REAL_NC_vs_META_NC_median)}})

    # ---------------------------------------------------------------- full evidence gates
    aifs_records = []; restarts = []
    for sid in ids:
        p = run / scope / "aifs" / f"cycle_{sid}" / f"cycle_record_{sid}.json"
        if not p.is_file():
            raise SystemExit(f"missing AIFS cycle record {p}")
        r = R2.read_json(p); aifs_records.append(r)
        rp = run / scope / "aifs" / f"cycle_{sid}" / f"restart_{sid}.json"
        if not rp.is_file():
            raise SystemExit(f"missing restart record {rp}")
        restarts.append(R2.read_json(rp))
    wb_ok = True; ident_ok = True; restart_ok = True; aifs_ok = True
    for r in aifs_records:
        if not r.get("ok") or not r.get("identity_vs_archived_xb", {}).get("ok"):
            aifs_ok = False; ident_ok = False
        for arm, w in r.get("writeback", {}).items():
            if not (w.get("all_untouched_bitwise_identical") and w.get("frame0_bitwise_identical_all") and w.get("constants_bitwise_identical")
                    and w.get("non_project_bitwise_identical") and w.get("all_post_ok")):
                wb_ok = False
        if not r.get("zero_writeback_control", {}).get("state_zero_invariants", {}).get("all_bitwise_identical"):
            wb_ok = False
    for r in restarts:
        if not r.get("ok"):
            restart_ok = False
    # DA manifests complete
    da_ok = True
    for s in R2.SEEDS:
        mp = run / scope / "da" / f"s{s}" / f"manifest_s{s}.json"
        if not mp.is_file():
            mp = run / scope / "da" / f"manifest_s{s}.json"   # legacy flat layout (diagnostic only)
        if not mp.is_file():
            da_ok = False; continue
        m = R2.read_json(mp)
        cyc_ids = sorted(c.get("sample_id") for c in m.get("cycles", []) if isinstance(c, dict))
        cand_ok = bool(m.get("candidates")) and all(bool(v.get("ok")) for v in m.get("candidates", {}).values())
        if (m.get("n_cycles") != len(ids) or len(m.get("cycles", [])) != len(ids) or cyc_ids != sorted(ids) or not cand_ok
                or m.get("scope") != scope):
            da_ok = False
    score_ok = bool(score_sum.get("ok") and score_sum.get("control_gate_ok") and score_sum.get("anchor_s43_ok") and score_sum.get("ws10_crosscheck_ok")
                    and int(score_sum.get("n_records", -1)) == 30 * len(ids))
    budget = R2.budget_snapshot() if R2.RUN_DIR else {"gpu_seconds_used": None, "gpu_seconds_cap": R2.BUDGET_GPU_SECONDS, "remaining_seconds": None}
    budget_ok = bool(budget.get("gpu_seconds_used") is not None and budget["gpu_seconds_used"] <= R2.BUDGET_GPU_SECONDS + 1e-9)
    complete_48 = bool(len(ids) == 48 and len(records) == 30 * 48)
    engineering_ok = bool(da_ok and aifs_ok and wb_ok and restart_ok and budget_ok and (R2.blocked_marker() is None if R2.RUN_DIR else True))
    data_ok = bool(score_ok and ident_ok and da_ok)
    gates = {"da_complete": da_ok, "aifs_records_ok_and_identity": aifs_ok, "writeback_invariants_ok": wb_ok, "restart_ok": restart_ok,
             "score_records_ok": bool(score_sum.get("ok")), "anchor_s43_lead0_bitwise_ok": bool(score_sum.get("anchor_s43_ok")),
             "ws10_two_paths_ok": bool(score_sum.get("ws10_crosscheck_ok")), "control_gate_e2_ok": bool(score_sum.get("control_gate_ok")),
             "budget_within_4gpu_h": budget_ok, "no_blocked_marker": R2.blocked_marker() is None if R2.RUN_DIR else True,
             "complete_48_all_conditions": complete_48}

    # ---------------------------------------------------------------- primary T2M criterion fields & verdict
    primary = {}
    for comp in R2.PRIMARY_PAIRS:
        rk, nk = comp_arm_seed(comp)
        pt = gain_point("T2M", comp, "joint", 1, 1)
        # CI from bootstrap table (lead6 rep1 T2M comp joint)
        row = next(r for r in gain_rows if r["lead"] == "6" and r["replicate"] == 1 and r["metric"] == "T2M" and r["comparison"] == comp and r["group"] == "joint")
        seed_gains = {str(s): gain_point("T2M", comp, str(s), 1, 1) for s in R2.SEEDS}
        rep_seed_gains = {f"{s}_{rep}": gain_point("T2M", comp, str(s), rep, rep) for s in R2.SEEDS for rep in (1, 2)}
        eta_s = noise_json[f"T2M|{comp}|joint"]["eta_star"]
        eta_seed = {str(s): noise_json[f"T2M|{comp}|{s}"]["eta_star"] for s in R2.SEEDS}
        jk = jk_json[f"{comp}|joint"]
        primary[comp] = {"point": pt, "ci95_lo": row["ci95_lo"], "ci95_hi": row["ci95_hi"], "ci97p5_lo": row["ci97p5_lo"], "ci97p5_hi": row["ci97p5_hi"],
                         "eta_star": eta_s, "eta_star_by_seed": eta_seed, "seed_gains": seed_gains, "rep_seed_gains": rep_seed_gains,
                         "jackknife_min": jk["jackknife_min"], "jackknife_max": jk["jackknife_max"], "jackknife_any_sign_flip": jk["jackknife_any_sign_flip"],
                         "per_day_gain_pct": jk["per_day_gain_pct"], "leave_one_out_gain_pct": jk["leave_one_out_gain_pct"],
                         "protection_risk": bool(risk_flag_by_arm["REAL"]), "clear_stable_dynamical_degradation": False}
    verdict = RS.decide_pilot_verdict(engineering_ok=engineering_ok, complete_48=complete_48, control_gate_ok=bool(score_sum.get("control_gate_ok")),
                                      data_ok=data_ok, primary=primary, screen_min_pct=R2.SCREEN_MIN_PCT)
    # add subreason for protection risk if applicable
    if verdict["verdict"] == "R2_PILOT_INCONCLUSIVE" and any(primary[c]["protection_risk"] for c in R2.PRIMARY_PAIRS):
        verdict["subreason"] = "MANUAL_REVIEW:PROTECTION_RISK"
    # Holm p on the two primary comparisons (bootstrap frac_le_0)
    pvals = {}
    for comp in R2.PRIMARY_PAIRS:
        row = next(r for r in gain_rows if r["lead"] == "6" and r["replicate"] == 1 and r["metric"] == "T2M" and r["comparison"] == comp and r["group"] == "joint")
        pvals[comp] = row["frac_le_0"]
    order = sorted(pvals, key=pvals.get); holm = {}; prev = 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - i) * pvals[k])); holm[k] = prev

    # ---------------------------------------------------------------- figure (lead0 → lead6 seven metric RMSE connection)
    fig_paths = {}
    if a.figures and scope == "formal":
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
            for ax, metric in zip(axes.ravel(), METRICS):
                xs = [0, 1, 2]
                # mean of the two seed arms; BG shared
                for arm_kind, style, color in (("BG", "--", "black"), ("NC", "-", "tab:blue"), ("META", "-", "tab:orange"), ("REAL", "-", "tab:green")):
                    vals = []
                    for lead, rep in (("0_archived", 1), ("0_native", 1), ("6", 1)):
                        if arm_kind == "BG":
                            vals.append(point_val(metric, (lead, "BG", rep)))
                        else:
                            vals.append(0.5 * (point_val(metric, (lead, f"{arm_kind}42", rep)) + point_val(metric, (lead, f"{arm_kind}43", rep))))
                    ax.plot(xs, vals, style, marker="o", color=color, label=arm_kind)
                ax.set_xticks(xs); ax.set_xticklabels(["0h archived\n(valid t)", "0h native\n(valid t)", "+6h forecast\n(valid t+6)"], fontsize=8)
                ax.set_title(metric + (f" [{DISPLAY[metric][0]}]" if DISPLAY[metric][0] != "dimensionless" else "")); ax.grid(alpha=0.3)
                if metric == "T2M":
                    ax.legend(fontsize=7)
                    g_meta = gain_point("T2M", "REAL_vs_META", "joint", 1, 1); g_nc = gain_point("T2M", "REAL_vs_NC", "joint", 1, 1)
                    ax.text(0.02, 0.02, f"+6h joint gains: REAL vs META {g_meta:+.3f}% / vs NC {g_nc:+.3f}%", transform=ax.transAxes, fontsize=7)
            fig.suptitle("Research V2 R2: seven physical RMSEs from archived/native lead0 to +6 h (mean of two frozen seeds; BG shared)", fontsize=11)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig_png = out / "figure_lead0_to_lead6_seven_metrics.png"; fig.savefig(fig_png, dpi=150)
            fig_pdf = out / "figure_lead0_to_lead6_seven_metrics.pdf"; fig.savefig(fig_pdf)
            plt.close(fig); fig_paths = {"png": str(fig_png), "pdf": str(fig_pdf)}
        except Exception as e:  # noqa: BLE001
            fig_paths = {"error": repr(e)}

    # ---------------------------------------------------------------- decision & manifest
    decision = {
        "schema": "research_v2_r2.decision/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "scope": scope, "stage": "R2.3",
        "verdict": verdict["verdict"], "subreason": verdict["subreason"], "verdict_checks": verdict["checks"],
        "at": R2.timestamp(), "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"],
        "plan": {"path": R2.PLAN_PATH, "content_sha256": R2.PLAN_CONTENT_SHA256, "plan_commit": R2.PLAN_COMMIT, "plan_index_commit": R2.PLAN_INDEX_COMMIT, "baseline": R2.BASELINE},
        "candidate_manifest_sha256": R2.CANDIDATE_MANIFEST_SHA256, "decision_sha256_of_candidate": R2.DECISION_SHA256,
        "n_cycles": n, "cycle_ids": ids, "bootstrap": {**R2.BOOT, "den_unit": den_unit, "den_per_draw": den_draw},
        "gates": gates, "budget": budget, "engineering_ok": engineering_ok, "complete_48": complete_48, "data_ok": data_ok,
        "primary_T2M_lead6": primary, "holm_p_primary_frac_le_0": holm,
        "screen_min_pct": R2.SCREEN_MIN_PCT, "metric_scope": "seven WB2-style physical RMSEs (Z500, T850, T2M, WS10, MSLP, Q700, WV850) and J auxiliary",
        "protection_flags": risk_flag_by_arm,
        "control_gate_E2": ctrl_agg, "score_noise_primary": {f"T2M|{c}": noise_json[f"T2M|{c}|joint"] for c in COMPARISONS},
        "fidelity_summary": fid_summary, "field_noise_summary_file": str(out / "field_noise_summary.json"),
        "tables": {"headline_rmse_by_arm": str(out / "headline_rmse_by_arm.csv"), "headline_gains": str(out / "headline_gains.csv"),
                   "bootstrap_summary": str(out / "bootstrap_summary.json"), "noise_envelope": str(out / "noise_envelope.csv"),
                   "cluster_effects_T2M": str(out / "cluster_effects_T2M.csv"), "strata_metrics": str(out / "strata_metrics.csv"),
                   "grouped_metrics": str(out / "grouped_metrics.csv"), "neighbourhood": str(out / "neighbourhood.csv"),
                   "protections": str(out / "protections.json"), "mechanism_summary": str(out / "mechanism_summary.csv"),
                   "fidelity_summary": str(out / "fidelity_summary.json"), "figures": fig_paths},
        "stopping_rule": "STOP after the 48-cycle R2 pilot report; no R3/FVL, R4/DIO, longer lead, cycling, retraining, 2022/2023 unsealing.",
    }
    # attach file hashes
    manifest_files = {}
    for p in sorted(out.glob("*")):
        if p.is_file() and p.name not in ("decision.json", "MANIFEST.json", "manifest_analysis.json"):
            manifest_files[p.name] = {"bytes": p.stat().st_size, "sha256": R2.sha_file(p)}
    decision["tables_sha256"] = manifest_files
    R2.atomic_json(out / "decision.json", decision)
    manifest = {"note": "Research V2 R2 48-cycle +6 h forecast-value pilot analysis artefacts (full fields / raw scores stay on HDD)",
                "run_id": R2.RUN_ID, "scope": scope, "decision_verdict": verdict["verdict"], "decision_subreason": verdict["subreason"],
                "files": {**manifest_files, "decision.json": {"bytes": (out / "decision.json").stat().st_size, "sha256": R2.sha_file(out / "decision.json")}}}
    R2.atomic_json(out / "MANIFEST.json", manifest)
    print("ANALYZE_DONE", json.dumps({"verdict": verdict["verdict"], "subreason": verdict["subreason"], "primary_T2M": {k: {kk: primary[k][kk] for kk in ("point", "ci95_lo", "ci95_hi", "eta_star", "seed_gains")} for k in primary},
                                       "gates": gates, "out": str(out)}, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
