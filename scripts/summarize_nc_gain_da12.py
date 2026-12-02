#!/usr/bin/env python3
"""Summarise the da_12 matched NC / DA observation-marginal evaluation (2026-12-02).

Reads the per-cycle sufficient statistics written by
``eval_independent_2022_da12.py --per-cycle`` for the daily-00Z cycle lists
(stride 4, offset 0 -> 365 cycles) of 2021 and 2022 and produces:

  - per year and group (background, nc12_s42, nc12_s43, da12_s42, da12_s43):
    global cos-lat T2M RMSE = sqrt(sum SSE / sum W) in K, the 82-channel
    error-balanced score and the legacy distance-bin / station-role tables,
    all rebuilt from the per-cycle lines (identical to the frozen core);
  - per seed Delta_s = RMSE(NC s) - RMSE(DA s)  (positive = DA better),
    the arithmetic mean over the two paired training seeds, and the relative
    improvement against NC;
  - a paired moving-block bootstrap over DATES for the mean Delta and for each
    seed's Delta: all groups and both seeds share every resampled date list and
    RMSE is re-aggregated from SSE in every replicate. Main block length 7 days,
    3 and 14 days as sensitivity; fixed seed; 5000 replicates; 95% percentile
    interval and P(Delta > 0). The interval describes date-sampling uncertainty
    only - the two training seeds are reported separately, not averaged away;
  - stratifications: distance to the nearest VALID INPUT observation token of
    each cycle (legacy bins), station role (train / heldout), season;
  - anchor reproduction against outputs/step6_independent_2022_da12/
    results_<year>_o0.json (2022: background 0.408175 / DA42 0.348967 /
    DA43 0.349200 K) and a cross-year table.

Outputs: <run-dir>/summary.json, <run-dir>/cross_year_table.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from eval_independent_2022 import CH, BINS  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from error_balanced import metrics  # noqa: E402
import eval_independent_2022_da12 as ev  # noqa: E402

GROUPS = ["background", "da12_s42", "da12_s43", "nc12_s42", "nc12_s43"]
SEEDS = (42, 43)
CH_LIST = list(CH)  # ["t2m", "u10", "mslp"]
T2M = CH_LIST.index("t2m")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
          9: "SON", 10: "SON", 11: "SON"}
ANCHORS = {"2022": {"background": 0.408175, "da12_s42": 0.348967, "da12_s43": 0.349200}}
ANCHOR_FILES = ROOT / "outputs/step6_independent_2022_da12"


def load_year(run_dir: Path, year: int, offset: int, groups):
    """Load + validate the per-cycle list of one year from its actual valid times."""
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    path = run_dir / f"per_cycle_{year}_o{offset}.jsonl"
    records = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    times = [pd.Timestamp(r["valid_utc"]) for r in records]
    stamps = [r["valid_utc"] for r in records]
    for r in records:
        missing = [g for g in groups if g not in r["t2m_sse"] or g not in r["sse_n"]]
        if missing:
            raise ValueError(f"{path}: {r['sample_id']} lacks groups {missing}")
    days = {t.strftime("%Y-%m-%d") for t in times}
    expected = {d.strftime("%Y-%m-%d") for d in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")}
    info = {"file": str(path.relative_to(ROOT)), "n_records": len(records), "n_unique": len(set(stamps)),
            "first": min(stamps), "last": max(stamps),
            "all_in_year": all(t.year == year for t in times), "all_00z": all(t.hour == 0 for t in times),
            "n_days_expected": len(expected), "n_days_covered": len(days & expected),
            "missing_days": sorted(expected - days), "extra_days": sorted(days - expected),
            "duplicates": len(stamps) - len(set(stamps))}
    info["ok"] = (info["n_records"] == 365 and info["n_unique"] == 365 and info["all_in_year"] and info["all_00z"]
                  and not info["missing_days"] and not info["extra_days"] and info["duplicates"] == 0)
    if not info["ok"]:
        raise ValueError(f"cycle list for {year} is not the 365-day 00Z protocol: {info}")
    records.sort(key=lambda r: r["valid_utc"])
    dens = {r["t2m_w"] for r in records} | {r["den"] for r in records}
    if len(dens) != 1:
        raise ValueError("per-cycle weight sums differ across cycles")
    return records, info


def matrices(records, groups):
    sse = np.array([[r["t2m_sse"][g] for g in groups] for r in records])  # (N, G) K^2 cos-lat weighted
    w = np.array([r["t2m_w"] for r in records])  # (N,)
    sse_n = np.array([[r["sse_n"][g] for g in groups] for r in records])  # (N, G, 82) normalized
    dist_sse = np.array([[r["dist_sse"][g] for g in groups] for r in records])  # (N, G, bins, 3) physical
    dist_den = np.array([r["dist_den"] for r in records])  # (N, bins, 3)
    st_sse = np.array([[r["st_sse"][g] for g in groups] for r in records])  # (N, G, 2, 3)
    st_n = np.array([r["st_n"] for r in records])  # (N, 2)
    n_obs = np.array([r["n_obs_valid"] for r in records])
    return sse, w, sse_n, dist_sse, dist_den, st_sse, st_n, n_obs


def rmse_from(sse, w):
    """sqrt(sum_t SSE_t / sum_t W_t). SSE_t is ALREADY the cos-lat weighted SSE of date t; W_t its weight sum."""
    return np.sqrt(sse.sum(0) / w.sum())


def deltas(r):  # r: dict group -> rmse
    d = {f"s{s}": r[f"nc12_s{s}"] - r[f"da12_s{s}"] for s in SEEDS}
    d["mean"] = 0.5 * (d["s42"] + d["s43"])
    d["improvement_pct_s42"] = 100 * d["s42"] / r["nc12_s42"]
    d["improvement_pct_s43"] = 100 * d["s43"] / r["nc12_s43"]
    nc_mean = 0.5 * (r["nc12_s42"] + r["nc12_s43"])
    d["improvement_pct_mean"] = 100 * d["mean"] / nc_mean
    d["nc_mean_rmse"] = nc_mean
    return d


def moving_block_bootstrap(sse, w, block_len, n_boot, seed):
    """Paired moving-block bootstrap over dates.

    sse (N, G): per-date T2M SSE per group; w (N,): per-date weight sum.
    Every replicate draws ceil(N/L) block starts uniformly from [0, N-L], concatenates
    the blocks (truncating to N) and shares that date list across ALL groups.
    Returns (n_boot, G) RMSE replicates re-aggregated from SSE.
    """
    N = sse.shape[0]
    rng = np.random.default_rng([seed, block_len])
    n_blocks = -(-N // block_len)
    starts = rng.integers(0, N - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :N]
    sum_sse = sse[idx].sum(1)  # (n_boot, G): SSE_t is already weighted; only the date resampling matters
    sum_w = w[idx].sum(1)
    return np.sqrt(sum_sse / sum_w[:, None])


def boot_delta_summary(boot, groups, label):
    gi = {g: i for i, g in enumerate(groups)}
    out = {"block_days": label, "n_boot": int(boot.shape[0])}
    per_seed = {s: boot[:, gi[f"nc12_s{s}"]] - boot[:, gi[f"da12_s{s}"]] for s in SEEDS}
    mean = 0.5 * (per_seed[42] + per_seed[43])
    for name, arr in [("s42", per_seed[42]), ("s43", per_seed[43]), ("mean", mean)]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[name] = {"ci95": [float(lo), float(hi)], "mean": float(arr.mean()), "p_gt0": float((arr > 0).mean())}
    bg_da = 0.5 * (boot[:, gi["background"]] - boot[:, gi["da12_s42"]]) + 0.5 * (boot[:, gi["background"]] - boot[:, gi["da12_s43"]])
    out["background_minus_da_mean"] = {"ci95": [float(v) for v in np.percentile(bg_da, [2.5, 97.5])], "p_gt0": float((bg_da > 0).mean())}
    nc_bg = boot[:, gi["background"]] - 0.5 * (boot[:, gi["nc12_s42"]] + boot[:, gi["nc12_s43"]])
    out["background_minus_nc_mean"] = {"ci95": [float(v) for v in np.percentile(nc_bg, [2.5, 97.5])], "p_gt0": float((nc_bg > 0).mean())}
    return out


def stratified_delta(sse, w, mask, groups):
    """Point estimates of Delta on a subset of dates: sqrt(sum_t sse_t / sum_t w_t) over the mask.

    sse (N, G, ...) holds the already-weighted per-date SSE of each group; w (N,) the matching
    per-date weight sum (full-grid weight, bin weight, or observation count - whichever denominator
    the stratum's legacy RMSE uses)."""
    r = np.sqrt(sse[mask].sum(0) / w[mask].sum()).squeeze(-1)  # (G,) for the (N, G, 1) stratum inputs used below
    out = {}
    gi = {g: i for i, g in enumerate(groups)}
    d42 = r[gi["nc12_s42"]] - r[gi["da12_s42"]]
    d43 = r[gi["nc12_s43"]] - r[gi["da12_s43"]]
    out["rmse"] = {g: float(r[gi[g]]) for g in groups}
    out["delta_s42"], out["delta_s43"] = float(d42), float(d43)
    out["delta_mean"] = float(0.5 * (d42 + d43))
    return out


def legacy_results(records, groups, year, stride, offset, loss_w, phys_std):
    """Rebuild the frozen core's results dict from per-cycle lines (same code path as the eval script)."""
    sse_global, den_global, dist_sse, dist_den, st_sse, st_n = ev.aggregate(records, groups)
    rmse_global = np.sqrt(sse_global / den_global) * phys_std
    return {"year": year, "cycles": len(records), "stride": stride, "offset": offset,
            "groups": groups, "channels": CH_LIST, "bins_km": [list(BINS[:-1]) + ["inf"]],
            "global_surface_rmse": {g: {n: float(rmse_global[gi, c]) for n, c in CH.items()}
                                    for gi, g in enumerate(groups)},
            "global_score": {g: float(metrics(sse_global[gi], den_global, loss_w, phys_std, CHANNELS)["score"])
                             for gi, g in enumerate(groups)},
            "dist_rmse": {name: np.sqrt(dist_sse[:, :, k] / dist_den[None, :, k]).round(5).tolist()
                          for k, name in enumerate(CH_LIST)},
            "station_rmse": {name: {rname: np.sqrt(st_sse[:, r, k] / max(st_n[r], 1)).round(5).tolist()
                                    for r, rname in enumerate(("train", "heldout"))} for k, name in enumerate(CH_LIST)},
            "station_n": st_n.tolist()}, dist_sse, dist_den, st_sse, st_n


def summarise_year(run_dir, year, offset, stride, loss_w, phys_std, boot_cfg):
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    records, info = load_year(run_dir, year, offset, GROUPS)
    sse, w, sse_n, dist_sse, dist_den, st_sse, st_n, n_obs = matrices(records, GROUPS)
    rmse = rmse_from(sse, w)
    r = {g: float(rmse[i]) for i, g in enumerate(GROUPS)}
    score = {g: float(metrics(sse_n[:, i].sum(0), w.sum(), loss_w, phys_std, CHANNELS)["score"]) for i, g in enumerate(GROUPS)}
    surf = {g: (np.sqrt(sse_n[:, i].sum(0) / w.sum()) * phys_std) for i, g in enumerate(GROUPS)}
    surf_rmse = {g: {n: float(surf[g][c]) for n, c in CH.items()} for g in GROUPS}

    d = deltas(r)
    d["background_minus_da"] = {"s42": r["background"] - r["da12_s42"], "s43": r["background"] - r["da12_s43"]}
    d["background_minus_da"]["mean"] = 0.5 * (d["background_minus_da"]["s42"] + d["background_minus_da"]["s43"])
    d["background_minus_nc_mean"] = r["background"] - d["nc_mean_rmse"]
    d["nc_share_of_total_gain_pct"] = 100 * d["background_minus_nc_mean"] / d["background_minus_da"]["mean"]

    boot = {str(L): boot_delta_summary(moving_block_bootstrap(sse, w, L, boot_cfg["n_boot"], boot_cfg["seed"]), GROUPS, L)
            for L in boot_cfg["block_lengths"]}

    # distance bins (legacy bins; distance to the nearest valid INPUT observation token of the cycle)
    bins = [f"{BINS[i]:.0f}-{BINS[i + 1]:.0f}" if np.isfinite(BINS[i + 1]) else f">={BINS[i]:.0f}" for i in range(len(BINS) - 1)]
    bin_den = dist_den[:, :, T2M].sum(0)  # (bins,)
    dist = {"bins_km": bins, "note": "distance from each grid point to the nearest valid INPUT observation token of the same cycle",
            "weight_share": (bin_den / bin_den.sum()).tolist(), "rmse": {}, "delta_mean": [], "delta_s42": [], "delta_s43": []}
    for b in range(len(BINS) - 1):
        s = stratified_delta(dist_sse[:, :, b, T2M][:, :, None], dist_den[:, b, T2M], np.ones(len(w), bool), GROUPS)
        dist["rmse"][bins[b]] = s["rmse"]
        dist["delta_mean"].append(s["delta_mean"]); dist["delta_s42"].append(s["delta_s42"]); dist["delta_s43"].append(s["delta_s43"])
    # bootstrap of the mean Delta per bin with the main block length (same date resamples as the global main run)
    L_main = boot_cfg["block_lengths"][0]
    N = len(w)
    rng = np.random.default_rng([boot_cfg["seed"], L_main])
    n_blocks = -(-N // L_main)
    starts = rng.integers(0, N - L_main + 1, size=(boot_cfg["n_boot"], n_blocks))
    idx = (starts[:, :, None] + np.arange(L_main)[None, None, :]).reshape(boot_cfg["n_boot"], -1)[:, :N]
    dist["delta_mean_ci95_main_block"] = []
    for b in range(len(BINS) - 1):
        wb = dist_den[:, b, T2M]  # the bin's own cos-lat weight is the denominator (legacy convention)
        rb = np.sqrt(dist_sse[:, :, b, T2M][idx].sum(1) / wb[idx].sum(1)[:, None])  # (n_boot, G)
        gi = {g: i for i, g in enumerate(GROUPS)}
        dm = 0.5 * (rb[:, gi["nc12_s42"]] - rb[:, gi["da12_s42"]]) + 0.5 * (rb[:, gi["nc12_s43"]] - rb[:, gi["da12_s43"]])
        dist["delta_mean_ci95_main_block"].append([float(v) for v in np.percentile(dm, [2.5, 97.5])])
    dist["delta_mean_ci95_main_block_block_days"] = L_main

    # station roles
    roles = {}
    for r_id, rname in enumerate(("train", "heldout")):
        s = stratified_delta(st_sse[:, :, r_id, T2M][:, :, None], st_n[:, r_id].astype(np.float64), np.ones(N, bool), GROUPS)
        roles[rname] = {"n_obs": int(st_n[:, r_id].sum()), "rmse": s["rmse"], "delta_mean": s["delta_mean"],
                        "delta_s42": s["delta_s42"], "delta_s43": s["delta_s43"]}

    # seasons
    months = np.array([pd.Timestamp(x["valid_utc"]).month for x in records])
    # additive decomposition of Delta in MSE space: Delta(MSE) = sum_t (SSE_NC,t - SSE_DA,t) / W; shares sum to 100%
    def gain_share(sel_sse, groups):
        gi = {g: i for i, g in enumerate(groups)}
        return 0.5 * (sel_sse[..., gi["nc12_s42"]] + sel_sse[..., gi["nc12_s43"]]) \
            - 0.5 * (sel_sse[..., gi["da12_s42"]] + sel_sse[..., gi["da12_s43"]])
    gseason = gain_share(sse, GROUPS)  # (N,)
    seasons = {}
    for name in ("DJF", "MAM", "JJA", "SON"):
        m = np.array([SEASON[mm] == name for mm in months])
        s = stratified_delta(sse[:, :, None], w, m, GROUPS)
        seasons[name] = {"n_days": int(m.sum()), "rmse": s["rmse"], "delta_mean": s["delta_mean"],
                         "delta_s42": s["delta_s42"], "delta_s43": s["delta_s43"],
                         "share_of_delta_mse_pct": float(100 * gseason[m].sum() / gseason.sum())}
    gbin = gain_share(dist_sse[:, :, :, T2M].transpose(0, 2, 1), GROUPS)  # (N, G, bins) -> (N, bins, G) -> (N, bins)
    dist["share_of_delta_mse_pct"] = (100 * gbin.sum(0) / gbin.sum()).tolist()

    # legacy results rebuild + anchor reproduction
    leg, *_ = legacy_results(records, GROUPS, year, stride, offset, loss_w, phys_std)
    res_path = run_dir / f"results_{year}_o{offset}.json"
    script_res = json.loads(res_path.read_text()) if res_path.exists() else None
    rebuild_diff = None
    if script_res is not None and script_res["groups"] == GROUPS:
        rebuild_diff = max(abs(script_res["global_surface_rmse"][g][n] - leg["global_surface_rmse"][g][n])
                           for g in GROUPS for n in CH_LIST)
    anchor = {"file": str((ANCHOR_FILES / f"results_{year}_o{offset}.json").relative_to(ROOT)), "values": {}}
    ap = ANCHOR_FILES / f"results_{year}_o{offset}.json"
    if ap.exists():
        a = json.loads(ap.read_text())["global_surface_rmse"]
        for g in ("background", "da12_s42", "da12_s43"):
            anchor["values"][g] = {"historical": a[g]["t2m"], "rerun": r[g], "abs_diff": r[g] - a[g]["t2m"],
                                   "six_decimal_match": round(r[g], 6) == round(a[g]["t2m"], 6)}
            if year == 2022 and g in ANCHORS["2022"]:
                anchor["values"][g]["plan_anchor"] = ANCHORS["2022"][g]
                anchor["values"][g]["plan_anchor_match"] = round(r[g], 6) == ANCHORS["2022"][g]
        anchor["max_abs_diff"] = max(v["abs_diff"] for v in anchor["values"].values())
    return {"cycle_list": info, "n_obs_valid": {"min": int(n_obs.min()), "max": int(n_obs.max()), "mean": float(n_obs.mean())},
            "rmse_t2m_K": r, "surface_rmse": surf_rmse, "score_82ch": score, "delta_K": d, "bootstrap": boot,
            "distance_bins": dist, "station_roles": roles, "seasons": seasons,
            "legacy_results_rebuilt_from_per_cycle": leg, "legacy_rebuild_vs_script_max_abs_diff": rebuild_diff,
            "anchor_reproduction": anchor}


def fmt(x, nd=6):
    return f"{x:.{nd}f}"


def table(summ):
    lines = ["# da_12 matched NC / DA at daily 00Z: cross-year observation marginal (Δ = RMSE(NC) − RMSE(DA), K; positive = DA better)", "",
             "| year | cycles | background | NC s42 | NC s43 | DA s42 | DA s43 | Δ s42 | Δ s43 | mean Δ | improvement vs NC | 95% CI mean Δ (7-day blocks) | CI (3-day) | CI (14-day) | share of replicates with mean Δ>0 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|"]
    for y in ("2022", "2021"):
        s = summ["years"][y]
        r, d, b = s["rmse_t2m_K"], s["delta_K"], s["bootstrap"]
        lines.append(f"| {y} | {s['cycle_list']['n_records']} | {fmt(r['background'])} | {fmt(r['nc12_s42'])} | {fmt(r['nc12_s43'])} | "
                     f"{fmt(r['da12_s42'])} | {fmt(r['da12_s43'])} | {fmt(d['s42'])} | {fmt(d['s43'])} | {fmt(d['mean'])} | "
                     f"{d['improvement_pct_mean']:.3f}% | [{fmt(b['7']['mean']['ci95'][0])}, {fmt(b['7']['mean']['ci95'][1])}] | "
                     f"[{fmt(b['3']['mean']['ci95'][0])}, {fmt(b['3']['mean']['ci95'][1])}] | "
                     f"[{fmt(b['14']['mean']['ci95'][0])}, {fmt(b['14']['mean']['ci95'][1])}] | {b['7']['mean']['p_gt0']:.3f} |")
    lines += ["", "Per-seed intervals (7-day blocks):", "",
              "| year | seed | Δ | 95% CI | share of replicates with Δ>0 | improvement vs NC |", "|---|---:|---:|---|---:|---:|"]
    for y in ("2022", "2021"):
        s = summ["years"][y]
        for sd in ("s42", "s43"):
            b = s["bootstrap"]["7"][sd]
            lines.append(f"| {y} | {sd} | {fmt(s['delta_K'][sd])} | [{fmt(b['ci95'][0])}, {fmt(b['ci95'][1])}] | "
                         f"{b['p_gt0']:.3f} | {s['delta_K']['improvement_pct_' + sd]:.3f}% |")
    lines += ["", "Secondary axes (mean over seeds, 7-day block CI):", "",
              "| year | background − DA | background − NC | NC − DA | 0.004 K rule (protocol literal: background − DA < 0.004 ⇒ 收窄) | 0.004 K rule (final-report reading: NC − DA < 0.004 ⇒ 挤压) |",
              "|---|---:|---:|---:|---|---|"]
    for y in ("2022", "2021"):
        s = summ["years"][y]
        d = s["delta_K"]
        lit = d["background_minus_da"]["mean"] < 0.004
        rep = d["mean"] < 0.004
        lines.append(f"| {y} | {fmt(d['background_minus_da']['mean'])} | {fmt(d['background_minus_nc_mean'])} | {fmt(d['mean'])} | "
                     f"{'收窄' if lit else '未收窄（持平/放大分支）'} | {'挤压方向' if rep else '未达阈值'} |")
    lines += ["", "Distance to the nearest valid input observation token (T2M, K; mean Δ with 7-day block 95% CI):", "",
              "| year | bin (km) | weight share | background | NC (seed mean) | DA (seed mean) | mean Δ | 95% CI | share of Δ(MSE) |",
              "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for y in ("2022", "2021"):
        s = summ["years"][y]
        db = s["distance_bins"]
        for bi, b in enumerate(db["bins_km"]):
            nc = 0.5 * (db["rmse"][b]["nc12_s42"] + db["rmse"][b]["nc12_s43"])
            da = 0.5 * (db["rmse"][b]["da12_s42"] + db["rmse"][b]["da12_s43"])
            ci = db["delta_mean_ci95_main_block"][bi]
            lines.append(f"| {y} | {b} | {db['weight_share'][bi]:.1%} | {fmt(db['rmse'][b]['background'])} | {fmt(nc)} | {fmt(da)} | "
                         f"{fmt(db['delta_mean'][bi])} | [{fmt(ci[0])}, {fmt(ci[1])}] | {db['share_of_delta_mse_pct'][bi]:.1f}% |")
    lines += ["", "Station role and season (T2M, K; mean Δ over seeds):", "",
              "| year | stratum | n | background | NC (seed mean) | DA (seed mean) | mean Δ | Δ s42 | Δ s43 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for y in ("2022", "2021"):
        s = summ["years"][y]
        for rname in ("train", "heldout"):
            ro = s["station_roles"][rname]
            nc = 0.5 * (ro["rmse"]["nc12_s42"] + ro["rmse"]["nc12_s43"]); da = 0.5 * (ro["rmse"]["da12_s42"] + ro["rmse"]["da12_s43"])
            lines.append(f"| {y} | station {rname} | {ro['n_obs']} | {fmt(ro['rmse']['background'])} | {fmt(nc)} | {fmt(da)} | {fmt(ro['delta_mean'])} | {fmt(ro['delta_s42'])} | {fmt(ro['delta_s43'])} |")
        for name in ("DJF", "MAM", "JJA", "SON"):
            se = s["seasons"][name]
            nc = 0.5 * (se["rmse"]["nc12_s42"] + se["rmse"]["nc12_s43"]); da = 0.5 * (se["rmse"]["da12_s42"] + se["rmse"]["da12_s43"])
            lines.append(f"| {y} | {name} | {se['n_days']} days | {fmt(se['rmse']['background'])} | {fmt(nc)} | {fmt(da)} | {fmt(se['delta_mean'])} | {fmt(se['delta_s42'])} | {fmt(se['delta_s43'])} |")
    lines += ["", "Anchor reproduction (T2M, K):", "", "| year | group | historical | rerun | abs diff | 6-decimal match |", "|---|---|---:|---:|---:|---|"]
    for y in ("2022", "2021"):
        a = summ["years"][y]["anchor_reproduction"]
        for g, v in a["values"].items():
            lines.append(f"| {y} | {g} | {v['historical']:.6f} | {v['rerun']:.6f} | {v['abs_diff']:.2e} | {v['six_decimal_match']} |")
    lines += ["", f"Bootstrap: paired moving-block over dates, {summ['protocol']['bootstrap']['n_boot']} replicates, "
              f"seed {summ['protocol']['bootstrap']['seed']}, block lengths {summ['protocol']['bootstrap']['block_lengths']} days (main = first); "
              "all groups and both seeds share every resampled date list and RMSE is re-aggregated from SSE in every replicate. "
              "Intervals describe date-sampling uncertainty; the two training seeds are listed separately.", ""]
    return "\n".join(lines)


def run_manifest(run_dir: Path, args):
    """Provenance of this run: code version, scripts, inputs, outputs and the canonical commands."""
    import hashlib
    import subprocess

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable: {e}"

    exp = ev.EXP
    inputs = {
        "normalization": exp / "normalization.json",
        "loss_statistics": ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json",
        "background_manifest_2021_2018_2021": exp / "backgrounds/manifest.json",
        "background_manifest_2022": ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json",
    }
    for g, p in ev.CKPTS.items():
        inputs[f"checkpoint_{g}"] = p
        inputs[f"config_{g}"] = p.parent / "config.json"
    outputs = {f"per_cycle_{y}_o{args.offset}": run_dir / f"per_cycle_{y}_o{args.offset}.jsonl" for y in (2021, 2022)}
    outputs.update({f"results_{y}_o{args.offset}": run_dir / f"results_{y}_o{args.offset}.json" for y in (2021, 2022)})
    groups = ",".join(GROUPS)
    eval_cmd = ("python scripts/eval_independent_2022_da12.py --year {{year}} --stride {stride} --offset {offset} "
                "--groups {groups} --out {out} --per-cycle {out}").format(stride=args.stride, offset=args.offset,
                                                                        groups=groups, out=run_dir.relative_to(ROOT))
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "head": git("rev-parse", "HEAD"),
                "status_porcelain": git("status", "--porcelain").splitlines()},
        "scripts": {s: sha(ROOT / s) for s in ("scripts/eval_independent_2022_da12.py", "scripts/summarize_nc_gain_da12.py",
                                               "scripts/smoke_nc_gain_da12.py", "scripts/eval_independent_2022.py",
                                               "scripts/step3_obs_content_diag.py", "scripts/error_balanced_trainer.py",
                                               "scripts/error_balanced.py", "src/offgrid_da/models/analysis.py",
                                               "src/offgrid_da/data/multivar_dataset.py", "src/offgrid_da/data/full_state_data.py")},
        "commands": {"eval_per_year": eval_cmd, "smoke": "python scripts/smoke_nc_gain_da12.py",
                     "summarize": "python scripts/summarize_nc_gain_da12.py --run-dir " + str(run_dir.relative_to(ROOT))},
        "inputs_sha256": {k: sha(p) for k, p in inputs.items()},
        "outputs_sha256": {k: {"path": str(p.relative_to(ROOT)), "sha256": sha(p), "bytes": p.stat().st_size}
                           for k, p in outputs.items() if p.exists()},
        "scope": {
            "reused": ["AIFS-single-1.1 1.5deg backgrounds (2021 from the assembled experiment manifest, 2022 from bg_aifs_2022)",
                       "ERA5 1.5deg reference fields (era5_240)", "METAR observation token cache (365/365 hits per year, no extraction)",
                       "da_12 DA/NC formal best.pt weights (no training)", "loss_statistics.json physical units and 82ch loss weights"],
            "new": ["NC s42/s43 evaluation at the 365 daily-00Z cycles of 2021 and 2022 (never evaluated before)",
                    "per-cycle sufficient statistics for background/DA/NC (the 2026-11-19 step6 files hold aggregates only, so "
                    "background and DA were re-evaluated on the same fixed list to obtain paired per-date SSE; anchors reproduced)",
                    "distance-bin / station-role / season stratification of NC-DA and the paired moving-block bootstrap"],
            "not_done": ["no training", "no data extraction", "no four-phase full-year inference", "no forecast/cycling"]},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="outputs/step7_nc_gain_da12")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--block-lengths", default="7,3,14")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    run_dir = (ROOT / args.run_dir) if not Path(args.run_dir).is_absolute() else Path(args.run_dir)
    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    loss_w, phys_std = stats["loss_weights"], np.array(stats["physical_std"])
    boot_cfg = {"block_lengths": [int(x) for x in args.block_lengths.split(",")], "n_boot": args.n_boot, "seed": args.seed}

    years = {str(y): summarise_year(run_dir, y, args.offset, args.stride, loss_w, phys_std, boot_cfg) for y in (2022, 2021)}
    cross = {}
    for key in ("mean", "s42", "s43"):
        cross[f"delta_{key}_2022_minus_2021"] = years["2022"]["delta_K"][key] - years["2021"]["delta_K"][key]
    cross["both_years_mean_delta_gt0"] = years["2022"]["delta_K"]["mean"] > 0 and years["2021"]["delta_K"]["mean"] > 0
    cross["ci2022_mean_above_zero"] = years["2022"]["bootstrap"]["7"]["mean"]["ci95"][0] > 0
    cross["ci2021_mean_above_zero"] = years["2021"]["bootstrap"]["7"]["mean"]["ci95"][0] > 0
    cross["seeds_agree_sign_2022"] = (years["2022"]["delta_K"]["s42"] > 0) == (years["2022"]["delta_K"]["s43"] > 0)
    cross["seeds_agree_sign_2021"] = (years["2021"]["delta_K"]["s42"] > 0) == (years["2021"]["delta_K"]["s43"] > 0)
    for y in ("2022", "2021"):
        db = years[y]["distance_bins"]
        cross[f"near_station_share_of_delta_mse_{y}"] = {"bin0_300km_pct": db["share_of_delta_mse_pct"][0],
                                                         "bins_0_1000km_pct": float(sum(db["share_of_delta_mse_pct"][:3]))}

    smoke_path = run_dir / "smoke/smoke_report.json"
    ckpts = {g: {"sha256": v["sha256"], "kind": v["kind"], "step": v["step"], "path": v["path"]}
             for g, v in json.loads(smoke_path.read_text())["checkpoints"].items()} if smoke_path.exists() else None
    summ = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_dir": str(run_dir.relative_to(ROOT)),
            "protocol": {"stride": args.stride, "offset": args.offset, "cycles_per_year": 365, "groups": GROUPS,
                         "metric": "global T2M RMSE (K) = sqrt(sum_t cos-lat-weighted SSE_t / sum_t W_t); ERA5 1.5deg reference",
                         "sign": "Delta = RMSE(NC) - RMSE(DA); positive = DA (current METAR) better than the no-observation NC",
                         "seed_aggregation": "per-seed RMSE first, then arithmetic mean of the two paired seeds' Delta",
                         "bootstrap": boot_cfg,
                         "inputs": {"per_cycle": [years[y]["cycle_list"]["file"] for y in years],
                                    "results": [str((run_dir / f"results_{y}_o{args.offset}.json").relative_to(ROOT)) for y in years],
                                    "anchors": [years[y]["anchor_reproduction"]["file"] for y in years],
                                    "normalization": "outputs/single_da_12_aifs_background/normalization.json",
                                    "loss_statistics": "outputs/single_da_09_full82_loss_balanced/loss_statistics.json",
                                    "backgrounds": {2021: "outputs/single_da_12_aifs_background/backgrounds (AIFS-single-1.1, manifest sha ac9738c3...)",
                                                    2022: "experiments/aifs-background/data/bg_aifs_2022 (AIFS-single-1.1)"},
                                    "observations": "outputs/metar_multivar_cache/c5574974... (da_12 token signature; 365/365 cache hits per year)"},
                         "checkpoints": ckpts,
                         "code": {"eval": "scripts/eval_independent_2022_da12.py", "summarize": "scripts/summarize_nc_gain_da12.py"}},
            "years": years, "cross_year": cross}
    summ["run_manifest"] = run_manifest(run_dir, args)
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    (run_dir / "run_manifest.json").write_text(json.dumps(summ["run_manifest"], indent=1) + "\n")
    md = table(summ)
    (run_dir / "cross_year_table.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
