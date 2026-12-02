#!/usr/bin/env python3
"""Summarise Step 8: heldout-station verification + dewpoint masking (da_12, 2022 daily 00Z).

Reads <run-dir>/per_cycle_2022_o0.jsonl (one line per cycle, every heldout T2M report with
H(x_arm) and T_obs) and produces summary.json + report_tables.md following PROTOCOL.md:

  per-report e_g(r) = H(x_g)(s) - T_obs(r)  [K];  arms background / nc12_s* / da12_s* / da12td_s*
  G (heldout observation gain) = RMSE(NC_s) - RMSE(DA_s)      positive = DA better
  C (dewpoint masking cost)    = RMSE(DA_td_s) - RMSE(DA_s)    positive = masking hurts
  aggregation: per-report pooled (primary) and per-station equal weight (robustness)
  strata: distance to nearest valid input token (pre-registered bins), T2M-token distance,
          station elevation, observation time offset
  paired moving-block bootstrap over dates (7 main, 3/14; 5000; fixed seed), shared resamples
  parallel references: same reports vs ERA5-at-station (Step 7 convention), floor ERA5 - METAR,
          and the Step 7 ERA5 grid metrics for every arm.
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

import eval_heldout_station_da12 as ev  # noqa: E402
import eval_independent_2022_da12 as ev7  # noqa: E402
from eval_independent_2022 import CH  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from error_balanced import metrics  # noqa: E402

ARMS = ev.ARMS
ALL = ARMS + ["era5"]
SEEDS = (42, 43)
DIST_BINS = np.array([0., 25., 50., 100., 300., 1000., np.inf])  # pre-registered (PROTOCOL.md)
ELEV_BINS = np.array([-np.inf, 500., 1500., np.inf])


def bin_labels(bins, unit="km"):
    return [f"{bins[i]:g}-{bins[i + 1]:g}" if np.isfinite(bins[i + 1]) else f">={bins[i]:g}" for i in range(len(bins) - 1)]


def _rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(Path(p))


def load(run_dir: Path, year: int, offset: int):
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    path = run_dir / f"per_cycle_{year}_o{offset}.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    times = [pd.Timestamp(r["valid_utc"]) for r in recs]
    stamps = [r["valid_utc"] for r in recs]
    days = {t.strftime("%Y-%m-%d") for t in times}
    expected = {d.strftime("%Y-%m-%d") for d in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")}
    info = {"file": _rel(path), "n_records": len(recs), "n_unique": len(set(stamps)),
            "first": min(stamps), "last": max(stamps), "all_in_year": all(t.year == year for t in times),
            "all_00z": all(t.hour == 0 for t in times), "missing_days": sorted(expected - days),
            "extra_days": sorted(days - expected), "duplicates": len(stamps) - len(set(stamps))}
    info["ok"] = (len(recs) == 365 and info["n_unique"] == 365 and info["all_in_year"] and info["all_00z"]
                  and not info["missing_days"] and not info["extra_days"] and info["duplicates"] == 0)
    if not info["ok"]:
        raise ValueError(f"cycle list is not the 365-day 00Z protocol: {info}")
    recs.sort(key=lambda r: r["valid_utc"])
    return recs, info


def flatten(recs):
    """Per-report arrays plus a date index; per-report errors for every arm and both references."""
    cols = {k: [] for k in ("station", "lat", "lon", "elev_m", "toff_min", "t_obs", "dist_any_km", "dist_t2m_km", "quality")}
    h = {a: [] for a in ALL}
    date = []
    for d, r in enumerate(recs):
        t = r["heldout_t2m"]
        n = len(t["t_obs"])
        for k in cols:
            cols[k].append(np.asarray(t[k]))
        for a in ALL:
            h[a].append(np.asarray(r["heldout_t2m"]["h"][a], dtype=np.float64))
        date.append(np.full(n, d))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["date"] = np.concatenate(date)
    H = {a: np.concatenate(v) for a, v in h.items()}
    e = {a: H[a] - out["t_obs"] for a in ALL}  # vs METAR
    e_era = {a: H[a] - H["era5"] for a in ARMS}  # analysis - ERA5 at the station (Step 7 convention)
    return out, e, e_era


def station_index(stations):
    uniq = sorted(set(stations))
    m = {s: i for i, s in enumerate(uniq)}
    return np.array([m[s] for s in stations]), uniq


def per_date_sse(e, date, n_dates, mask=None):
    """(n_dates, n_arms) sums of squared error and (n_dates,) counts over the mask."""
    A = len(e)
    sse = np.zeros((n_dates, A))
    cnt = np.zeros(n_dates)
    for a, arr in enumerate(e.values()):
        v = arr if mask is None else np.where(mask, arr, 0.0)
        sse[:, a] = np.bincount(date, weights=v * v, minlength=n_dates)
    c = np.ones(len(date)) if mask is None else mask.astype(np.float64)
    cnt = np.bincount(date, weights=c, minlength=n_dates)
    return sse, cnt


def per_date_station_sse(e, date, sidx, n_dates, n_stations, mask=None):
    """(n_dates, n_stations, n_arms) SSE and (n_dates, n_stations) counts."""
    A = len(e)
    sse = np.zeros((n_dates, n_stations, A))
    cnt = np.zeros((n_dates, n_stations))
    for a, arr in enumerate(e.values()):
        v = arr * arr if mask is None else np.where(mask, arr * arr, 0.0)
        np.add.at(sse[:, :, a], (date, sidx), v)
    if mask is None:
        np.add.at(cnt, (date, sidx), 1.0)
    else:
        np.add.at(cnt, (date, sidx), mask.astype(np.float64))
    return sse, cnt


def mbb_weights(n_dates, block_len, n_boot, seed):
    """(n_boot, n_dates) matrix W: W[b, d] = number of times date d is drawn in replicate b."""
    rng = np.random.default_rng([seed, block_len])
    n_blocks = -(-n_dates // block_len)
    starts = rng.integers(0, n_dates - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n_dates]
    return np.array([np.bincount(row, minlength=n_dates) for row in idx]).astype(np.float64), idx


def rmse_from_sse(sse, cnt, W=None):
    """sqrt(sum SSE / sum count); with W (n_boot, n_dates) -> (n_boot, ...) replicates."""
    if W is None:
        return np.sqrt(sse.sum(0) / np.maximum(cnt.sum(0), 1e-300))
    tot = np.tensordot(W, sse, axes=(1, 0))  # (n_boot, ...)
    num = np.tensordot(W, cnt, axes=(1, 0))  # (n_boot,) or (n_boot, S)
    num = num.reshape(num.shape + (1,) * (tot.ndim - num.ndim))
    return np.sqrt(tot / np.maximum(num, 1e-300))


def station_equal(sse_ds, cnt_ds, W=None):
    """Per-station MSE averaged with equal station weight -> sqrt. sse_ds (N, S, A), cnt_ds (N, S)."""
    if W is None:
        mse = sse_ds.sum(0) / np.maximum(cnt_ds.sum(0)[:, None], 1e-300)  # (S, A)
        ok = cnt_ds.sum(0) > 0
        return np.sqrt(mse[ok].mean(0))
    out = np.empty((W.shape[0], sse_ds.shape[2]))
    for a in range(sse_ds.shape[2]):
        tot = W @ sse_ds[:, :, a]  # (n_boot, S)
        num = W @ cnt_ds  # (n_boot, S)
        ok = num > 0
        mse = np.where(ok, tot / np.maximum(num, 1e-300), np.nan)
        out[:, a] = np.sqrt(np.nanmean(mse, axis=1))
    return out


def deltas(r, gi):
    """G / C / aux from an RMSE vector r (..., A) keyed by arm name; seeds then mean."""
    g = {f"s{s}": r[..., gi[f"nc12_s{s}"]] - r[..., gi[f"da12_s{s}"]] for s in SEEDS}
    c = {f"s{s}": r[..., gi[f"da12td_s{s}"]] - r[..., gi[f"da12_s{s}"]] for s in SEEDS}
    nctd = {f"s{s}": r[..., gi[f"nc12_s{s}"]] - r[..., gi[f"da12td_s{s}"]] for s in SEEDS}
    out = {"G": {**g, "mean": 0.5 * (g["s42"] + g["s43"])},
           "C": {**c, "mean": 0.5 * (c["s42"] + c["s43"])},
           "NC_minus_DAtd": {**nctd, "mean": 0.5 * (nctd["s42"] + nctd["s43"])},
           "bg_minus_NC_mean": 0.5 * (r[..., gi["background"]] - r[..., gi["nc12_s42"]]) + 0.5 * (r[..., gi["background"]] - r[..., gi["nc12_s43"]]),
           "bg_minus_DA_mean": 0.5 * (r[..., gi["background"]] - r[..., gi["da12_s42"]]) + 0.5 * (r[..., gi["background"]] - r[..., gi["da12_s43"]])}
    nc = 0.5 * (r[..., gi["nc12_s42"]] + r[..., gi["nc12_s43"]])
    out["G_pct_vs_NC_mean"] = 100 * out["G"]["mean"] / nc
    return out


def ci(arr):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"ci95": [float(lo), float(hi)], "share_gt0": float((arr > 0).mean()), "mean": float(arr.mean())}


def scalarise(d):
    return {k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else float(v)) for k, v in d.items()}


def stratum_table(name, mask, e, rep, gi, W7, n_dates, boot_cfg):
    """Metrics on a report subset: counts, RMSE per arm, G/C per seed and mean, bootstrap CI (main block)."""
    sse, cnt = per_date_sse(e, rep["date"], n_dates, mask)
    r = rmse_from_sse(sse, cnt)
    rb = rmse_from_sse(sse, cnt, W7)
    d = deltas(r, gi)
    db = deltas(rb, gi)
    out = {"n_reports": int(mask.sum()), "n_stations": int(len(set(rep["station"][mask]))),
           "n_days": int((cnt > 0).sum()), "rmse": {a: float(r[gi[a]]) for a in ALL},
           "rmse_seed_mean": {"nc": 0.5 * (r[gi["nc12_s42"]] + r[gi["nc12_s43"]]), "da": 0.5 * (r[gi["da12_s42"]] + r[gi["da12_s43"]]),
                              "da_td": 0.5 * (r[gi["da12td_s42"]] + r[gi["da12td_s43"]])},
           "G": scalarise(d["G"]), "C": scalarise(d["C"]), "NC_minus_DAtd": scalarise(d["NC_minus_DAtd"]),
           "bg_minus_NC_mean": float(d["bg_minus_NC_mean"]), "bg_minus_DA_mean": float(d["bg_minus_DA_mean"]),
           "G_pct_vs_NC_mean": float(d["G_pct_vs_NC_mean"]),
           "boot_main": {"block_days": boot_cfg["block_lengths"][0],
                         "G_mean": ci(db["G"]["mean"]), "G_s42": ci(db["G"]["s42"]), "G_s43": ci(db["G"]["s43"]),
                         "C_mean": ci(db["C"]["mean"]), "NC_minus_DAtd_mean": ci(db["NC_minus_DAtd"]["mean"])}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="outputs/step8_heldout_station_td_mask_da12")
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--block-lengths", default="7,3,14")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    boot_cfg = {"block_lengths": [int(x) for x in args.block_lengths.split(",")], "n_boot": args.n_boot, "seed": args.seed}
    gi = {a: i for i, a in enumerate(ALL)}
    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    phys_std = np.array(stats["physical_std"])

    recs, info = load(run_dir, args.year, args.offset)
    rep, e, e_era = flatten(recs)
    n_dates = len(recs)
    sidx, stations = station_index(rep["station"])
    n_rep = len(rep["t_obs"])
    per_station_n = np.bincount(sidx, minlength=len(stations))

    # ---- pooled per-report (primary) ----
    sse, cnt = per_date_sse(e, rep["date"], n_dates)
    r = rmse_from_sse(sse, cnt)
    D = deltas(r, gi)
    # floor and the ERA5-at-station reference on the same reports
    h_era5_err = e["era5"]  # H(ERA5) - T_obs
    r_era = {a: float(np.sqrt(np.mean(e_era[a] ** 2))) for a in ARMS}  # analysis - ERA5 at the station
    bias = {a: float(e[a].mean()) for a in ALL}

    # ---- per-station equal weight ----
    sse_ds, cnt_ds = per_date_station_sse(e, rep["date"], sidx, n_dates, len(stations))
    r_st = station_equal(sse_ds, cnt_ds)
    D_st = deltas(r_st, gi)
    # per-station paired Delta (both seeds mean), station-level distribution
    mse_st = sse_ds.sum(0) / np.maximum(cnt_ds.sum(0)[:, None], 1e-300)  # (S, A)
    g_st = 0.5 * (mse_st[:, gi["nc12_s42"]] - mse_st[:, gi["da12_s42"]]) + 0.5 * (mse_st[:, gi["nc12_s43"]] - mse_st[:, gi["da12_s43"]])
    c_st = 0.5 * (mse_st[:, gi["da12td_s42"]] - mse_st[:, gi["da12_s42"]]) + 0.5 * (mse_st[:, gi["da12td_s43"]] - mse_st[:, gi["da12_s43"]])
    ok_st = cnt_ds.sum(0) > 0
    # station-level share of stations whose MSE improves (DA vs NC), equal-weight and report-weighted
    station_summary = {"n_stations": int(ok_st.sum()),
                       "share_stations_G_mse_gt0": float((g_st[ok_st] > 0).mean()),
                       "share_reports_in_stations_G_mse_gt0": float(per_station_n[ok_st][g_st[ok_st] > 0].sum() / per_station_n[ok_st].sum()),
                       "share_stations_C_mse_gt0": float((c_st[ok_st] > 0).mean()),
                       "median_station_G_mse_K2": float(np.median(g_st[ok_st])),
                       "reports_per_station": {"min": int(per_station_n[ok_st].min()), "median": float(np.median(per_station_n[ok_st])),
                                               "max": int(per_station_n[ok_st].max())},
                       "top10_stations_by_reports": [{"station": stations[i], "n": int(per_station_n[i])} for i in np.argsort(-per_station_n)[:10]],
                       "top10_share_of_reports": float(np.sort(per_station_n)[::-1][:10].sum() / per_station_n.sum())}

    # ---- bootstrap (pooled + station-equal), all block lengths ----
    boot = {}
    for L in boot_cfg["block_lengths"]:
        W, _ = mbb_weights(n_dates, L, args.n_boot, args.seed)
        rb = rmse_from_sse(sse, cnt, W)
        rsb = station_equal(sse_ds, cnt_ds, W)
        db, dsb = deltas(rb, gi), deltas(rsb, gi)
        boot[str(L)] = {"pooled": {k: {s: ci(v[s]) for s in ("s42", "s43", "mean")} for k, v in db.items() if isinstance(v, dict)},
                        "pooled_bg_minus_NC_mean": ci(db["bg_minus_NC_mean"]), "pooled_bg_minus_DA_mean": ci(db["bg_minus_DA_mean"]),
                        "station_equal": {k: {s: ci(v[s]) for s in ("s42", "s43", "mean")} for k, v in dsb.items() if isinstance(v, dict)}}
    W7, _ = mbb_weights(n_dates, boot_cfg["block_lengths"][0], args.n_boot, args.seed)

    # ---- strata ----
    d_any = rep["dist_any_km"]
    d_t2m = rep["dist_t2m_km"]
    labels = bin_labels(DIST_BINS)
    dist = {"bins_km": labels, "primary": {}, "secondary_t2m_token": {}, "dist_any_km_quantiles": {q: float(np.quantile(d_any, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}}
    for b, lab in enumerate(labels):
        m = (d_any >= DIST_BINS[b]) & (d_any < DIST_BINS[b + 1])
        if m.sum():
            dist["primary"][lab] = stratum_table(lab, m, e, rep, gi, W7, n_dates, boot_cfg)
        m2 = (d_t2m >= DIST_BINS[b]) & (d_t2m < DIST_BINS[b + 1])
        if m2.sum():
            dist["secondary_t2m_token"][lab] = stratum_table(lab, m2, e, rep, gi, W7, n_dates, boot_cfg)
    elev_labels = ["<500 m", "500-1500 m", ">=1500 m"]
    elev = {lab: stratum_table(lab, (rep["elev_m"] >= ELEV_BINS[b]) & (rep["elev_m"] < ELEV_BINS[b + 1]), e, rep, gi, W7, n_dates, boot_cfg)
            for b, lab in enumerate(elev_labels)}
    toff = {"offset_0_min": stratum_table("0", rep["toff_min"] == 0, e, rep, gi, W7, n_dates, boot_cfg),
            "offset_neg_min": stratum_table("<0", rep["toff_min"] < 0, e, rep, gi, W7, n_dates, boot_cfg)}
    quality = {int(q): stratum_table(str(q), rep["quality"] == q, e, rep, gi, W7, n_dates, boot_cfg) for q in np.unique(rep["quality"])}

    # ---- ERA5 grid metrics (Step 7 conventions) + cross-check ----
    sse_global = np.zeros((len(ARMS), 82)); den_global = 0.0
    for rec in recs:
        sse_global += np.stack([rec["sse_n"][a] for a in ARMS]); den_global += rec["den"]
    rmse_grid = np.sqrt(sse_global / den_global) * phys_std
    grid = {"t2m_rmse": {a: float(rmse_grid[i, ev.CH_T2M]) for i, a in enumerate(ARMS)},
            "score_82ch": {a: float(metrics(sse_global[i], den_global, stats["loss_weights"], phys_std, CHANNELS)["score"]) for i, a in enumerate(ARMS)},
            "u10": {a: float(rmse_grid[i, CH["u10"]]) for i, a in enumerate(ARMS)}, "mslp": {a: float(rmse_grid[i, CH["mslp"]]) for i, a in enumerate(ARMS)}}
    grid["G"] = {f"s{s}": grid["t2m_rmse"][f"nc12_s{s}"] - grid["t2m_rmse"][f"da12_s{s}"] for s in SEEDS}
    grid["G"]["mean"] = 0.5 * (grid["G"]["s42"] + grid["G"]["s43"])
    grid["C"] = {f"s{s}": grid["t2m_rmse"][f"da12td_s{s}"] - grid["t2m_rmse"][f"da12_s{s}"] for s in SEEDS}
    grid["C"]["mean"] = 0.5 * (grid["C"]["s42"] + grid["C"]["s43"])
    grid["NC_minus_DAtd_mean"] = 0.5 * (grid["t2m_rmse"]["nc12_s42"] - grid["t2m_rmse"]["da12td_s42"]) + 0.5 * (grid["t2m_rmse"]["nc12_s43"] - grid["t2m_rmse"]["da12td_s43"])
    res_path = run_dir / f"results_{args.year}_o{args.offset}.json"
    if res_path.exists():
        rs = json.loads(res_path.read_text())
        grid["script_results_max_abs_diff"] = max(abs(rs["global_surface_rmse"][a]["t2m"] - grid["t2m_rmse"][a]) for a in ARMS)
    s7_path = ROOT / "outputs/step7_nc_gain_da12/summary.json"
    if s7_path.exists():
        s7s = json.loads(s7_path.read_text())["years"][str(args.year)]["rmse_t2m_K"]
        grid["step7_crosscheck"] = {a: {"step7": s7s[a], "here": grid["t2m_rmse"][a], "abs_diff": abs(s7s[a] - grid["t2m_rmse"][a])}
                                    for a in ("background", "nc12_s42", "nc12_s43", "da12_s42", "da12_s43")}

    # ---- report-level descriptive stats ----
    desc = {"n_reports": int(n_rep), "n_stations": int(len(stations)), "reports_per_day": {"min": int(cnt.min()), "mean": float(cnt.mean()), "max": int(cnt.max())},
            "n_input_valid_per_cycle": {"min": int(min(r["n_input_valid"] for r in recs)), "mean": float(np.mean([r["n_input_valid"] for r in recs])), "max": int(max(r["n_input_valid"] for r in recs))},
            "n_td_masked_per_cycle": {"min": int(min(r["n_td_masked"] for r in recs)), "mean": float(np.mean([r["n_td_masked"] for r in recs])), "max": int(max(r["n_td_masked"] for r in recs))},
            "quality_code_counts": {int(q): int((rep["quality"] == q).sum()) for q in np.unique(rep["quality"])},
            "toff_min_quantiles": {q: float(np.quantile(rep["toff_min"], q)) for q in (0.1, 0.5, 0.9)},
            "elev_m_quantiles": {q: float(np.quantile(rep["elev_m"], q)) for q in (0.1, 0.5, 0.9, 0.99)}}

    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol_file": str((run_dir / "PROTOCOL.md").relative_to(ROOT)),
               "cycle_list": info, "report_level": desc,
               "vs_metar": {"rmse_pooled": {a: float(r[gi[a]]) for a in ALL}, "bias_pooled": bias,
                            "floor_era5_minus_metar_rmse": float(np.sqrt(np.mean(h_era5_err ** 2))), "floor_era5_minus_metar_bias": float(h_era5_err.mean()),
                            "pooled": scalarise(D),
                            "station_equal": {"rmse": {a: float(r_st[gi[a]]) for a in ALL}, **scalarise(D_st)},
                            "per_station": station_summary},
               "vs_era5_at_station": {"rmse": r_era, "G_mean": 0.5 * (r_era["nc12_s42"] - r_era["da12_s42"]) + 0.5 * (r_era["nc12_s43"] - r_era["da12_s43"]),
                                      "C_mean": 0.5 * (r_era["da12td_s42"] - r_era["da12_s42"]) + 0.5 * (r_era["da12td_s43"] - r_era["da12_s43"])},
               "era5_grid": grid, "bootstrap": boot, "strata": {"distance_any_token": dist, "elevation": elev, "time_offset": toff, "quality": quality},
               "bootstrap_config": boot_cfg, "arms": ARMS}
    summary["run_manifest"] = manifest(run_dir, args, boot_cfg)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (run_dir / "run_manifest.json").write_text(json.dumps(summary["run_manifest"], indent=1) + "\n")
    md = tables(summary)
    (run_dir / "report_tables.md").write_text(md)
    print(md)


def manifest(run_dir, args, boot_cfg):
    import hashlib, subprocess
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
    inputs = {"normalization": ev7.EXP / "normalization.json", "loss_statistics": ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json",
              "background_manifest_2022": ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json"}
    if (run_dir / "PROTOCOL.md").exists():
        inputs["protocol"] = run_dir / "PROTOCOL.md"
    for g, p in ev.CKPTS.items():
        inputs[f"checkpoint_{g}"] = p; inputs[f"config_{g}"] = p.parent / "config.json"
    outputs = {"per_cycle": run_dir / f"per_cycle_{args.year}_o{args.offset}.jsonl", "results": run_dir / f"results_{args.year}_o{args.offset}.json"}
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "head": git("rev-parse", "HEAD"), "status_porcelain": git("status", "--porcelain").splitlines()},
            "scripts": {s: sha(ROOT / s) for s in ("scripts/eval_heldout_station_da12.py", "scripts/summarize_step8_heldout.py", "scripts/smoke_step8_heldout.py",
                                                   "scripts/eval_independent_2022_da12.py", "scripts/eval_independent_2022.py", "scripts/step3_obs_content_diag.py",
                                                   "scripts/error_balanced_trainer.py", "scripts/traditional_da/run_neural.py",
                                                   "src/offgrid_da/models/analysis.py", "src/offgrid_da/models/observation_encoder.py",
                                                   "src/offgrid_da/data/metar_multivar.py", "src/offgrid_da/data/qc.py", "src/offgrid_da/data/stations.py",
                                                   "src/offgrid_da/data/alignment.py", "src/offgrid_da/data/multivar_dataset.py")},
            "commands": {"eval": f"python scripts/eval_heldout_station_da12.py --year {args.year} --stride 4 --offset {args.offset} --out {_rel(run_dir)}",
                         "smoke": "python scripts/smoke_step8_heldout.py",
                         "summarize": f"python scripts/summarize_step8_heldout.py --run-dir {_rel(run_dir)}"},
            "inputs_sha256": {k: sha(p) for k, p in inputs.items()},
            "outputs_sha256": {k: {"path": _rel(p), "sha256": sha(p), "bytes": p.stat().st_size} for k, p in outputs.items() if p.exists()},
            "bootstrap": boot_cfg,
            "scope": {"reused": ["AIFS-single-1.1 backgrounds (bg_aifs_2022)", "ERA5 1.5deg reference", "METAR token cache (365/365 hits)",
                                 "da_12 DA/NC formal best.pt (no training)", "deterministic heldout station split (seed 42, 20 %)"],
                      "new": ["H(x) at every heldout T2M report for background / NC / DA / DA-with-dewpoint-masked / ERA5",
                              "distance from each heldout report to the nearest valid input token (any variable, T2M only)",
                              "paired moving-block bootstrap and strata of PROTOCOL.md"],
                      "not_done": ["no training (no 4-variable vs 5-variable matched retrain)", "no data extraction", "no four-phase / forecast / cycling"]}}


def f6(x):
    return f"{x:.6f}"


def tables(s):
    vm, ve, gr, bt = s["vs_metar"], s["vs_era5_at_station"], s["era5_grid"], s["bootstrap"]
    rp, rs = vm["rmse_pooled"], vm["station_equal"]["rmse"]
    P, S = vm["pooled"], vm["station_equal"]
    L = []
    L += ["# Step 8 — heldout-station T2M verification + dewpoint masking (da_12, 2022 daily 00Z)", "",
          f"Cycles: {s['cycle_list']['n_records']} (00Z, {s['cycle_list']['first'][:10]} … {s['cycle_list']['last'][:10]}); heldout T2M reports: {s['report_level']['n_reports']} "
          f"from {s['report_level']['n_stations']} stations ({s['report_level']['reports_per_day']['min']}–{s['report_level']['reports_per_day']['max']} per day). "
          f"Reference = the station's own METAR T2M; e = H(x) − T_obs, H bilinear. Positive Δ = improvement.", "",
          "## 1. Headline (K)", "",
          "| aggregation | background | NC s42 / s43 | DA s42 / s43 | DA−Td s42 / s43 | ERA5 (floor) | **G s42 / s43 / mean** | **C s42 / s43 / mean** | NC − DA_td mean | bg − NC | bg − DA |",
          "|---|---:|---|---|---|---:|---|---|---:|---:|---:|"]
    for name, r, d in (("per-report pooled (primary)", rp, P), ("per-station equal weight", rs, S)):
        L.append(f"| {name} | {f6(r['background'])} | {f6(r['nc12_s42'])} / {f6(r['nc12_s43'])} | {f6(r['da12_s42'])} / {f6(r['da12_s43'])} | "
                 f"{f6(r['da12td_s42'])} / {f6(r['da12td_s43'])} | {f6(r['era5'])} | **{f6(d['G']['s42'])} / {f6(d['G']['s43'])} / {f6(d['G']['mean'])}** | "
                 f"**{f6(d['C']['s42'])} / {f6(d['C']['s43'])} / {f6(d['C']['mean'])}** | {f6(d['NC_minus_DAtd']['mean'])} | {f6(d['bg_minus_NC_mean'])} | {f6(d['bg_minus_DA_mean'])} |")
    L += ["", f"G relative to NC (pooled): {P['G_pct_vs_NC_mean']:.2f}%. Bias (mean e, pooled): " + ", ".join(f"{a} {vm['bias_pooled'][a]:+.3f}" for a in ev.ARMS) +
          f"; ERA5 floor bias {vm['floor_era5_minus_metar_bias']:+.3f} K.", "",
          "## 2. Paired moving-block bootstrap over dates (K; 95% percentile interval; share of replicates with Δ>0)", "",
          f"{s['bootstrap_config']['n_boot']} replicates, seed {s['bootstrap_config']['seed']}; block lengths {s['bootstrap_config']['block_lengths']} days (main = first).", "",
          "| aggregation | block | G s42 | G s43 | **G mean** | C mean | NC − DA_td mean |", "|---|---:|---|---|---|---|---|"]
    for agg, key in (("pooled", "pooled"), ("station-equal", "station_equal")):
        for Lk in s["bootstrap_config"]["block_lengths"]:
            b = bt[str(Lk)][key]
            c = lambda m, sd="mean": f"[{f6(b[m][sd]['ci95'][0])}, {f6(b[m][sd]['ci95'][1])}] ({b[m][sd]['share_gt0']:.3f})"
            L.append(f"| {agg} | {Lk} | {c('G', 's42')} | {c('G', 's43')} | **{c('G')}** | {c('C')} | {c('NC_minus_DAtd')} |")
    L += ["", "## 3. Two references on the same heldout reports (K)", "",
          "| arm | RMSE vs METAR (pooled) | RMSE vs ERA5-at-station (Step 7 convention) |", "|---|---:|---:|"]
    for a in ev.ARMS:
        L.append(f"| {a} | {f6(rp[a])} | {f6(ve['rmse'][a])} |")
    L += [f"| era5 | {f6(rp['era5'])} (floor: H(ERA5) − T_obs) | 0 |", "",
          f"vs ERA5-at-station: G mean {f6(ve['G_mean'])}, C mean {f6(ve['C_mean'])}.", "",
          "## 4. ERA5 grid metrics (Step 7 conventions; all arms)", "",
          "| arm | T2M RMSE (K) | 82-ch score |", "|---|---:|---:|"]
    for a in ev.ARMS:
        L.append(f"| {a} | {f6(gr['t2m_rmse'][a])} | {gr['score_82ch'][a]:.4f} |")
    L += ["", f"Grid G mean {f6(gr['G']['mean'])}, grid C mean {f6(gr['C']['mean'])}, grid NC − DA_td mean {f6(gr['NC_minus_DAtd_mean'])}."
          + (f" Script results max abs diff {gr['script_results_max_abs_diff']:.1e}." if "script_results_max_abs_diff" in gr else "")
          + (" Step 7 cross-check: " + ", ".join(f"{a} Δ{v['abs_diff']:.1e}" for a, v in gr["step7_crosscheck"].items()) + "." if "step7_crosscheck" in gr else ""), "",
          "## 5. Distance from the heldout station to the nearest valid input token (primary stratification; per-report pooled; seed-mean RMSE)", "",
          f"dist_any quantiles (km): " + ", ".join(f"q{int(q * 100)}={v:.0f}" for q, v in s['strata']['distance_any_token']['dist_any_km_quantiles'].items()), "",
          "| bin (km) | stations | reports | days | background | NC | DA | DA−Td | G s42 / s43 / mean | G mean 95% CI | C mean | NC − DA_td |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|"]
    for lab, t in s["strata"]["distance_any_token"]["primary"].items():
        rs_ = t["rmse_seed_mean"]
        L.append(f"| {lab} | {t['n_stations']} | {t['n_reports']} | {t['n_days']} | {f6(t['rmse']['background'])} | {f6(rs_['nc'])} | {f6(rs_['da'])} | {f6(rs_['da_td'])} | "
                 f"{f6(t['G']['s42'])} / {f6(t['G']['s43'])} / {f6(t['G']['mean'])} | [{f6(t['boot_main']['G_mean']['ci95'][0])}, {f6(t['boot_main']['G_mean']['ci95'][1])}] | "
                 f"{f6(t['C']['mean'])} | {f6(t['NC_minus_DAtd']['mean'])} |")
    L += ["", "Secondary: distance to the nearest valid input **T2M** token:", "",
          "| bin (km) | stations | reports | NC | DA | DA−Td | G mean | G mean 95% CI | C mean |", "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for lab, t in s["strata"]["distance_any_token"]["secondary_t2m_token"].items():
        rs_ = t["rmse_seed_mean"]
        L.append(f"| {lab} | {t['n_stations']} | {t['n_reports']} | {f6(rs_['nc'])} | {f6(rs_['da'])} | {f6(rs_['da_td'])} | {f6(t['G']['mean'])} | "
                 f"[{f6(t['boot_main']['G_mean']['ci95'][0])}, {f6(t['boot_main']['G_mean']['ci95'][1])}] | {f6(t['C']['mean'])} |")
    L += ["", "## 6. Station elevation and observation time offset", "",
          "| stratum | stations | reports | NC | DA | DA−Td | G mean | G mean 95% CI | C mean |", "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for lab, t in list(s["strata"]["elevation"].items()) + list(s["strata"]["time_offset"].items()):
        rs_ = t["rmse_seed_mean"]
        L.append(f"| {lab} | {t['n_stations']} | {t['n_reports']} | {f6(rs_['nc'])} | {f6(rs_['da'])} | {f6(rs_['da_td'])} | {f6(t['G']['mean'])} | "
                 f"[{f6(t['boot_main']['G_mean']['ci95'][0])}, {f6(t['boot_main']['G_mean']['ci95'][1])}] | {f6(t['C']['mean'])} |")
    ps = vm["per_station"]
    L += ["", "## 7. Per-station view", "",
          f"Stations with ≥1 report: {ps['n_stations']}; reports per station min/median/max = {ps['reports_per_station']['min']}/{ps['reports_per_station']['median']:.0f}/{ps['reports_per_station']['max']}; "
          f"top-10 stations hold {ps['top10_share_of_reports']:.1%} of reports. Share of stations whose per-station MSE improves (DA vs NC, seed mean): {ps['share_stations_G_mse_gt0']:.3f} "
          f"(they hold {ps['share_reports_in_stations_G_mse_gt0']:.1%} of reports); dewpoint masking worsens the per-station MSE in {ps['share_stations_C_mse_gt0']:.3f} of stations. "
          f"Median per-station G (MSE, K²): {ps['median_station_G_mse_K2']:.4f}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
