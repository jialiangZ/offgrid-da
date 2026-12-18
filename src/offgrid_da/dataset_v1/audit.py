"""D7 — full acceptance scan and report tables (plan §D7).

Walks every cycle of 2018–2022 (7,304) and every index: expected / actual / usable cycles, per-stage counts (funnels), duplicates,
NaN / out-of-range checks, time-bound checks; then aggregates by year / month / UTC phase: three-source coverage, observation age and
receipt latency, ACARS pressure bands and platform (route) counts, the archive-gap calendar, station-height minus grid orography,
82-channel background / target statistics and background − target RMSE (stratified subset), observation − background differences
(train statistics + per-year subset), and loader latency / throughput.  2023 is not scanned (integrity table only).

Outputs under ``audit/``: ``validation_cycles.csv`` (one row per cycle × source with flags), ``validation_summary.json``, the
aggregated CSV tables, ``figures/*.png`` and ``load_performance.json``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, LOGS, CYCLES, STATS, atomic_json, timestamp, git_head, read_json, stamp_of, all_cycles, grid_lat_lon
from .views import view_path
from .metar_view import view_path as metar_path
from .operator import StaticFields, PRESSURE
from .io import read_background, read_target

BANDS = ("p<300", "300-500", "500-700", "700-850", ">=850")


def band_idx(p):
    return np.select([p < 300, (p >= 300) & (p < 500), (p >= 500) & (p < 700), (p >= 700) & (p < 850), p >= 850], [0, 1, 2, 3, 4], default=-1)


def scan_cycle(valid) -> dict:
    """Per-cycle validation of the three views: counts, NaNs, time bounds, duplicates, status."""
    valid = pd.Timestamp(valid); t0s = (valid - pd.Timestamp("2018-01-01T00:00:00")).total_seconds()
    row = {"valid": valid.isoformat(), "year": valid.year, "month": valid.month, "hour": valid.hour}
    flags = []
    # METAR
    mp = metar_path(valid)
    if mp.exists():
        z = np.load(mp, allow_pickle=True)
        role = z["role"]; alias = z["alias_excluded"]; ctx = (role == 0) & (alias == 0)
        age_h = (t0s - z["obs_s"]) / 3600.0
        row.update({"metar_records": int(len(role)), "metar_context_records": int(ctx.sum()), "metar_heldout_records": int((role == 1).sum()), "metar_tokens": int(len({(int(s), int(q)) for s, q in zip(z["station_idx"][ctx], z["variable"][ctx])})),
                    "metar_stations": int(len(set(z["station_idx"][ctx].tolist()))), "metar_value_nan": int(np.isnan(z["value"]).sum()), "metar_lat_nan": int(np.isnan(z["lat"]).sum()),
                    "metar_age_min_h": float(age_h.min()) if len(age_h) else None, "metar_age_max_h": float(age_h.max()) if len(age_h) else None, "metar_receipt_max_over_cutoff_s": float((z["recv_s"] - (t0s + 1800)).max()) if len(role) else 0.0,
                    "metar_dup_station_var_bin": int(pd.DataFrame({"s": z["station_idx"], "v": z["variable"], "b": z["bin"]}).duplicated().sum()),
                    "metar_context_heldout_overlap": int(len(set(z["station_idx"][ctx].tolist()) & set(z["station_idx"][role == 1].tolist()))),
                    "metar_negative_latency": int(((z["recv_s"] - z["obs_s"]) < 0).sum()), "metar_latency_p50": float(np.median((z["recv_s"] - z["obs_s"]) / 60.0)) if len(role) else None,
                    "metar_tokens_bin1_fraction": float((z["bin"][ctx] == 1).mean()) if ctx.any() else None})
        if len(age_h) and not ((age_h >= 0) & (age_h <= 6)).all():
            flags.append("metar_age_out_of_window")
        if not len(role):
            flags.append("metar_empty_source_gaps")
        if row["metar_receipt_max_over_cutoff_s"] > 0:
            flags.append("metar_receipt_after_cutoff")
        if row["metar_value_nan"] or row["metar_lat_nan"]:
            flags.append("metar_nan")
        if row["metar_dup_station_var_bin"]:
            flags.append("metar_duplicates")
        if row["metar_context_heldout_overlap"]:
            flags.append("metar_leakage")
        if not (z["bin"] == (age_h.astype(np.int64) + 1)).all():
            flags.append("metar_bin_mismatch")
    else:
        row["metar_status"] = "missing"; flags.append("metar_missing")
    for source in ("aircraft", "drifter"):
        p = view_path(source, valid)
        if not p.exists():
            row[f"{source}_status"] = "missing"; flags.append(f"{source}_view_missing"); continue
        zz = np.load(p, allow_pickle=True); zz = {k: zz[k] for k in zz.files}; f = json.loads(str(zz["funnel"]))
        row[f"{source}_status"] = f["status"]; row[f"{source}_raw_rows"] = f.get("n_raw_rows", 0); row[f"{source}_qc_pass"] = f.get("n_report_qc_pass", 0); row[f"{source}_in_window"] = f.get("n_in_window", 0)
        row[f"{source}_strict"] = f.get("n_strict_before_dedup", 0); row[f"{source}_dups"] = f.get("n_duplicates_dropped", 0); row[f"{source}_records"] = f.get("n_tokens", 0)
        row[f"{source}_platforms"] = f.get("n_platforms", 0); row[f"{source}_masked_platforms"] = f.get("n_platforms_masked", 0); row[f"{source}_lower_boundary_excluded"] = f.get("n_on_lower_boundary_excluded", 0)
        if "lat" not in zz:
            row[f"{source}_empty"] = 1
            continue
        age_h = (t0s - zz["obs_s"].astype(np.float64)) / 3600.0
        lat_min = (zz["recv_s"].astype(np.float64) - zz["obs_s"].astype(np.float64)) / 60.0
        vo = zz["var_ok"]
        row.update({f"{source}_age_p50": float(np.median(age_h)), f"{source}_age_p90": float(np.percentile(age_h, 90)), f"{source}_age_p99": float(np.percentile(age_h, 99)),
                    f"{source}_latency_p50": float(np.median(lat_min)), f"{source}_latency_p95": float(np.percentile(lat_min, 95)), f"{source}_latency_negative": int((lat_min < 0).sum()),
                    f"{source}_with_T": int(((vo & 1) > 0).sum()), f"{source}_with_uv": int(((vo & 2) > 0).sum()), f"{source}_with_pmsl": int(((vo & 4) > 0).sum()),
                    f"{source}_lat_nan": int(np.isnan(zz["lat"]).sum()), f"{source}_T_nan_where_masked": int((((vo & 1) > 0) & ~np.isfinite(zz["T_k"])).sum()),
                    f"{source}_qcflag_reject_bits_set": int(((zz["qc_flags"] & 0xEF) != 0).sum())})
        if source == "aircraft":
            pb = band_idx(zz["p_hpa"]); row.update({f"{source}_band_{b}": int((pb == i).sum()) for i, b in enumerate(BANDS)})
            row[f"{source}_p50_hpa"] = float(np.median(zz["p_hpa"])); row[f"{source}_cruise_fraction"] = float((zz["p_hpa"] < 700).mean()); row[f"{source}_p_gt_1000"] = int((zz["p_hpa"] > 1000).sum())
            row[f"{source}_u_abs_max"] = float(np.abs(zz["u_ms"]).max()); row[f"{source}_T_min"] = float(np.nanmin(zz["T_k"])); row[f"{source}_T_max"] = float(np.nanmax(zz["T_k"]))
        else:
            row.update({f"{source}_pmsl_min": float(np.nanmin(zz["pmsl_pa"])) if ((vo & 4) > 0).any() else None, f"{source}_pmsl_max": float(np.nanmax(zz["pmsl_pa"])) if ((vo & 4) > 0).any() else None,
                        f"{source}_T_min": float(np.nanmin(zz["T_k"])) if ((vo & 1) > 0).any() else None, f"{source}_sst_present_not_T": int(np.isfinite(zz["sst_k"]).sum())})
        if not ((age_h >= 0) & (age_h < 6)).all():
            flags.append(f"{source}_age_out_of_window")
        if (zz["recv_s"] > t0s + 1800).any():
            flags.append(f"{source}_receipt_after_cutoff")
        if row[f"{source}_lat_nan"] or row[f"{source}_T_nan_where_masked"] or row[f"{source}_qcflag_reject_bits_set"]:
            flags.append(f"{source}_nan_or_reject_leak")
        if source == "drifter":
            if not (zz["s1_class_code"] == 0).all():
                flags.append("drifter_class_leak")
            keys = pd.DataFrame({"k": zz["platform_idx"], "m": zz["obs_s"] // 60})
            if keys.duplicated().any():
                flags.append("drifter_duplicates")
        else:
            if (zz["p_hpa"] < 50).any() or (zz["p_hpa"] > 1100).any():
                flags.append("aircraft_pressure_out_of_range")
    row["flags"] = "|".join(flags)
    return row


def _worker(valid):
    return scan_cycle(valid)


def run_scan(workers: int = 24) -> pd.DataFrame:
    import multiprocessing as mp
    cycles = all_cycles(); t0 = time.time(); rows = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, [c.isoformat() for c in cycles], chunksize=8)):
            rows.append(r)
            if (i + 1) % 1000 == 0:
                print(f"scan {i + 1}/{len(cycles)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values("valid").reset_index(drop=True)
    df.to_csv(AUDIT / "validation_cycles.csv", index=False)
    flagged = df.loc[df["flags"].astype(str) != ""]
    from collections import Counter
    summary = {"generated": timestamp(), "git_head": git_head(), "cycles": int(len(df)), "cycles_expected": 7304, "cycles_with_flags": int(len(flagged)), "flag_counts": dict(Counter(f for fl in flagged["flags"] for f in fl.split("|"))),
               "metar_missing": int((df.get("metar_status", pd.Series(dtype=str)) == "missing").sum()),
               "aircraft_status": {k: int(v) for k, v in df["aircraft_status"].value_counts().items()}, "drifter_status": {k: int(v) for k, v in df["drifter_status"].value_counts().items()},
               "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_json(AUDIT / "validation_summary.json", summary)
    print(json.dumps(summary, indent=1))
    return df


# ---------------------------------------------------------------------------------------------- aggregates
def coverage_tables(df: pd.DataFrame) -> dict:
    out = {}
    g = df.groupby(["year", "month", "hour"])
    cov = g.agg(metar_tokens_median=("metar_tokens", "median"), metar_stations_median=("metar_stations", "median"), metar_heldout_records_median=("metar_heldout_records", "median"),
                aircraft_records_median=("aircraft_records", "median"), aircraft_platforms_median=("aircraft_platforms", "median"), aircraft_missing=("aircraft_status", lambda s: int((s == "archive_missing").sum())),
                aircraft_partial=("aircraft_status", lambda s: int((s == "partial_archive").sum())), aircraft_empty=("aircraft_status", lambda s: int((s == "empty").sum())),
                drifter_records_median=("drifter_records", "median"), drifter_platforms_median=("drifter_platforms", "median"), drifter_masked_platforms_median=("drifter_masked_platforms", "median"), cycles=("valid", "size")).reset_index()
    cov.to_csv(AUDIT / "coverage_by_year_month_phase.csv", index=False); out["coverage_by_year_month_phase"] = cov
    yr = df.groupby("year").agg(cycles=("valid", "size"), metar_tokens_median=("metar_tokens", "median"), metar_tokens_p05=("metar_tokens", lambda s: s.quantile(.05)), metar_tokens_p95=("metar_tokens", lambda s: s.quantile(.95)),
                                aircraft_records_median=("aircraft_records", "median"), aircraft_platforms_median=("aircraft_platforms", "median"), aircraft_missing=("aircraft_status", lambda s: int((s == "archive_missing").sum())),
                                aircraft_partial=("aircraft_status", lambda s: int((s == "partial_archive").sum())), drifter_records_median=("drifter_records", "median"), drifter_platforms_median=("drifter_platforms", "median"),
                                drifter_masked_platforms_median=("drifter_masked_platforms", "median")).reset_index()
    yr.to_csv(AUDIT / "coverage_by_year.csv", index=False); out["coverage_by_year"] = yr
    # archive calendar: per day × phase status of aircar
    cal = df.pivot_table(index=df["valid"].str[:10], columns="hour", values="aircraft_status", aggfunc="first")
    cal.to_csv(AUDIT / "archive_calendar_aircar.csv"); out["archive_calendar_aircar"] = cal
    mon = df.groupby(["year", "month"]).agg(cycles=("valid", "size"), aircraft_missing=("aircraft_status", lambda s: int((s == "archive_missing").sum())), aircraft_partial=("aircraft_status", lambda s: int((s == "partial_archive").sum())),
                                            drifter_missing=("drifter_status", lambda s: int((s == "archive_missing").sum()))).reset_index()
    mon["aircraft_missing_rate"] = mon.aircraft_missing / mon.cycles; mon["aircar_missing_or_partial_rate"] = (mon.aircraft_missing + mon.aircraft_partial) / mon.cycles
    mon["over_5pct"] = mon.aircar_missing_or_partial_rate > 0.05
    mon.to_csv(AUDIT / "archive_monthly_rates.csv", index=False); out["archive_monthly_rates"] = mon
    # 2022 00Z re-evaluation subset: missing days
    d22 = df.loc[(df.year == 2022) & (df.hour == 0)]
    out["aircar_2022_00Z_missing_days"] = {"n": int((d22.aircraft_status == "archive_missing").sum()), "partial": int((d22.aircraft_status == "partial_archive").sum()), "days": d22.loc[d22.aircraft_status == "archive_missing", "valid"].str[:10].tolist()}
    # age / latency / pressure
    al = df.groupby("year").agg(aircraft_age_p50=("aircraft_age_p50", "median"), aircraft_age_p90=("aircraft_age_p90", "median"), aircraft_latency_p50=("aircraft_latency_p50", "median"), aircraft_latency_p95=("aircraft_latency_p95", "median"),
                                drifter_age_p50=("drifter_age_p50", "median"), drifter_age_p90=("drifter_age_p90", "median"), drifter_latency_p50=("drifter_latency_p50", "median"), drifter_latency_p95=("drifter_latency_p95", "median"),
                                metar_latency_p50=("metar_latency_p50", "median"), metar_tokens_bin1_fraction=("metar_tokens_bin1_fraction", "median")).reset_index()
    al.to_csv(AUDIT / "age_latency_by_year.csv", index=False); out["age_latency_by_year"] = al
    pb = df.groupby("year")[[f"aircraft_band_{b}" for b in BANDS]].sum(); pb = pb.div(pb.sum(1), axis=0); pb.columns = list(BANDS); pb = pb.reset_index()
    pb["cruise_fraction_p50"] = df.groupby("year").aircraft_cruise_fraction.median().values; pb["p50_hpa_median"] = df.groupby("year").aircraft_p50_hpa.median().values
    pb["p_gt_1000_per_cycle"] = df.groupby("year").aircraft_p_gt_1000.mean().values
    pb.to_csv(AUDIT / "acars_pressure_bands_by_year.csv", index=False); out["acars_pressure_bands_by_year"] = pb
    pbp = df.groupby(["year", "hour"])[[f"aircraft_band_{b}" for b in BANDS]].sum(); pbp = pbp.div(pbp.sum(1), axis=0).reset_index(); pbp.to_csv(AUDIT / "acars_pressure_bands_by_year_phase.csv", index=False)
    # per-phase coverage
    ph = df.groupby("hour").agg(metar_tokens_median=("metar_tokens", "median"), aircraft_records_median=("aircraft_records", "median"), drifter_records_median=("drifter_records", "median"), aircraft_age_p50=("aircraft_age_p50", "median"), drifter_age_p50=("drifter_age_p50", "median")).reset_index()
    ph.to_csv(AUDIT / "coverage_by_phase.csv", index=False); out["coverage_by_phase"] = ph
    return out


def _subset_worker(args):
    """One subset cycle: background / target sums, area-weighted SSE and bias per channel, observation − background differences, orography differences."""
    valid, static_path = args
    from .features import metar_tokens
    from .operator import state_equiv
    static = StaticFields(static_path)
    valid = pd.Timestamp(valid); bg = read_background(valid); tg = read_target(valid)
    d = tg.astype(np.float64) - bg.astype(np.float64)
    w = np.cos(np.deg2rad(grid_lat_lon()[0])).clip(min=0)[:, None] * np.ones((1, 240)); w = w / w.sum()
    sse = (d ** 2 * w).sum((1, 2)); bias = (d * w).sum((1, 2))
    out = {"valid": valid.isoformat(), "year": valid.year, "hour": valid.hour, "sse": sse, "bias": bias, "bg_sum": bg.astype(np.float64).sum((1, 2)), "tg_sum": tg.astype(np.float64).sum((1, 2)),
           "bg_sumsq": (bg.astype(np.float64) ** 2).sum((1, 2)), "tg_sumsq": (tg.astype(np.float64) ** 2).sum((1, 2))}
    z = np.load(metar_path(valid), allow_pickle=True); m = metar_tokens(z)
    orog = static.orography_at(m["lat"], m["lon"])[0] if len(m["lat"]) else np.array([])
    eq = state_equiv(bg, "metar", m["lat"], m["lon"]) if len(m["lat"]) else None
    rec = {"metar_T2M_innov": (m["value"][m["variable"] == 0] - eq["T2M"]["value"][m["variable"] == 0]) if eq else np.array([]), "metar_orography_diff": (m["elev"] - orog) if eq else np.array([])}
    p = view_path("aircraft", valid)
    if p.exists():
        zz = np.load(p, allow_pickle=True)
        if "lat" in zz:
            e = state_equiv(bg, "aircraft", zz["lat"].astype(np.float64), zz["lon"].astype(np.float64), zz["p_hpa"].astype(np.float64), surface_clamp_hpa=1050.0)
            mT = ((zz["var_ok"] & 1) > 0) & e["T"]["valid"]; mu = ((zz["var_ok"] & 2) > 0) & e["U"]["valid"] & e["V"]["valid"]
            rec.update({"aircraft_T_innov": zz["T_k"][mT].astype(np.float64) - e["T"]["value"][mT], "aircraft_T_age": ((pd.Timestamp(str(zz["valid_time"])) - pd.Timestamp("2018-01-01T00:00:00Z")).total_seconds() - zz["obs_s"][mT]) / 3600.0,
                        "aircraft_p": zz["p_hpa"][mT].astype(np.float64), "aircraft_uv_innov": np.concatenate([zz["u_ms"][mu].astype(np.float64) - e["U"]["value"][mu], zz["v_ms"][mu].astype(np.float64) - e["V"]["value"][mu]])})
    p = view_path("drifter", valid)
    if p.exists():
        zz = np.load(p, allow_pickle=True)
        if "lat" in zz:
            e = state_equiv(bg, "drifter", zz["lat"].astype(np.float64), zz["lon"].astype(np.float64))
            mT = ((zz["var_ok"] & 1) > 0) & e["T2M"]["valid"]; mP = ((zz["var_ok"] & 4) > 0) & e["MSLP"]["valid"]
            rec.update({"drifter_T2M_innov": zz["T_k"][mT].astype(np.float64) - e["T2M"]["value"][mT], "drifter_MSLP_innov": zz["pmsl_pa"][mP].astype(np.float64) - e["MSLP"]["value"][mP],
                        "drifter_orography_diff": zz["elev_m"][mT].astype(np.float64) - static.orography_at(zz["lat"][mT].astype(np.float64), zz["lon"][mT].astype(np.float64))[0]})
    return out, rec


def state_and_innovation_subset(stride: int = 8, static_path: Path | None = None, workers: int = 16) -> dict:
    """82-channel background / target statistics and background − target RMSE on a stratified subset (every ``stride``-th cycle), plus
    observation − background differences and station-height − orography per year (sampled cycles)."""
    import multiprocessing as mp
    from .features import metar_tokens
    from .operator import state_equiv
    df = pd.read_csv(AUDIT / "validation_cycles.csv")
    sub = df.iloc[::stride]
    static = StaticFields(static_path or ROOT / "outputs/dataset_v1/static/static_1p5.npz")

    rows = []; recs = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for o, r in pool.imap_unordered(_subset_worker, [(v, str(static_path or ROOT / "outputs/dataset_v1/static/static_1p5.npz")) for v in sub["valid"].tolist()], chunksize=2):
            rows.append(o); recs.append(r)
    from ..data.full_state_data import CHANNELS
    sse = np.sum([r["sse"] for r in rows], 0); n = len(rows); w = np.cos(np.deg2rad(grid_lat_lon()[0])).clip(min=0)[:, None] * np.ones((1, 240)); w = w / w.sum()
    rmse = np.sqrt(sse / n); bias = np.mean([r["bias"] for r in rows], 0)
    bg_mean = np.sum([r["bg_sum"] for r in rows], 0) / (n * 29040); bg_std = np.sqrt(np.sum([r["bg_sumsq"] for r in rows], 0) / (n * 29040) - bg_mean ** 2)
    tg_mean = np.sum([r["tg_sum"] for r in rows], 0) / (n * 29040); tg_std = np.sqrt(np.sum([r["tg_sumsq"] for r in rows], 0) / (n * 29040) - tg_mean ** 2)
    st = pd.DataFrame({"channel": CHANNELS, "background_mean_subset": bg_mean, "background_std_subset": bg_std, "target_mean_subset": tg_mean, "target_std_subset": tg_std, "bg_minus_target_rmse_area_weighted": rmse, "bg_minus_target_bias_area_weighted": bias})
    st.to_csv(AUDIT / "state_channels_subset.csv", index=False)
    by_year = pd.DataFrame([{**{"year": r["year"]}, **{c: float(r["sse"][i]) for i, c in enumerate(CHANNELS)}} for r in rows]).groupby("year").sum()
    by_year = np.sqrt(by_year / pd.DataFrame([{**{"year": r["year"]}} for r in rows]).groupby("year").size().values[:, None])
    by_year.to_csv(AUDIT / "state_bg_minus_target_rmse_by_year_subset.csv")
    # innovation / orography per year (concatenate sampled values)
    inn = {}
    for key in ("metar_T2M_innov", "metar_orography_diff", "aircraft_T_innov", "aircraft_uv_innov", "drifter_T2M_innov", "drifter_MSLP_innov", "drifter_orography_diff"):
        parts = []
        for r, meta in zip(recs, rows):
            if key in r and len(r[key]):
                v = r[key]; step = max(1, len(v) // 20000)
                parts.append(pd.DataFrame({"year": meta["year"], "value": v[::step]}))
        if parts:
            a = pd.concat(parts)
            q = a.groupby("year")["value"].agg(n="size", mean="mean", std="std", p01=lambda s: s.quantile(.01), p50="median", p99=lambda s: s.quantile(.99)).reset_index(); q.insert(0, "quantity", key)
            inn[key] = q
    if inn:
        pd.concat(inn.values()).to_csv(AUDIT / "innovation_and_orography_by_year_subset.csv", index=False)
    return {"subset_cycles": n, "stride": stride, "state": st, "bg_minus_target_rmse_by_year": by_year}


def load_performance(n: int = 40, workers_list=(1, 4)) -> dict:
    """Cold / hot single-sample latency (P50 / P95) and DataLoader throughput with 1 and 4 workers; no optimizer, no training."""
    import resource
    import torch
    from torch.utils.data import DataLoader
    from .dataset import OffgridDataset
    ds = OffgridDataset(split="val")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rng = np.random.default_rng(0); idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    t0 = time.time(); first = []
    for i in idx:
        a = time.time(); s = ds[int(i)]; first.append(time.time() - a)
    hot = []
    for i in idx:
        a = time.time(); ds[int(i)]; hot.append(time.time() - a)
    out = {"cold_s_p50": float(np.percentile(first, 50)), "cold_s_p95": float(np.percentile(first, 95)), "hot_s_p50": float(np.percentile(hot, 50)), "hot_s_p95": float(np.percentile(hot, 95)), "n": int(len(idx)), "component_bytes": {}}
    for name, p in (("background", ds.rows.iloc[0].background_path), ("metar_view", str(metar_path(ds.valid_times[0]))), ("aircraft_view", str(view_path("aircraft", ds.valid_times[0]))), ("drifter_view", str(view_path("drifter", ds.valid_times[0])))):
        out["component_bytes"][name] = Path(p).stat().st_size if Path(p).exists() else None
    out["component_latency_s"] = {}
    for name, fn in (("background", lambda: read_background(ds.valid_times[1])), ("target", lambda: read_target(ds.valid_times[1])), ("metar_view", lambda: np.load(metar_path(ds.valid_times[1]), allow_pickle=True)), ("aircraft_view", lambda: np.load(view_path("aircraft", ds.valid_times[1]), allow_pickle=True))):
        ts = []
        for _ in range(5):
            a = time.time(); fn(); ts.append(time.time() - a)
        out["component_latency_s"][name] = {"p50": float(np.median(ts)), "min": float(np.min(ts))}
    out["throughput"] = {}
    for w in workers_list:
        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=w, collate_fn=lambda s: s, persistent_workers=False)
        it = iter(dl); next(it)
        a = time.time(); k = 0
        for s in it:
            k += 1
            if k >= 24:
                break
        out["throughput"][f"workers_{w}"] = {"samples_per_s": k / (time.time() - a), "s_per_sample": (time.time() - a) / k}
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["memory"] = {"max_rss_MiB_after_cold_hot": round(rss1, 1), "max_rss_MiB_after_dataloaders": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1), "per_sample_bytes_read": {k: v for k, v in out["component_bytes"].items()},
                     "per_sample_MiB_read": round(sum(v for v in out["component_bytes"].values() if v) / 2 ** 20, 1), "io_note": "background + ERA5 on HDD (≈50 MiB/s shared), views on NVMe; 4 workers keep the HDD below its limit at ≈0.25 s/sample"}
    out["recommended_workers"] = 4
    out["note"] = "single process cold = first touch of background (HDD) + ERA5 NetCDF (HDD) + views (NVMe); hot = page cache; measured on the shared server, GPU not used"
    atomic_json(AUDIT / "load_performance.json", {**out, "generated": timestamp(), "git_head": git_head()})
    return out


def figures(tables: dict, subset: dict | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = AUDIT / "figures"; fig_dir.mkdir(exist_ok=True)
    cov = tables["coverage_by_year_month_phase"]; mon = tables["archive_monthly_rates"]
    # 1. monthly coverage of the three sources
    m = cov.groupby(["year", "month"]).agg(metar=("metar_tokens_median", "median"), aircraft=("aircraft_records_median", "median"), drifter=("drifter_records_median", "median")).reset_index()
    x = m.year + (m.month - 0.5) / 12
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, col, lab in zip(ax, ("metar", "aircraft", "drifter"), ("METAR H6 context tokens (median / cycle)", "ACARS strict records (median / cycle)", "drifting buoys strict records (median / cycle)")):
        a.plot(x, m[col] / 1e3, ".-", ms=3); a.set_title(lab); a.set_ylabel("thousands"); a.set_xlabel("year"); a.grid(alpha=.3)
        for y in (2021, 2022):
            a.axvline(y, color="gray", lw=.5)
    fig.suptitle("Dataset V1 — three-source coverage by month (2018–2022; 2023 sealed)"); fig.tight_layout(); fig.savefig(fig_dir / "coverage_monthly.png", dpi=130); plt.close(fig)
    # 2. archive calendar heatmap (aircar)
    cal = tables["archive_calendar_aircar"].reindex(columns=[0, 6, 12, 18])
    code = cal.map(lambda s: {"ok": 0, "partial_archive": 1, "empty": 1, "archive_missing": 2}.get(s, 3)).astype(float)
    fig, ax = plt.subplots(figsize=(14, 5)); ax.imshow(code.values.T, aspect="auto", interpolation="nearest", cmap="Reds", vmin=0, vmax=2)
    ax.set_yticks(range(4)); ax.set_yticklabels(["00Z", "06Z", "12Z", "18Z"]); ticks = [i for i, d in enumerate(cal.index) if d.endswith("-01") or d.endswith("-15")]
    ax.set_xticks(ticks); ax.set_xticklabels([cal.index[i] for i in ticks], rotation=90, fontsize=5); ax.set_title("ACARS (aircar) archive status per day × phase: white ok, light partial/empty, dark missing"); fig.tight_layout(); fig.savefig(fig_dir / "archive_calendar_aircar.png", dpi=130); plt.close(fig)
    # 3. age / latency by year
    al = tables["age_latency_by_year"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for src, c in (("aircraft", "C1"), ("drifter", "C2"), ("metar", "C3")):
        if f"{src}_age_p50" in al:
            ax[0].plot(al.year, al[f"{src}_age_p50"], "o-", color=c, label=f"{src} age p50")
        if f"{src}_age_p90" in al:
            ax[0].plot(al.year, al[f"{src}_age_p90"], "s--", color=c, label=f"{src} age p90")
        ax[1].plot(al.year, al[f"{src}_latency_p50"], "o-", color=c, label=f"{src} latency p50")
        if f"{src}_latency_p95" in al:
            ax[1].plot(al.year, al[f"{src}_latency_p95"], "s--", color=c, label=f"{src} latency p95")
    ax[0].set_ylabel("observation age (h)"); ax[1].set_ylabel("receipt latency (min)"); ax[0].set_title("age at t"); ax[1].set_title("receipt latency"); [a.grid(alpha=.3) and a.legend(fontsize=7) for a in ax]
    fig.tight_layout(); fig.savefig(fig_dir / "age_latency_by_year.png", dpi=130); plt.close(fig)
    # 4. ACARS pressure bands by year
    pb = tables["acars_pressure_bands_by_year"]
    fig, ax = plt.subplots(figsize=(7, 4)); bottom = np.zeros(len(pb))
    for b, c in zip(BANDS, plt.cm.viridis(np.linspace(0, 1, 5))):
        ax.bar(pb.year.astype(str), pb[b], bottom=bottom, label=b, color=c); bottom += pb[b].values
    ax.set_ylabel("fraction of strict records"); ax.set_title("ACARS pressure-band composition by year"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(fig_dir / "acars_pressure_bands.png", dpi=130); plt.close(fig)
    # 5. 82-channel background − target RMSE
    if subset:
        st = subset["state"]; ch = st.channel.str.replace("@", "\n@", regex=False)
        fig, ax = plt.subplots(figsize=(16, 4)); ax.bar(range(len(st)), st.bg_minus_target_rmse_area_weighted); ax.set_xticks(range(len(st))); ax.set_xticklabels(ch, fontsize=4, rotation=90)
        ax.set_ylabel("background − ERA5 RMSE (physical, area-weighted)"); ax.set_title(f"AIFS +6h background error per channel (strided subset, n={subset['subset_cycles']})"); fig.tight_layout(); fig.savefig(fig_dir / "state_bg_minus_target_rmse_channels.png", dpi=130); plt.close(fig)
    # 6. monthly archive-missing rate
    fig, ax = plt.subplots(figsize=(12, 3.5)); ax.bar(mon.year + (mon.month - 0.5) / 12, mon.aircar_missing_or_partial_rate * 100); ax.axhline(5, color="r", ls="--", lw=.8, label="5 %"); ax.set_ylabel("% cycles missing/partial"); ax.set_title("aircar archive gaps by month (window-level: either t−6h or t object absent)"); ax.legend(); fig.tight_layout(); fig.savefig(fig_dir / "archive_monthly_rate.png", dpi=130); plt.close(fig)


def run(workers: int = 24, stride: int = 8, with_perf: bool = True) -> dict:
    t0 = time.time()
    from .common import storage_guard; storage_guard()
    df = run_scan(workers)
    tables = coverage_tables(df)
    sub = state_and_innovation_subset(stride=stride)
    figures(tables, sub)
    perf = load_performance() if with_perf else None
    out = {"generated": timestamp(), "git_head": git_head(), "elapsed_seconds": round(time.time() - t0, 1), "validation": read_json(AUDIT / "validation_summary.json"), "subset_cycles": sub["subset_cycles"], "load_performance": perf}
    atomic_json(AUDIT / "audit_summary.json", out)
    return out


if __name__ == "__main__":
    import sys
    run(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 24)
