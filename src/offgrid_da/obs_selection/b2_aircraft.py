"""B2.3 S4 aircraft special review: cross-stream QC, height/units verification, 4-arm proxy (base/meta/wind/full) on the frozen
2020 dates with a fixed 250 hPa grid wind proxy, thinning economics and a merged-branch smoke test.

Streams: ``aircar`` (ACARS; height only as IALT = indicated/pressure altitude) and ``aircft`` (AMDAR; FLVL / PSAL / 7002 height).
First-round mislabel corrected here: NCEP local 011031/011032/011033 are DGOT (degree of turbulence) and turbulence heights, not
u/v components — wind is derived only from WDIR/WSPD (011001/011002, m/s, meteorological "from" direction).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head, ROOT
from .audit import coverage_masks, select_strict, h6_locations, _xyz, _dist_km, col
from .b2 import B2_DIR, B2_DECODED, validation_dates, SEASON
from .ingest import std_atm_pressure_hpa
from .proxy import _era5, _bg, _sample, _time_features, _h6_features, _scales, PRESS
from offgrid_da.obs_time.radiosonde import wind_uv

FIT_YEARS = (2018, 2019); VAL_YEAR = 2020
T_RANGE = (180.0, 340.0); WSPD_MAX = 130.0
CROSS_STREAM_THRESH = dict(dt_s=60.0, dist_km=1.0, dp_hpa=5.0, dwspd=0.5, dwdir_deg=10.0, dT=0.5)


# ---------------------------------------------------------------------------------------------- loading / QC
_CACHE: dict = {}


def load_stream(stream: str, cycles) -> pd.DataFrame | None:
    tag = {"S4_aircar": "aircar", "S4_aircft": "aircft"}[stream]
    frames = []
    for p in sorted(B2_DECODED.glob(f"{tag}_b2*_reports.parquet")) + sorted(B2_DECODED.glob(f"{tag}_d15_reports.parquet")):
        if p not in _CACHE:
            _CACHE[p] = pd.read_parquet(p)
        df = _CACHE[p]
        want = {c for c in cycles}
        sel = df.loc[df.file.map(lambda f: _cycle_of(f) in want)]
        if len(sel):
            frames.append(sel)
    return pd.concat(frames, ignore_index=True) if frames else None


def _cycle_of(fname: str):
    import re
    m = re.search(r"(\d{8})\.t(\d{2})z", fname)
    return pd.Timestamp(f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]} {m.group(2)}:00")


def qc(df: pd.DataFrame, t) -> tuple[pd.DataFrame, dict]:
    """Version/time/validity filter then height assignment.  Drops: obs after t, outside (t−6h, t], receipt > t+30 min or missing,
    bad position, T outside [180, 340] K, wspd > 130 m/s, no usable height.  CORN/BBB (corrections) are kept but flagged; de-duplication
    (platform, minute, 0.001°) keeps the earliest receipt."""
    t = pd.Timestamp(t)
    n0 = len(df)
    g = df.loc[df.obs_time.notna() & df.lat.notna() & df.lon.notna()].copy()
    g = g.loc[(g.lat.abs() <= 90) & (g.wspd.isna() | (g.wspd <= WSPD_MAX)) & (g.t_k.isna() | g.t_k.between(*T_RANGE))]
    g["minute"] = g.obs_time.dt.floor("min")
    strict = select_strict(g, t)
    strict = strict.assign(lat3=strict.lat.round(3), lon3=strict.lon.round(3)).sort_values("received").drop_duplicates(subset=["platform_id", "minute", "lat3", "lon3"], keep="first")
    # height → pressure (direct pressure first; FLVL / PSAL / IALT are pressure altitudes → standard atmosphere; 7002 "height of sensor" has no reference → dropped)
    # direct pressure first (007004 PRLC); pressure-altitude references (007197 FLVL, 007010 FLVLST, 007196 PSAL, 010070 IALT) via the
    # standard atmosphere with a flag; heights with undocumented reference (007002 HMSL "height or altitude", 007007 HEIT "height") are dropped
    prlc = col(strict, "prlc_pa") / 100.0
    p = prlc.copy(); src = pd.Series(np.where(prlc.notna(), "prlc_direct", None), index=strict.index).astype(object)
    for name, cname in (("flvl_std_atm", "flvl_m"), ("flvlst_std_atm", "flvlst_m"), ("psal_std_atm", "psal_m"), ("ialt_std_atm", "ialt_m")):
        series = col(strict, cname); fill = p.isna() & series.notna()
        p = p.where(~fill, series.map(std_atm_pressure_hpa)); src = src.where(~fill, name)
    unknown = col(strict, "hmsl_m").notna() | col(strict, "heit_m").notna()
    strict["p_hpa"] = p; strict["p_source"] = src
    n_before_height = int(len(strict)); n_unknown_only = int((strict.p_hpa.isna() & unknown).sum())
    strict = strict.loc[strict.p_hpa.notna()]
    u, v = wind_uv(strict.wdir.fillna(0).to_numpy(), strict.wspd.to_numpy())
    strict["u"] = np.where(strict.wdir.notna() & strict.wspd.notna(), u, np.nan); strict["v"] = np.where(strict.wdir.notna() & strict.wspd.notna(), v, np.nan)
    strict["cruise"] = strict.p_hpa < 700   # ≈ > 3 km
    stats = {"n_raw": n0, "n_positioned_valid_range": len(g), "n_in_window": int(len(select_strict(g, t, require_receipt=False))), "n_strict_before_dedup": int(len(select_strict(g, t))),
             "n_after_dedup": n_before_height, "n_after_dedup_and_height": int(len(strict)), "n_dropped_unknown_ref_height_hmsl_heit": n_unknown_only, "p_source_counts": strict.p_source.value_counts().to_dict(),
             "n_corrected_corn": int((strict.corn == 1).sum()), "n_bbb": int(strict.bbb.notna().sum()), "n_rsrd_restricted": int((strict.rsrd == 128).sum()),
             "p_hpa_p10_p50_p90": [round(float(x), 1) for x in strict.p_hpa.quantile([.1, .5, .9])], "frac_cruise_lt700": float(strict.cruise.mean()) if len(strict) else None,
             "n_platforms": int(strict.platform_id.nunique())}
    return strict, stats


def cross_stream_duplicates(ac: pd.DataFrame, af: pd.DataFrame, th=CROSS_STREAM_THRESH) -> tuple[pd.DataFrame, dict]:
    """Same physical report relayed via ACARS and AMDAR: |Δt| ≤ dt_s, distance ≤ dist_km, |Δp| ≤ dp_hpa, |Δwspd| ≤ dwspd,
    |Δwdir| ≤ dwdir_deg (wrapped), |ΔT| ≤ dT.  Reports at different heights of the same ascent/descent are never merged."""
    from scipy.spatial import cKDTree
    if ac.empty or af.empty:
        return pd.DataFrame(), {"n_pairs": 0, "thresholds": th}
    tree = cKDTree(_xyz(af.lat.to_numpy(), af.lon.to_numpy()))
    pairs = []
    ch = tree.query_ball_point(_xyz(ac.lat.to_numpy(), ac.lon.to_numpy()), r=2 * np.sin(th["dist_km"] / 6371.0 / 2))
    for i, js in enumerate(ch):
        for j in js:
            a = ac.iloc[i]; b = af.iloc[j]
            if abs((a.obs_time - b.obs_time).total_seconds()) > th["dt_s"] or abs(a.p_hpa - b.p_hpa) > th["dp_hpa"]:
                continue
            if pd.notna(a.t_k) and pd.notna(b.t_k) and abs(a.t_k - b.t_k) > th["dT"]:
                continue
            if pd.notna(a.wspd) and pd.notna(b.wspd):
                if abs(a.wspd - b.wspd) > th["dwspd"]:
                    continue
                dd = abs(((a.wdir - b.wdir + 540) % 360) - 180)
                if dd > th["dwdir_deg"]:
                    continue
            pairs.append((ac.index[i], af.index[j]))
    pr = pd.DataFrame(pairs, columns=["ac_idx", "af_idx"])
    return pr, {"n_pairs": len(pr), "n_acarcars_involved": int(pr.ac_idx.nunique()) if len(pr) else 0, "n_aircft_involved": int(pr.af_idx.nunique()) if len(pr) else 0, "thresholds": th}


def merge_streams(ac: pd.DataFrame, af: pd.DataFrame, pr: pd.DataFrame) -> pd.DataFrame:
    """Merged set: all ACARS + AMDAR reports; for a cross-stream pair keep the EARLIEST receipt (tie: ACARS) and tag the kept row."""
    drop_af = set(pr.af_idx) if len(pr) else set()
    af2 = af.drop(index=[i for i in drop_af if i in af.index]); ac2 = ac.copy()
    both = pd.concat([ac2.assign(stream="aircar"), af2.assign(stream="aircft")], ignore_index=True)
    return both


# ---------------------------------------------------------------------------------------------- proxy tables
def _aircraft_records(valid, streams=("S4_aircar", "S4_aircft"), cross_th=CROSS_STREAM_THRESH) -> tuple[pd.DataFrame, dict]:
    t = pd.Timestamp(valid)
    parts = []; stats = {}
    dfs = {}
    for s in streams:
        df = load_stream(s, [t])
        if df is None:
            continue
        q, st = qc(df, t); dfs[s] = q; stats[s] = st
    if not dfs:
        return None, stats
    ac = dfs.get("S4_aircar", pd.DataFrame()); af = dfs.get("S4_aircft", pd.DataFrame())
    pr, xst = cross_stream_duplicates(ac, af, cross_th); stats["cross_stream"] = xst
    m = merge_streams(ac, af, pr)
    # the proxy compares arms on ONE fixed sample: the merged set after cross-stream de-duplication (same rows for base/meta/wind/full)
    sc = _scales(); um, us = sc["u_component_of_wind@500hPa"]; vm, vs = sc["v_component_of_wind@500hPa"]; tm, ts = sc["temperature@500hPa"]
    e = _era5(t); b = _bg(t); latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    la = m.lat.to_numpy(float); lo = m.lon.to_numpy(float) % 360.0
    li = np.abs(m.p_hpa.to_numpy()[:, None] - PRESS[None, :]).argmin(1)
    def samp(store, var_s, var_l):
        out = np.full(len(la), np.nan)
        surf = li < 0
        if surf.any():
            out[surf] = _sample(store[var_s], latg, lon_, la[surf], lo[surf])
        for k in np.unique(li[~surf]):
            mm = li == k
            out[mm] = _sample(store[var_l][k], latg, lon_, la[mm], lo[mm])
        return out
    T = samp(e, "2m_temperature", "temperature"); Tb = samp(b, "2m_temperature", "temperature")
    ue = samp(e, "10m_u_component_of_wind", "u_component_of_wind"); ve = samp(e, "10m_v_component_of_wind", "v_component_of_wind")
    ub = samp(b, "10m_u_component_of_wind", "u_component_of_wind"); vb = samp(b, "10m_v_component_of_wind", "v_component_of_wind")
    age = ((t - m.obs_time).dt.total_seconds() / 3600).to_numpy()
    rec = pd.DataFrame({"lat": la, "lon": lo, "cycle": t, "stream": m.stream.to_numpy(), "p_source": m.p_source.to_numpy(), "level_index": li, "age_h": age})
    rec["y_T"] = T - Tb; rec["y_u"] = ue - ub; rec["y_v"] = ve - vb
    rec["bg_T_n"] = (Tb - tm) / ts; rec["bg_u_n"] = (ub - um) / us; rec["bg_v_n"] = (vb - vm) / vs
    U = m.u.to_numpy(float); V = m.v.to_numpy(float); Tk = m.t_k.to_numpy(float)
    rec["real_T_n"] = np.where(np.isfinite(Tk), (Tk - tm) / ts, 0.0); rec["real_u_n"] = np.where(np.isfinite(U), (U - um) / us, 0.0); rec["real_v_n"] = np.where(np.isfinite(V), (V - vm) / vs, 0.0)
    rec["real_innov_T_n"] = np.where(np.isfinite(Tk), (Tk - Tb) / ts, 0.0); rec["real_innov_u_n"] = np.where(np.isfinite(U), (U - ub) / us, 0.0); rec["real_innov_v_n"] = np.where(np.isfinite(V), (V - vb) / vs, 0.0)
    num = lambda c: pd.to_numeric(col(m, c), errors="coerce").fillna(0).to_numpy(float)
    rec["meta_age_h"] = age; rec["meta_band_ge850"] = (m.p_hpa >= 850).astype(float).to_numpy(); rec["meta_band_500_850"] = ((m.p_hpa >= 500) & (m.p_hpa < 850)).astype(float).to_numpy()
    rec["meta_band_lt500"] = (m.p_hpa < 500).astype(float).to_numpy(); rec["meta_cruise"] = m.cruise.astype(float).to_numpy()
    rec["meta_pof"] = num("pof"); rec["meta_dpof"] = num("dpof"); rec["meta_rsrd"] = num("rsrd"); rec["meta_qmat"] = num("qmat"); rec["meta_qmwn"] = num("qmwn")
    rec["meta_has_T"] = np.isfinite(Tk).astype(float); rec["meta_has_wind"] = (np.isfinite(U) & np.isfinite(V)).astype(float)
    rec["meta_p_direct"] = (m.p_source == "prlc_direct").astype(float).to_numpy(); rec["meta_stream_aircft"] = (m.stream == "aircft").astype(float).to_numpy()
    for k, v in _time_features(t, la, lo).items():
        rec[k] = v
    for k, v in _h6_features(t, la, lo, sc).items():
        rec[k] = v
    rec["source"] = "S4_merged" if len(streams) == 2 else streams[0]
    rec.attrs["targets"] = ["T", "u", "v"]
    return rec, stats


# ---------------------------------------------------------------------------------------------- 250 hPa grid proxy
def grid250_records(valid, streams=("S4_aircar", "S4_aircft"), radius_km=150.0, band=(200.0, 300.0)) -> pd.DataFrame | None:
    """Per 1.5° cell: target = ERA5 − AIFS of u/v at 250 hPa; features = background + time/location + H6 near + aircraft aggregate
    within ``radius_km`` in the 200–300 hPa band (meta: count/age; wind/full: mean innovation).  'covered' = ≥1 aircraft report."""
    t = pd.Timestamp(valid); parts = []
    for s in streams:
        df = load_stream(s, [t])
        if df is not None:
            q, _ = qc(df, t); parts.append(q)
    if not parts:
        return None
    m = pd.concat(parts, ignore_index=True)
    m = m.loc[(m.p_hpa >= band[0]) & (m.p_hpa <= band[1]) & np.isfinite(m.u) & np.isfinite(m.v)]
    e = _era5(t); b = _bg(t); k = int(np.argmin(np.abs(PRESS - 250)))
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    gla, glo = np.meshgrid(latg, lon_, indexing="ij")
    rec = pd.DataFrame({"lat": gla.ravel(), "lon": glo.ravel(), "cycle": t})
    rec["y_u250"] = (e["u_component_of_wind"][k] - b["u_component_of_wind"][k]).ravel(); rec["y_v250"] = (e["v_component_of_wind"][k] - b["v_component_of_wind"][k]).ravel()
    sc = _scales(); um, us = sc["u_component_of_wind@500hPa"]; vm, vs = sc["v_component_of_wind@500hPa"]; tm, ts = sc["temperature@500hPa"]
    rec["bg_u250_n"] = ((b["u_component_of_wind"][k] - um) / us).ravel(); rec["bg_v250_n"] = ((b["v_component_of_wind"][k] - vm) / vs).ravel()
    for kk, v in _time_features(t, rec.lat.to_numpy(), rec.lon.to_numpy()).items():
        rec[kk] = v
    from scipy.spatial import cKDTree
    h6 = h6_locations(t)
    if h6 is not None:
        counts = cKDTree(_xyz(h6[0], h6[1])).query_ball_point(_xyz(rec.lat.to_numpy(), rec.lon.to_numpy()), r=2 * np.sin(300.0 / 6371.0 / 2), return_length=True)
        rec["h6_n_within_300km"] = counts.astype(float)
    if len(m):
        tree = cKDTree(_xyz(m.lat.to_numpy(), m.lon.to_numpy()))
        idx = tree.query_ball_point(_xyz(rec.lat.to_numpy(), rec.lon.to_numpy()), r=2 * np.sin(radius_km / 6371.0 / 2))
        mu = m.u.to_numpy(); mv = m.v.to_numpy(); mt = m.t_k.to_numpy(); age = ((t - m.obs_time).dt.total_seconds() / 3600).to_numpy()
        # innovation of each report against the background at its own level (bilinear)
        ub = np.full(len(m), np.nan); vb = np.full(len(m), np.nan); tb = np.full(len(m), np.nan)
        for kk in np.unique(np.abs(m.p_hpa.to_numpy()[:, None] - PRESS[None, :]).argmin(1)):
            mm = np.abs(m.p_hpa.to_numpy()[:, None] - PRESS[None, :]).argmin(1) == kk
            ub[mm] = _sample(b["u_component_of_wind"][kk], latg, lon_, m.lat.to_numpy()[mm], m.lon.to_numpy()[mm] % 360); vb[mm] = _sample(b["v_component_of_wind"][kk], latg, lon_, m.lat.to_numpy()[mm], m.lon.to_numpy()[mm] % 360)
            tb[mm] = _sample(b["temperature"][kk], latg, lon_, m.lat.to_numpy()[mm], m.lon.to_numpy()[mm] % 360)
        iu = (mu - ub) / us; iv = (mv - vb) / vs; it = (mt - tb) / ts
        n = np.array([len(ix) for ix in idx], dtype=float)
        rec["ac_n"] = n; rec["ac_covered"] = (n >= 1).astype(float)
        rec["ac_age_p50_h"] = [float(np.median(age[ix])) if len(ix) else 0.0 for ix in idx]
        rec["ac_innov_u"] = [float(np.nanmean(iu[ix])) if len(ix) else 0.0 for ix in idx]; rec["ac_innov_v"] = [float(np.nanmean(iv[ix])) if len(ix) else 0.0 for ix in idx]
        rec["ac_innov_T"] = [float(np.nanmean(it[ix])) if len(ix) else 0.0 for ix in idx]
        rec["ac_u_mean_n"] = [float(np.nanmean((mu[ix] - um) / us)) if len(ix) else 0.0 for ix in idx]; rec["ac_v_mean_n"] = [float(np.nanmean((mv[ix] - vm) / vs)) if len(ix) else 0.0 for ix in idx]
    else:
        for c in ("ac_n", "ac_covered", "ac_age_p50_h", "ac_innov_u", "ac_innov_v", "ac_innov_T", "ac_u_mean_n", "ac_v_mean_n"):
            rec[c] = 0.0
    return rec


# ---------------------------------------------------------------------------------------------- fitting
def fit_arms(tabs: list[pd.DataFrame], targets: list[str], arms: dict, fit_years=FIT_YEARS, val_year=VAL_YEAR, boot: int = 5000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = pd.concat(tabs, ignore_index=True)
    rows = []; per_date = []
    rng = np.random.default_rng(seed)
    for tgt in targets:
        fit = df.loc[df.cycle.dt.year.isin(fit_years) & df[tgt].notna()]; val = df.loc[(df.cycle.dt.year == val_year) & df[tgt].notna()]
        base_rmse = float(np.sqrt((val[tgt] ** 2).mean()))
        preds = {}
        for arm, cols in arms.items():
            cols = [c for c in cols if c in fit.columns]
            mod = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, random_state=0)
            mod.fit(fit[cols].to_numpy(float), fit[tgt].to_numpy(float)); preds[arm] = mod.predict(val[cols].to_numpy(float))
        res = {"target": tgt, "n_fit": int(len(fit)), "n_val": int(len(val)), "n_val_dates": int(val.cycle.nunique()), "val_seasons": int(val.cycle.dt.month.map(lambda m: SEASON[m]).nunique()),
               "base_target_rmse_val": base_rmse, "base_rmse_val": float(np.sqrt(((val[tgt].to_numpy(float) - preds["base"]) ** 2).mean()))}
        y = val[tgt].to_numpy(float); dates = val.cycle.dt.strftime("%m-%d").to_numpy()
        for arm in arms:
            res[f"{arm}_rmse_val"] = float(np.sqrt(((y - preds[arm]) ** 2).mean()))
        for arm in arms:
            if arm == "base":
                continue
            res[f"{arm}_gain_vs_base_pct"] = 100 * (1 - res[f"{arm}_rmse_val"] / res["base_rmse_val"])
            if arm != "meta":
                res[f"{arm}_gain_vs_meta_pct"] = 100 * (1 - res[f"{arm}_rmse_val"] / res["meta_rmse_val"])
            # per-date pooled SSE → direction by date, season, UTC hour, coverage, density
            se_b = (y - preds["base"]) ** 2; se_m = (y - preds["meta"]) ** 2; se_a = (y - preds[arm]) ** 2
            d = pd.DataFrame({"date": dates, "season": [SEASON[m] for m in val.cycle.dt.month], "hour": val.cycle.dt.hour.to_numpy(), "se_b": se_b, "se_m": se_m, "se_a": se_a, "stream": val.get("stream", pd.Series(["-"] * len(val))).to_numpy(),
                              "covered": val.get("ac_covered", pd.Series([1.0] * len(val))).to_numpy(), "density": val.get("ac_n", pd.Series([np.nan] * len(val))).fillna(0).to_numpy()})
            dd = d.groupby("date").agg(se_b=("se_b", "sum"), se_m=("se_m", "sum"), se_a=("se_a", "sum"), n=("se_a", "size"), season=("season", "first"), hour=("hour", "first"))
            gain_date = 1 - np.sqrt(dd.se_a / dd.se_b); gain_date_meta = 1 - np.sqrt(dd.se_a / dd.se_m)
            res[f"{arm}_dates_improved_vs_base"] = int((gain_date > 0).sum()); res[f"{arm}_dates_improved_vs_meta"] = int((gain_date_meta > 0).sum())
            for key, grp in (("season", dd.season), ("hour", dd.hour)):
                agg = dd.groupby(grp).agg(se_b=("se_b", "sum"), se_a=("se_a", "sum"), se_m=("se_m", "sum"))
                g_base = 1 - np.sqrt(agg.se_a / agg.se_b); g_meta = 1 - np.sqrt(agg.se_a / agg.se_m)
                res[f"{arm}_gain_by_{key}_vs_base_pct"] = {str(k): round(100 * v, 3) for k, v in g_base.items()}
                res[f"{arm}_gain_by_{key}_vs_meta_pct"] = {str(k): round(100 * v, 3) for k, v in g_meta.items()}
            # density / coverage strata (terciles of ac_n if present)
            if "ac_n" in val:
                qn = pd.qcut(val.ac_n.rank(method="first"), 3, labels=["low", "mid", "high"]) if val.ac_n.nunique() > 3 else pd.Series(["all"] * len(val), index=val.index)
                agg = d.assign(qn=qn.to_numpy()).groupby("qn").agg(se_b=("se_b", "sum"), se_a=("se_a", "sum"), se_m=("se_m", "sum"))
                res[f"{arm}_gain_by_density_vs_meta_pct"] = {str(k): round(100 * v, 3) for k, v in (1 - np.sqrt(agg.se_a / agg.se_m)).items()}
                agg = d.groupby("covered").agg(se_b=("se_b", "sum"), se_a=("se_a", "sum"), se_m=("se_m", "sum"))
                res[f"{arm}_gain_by_covered_vs_meta_pct"] = {str(k): round(100 * v, 3) for k, v in (1 - np.sqrt(agg.se_a / agg.se_m)).items()}
            if "stream" in val and val.stream.nunique() > 1:
                agg = d.groupby("stream").agg(se_b=("se_b", "sum"), se_a=("se_a", "sum"), se_m=("se_m", "sum"))
                res[f"{arm}_gain_by_stream_vs_meta_pct"] = {str(k): round(100 * v, 3) for k, v in (1 - np.sqrt(agg.se_a / agg.se_m)).items()}
            # paired bootstrap over independent dates (SSE pooled per date)
            arr_b = dd.se_b.to_numpy(); arr_a = dd.se_a.to_numpy(); arr_m = dd.se_m.to_numpy(); nd = len(arr_b)
            idx = rng.integers(0, nd, size=(boot, nd))
            gb = 100 * (1 - np.sqrt(arr_a[idx].sum(1) / arr_b[idx].sum(1))); gm = 100 * (1 - np.sqrt(arr_a[idx].sum(1) / arr_m[idx].sum(1)))
            res[f"{arm}_gain_vs_base_pct_ci95"] = [round(float(np.percentile(gb, 2.5)), 3), round(float(np.percentile(gb, 97.5)), 3)]
            res[f"{arm}_gain_vs_meta_pct_ci95"] = [round(float(np.percentile(gm, 2.5)), 3), round(float(np.percentile(gm, 97.5)), 3)]
            res[f"{arm}_boot_dates"] = nd
            for dt_, gbv, gmv in zip(dd.index, gain_date, gain_date_meta):
                per_date.append({"target": tgt, "arm": arm, "date": dt_, "season": dd.season[dt_], "hour": int(dd.hour[dt_]), "n": int(dd.n[dt_]), "gain_vs_base_pct": 100 * gbv, "gain_vs_meta_pct": 100 * gmv})
        rows.append(res)
    return pd.DataFrame(rows), pd.DataFrame(per_date)


ARMS_OBS = {"base": ["bg_T_n", "bg_u_n", "bg_v_n", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy", "sin_lst", "cos_lst", "sin_hod", "cos_hod", "h6_available", "h6_n_within_300km",
                     "h6_T2M_dist_km", "h6_T2M_value", "h6_T2M_mask", "h6_Td2M_dist_km", "h6_Td2M_value", "h6_Td2M_mask", "h6_u10_dist_km", "h6_u10_value", "h6_u10_mask", "h6_v10_dist_km", "h6_v10_value", "h6_v10_mask", "h6_MSLP_dist_km", "h6_MSLP_value", "h6_MSLP_mask"]}
ARMS_OBS["meta"] = ARMS_OBS["base"] + ["meta_age_h", "meta_band_ge850", "meta_band_500_850", "meta_band_lt500", "meta_cruise", "meta_pof", "meta_dpof", "meta_rsrd", "meta_qmat", "meta_qmwn", "meta_has_T", "meta_has_wind", "meta_p_direct", "meta_stream_aircft"]
ARMS_OBS["wind"] = ARMS_OBS["meta"] + ["real_u_n", "real_v_n", "real_innov_u_n", "real_innov_v_n"]
ARMS_OBS["full"] = ARMS_OBS["wind"] + ["real_T_n", "real_innov_T_n"]

ARMS_GRID = {"base": ["bg_u250_n", "bg_v250_n", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy", "sin_lst", "cos_lst", "sin_hod", "cos_hod", "h6_n_within_300km"],
             "meta": None, "wind": None, "full": None}
ARMS_GRID["meta"] = ARMS_GRID["base"] + ["ac_n", "ac_covered", "ac_age_p50_h"]
ARMS_GRID["wind"] = ARMS_GRID["meta"] + ["ac_innov_u", "ac_innov_v", "ac_u_mean_n", "ac_v_mean_n"]
ARMS_GRID["full"] = ARMS_GRID["wind"] + ["ac_innov_T"]


def build_tables(cycles, grid: bool = False, streams=("S4_aircar", "S4_aircft"), **kw) -> tuple[list[pd.DataFrame], dict]:
    tabs = []; stats = {}
    for c in cycles:
        c = pd.Timestamp(c)
        try:
            if grid:
                r = grid250_records(c, streams=streams, **kw)
            else:
                r, st = _aircraft_records(c, streams=streams, **kw); stats[str(c)] = st
        except Exception as e:  # noqa: BLE001
            print("skip", c, type(e).__name__, str(e)[:80]); continue
        if r is not None and len(r):
            tabs.append(r)
    return tabs, stats


# ---------------------------------------------------------------------------------------------- thinning
def thin(m: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "full":
        return m
    if mode == "track_10min":   # ≤1 report per platform per 10 min per 50 hPa band (earliest receipt)
        k = m.assign(b10=m.obs_time.dt.floor("10min"), pband=(m.p_hpa // 50).astype(int))
        return k.sort_values("received").drop_duplicates(subset=["platform_id", "b10", "pband"], keep="first")
    if mode == "cell_1deg":     # stratified spatial bucketing: one report per 1° cell per 10 min per 50 hPa band
        k = m.assign(b10=m.obs_time.dt.floor("10min"), pband=(m.p_hpa // 50).astype(int), ilat=np.floor((m.lat + 90)), ilon=np.floor(m.lon % 360))
        return k.sort_values("received").drop_duplicates(subset=["ilat", "ilon", "b10", "pband"], keep="first")
    raise ValueError(mode)


def thinning_profile(cycles, modes=("full", "track_10min", "cell_1deg")) -> pd.DataFrame:
    rows = []
    for c in cycles:
        t = pd.Timestamp(c); parts = []
        for s in ("S4_aircar", "S4_aircft"):
            df = load_stream(s, [t])
            if df is not None:
                q, _ = qc(df, t); parts.append(q)
        if not parts:
            continue
        ac = parts[0]; af = parts[1] if len(parts) > 1 else pd.DataFrame()
        pr, _ = cross_stream_duplicates(ac, af); m = merge_streams(ac, af, pr)
        h6 = h6_locations(t); covh = coverage_masks(*h6) if h6 else None
        w = np.repeat(np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None], 240, 1); w = w / w.sum()
        t0 = time.time(); _ = thin(m, "full"); t_full = time.time() - t0
        for mode in modes:
            t0 = time.time(); th = thin(m, mode); secs = time.time() - t0
            th = th.loc[np.isfinite(th.u) & np.isfinite(th.v)]
            cov = coverage_masks(th.lat.to_numpy(), th.lon.to_numpy())
            # effective neighbours: median/p95 count of thinned reports within 1000 km of a 1.5° cell that has any
            from scipy.spatial import cKDTree
            latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5; gla, glo = np.meshgrid(latg, lon_, indexing="ij")
            counts = cKDTree(_xyz(th.lat.to_numpy(), th.lon.to_numpy())).query_ball_point(_xyz(gla.ravel(), glo.ravel()), r=2 * np.sin(1000.0 / 6371.0 / 2), return_length=True)
            rows.append({"cycle": t, "mode": mode, "n": int(len(th)), "retention": round(len(th) / max(1, len(m)), 4), "n_platforms": int(th.platform_id.nunique()),
                         "neighbours_1000km_p50_all_cells": int(np.median(counts)), "neighbours_1000km_p95": int(np.percentile(counts, 95)),
                         "frac_cells_truncated_cap12": float((counts > 12).mean()), "frac_cells_any": float((counts > 0).mean()),
                         "area_100km": cov[100.0]["fraction_area"], "area_300km": cov[300.0]["fraction_area"],
                         "new_area_300km_vs_H6": float(((cov[300.0]["mask"] & ~covh[300.0]["mask"]) * w).sum()) if covh else None,
                         "thin_cpu_seconds": round(secs, 3), "full_set_cpu_seconds": round(t_full, 3),
                         "compact_64B_GiB_5y": round(len(th) * 64 * 7304 / 2 ** 30, 2)})
    return pd.DataFrame(rows)
