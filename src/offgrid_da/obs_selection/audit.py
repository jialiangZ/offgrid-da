"""Per-source availability / leakage audit from the decoded samples (plan §A.2–A.5, §A1.2).

For every decoded cycle file and source:
  funnel      raw subsets → obs_time in (t−6h, t] (observations after t are counted and EXCLUDED) → verifiable receipt ≤ t+30 min
              → QC-valid scalars (T, u/v, humidity) → de-duplicated reports (platform, time, position)
  platforms   independent platforms (aircraft: flight id / tail number; ASCAT/AMV: satellite × generating centre)
  latency     received − obs_time percentiles; age = t − obs_time
  coverage    cos-lat area fraction of the 1.5° grid within 100/300/1000 km of ≥1 qualifying input, the same for the H6 tokens of the
              same cycle (``metar_cache``), and the NEW area within R of the source but not within R of any H6 token
  overlap     fraction of source reports within 50/100/300 km of an H6 token (redundancy proxy; "same report" does not exist across
              different platforms)
Streams without a receipt time (ascatw) are reported with ``receipt_available=False`` → strict group empty, retrospective group only,
unless a file-cycle bound is declared (``bound="file_cycle"``: all obs in file t are assumed available for the NEXT analysis cycle).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head
from offgrid_da.obs_time.common import LATENCY_MIN

WINDOW_H = 6
GRID_LAT = np.linspace(90, -90, 121); GRID_LON = np.arange(240) * 1.5
METAR_CACHE = OUT.parent / "obs_time_pilot/metar_cache"
H6_CACHE_DIR = next((p for p in METAR_CACHE.glob("befdbf86*") if p.is_dir()), None)


def col(df: pd.DataFrame, name: str) -> pd.Series:
    """Column or an all-NaN float series when the stream never carried the descriptor."""
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index, dtype=float)


def _xyz(lat, lon):
    la = np.deg2rad(np.asarray(lat, float)); lo = np.deg2rad(np.asarray(lon, float))
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)


def _dist_km(tree, lat, lon):
    from scipy.spatial import cKDTree
    chord, _ = tree.query(_xyz(lat, lon))
    return 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))


def coverage_masks(lat, lon, radii=(100.0, 300.0, 1000.0), latg=GRID_LAT, long=GRID_LON) -> dict:
    """{radius_km: bool mask [121, 240]} of grid cells within radius of any (lat, lon); cos-lat area fraction in ``fraction_area``."""
    from scipy.spatial import cKDTree
    if len(lat) == 0:
        return {r: {"mask": np.zeros((len(latg), len(long)), bool), "fraction_area": 0.0, "fraction_cells": 0.0} for r in radii}
    tree = cKDTree(_xyz(lat, lon))
    gla, glo = np.meshgrid(latg, long, indexing="ij")
    dist = _dist_km(tree, gla.ravel(), glo.ravel()).reshape(gla.shape)
    w = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(long), 1); w = w / w.sum()
    out = {}
    for r in radii:
        m = dist <= r
        out[r] = {"mask": m, "fraction_area": float((m * w).sum()), "fraction_cells": float(m.mean())}
    return out


def new_coverage(cov_src: dict, cov_h6: dict) -> dict:
    """Area within R of the source but beyond R of every H6 token (plan §A.4 "相对 H6 新覆盖的面积")."""
    w = np.repeat(np.cos(np.deg2rad(GRID_LAT))[:, None], 240, 1); w = w / w.sum()
    return {r: {"fraction_area": float(((cov_src[r]["mask"] & ~cov_h6[r]["mask"]) * w).sum()), "fraction_of_source_area": float(((cov_src[r]["mask"] & ~cov_h6[r]["mask"]).sum()) / max(1, cov_src[r]["mask"].sum()))} for r in cov_src}


def h6_locations(valid) -> tuple[np.ndarray, np.ndarray] | None:
    import torch
    p = H6_CACHE_DIR / f"{pd.Timestamp(valid).strftime('%Y%m%dT%H')}.pt"
    if not p.exists():
        return None
    c = torch.load(p, weights_only=False)
    locs = c["L6"]["obs_locations"].numpy()
    ok = np.isfinite(locs).all(1) & c["L6"]["observation_mask"].numpy()
    return locs[ok, 0], locs[ok, 1] % 360.0


def select_strict(df: pd.DataFrame, t, window_h: int = WINDOW_H, latency_min: int = LATENCY_MIN, require_receipt: bool = True,
                  last_image: bool = False) -> pd.DataFrame:
    """Input switch shared by the audits and the regression tests (plan §A.2 / §B):
    keep obs_time in (t − window_h, t] (reports AFTER t are dropped, never used) and, when ``require_receipt``, a verifiable receipt
    ≤ t + latency; with ``last_image`` the AMV end-of-scan (last image) must also be ≤ t.  Rows without a usable time are dropped.
    ``require_receipt=False`` gives the RETROSPECTIVE in-window group (never mixed into the strict group)."""
    t = pd.Timestamp(t)
    g = df.loc[df.obs_time.notna() & df.lat.notna()].copy()
    age = (t - g.obs_time).dt.total_seconds() / 3600.0
    keep = (age >= 0) & (age <= window_h)
    g = g.loc[keep]
    if require_receipt:
        ok = g.received.notna() & (g.received <= t + pd.Timedelta(minutes=latency_min)) if "received" in g.columns else pd.Series(False, index=g.index)
        g = g.loc[ok]
    if last_image:
        ok = g.last_image_time.notna() & (g.last_image_time <= t) if "last_image_time" in g.columns else pd.Series(False, index=g.index)
        g = g.loc[ok]
    return g


def cycle_of_file(name: str):
    m = re.search(r"(\d{8})\.t(\d{2})z", name)
    return pd.Timestamp(m.group(1)[:4] + "-" + m.group(1)[4:6] + "-" + m.group(1)[6:] + f" {m.group(2)}:00")


# ---------------------------------------------------------------------------------------------- aircraft
def audit_aircraft(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    rows = []; fields = {}
    for f, g in df.groupby("file", sort=True):
        t = cycle_of_file(f); g = g.loc[g.obs_time.notna() & g.lat.notna()].copy()
        age = (t - g.obs_time).dt.total_seconds() / 3600
        inwin = (age >= 0) & (age <= WINDOW_H)
        future = age < 0
        gw = g.loc[inwin]
        has_recv = gw.received.notna()
        strict = select_strict(g, t)
        # de-dup: same aircraft (acid or rpid), same minute, same position → one report
        key = strict.assign(minute=strict.obs_time.dt.floor("min"), lat3=strict.lat.round(3), lon3=strict.lon.round(3))
        dup_key = key.assign(pid=key.platform_id.fillna("?")).duplicated(subset=["pid", "minute", "lat3", "lon3"], keep="first")
        dedup = strict.loc[~dup_key.to_numpy()]
        # QC-valid scalars: SDMEDIT marks 0/1/2 pass, >=3 or missing-value codes fail; keep it simple and report both raw and QC-pass
        qc = lambda c, q: (c.notna()) & (~q.isin([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]) | q.isna())
        nT = int(qc(dedup.t_k, col(dedup, "qmat")).sum()); nW = int(qc(col(dedup, "wspd"), col(dedup, "qmwn")).sum()); nUV = int(col(dedup, "u_ms").notna().sum()); nH = int((col(dedup, "mixr").notna() | col(dedup, "rehu").notna() | col(dedup, "td_k").notna()).sum())
        lat = (dedup.received - dedup.obs_time).dt.total_seconds() / 60
        h6 = h6_locations(t)
        cov = coverage_masks(dedup.lat.to_numpy(), dedup.lon.to_numpy())
        ov = {}
        if h6 is not None:
            from scipy.spatial import cKDTree
            tree = cKDTree(_xyz(h6[0], h6[1]))
            d = _dist_km(tree, dedup.lat.to_numpy(), dedup.lon.to_numpy())
            ov = {f"within_{r}km_of_H6": float((d <= r).mean()) if len(d) else None for r in (50, 100, 300)}
            covh = coverage_masks(*h6)
            newc = new_coverage(cov, covh)
        else:
            newc = {r: {"fraction_area": None, "fraction_of_source_area": None} for r in cov}
        height = col(dedup, "flvl_m").fillna(col(dedup, "height_m")).fillna(col(dedup, "ialt_m")).fillna(col(dedup, "psal_m"))
        cruise = height.fillna(0) >= 3000
        rows.append({"source": source, "file": f, "cycle": t, "hour": int(t.hour), "n_raw": int(len(g)), "n_future_after_t": int(future.sum()),
                     "n_in_window_6h": int(inwin.sum()), "n_receipt_missing": int((~has_recv).sum()), "n_strict_receipt_le_t30": int(len(strict)),
                     "n_duplicated_dropped": int(dup_key.sum()), "n_effective": int(len(dedup)), "n_valid_T": nT, "n_valid_wind": nW, "n_valid_uv_components": nUV, "n_valid_humidity": nH,
                     "n_platforms_flight_or_tail": int(dedup.platform_id.nunique()), "n_platforms_flight_id": int(dedup.acid.nunique()), "n_platforms_tail": int(dedup.acrn.nunique()),
                     "n_cruise_ge3000m": int(cruise.sum()), "n_ascent_descent_lt3000m": int((~cruise).sum()),
                     "latency_min_p50": float(lat.quantile(.5)) if len(lat) else None, "latency_min_p95": float(lat.quantile(.95)) if len(lat) else None,
                     "latency_min_max": float(lat.max()) if len(lat) else None, "age_h_p50": float((t - dedup.obs_time).dt.total_seconds().median() / 3600) if len(dedup) else None,
                     "frac_rsrd_restricted": float((dedup.rsrd == 128).mean()) if len(dedup) else None, "exprsrd_h_values": "|".join(str(x) for x in sorted(dedup.exprsrd_h.dropna().unique())),
                     **{f"area_{int(r)}km": cov[r]["fraction_area"] for r in cov}, **{f"new_area_{int(r)}km_vs_H6": newc[r]["fraction_area"] for r in cov}, **ov,
                     "n_H6_tokens": int(len(h6[0])) if h6 is not None else None})
        if not fields:
            fields = {"columns": list(df.columns), "nonnull_fraction": {c: float(g[c].notna().mean()) for c in df.columns}}
    return pd.DataFrame(rows), fields


# ---------------------------------------------------------------------------------------------- ASCAT
def audit_ascat(df: pd.DataFrame, source: str, receipt_bound: str = "none") -> tuple[pd.DataFrame, dict]:
    """ascatw carries no receipt time: ``strict_receipt_le_t30`` is 0 by construction; the in-window group is RETROSPECTIVE.
    ``file_cycle`` bound: observations in file t are provably available only for the NEXT analysis cycle (age 6–12 h at t+6 h), so
    they never enter a strict 6 h window; the ``next_cycle_*`` columns report that 12 h-window variant."""
    rows = []; fields = {}
    files = sorted(df.file.unique())
    prev = {}
    for f in files:
        g_all = df.loc[df.file == f]
        g = g_all.loc[g_all.obs_time.notna() & g_all.lat.notna()].copy()
        t = cycle_of_file(f)
        age = (t - g.obs_time).dt.total_seconds() / 3600
        inwin = (age >= 0) & (age <= WINDOW_H); future = age < 0
        gw = g.loc[inwin].copy()
        has_recv = gw.received.notna() if "received" in gw else pd.Series(False, index=gw.index)
        strict_receipt = gw.loc[has_recv & (gw.received <= t + pd.Timedelta(minutes=LATENCY_MIN))] if has_recv.any() else gw.iloc[0:0]
        # de-dup: same satellite, same minute, same position
        key = gw.assign(minute=gw.obs_time.dt.floor("min"), lat3=gw.lat.round(3), lon3=gw.lon.round(3))
        dup = key.duplicated(subset=["said", "minute", "lat3", "lon3"], keep="first")
        dedup = gw.loc[~dup.to_numpy()]
        valid = dedup.loc[(dedup.ws10 > 0) & (dedup.ws10 < 75)]
        h6 = h6_locations(t)
        cov = coverage_masks(valid.lat.to_numpy(), valid.lon.to_numpy())
        covh = coverage_masks(*h6) if h6 is not None else None
        newc = new_coverage(cov, covh) if covh else {r: {"fraction_area": None, "fraction_of_source_area": None} for r in cov}
        ov = {}
        if h6 is not None:
            from scipy.spatial import cKDTree
            d = _dist_km(cKDTree(_xyz(h6[0], h6[1])), valid.lat.to_numpy(), valid.lon.to_numpy())
            ov = {f"within_{r}km_of_H6": float((d <= r).mean()) if len(d) else None for r in (50, 100, 300)}
        # next-cycle variant: in-window obs of the PREVIOUS file (6 h earlier) are 6-12 h old at t -> 12 h window only
        nc = {}
        pf = prev.get(t - pd.Timedelta(hours=6))
        if pf is not None:
            pv = pf.loc[(pf.ws10 > 0) & (pf.ws10 < 75)]
            covp = coverage_masks(pv.lat.to_numpy(), pv.lon.to_numpy())
            nc = {"next_cycle_12h_n_effective": int(len(pv)), "next_cycle_12h_area_300km": covp[300.0]["fraction_area"], "next_cycle_12h_area_1000km": covp[1000.0]["fraction_area"],
                  "next_cycle_12h_new_area_300km_vs_H6": new_coverage(covp, covh)[300.0]["fraction_area"] if covh else None,
                  "next_cycle_12h_new_area_1000km_vs_H6": new_coverage(covp, covh)[1000.0]["fraction_area"] if covh else None}
        prev[t] = dedup
        rows.append({"source": source, "file": f, "cycle": t, "hour": int(t.hour), "n_raw": int(len(g)), "n_future_after_t": int(future.sum()),
                     "n_in_window_6h_retrospective": int(inwin.sum()), "n_receipt_missing": int((~has_recv).sum()), "n_strict_receipt_le_t30": int(len(strict_receipt)),
                     "n_duplicated_dropped": int(dup.sum()), "n_effective_retrospective": int(len(dedup)), "n_valid_wind": int(len(valid)),
                     "n_platforms_satellite": int(dedup.said.nunique()), "satellites": "|".join(str(x) for x in sorted(dedup.said.dropna().unique())),
                     "age_h_p50": float((t - dedup.obs_time).dt.total_seconds().median() / 3600) if len(dedup) else None, "age_h_min_h": float((t - dedup.obs_time).dt.total_seconds().max() / 3600) if len(dedup) else None,
                     "age_h_max_h": float((t - dedup.obs_time).dt.total_seconds().min() / 3600) if len(dedup) else None,
                     "wvcq_top": "|".join(f"{k}:{v}" for k, v in dedup.wvcq.value_counts().head(4).items()), "lkcs_p50": float(dedup.lkcs.median()) if len(dedup) else None,
                     "ws10_mean": float(dedup.ws10.mean()) if len(dedup) else None, "bscd_p50": float(dedup.bscd.median()) if len(dedup) else None,
                     **{f"area_{int(r)}km": cov[r]["fraction_area"] for r in cov}, **{f"new_area_{int(r)}km_vs_H6": newc[r]["fraction_area"] for r in cov},
                     **{f"new_frac_{int(r)}km_vs_H6": newc[r]["fraction_of_source_area"] for r in cov}, **ov, **nc,
                     "n_H6_tokens": int(len(h6[0])) if h6 is not None else None})
        if not fields:
            fields = {"columns": list(df.columns), "nonnull_fraction": {c: float(g_all[c].notna().mean()) for c in df.columns}, "receipt_available": bool(g_all.received.notna().any()) if "received" in g_all else False}
    return pd.DataFrame(rows), fields


# ---------------------------------------------------------------------------------------------- AMV
def audit_satwnd(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame, dict]:
    rows = []; fields = {}
    for f, g in df.groupby("file", sort=True):
        t = cycle_of_file(f); g = g.loc[g.obs_time.notna() & g.lat.notna()].copy()
        age = (t - g.obs_time).dt.total_seconds() / 3600
        inwin = (age >= 0) & (age <= WINDOW_H); future = age < 0
        gw = g.loc[inwin]
        has_recv = gw.received.notna()
        strict_receipt = select_strict(g, t)
        last_img_ok = strict_receipt.last_image_time.notna() & (strict_receipt.last_image_time <= t)
        strict = select_strict(g, t, last_image=True)
        retro_img = strict_receipt.loc[~last_img_ok]   # receipt ok but last image not provable / after t
        key = strict.assign(minute=strict.obs_time.dt.floor("min"), lat3=strict.lat.round(2), lon3=strict.lon.round(2), p=strict.prlc_pa.round(0))
        dup = key.duplicated(subset=["said", "minute", "lat3", "lon3", "p"], keep="first")
        dedup = strict.loc[~dup.to_numpy()]
        # also drop duplicates across generating centres for the same satellite/position/time/pressure (the "merged" overlap): keep first
        key2 = dedup.assign(minute=dedup.obs_time.dt.floor("h"), lat2=dedup.lat.round(1), lon2=dedup.lon.round(1))
        dup2 = key2.duplicated(subset=["said", "minute", "lat2", "lon2", "p"], keep="first") if "p" in key2 else pd.Series(False, index=dedup.index)
        dedup2 = dedup.loc[~dup2.to_numpy()]
        ph = dedup2.prlc_pa / 100.0
        bands = {"ge850": int((ph >= 850).sum()), "500_850": int(((ph >= 500) & (ph < 850)).sum()), "lt500": int((ph < 500).sum())}
        near = {p: int(((ph - p).abs() <= 25).sum()) for p in (250, 500, 850)}
        h6 = h6_locations(t)
        cov = coverage_masks(dedup2.lat.to_numpy(), dedup2.lon.to_numpy())
        cov250 = coverage_masks(dedup2.lat.to_numpy()[(ph - 250).abs() <= 50], dedup2.lon.to_numpy()[(ph - 250).abs() <= 50]) if ((ph - 250).abs() <= 50).any() else None
        ov = {}
        if h6 is not None:
            from scipy.spatial import cKDTree
            d = _dist_km(cKDTree(_xyz(h6[0], h6[1])), dedup2.lat.to_numpy(), dedup2.lon.to_numpy())
            ov = {f"within_{r}km_of_H6": float((d <= r).mean()) if len(d) else None for r in (50, 100, 300)}
            newc = new_coverage(cov, coverage_masks(*h6))
        else:
            newc = {r: {"fraction_area": None, "fraction_of_source_area": None} for r in cov}
        lat = (dedup2.received - dedup2.obs_time).dt.total_seconds() / 60
        rows.append({"source": source, "file": f, "cycle": t, "hour": int(t.hour), "n_raw": int(len(g)), "n_future_after_t": int(future.sum()),
                     "n_in_window_6h": int(inwin.sum()), "n_receipt_missing": int((~has_recv).sum()), "n_strict_receipt_le_t30": int(len(strict_receipt)),
                     "n_last_image_after_t_or_missing": int(len(retro_img)), "n_strict_receipt_and_lastimage": int(len(strict)),
                     "n_duplicated_dropped": int(dup.sum() + dup2.sum()), "n_effective": int(len(dedup2)),
                     **{f"n_band_{k}": v for k, v in bands.items()}, **{f"n_near_{p}hPa_25": v for p, v in near.items()},
                     "n_platforms_satellite": int(dedup2.said.nunique()), "n_bulletin_origins": int(dedup2.borg.fillna("?").nunique()), "bulletin_origins": "|".join(f"{k}:{v}" for k, v in dedup2.borg.fillna("?").value_counts().head(8).items()),
                     "swcm_top": "|".join(f"{k}:{v}" for k, v in dedup2.swcm.value_counts().head(5).items()),
                     "sclf_top": "|".join(f"{k}:{v}" for k, v in dedup2.sclf.value_counts().head(4).items()),
                     "pccf_p50": float(dedup2.q_pccf.median()) if "q_pccf" in dedup2 else None,
                     "latency_min_p50": float(lat.quantile(.5)) if len(lat) else None, "latency_min_p95": float(lat.quantile(.95)) if len(lat) else None,
                     "age_h_p50": float((t - dedup2.obs_time).dt.total_seconds().median() / 3600) if len(dedup2) else None,
                     "lastimage_minus_obstime_min_p50": float((dedup2.last_image_time - dedup2.obs_time).dt.total_seconds().median() / 60) if len(dedup2) else None,
                     **{f"area_{int(r)}km": cov[r]["fraction_area"] for r in cov}, **{f"new_area_{int(r)}km_vs_H6": newc[r]["fraction_area"] for r in cov},
                     "area_300km_250hPa": cov250[300.0]["fraction_area"] if cov250 else None, **ov,
                     "n_H6_tokens": int(len(h6[0])) if h6 is not None else None})
        if not fields:
            fields = {"columns": list(df.columns), "nonnull_fraction": {c: float(g[c].notna().mean()) for c in df.columns}}
    return pd.DataFrame(rows), fields


# ---------------------------------------------------------------------------------------------- S3q (adpupa reuse)
def audit_s3q(decoded_dir: Path, tag: str = "adpupa48") -> tuple[pd.DataFrame, dict]:
    from offgrid_da.obs_time import radiosonde as rs
    rep, parts, lev = rs.read_decoded(Path(decoded_dir), tag=tag)
    lev = rs.levels_with_uv(lev)
    rep["file_cycle"] = rep.file.map(cycle_of_file)
    rows = []
    for f, g in rep.groupby("file", sort=True):
        t = cycle_of_file(f)
        sel = rs.select_profiles(g, parts.loc[parts.file == f], t, WINDOW_H, LATENCY_MIN)
        sel = sel.loc[sel.n_temp_parts.fillna(0) > 0]
        s = sel.loc[sel.strict]; r = sel.loc[sel.retrospective_only & sel.time_ok]
        lv = lev.loc[lev.profile_id.isin(s.profile_id)]
        def n_with(p0, p1, col):
            sub = lv.loc[(lv.p_hpa >= p0) & (lv.p_hpa < p1)] if p1 < 1100 else lv.loc[lv.p_hpa >= p0]
            return int(sub.loc[sub[col].notna(), "profile_id"].nunique())
        def n_at(p, col, tol=0.5):
            sub = lv.loc[(lv.p_hpa - p).abs() <= tol]
            return int(sub.loc[sub[col].notna(), "profile_id"].nunique())
        lvr = lev.loc[lev.profile_id.isin(r.profile_id)]
        def r_at(p, col, tol=0.5):
            sub = lvr.loc[(lvr.p_hpa - p).abs() <= tol]
            return int(sub.loc[sub[col].notna(), "profile_id"].nunique())
        h6 = h6_locations(t)
        cov = rs.grid_coverage(s.lat.to_numpy(), s.lon.to_numpy())
        rows.append({"source": "S3q_adpupa", "file": f, "cycle": t, "hour": int(t.hour), "n_profiles_temp_in_window": int(sel.time_ok.sum()), "n_strict": int(len(s)), "n_retrospective_only": int(len(r)),
                     "strict_with_Td_700": n_at(700, "td_k"), "strict_with_Td_850": n_at(850, "td_k"), "strict_with_Td_500": n_at(500, "td_k"), "strict_with_Td_250": n_at(250, "td_k"),
                     "strict_with_T_700": n_at(700, "t_k"), "strict_with_uv_700": n_at(700, "u_ms"),
                     "strict_with_Td_ge850": n_with(850, 1100, "td_k"), "strict_with_Td_500_850": n_with(500, 850, "td_k"), "strict_with_Td_lt500": n_with(0, 500, "td_k"),
                     "retro_with_Td_700": r_at(700, "td_k"), "retro_with_Td_850": r_at(850, "td_k"), "retro_with_Td_500": r_at(500, "td_k"),
                     "area_1000km_strict": cov["fraction_area"], "td_given_T_level_ratio_strict": float(lv.td_k.notna().sum() / max(1, lv.t_k.notna().sum())),
                     "td_gt_T_levels": int((lv.td_k > lv.t_k).sum()), "n_H6_tokens": int(len(h6[0])) if h6 is not None else None})
    fields = {"columns": list(lev.columns), "nonnull_fraction": {c: float(lev[c].notna().mean()) for c in lev.columns},
              "qmdd_values": {str(k): int(v) for k, v in lev.qmdd.value_counts(dropna=False).items()}, "td_k_gt_330K": int((lev.td_k > 330).sum())}
    return pd.DataFrame(rows), fields


# ---------------------------------------------------------------------------------------------- prepbufr (shared container)
PREPBUFR_TYPES = {120: "AIRCAR (ACARS, aircraft)", 121: "AIRCAR (ACARS, ascent/descent)", 122: "AIRCFT", 123: "AIRTEMP (AMDAR ascent/descent)", 124: "AIRCAR", 125: "AMDAR (aircraft)", 126: "AIREP (manual)", 127: "PIREP", 128: "AMDAR", 129: "AMDAR", 130: "AIRTEMP (AMDAR)", 131: "AIRTEMP", 132: "AIRTEMP", 133: "AIRTEMP", 134: "AIRTEMP (TAMDAR)", 135: "AIRTEMP", 150: "ASCAT (EOS)", 180: "ASCAT (Metop)", 181: "ASCAT", 182: "ASCAT", 183: "ASCAT", 220: "WIND PROFILER", 221: "WIND PROFILER", 222: "NEXRAD VAD wind", 223: "PROFILER", 224: "PROFILER", 228: "RASS temperature", 230: "SATWND GOES LW", 231: "SATWND GOES SW", 232: "SATWND GOES VIS", 233: "SATWND GOES IR", 234: "SATWND GOES WV", 235: "SATWND GOES VIS", 240: "SATWND MODIS LW", 241: "SATWND MODIS SW", 242: "SATWND MODIS WV", 243: "SATWND MODIS VIS", 245: "SATWND AVHRR IR", 246: "SATWND AVHRR WV", 247: "SATWND AVHRR VIS", 250: "SATWND AVHRR IR", 251: "SATWND AVHRR WV", 252: "SATWND AVHRR VIS", 253: "SATWND AVHRR IR", 254: "SATWND AVHRR WV", 255: "SATWND AVHRR VIS", 260: "SATWND GMS IR", 261: "SATWND GMS WV", 262: "SATWND GMS VIS", 263: "SATWND GMS IR", 264: "SATWND GMS WV", 265: "SATWND GMS VIS", 270: "SATWND METEOSAT IR", 271: "SATWND METEOSAT WV", 272: "SATWND METEOSAT VIS", 273: "SATWND METEOSAT IR", 274: "SATWND METEOSAT WV", 275: "SATWND METEOSAT VIS", 280: "Surface (ship/buoy, SFC)", 281: "Surface (ship/buoy, SFC)", 282: "Surface (ATLAS buoy)", 284: "Surface (coastal buoy)", 287: "Surface (ship/buoy, SFC)", 111: "RAOB (land)", 112: "RAOB (land)", 132: "AIRTEMP"}


def audit_prepbufr(rep: pd.DataFrame, lev: pd.DataFrame, source: str = "prepbufr") -> tuple[pd.DataFrame, dict]:
    """Per TYP: reports, receipt (RCT hours rel. cycle) percentiles, DHR window, levels, and which observation fields are populated."""
    rows = []
    if not len(rep):
        return pd.DataFrame(rows), {}
    rep = rep.copy()
    rep["cycle"] = rep.file.map(cycle_of_file)
    for (f, typ), g in rep.groupby(["file", "TYP"], sort=True):
        t = g.cycle.iloc[0]
        rct = pd.to_numeric(g.RCT, errors="coerce"); dhr = pd.to_numeric(g.DHR, errors="coerce")
        lv = lev.loc[lev.report.isin(g.report)] if len(lev) else pd.DataFrame()
        def lvn(col):
            return int(pd.to_numeric(lv[col], errors="coerce").notna().sum()) if col in lv else 0
        # receipt (cycle + RCT h) ≤ t + 30 min and DHR (obs = cycle − DHR) in [0, 6] h
        recv_ok = rct.notna() & (rct <= LATENCY_MIN / 60)
        inwin = dhr.between(0, WINDOW_H)
        strict = g.loc[recv_ok & inwin]
        lvs = lv.loc[lv.report.isin(strict.report)] if len(lv) else lv
        def svn(col):
            return int(pd.to_numeric(lvs[col], errors="coerce").notna().sum()) if col in lvs else 0
        hrdr = pd.to_numeric(lvs.HRDR, errors="coerce") if "HRDR" in lvs else pd.Series(dtype=float)
        rows.append({"source": source, "file": f, "cycle": t, "TYP": int(typ), "type_name": PREPBUFR_TYPES.get(int(typ), "?"), "n_reports": int(len(g)),
                     "n_in_window_6h": int(inwin.sum()), "n_receipt_le_t30": int(recv_ok.sum()), "n_strict": int(len(strict)),
                     "rct_h_p50": float(rct.quantile(.5)) if rct.notna().any() else None, "rct_h_p95": float(rct.quantile(.95)) if rct.notna().any() else None, "rct_missing": int(rct.isna().sum()),
                     "dhr_h_min": float(dhr.min()) if dhr.notna().any() else None, "dhr_h_max": float(dhr.max()) if dhr.notna().any() else None,
                     "n_levels_total": int(len(lv)), "n_levels_strict": int(len(lvs)),
                     **{f"strict_levels_{c}": svn(c) for c in ("TOB", "QOB", "QOB", "UOB", "VOB", "ZOB", "POB", "TDO", "XDR", "YDR", "HRDR", "TFC", "UFC", "VFC") if c in (lv.columns if len(lv) else [])},
                     "hrdr_available_frac": float(hrdr.notna().mean()) if len(hrdr) else None,
                     "rsrd_128_frac": float((pd.to_numeric(g.RSRD, errors="coerce") == 128).mean()) if "RSRD" in g else None,
                     "exprsrd_h_values": "|".join(str(x) for x in sorted(pd.to_numeric(g.EXPRSRD, errors="coerce").dropna().unique())) if "EXPRSRD" in g else "",
                     "n_sid": int(g.SID.nunique()) if "SID" in g else None})
    return pd.DataFrame(rows), {"report_fields": sorted(rep.columns.tolist()), "level_fields": sorted(lev.columns.tolist()) if len(lev) else []}


def summarize(per_cycle: pd.DataFrame, group_cols=("source",)) -> pd.DataFrame:
    num = per_cycle.select_dtypes("number")
    out = per_cycle[group_cols].drop_duplicates().set_index(group_cols)
    agg = num.groupby(per_cycle.source if "source" in group_cols else per_cycle.index).agg(["median", "mean"])
    return agg
