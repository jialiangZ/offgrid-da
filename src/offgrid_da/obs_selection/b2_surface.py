"""B2.2 S1 (buoys / ships, NNJA ``sfcshp``) and S2 (SYNOP land, NNJA ``adpsfc``) audit + proxy records.

Streams (NCEP-decoded BUFR, receipt per report): ``sfcshp`` (category 1) carries ships / fixed buoys / C-MAN / drifting buoys with
position (13.7k per cycle) plus NCEP-internal hourly buoy bulletins (IOB…) WITHOUT position (15k; need a station table → excluded);
``adpsfc`` (category 0) carries 46k METAR copies (ICAO, identical to the WB2 stream), 7.3k SYNOP land reports with WMO ID and
position, 2.4k positioned reports without ID, and 23k no-position rows (IS… bulletins; need a station table → excluded).
Classes: drifting buoy = BPID present; fixed buoy / C-MAN = bulletin KSAA3x / KSAB3x (NDBC); ship = call sign or SXUS2x bulletin.
Alias rule (plan §B2.2 S2): a SYNOP report is the same physical station as an H6 METAR station when within 0.02°, same obs hour
(±15 min) and T2M agrees within 0.15 K; the rest are NEW physical stations.  Held-out METAR twins (station_role == heldout) are
flagged so they can be excluded from model input.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head
from .audit import coverage_masks, select_strict, h6_locations, _xyz, _dist_km
from .b2 import B2_DIR, B2_DECODED
from offgrid_da.obs_time.radiosonde import wind_uv
from offgrid_da.obs_time.common import LATENCY_MIN
from offgrid_da.data.stations import station_role
from offgrid_da.data.metar_multivar import POLICY

DECODED = B2_DECODED
TAGS = {"S1_sfcshp": "sfcshp", "S2_adpsfc": "adpsfc"}


_CACHE: dict = {}


def _load(stream: str, valid):
    stems = {"S1_sfcshp": ("sfcshp_b2", "S1_sfcshp_d15"), "S2_adpsfc": ("adpsfc_b2", "S2_adpsfc_d15")}[stream]
    cands = sorted(p for stem in stems for p in DECODED.glob(f"{stem}_reports.parquet"))
    frames = []
    for p in cands:
        if p not in _CACHE:
            _CACHE[p] = pd.read_parquet(p)
        df = _CACHE[p]
        f = [x for x in df.file.unique() if pd.Timestamp(valid).strftime("%Y%m%d") in x and f"t{pd.Timestamp(valid).hour:02d}z" in x]
        if f:
            frames.append(df.loc[df.file == f[0]])
    return pd.concat(frames, ignore_index=True) if frames else None


S1_CLASSES = ("ndbc_fixed_buoy", "us_marine_fixed_station", "drifting_buoy", "ship", "masked_ship_or_platform", "other_marine")


def classify_s1(df: pd.DataFrame) -> pd.DataFrame:
    """Platform classes from the bulletin header (TTAAii) and identifiers, verified on 2021-01-15 T00:
    KS[A-G]… (KWBC) = NDBC fixed buoys / C-MAN;  SXUS… (KWNB) = US NWS marine FIXED stations (5-char NWS ids, lakes/coast — not ships);
    BPID present or call sign DB…/WDD… or drifting-buoy bulletins (S[NMI]V[DBF]) = drifting buoy;  non-masked call sign otherwise = ship;
    SHPC == MASKSTID = NCEP-masked partner platform (position/time/values present, id hidden → no platform dedup possible)."""
    df = df.copy(); bh = df.buhd.fillna("").astype(str); sh = df.shpc.fillna("").astype(str)
    drift_bulletin = bh.str.match(r"^S[NMI]V[DBF]\d")
    df["s1_class"] = np.select(
        [df.bpid.notna(), sh.str.startswith(("DB", "WDD")) | sh.str.fullmatch(r"\d{7}"), drift_bulletin, bh.str.startswith("KSA"), sh.eq("MASKSTID"), bh.str.startswith("SXUS"), sh.ne("")],
        ["drifting_buoy", "drifting_buoy", "drifting_buoy", "ndbc_fixed_buoy", "masked_ship_or_platform", "us_marine_fixed_station", "ship"], default="other_marine")
    df["platform_id"] = df.bpid.fillna(df.shpc).fillna(df.rpid)
    return df


def classify_s2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["s2_class"] = np.select([df.icao.notna(), df.wmob.notna()], ["METAR_copy", "SYNOP_wmo"], default="positioned_noid")
    wmo = df.wmob.fillna(0).astype(int).astype(str) + "-" + df.wmos.fillna(0).astype(int).astype(str)
    df["platform_id"] = df.icao.fillna(wmo).where(df.wmob.notna() | df.icao.notna(), df.rpid)
    return df


def metar_stations_with_role(valid) -> pd.DataFrame | None:
    """All METAR stations reporting in the last hour before t with their deterministic role (context/heldout) — the H6 input set
    plus held-out stations (never used as input)."""
    from offgrid_da.obs_time.metar_timeline import MetarHistory
    raw = MetarHistory(allow_download=False).read(pd.Timestamp(valid), 1)
    if raw is None:
        return None
    raw = raw.loc[raw.timeObs.notna() & raw.latitude.notna()]
    raw = raw.loc[(raw.timeObs > pd.Timestamp(valid) - pd.Timedelta(hours=1)) & (raw.timeObs <= pd.Timestamp(valid))]
    raw = raw.sort_values("timeObs").drop_duplicates("stationName", keep="last")
    raw["role"] = [station_role(s, "default", POLICY["heldout_fraction"], POLICY["station_split_seed"]) for s in raw.stationName]
    return raw[["stationName", "latitude", "longitude", "elevation", "timeObs", "temperature", "role"]]


def alias_match(synop: pd.DataFrame, metar: pd.DataFrame) -> pd.DataFrame:
    """Boolean column ``is_alias`` (+ ``h6_station``, ``h6_role``): same physical station as an H6 METAR report (0.02°, ±15 min, T2M ±0.15 K)."""
    from scipy.spatial import cKDTree
    out = synop.copy(); out["is_alias"] = False; out["h6_station"] = None; out["h6_role"] = None
    if metar is None or metar.empty or out.empty:
        return out
    m = metar.loc[pd.to_numeric(metar.temperature, errors="coerce").notna()]
    tree = cKDTree(_xyz(m.latitude.to_numpy(), m.longitude.to_numpy() % 360.0))
    la = out.lat.to_numpy(); lo = out.lon.to_numpy() % 360.0
    d, idx = tree.query(_xyz(la, lo))
    dk = 2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))
    cand = dk <= 3.0   # ~0.03° → check precisely below (0.02° ≈ 2.2 km)
    for i in np.where(cand)[0]:
        mm = m.iloc[idx[i]]
        if abs(out.lat.iloc[i] - float(mm.latitude)) <= 0.02 and abs(((out.lon.iloc[i] - float(mm.longitude) + 540) % 360) - 180) <= 0.02 \
                and abs((out.obs_time.iloc[i] - mm.timeObs).total_seconds()) <= 900 and pd.notna(out.t_k.iloc[i]) \
                and abs(out.t_k.iloc[i] - float(mm.temperature)) <= 0.15:
            out.iloc[i, out.columns.get_loc("is_alias")] = True
            out.iloc[i, out.columns.get_loc("h6_station")] = mm.stationName; out.iloc[i, out.columns.get_loc("h6_role")] = mm.role
    return out


def _cov_row(lat, lon, h6, ascat_lat=None, ascat_lon=None):
    row = {}
    cov = coverage_masks(lat, lon)
    for r in (100.0, 300.0, 1000.0):
        row[f"area_{int(r)}km"] = cov[r]["fraction_area"]
    if h6 is not None:
        covh = coverage_masks(*h6)
        w = np.repeat(np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None], 240, 1); w = w / w.sum()
        for r in (100.0, 300.0, 1000.0):
            row[f"new_area_{int(r)}km_vs_H6"] = float(((cov[r]["mask"] & ~covh[r]["mask"]) * w).sum())
        from scipy.spatial import cKDTree
        d = _dist_km(cKDTree(_xyz(h6[0], h6[1])), lat, lon)
        row["within_100km_of_H6"] = float((d <= 100).mean()) if len(d) else None
    if ascat_lat is not None and len(ascat_lat):
        from scipy.spatial import cKDTree
        d = _dist_km(cKDTree(_xyz(ascat_lat, ascat_lon)), lat, lon)
        row["within_100km_of_ASCAT"] = float((d <= 100).mean()) if len(d) else None
    return row


def audit_s1(cycles, ascat_from: Path | None = None) -> tuple[pd.DataFrame, dict]:
    rows = []; fields = {}
    for valid in cycles:
        t = pd.Timestamp(valid); df = _load("S1_sfcshp", valid)
        if df is None:
            rows.append({"cycle": t, "status": "not decoded"}); continue
        raw_n = len(df); pos = df.loc[df.lat.notna()].copy()
        no_pos = df.loc[df.lat.isna()]
        pos = classify_s1(pos)
        strict = select_strict(pos, t)
        # dedup: same platform, same obs minute → earliest receipt (later corrections never substitute)
        strict = strict.assign(minute=strict.obs_time.dt.floor("min")).sort_values("received").drop_duplicates(subset=["platform_id", "minute"], keep="first")
        u, v = wind_uv(strict.wdir.fillna(0).to_numpy(), strict.wspd.to_numpy()); strict["u"] = u; strict["v"] = v
        h6 = h6_locations(t)
        ascat = None
        if ascat_from is not None and ascat_from.exists():
            a = pd.read_parquet(ascat_from, columns=["file", "obs_time", "lat", "lon", "ws10"])
            f = [x for x in a.file.unique() if t.strftime("%Y%m%d") in x and f"t{t.hour:02d}z" in x]
            if f:
                a = a.loc[(a.file == f[0]) & a.obs_time.notna() & a.lat.notna()]
                ascat = (a.lat.to_numpy(), a.lon.to_numpy())
        base = {"cycle": t, "hour": int(t.hour), "n_raw_subsets": raw_n, "n_without_position_NCEP_buoy_bulletins": int(len(no_pos)),
                "n_positioned": int(len(pos)), "n_in_window": int(((t - pos.obs_time).dt.total_seconds() / 3600).between(0, 6).sum()),
                "n_strict_receipt_le_t30": int(len(strict)), "receipt_missing": int(pos.received.isna().sum()),
                "latency_min_p50": float(((strict.received - strict.obs_time).dt.total_seconds() / 60).median()) if len(strict) else None,
                "latency_min_p95": float(((strict.received - strict.obs_time).dt.total_seconds() / 60).quantile(.95)) if len(strict) else None,
                "rsrd_flagged": int((pos.rsrd == 128).sum())}
        for cls in S1_CLASSES:
            g = strict.loc[strict.s1_class == cls]
            gw = g.loc[np.isfinite(g.u) & np.isfinite(g.v)]
            r = {f"{cls}_n": int(len(g)), f"{cls}_platforms": int(g.platform_id.nunique()), f"{cls}_wind": int(len(gw)),
                 f"{cls}_T": int(g.t_k.notna().sum()), f"{cls}_pressure_pres_or_pmsl": int((g.pres_pa.notna() | g.pmsl_pa.notna()).sum()), f"{cls}_sst": int(g.sst_k.notna().sum()),
                 f"{cls}_tiwm_top": "|".join(f"{k}:{n}" for k, n in g.tiwm.value_counts(dropna=False).head(4).items())}
            if len(gw):
                r.update({f"{cls}_{k}": val for k, val in _cov_row(gw.lat.to_numpy(), gw.lon.to_numpy(), h6, *(ascat or (None, None))).items() if k in ("area_300km", "new_area_100km_vs_H6", "new_area_300km_vs_H6", "within_100km_of_H6", "within_100km_of_ASCAT")})
            base.update(r)
        gw = strict.loc[np.isfinite(strict.u) & np.isfinite(strict.v)]
        base.update(_cov_row(gw.lat.to_numpy(), gw.lon.to_numpy(), h6, *(ascat or (None, None))))
        rows.append(base)
        if not fields:
            fields = {"columns": list(df.columns), "nonnull_fraction_positioned": {c: float(pos[c].notna().mean()) for c in pos.columns},
                      "no_position_buhd_top": no_pos.buhd.value_counts().head(6).to_dict(), "no_position_fields": no_pos[["wdir", "wspd", "t_k", "pmsl_pa", "hsaws_m"]].notna().sum().to_dict()}
    return pd.DataFrame(rows), fields


def audit_s2(cycles) -> tuple[pd.DataFrame, dict]:
    rows = []; fields = {}
    for valid in cycles:
        t = pd.Timestamp(valid); df = _load("S2_adpsfc", valid)
        if df is None:
            rows.append({"cycle": t, "status": "not decoded"}); continue
        pos = classify_s2(df.loc[df.lat.notna()].copy())
        syn = pos.loc[pos.s2_class != "METAR_copy"]
        syn = select_strict(syn, t)
        syn = syn.sort_values("received").drop_duplicates(subset=["platform_id", "obs_time"], keep="first")
        metar = metar_stations_with_role(t)
        syn = alias_match(syn, metar)
        h6 = h6_locations(t)
        strict_metar_copy = select_strict(pos.loc[pos.s2_class == "METAR_copy"], t)
        new = syn.loc[~syn.is_alias]; alias = syn.loc[syn.is_alias]
        la = new.lat.to_numpy(); lo = new.lon.to_numpy()
        row = {"cycle": t, "hour": int(t.hour), "n_positioned": int(len(pos)), "n_METAR_copies_strict": int(len(strict_metar_copy)),
               "n_synop_strict": int(len(syn)), "n_synop_new_station": int(len(new)), "n_synop_alias_of_H6": int(len(alias)),
               "n_alias_heldout_twin": int((alias.h6_role == "heldout").sum()), "n_new_with_T2M": int(new.t_k.notna().sum()),
               "n_new_platforms": int(new.platform_id.nunique()), "n_synop_noid": int((syn.s2_class == "positioned_noid").sum()),
               "latency_min_p50": float(((syn.received - syn.obs_time).dt.total_seconds() / 60).median()) if len(syn) else None,
               "latency_min_p95": float(((syn.received - syn.obs_time).dt.total_seconds() / 60).quantile(.95)) if len(syn) else None,
               "t2m_k_range": [float(syn.t_k.min()), float(syn.t_k.max())] if syn.t_k.notna().any() else None,
               "selv_m_p50": float(syn.selv_m.median()) if syn.selv_m.notna().any() else None}
        if len(new):
            row.update({f"new_{k}": val for k, val in _cov_row(la, lo, h6).items()})
        if len(alias):
            row.update({f"alias_{k}": val for k, val in _cov_row(alias.lat.to_numpy(), alias.lon.to_numpy(), h6).items() if k in ("within_100km_of_H6", "area_300km")})
        rows.append(row)
        if not fields:
            fields = {"columns": list(df.columns), "nonnull_fraction_positioned": {c: float(pos[c].notna().mean()) for c in pos.columns},
                      "metar_copy_buhd_top": pos.loc[pos.s2_class == "METAR_copy", "buhd"].value_counts().head(5).to_dict(),
                      "synop_buhd_top": syn.buhd.value_counts().head(8).to_dict(), "no_position_rows": int(df.lat.isna().sum()),
                      "units_check": {"TMDB_K_min_max": [float(pos.t_k.min()), float(pos.t_k.max())], "PRES_Pa_min_max": [float(pos.pres_pa.min()), float(pos.pres_pa.max())],
                                      "PMSL_Pa_min_max": [float(pos.pmsl_pa.min()), float(pos.pmsl_pa.max())], "WSPD_ms_min_max": [float(pos.wspd.min()), float(pos.wspd.max())]}}
    return pd.DataFrame(rows), fields


# ---------------------------------------------------------------------------------------------- proxy records
def records_s1(valid, group: str = "strict") -> pd.DataFrame | None:
    t = pd.Timestamp(valid); df = _load("S1_sfcshp", valid)
    if df is None:
        return None
    pos = classify_s1(df.loc[df.lat.notna()].copy())
    sel = select_strict(pos, t) if group == "strict" else select_strict(pos, t, require_receipt=False)
    sel = sel.assign(minute=sel.obs_time.dt.floor("min")).sort_values("received").drop_duplicates(subset=["platform_id", "minute"], keep="first")
    u, v = wind_uv(sel.wdir.fillna(0).to_numpy(), sel.wspd.to_numpy())
    out = pd.DataFrame({"lat": sel.lat.to_numpy(), "lon": sel.lon.to_numpy(), "u": u, "v": v, "t_k": sel.t_k.to_numpy(), "pmsl_pa": sel.pmsl_pa.to_numpy(),
                        "s1_class": sel.s1_class.to_numpy(), "age_h": ((t - sel.obs_time).dt.total_seconds() / 3600).to_numpy(),
                        "tiwm": pd.to_numeric(sel.tiwm, errors="coerce").fillna(0).to_numpy(), "tost": pd.to_numeric(sel.tost, errors="coerce").fillna(0).to_numpy(),
                        "has_T": np.asarray(sel.t_k.notna(), float), "has_wind": (np.isfinite(u) & np.isfinite(v)).astype(float),
                        "level_index": -1})
    out = out.loc[np.isfinite(out.u) & np.isfinite(out.v) & (out.u.abs() < 80)]
    return out


def records_s2(valid, only_new: bool = True) -> pd.DataFrame | None:
    t = pd.Timestamp(valid); df = _load("S2_adpsfc", valid)
    if df is None:
        return None
    pos = classify_s2(df.loc[df.lat.notna()].copy())
    syn = select_strict(pos.loc[pos.s2_class != "METAR_copy"], t)
    syn = syn.assign(minute=syn.obs_time.dt.floor("min")).sort_values("received").drop_duplicates(subset=["platform_id", "minute"], keep="first")
    syn = alias_match(syn, metar_stations_with_role(t))
    if only_new:
        syn = syn.loc[~syn.is_alias]
    out = pd.DataFrame({"lat": syn.lat.to_numpy(), "lon": syn.lon.to_numpy(), "t_k": syn.t_k.to_numpy(), "td_k": syn.td_k.to_numpy(), "pmsl_pa": syn.pmsl_pa.to_numpy(),
                        "is_alias": syn.is_alias.astype(float).to_numpy(), "age_h": ((t - syn.obs_time).dt.total_seconds() / 3600).to_numpy(),
                        "selv_m": syn.selv_m.fillna(0).to_numpy(), "tost": pd.to_numeric(syn.tost, errors="coerce").fillna(0).to_numpy(),
                        "level_index": -1})
    out = out.loc[out.t_k.notna() & (out.t_k > 200) & (out.t_k < 340)]
    return out


# ---------------------------------------------------------------------------------------------- proxy table (surface variables)
def build_surface_table(valid, source: str, cls: str | None = None, only_new: bool = True) -> pd.DataFrame | None:
    """Observation-point residuals at the surface: S1 → y_u10/y_v10 (and y_T2M when T present); S2 → y_T2M (and MSLP)."""
    from .proxy import _era5, _bg, _sample, _time_features, _h6_features, _scales
    t = pd.Timestamp(valid)
    rec = records_s1(valid) if source == "S1" else records_s2(valid, only_new=only_new)
    if rec is None or rec.empty:
        return None
    if cls is not None and "s1_class" in rec:
        rec = rec.loc[rec.s1_class == cls]
        if rec.empty:
            return None
    sc = _scales(); um, us = sc["10m_u_component_of_wind"]; vm, vs = sc["10m_v_component_of_wind"]; tm, ts = sc["2m_temperature"]; pm, ps = sc["mean_sea_level_pressure"]
    e = _era5(t); b = _bg(t); latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    la = rec.lat.to_numpy(float); lo = rec.lon.to_numpy(float) % 360.0
    s = lambda store, var: _sample(store[var], latg, lon_, la, lo)
    UE, UB = s(e, "10m_u_component_of_wind"), s(b, "10m_u_component_of_wind"); VE, VB = s(e, "10m_v_component_of_wind"), s(b, "10m_v_component_of_wind")
    TE, TB = s(e, "2m_temperature"), s(b, "2m_temperature"); PE, PB = s(e, "mean_sea_level_pressure"), s(b, "mean_sea_level_pressure")
    out = pd.DataFrame({"lat": la, "lon": lo, "cycle": t, "age_h": rec.age_h.to_numpy(), "tost": rec.tost.to_numpy()})
    out["y_u10"] = UE - UB; out["y_v10"] = VE - VB; out["y_T2M"] = TE - TB; out["y_MSLP"] = PE - PB
    out["bg_u10_n"] = (UB - um) / us; out["bg_v10_n"] = (VB - vm) / vs; out["bg_T2M_n"] = (TB - tm) / ts; out["bg_MSLP_n"] = (PB - pm) / ps
    U = rec.u.to_numpy(float) if "u" in rec else np.full(len(rec), np.nan); V = rec.v.to_numpy(float) if "v" in rec else np.full(len(rec), np.nan)
    T = rec.t_k.to_numpy(float); P = rec.pmsl_pa.to_numpy(float) if "pmsl_pa" in rec else np.full(len(rec), np.nan)
    out["real_u10_n"] = np.where(np.isfinite(U), (U - um) / us, 0.0); out["real_v10_n"] = np.where(np.isfinite(V), (V - vm) / vs, 0.0)
    out["real_innov_u10_n"] = np.where(np.isfinite(U), (U - UB) / us, 0.0); out["real_innov_v10_n"] = np.where(np.isfinite(V), (V - VB) / vs, 0.0)
    out["real_T2M_n"] = np.where(np.isfinite(T), (T - tm) / ts, 0.0); out["real_innov_T2M_n"] = np.where(np.isfinite(T), (T - TB) / ts, 0.0)
    out["real_MSLP_n"] = np.where(np.isfinite(P), (P - pm) / ps, 0.0); out["real_innov_MSLP_n"] = np.where(np.isfinite(P), (P - PB) / ps, 0.0)
    out["meta_has_wind"] = (np.isfinite(U) & np.isfinite(V)).astype(float); out["meta_has_T"] = np.isfinite(T).astype(float); out["meta_has_MSLP"] = np.isfinite(P).astype(float)
    if "tiwm" in rec:
        out["meta_tiwm"] = rec.tiwm.to_numpy()
    if "s1_class" in rec:
        for c in ("fixed_buoy_or_cman", "drifting_buoy", "ship", "us_marine_fixed_station", "ndbc_fixed_buoy", "masked_ship_or_platform", "other_marine"):
            if (rec.s1_class == c).any():
                out[f"meta_cls_{c}"] = (rec.s1_class == c).astype(float).to_numpy()
    if "selv_m" in rec:
        out["meta_selv_km"] = (rec.selv_m.to_numpy(float) / 1000.0)
    for k, v in _time_features(t, la, lo).items():
        out[k] = v
    for k, v in _h6_features(t, la, lo, sc).items():
        out[k] = v
    out["source"] = f"{source}" + (f"_{cls}" if cls else "")
    return out


ARMS_SURF_BASE = ["bg_T2M_n", "bg_u10_n", "bg_v10_n", "bg_MSLP_n", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy", "sin_lst", "cos_lst", "sin_hod", "cos_hod", "h6_available", "h6_n_within_300km",
                  "h6_T2M_dist_km", "h6_T2M_value", "h6_T2M_mask", "h6_Td2M_dist_km", "h6_Td2M_value", "h6_Td2M_mask", "h6_u10_dist_km", "h6_u10_value", "h6_u10_mask", "h6_v10_dist_km", "h6_v10_value", "h6_v10_mask", "h6_MSLP_dist_km", "h6_MSLP_value", "h6_MSLP_mask"]
META_EXTRA = ["age_h", "tost", "meta_has_wind", "meta_has_T", "meta_has_MSLP", "meta_tiwm", "meta_selv_km"] + [f"meta_cls_{c}" for c in ("fixed_buoy_or_cman", "drifting_buoy", "ship", "us_marine_fixed_station", "ndbc_fixed_buoy", "masked_ship_or_platform", "other_marine")]
ARMS_SURF = {"base": ARMS_SURF_BASE, "meta": ARMS_SURF_BASE + META_EXTRA,
             "real_wind": ARMS_SURF_BASE + META_EXTRA + ["real_u10_n", "real_v10_n", "real_innov_u10_n", "real_innov_v10_n"],
             "real_full": ARMS_SURF_BASE + META_EXTRA + ["real_u10_n", "real_v10_n", "real_innov_u10_n", "real_innov_v10_n", "real_T2M_n", "real_innov_T2M_n", "real_MSLP_n", "real_innov_MSLP_n"]}
