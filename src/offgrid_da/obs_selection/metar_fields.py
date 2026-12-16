"""V1–V4 (same-station METAR fields) quick audit + proxy (plan §2 V-rows, §B "V 类固定 H6 原有站点、小时、邻居和五变量数值").

Source: the WB2/MADIS ``metar-timeObs-by-hour`` partitions already cached locally (43 columns; 2018–2022 complete, Phase D).
Fields present: visibility (V2), windGust (V3), altimeter (QNH — V4 has NO station pressure; altimeter is the reported
reduced-to-sea-level setting, seaLevelPress is the H6 MSLP), pressChange3Hour (extra), min/maxTemp24Hour, precip, snowCover.
Fields ABSENT in this source: cloud base height / cloud amount (V1 → "源中缺失"), station pressure (V4 → only QNH).

Audit: per cycle, among stations with a valid T2M report in the last hour (the M1/H6 latest-report set), the fraction with a
usable value of each field (DD quality code), value quantiles, and the DD code distribution.  Proxy: same stations/hours as
H6, targets T2M / MSLP / u10 / v10 increments at the station; arms base (BG + the five H6 METAR values + time/location) /
meta (DD codes, report type) / real_V2 / real_V3 / real_V4 / real_pressChange3Hour, fitted 2018–2019, validated 2020 monthly.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head
from .audit import cycle_of_file
from offgrid_da.obs_time.metar_timeline import MetarHistory, hourly_latest, latest_within
from offgrid_da.obs_time.common import LATENCY_MIN
from ..data.metar_multivar import normalization, SPECS

FIELDS = {"V2_visibility": "visibility", "V3_windGust": "windGust", "V4_altimeter_QNH": "altimeter", "pressChange3Hour": "pressChange3Hour",
          "V1_cloud": None, "V4_stationPressure": None}


def _latest_t2m_stations(valid: pd.Timestamp, hist: MetarHistory) -> pd.DataFrame | None:
    """Latest qualifying report per station in the last hour (same chain as M1), keeping all raw columns."""
    raw = hist.read(valid, 1)
    if raw is None:
        return None
    raw = raw.loc[raw.timeObs.notna() & raw.timeReceived.notna()]
    raw = raw.loc[(raw.timeObs > valid - pd.Timedelta(hours=1)) & (raw.timeObs <= valid) & (raw.timeReceived <= valid + pd.Timedelta(minutes=LATENCY_MIN))]
    raw = raw.sort_values(["timeReceived", "timeObs"]).drop_duplicates("stationName", keep="first")
    return raw


def audit(cycles) -> pd.DataFrame:
    hist = MetarHistory(allow_download=False); rows = []
    for v in cycles:
        raw = _latest_t2m_stations(v, hist)
        if raw is None:
            rows.append({"cycle": v, "status": "missing partitions"}); continue
        has_t = raw.temperature.notna() & (raw.stationName.notna())
        base = raw.loc[has_t]
        r = {"cycle": v, "hour": int(v.hour), "n_stations_latest_report": int(len(raw)), "n_with_T2M": int(len(base))}
        for name, c in FIELDS.items():
            if c is None:
                r[f"{name}_present_in_source"] = False; continue
            r[f"{name}_present_in_source"] = True
            vals = pd.to_numeric(base[c], errors="coerce")
            r[f"{name}_nonnull_frac"] = float(vals.notna().mean()) if len(base) else None
            r[f"{name}_p10_p50_p90"] = [float(vals.quantile(.1)), float(vals.quantile(.5)), float(vals.quantile(.9))] if vals.notna().any() else None
            r[f"{name}_DD_top"] = "|".join(f"{k}:{n}" for k, n in base[c + "DD"].fillna("none").value_counts().head(4).items())
        r["autoStationType_top"] = "|".join(f"{k}:{n}" for k, n in base.autoStationType.fillna("none").value_counts().head(4).items())
        r["reportType_top"] = "|".join(f"{k}:{n}" for k, n in base.reportType.fillna("none").value_counts().head(4).items())
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- proxy table at H6 stations
def build_table(valid: pd.Timestamp, hist: MetarHistory, scales: dict, state_scales: dict) -> pd.DataFrame | None:
    from .proxy import _era5, _bg, _sample, _time_features
    raw = _latest_t2m_stations(valid, hist)
    if raw is None or raw.empty:
        return None
    ms = scales   # METAR normalisation {variable: (mean, std)} of the frozen H6 tokens
    raw = raw.loc[raw.temperature.notna() & raw.latitude.notna()].copy()
    la = raw.latitude.to_numpy(float); lo = raw.longitude.to_numpy(float) % 360.0
    e = _era5(valid); b = _bg(valid); latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    T2M = _sample(e["2m_temperature"], latg, lon_, la, lo); T2Mb = _sample(b["2m_temperature"], latg, lon_, la, lo)
    PS = _sample(e["mean_sea_level_pressure"], latg, lon_, la, lo); PSb = _sample(b["mean_sea_level_pressure"], latg, lon_, la, lo)
    UE = _sample(e["10m_u_component_of_wind"], latg, lon_, la, lo); VE = _sample(e["10m_v_component_of_wind"], latg, lon_, la, lo)
    UB = _sample(b["10m_u_component_of_wind"], latg, lon_, la, lo); VB = _sample(b["10m_v_component_of_wind"], latg, lon_, la, lo)
    rec = pd.DataFrame({"lat": la, "lon": lo, "cycle": valid})
    rec["y_T2M"] = T2M - T2Mb; rec["y_MSLP"] = PS - PSb; rec["y_u10"] = UE - UB; rec["y_v10"] = VE - VB
    rec["bg_T2M_n"] = (T2Mb - state_scales["2m_temperature"][0]) / state_scales["2m_temperature"][1]
    rec["bg_MSLP_n"] = (PSb - state_scales["mean_sea_level_pressure"][0]) / state_scales["mean_sea_level_pressure"][1]
    rec["bg_u10_n"] = (UB - state_scales["10m_u_component_of_wind"][0]) / state_scales["10m_u_component_of_wind"][1]
    rec["bg_v10_n"] = (VB - state_scales["10m_v_component_of_wind"][0]) / state_scales["10m_v_component_of_wind"][1]
    # the five H6 values of the same report (normalised with the frozen METAR normalisation)
    def nrm(c, var):
        m, s = ms[var]; return (pd.to_numeric(raw[c], errors="coerce").to_numpy(float) - m) / s
    from offgrid_da.obs_time.radiosonde import wind_uv
    u, v = wind_uv(pd.to_numeric(raw.windDir, errors="coerce").to_numpy(float), pd.to_numeric(raw.windSpeed, errors="coerce").to_numpy(float))
    rec["h6_T2M_n"] = nrm("temperature", "2m_temperature"); rec["h6_Td_n"] = nrm("dewpoint", "2m_dewpoint_temperature"); rec["h6_MSLP_n"] = nrm("seaLevelPress", "mean_sea_level_pressure")
    um, us = ms["10m_u_component_of_wind"]; vm, vs = ms["10m_v_component_of_wind"]
    rec["h6_u10_n"] = (u - um) / us; rec["h6_v10_n"] = (v - vm) / vs
    # meta: DD codes of the new fields (quality marks), report type, auto station
    for c in ("visibility", "windGust", "altimeter", "pressChange3Hour"):
        rec[f"meta_{c}_ok"] = raw[c + "DD"].isin(["S", "S1", "S2", "V", "U"]).astype(float).to_numpy()
    rec["meta_auto"] = raw.autoStationType.notna().astype(float).to_numpy(); rec["meta_speci"] = (raw.reportType == "SPECI").astype(float).to_numpy()
    rec["meta_age_min"] = (valid - raw.timeObs).dt.total_seconds().to_numpy() / 60.0
    # real values (normalised; missing → 0 with the ok flag above)
    def real(c, scale, offset=0.0):
        vals = pd.to_numeric(raw[c], errors="coerce").to_numpy(float)
        return np.where(np.isfinite(vals), (vals - offset) / scale, 0.0)
    rec["real_V2_visibility_n"] = real("visibility", 10000.0); rec["real_V2_visibility_capped_n"] = np.clip(rec["real_V2_visibility_n"], 0, 1)
    rec["real_V3_windGust_n"] = real("windGust", 10.0); rec["real_V3_gust_minus_wind_n"] = np.where(np.isfinite(pd.to_numeric(raw.windGust, errors="coerce").to_numpy(float)), (pd.to_numeric(raw.windGust, errors="coerce").to_numpy(float) - pd.to_numeric(raw.windSpeed, errors="coerce").to_numpy(float)) / 10.0, 0.0)
    rec["real_V4_altimeter_n"] = real("altimeter", 1000.0, 101325.0); rec["real_V4_altimeter_minus_slp_n"] = np.where(np.isfinite(pd.to_numeric(raw.altimeter, errors="coerce").to_numpy(float)), (pd.to_numeric(raw.altimeter, errors="coerce").to_numpy(float) - pd.to_numeric(raw.seaLevelPress, errors="coerce").to_numpy(float)) / 100.0, 0.0)
    rec["real_pressChange3Hour_n"] = real("pressChange3Hour", 100.0)
    rec["real_minTemp24h_n"] = np.where(np.isfinite(pd.to_numeric(raw.minTemp24Hour, errors="coerce").to_numpy(float)), (pd.to_numeric(raw.minTemp24Hour, errors="coerce").to_numpy(float) - pd.to_numeric(raw.temperature, errors="coerce").to_numpy(float)) / 10.0, 0.0)
    rec["real_maxTemp24h_n"] = np.where(np.isfinite(pd.to_numeric(raw.maxTemp24Hour, errors="coerce").to_numpy(float)), (pd.to_numeric(raw.maxTemp24Hour, errors="coerce").to_numpy(float) - pd.to_numeric(raw.temperature, errors="coerce").to_numpy(float)) / 10.0, 0.0)
    for k, v in _time_features(valid, la, lo).items():
        rec[k] = v
    rec["source"] = "V_METAR_same_station"
    return rec


def run(cycles, fit_years=(2018, 2019), val_year=2020) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .proxy import _scales
    state_scales = _scales()
    ms = {SPECS[k]["name"]: v for k, v in normalization(json.loads((OUT.parent / "single_da_12_aifs_background/normalization.json").read_text())).items()}
    hist = MetarHistory(allow_download=False)
    tabs = []
    for c in cycles:
        try:
            t = build_table(c, hist, ms, state_scales)
        except Exception as e:  # noqa: BLE001
            print("skip", c, type(e).__name__, str(e)[:80]); continue
        if t is not None:
            tabs.append(t)
    df = pd.concat(tabs, ignore_index=True)
    fit = df.loc[df.cycle.dt.year.isin(fit_years)]; val = df.loc[df.cycle.dt.year == val_year]
    time_cols = ("sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy", "sin_lst", "cos_lst", "sin_hod", "cos_hod")
    base = [c for c in df.columns if c.startswith("bg_") or c.startswith("h6_") or c in time_cols]
    metas = [c for c in df.columns if c.startswith("meta_")]
    arms = {"base": base, "meta": base + metas}
    for v in ("V2_visibility_capped", "V3_windGust", "V4_altimeter", "pressChange3Hour", "minTemp24h", "maxTemp24h"):
        arms[f"real_{v}"] = base + metas + [c for c in df.columns if c.startswith(f"real_{v}")]
    rows = []; per_month = []
    for tgt in ("y_T2M", "y_MSLP", "y_u10", "y_v10"):
        tr = fit.loc[fit[tgt].notna()]; va = val.loc[val[tgt].notna()]
        res = {"source": "V_METAR_same_station", "target": tgt, "group": "strict(same station, last hour, receipt<=t+30)", "n_fit": int(len(tr)), "n_val": int(len(va)), "val_cycles": int(va.cycle.nunique())}
        preds = {}
        for arm, cols in arms.items():
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, random_state=0)
            m.fit(tr[cols].to_numpy(float), tr[tgt].to_numpy(float)); preds[arm] = m.predict(va[cols].to_numpy(float))
            res[f"{arm}_rmse_val"] = float(np.sqrt(((va[tgt].to_numpy(float) - preds[arm]) ** 2).mean()))
        for arm in arms:
            if arm == "base":
                continue
            res[f"{arm}_improvement_vs_base_pct"] = 100 * (1 - res[f"{arm}_rmse_val"] / res["base_rmse_val"])
            mm = va.assign(rb=(va[tgt].to_numpy(float) - preds["base"]) ** 2, ra=(va[tgt].to_numpy(float) - preds[arm]) ** 2).groupby(va.cycle.dt.month)[["rb", "ra"]].mean()
            gain = 1 - np.sqrt(mm.ra / mm.rb)
            res[f"{arm}_months_improved_of_12"] = int((gain > 0).sum()); res[f"{arm}_monthly_gain_min_pct"] = float(100 * gain.min()); res[f"{arm}_monthly_gain_max_pct"] = float(100 * gain.max())
            for mo, gval in gain.items():
                per_month.append({"source": "V_METAR_same_station", "target": tgt, "month": int(mo), "arm": arm, "gain_vs_base_pct": float(100 * gval)})
        rows.append(res)
    out = pd.DataFrame(rows); pm = pd.DataFrame(per_month)
    return out, pm
