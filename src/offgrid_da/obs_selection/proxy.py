"""Cheap residual predictor (plan §B): does a new source carry information on the analysis increment beyond what H6 already sees?

Point-wise proxy at the new observation's location and level (no network, no checkpoint — nothing here has seen 2020 labels):
  target   y = ERA5 − AIFS background at the observation location (bilinear, 1.5° grid), physical units, per variable
           (S3q: q@700 hPa; S4: T / u / v at the nearest ERA5 level of the aircraft pressure; S5: u10 / v10; S6: audit only).
  arms     base  = background value at the point + time/location features + H6-visible METAR near the point
                 (nearest-token distance per METAR variable, latest normalised value + mask, number of H6 tokens within 300 km)
           meta  = base + source metadata only (height band, age, phase of flight / satellite / quality flags, n levels)
           real  = meta + the real normalised observed value(s) of the new source
  fit      HistGradientBoostingRegressor with identical hyper-parameters per arm/target on cycles of 2018–2019 (15th, 00Z; +12Z for
           sondes), validated per month of 2020.  Metric: 2020 RMSE; improvement of an arm over base (%), sign consistency
           across months, effective n.  S6 has no proxy (sample budget); ASCAT is evaluated on its RETROSPECTIVE in-window group
           (no receipt time in the raw stream) and marked as such.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, ROOT, atomic_json, timestamp, git_head
from .audit import h6_locations, col
from .ingest import std_atm_pressure_hpa
from offgrid_da.obs_time.radiosonde import wind_uv

ERA5_DIR = ROOT / "experiments/archesweather-reproduction/data/era5_240/full"
BG_DIR = OUT.parent / "single_da_12_aifs_background/backgrounds"
SURFACE = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
LEVELV = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"]
PRESS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
PROXY_DIR = OUT / "proxy"


def _scales() -> dict:
    stats = json.loads((OUT.parent / "single_da_12_aifs_background/normalization.json").read_text())
    return {n: (float(m), float(s)) for n, m, s in zip(stats["channel_names"], stats["input_mean"], stats["input_std"])}


def _era5(valid: pd.Timestamp):
    import xarray as xr
    ds = xr.open_dataset(str(ERA5_DIR / f"era5_240_{valid.year}_{valid.hour}h.nc")).sel(time=np.datetime64(valid))
    ds = ds.sortby("latitude", ascending=False).sortby("longitude")
    out = {v: ds[v].transpose("latitude", "longitude").values.astype(np.float64) for v in SURFACE}
    for v in LEVELV:
        out[v] = ds[v].transpose("level", "latitude", "longitude").values.astype(np.float64)
    return out


def _bg(valid: pd.Timestamp):
    z = np.load(BG_DIR / f"background_{valid.strftime('%Y%m%dT%H')}.npz")
    out = {v: z["surface"][i].reshape(121, 240).astype(np.float64) for i, v in enumerate(SURFACE)}   # surface: (4, 1, 121, 240)
    for i, v in enumerate(LEVELV):
        out[v] = z["level"][i].astype(np.float64)
    return out


def _sample(field, latg, lon, la, lo):
    from offgrid_da.data.alignment import sample_background_at_obs
    return sample_background_at_obs(field, latg, lon, la, lo)


def _time_features(valid: pd.Timestamp, la: np.ndarray, lo: np.ndarray) -> dict:
    doy = valid.dayofyear; hod = valid.hour + valid.minute / 60.0
    lst = (hod + lo / 15.0) % 24.0
    return {"sin_lat": np.sin(np.deg2rad(la)), "cos_lat": np.cos(np.deg2rad(la)), "sin_lon": np.sin(np.deg2rad(lo)), "cos_lon": np.cos(np.deg2rad(lo)),
            "sin_doy": np.full(len(la), np.sin(2 * np.pi * doy / 365.25)), "cos_doy": np.full(len(la), np.cos(2 * np.pi * doy / 365.25)),
            "sin_lst": np.sin(2 * np.pi * lst / 24), "cos_lst": np.cos(2 * np.pi * lst / 24), "sin_hod": np.full(len(la), np.sin(2 * np.pi * hod / 24)), "cos_hod": np.full(len(la), np.cos(2 * np.pi * hod / 24))}


def _h6_features(valid: pd.Timestamp, la: np.ndarray, lo: np.ndarray, scales: dict) -> dict:
    """Nearest H6 token per METAR variable (value normalised, distance km) + number of tokens within 300 km."""
    import torch
    from scipy.spatial import cKDTree
    from .audit import _xyz, _dist_km
    p = next((OUT.parent / "obs_time_pilot/metar_cache").glob("befdbf86*")) / f"{valid.strftime('%Y%m%dT%H')}.pt"
    out = {}
    if not p.exists():
        return {"h6_available": np.zeros(len(la))}
    c = torch.load(p, weights_only=False)["L6"]
    ok = c["observation_mask"].numpy() & np.isfinite(c["obs_locations"].numpy()).all(1)
    locs = c["obs_locations"].numpy()[ok]; vals = c["obs_values_normalized"].numpy()[ok]; vars_ = c["obs_variables"].numpy()[ok]
    h6lat, h6lon = locs[:, 0], locs[:, 1] % 360.0
    from ..data.metar_multivar import SPECS
    names = {i: s["name"] for i, s in SPECS.items()}
    key = {"10m_u_component_of_wind": "u10", "10m_v_component_of_wind": "v10", "2m_temperature": "T2M", "2m_dewpoint_temperature": "Td2M", "mean_sea_level_pressure": "MSLP"}
    for vi, vname in names.items():
        k = key.get(vname); 
        if k is None:
            continue
        sel = vars_ == vi
        if not sel.any():
            continue
        tree = cKDTree(_xyz(h6lat[sel], h6lon[sel]))
        d, idx = tree.query(_xyz(la, lo)); dk = 2 * 6371.0 * np.arcsin(np.clip(d / 2, 0, 1))
        out[f"h6_{k}_dist_km"] = np.where(dk <= 300, dk, 300.0)
        out[f"h6_{k}_value"] = np.where(dk <= 300, vals[sel][idx], 0.0)
        out[f"h6_{k}_mask"] = (dk <= 300).astype(float)
    tree = cKDTree(_xyz(h6lat, h6lon))
    out["h6_n_within_300km"] = tree.query_ball_point(_xyz(la, lo), r=2 * np.sin(300.0 / 6371.0 / 2), return_length=True).astype(float)
    out["h6_available"] = np.ones(len(la))
    return out


# ---------------------------------------------------------------------------------------------- source feature tables
def records_s3q(valid: pd.Timestamp, group: str = "retrospective") -> pd.DataFrame | None:
    """One record per TEMP profile with Td at 700 hPa (±25 hPa): q@700 from Td (derived, not an independent observation)."""
    from offgrid_da.obs_time import radiosonde as rs
    tag = "adpupa_proxy"; d = OUT / "decoded_s3q"
    if not (d / f"{tag}_reports.parquet").exists():
        return None
    rep, parts, lev = rs.read_decoded(d, tag=tag); lev = rs.levels_with_uv(lev)
    f = [x for x in rep.file.unique() if valid.strftime("%Y%m%d") in x and f"t{valid.hour:02d}z" in x]
    if not f:
        return None
    f = f[0]; rep = rep.loc[rep.file == f]; parts = parts.loc[parts.file == f]; lev = lev.loc[lev.file == f]
    sel = rs.select_profiles(rep, parts, valid, 6, 30)
    sel = sel.loc[sel.n_temp_parts.fillna(0) > 0]
    sel = sel.loc[sel.strict] if group == "strict" else sel.loc[sel.time_ok]
    lv = lev.loc[lev.profile_id.isin(sel.profile_id) & ((lev.p_hpa - 700).abs() <= 25) & lev.td_k.notna()].copy()
    if lv.empty:
        return None
    lv = lv.drop_duplicates("profile_id")
    pos = sel.set_index("profile_id")
    df = pd.DataFrame({"lat": pos.lat.reindex(lv.profile_id).to_numpy(), "lon": pos.lon.reindex(lv.profile_id).to_numpy(), "td700_k": lv.td_k.to_numpy(),
                       "t700_k": lv.t_k.to_numpy(), "p700": lv.p_hpa.to_numpy(), "profile_id": lv.profile_id.to_numpy()})
    ag = sel.set_index("profile_id").age_min.reindex(df.profile_id).to_numpy(); df["age_h"] = ag / 60.0
    df["n_levels_profile"] = lev.groupby("profile_id").size().reindex(df.profile_id).to_numpy()
    df["launch_hour"] = sel.set_index("profile_id").launch_time.reindex(df.profile_id).dt.hour.to_numpy().astype(float)
    df["level_index"] = 9   # ERA5 700 hPa
    return df


def records_aircraft(valid: pd.Timestamp, stream: str) -> pd.DataFrame | None:
    tag = {"S4_aircar": "aircar_proxy", "S4_aircft": "aircft_proxy"}[stream]
    p = OUT / "decoded_proxy" / f"{tag}_reports.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p)   # all columns: streams differ in which optional descriptors they carry (use col() for access)
    f = [x for x in df.file.unique() if valid.strftime("%Y%m%d") in x and f"t{valid.hour:02d}z" in x]
    if not f:
        return None
    g = df.loc[(df.file == f[0]) & df.obs_time.notna() & df.lat.notna()].copy()
    age = (valid - g.obs_time).dt.total_seconds() / 3600
    g = g.loc[(age >= 0) & (age <= 6)]
    if col(g, "received").notna().any():
        g = g.loc[g.received <= valid + pd.Timedelta(minutes=30)]
    key = g.assign(minute=g.obs_time.dt.floor("min"), lat3=g.lat.round(3), lon3=g.lon.round(3), pid=col(g, "platform_id").fillna("?"))
    g = g.loc[~key.duplicated(subset=["pid", "minute", "lat3", "lon3"]).to_numpy()]
    height = col(g, "flvl_m").fillna(col(g, "height_m")).fillna(col(g, "ialt_m")).fillna(col(g, "psal_m"))
    ph = (col(g, "prlc_pa") / 100.0).fillna(height.map(std_atm_pressure_hpa)).fillna(500.0)
    u, v = wind_uv(col(g, "wdir").fillna(0).to_numpy(), col(g, "wspd").to_numpy())
    u = np.where(col(g, "u_ms").notna(), col(g, "u_ms"), u); v = np.where(col(g, "v_ms").notna(), col(g, "v_ms"), v)
    num = lambda c: pd.to_numeric(col(g, c), errors="coerce").fillna(0).to_numpy()
    out = pd.DataFrame({"lat": g.lat.to_numpy(), "lon": g.lon.to_numpy(), "t_k": col(g, "t_k").to_numpy(), "u": u, "v": v, "age_h": age[g.index].to_numpy(), "p_hpa": ph.to_numpy(),
                        "height_m": height.to_numpy(), "pof": num("pof"), "dpof": num("dpof"), "rsrd": num("rsrd"), "qmat": num("qmat"), "qmwn": num("qmwn"),
                        "cruise": np.asarray(height.fillna(0) >= 3000, float), "has_T": np.asarray(col(g, "t_k").notna(), float), "has_wind": np.isfinite(u).astype(float),
                        "platform_hash": pd.factorize(col(g, "platform_id").fillna("?"))[0].astype(float)})
    out["level_index"] = np.abs(ph.to_numpy()[:, None] - PRESS[None, :]).argmin(1)
    if len(out) > 30000:
        out = out.sample(30000, random_state=0)
    return out


def records_ascat(valid: pd.Timestamp) -> pd.DataFrame | None:
    p = OUT / "decoded_proxy" / "ascatw_proxy_reports.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["file", "obs_time", "lat", "lon", "wd10", "ws10", "wvcq", "said", "lkcs"])
    f = [x for x in df.file.unique() if valid.strftime("%Y%m%d") in x and f"t{valid.hour:02d}z" in x]
    if not f:
        return None
    g = df.loc[(df.file == f[0]) & df.obs_time.notna()].copy()
    age = (valid - g.obs_time).dt.total_seconds() / 3600
    g = g.loc[(age >= 0) & (age <= 6)]   # RETROSPECTIVE group: no receipt time in ascatw
    g = g.loc[(g.ws10 > 0) & (g.ws10 < 75)]
    u, v = wind_uv(g.wd10.to_numpy(), g.ws10.to_numpy())
    out = pd.DataFrame({"lat": g.lat.to_numpy(), "lon": g.lon.to_numpy(), "u": u, "v": v, "age_h": age[g.index].to_numpy(), "said": pd.to_numeric(g.said).to_numpy(), "wvcq": pd.to_numeric(g.wvcq).to_numpy(),
                        "lkcs": pd.to_numeric(g.lkcs, errors="coerce").fillna(0).to_numpy()})
    out["level_index"] = -1   # surface
    if len(out) > 20000:
        out = out.sample(20000, random_state=0)
    return out


# ---------------------------------------------------------------------------------------------- assembly
def build_table(valid: pd.Timestamp, source: str, scales: dict, group: str = "retrospective") -> pd.DataFrame | None:
    rec = {"S3q": lambda: records_s3q(valid, group), "S4_aircar": lambda: records_aircraft(valid, "S4_aircar"), "S4_aircft": lambda: records_aircraft(valid, "S4_aircft"), "S5_ascatw": lambda: records_ascat(valid)}[source]()
    if rec is None or rec.empty:
        return None
    e = _era5(valid); b = _bg(valid)
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    la = rec.lat.to_numpy(float); lo = rec.lon.to_numpy(float) % 360.0
    li = rec.level_index.to_numpy(int)
    # targets and background (physical)
    if source == "S3q":
        def by_level(store, var):
            out = np.full(len(la), np.nan)
            for k in np.unique(li):
                m = li == k
                out[m] = _sample(store[var][k], latg, lon_, la[m], lo[m])
            return out
        P = 70000.0; q = by_level(e, "specific_humidity"); qbg = by_level(b, "specific_humidity")
        # q from Td (Bolton 1980), derived — not an independent observation
        td = rec.td700_k.to_numpy(float)
        es = 6.112 * np.exp(17.67 * (td - 273.15) / (td - 29.65)); qs = 0.622 * es / (P / 100.0 - 0.378 * es)
        rec["y_q700"] = q - qbg; rec["bg_q700_n"] = (qbg - scales["specific_humidity@700hPa"][0]) / scales["specific_humidity@700hPa"][1]
        rec["real_q700_n"] = (qs - scales["specific_humidity@700hPa"][0]) / scales["specific_humidity@700hPa"][1]
        rec["real_innov_q700_n"] = (qs - qbg) / scales["specific_humidity@700hPa"][1]
        rec["meta_age_h"] = rec.age_h; rec["meta_n_levels"] = rec.n_levels_profile.fillna(0); rec["meta_launch_hour"] = rec.launch_hour.fillna(12)
        rec["meta_has_T"] = np.isfinite(rec.t700_k.to_numpy(float)).astype(float)
        targets = ["q700"]; reals = ["real_q700_n", "real_innov_q700_n"]; metas = ["meta_age_h", "meta_n_levels", "meta_launch_hour", "meta_has_T"]
    else:
        surf = li < 0
        def samp(store, var_s, var_l):
            out = np.full(len(la), np.nan)
            if surf.any():
                out[surf] = _sample(store[var_s], latg, lon_, la[surf], lo[surf])
            for k in np.unique(li[~surf]):
                m = li == k
                out[m] = _sample(store[var_l][k], latg, lon_, la[m], lo[m])
            return out
        if source == "S5_ascatw":
            ue, ve = samp(e, "10m_u_component_of_wind", "u_component_of_wind"), samp(e, "10m_v_component_of_wind", "v_component_of_wind")
            ub, vb = samp(b, "10m_u_component_of_wind", "u_component_of_wind"), samp(b, "10m_v_component_of_wind", "v_component_of_wind")
            um, us = scales["10m_u_component_of_wind"]; vm, vs = scales["10m_v_component_of_wind"]
            rec["y_u10"] = ue - ub; rec["y_v10"] = ve - vb; rec["bg_u10_n"] = (ub - um) / us; rec["bg_v10_n"] = (vb - vm) / vs
            rec["real_u10_n"] = (rec.u.to_numpy(float) - um) / us; rec["real_v10_n"] = (rec.v.to_numpy(float) - vm) / vs
            rec["real_innov_u10_n"] = (rec.u.to_numpy(float) - ub) / us; rec["real_innov_v10_n"] = (rec.v.to_numpy(float) - vb) / vs
            rec["meta_age_h"] = rec.age_h; rec["meta_said"] = rec.said; rec["meta_wvcq0"] = (rec.wvcq == 0).astype(float); rec["meta_lkcs"] = rec.lkcs
            targets = ["u10", "v10"]; reals = ["real_u10_n", "real_v10_n", "real_innov_u10_n", "real_innov_v10_n"]; metas = ["meta_age_h", "meta_said", "meta_wvcq0", "meta_lkcs"]
        else:
            Te = samp(e, "2m_temperature", "temperature"); Tb = samp(b, "2m_temperature", "temperature")
            ue = samp(e, "10m_u_component_of_wind", "u_component_of_wind"); ve = samp(e, "10m_v_component_of_wind", "v_component_of_wind")
            ub = samp(b, "10m_u_component_of_wind", "u_component_of_wind"); vb = samp(b, "10m_v_component_of_wind", "v_component_of_wind")
            tm, ts = scales["temperature@500hPa"]; um, us = scales["u_component_of_wind@500hPa"]; vm, vs = scales["v_component_of_wind@500hPa"]
            rec["y_T"] = Te - Tb; rec["y_u"] = ue - ub; rec["y_v"] = ve - vb
            rec["bg_T_n"] = (Tb - tm) / ts; rec["bg_u_n"] = (ub - um) / us; rec["bg_v_n"] = (vb - vm) / vs
            rec["real_T_n"] = (rec.t_k.to_numpy(float) - tm) / ts; rec["real_u_n"] = (rec.u.to_numpy(float) - um) / us; rec["real_v_n"] = (rec.v.to_numpy(float) - vm) / vs
            rec["real_innov_T_n"] = (rec.t_k.to_numpy(float) - Tb) / ts; rec["real_innov_u_n"] = (rec.u.to_numpy(float) - ub) / us; rec["real_innov_v_n"] = (rec.v.to_numpy(float) - vb) / vs
            rec["meta_age_h"] = rec.age_h; rec["meta_p_band_ge850"] = (rec.p_hpa >= 850).astype(float); rec["meta_p_band_500_850"] = ((rec.p_hpa >= 500) & (rec.p_hpa < 850)).astype(float)
            rec["meta_p_band_lt500"] = (rec.p_hpa < 500).astype(float); rec["meta_cruise"] = rec.cruise; rec["meta_pof"] = rec.pof; rec["meta_dpof"] = rec.dpof; rec["meta_rsrd"] = rec.rsrd
            rec["meta_qmat"] = rec.qmat; rec["meta_qmwn"] = rec.qmwn; rec["meta_has_T"] = rec.has_T; rec["meta_has_wind"] = rec.has_wind
            targets = ["T", "u", "v"]; reals = ["real_T_n", "real_u_n", "real_v_n", "real_innov_T_n", "real_innov_u_n", "real_innov_v_n"]
            metas = [c for c in rec.columns if c.startswith("meta_")]
    rec["lat"] = la; rec["lon"] = lo
    for k, v in _time_features(valid, la, lo).items():
        rec[k] = v
    for k, v in _h6_features(valid, la, lo, scales).items():
        rec[k] = v
    rec["cycle"] = valid; rec["source"] = source; rec["group"] = group
    rec.attrs = {"targets": targets, "reals": reals, "metas": metas}
    return rec


def run(sources=("S3q", "S4_aircft", "S4_aircar", "S5_ascatw"), fit_years=(2018, 2019), val_year=2020) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    scales = _scales(); PROXY_DIR.mkdir(parents=True, exist_ok=True)
    rows = []; per_month = []
    for source in sources:
        tabs = []
        from .audit import cycle_of_file
        cycles = sorted({cycle_of_file(f) for f in _proxy_cycles(source)})
        for c in cycles:
            try:
                t = build_table(c, source, scales, group="retrospective" if source in ("S3q", "S5_ascatw") else "strict")
            except Exception as e:  # noqa: BLE001
                print("skip", source, c, type(e).__name__, str(e)[:80]); continue
            if t is not None:
                tabs.append(t)
        if not tabs:
            rows.append({"source": source, "status": "no decoded proxy cycles"}); continue
        df = pd.concat(tabs, ignore_index=True)
        attrs = tabs[0].attrs
        fit = df.loc[df.cycle.dt.year.isin(fit_years)]; val = df.loc[df.cycle.dt.year == val_year]
        time_cols = ("sin_lat", "cos_lat", "sin_lon", "cos_lon", "sin_doy", "cos_doy", "sin_lst", "cos_lst", "sin_hod", "cos_hod")
        base_cols = [c for c in df.columns if c.startswith("bg_") or c in time_cols or c.startswith("h6_")]
        arms = {"base": base_cols, "meta": base_cols + attrs["metas"], "real": base_cols + attrs["metas"] + attrs["reals"]}
        for tgt in attrs["targets"]:
            y = f"y_{tgt}"
            tr = fit.loc[fit[y].notna()]; va = val.loc[val[y].notna()]
            res = {"source": source, "target": y, "group": "retrospective" if source in ("S3q", "S5_ascatw") else "strict(receipt<=t+30)", "n_fit": int(len(tr)), "n_val": int(len(va)),
                   "val_cycles": int(va.cycle.nunique()), "base_target_rmse_val": float(np.sqrt((va[y] ** 2).mean()))}
            preds = {}
            for arm, cols in arms.items():
                cols = [c for c in cols if c in tr.columns]
                m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50, random_state=0)
                m.fit(tr[cols].to_numpy(float), tr[y].to_numpy(float))
                pr = m.predict(va[cols].to_numpy(float)); preds[arm] = pr
                res[f"{arm}_rmse_val"] = float(np.sqrt(((va[y].to_numpy(float) - pr) ** 2).mean()))
            for arm in ("meta", "real"):
                res[f"{arm}_improvement_vs_base_pct"] = 100 * (1 - res[f"{arm}_rmse_val"] / res["base_rmse_val"])
                # monthly sign consistency of the arm's improvement over base
                mm = va.assign(res_base=(va[y].to_numpy(float) - preds["base"]) ** 2, res_arm=(va[y].to_numpy(float) - preds[arm]) ** 2).groupby(va.cycle.dt.month)[["res_base", "res_arm"]].mean()
                gain = 1 - np.sqrt(mm.res_arm / mm.res_base)
                res[f"{arm}_months_improved_of_12"] = int((gain > 0).sum()); res[f"{arm}_monthly_gain_min_pct"] = float(100 * gain.min()); res[f"{arm}_monthly_gain_max_pct"] = float(100 * gain.max())
                for mo, gval in gain.items():
                    per_month.append({"source": source, "target": y, "month": int(mo), "arm": arm, "gain_vs_base_pct": float(100 * gval)})
            rows.append(res)
        print(source, attrs["targets"], "n_fit", len(fit), "n_val", len(val), flush=True)
    out = pd.DataFrame(rows); pm = pd.DataFrame(per_month)
    out.to_csv(PROXY_DIR / "proxy.csv", index=False); pm.to_csv(PROXY_DIR / "proxy_monthly.csv", index=False)
    atomic_json(PROXY_DIR / "proxy_manifest.json", {"generated": timestamp(), "git_head": git_head(), "model": "HistGradientBoostingRegressor(max_iter=150, lr=0.05, leaves=31, min_leaf=50) — identical capacity for base/meta/real",
                                                    "fit_years": fit_years, "val_year": val_year, "targets": "ERA5 − AIFS background at the observation point (bilinear 1.5°)", "h6_features": "nearest L6/H6 token per METAR variable within 300 km + count within 300 km (raw observations, no checkpoint)"})
    return out, pm


def _proxy_cycles(source: str) -> list[str]:
    files = {"S3q": OUT / "decoded_s3q/adpupa_proxy_reports.parquet", "S4_aircar": OUT / "decoded_proxy/aircar_proxy_reports.parquet", "S4_aircft": OUT / "decoded_proxy/aircft_proxy_reports.parquet", "S5_ascatw": OUT / "decoded_proxy/ascatw_proxy_reports.parquet"}[source]
    if not files.exists():
        return []
    import re
    names = pd.read_parquet(files, columns=["file"]).file.unique()
    return [x for x in names if re.search(r"20(18|19|20)", x)]
