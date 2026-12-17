"""Drifting-buoy (NNJA ``sfcshp``) records → tokens (plan §C, switch D).

Class filter: only ``drifting_buoy`` reports of ``b2_surface.classify_s1`` (BPID present, or DB…/WDD…/7-digit call sign, or a
drifting-buoy bulletin); fixed NDBC buoys, US marine fixed stations, ships, masked platforms (MASKSTID) and the NCEP-internal
hourly buoy bulletins WITHOUT position are excluded (counted with reasons).
Time rule: obs in (t−6h, t], receipt ≤ t+30 min, verifiable receipt.  De-duplication: platform, minute; earliest receipt.
Variables (strict separation): air temperature = TMDB (012101, K) — SST1 (022043) is sea temperature and never used as air
temperature;  sea-level pressure = PMSL (010051, reduced to MSL) — PRES (010004) is station pressure and never used as MSLP.
Wind: WDIR/WSPD → u/v.  The WMO flag table 0-02-002 (TIWM) defines only bits 1–3 (certified / measured in knots / km h⁻¹);
the values seen on drifters (8, 12) are undocumented, the anemometer height (HSAWS) is absent on positioned reports and there is no
flag for platform-motion correction or wind reference frame → by default the wind is MASKED (``wind_policy="masked"``) and the
effective rate is recorded; ``wind_policy="tiwm_undocumented"`` keeps it for sensitivity only (flagged in the cache signature).
Tokens: ``common.DRIFTER_LAYOUT``; T2M/MSLP (and u/v when kept) normalised with the surface train moments, innovations against
the AIFS surface background at the buoy position.  Mobile platforms: the position is the report position at obs time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (read_range_files, DRIFTER_LAYOUT, WINDOW_H, SURFACEV, normalization, bilinear, background_fields, xyz, empty_token_block)
from ..obs_selection.b2_surface import classify_s1
from ..obs_selection.audit import select_strict
from offgrid_da.obs_time.radiosonde import wind_uv

DEFAULT_PARAMS = {"wind_policy": "masked", "classes": ["drifting_buoy"], "qm_max": 2, "t_range_K": [230.0, 330.0], "pmsl_range_Pa": [88000.0, 108000.0],
                  "dedup": "platform, minute; earliest receipt", "stream": "sfcshp",
                  "wind_note": "TIWM values 8/12 undocumented (WMO 0-02-002 defines bits 1-3 only); anemometer height and platform-motion correction unknown -> masked by default"}


def build_cycle(valid, df: pd.DataFrame | None, params: dict | None = None):
    params = {**DEFAULT_PARAMS, **(params or {})}
    valid = pd.Timestamp(valid)
    funnel = {"source": "drifter", "valid": valid.isoformat(), "params": params, "status": "ok"}
    if df is None or not len(df):
        funnel["status"] = "archive_missing"; funnel["n_raw"] = 0
        return empty_token_block("drifter"), funnel
    names = read_range_files("sfcshp", valid)                      # read range t−6h, t, t+6h by exact file name (C0+ window audit)
    sub = df.loc[df.file.isin(names)]
    funnel["n_raw"] = int(len(sub)); funnel["files"] = sorted(sub.file.unique().tolist()); funnel["read_range_files"] = names
    funnel["rows_by_file"] = {n: int((sub.file == n).sum()) for n in names}
    if sub.obs_time.notna().sum() == 0:
        funnel["status"] = "decode_failed" if len(sub) else "archive_missing"
        return empty_token_block("drifter"), funnel
    funnel["n_without_position"] = int(sub.lat.isna().sum())
    pos = sub.loc[sub.lat.notna() & sub.lon.notna()].copy()
    pos = classify_s1(pos)
    cls_counts = pos.s1_class.value_counts().to_dict(); funnel["n_by_class_before_time"] = {str(k): int(v) for k, v in cls_counts.items()}
    keep = pos.loc[pos.s1_class.isin(params["classes"])]
    funnel["n_excluded_other_classes"] = int(len(pos) - len(keep))
    age = (valid - keep.obs_time).dt.total_seconds() / 3600
    funnel["n_future_after_t"] = int((age < 0).sum()); funnel["n_outside_window_before"] = int((age > WINDOW_H).sum()); funnel["n_receipt_missing"] = int(keep.received.isna().sum())
    strict = select_strict(keep, valid)
    funnel["n_strict_receipt_le_t30"] = int(len(strict))
    for c in ("qmat", "qmwn", "qmpr"):
        if c in strict:
            bad = pd.to_numeric(strict[c], errors="coerce") >= params["qm_max"] + 1
            funnel[f"n_rejected_{c}"] = int(bad.sum()); strict = strict.loc[~bad]
    strict = strict.assign(minute=strict.obs_time.dt.floor("min")).sort_values("received").drop_duplicates(subset=["platform_id", "minute"], keep="first")
    funnel["n_after_dedup"] = int(len(strict)); funnel["n_platforms"] = int(strict.platform_id.nunique())
    # variables (strict separation of air T / SST and PMSL / PRES)
    T = pd.to_numeric(strict.t_k, errors="coerce").to_numpy(float); sst = pd.to_numeric(strict.sst_k, errors="coerce").to_numpy(float) if "sst_k" in strict else np.full(len(strict), np.nan)
    P = pd.to_numeric(strict.pmsl_pa, errors="coerce").to_numpy(float) if "pmsl_pa" in strict else np.full(len(strict), np.nan)
    PRES = pd.to_numeric(strict.pres_pa, errors="coerce").to_numpy(float) if "pres_pa" in strict else np.full(len(strict), np.nan)
    wspd = pd.to_numeric(strict.wspd, errors="coerce").to_numpy(float) if "wspd" in strict else np.full(len(strict), np.nan)
    wdir = pd.to_numeric(strict.wdir, errors="coerce").to_numpy(float) if "wdir" in strict else np.full(len(strict), np.nan)
    tiwm = pd.to_numeric(strict.tiwm, errors="coerce") if "tiwm" in strict else pd.Series(np.nan, index=strict.index)
    ok_T = np.isfinite(T) & (T >= params["t_range_K"][0]) & (T <= params["t_range_K"][1])
    ok_P = np.isfinite(P) & (P >= params["pmsl_range_Pa"][0]) & (P <= params["pmsl_range_Pa"][1])
    ok_uv = np.isfinite(wspd) & np.isfinite(wdir)
    funnel.update({"n_reports_with_air_T": int(np.isfinite(T).sum()), "n_reports_with_SST": int(np.isfinite(sst).sum()), "n_reports_with_PMSL": int(np.isfinite(P).sum()),
                   "n_reports_with_station_PRES_only": int((np.isfinite(PRES) & ~np.isfinite(P)).sum()), "n_reports_with_wind": int(ok_uv.sum()),
                   "n_air_T_out_of_range": int((np.isfinite(T) & ~ok_T).sum()), "n_pmsl_out_of_range": int((np.isfinite(P) & ~ok_P).sum()),
                   "tiwm_value_counts": {str(k): int(v) for k, v in tiwm.value_counts(dropna=False).items()},
                   "wind_effective_rate_if_tiwm_8_or_12": float((ok_uv & tiwm.isin([8, 12]).to_numpy()).sum() / max(1, ok_uv.sum())),
                   "hsaws_present": int((pd.to_numeric(strict.hsaws_m, errors="coerce").notna().sum()) if "hsaws_m" in strict else 0)})
    wind_kept = params["wind_policy"] != "masked"
    funnel["wind_policy"] = params["wind_policy"]; funnel["wind_tokens_kept"] = bool(wind_kept)
    use_uv = ok_uv & wind_kept
    keep_rows = ok_T | ok_P | use_uv
    funnel["n_tokens"] = int(keep_rows.sum())
    if not keep_rows.any():
        funnel["status"] = "empty_after_qc"
        return empty_token_block("drifter"), funnel
    idx = np.flatnonzero(keep_rows)
    la = strict.lat.to_numpy(float)[idx]; lo = strict.lon.to_numpy(float)[idx] % 360.0
    surface, _ = background_fields(valid)
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    bgT = bilinear(surface["2m_temperature"], latg, lon_, la, lo); bgP = bilinear(surface["mean_sea_level_pressure"], latg, lon_, la, lo)
    bgu = bilinear(surface["10m_u_component_of_wind"], latg, lon_, la, lo); bgv = bilinear(surface["10m_v_component_of_wind"], latg, lon_, la, lo)
    scales, _ = normalization()
    Tm, Ts = scales["2m_temperature"]; Pm, Ps = scales["mean_sea_level_pressure"]; um, us = scales["10m_u_component_of_wind"]; vm, vs = scales["10m_v_component_of_wind"]
    uu, vv = wind_uv(np.where(ok_uv, wdir, 0.0), np.where(ok_uv, wspd, 0.0))
    uu = np.where(ok_uv, uu, np.nan); vv = np.where(ok_uv, vv, np.nan)
    N = len(idx); F = len(DRIFTER_LAYOUT); X = np.zeros((N, F), dtype=np.float32)
    X[:, 0:3] = xyz(la, lo)
    X[:, 3] = ((valid - strict.obs_time.iloc[idx]).dt.total_seconds() / 3600).to_numpy() / 6.0
    X[:, 4] = ok_T[idx]; X[:, 5] = use_uv[idx]; X[:, 6] = ok_P[idx]
    X[:, 7] = tiwm.isin([8, 12]).to_numpy()[idx].astype(float)
    X[:, 8] = np.where(ok_T[idx], (T[idx] - Tm) / Ts, 0.0); X[:, 9] = np.where(ok_T[idx] & np.isfinite(bgT), (T[idx] - bgT) / Ts, 0.0)
    X[:, 10] = np.where(use_uv[idx], (uu[idx] - um) / us, 0.0); X[:, 11] = np.where(use_uv[idx], (vv[idx] - vm) / vs, 0.0)
    X[:, 12] = np.where(use_uv[idx] & np.isfinite(bgu), (uu[idx] - bgu) / us, 0.0); X[:, 13] = np.where(use_uv[idx] & np.isfinite(bgv), (vv[idx] - bgv) / vs, 0.0)
    X[:, 14] = np.where(ok_P[idx], (P[idx] - Pm) / Ps, 0.0); X[:, 15] = np.where(ok_P[idx] & np.isfinite(bgP), (P[idx] - bgP) / Ps, 0.0)
    locs = np.stack((la, lo, np.zeros(N)), -1).astype(np.float32)
    funnel.update({"n_tokens_with_T": int(ok_T[idx].sum()), "n_tokens_with_MSLP": int(ok_P[idx].sum()), "n_tokens_with_uv": int(use_uv[idx].sum()),
                   "age_h_p50_p95": [round(float(x), 2) for x in (X[:, 3] * 6)[np.argsort(X[:, 3] * 6)[[len(idx) // 2, int(0.95 * (len(idx) - 1))]]]],
                   "latency_min_p50_p95": [round(float(x), 1) for x in ((strict.received.iloc[idx] - strict.obs_time.iloc[idx]).dt.total_seconds() / 60).quantile([.5, .95])],
                   "lat_p5_p50_p95": [round(float(x), 1) for x in np.percentile(la, [5, 50, 95])], "platform_tokens_p50_p95_max": [int(x) for x in strict.iloc[idx].groupby("platform_id").size().quantile([.5, .95, 1.0])]})
    import torch
    block = {"features": torch.from_numpy(X), "mask": torch.ones(N, dtype=torch.bool), "locations": torch.from_numpy(locs), "platform_ids": strict.platform_id.iloc[idx].astype(str).tolist(),
             "obs_minutes": torch.from_numpy(((strict.obs_time.iloc[idx] - pd.Timestamp("1970-01-01")).dt.total_seconds() // 60).to_numpy(dtype="int64"))}
    return block, funnel
