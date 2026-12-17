"""ACARS (NNJA ``aircar``) records → tokens (plan §C, switch A).

QC chain (every stage counted in the funnel, rejections carry a reason):
  1. time rule: obs in (t−6h, t], receipt ≤ t+30 min, receipt verifiable (``b2_aircraft.qc``; shared with the B2 audit);
  2. range filters: T in [180, 340] K, wspd ≤ 130 m/s, |lat| ≤ 90, finite position;
  3. height rule: only IALT (010070, pressure altitude in metres) is populated for ACARS → standard-atmosphere pressure with the
     ``ialt_std_atm`` flag; PRLC direct pressure would take precedence; HMSL/HEIT (undocumented reference) are never used;
  4. quality marks QMAT/QMWN (SDMEDIT 033193/033195; mostly absent for ACARS): marks ≥ 3 rejected;
  5. de-duplication: same platform, minute, 0.001° → earliest receipt (first transmission wins; corrections never substitute);
  6. track thinning: ≤1 report per platform per 10 min per 50 hPa band (earliest receipt) + per-platform cap per cycle;
  7. turbulence codes (011031 DGOT …) are never read as wind; wind = WDIR/WSPD → u = −s·sin(dir), v = −s·cos(dir).
Tokens: ``common.ACARS_LAYOUT``; T/u/v normalised with the nearest pressure-level train moments, innovations against the AIFS
background at the report point and level.  No METAR station is involved, so held-out-station leakage does not apply.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import (read_range_files, ACARS_LAYOUT, LAYOUTS, WINDOW_H, LEVELV, PRESS_LEVELS, normalization, nearest_level, bilinear, background_fields, xyz, empty_token_block)
from ..obs_selection.b2_aircraft import qc as _qc, CROSS_STREAM_THRESH

DEFAULT_PARAMS = {"thin": "track_10min", "pband_hpa": 50, "max_per_platform": 24, "qm_max": 2, "t_range_K": [180.0, 340.0], "wspd_max": 130.0,
                  "height_sources": ["prlc_direct", "ialt_std_atm"], "stream": "aircar", "cross_stream": "not applicable (aircar only; AMDAR excluded by design)",
                  "dedup": "platform, minute, 0.001 deg; earliest receipt", "wind": "u=-s*sin(dir), v=-s*cos(dir)"}


def build_cycle(valid, df: pd.DataFrame | None, params: dict | None = None):
    """Returns (token_block, funnel).  ``df`` = decoded aircar rows of ALL cycles (filtered by file stamp here). or None."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    valid = pd.Timestamp(valid)
    funnel = {"source": "aircraft", "valid": valid.isoformat(), "params": params, "status": "ok"}
    if df is None or not len(df):
        funnel["status"] = "archive_missing"; funnel["n_raw"] = 0
        return empty_token_block("aircraft"), funnel
    names = read_range_files("aircar", valid)                      # read range t−6h, t, t+6h by exact file name (C0+ window audit)
    sub = df.loc[df.file.isin(names)]
    funnel["n_raw"] = int(len(sub)); funnel["files"] = sorted(sub.file.unique().tolist()); funnel["read_range_files"] = names
    funnel["rows_by_file"] = {n: int((sub.file == n).sum()) for n in names}
    if sub.obs_time.notna().sum() == 0:
        funnel["status"] = "decode_failed" if len(sub) else "archive_missing"
        return empty_token_block("aircraft"), funnel
    age = (valid - sub.obs_time).dt.total_seconds() / 3600
    funnel["n_future_after_t"] = int((age < 0).sum()); funnel["n_outside_window_before"] = int((age > WINDOW_H).sum())
    funnel["n_receipt_missing"] = int(sub.received.isna().sum())
    q, st = _qc(sub, valid)
    funnel.update({"n_positioned_valid_range": st["n_positioned_valid_range"], "n_strict_receipt_le_t30": st["n_strict_before_dedup"], "n_after_dedup": st["n_after_dedup"],
                   "n_dropped_height_unusable": st["n_dropped_unknown_ref_height_hmsl_heit"], "p_source_counts": st["p_source_counts"]})
    # quality marks
    for c in ("qmat", "qmwn"):
        if c in q:
            v = pd.to_numeric(q[c], errors="coerce"); bad = v >= params["qm_max"] + 1
            funnel[f"n_rejected_{c}"] = int(bad.sum()); q = q.loc[~bad]
    # track thinning + per-platform cap (earliest receipt)
    q = q.assign(b10=q.obs_time.dt.floor("10min"), pband=(q.p_hpa // params["pband_hpa"]).astype(int)).sort_values("received")
    n_before_thin = int(len(q))
    q = q.drop_duplicates(subset=["platform_id", "b10", "pband"], keep="first")
    funnel["n_after_track_thinning"] = int(len(q)); funnel["n_dropped_track_thinning"] = n_before_thin - len(q)
    cap = int(params["max_per_platform"])
    q = q.groupby("platform_id", sort=False).head(cap)
    funnel["n_after_platform_cap"] = int(len(q)); funnel["n_dropped_platform_cap"] = funnel["n_after_track_thinning"] - len(q)
    funnel["n_platforms"] = int(q.platform_id.nunique())
    if q.empty:
        funnel["status"] = "empty_after_qc"
        return empty_token_block("aircraft"), funnel
    # values, levels, background
    scales, _ = normalization()
    la = q.lat.to_numpy(float); lo = q.lon.to_numpy(float) % 360.0; p = q.p_hpa.to_numpy(float); li = nearest_level(p)
    T = pd.to_numeric(q.t_k, errors="coerce").to_numpy(float); wspd = pd.to_numeric(q.wspd, errors="coerce").to_numpy(float); wdir = pd.to_numeric(q.wdir, errors="coerce").to_numpy(float)
    ok_uv = np.isfinite(wspd) & np.isfinite(wdir)
    u = np.where(ok_uv, -wspd * np.sin(np.deg2rad(np.where(ok_uv, wdir, 0.))), np.nan); v = np.where(ok_uv, -wspd * np.cos(np.deg2rad(np.where(ok_uv, wdir, 0.))), np.nan)
    ok_T = np.isfinite(T)
    funnel["n_valid_T"] = int(ok_T.sum()); funnel["n_valid_uv"] = int(ok_uv.sum())
    if not (ok_T.any() or ok_uv.any()):
        funnel["status"] = "empty_after_qc"
        return empty_token_block("aircraft"), funnel
    surface, level = background_fields(valid)
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    bgT = np.full(len(q), np.nan); bgu = np.full(len(q), np.nan); bgv = np.full(len(q), np.nan)
    for k in np.unique(li):
        m = li == k
        bgT[m] = bilinear(level["temperature"][k], latg, lon_, la[m], lo[m]); bgu[m] = bilinear(level["u_component_of_wind"][k], latg, lon_, la[m], lo[m]); bgv[m] = bilinear(level["v_component_of_wind"][k], latg, lon_, la[m], lo[m])
    lev = [int(PRESS_LEVELS[k]) for k in li]
    Tm = np.array([scales[f"temperature@{l}hPa"][0] for l in lev]); Ts = np.array([scales[f"temperature@{l}hPa"][1] for l in lev])
    um = np.array([scales[f"u_component_of_wind@{l}hPa"][0] for l in lev]); us = np.array([scales[f"u_component_of_wind@{l}hPa"][1] for l in lev])
    vm = np.array([scales[f"v_component_of_wind@{l}hPa"][0] for l in lev]); vs = np.array([scales[f"v_component_of_wind@{l}hPa"][1] for l in lev])
    good = np.isfinite(bgT) | np.isfinite(bgu)
    N = len(q); F = len(ACARS_LAYOUT); X = np.zeros((N, F), dtype=np.float32)
    X[:, 0] = (np.log(p) - np.log(500.0)) / np.log(2.0)
    X[:, 1:4] = xyz(la, lo)
    X[:, 4] = ((valid - q.obs_time).dt.total_seconds() / 3600).to_numpy() / 6.0
    X[:, 5] = (q.p_source.to_numpy() == "prlc_direct").astype(float)
    X[:, 6] = p >= 850; X[:, 7] = (p >= 500) & (p < 850); X[:, 8] = p < 500
    X[:, 9] = (p < 700).astype(float)
    X[:, 10] = ok_T.astype(float); X[:, 11] = ok_uv.astype(float)
    Tn = np.where(ok_T, (T - Tm) / Ts, 0.0); un = np.where(ok_uv, (u - um) / us, 0.0); vn = np.where(ok_uv, (v - vm) / vs, 0.0)
    X[:, 12] = Tn; X[:, 14] = un; X[:, 15] = vn
    X[:, 13] = np.where(ok_T & np.isfinite(bgT), (T - bgT) / Ts, 0.0)
    X[:, 16] = np.where(ok_uv & np.isfinite(bgu), (u - bgu) / us, 0.0); X[:, 17] = np.where(ok_uv & np.isfinite(bgv), (v - bgv) / vs, 0.0)
    locs = np.stack((la, lo, np.zeros(N)), -1).astype(np.float32)
    funnel.update({"n_tokens": int(N), "n_tokens_with_T": int(ok_T.sum()), "n_tokens_with_uv": int(ok_uv.sum()), "n_tokens_with_both": int((ok_T & ok_uv).sum()),
                   "n_tokens_with_finite_bg": int(good.sum()), "frac_cruise": float(X[:, 9].mean()), "p_hpa_p10_p50_p90": [round(float(x), 1) for x in np.percentile(p, [10, 50, 90])],
                   "age_h_p50": float(np.median(X[:, 4] * 6)), "latency_min_p50_p95": [round(float(x), 1) for x in ((q.received - q.obs_time).dt.total_seconds() / 60).quantile([.5, .95])],
                   "platform_tokens_p50_p95_max": [int(x) for x in q.groupby("platform_id").size().quantile([.5, .95, 1.0])]})
    import torch
    block = {"features": torch.from_numpy(X), "mask": torch.ones(N, dtype=torch.bool), "locations": torch.from_numpy(locs), "platform_ids": q.platform_id.astype(str).tolist(),
             "obs_minutes": torch.from_numpy(((q.obs_time - pd.Timestamp("1970-01-01")).dt.total_seconds() // 60).to_numpy(dtype="int64")),
             "pbands": torch.from_numpy(q.pband.to_numpy(dtype="int64"))}
    return block, funnel
