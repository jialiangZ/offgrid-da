"""D6 — reference adapters for the C0+ additional-source tokens (1000 km radius; A nearest-neighbour K48, D K24 policies live in the
model, not here).  ``legacy_source_tokens`` rebuilds the C0 18-dim ACARS / 16-dim drifter token block from the V1 canonical records
using the **historical** conventions (closed lower bound ``obs ≤ t−6 h`` inclusive, C0 track thinning / platform cap, nearest
pressure level, state-moment normalisation, innovation against the t background at the nearest level) so that a fixed sample can be
compared with the frozen C0+ cache (``outputs/obs_selection_h6/c0/cache/<source>/<signature>/``).  ``compare_with_c0plus`` reports,
per cycle, token counts under both conventions and the feature-wise agreement of the matched tokens; the residual differences are the
itemised V1 changes (open lower bound, masked-platform key, variable-level QC, log-p operator).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, read_json, stamp_of
from .views import build_view
from .operator import PRESSURE, bilinear, LEVEL_CH
from .features import thin_aircraft_legacy
from .stats import legacy_moments
from .io import read_background
from .canonical import V_T, V_UV, V_PMSL

C0_CACHE = ROOT / "outputs/obs_selection_h6/c0/cache"
C0PLUS_SIGNATURES = {"aircraft": "f5c9ecdd1810e4ecf4adbc4370bda588e37d72e5341ec98e588b7d245ccd96cb", "drifter": "bdafd6c52944a11a2f67cab2e79534af9a87650fb5d0bf378d536264f7aaeb53"}
EPOCH1970_S = int((pd.Timestamp("2018-01-01T00:00:00Z") - pd.Timestamp("1970-01-01T00:00:00Z")).total_seconds())
ACARS_LAYOUT = ["logp", "x", "y", "z", "age_h", "p_direct", "band_ge850", "band_500_850", "band_lt500", "cruise", "has_T", "has_uv", "T_n", "innov_T_n", "u_n", "v_n", "innov_u_n", "innov_v_n"]
DRIFTER_LAYOUT = ["x", "y", "z", "age_h", "has_T", "has_uv", "has_MSLP", "tiwm_undocumented", "T_n", "innov_T_n", "u_n", "v_n", "innov_u_n", "innov_v_n", "MSLP_n", "innov_MSLP_n"]


def _xyz(lat, lon):
    la = np.deg2rad(np.asarray(lat, float)); lo = np.deg2rad(np.asarray(lon, float) % 360.0)
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)


def legacy_source_tokens(source: str, valid, lower_bound: str = "closed", thin: bool = True) -> dict:
    """C0-layout token block from V1 records (historical conventions).  ``features`` [N, F] float32, ``locations`` [N, 3] (lat, lon, 0)."""
    valid = pd.Timestamp(valid).tz_localize("UTC")
    arr, funnel = build_view(source, valid, lower_bound=lower_bound)
    if "lat" not in arr:
        return {"features": np.zeros((0, len(ACARS_LAYOUT if source == "aircraft" else DRIFTER_LAYOUT)), np.float32), "locations": np.zeros((0, 3), np.float32), "platform_ids": [], "obs_minutes": np.zeros(0, np.int64), "p_hpa": np.zeros(0), "funnel": funnel}
    bg = read_background(valid).astype(np.float64); legacy = legacy_moments()
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    la = arr["lat"]; lo = arr["lon"] % 360.0
    if source == "aircraft":
        keep = thin_aircraft_legacy(arr) if thin else np.arange(len(la))
        la = la[keep]; lo = lo[keep]; p = arr["p_hpa"][keep].astype(np.float64); vo = arr["var_ok"][keep]; age_h = (-arr["obs_s"][keep].astype(np.float64) + (valid - pd.Timestamp("2018-01-01T00:00:00Z")).total_seconds()) / 3600.0
        ok_T = (vo & V_T) > 0; ok_uv = (vo & V_UV) > 0
        li = np.abs(p[:, None] - PRESSURE[None, :]).argmin(1)
        T = arr["T_k"][keep].astype(np.float64); u = arr["u_ms"][keep].astype(np.float64); v = arr["v_ms"][keep].astype(np.float64)
        bgT = np.full(len(p), np.nan); bgu = np.full(len(p), np.nan); bgv = np.full(len(p), np.nan)
        for k in np.unique(li):
            m = li == k
            bgT[m] = bilinear(bg[LEVEL_CH["temperature"][int(PRESSURE[k])]], la[m], lo[m], latg, lon_)[0]; bgu[m] = bilinear(bg[LEVEL_CH["u_component_of_wind"][int(PRESSURE[k])]], la[m], lo[m], latg, lon_)[0]; bgv[m] = bilinear(bg[LEVEL_CH["v_component_of_wind"][int(PRESSURE[k])]], la[m], lo[m], latg, lon_)[0]
        lev = [int(PRESSURE[k]) for k in li]
        Tm = np.array([legacy[f"temperature@{l}hPa"][0] for l in lev]); Ts = np.array([legacy[f"temperature@{l}hPa"][1] for l in lev])
        um = np.array([legacy[f"u_component_of_wind@{l}hPa"][0] for l in lev]); us = np.array([legacy[f"u_component_of_wind@{l}hPa"][1] for l in lev])
        vm = np.array([legacy[f"v_component_of_wind@{l}hPa"][0] for l in lev]); vs = np.array([legacy[f"v_component_of_wind@{l}hPa"][1] for l in lev])
        N = len(p); X = np.zeros((N, 18), np.float32)
        X[:, 0] = (np.log(p) - np.log(500.0)) / np.log(2.0); X[:, 1:4] = _xyz(la, lo); X[:, 4] = age_h / 6.0; X[:, 5] = (arr["p_source_code"][keep] == 0).astype(float)          # 0 = prlc_direct
        X[:, 6] = p >= 850; X[:, 7] = (p >= 500) & (p < 850); X[:, 8] = p < 500; X[:, 9] = (p < 700).astype(float); X[:, 10] = ok_T.astype(float); X[:, 11] = ok_uv.astype(float)
        X[:, 12] = np.where(ok_T, (T - Tm) / Ts, 0.0); X[:, 14] = np.where(ok_uv, (u - um) / us, 0.0); X[:, 15] = np.where(ok_uv, (v - vm) / vs, 0.0)
        X[:, 13] = np.where(ok_T & np.isfinite(bgT), (T - bgT) / Ts, 0.0); X[:, 16] = np.where(ok_uv & np.isfinite(bgu), (u - bgu) / us, 0.0); X[:, 17] = np.where(ok_uv & np.isfinite(bgv), (v - bgv) / vs, 0.0)
        locs = np.stack((la, lo, np.zeros(N)), -1).astype(np.float32); pids = [str(arr["platform_id"][i]) for i in arr["platform_idx"][keep]]      # platform table lookup
        mins = ((arr["obs_s"][keep] + EPOCH1970_S) // 60).astype(np.int64)
        return {"features": X, "locations": locs, "platform_ids": pids, "obs_minutes": mins, "p_hpa": p, "funnel": funnel, "n_before_thinning": int(len(arr["lat"]))}
    # drifter (wind masked by decision → has_uv = 0, wind dims 0)
    vo = arr["var_ok"]; ok_T = (vo & V_T) > 0; ok_P = (vo & V_PMSL) > 0
    age_h = (-arr["obs_s"].astype(np.float64) + (valid - pd.Timestamp("2018-01-01T00:00:00Z")).total_seconds()) / 3600.0
    bgT = bilinear(bg[2], la, lo, latg, lon_)[0]; bgP = bilinear(bg[3], la, lo, latg, lon_)[0]
    Tm, Ts = legacy["2m_temperature"]; Pm, Ps = legacy["mean_sea_level_pressure"]
    T = arr["T_k"].astype(np.float64); P = arr["pmsl_pa"].astype(np.float64)
    N = len(la); X = np.zeros((N, 16), np.float32)
    X[:, 0:3] = _xyz(la, lo); X[:, 3] = age_h / 6.0; X[:, 4] = ok_T.astype(float); X[:, 5] = 0.0; X[:, 6] = ok_P.astype(float); X[:, 7] = np.isin(arr["tiwm"], [8, 12]).astype(float)
    X[:, 8] = np.where(ok_T, (T - Tm) / Ts, 0.0); X[:, 9] = np.where(ok_T & np.isfinite(bgT), (T - bgT) / Ts, 0.0)
    X[:, 14] = np.where(ok_P, (P - Pm) / Ps, 0.0); X[:, 15] = np.where(ok_P & np.isfinite(bgP), (P - bgP) / Ps, 0.0)
    locs = np.stack((la, lo, np.zeros(N)), -1).astype(np.float32); pids = [str(arr["platform_id"][i]) for i in arr["platform_idx"]]
    return {"features": X, "locations": locs, "platform_ids": pids, "obs_minutes": ((arr["obs_s"] + EPOCH1970_S) // 60).astype(np.int64), "p_hpa": np.full(N, np.nan), "funnel": funnel, "n_before_thinning": N}


def compare_with_c0plus(source: str, valid) -> dict:
    """Token-count and feature agreement of the V1-built historical block with the frozen C0+ cache of the same cycle."""
    import torch
    valid = pd.Timestamp(valid)
    sig = C0PLUS_SIGNATURES[source]
    p = C0_CACHE / source / sig / (stamp_of(valid) + ".pt")
    if not p.exists():
        return {"valid": stamp_of(valid), "source": source, "status": "c0plus cache absent"}
    c = torch.load(p, weights_only=False)
    old = {"features": c["features"].numpy(), "platform_ids": list(c["platform_ids"]), "obs_minutes": c["obs_minutes"].numpy().astype(np.int64), "pbands": c.get("pbands").numpy().astype(np.int64) if c.get("pbands") is not None else None,
           "locations": c["locations"].numpy()}
    new = legacy_source_tokens(source, valid, lower_bound="closed", thin=True)
    new_open = legacy_source_tokens(source, valid, lower_bound="open", thin=True) if source == "aircraft" else None
    def key(plat, mins, pb, locs):
        # masked platform ids are shared by many buoys → those carry the rounded position as well
        return [(str(a), int(b), int(pb[i]) if pb is not None else 0, round(float(locs[i][0]), 1) if str(a) in ("MASKSTID", "None") else None, round(float(locs[i][1]), 1) if str(a) in ("MASKSTID", "None") else None)
                for i, (a, b) in enumerate(zip(plat, mins))]
    k_old = key(old["platform_ids"], old["obs_minutes"], old.get("pbands"), old["locations"]); k_new = key(new["platform_ids"], new["obs_minutes"], (new["p_hpa"] // 50).astype(np.int64) if source == "aircraft" else None, new["locations"])
    idx_old = {k: i for i, k in enumerate(k_old)}; idx_new = {}
    for i, k in enumerate(k_new):
        idx_new.setdefault(k, []).append(i)
    matched = [(i, idx_new[k][0]) for k, i in idx_old.items() if k in idx_new]
    diffs = {}; exact = small = large = 0
    if matched:
        io = np.array([m[0] for m in matched]); in_ = np.array([m[1] for m in matched])
        d = np.abs(old["features"][io] - new["features"][in_])
        mx = d.max(1); exact = int((mx < 1e-4).sum()); small = int(((mx >= 1e-4) & (mx < 0.05)).sum()); large = int((mx >= 0.05).sum())
        diffs = {name: {"max": float(d[:, j].max()), "p99": float(np.percentile(d[:, j], 99)), "frac_exact": float((d[:, j] < 1e-4).mean())} for j, name in enumerate(ACARS_LAYOUT if source == "aircraft" else DRIFTER_LAYOUT)}
    return {"valid": stamp_of(valid), "source": source, "c0plus_tokens": int(len(k_old)), "v1_closed_thinned_tokens": int(len(k_new)), "v1_open_thinned_tokens": int(len(new_open["features"])) if new_open else None,
            "v1_records_before_thinning": int(new["n_before_thinning"]), "matched_tokens": len(matched), "unmatched_c0plus": int(len(k_old) - len(matched)), "unmatched_v1": int(len(k_new) - len(matched)),
            "matched_feature_exact": exact, "matched_feature_small_diff": small, "matched_feature_large_diff": large, "feature_diff": diffs, "c0plus_funnel_status": c["funnel"].get("status"), "v1_funnel_status": new["funnel"].get("status"),
            "v1_masked_platform_records": int(new["funnel"].get("n_platforms_masked", 0)), "c0plus_n_platforms": int(c["funnel"].get("n_platforms", 0))}
