"""Derived per-sample features (plan §D4 "derived", §D5.2): everything computed from the canonical / cycle views plus a named
background, a named statistics version and the operator — never stored in the data layers.

For each source a record table (numpy) with physical values, presence masks, background equivalents (operator), innovations
(value − background equivalent at t; an *asynchronous* difference whenever the report age is > 0 — flagged by ``age_h``), the
observation age and receipt latency, static fields at the points (land fraction, orography; for METAR also station height minus
grid orography) and normalised copies (``normalization="legacy_state"``: the da_12 state moments of the matching channel, which
reproduces the H6 tokens; ``"obs_moments"``: the V1 observation statistics).  Optional thinning (the C0 reference rule) is applied
here and recorded in the derived signature, never in the views.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, read_json
from .operator import state_equiv, StaticFields, PRESSURE as PRESS_LEVELS
from .io import read_background
from .views import view_path
from .metar_view import view_path as metar_path
from .stats import metar_tokens, METAR_VARS, band_of, BAND_NAMES

BAND_INDEX = {b: i for i, b in enumerate(BAND_NAMES)}

EPOCH_NAIVE = pd.Timestamp("2018-01-01T00:00:00")
EPOCH_UTC = pd.Timestamp("2018-01-01T00:00:00Z")      # cycle views of ACARS / drifters store tz-aware timestamps
ACARS_LEGACY_THIN = {"name": "c0_track_10min_50hpa_cap24", "track_minutes": 10, "pband_hpa": 50, "max_per_platform": 24}
AIRCRaft_VARS = {"T": ("T_k", 1), "U": ("u_ms", 2), "V": ("v_ms", 2)}
DRIFTER_VARS = {"T2M": ("T_k", 1), "MSLP": ("pmsl_pa", 4)}


def derived_signature(parts: dict) -> str:
    srcs = [Path(__file__), Path(__file__).with_name("operator.py"), Path(__file__).with_name("stats.py")]
    return hashlib.sha256(json.dumps({"parts": parts, "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in srcs}}, sort_keys=True).encode()).hexdigest()


def _norm(value, mean, std):
    return ((value - mean) / std).astype(np.float32)


def thin_aircraft_legacy(rec: dict) -> np.ndarray:
    """C0 reference thinning (earliest receipt first): ≤1 report per platform per 10 min per 50 hPa band, then ≤ cap per platform per cycle."""
    p = ACARS_LEGACY_THIN
    df = pd.DataFrame({"plat": rec["platform_idx"], "b10": (rec["obs_s"] // (p["track_minutes"] * 60)).astype(np.int64), "band": (rec["p_hpa"] // p["pband_hpa"]).astype(np.int64), "recv": rec["recv_s"], "i": np.arange(len(rec["obs_s"]))})
    df = df.sort_values(["recv", "i"], kind="stable").drop_duplicates(["plat", "b10", "band"])
    df = df.groupby("plat", sort=False).head(p["max_per_platform"])
    return np.sort(df["i"].to_numpy())


def metar_records(valid, static: StaticFields | None, legacy: dict, stats_obs: dict | None, normalization: str, window_h: int, include_history: bool = True) -> tuple[dict, dict]:
    """(input tokens, held-out tokens) of the METAR view: latest report per (station, variable) within the window; physical + derived."""
    z = np.load(metar_path(valid), allow_pickle=True); z = {k: z[k] for k in z.files}      # read every member once
    valid_ts = pd.Timestamp(str(z["valid_time"])); t0 = (valid_ts - EPOCH_NAIVE).total_seconds()

    def build(role_value: int) -> dict:
        ctx = (z["role"] == role_value) & ((z["alias_excluded"] == 0) if role_value == 0 else True)
        idx = np.flatnonzero(ctx)
        if not len(idx):
            return {"n": 0, "valid_time": str(z["valid_time"])}
        order = np.lexsort((z["bin"][idx], z["variable"][idx], z["station_idx"][idx])); idx = idx[order]
        key = z["station_idx"][idx].astype(np.int64) * 8 + z["variable"][idx]
        first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]
        idx = idx[first]; key = key[first]
        lat = z["lat"][idx].astype(np.float64); lon = z["lon"][idx].astype(np.float64); var = z["variable"][idx].astype(np.int8)
        # sequence (history): slot k-1 = bin k (bin 1 = most recent hour)
        n = len(idx); seq_val = np.full((n, window_h), np.nan, np.float64); seq_age = np.full((n, window_h), np.nan, np.float64); seq_mask = np.zeros((n, window_h), bool)
        allidx = np.flatnonzero(ctx if role_value == 1 else ((z["role"] == 0)))          # held-out: its records; context: incl. alias-excluded (skipped below)
        kk = z["station_idx"][allidx].astype(np.int64) * 8 + z["variable"][allidx]
        pos = np.searchsorted(key, kk)                                                        # key is sorted ascending by (station, variable)
        pos_c = np.clip(pos, 0, n - 1); found = (key[pos_c] == kk)
        b = z["bin"][allidx].astype(np.int64); okk = found & (b >= 1) & (b <= window_h)
        seq_val[pos_c[okk], b[okk] - 1] = z["value"][allidx[okk]].astype(np.float64); seq_age[pos_c[okk], b[okk] - 1] = ((t0 - z["obs_s"][allidx[okk]]) / 60.0) / 60.0; seq_mask[pos_c[okk], b[okk] - 1] = True
        latest_bin = z["bin"][idx].astype(np.int8)
        sel = np.arange(n) * window_h + (latest_bin - 1)
        assert seq_mask.ravel()[sel].all()
        values = {"value": z["value"][idx].astype(np.float32), "value_f64": z["value"][idx].astype(np.float64), "time_offset_min": ((z["obs_s"][idx].astype(np.float64) - t0) / 60.0).astype(np.float32), "variable": var, "lat": lat.astype(np.float32), "lon": (lon % 360).astype(np.float32), "elev_m": z["elev"][idx].astype(np.float32),
                  "age_h": (((t0 - z["obs_s"][idx].astype(np.float64)) / 60.0) / 60.0).astype(np.float32), "latency_min": ((z["recv_s"][idx].astype(np.float64) - z["obs_s"][idx].astype(np.float64)) / 60.0).astype(np.float32), "obs_s": z["obs_s"][idx], "recv_s": z["recv_s"][idx],
                  "quality": z["quality"][idx], "station_idx": z["station_idx"][idx].astype(np.int32), "station_table": np.asarray(z["station_id"]).astype(object),
                  "latest_bin": latest_bin, "masks": {name: var == vid for vid, name in METAR_VARS.items()}}
        if include_history:
            values.update({"history_values": seq_val, "history_age_h": seq_age, "history_mask": seq_mask})
        return {"n": n, "valid_time": str(z["valid_time"]), **values}

    return build(0), build(1)


def derive_source_records(source: str, valid, bg: np.ndarray, static: StaticFields | None, legacy: dict, stats_obs: dict | None, normalization: str, mode: str = "logp", surface_clamp_hpa: float | None = 1050.0,
                          thinning: dict | None = None, window_h: int = 6) -> dict:
    """ACARS / drifter records of the cycle view with background equivalents, innovations and normalised copies."""
    p = view_path(source, valid)
    if not p.exists():
        return {"n": 0, "status": "view_missing"}
    zz = np.load(p, allow_pickle=True); zz = {k: zz[k] for k in zz.files}          # read every member once (NpzFile re-decompresses on each access)
    if "lat" not in zz:
        return {"n": 0, "status": str(zz["status"])}
    valid_ts = pd.Timestamp(str(zz["valid_time"])); t0 = (valid_ts - EPOCH_UTC).total_seconds()
    keep = np.arange(len(zz["lat"]))
    status = str(zz["funnel"]) and __import__("json").loads(str(zz["funnel"])).get("status", "ok")
    if thinning and source == "aircraft" and thinning.get("name") == ACARS_LEGACY_THIN["name"]:
        keep = thin_aircraft_legacy(zz)
    lat = zz["lat"][keep].astype(np.float64); lon = zz["lon"][keep].astype(np.float64); vo = zz["var_ok"][keep]
    p_hpa = zz["p_hpa"][keep].astype(np.float64) if source == "aircraft" else None
    varmap = AIRCRaft_VARS if source == "aircraft" else DRIFTER_VARS
    eq = state_equiv(bg, source, lat, lon, p_hpa, mode=mode, surface_clamp_hpa=surface_clamp_hpa)
    rec = {"n": int(len(keep)), "status": status, "lat": lat.astype(np.float32), "lon": (lon % 360).astype(np.float32), "elev_m": zz["elev_m"][keep], "age_h": ((t0 - zz["obs_s"][keep]) / 3600.0).astype(np.float32),
           "latency_min": ((zz["recv_s"][keep] - zz["obs_s"][keep]) / 60.0).astype(np.float32), "obs_s": zz["obs_s"][keep], "recv_s": zz["recv_s"][keep], "platform_idx": zz["platform_idx"][keep], "platform_masked": zz["platform_masked"][zz["platform_idx"][keep]],
           "platform_id": np.array([str(zz["platform_id"][i]) for i in zz["platform_idx"][keep]], dtype=object), "var_ok": vo, "qc_flags": zz["qc_flags"][keep],
           "file_idx": zz["file_idx"][keep], "msg": zz["msg"][keep], "subset": zz["subset"][keep], "masks": {}, "values": {}, "bg_equiv": {}, "bg_valid": {}, "innov": {}, "value_normalized": {}, "innov_normalized": {}}
    if source == "aircraft":
        rec.update({"p_hpa": zz["p_hpa"][keep], "p_source_code": zz["p_source_code"][keep], "p_source_codes": np.asarray(zz["p_source_codes"]).astype(object), "pof": zz["pof"][keep], "dpof": zz["dpof"][keep]})
    else:
        rec.update({"pres_pa": zz["pres_pa"][keep], "sst_k": zz["sst_k"][keep], "tiwm": zz["tiwm"][keep], "s1_class_code": zz["s1_class_code"][keep], "s1_class_codes": np.asarray(zz["s1_class_codes"]).astype(object)})
    for var, (col, bit) in varmap.items():
        m = (vo & bit) > 0
        v = np.where(m, zz[col][keep].astype(np.float64), np.nan)
        rec["masks"][var] = m; rec["values"][var] = v.astype(np.float32)
        e = eq[var]
        rec["bg_equiv"][var] = np.where(m, e["value"], np.nan).astype(np.float32); rec["bg_valid"][var] = m & e["valid"]
        rec["innov"][var] = np.where(m & e["valid"], v - e["value"], np.nan).astype(np.float32)
        # normalisation scales PER RECORD: legacy_state = da_12 state moments of the record's nearest pressure level (C0 convention);
        # obs_moments = V1 statistics of the record's pressure band (aircraft) or variable (others)
        n = len(v)
        if normalization == "legacy_state":
            if source == "aircraft":
                li = np.abs(p_hpa[:, None] - PRESS_LEVELS[None, :]).argmin(1); lv = [int(PRESS_LEVELS[k]) for k in li]
                name = {"T": "temperature", "U": "u_component_of_wind", "V": "v_component_of_wind"}[var]
                means = np.array([legacy[f"{name}@{l}hPa"][0] for l in lv]); stds = np.array([legacy[f"{name}@{l}hPa"][1] for l in lv])
            else:
                mean, std = legacy[{"T2M": "2m_temperature", "MSLP": "mean_sea_level_pressure"}[var]]; means = np.full(n, mean); stds = np.full(n, std)
        else:
            means = np.zeros(n); stds = np.ones(n)
            if source == "aircraft":
                for b in BAND_NAMES:
                    sb = band_of(p_hpa) == BAND_INDEX[b]
                    if sb.any():
                        st = stats_obs["keys"].get(f"{source}/{var}/{b}", {}).get("value") if stats_obs else None
                        if st and st.get("n"):
                            means[sb] = st["mean"]; stds[sb] = st["std"]
            else:
                st = stats_obs["keys"].get(f"{source}/{var}", {}).get("value") if stats_obs else None
                if st and st.get("n"):
                    means[:] = st["mean"]; stds[:] = st["std"]
        rec["value_normalized"][var] = ((np.where(m, v, 0.0) - means) / stds).astype(np.float32); rec["innov_normalized"][var] = (np.nan_to_num(rec["innov"][var], nan=0.0) / stds).astype(np.float32)
    if static is not None:
        rec["land_fraction"] = static.land_fraction_at(lat, lon)[0].astype(np.float32); rec["orography_m"] = static.orography_at(lat, lon)[0].astype(np.float32)
    # innovation semantics: value − background valid at t; for every record with age > 0 this is an ASYNCHRONOUS difference (flagged), only age == 0 is a same-time innovation
    rec["bg_valid_time"] = np.array(valid_ts.isoformat()); rec["innov_same_time"] = (rec["age_h"] == 0); rec["innovation_kind"] = "value - background(t); asynchronous_difference where age_h > 0"
    # P3: explicit vertical-interpolation flags (see operator.INTERP_NAMES) and the "possibly underground" flag for aircraft
    rec["interp_code"] = {var: eq[var].get("interp_code", np.full(n, 3, np.int8)).astype(np.int8) for var in varmap}
    if source == "aircraft":
        orog = static.orography_at(lat, lon)[0] if static is not None else np.full(n, np.nan)
        rec["p_gt_1000"] = (p_hpa > 1000.0)
        rec["below_orography"] = np.isfinite(zz["ialt_m"][keep].astype(np.float64)) & (zz["ialt_m"][keep].astype(np.float64) < orog)   # IALT altitude below the 1.5-deg model orography
        rec["orography_m"] = orog.astype(np.float32)
    return rec


def band_name(p: float) -> str:
    return "p<300" if p < 300 else "300-500" if p < 500 else "500-700" if p < 700 else "700-850" if p < 850 else ">=850"


def derive_metar_tokens(tokens: dict, bg: np.ndarray, static: StaticFields | None, legacy: dict, stats_obs: dict | None, normalization: str) -> dict:
    """Background equivalents / innovations / normalisation for METAR tokens (one per station × variable)."""
    if not tokens.get("n"):
        return tokens
    n = tokens["n"]; var = tokens["variable"]
    eq = state_equiv(bg, "metar", tokens["lat"].astype(np.float64), tokens["lon"].astype(np.float64))
    out = dict(tokens)
    out["bg_equiv"] = np.full(n, np.nan, np.float32); out["bg_valid"] = np.zeros(n, bool); out["innov"] = np.full(n, np.nan, np.float32); out["value_normalized"] = np.zeros(n, np.float32); out["innov_normalized"] = np.zeros(n, np.float32)
    out["bg_supported"] = np.ones(n, bool)
    for vid, name in METAR_VARS.items():
        m = var == vid
        if not m.any():
            continue
        e = eq[name]
        out["bg_supported"][m] = e["supported"]
        if e["supported"]:
            out["bg_equiv"][m] = e["value"][m]; out["bg_valid"][m] = e["valid"][m]; out["innov"][m] = tokens["value"][m] - e["value"][m]
        if normalization == "legacy_state":
            mean, std = legacy[{"T2M": "2m_temperature", "U10": "10m_u_component_of_wind", "V10": "10m_v_component_of_wind", "Td": "2m_temperature", "MSLP": "mean_sea_level_pressure"}[name]]
        else:
            st = stats_obs["keys"].get(f"metar/{name}", {}).get("value") if stats_obs else None
            mean, std = (st["mean"], st["std"]) if st and st.get("n") else (0.0, 1.0)
        out["value_normalized"][m] = _norm(tokens["value"][m], mean, std); out["innov_normalized"][m] = _norm(np.nan_to_num(out["innov"][m], nan=0.0), 0.0, std)
    out["bg_valid_time"] = np.array(str(tokens["valid_time"]))
    out["innov_same_time"] = tokens["age_h"] == 0; out["innovation_kind"] = "value - background(t); asynchronous_difference where age_h > 0"
    if static is not None:
        out["land_fraction"] = static.land_fraction_at(tokens["lat"].astype(np.float64), tokens["lon"].astype(np.float64))[0].astype(np.float32)
        orog = static.orography_at(tokens["lat"].astype(np.float64), tokens["lon"].astype(np.float64))[0]
        out["orography_m"] = orog.astype(np.float32); out["elev_minus_orography_m"] = (tokens["elev_m"] - orog).astype(np.float32)
    if "history_values" in tokens:
        hv = tokens["history_values"]
        hn = np.zeros_like(hv, dtype=np.float32)
        for vid, name in METAR_VARS.items():
            if normalization == "legacy_state":
                mean, std = legacy[{"T2M": "2m_temperature", "U10": "10m_u_component_of_wind", "V10": "10m_v_component_of_wind", "Td": "2m_temperature", "MSLP": "mean_sea_level_pressure"}[name]]
            else:
                st = stats_obs["keys"].get(f"metar/{name}", {}).get("value") if stats_obs else None
                mean, std = (st["mean"], st["std"]) if st and st.get("n") else (0.0, 1.0)
            m = var == vid
            hn[m] = ((hv[m] - mean) / std).astype(np.float32)                    # float64 arithmetic then cast (production builder convention)
        out["history_values_normalized"] = np.where(tokens["history_mask"], hn, 0.0).astype(np.float32)
    return out
