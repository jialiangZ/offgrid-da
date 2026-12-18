"""Canonical record layer (plan §D4): one parquet per NNJA object holding **every** decoded report in physical units with
explicit presence masks and a report-level QC status.  Nothing here depends on a cycle, a model, a normalisation or a neighbour
policy; the per-cycle views (``views.py``) apply the window / receipt rule and de-duplication on top.

Common columns (both streams)

  source_id, file, msg, subset       locator of the report inside the raw object (``report_id`` = ``source_id:file:msg:subset``)
  platform_id, platform_masked       platform identifier (aircar: ACID → ACRN → RPID; sfcshp: BPID → SHPC → RPID); masked when the
                                     archive hides it (MASKSTID) or none is present — masked platforms are never treated as one station
  lat, lon                           degrees, lon in [0, 360);  elev_m (sfcshp SELV; NaN for aircraft)
  obs_time, received, rcts           UTC; ``receipt_verifiable`` = receipt time present
  qc_flags                           bit mask of report-level findings (see ``FLAGS``); ``REJECT`` bits exclude the report from every
                                     strict view, the other bits only annotate it
  var_ok                             bit mask of usable variables (``VAR``): T (bit 0), u/v (bit 1), PMSL (bit 2)
  T_k, wdir_deg, wspd_ms, u_ms, v_ms  air temperature (TMDB), meteorological 'from' direction, speed, u = −s·sin(dir), v = −s·cos(dir)
  revision / redistribution flags    rsrd, exprsrd_h, bbb, corn (kept for audit; never used to substitute a late correction)

aircar additionally: prlc_pa (direct pressure), ialt_m / flvl_m / flvlst_m / psal_m (pressure altitudes), hmsl_m / heit_m (undocumented
reference — never used), p_hpa + p_source (direct pressure first, else standard atmosphere from a pressure altitude), pof / dpof
(phase of flight), qmat / qmwn / qmdd (quality marks), td_k / mixr / rehu (trace only).
sfcshp additionally: s1_class (``b2_surface.classify_s1``; only ``drifting_buoy`` enters the dataset), buhd / shpc / bpid / pcat /
itso / tost / tiwm / hsaws_m, pres_pa (station pressure — never used as MSLP), pmsl_pa (PMSL), sst_k (sea temperature — never used
as air temperature), qmat / qmwn / qmpr / qmdd / qmst.

Units: K, m/s, Pa, m, degrees, UTC.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import canonical_path, atomic_json, timestamp, git_head, sha256_file, read_json

# report-level QC flags
F_NOTIME = 1        # obs_time missing
F_BADPOS = 2        # lat/lon missing or |lat| > 90
F_NO_HEIGHT = 32    # aircar: no direct pressure and no pressure altitude → level unknown
F_QM = 64           # quality mark ≥ 3 on a used variable (QMAT / QMWN / QMPR)
F_CLASS = 128       # sfcshp: not a drifting buoy (fixed buoy, ship, masked, other)
F_NORECEIPT = 256   # receipt time missing / not verifiable → never a strict input (annotation, not a QC rejection)
F_PID_MASKED = 512  # platform identifier masked / absent
REJECT = F_NOTIME | F_BADPOS | F_NO_HEIGHT | F_QM | F_CLASS
# variable-level validity bits
V_T, V_UV, V_PMSL = 1, 2, 4
QM_MAX = 2          # marks ≥ 3 are rejected (as in C0 / B2)
T_RANGE_AIRCAR = (180.0, 340.0)
T_RANGE_SFCSHIP = (230.0, 330.0)
WSPD_MAX_AIRCAR = 130.0; WSPD_MAX_SFCSHIP = 100.0
PMSL_RANGE = (88000.0, 108000.0)
G0 = 9.80665

SCHEMA_VERSION = "dataset_v1.canonical/2"   # 2: decode_surface reads 005001/006001 positions; IOB drifting-buoy classification (v1.0.1)


def std_atm_pressure_hpa(height_m) -> float:
    """ISA (same function as ``obs_selection.ingest.std_atm_pressure_hpa``): pressure-altitude metres → hPa, clamped to 20 km."""
    h = max(0.0, min(float(height_m), 20000.0))
    return 1013.25 * (1.0 - 2.25577e-5 * h) ** 5.25588


def _col(df: pd.DataFrame, name: str, dtype=float) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype(dtype)
    return pd.Series(np.nan, index=df.index, dtype=dtype)


def _strcol(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name].astype(object).where(df[name].notna(), None)
    return pd.Series([None] * len(df), index=df.index, dtype=object)


def wind_uv(wdir, wspd):
    """Meteorological 'from' direction (deg) and speed (m/s) → u eastward, v northward (NaN where either is missing)."""
    a = np.deg2rad(np.asarray(wdir, dtype=float)); s = np.asarray(wspd, dtype=float)
    ok = np.isfinite(a) & np.isfinite(s) & (s >= 0)
    with np.errstate(invalid="ignore"):
        u = np.where(ok, -s * np.sin(a), np.nan); v = np.where(ok, -s * np.cos(a), np.nan)
    return u, v


def _pid_str(s: pd.Series) -> pd.Series:
    """Platform identifiers as str or None (the decoders may emit numbers for RPID / BPID)."""
    def f(x):
        if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NA:
            return None
        x = str(x).strip()
        return x or None
    return pd.Series([f(x) for x in s.tolist()], index=s.index, dtype=object)


def _utc(series: pd.Series) -> pd.Series:
    t = pd.to_datetime(series, errors="coerce")
    return t.dt.tz_localize("UTC") if t.dt.tz is None else t.dt.tz_convert("UTC")


def _base(df: pd.DataFrame, source_id: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["source_id"] = source_id
    out["file"] = df["file"].astype(object)
    out["msg"] = df["msg"].astype("int32"); out["subset"] = df["subset"].astype("int32")
    out["report_id"] = source_id + ":" + out["file"].astype(str) + ":" + out["msg"].astype(str) + ":" + out["subset"].astype(str)
    out["lat"] = _col(df, "lat"); out["lon"] = _col(df, "lon") % 360.0
    out["obs_time"] = _utc(df["obs_time"]); out["received"] = _utc(df["received"])
    out["rcts"] = pd.to_numeric(df.get("rcts"), errors="coerce").astype("Int16") if "rcts" in df.columns else pd.Series(pd.NA, index=df.index, dtype="Int16")
    out["receipt_verifiable"] = out["received"].notna().to_numpy()
    for c in ("rsrd", "exprsrd_h", "corn"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32") if c in df.columns else pd.Series(pd.NA, index=df.index, dtype="Int32")
    out["bbb"] = _strcol(df, "bbb")
    out["T_k"] = _col(df, "t_k"); out["wdir_deg"] = _col(df, "wdir"); out["wspd_ms"] = _col(df, "wspd")
    u, v = wind_uv(out["wdir_deg"].to_numpy(), out["wspd_ms"].to_numpy()); out["u_ms"] = u; out["v_ms"] = v
    out["n_elements"] = df["n_elements"].astype("int32") if "n_elements" in df.columns else 0
    return out


def standardize_aircar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Decoded aircar rows → canonical schema (QC flags computed here; no time window applied)."""
    df = df.reset_index(drop=True)
    out = _base(df, "aircar")
    pid = _pid_str(_strcol(df, "acid").fillna(_strcol(df, "acrn")).fillna(_strcol(df, "rpid")))
    out["platform_id"] = pid
    out["platform_masked"] = out["platform_id"].isna().to_numpy()
    for c in ("prlc_pa", "ialt_m", "flvl_m", "flvlst_m", "psal_m", "hmsl_m", "heit_m", "td_k", "mixr", "rehu"):
        out[c] = _col(df, c)
    # level: direct pressure first; pressure altitudes (FLVL / FLVLST / PSAL / IALT) through the ISA; HMSL / HEIT never used
    p = out["prlc_pa"] / 100.0; src = pd.Series(np.where(p.notna(), "prlc_direct", None), index=out.index, dtype=object)
    for name, cname in (("flvl_std_atm", "flvl_m"), ("flvlst_std_atm", "flvlst_m"), ("psal_std_atm", "psal_m"), ("ialt_std_atm", "ialt_m")):
        s = out[cname]; fill = p.isna() & s.notna()
        p = p.where(~fill, s.map(lambda h: std_atm_pressure_hpa(h) if pd.notna(h) else np.nan)); src = src.where(~fill, name)
    out["p_hpa"] = p.astype(float); out["p_source"] = src.where(src.notna(), None)
    for c in ("pof", "dpof"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int8") if c in df.columns else pd.Series(pd.NA, index=out.index, dtype="Int8")
    for c in ("qmat", "qmwn", "qmdd"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int8") if c in df.columns else pd.Series(pd.NA, index=out.index, dtype="Int8")
    # flags
    flags = np.zeros(len(out), dtype=np.int32)
    flags |= np.where(out["obs_time"].isna().to_numpy(), F_NOTIME, 0)
    flags |= np.where((out["lat"].isna() | out["lon"].isna() | (out["lat"].abs() > 90)).to_numpy(), F_BADPOS, 0)
    flags |= np.where(out["p_hpa"].isna().to_numpy(), F_NO_HEIGHT, 0)
    qm_bad = ((out["qmat"].fillna(0).astype(int) >= QM_MAX + 1) | (out["qmwn"].fillna(0).astype(int) >= QM_MAX + 1)).to_numpy()
    flags |= np.where(qm_bad, F_QM, 0)
    flags |= np.where(~out["receipt_verifiable"].to_numpy(), F_NORECEIPT, 0)
    flags |= np.where(out["platform_masked"].to_numpy(), F_PID_MASKED, 0)
    out["qc_flags"] = flags
    T = out["T_k"].to_numpy(); okT = np.isfinite(T) & (T >= T_RANGE_AIRCAR[0]) & (T <= T_RANGE_AIRCAR[1])
    okuv = np.isfinite(out["u_ms"].to_numpy()) & np.isfinite(out["v_ms"].to_numpy()) & (out["wspd_ms"].to_numpy() <= WSPD_MAX_AIRCAR) & (out["wdir_deg"].to_numpy() >= 0) & (out["wdir_deg"].to_numpy() <= 360)
    var = np.where(okT, V_T, 0) | np.where(okuv, V_UV, 0)
    var = np.where(qm_bad, 0, var)  # a rejected quality mark invalidates the measured variables of the report
    out["var_ok"] = var.astype(np.int8)
    out["elev_m"] = np.nan
    order = ["source_id", "file", "msg", "subset", "report_id", "platform_id", "platform_masked", "lat", "lon", "elev_m", "obs_time", "received", "rcts", "receipt_verifiable",
             "qc_flags", "var_ok", "T_k", "wdir_deg", "wspd_ms", "u_ms", "v_ms", "prlc_pa", "p_hpa", "p_source", "ialt_m", "flvl_m", "flvlst_m", "psal_m", "hmsl_m", "heit_m",
             "pof", "dpof", "qmat", "qmwn", "qmdd", "td_k", "mixr", "rehu", "rsrd", "exprsrd_h", "bbb", "corn", "n_elements"]
    out = out[order]
    stats = _stats(out, "aircar")
    stats.update({"p_source_counts": {str(k): int(v) for k, v in out["p_source"].value_counts(dropna=True).items()},
                  "n_with_undocumented_height_only_hmsl_heit": int((out["p_hpa"].isna() & (out["hmsl_m"].notna() | out["heit_m"].notna())).sum()),
                  "p_hpa_p10_p50_p90": quantiles(out["p_hpa"]), "frac_p_lt_700_cruise": float((out["p_hpa"] < 700).mean()) if len(out) else None,
                  "frac_var_T": float(((out["var_ok"] & V_T) > 0).mean()), "frac_var_uv": float(((out["var_ok"] & V_UV) > 0).mean()),
                  "T_k_min_max": [nmin(out["T_k"]), nmax(out["T_k"])], "wspd_ms_max": nmax(out["wspd_ms"]), "n_platforms": int(out["platform_id"].nunique()),
                  "pof_counts": {str(k): int(v) for k, v in out["pof"].value_counts(dropna=True).head(8).items()}})
    return out, stats


def _s1_class(df: pd.DataFrame) -> pd.Series:
    """Platform classes of ``obs_selection.b2_surface.classify_s1`` (copied verbatim so the canonical layer decodes without torch):
    KS[A-G]… (KWBC) = NDBC fixed buoys / C-MAN; SXUS… = US NWS marine fixed stations; BPID present or DB…/WDD…/7-digit call sign or a
    drifting-buoy bulletin (S[NMI]V[DBF]) = drifting buoy; non-masked call sign otherwise = ship; SHPC == MASKSTID = masked platform."""
    bh = df["buhd"].fillna("").astype(str); sh = df["shpc"].fillna("").astype(str); rp = df["rpid"].fillna("").astype(str).str.strip() if "rpid" in df else pd.Series("", index=df.index)
    drift_bulletin = bh.str.match(r"^S[NMI]V[DBF]\d")
    # v1.0.1: NNJA moved most drifting buoys into the IOB* bulletin family on 2020-10-22 (no SHPC, BPID sometimes absent, WMO id in RPID,
    # positions only as 005001/006001).  An IOB bulletin with any platform identifier (BPID or a numeric RPID) is a drifting buoy.
    iob_with_id = bh.str.startswith(("IOB", "IOW")) & (df["bpid"].notna() | rp.str.fullmatch(r"\d{5,7}"))      # IOW = position-only drifter reports (DOMO/PLDS), no T/MSLP → never a token
    return np.select(
        [df["bpid"].notna() | iob_with_id, sh.str.startswith(("DB", "WDD")) | sh.str.fullmatch(r"\d{7}"), drift_bulletin, bh.str.startswith("KSA"), sh.eq("MASKSTID"), bh.str.startswith("SXUS"), sh.ne("")],
        ["drifting_buoy", "drifting_buoy", "drifting_buoy", "ndbc_fixed_buoy", "masked_ship_or_platform", "us_marine_fixed_station", "ship"], default="other_marine")


def standardize_sfcshp(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Decoded sfcshp rows → canonical schema (platform classes per ``b2_surface.classify_s1``)."""
    df = df.reset_index(drop=True)
    for c in ("buhd", "shpc", "bpid", "rpid"):
        if c not in df.columns:
            df[c] = pd.Series([None] * len(df), index=df.index, dtype=object)
    classified = df.copy(); classified["s1_class"] = _s1_class(classified)
    classified["platform_id"] = _pid_str(classified["bpid"].fillna(classified["shpc"]).fillna(classified["rpid"]))
    out = _base(df, "sfcshp")
    pid = classified["platform_id"]
    out["platform_id"] = pid
    out["platform_masked"] = (pid.isna() | (classified["shpc"].astype(str) == "MASKSTID")).to_numpy()
    out["s1_class"] = classified["s1_class"].astype(object)
    out["elev_m"] = _col(df, "selv_m")
    for c in ("td_k", "pres_pa", "pmsl_pa", "sst_k", "hsaws_m", "hovi_m"):
        out[c] = _col(df, c)
    for c in ("buhd", "shpc", "bpid"):
        out[c] = _strcol(df, c)
    for c in ("itso", "tost", "tiwm"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32") if c in df.columns else pd.Series(pd.NA, index=out.index, dtype="Int32")
    # 002005 in this stream is not always an integer code (values such as 0.01 / 0.1 occur) → kept as float for traceability only
    out["pcat"] = _col(df, "pcat")
    for c in ("qmat", "qmwn", "qmpr", "qmdd", "qmst"):
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("Int8") if c in df.columns else pd.Series(pd.NA, index=out.index, dtype="Int8")
    flags = np.zeros(len(out), dtype=np.int32)
    flags |= np.where(out["obs_time"].isna().to_numpy(), F_NOTIME, 0)
    flags |= np.where((out["lat"].isna() | out["lon"].isna() | (out["lat"].abs() > 90)).to_numpy(), F_BADPOS, 0)
    flags |= np.where((out["s1_class"] != "drifting_buoy").to_numpy(), F_CLASS, 0)
    qm_bad = ((out["qmat"].fillna(0).astype(int) >= QM_MAX + 1) | (out["qmwn"].fillna(0).astype(int) >= QM_MAX + 1) | (out["qmpr"].fillna(0).astype(int) >= QM_MAX + 1)).to_numpy()
    flags |= np.where(qm_bad, F_QM, 0)
    flags |= np.where(~out["receipt_verifiable"].to_numpy(), F_NORECEIPT, 0)
    flags |= np.where(out["platform_masked"].to_numpy(), F_PID_MASKED, 0)
    out["qc_flags"] = flags
    T = out["T_k"].to_numpy(); okT = np.isfinite(T) & (T >= T_RANGE_SFCSHIP[0]) & (T <= T_RANGE_SFCSHIP[1])
    okuv = np.isfinite(out["u_ms"].to_numpy()) & np.isfinite(out["v_ms"].to_numpy()) & (out["wspd_ms"].to_numpy() <= WSPD_MAX_SFCSHIP) & (out["wdir_deg"].to_numpy() >= 0) & (out["wdir_deg"].to_numpy() <= 360)
    P = out["pmsl_pa"].to_numpy(); okP = np.isfinite(P) & (P >= PMSL_RANGE[0]) & (P <= PMSL_RANGE[1])
    var = np.where(okT, V_T, 0) | np.where(okuv, V_UV, 0) | np.where(okP, V_PMSL, 0)
    var = np.where(qm_bad, 0, var)
    out["var_ok"] = var.astype(np.int8)
    order = ["source_id", "file", "msg", "subset", "report_id", "platform_id", "platform_masked", "s1_class", "lat", "lon", "elev_m", "obs_time", "received", "rcts", "receipt_verifiable",
             "qc_flags", "var_ok", "T_k", "td_k", "wdir_deg", "wspd_ms", "u_ms", "v_ms", "pres_pa", "pmsl_pa", "sst_k", "tiwm", "hsaws_m", "hovi_m", "pcat", "itso", "tost",
             "qmat", "qmwn", "qmpr", "qmdd", "qmst", "buhd", "shpc", "bpid", "rsrd", "exprsrd_h", "bbb", "corn", "n_elements"]
    out = out[order]
    stats = _stats(out, "sfcshp")
    dr = out.loc[out["s1_class"] == "drifting_buoy"]
    stats.update({"s1_class_counts": {str(k): int(v) for k, v in out["s1_class"].value_counts().items()},
                  "drifting_n": int(len(dr)), "drifting_platforms": int(dr["platform_id"].nunique()),
                  "drifting_var_T": int(((dr["var_ok"] & V_T) > 0).sum()), "drifting_var_uv": int(((dr["var_ok"] & V_UV) > 0).sum()), "drifting_var_pmsl": int(((dr["var_ok"] & V_PMSL) > 0).sum()),
                  "drifting_n_pres_only": int((dr["pres_pa"].notna() & dr["pmsl_pa"].isna()).sum()), "drifting_n_sst": int(dr["sst_k"].notna().sum()),
                  "drifting_hsaws_present": int(dr["hsaws_m"].notna().sum()),
                  "tiwm_value_counts": {str(k): int(v) for k, v in dr["tiwm"].value_counts(dropna=False).items()},
                  "T_k_min_max": [nmin(dr["T_k"]), nmax(dr["T_k"])], "pmsl_pa_min_max": [nmin(dr["pmsl_pa"]), nmax(dr["pmsl_pa"])], "wspd_ms_max": nmax(dr["wspd_ms"]),
                  "T_k_all_min_max": [nmin(out["T_k"]), nmax(out["T_k"])], "pmsl_pa_all_min_max": [nmin(out["pmsl_pa"]), nmax(out["pmsl_pa"])], "sst_k_min_max": [nmin(dr["sst_k"]), nmax(dr["sst_k"])]})
    return out, stats


def nmin(s):
    s = s.dropna()
    return float(s.min()) if len(s) else None


def nmax(s):
    s = s.dropna()
    return float(s.max()) if len(s) else None


def quantiles(s):
    s = s.dropna()
    return [round(float(x), 2) for x in s.quantile([.1, .5, .9])] if len(s) else None


def _stats(out: pd.DataFrame, source_id: str) -> dict:
    f = out["qc_flags"].to_numpy()
    lat = ((out["received"] - out["obs_time"]).dt.total_seconds() / 60.0).dropna()
    return {"schema": SCHEMA_VERSION, "source_id": source_id, "file": str(out["file"].iloc[0]) if len(out) else None, "rows": int(len(out)),
            "qc_flag_counts": {name: int(((f & bit) > 0).sum()) for name, bit in (("no_time", F_NOTIME), ("bad_position", F_BADPOS), ("no_height", F_NO_HEIGHT), ("qm_rejected", F_QM), ("class_excluded", F_CLASS), ("no_receipt", F_NORECEIPT), ("platform_masked", F_PID_MASKED))},
            "n_rejected": int(((f & REJECT) > 0).sum()), "n_pass_report_level": int(((f & REJECT) == 0).sum()),
            "n_pass_with_any_var": int((((f & REJECT) == 0) & (out["var_ok"] > 0)).sum()),
            "n_pass_strict_eligible": int((((f & REJECT) == 0) & (out["var_ok"] > 0) & out["receipt_verifiable"].to_numpy() & ~out["platform_masked"].to_numpy()).sum()),
            "obs_time_min_max": [str(out["obs_time"].min()), str(out["obs_time"].max())], "received_min_max": [str(out["received"].min()), str(out["received"].max())],
            "latency_min_p50_p95": quantiles(lat) if len(lat) else None, "lat_min_max": [nmin(out["lat"]), nmax(out["lat"])]}


def decode_to_canonical(raw_file: Path, out_file: Path | None = None, keep_raw_sha: str | None = None) -> dict:
    """One NNJA object → canonical parquet + stats (uses the B2 pybufrkit decoders verbatim)."""
    from ..obs_selection.decode import decode_aircraft, decode_surface
    raw_file = Path(raw_file); stream = raw_file.name.split(".")[3]   # gdas.YYYYMMDD.tHHz.<stream>.bufr_d.nr
    if stream not in ("aircar", "sfcshp"):
        raise ValueError(f"unexpected stream in {raw_file.name}: {stream}")
    t0 = time.time()
    df, dstats = decode_aircraft(raw_file) if stream == "aircar" else decode_surface(raw_file)
    out, stats = standardize_aircar(df) if stream == "aircar" else standardize_sfcshp(df)
    out_file = out_file or canonical_path(stream, pd.Timestamp(f"{raw_file.name[5:9]}-{raw_file.name[9:11]}-{raw_file.name[11:13]}T{raw_file.name[15:17]}:00"))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(out_file.suffix + ".tmp")
    out.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    tmp.replace(out_file)
    stats.update({"raw_file": raw_file.name, "raw_bytes": raw_file.stat().st_size, "raw_sha256": keep_raw_sha or sha256_file(raw_file), "decode_seconds": dstats.get("decode_seconds"),
                  "data_messages": dstats.get("data_messages"), "canonical_file": str(out_file), "canonical_bytes": out_file.stat().st_size,
                  "canonical_sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(), "total_seconds": round(time.time() - t0, 2), "generated": timestamp(), "git_head": git_head()})
    return stats
