"""METAR hourly history for one analysis time t (plan B1).

Strict main line: a report is visible at t only if ``t - W < timeObs <= t`` (per hourly bin
``(t-k-1h, t-kh]``, k = 1..W) AND ``timeReceived <= t + 30 min`` (plan A.4; sensitivity: ``<= t``).
Within each (station, variable, bin) only the latest qualifying report is kept (ties: earliest receipt, i.e.
the first transmission wins — later corrections of the same timeObs are never substituted).  Missing bins
stay missing (mask), never zero.

The per-variable QC chain is the frozen one of ``offgrid_da.data.metar_multivar.build_records`` so that the
W = 1 result is identical to the existing one-hour tokens (checked by test and by the audit).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.metar import MetarReader, metar_hour_url
from ..data.metar_multivar import SPECS, POLICY
from ..data.qc import QCFilters, apply_location_qc, apply_variable_qc
from ..data.stations import station_role
from ..data.variables import DD_QUALITY_CODE
from ..utils.io import gs_to_https
from .common import ROOT, LATENCY_MIN

BASE_URL = "gs://weatherbench2/datasets/metar"
LAYOUT = "metar-timeObs-by-hour_2001-07-01T00_2024-01-01T00"
CACHE_DIR = ROOT / "outputs/cache"
VARIABLES = {0: "2m_temperature", 1: "10m_u_component_of_wind", 2: "10m_v_component_of_wind", 3: "2m_dewpoint_temperature", 4: "mean_sea_level_pressure"}


def partition_key(stamp: pd.Timestamp) -> str:
    url = metar_hour_url(BASE_URL, LAYOUT, stamp)
    return hashlib.sha1(gs_to_https(url).encode()).hexdigest()


def partition_path(stamp: pd.Timestamp) -> Path:
    return CACHE_DIR / partition_key(stamp)


def history_stamps(valid: pd.Timestamp, window_hours: int) -> list[pd.Timestamp]:
    """Hourly partitions that can contain timeObs in (valid - W h, valid] (MADIS hourly files span [H-15, H+44] min)."""
    first = (valid - pd.Timedelta(hours=window_hours) - pd.Timedelta(minutes=45)).floor("h")
    last = valid.floor("h")
    if last < first:
        last = first
    return list(pd.date_range(first, last, freq="h"))


def missing_partitions(stamps) -> list[pd.Timestamp]:
    return [s for s in stamps if not partition_path(s).exists()]


class MetarHistory:
    """Reads the raw hourly partitions covering (t - W h, t] with the existing content-addressed cache."""

    def __init__(self, allow_download: bool = False, download_budget_bytes: int | None = None):
        self.allow_download = bool(allow_download)
        self.budget = download_budget_bytes
        self.downloaded_bytes = 0
        self.downloaded = []
        self.missing = []
        self.reader = MetarReader(BASE_URL, LAYOUT, str(CACHE_DIR))

    def read(self, valid: pd.Timestamp, window_hours: int) -> pd.DataFrame | None:
        stamps = history_stamps(valid, window_hours)
        missing = missing_partitions(stamps)
        if missing:
            if not self.allow_download:
                self.missing.extend(missing)
                return None
            for s in missing:
                size = self._download(s)
                if size is None:
                    return None
        frames = [self.reader.read_hour(s) for s in stamps]
        df = pd.concat(frames, ignore_index=True)
        df.attrs["partitions"] = [partition_key(s) for s in stamps]
        return df

    def _download(self, stamp) -> int | None:
        import urllib.request
        from ..utils.io import cached_fetch, gs_to_https
        url = gs_to_https(metar_hour_url(BASE_URL, LAYOUT, stamp))
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "offgrid-da/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            size = int(resp.headers.get("Content-Length", "0") or 0)
        if self.budget is not None and self.downloaded_bytes + size > self.budget:
            raise RuntimeError(f"download budget exceeded at {stamp}: {self.downloaded_bytes + size} > {self.budget}")
        data = cached_fetch(url, CACHE_DIR)
        self.downloaded_bytes += len(data)
        self.downloaded.append({"stamp": stamp.isoformat(), "bytes": len(data), "key": partition_key(stamp)})
        return len(data)


def qc_variable_frames(df: pd.DataFrame, filters: QCFilters | None = None) -> dict[int, pd.DataFrame]:
    """Per-variable QC on an already time/location/name-filtered frame (verbatim logic of build_records, no dedup)."""
    filters = filters or QCFilters()
    out = {}
    for variable, column, limits in [(0, "temperature", POLICY["temperature_range_K"]), (3, "dewpoint", POLICY["dewpoint_range_K"]),
                                     (4, "seaLevelPress", POLICY["pressure_range_Pa"])]:
        frame = apply_variable_qc(df, column, column + "DD", limits, filters)
        if variable == 3:
            temp = pd.to_numeric(frame.temperature, errors="coerce")
            temperature_valid = np.isfinite(temp) & temp.between(*POLICY["temperature_range_K"]) & frame.temperatureDD.isin(filters.allow_dd_flags)
            frame = frame.loc[~temperature_valid | (frame.dewpoint <= temp + POLICY["dewpoint_temperature_tolerance_K"])]
        part = frame[["stationName", "latitude", "longitude", "elevation", "timeObs", "timeReceived", "reportType"]].copy()
        part["variable"] = variable
        part["value"] = frame[column].to_numpy(dtype=float)
        part["quality"] = frame[column + "DD"].astype(str).str.strip().map(DD_QUALITY_CODE).to_numpy()
        out[variable] = part
    wind = apply_variable_qc(df, "windSpeed", "windSpeedDD", POLICY["wind_speed_range_ms"], filters).copy()
    direction = pd.to_numeric(wind.windDir, errors="coerce")
    direction_good = np.isfinite(direction) & direction.between(0, 360) & wind.windDirDD.astype(str).str.strip().isin(filters.allow_dd_flags)
    wind = wind.loc[(wind.windSpeed == 0) | direction_good].copy()
    angle = np.deg2rad(pd.to_numeric(wind.windDir, errors="coerce").fillna(0).to_numpy())
    speed = wind.windSpeed.to_numpy(dtype=float)
    qspeed = wind.windSpeedDD.astype(str).str.strip().map(DD_QUALITY_CODE).to_numpy()
    qdir = wind.windDirDD.astype(str).str.strip().map(DD_QUALITY_CODE).fillna(0).to_numpy()
    quality = np.where(speed == 0, qspeed, np.minimum(qspeed, qdir))
    base = wind[["stationName", "latitude", "longitude", "elevation", "timeObs", "timeReceived", "reportType"]].copy()
    for variable, values in ((1, -speed * np.sin(angle)), (2, -speed * np.cos(angle))):
        part = base.copy(); part["variable"] = variable; part["value"] = values; part["quality"] = quality
        out[variable] = part
    return out


def hour_bin(valid: pd.Timestamp, time_obs: pd.Series) -> np.ndarray:
    """k such that timeObs in (t-kh, t-(k-1)h]; k=1 is the existing one-hour window."""
    diff_s = np.rint((pd.Timestamp(valid) - pd.to_datetime(time_obs)).dt.total_seconds().to_numpy(dtype=float)).astype(np.int64)
    return diff_s // 3600 + 1


def hourly_latest(raw: pd.DataFrame, valid, window_hours: int, latency_min: int = LATENCY_MIN, received_at_valid: bool = False):
    """Latest qualifying report per (station, variable, hourly bin).  Returns (records, funnel)."""
    valid = pd.Timestamp(valid); filters = QCFilters()
    df = raw.reset_index(drop=True).copy()
    start = valid - pd.Timedelta(hours=window_hours)
    cutoff = valid if received_at_valid else valid + pd.Timedelta(minutes=latency_min)
    funnel = {"raw_rows": int(len(df))}
    m = (df.timeObs > start) & (df.timeObs <= valid)
    funnel["in_time_window"] = int(m.sum())
    funnel["received_after_cutoff_excluded"] = int((m & (df.timeReceived > cutoff)).sum())
    funnel["received_missing_excluded"] = int((m & df.timeReceived.isna()).sum())
    df = df.loc[m & (df.timeReceived <= cutoff)]
    funnel["after_received"] = int(len(df))
    df = apply_location_qc(df, filters)
    funnel["after_location"] = int(len(df))
    good_name = df.stationName.notna() & ~df.stationName.astype(str).str.strip().isin(["", "nan", "None"])
    df = df.loc[good_name].copy()
    funnel["after_name"] = int(len(df))
    frames = qc_variable_frames(df, filters)
    funnel["rows_passing_variable_qc"] = {VARIABLES[k]: int(len(v)) for k, v in frames.items()}
    rec = pd.concat(frames.values(), ignore_index=True)
    rec = rec[np.isfinite(rec.value)]
    rec["bin"] = hour_bin(valid, rec.timeObs)
    if not rec.empty and ((rec.bin < 1) | (rec.bin > window_hours)).any():
        raise ValueError("bin outside window")
    rec["age_min"] = ((valid - pd.to_datetime(rec.timeObs)).dt.total_seconds() / 60.0).astype(float)
    rec["latency_min"] = ((pd.to_datetime(rec.timeReceived) - pd.to_datetime(rec.timeObs)).dt.total_seconds() / 60.0).astype(float)
    rec["longitude"] = rec.longitude % 360
    # latest timeObs per (station, variable, bin); ties -> earliest received (first transmission wins)
    order = rec.sort_values(["stationName", "variable", "bin", "timeObs", "timeReceived"], ascending=[True, True, True, False, True], kind="stable")
    dup = order.duplicated(["stationName", "variable", "bin"])
    funnel["duplicates_dropped"] = int(dup.sum())
    latest = order.loc[~dup].copy()
    latest["role"] = [station_role(s, "default", POLICY["heldout_fraction"], POLICY["station_split_seed"]) for s in latest.stationName]
    funnel["latest_per_station_variable_bin"] = int(len(latest))
    funnel["stations_context"] = int(latest.loc[latest.role == "context", "stationName"].nunique())
    funnel["stations_heldout"] = int(latest.loc[latest.role == "heldout", "stationName"].nunique())
    funnel["by_variable_bins"] = {VARIABLES[v]: {int(k): int(n) for k, n in latest.loc[latest.variable == v].groupby("bin").size().items()} for v in VARIABLES}
    return latest.reset_index(drop=True), funnel


def latest_within(records: pd.DataFrame, window_hours: int) -> pd.DataFrame:
    """L-W: per (station, variable) the most recent record among bins 1..W (smallest bin = most recent)."""
    sub = records.loc[records.bin <= window_hours]
    order = sub.sort_values(["stationName", "variable", "bin", "timeObs", "timeReceived"], ascending=[True, True, True, False, True], kind="stable")
    return order.loc[~order.duplicated(["stationName", "variable"])].reset_index(drop=True)


def latency_quantiles(minutes: pd.Series):
    if len(minutes) == 0:
        return {}
    q = np.percentile(minutes.to_numpy(dtype=float), [5, 25, 50, 75, 90, 95, 99])
    return dict(zip(["p5", "p25", "p50", "p75", "p90", "p95", "p99"], map(float, q))) | {"n": int(len(minutes))}


def station_aliases(raw: pd.DataFrame, valid) -> dict:
    """Potential cross-source aliases: distinct station names sharing (lat, lon) within 0.02 deg, or names that are
    case/whitespace variants.  Reports any pair whose deterministic roles differ (held-out <-> context leakage risk)."""
    df = raw.dropna(subset=["stationName", "latitude", "longitude"]).copy()
    df["stationName"] = df.stationName.astype(str)
    df["norm"] = df.stationName.str.strip().str.upper()
    df["lat_r"] = df.latitude.round(2); df["lon_r"] = df.longitude.round(2)
    g = df.groupby(["lat_r", "lon_r"]).norm.nunique()
    co_loc = g[g > 1].index
    pairs = []
    for lat, lon in co_loc:
        names = sorted(df.loc[(df.lat_r == lat) & (df.lon_r == lon), "norm"].unique())
        roles = {n: station_role(n, "default", POLICY["heldout_fraction"], POLICY["station_split_seed"]) for n in names}
        if len(set(roles.values())) > 1:
            pairs.append({"lat": float(lat), "lon": float(lon), "names": names, "roles": roles, "risk": "mixed context/heldout"})
    df["exact_coloc"] = df.duplicated(["latitude", "longitude", "stationName"], keep=False)
    return {"stations": int(df.norm.nunique()), "co_located_groups_distinct_names": int(len(co_loc)), "mixed_role_groups": pairs[:50],
            "n_mixed_role_groups": len(pairs)}


# ----------------------------------------------------------------------------------------------
def audit_cycles(cycles, windows, latency_min: int = LATENCY_MIN, allow_download: bool = False, download_budget_mib: float = 256.0,
                 alias_check: bool = True) -> dict:
    """Per cycle x window availability statistics (plan A.2).  ``first`` cycle is run alone before the others by the CLI."""
    hist = MetarHistory(allow_download=allow_download, download_budget_bytes=int(download_budget_mib * 2**20) if allow_download else None)
    out = {"cycles": [], "windows": list(windows), "latency_min": latency_min, "allow_download": allow_download}
    for valid in cycles:
        max_w = max(windows)
        raw = hist.read(valid, max_w)
        entry = {"valid": valid.isoformat(), "hour": int(valid.hour), "partitions": len(history_stamps(valid, max_w)),
                 "missing_partitions": [s.isoformat() for s in missing_partitions(history_stamps(valid, max_w))]}
        if raw is None:
            entry["status"] = "missing partitions (no download)"; out["cycles"].append(entry); continue
        entry["status"] = "ok"
        if alias_check:
            entry["aliases"] = station_aliases(raw, valid)
        for W in windows:
            rec, funnel = hourly_latest(raw, valid, W, latency_min)
            ctx = rec.loc[rec.role == "context"]
            latest = latest_within(rec, W)
            lctx = latest.loc[latest.role == "context"]
            per_var = {}
            for v, name in VARIABLES.items():
                s = ctx.loc[ctx.variable == v]
                per_var[name] = {"records": int(len(s)), "stations_any_in_window": int(s.stationName.nunique()),
                                 "stations_bin1": int(s.loc[s.bin == 1, "stationName"].nunique()),
                                 "stations_by_bin": {int(k): int(n) for k, n in s.groupby("bin").stationName.nunique().items()},
                                 "latest_age_min_p50": float(lctx.loc[lctx.variable == v, "age_min"].median()) if (lctx.variable == v).any() else None,
                                 "latest_age_min_p95": float(lctx.loc[lctx.variable == v, "age_min"].quantile(.95)) if (lctx.variable == v).any() else None}
            _, funnel_t = hourly_latest(raw, valid, W, latency_min, received_at_valid=True)
            entry[f"W{W}"] = {"funnel": funnel, "context_records": int(len(ctx)), "context_stations_any": int(ctx.stationName.nunique()),
                              "context_latest_pairs": int(len(lctx)), "context_latest_stations": int(lctx.stationName.nunique()),
                              "latency_min_of_in_window_reports": latency_quantiles(rec.latency_min),
                              "sensitivity_received_by_t": {"context_records": int(funnel_t["latest_per_station_variable_bin"] - funnel_t.get("stations_heldout", 0) * 0),
                                                            "latest_per_station_variable_bin": funnel_t["latest_per_station_variable_bin"],
                                                            "after_received": funnel_t["after_received"]},
                              "per_variable": per_var}
        out["cycles"].append(entry)
    out["downloaded"] = hist.downloaded; out["downloaded_bytes"] = hist.downloaded_bytes
    out["missing"] = sorted(set(hist.missing))
    return out


def write_audit(res: dict, out: Path, latency_min: int, allow_download: bool):
    from .common import atomic_json, timestamp, git_head
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "metar_history_audit.json", {**res, "generated": timestamp(), "git_head": git_head(), "latency_min": latency_min, "allow_download": allow_download})
    rows = []
    for c in res["cycles"]:
        for W in res["windows"]:
            e = c.get(f"W{W}")
            if not e:
                continue
            for v, d in e["per_variable"].items():
                rows.append({"valid": c["valid"], "hour": c["hour"], "W": W, "variable": v, **{k: d[k] for k in ("records", "stations_any_in_window", "stations_bin1", "latest_age_min_p50", "latest_age_min_p95")},
                             "context_records_all": e["context_records"], "context_stations_any": e["context_stations_any"], "latest_pairs": e["context_latest_pairs"],
                             "received_after_cutoff_excluded": e["funnel"]["received_after_cutoff_excluded"], "sens_latest_by_t": e["sensitivity_received_by_t"]["latest_per_station_variable_bin"],
                             "latency_p50": e["latency_min_of_in_window_reports"].get("p50"), "latency_p95": e["latency_min_of_in_window_reports"].get("p95")})
    pd.DataFrame(rows).to_csv(out / "metar_history_audit.csv", index=False)


def print_audit(res: dict):
    for c in res["cycles"]:
        if c.get("status") != "ok":
            print(c["valid"], c["status"]); continue
        line = [c["valid"], f"aliases(mixed-role)={c['aliases']['n_mixed_role_groups']}"]
        for W in res["windows"]:
            e = c[f"W{W}"]
            line.append(f"W{W}: ctx rec {e['context_records']} sta {e['context_stations_any']} latest-pairs {e['context_latest_pairs']} T bin1 {e['per_variable']['2m_temperature']['stations_bin1']} lat p50 {e['latency_min_of_in_window_reports'].get('p50', float('nan')):.0f}m")
        print(" | ".join(line))
    print("downloaded", len(res["downloaded"]), "files", res["downloaded_bytes"] / 2**20, "MiB; missing", len(res["missing"]))
