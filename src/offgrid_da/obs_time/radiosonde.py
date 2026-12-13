"""Radiosonde (upper-air) sources for the pilot: NNJA ``conv/convbufr/adpupa`` (BUFR, decoded offline to parquet by
``scripts/nnja_bufr_decode.py``) and IGRA 2.2 sounding files (retrospective only: no receipt time).

Record contract (plan B): source, platform_id, profile_id, variable, value, unit, lat/lon, station_elevation,
level_pressure, measurement_height (None for sondes), obs_time (launch time; no per-level time in either source),
received_time (NNJA only; per TEMP/PILOT part), qc, valid mask, version/provenance (file sha256, CORN, BBB).

Strict main line (plan A.4/A.5): launch time in (t - W, t] AND the part's receipt time <= t + 30 min.  Because
neither source carries per-level elapsed times for 2018–2022 (IGRA ETIME is 99.9% missing in the sampled years,
NNJA BUFR has none), the WHOLE profile is bounded by its receipt time; profiles without a verifiable receipt time
can only enter the retrospective group and are never mixed into the strict group.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RADIOSONDE_BANDS, RADIOSONDE_WINDOW_H, LATENCY_MIN

NNJA_BUCKET = "https://noaa-reanalyses-pds.s3.amazonaws.com"
NNJA_STREAMS = {"adpupa": "observations/reanalysis/conv/convbufr/adpupa", "prepbufr": "observations/reanalysis/conv/prepbufr",
                "adpsfc": "observations/reanalysis/conv/convbufr/adpsfc"}
TEMP_PARTS = ("TTAA", "TTBB", "TTCC", "TTDD")
PILOT_PARTS = ("PPAA", "PPBB", "PPCC", "PPDD")


def adpupa_key(valid: pd.Timestamp) -> str:
    return f"{NNJA_STREAMS['adpupa']}/{valid.year}/{valid.month:02d}/gdas.{valid.strftime('%Y%m%d')}.t{valid.hour:02d}z.adpupa.bufr_d.nr"


def fetch_adpupa(cycles, raw_dir: Path, budget_bytes: int | None = None) -> list[dict]:
    """Download the adpupa BUFR of the given cycles into raw_dir (git-ignored); returns a manifest with sha256."""
    import hashlib
    raw_dir.mkdir(parents=True, exist_ok=True)
    man = []
    for valid in cycles:
        key = adpupa_key(pd.Timestamp(valid)); dst = raw_dir / Path(key).name
        if not dst.exists():
            url = f"{NNJA_BUCKET}/{key}"
            with urllib.request.urlopen(url, timeout=300) as r:
                data = r.read()
            if budget_bytes is not None:
                budget_bytes -= len(data)
                if budget_bytes < 0:
                    raise RuntimeError("radiosonde download budget exceeded")
            dst.write_bytes(data)
        man.append({"valid": pd.Timestamp(valid).isoformat(), "key": key, "path": str(dst), "bytes": dst.stat().st_size, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    return man


# ----------------------------------------------------------------------------------------------
def _s3_list(prefix: str, maxpages: int = 50):
    token = None; keys = []
    for _ in range(maxpages):
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        url = f"{NNJA_BUCKET}/?{urllib.parse.urlencode(q)}"
        with urllib.request.urlopen(url, timeout=120) as r:
            x = r.read().decode()
        ks = re.findall(r"<Key>([^<]+)</Key>", x); sz = [int(s) for s in re.findall(r"<Size>(\d+)</Size>", x)]
        keys += list(zip(ks, sz))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            break
        token = m.group(1)
    return keys


def nnja_inventory(years) -> dict:
    """File-level inventory per stream/year: files, expected 6-hourly cycles present, bytes (listing only)."""
    out = {"streams": {}}
    for stream, prefix in NNJA_STREAMS.items():
        out["streams"][stream] = {"prefix": prefix, "years": {}}
        for y in years:
            keys = _s3_list(f"{prefix}/{y}/")
            cyc = set(); files = 0; total = 0; sizes = []
            for k, s in keys:
                m = re.search(r"(\d{8})\.t(\d{2})z", k)
                if m:
                    cyc.add(m.group(1) + "t" + m.group(2)); files += 1; total += s; sizes.append(s)
            expected_ids = {f"{d:%Y%m%d}t{h:02d}" for d in pd.date_range(f"{y}-01-01", f"{y}-12-31") for h in (0, 6, 12, 18)}
            out["streams"][stream]["years"][str(y)] = {"n_files": files, "cycles_present": len(cyc), "expected_cycles": len(expected_ids),
                                                        "missing_cycles": sorted(expected_ids - cyc), "bytes": total,
                                                        "median_bytes": float(np.median(sizes)) if sizes else 0.0, "sample_keys": [k for k, _ in keys[:3]]}
    return out


# ----------------------------------------------------------------------------------------------
def read_decoded(decoded_dir: Path, tag: str | None = None):
    if tag is None:  # auto-detect from the decoder manifest(s)
        tags = sorted(p.name[:-len("_manifest.json")] for p in Path(decoded_dir).glob("*_manifest.json"))
        if len(tags) != 1:
            raise ValueError(f"cannot auto-detect decoded tag in {decoded_dir}: {tags}")
        tag = tags[0]
    decoded_dir = Path(decoded_dir)
    rep = pd.read_parquet(decoded_dir / f"{tag}_reports.parquet")
    parts = pd.read_parquet(decoded_dir / f"{tag}_parts.parquet")
    lev = pd.read_parquet(decoded_dir / f"{tag}_levels.parquet")
    for df in (rep, parts, lev):
        for c in df.columns:
            if df[c].dtype == object:
                pass
    rep["nominal_time"] = pd.to_datetime(rep.nominal_time); rep["launch_time"] = pd.to_datetime(rep.launch_time)
    parts["received"] = pd.to_datetime(parts.received)
    rep["profile_id"] = rep.file + "|" + rep.report_global.astype(str) + "|" + rep.rpid.fillna("?").astype(str)
    pid = rep.set_index(["file", "report_global"]).profile_id
    parts["profile_id"] = pid.reindex(list(zip(parts.file, parts.report_global))).to_numpy()
    lev["profile_id"] = pid.reindex(list(zip(lev.file, lev.report_global))).to_numpy()
    # station id: WMO block/station if present else RPID
    both = rep.wmob.notna() & rep.wmos.notna()
    rep["station_id"] = np.where(both, (rep.wmob.fillna(0).astype(int).astype(str).str.zfill(2) + rep.wmos.fillna(0).astype(int).astype(str).str.zfill(3)), rep.rpid.fillna("?").astype(str))
    return rep, parts, lev


def wind_uv(wdir, wspd):
    """Meteorological 'from' direction (deg) and speed (m/s) -> u eastward, v northward."""
    a = np.deg2rad(np.asarray(wdir, dtype=float))
    s = np.asarray(wspd, dtype=float)
    return -s * np.sin(a), -s * np.cos(a)


def levels_with_uv(lev: pd.DataFrame) -> pd.DataFrame:
    lev = lev.copy()
    u, v = wind_uv(lev.wdir.to_numpy(), lev.wspd.to_numpy())
    ok = np.isfinite(u) & np.isfinite(v)
    lev["u_ms"] = np.where(ok, u, np.nan); lev["v_ms"] = np.where(ok, v, np.nan)
    lev["p_hpa"] = lev.pressure_pa / 100.0
    lev["band"] = np.select([lev.p_hpa >= 850, (lev.p_hpa >= 500) & (lev.p_hpa < 850), lev.p_hpa < 500], ["ge850", "500_850", "lt500"], default="none")
    return lev


def profile_receipt(parts: pd.DataFrame, use_parts=TEMP_PARTS) -> pd.DataFrame:
    """Per profile: receipt time = latest receipt over the TEMP parts actually present (whole-profile limit)."""
    sub = parts.loc[parts.part.isin(use_parts)]
    g = sub.groupby("profile_id").agg(received=("received", "max"), received_min=("received", "min"), n_parts=("part", "size"),
                                      parts=("part", lambda s: "|".join(sorted(set(s)))),
                                      any_corrected=("corn", lambda s: bool((s == 1).any())))
    return g


def select_profiles(rep: pd.DataFrame, parts: pd.DataFrame, t, window_h: int = RADIOSONDE_WINDOW_H, latency_min: int = LATENCY_MIN,
                    strict: bool = True, launch_rule: str = "launch") -> pd.DataFrame:
    """Classify profiles relative to analysis time t.

    time_ok : launch time in (t-W, t] (falls back to nominal time when launch is missing, flagged in ``time_basis``)
    strict  : time_ok AND receipt of its TEMP parts <= t + latency (verifiable receipt time required)
    by_t    : time_ok AND receipt <= t (sensitivity)
    retrospective : time_ok but not strict (late receipt or no receipt time) — never mixed into the strict group
    """
    t = pd.Timestamp(t)
    rec = profile_receipt(parts).reindex(rep.profile_id)
    out = rep.copy()
    out["received"] = rec.received.to_numpy(); out["temp_parts"] = rec.parts.to_numpy(); out["n_temp_parts"] = rec.n_parts.to_numpy()
    out["any_corrected"] = rec.any_corrected.to_numpy()
    launch = out.launch_time if launch_rule == "launch" else out.nominal_time
    out["time_basis"] = np.where(out.launch_time.notna(), "launch", "nominal") if launch_rule == "launch" else "nominal"
    basis = out.launch_time.fillna(out.nominal_time)
    out["time_ok"] = (basis > t - pd.Timedelta(hours=window_h)) & (basis <= t)
    out["age_min"] = (t - basis).dt.total_seconds() / 60.0
    out["latency_from_launch_min"] = (out.received - basis).dt.total_seconds() / 60.0
    late = out.received > t + pd.Timedelta(minutes=latency_min)
    out["strict"] = out.time_ok & out.received.notna() & ~late
    out["by_t"] = out.time_ok & out.received.notna() & (out.received <= t)
    out["retrospective_only"] = out.time_ok & ~out.strict
    out["launch_outside_window"] = ~out.time_ok
    out["received_missing"] = out.received.isna()
    return out


def band_table(sel: pd.DataFrame, lev: pd.DataFrame, bands=RADIOSONDE_BANDS) -> pd.DataFrame:
    """Per selected profile and band: levels, T/u/v counts, p range, means (the segment tokens of plan B2)."""
    rows = []
    lv = levels_with_uv(lev)
    lv = lv.loc[lv.profile_id.isin(sel.profile_id)]
    for name, grp in lv.groupby("profile_id"):
        for (p0, p1) in bands:
            b = grp.loc[(grp.p_hpa >= p0) & (grp.p_hpa < p1)] if p1 <= 1100 else grp.loc[grp.p_hpa >= p0]
            if b.empty:
                continue
            lp = np.log(b.p_hpa.where(b.p_hpa > 0))
            rows.append({"profile_id": name, "band": f"{p0:g}-{p1:g}", "n_levels": int(len(b)), "n_t": int(b.t_k.notna().sum()), "n_uv": int(b.u_ms.notna().sum()),
                         "n_td": int(b.td_k.notna().sum()), "p_min": float(b.p_hpa.min()), "p_max": float(b.p_hpa.max()), "logp_mean": float(lp.mean()),
                         "t_mean": float(b.t_k.mean()) if b.t_k.notna().any() else np.nan, "u_mean": float(b.u_ms.mean()) if b.u_ms.notna().any() else np.nan,
                         "v_mean": float(b.v_ms.mean()) if b.v_ms.notna().any() else np.nan})
    return pd.DataFrame(rows)


def grid_coverage(lat, lon, radius_km: float = 1000.0, latg=None, long=None) -> dict:
    """Fraction of 1.5° grid cells (cos-lat weighted) within radius_km of any (lat, lon)."""
    from scipy.spatial import cKDTree
    latg = np.linspace(90, -90, 121) if latg is None else latg; lon_ = np.arange(240) * 1.5 if long is None else long
    if len(lat) == 0:
        return {"fraction_cells": 0.0, "fraction_area": 0.0}
    def xyz(la, lo):
        la = np.deg2rad(la); lo = np.deg2rad(lo)
        return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)
    gla, glo = np.meshgrid(latg, lon_, indexing="ij")
    tree = cKDTree(xyz(np.asarray(lat, float), np.asarray(lon, float)))
    chord, _ = tree.query(xyz(gla.ravel(), glo.ravel()), k=1)
    dist = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1)).reshape(gla.shape)
    inside = dist <= radius_km
    w = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(lon_), 1)
    return {"fraction_cells": float(inside.mean()), "fraction_area": float((inside * w).sum() / w.sum()),
            "median_dist_km_p50": float(np.median(dist)), "n_profiles": int(len(lat))}


# ----------------------------------------------------------------------------------------------
def audit(decoded_dir: Path, igra_dir: Path | None = None, latency_min: int = LATENCY_MIN) -> dict:
    rep, parts, lev = read_decoded(decoded_dir)
    lev = levels_with_uv(lev)
    res = {"source": "NNJA conv/convbufr/adpupa (decoded parquet)", "n_reports": int(len(rep)), "n_parts": int(len(parts)), "n_levels": int(len(lev)),
           "files": sorted(rep.file.unique().tolist()), "cycles": [], "launch_minus_nominal_min": {}, "receipt_minus_nominal_min_by_part": {},
           "receipt_minus_launch_min": {}, "level_time": "none (no per-level elapsed time in adpupa BUFR); whole profile bounded by part receipt",
           "qc_marks": {c: {str(k): int(v) for k, v in lev[c].value_counts(dropna=False).items()} for c in ("qmpr", "qmgp", "qmat", "qmdd", "qmwn")},
           "corn": {str(k): int(v) for k, v in rep.corn.value_counts(dropna=False).items()}, "bbb": {str(k): int(v) for k, v in rep.bbb.fillna("none").value_counts().items()},
           "vsig": {str(k): int(v) for k, v in lev.vsig.value_counts(dropna=False).items()}, "launch_available_fraction": float(rep.launch_time.notna().mean()),
           "receipt_available_fraction_profiles_with_temp": float(profile_receipt(parts).received.notna().mean())}
    rep["launch_minus_nominal_min"] = (rep.launch_time - rep.nominal_time).dt.total_seconds() / 60.0
    x = rep.launch_minus_nominal_min.dropna()
    res["launch_minus_nominal_min"] = {k: float(v) for k, v in zip(["p5", "p25", "p50", "p75", "p95"], np.percentile(x, [5, 25, 50, 75, 95]))} | {"n": int(len(x))}
    pr = parts.copy()
    pr["nominal"] = pr.profile_id.map(rep.set_index("profile_id").nominal_time)
    pr["launch"] = pr.profile_id.map(rep.set_index("profile_id").launch_time)
    pr["recv_minus_nominal"] = (pr.received - pr.nominal).dt.total_seconds() / 60.0
    pr["recv_minus_launch"] = (pr.received - pr.launch).dt.total_seconds() / 60.0
    for part, g in pr.groupby("part"):
        x = g.recv_minus_nominal.dropna(); y = g.recv_minus_launch.dropna()
        if len(x) == 0:
            res["receipt_minus_nominal_min_by_part"][part] = {"n": 0, "n_missing_receipt": int(g.received.isna().sum())}
            continue
        res["receipt_minus_nominal_min_by_part"][part] = {k: float(v) for k, v in zip(["p5", "p25", "p50", "p75", "p95", "max"], np.percentile(x, [5, 25, 50, 75, 95, 100]))} | {"n": int(len(x)), "n_missing_receipt": int(g.received.isna().sum()),
                                                                                                                                                           "frac_within_30min_of_nominal": float((x <= latency_min).mean()), "frac_within_30min_of_launch": float((y <= latency_min).mean())}
    per_file = {}
    for f, g in rep.groupby("file"):
        cyc = pd.Timestamp(re.search(r"(\d{8})\.t(\d{2})z", f).group(1) + " " + re.search(r"(\d{8})\.t(\d{2})z", f).group(2) + ":00")
        sel = select_profiles(g, parts.loc[parts.file == f], cyc, latency_min=latency_min)
        s = sel.loc[sel.strict]; r = sel.loc[sel.retrospective_only]
        bands = band_table(sel, lev.loc[lev.file == f])
        def band_cov(df, pidcol="profile_id"):
            if df.empty:
                return {}
            b = bands.loc[bands.profile_id.isin(df.profile_id)]
            return {band: {"profiles_with_band": int(b.loc[b.band == band, "profile_id"].nunique()),
                           "profiles_with_T": int(b.loc[(b.band == band) & (b.n_t > 0), "profile_id"].nunique()),
                           "profiles_with_uv": int(b.loc[(b.band == band) & (b.n_uv > 0), "profile_id"].nunique()),
                           "mean_levels": float(b.loc[b.band == band, "n_levels"].mean()) if (b.band == band).any() else None} for band in ("850-1100", "500-850", "0-500")}
        per_file[f] = {"cycle": cyc.isoformat(), "reports": int(len(sel)), "profiles_with_TEMP_parts": int((sel.n_temp_parts.fillna(0) > 0).sum()),
                       "strict": int(s.shape[0]), "by_t": int(sel.by_t.sum()), "retrospective_only": int(r.shape[0]), "launch_outside_window": int(sel.launch_outside_window.sum()),
                       "received_missing": int(sel.received_missing.sum()), "launch_basis_nominal": int((sel.time_basis == "nominal").sum()),
                       "strict_with_T": int(s.profile_id.isin(bands.loc[bands.n_t > 0, "profile_id"]).sum()),
                       "strict_with_uv": int(s.profile_id.isin(bands.loc[bands.n_uv > 0, "profile_id"]).sum()),
                       "strict_bands": band_cov(s), "retrospective_bands": band_cov(r), "all_window_bands": band_cov(sel.loc[sel.time_ok]),
                       "grid_1000km_strict": grid_coverage(s.lat.to_numpy(), s.lon.to_numpy()), "grid_1000km_time_ok": grid_coverage(sel.loc[sel.time_ok, "lat"].to_numpy(), sel.loc[sel.time_ok, "lon"].to_numpy()),
                       "levels_per_profile_p50": float(lev.loc[lev.file == f].groupby("profile_id").size().median()) if f in set(lev.file) else None,
                       "p_range_strict": [float(np.nanmin(lev.loc[lev.profile_id.isin(s.profile_id), "p_hpa"])), float(np.nanmax(lev.loc[lev.profile_id.isin(s.profile_id), "p_hpa"]))] if len(s) else None,
                       "late_but_in_window": int((sel.time_ok & sel.received.notna() & ~sel.strict & ~sel.by_t).sum())}
    res["cycles"] = [per_file[f] for f in sorted(per_file)]
    if igra_dir and igra_dir.exists():
        res["igra"] = audit_igra(igra_dir)
    return res


# ----------------------------------------------------------------------------------------------
def read_igra(zip_path: Path, start=None, end=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse one IGRA 2.2 ``*-data.txt.zip`` (format: igra2-data-format.txt).  Special values -8888/-9999 -> NaN."""
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith(".txt")][0]
        txt = z.read(name).decode("ascii", errors="replace")
    heads = []; levels = []; cur = None
    def iv(s):
        s = s.strip()
        if not s:
            return None
        v = int(s)
        return None if v in (-8888, -9999) else v
    for line in txt.splitlines():
        if line.startswith("#"):
            cur = dict(id=line[1:12], year=int(line[13:17]), month=int(line[18:20]), day=int(line[21:23]), hour=int(line[24:26]), reltime=int(line[27:31]),
                       numlev=int(line[32:36]), psrc=line[37:45].strip(), lat=int(line[55:62]) / 1e4, lon=int(line[63:71]) / 1e4)
            heads.append(cur)
        elif cur is not None:
            levels.append(dict(head=len(heads) - 1, lvl1=iv(line[0:1]), lvl2=iv(line[1:2]), etime=iv(line[3:8]), press_pa=iv(line[9:15]), pflag=line[15:16].strip(),
                               gph_m=iv(line[16:21]), temp_c10=iv(line[22:27]), tflag=line[27:28].strip(), dpdp_c10=iv(line[34:39]), wdir=iv(line[40:45]), wspd_10=iv(line[46:51])))
    h = pd.DataFrame(heads); l = pd.DataFrame(levels)
    if start is not None:
        h = h.loc[(h.year >= start)]; l = l.loc[l["head"].isin(h.index)]
    if end is not None:
        h = h.loc[(h.year <= end)]; l = l.loc[l["head"].isin(h.index)]
    return h, l


def audit_igra(igra_dir: Path, years=(2018, 2022)) -> dict:
    out = {"source": "IGRA 2.2 data-por (NCEI)", "station_list_entries": None, "stations": {}}
    sl = igra_dir / "igra2-station-list.txt"
    if sl.exists():
        rows = [ln for ln in sl.read_text().splitlines() if ln.strip()]
        active = [ln for ln in rows if int(ln[77:81]) >= years[0]]
        out["station_list_entries"] = {"total": len(rows), f"lstyear>={years[0]}": len(active), f"lstyear>={years[1]}": sum(1 for ln in rows if int(ln[77:81]) >= years[1])}
    mand = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10]
    for zp in sorted(igra_dir.glob("*-data.txt.zip")):
        sid = zp.name.split("-data")[0]
        h, l = read_igra(zp, years[0], years[1])
        if h.empty:
            out["stations"][sid] = {"soundings": 0}; continue
        l = l.copy(); l["p_hpa"] = l.press_pa / 100.0
        rel_h = (h.reltime // 100).replace(99, np.nan)
        m = l.loc[l.p_hpa.round(1).isin(mand)]
        per = m.groupby("head").agg(nT=("temp_c10", "count"), nW=("wspd_10", "count"), nZ=("gph_m", "count"))
        band = lambda p0, p1: l.loc[(l.p_hpa >= p0) & (l.p_hpa < p1)].groupby("head").agg(T=("temp_c10", "count"), W=("wspd_10", "count")).pipe(lambda d: {"any_T": float((d.get("T", 0) > 0).reindex(h.index).fillna(0).mean()), "any_W": float((d.get("W", 0) > 0).reindex(h.index).fillna(0).mean())})
        out["stations"][sid] = {"soundings": int(len(h)), "per_year": {str(k): int(v) for k, v in h.groupby("year").size().items()},
                                "nominal_hour": {str(k): int(v) for k, v in h.hour.value_counts().sort_index().items()},
                                "release_hour": {str(int(k)): int(v) for k, v in rel_h.value_counts().sort_index().items()},
                                "etime_available_fraction": float((l.etime > -1000).mean()), "levels_per_sounding_p50": float(l.groupby("head").size().median()),
                                "mandatory_levels_per_sounding": {"T": float(per.nT.reindex(h.index).fillna(0).mean()), "W": float(per.nW.reindex(h.index).fillna(0).mean()), "Z": float(per.nZ.reindex(h.index).fillna(0).mean())},
                                "T_presence_by_mandatory_level": {str(int(p)): float(m.loc[m.p_hpa.round(1) == p, "temp_c10"].count() / max(1, m.loc[m.p_hpa.round(1) == p].shape[0])) for p in mand},
                                "fraction_of_soundings_with_band": {"ge850": band(850, 2000), "500_850": band(500, 850), "lt500": band(0, 500)},
                                "qc": "IGRA climatology-based QA flags (PFLAG/TFLAG/ZFLAG) use retrospective information; no receipt time -> retrospective group only",
                                "file_sha256": __import__("hashlib").sha256(zp.read_bytes()).hexdigest()}
    return out


def write_audit_markdown(res: dict, path: Path):
    L = ["# Radiosonde audit (obs_time_pilot)", "", f"Source: {res['source']}; reports {res['n_reports']}, parts {res['n_parts']}, levels {res['n_levels']}; files: {', '.join(res['files'])}", "",
         f"Launch − nominal (min): {res['launch_minus_nominal_min']}; launch time available for {100*res['launch_available_fraction']:.1f}% of reports; receipt time available for {100*res['receipt_available_fraction_profiles_with_temp']:.1f}% of profiles with TEMP parts.", "",
         "Per-level time: " + res["level_time"], "", "## Receipt − nominal (min) by part", "", "| part | n | missing receipt | p50 | p95 | max | ≤30 min of nominal | ≤30 min of launch |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for part, d in res["receipt_minus_nominal_min_by_part"].items():
        if d.get("n", 0) == 0:
            L.append(f"| {part} | 0 | {d.get('n_missing_receipt', 0)} | - | - | - | - | - |"); continue
        L.append(f"| {part} | {d['n']} | {d['n_missing_receipt']} | {d['p50']:.0f} | {d['p95']:.0f} | {d['max']:.0f} | {100*d['frac_within_30min_of_nominal']:.1f}% | {100*d['frac_within_30min_of_launch']:.1f}% |")
    L += ["", "## Per cycle (window (t−6h, t], strict = receipt ≤ t+30 min)", "", "| cycle | reports | TEMP | strict | by_t | retro only | launch outside | receipt missing | strict T / uv | bands (strict: profiles with T/uv) | grid ≤1000 km strict | levels p50 |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|"]
    for c in res["cycles"]:
        b = c["strict_bands"]; g = c["grid_1000km_strict"]
        L.append(f"| {c['cycle']} | {c['reports']} | {c['profiles_with_TEMP_parts']} | {c['strict']} | {c['by_t']} | {c['retrospective_only']} | {c['launch_outside_window']} | {c['received_missing']} | {c['strict_with_T']} / {c['strict_with_uv']} | "
                 f"{b.get('850-1100',{}).get('profiles_with_T',0)}/{b.get('850-1100',{}).get('profiles_with_uv',0)} ; {b.get('500-850',{}).get('profiles_with_T',0)}/{b.get('500-850',{}).get('profiles_with_uv',0)} ; {b.get('0-500',{}).get('profiles_with_T',0)}/{b.get('0-500',{}).get('profiles_with_uv',0)} | "
                 f"{100*g['fraction_area']:.1f}% area | {c['levels_per_profile_p50']} |")
    if "igra" in res:
        L += ["", "## IGRA 2.2 sample", "", f"Station list: {res['igra']['station_list_entries']}", ""]
        for sid, d in res["igra"]["stations"].items():
            if not d.get("soundings"):
                L.append(f"- {sid}: no soundings in range"); continue
            L.append(f"- {sid}: soundings/yr {d['per_year']}; nominal hours {d['nominal_hour']}; release hours {d['release_hour']}; ETIME available {100*d['etime_available_fraction']:.1f}%; levels/sounding p50 {d['levels_per_sounding_p50']}; "
                     f"mandatory levels per sounding T/W/Z {d['mandatory_levels_per_sounding']['T']:.1f}/{d['mandatory_levels_per_sounding']['W']:.1f}/{d['mandatory_levels_per_sounding']['Z']:.1f}; bands any T: {d['fraction_of_soundings_with_band']}")
    path.write_text("\n".join(L) + "\n")


def print_audit(res: dict):
    for part, d in res["receipt_minus_nominal_min_by_part"].items():
        if d.get("n", 0) == 0:
            print(f"{part}: no receipts"); continue
        print(f"{part}: n {d['n']} recv-nominal p50 {d['p50']:.0f} p95 {d['p95']:.0f} max {d['max']:.0f} min; within 30 min of nominal {100*d['frac_within_30min_of_nominal']:.1f}%; of launch {100*d['frac_within_30min_of_launch']:.1f}%")
    for c in res["cycles"]:
        b = c["strict_bands"]
        print(f"{c['cycle']} reports {c['reports']} TEMP {c['profiles_with_TEMP_parts']} strict {c['strict']} (T {c['strict_with_T']}, uv {c['strict_with_uv']}) by_t {c['by_t']} retro {c['retrospective_only']} outside {c['launch_outside_window']} noreceipt {c['received_missing']} | strict bands T/uv: "
              f"{b.get('850-1100',{}).get('profiles_with_T',0)}/{b.get('850-1100',{}).get('profiles_with_uv',0)}, {b.get('500-850',{}).get('profiles_with_T',0)}/{b.get('500-850',{}).get('profiles_with_uv',0)}, {b.get('0-500',{}).get('profiles_with_T',0)}/{b.get('0-500',{}).get('profiles_with_uv',0)} | grid1000km strict {100*c['grid_1000km_strict']['fraction_area']:.1f}% time_ok {100*c['grid_1000km_time_ok']['fraction_area']:.1f}%")


# ---------------------------------------------------------------------------------------------- lookback windows 6/12/24 h
MANDATORY = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 70, 50, 30, 20, 10]


def audit_windows(decoded_dir: Path, cycles, windows=(6, 12, 24), latency_min: int = LATENCY_MIN, ascent_minutes: float = 90.0, tag: str | None = None) -> dict:
    """Availability of ALREADY-ARRIVED radiosonde reports in the past W hours for each analysis time t.

    strict   : launch in (t-W, t] and TEMP parts received <= t+30 min  (real-time main line; whole-profile rule, no per-level time)
    by_t     : launch in (t-W, t] and received <= t                   (sensitivity)
    next_cycle: launch in (t-W, t] and received <= t+6h30             (reported only; NOT usable for the real-time experiment)
    time_ok  : launch in (t-W, t] regardless of receipt               (retrospective)
    Per level counts use exact mandatory pressures; causality of individual levels cannot be verified (no per-level time),
    so the fraction of strict profiles launched >= ascent_minutes before t is reported as the only provable bound.
    """
    rep, parts, lev = read_decoded(decoded_dir, tag)
    lev = levels_with_uv(lev)
    rep["file_cycle"] = rep.file.map(lambda f: pd.Timestamp(__import__("re").search(r"(\d{8})\.t(\d{2})z", f).group(1) + " " + __import__("re").search(r"(\d{8})\.t(\d{2})z", f).group(2) + ":00"))
    out = {"generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"), "source": "NNJA conv/convbufr/adpupa (decoded parquet)", "windows": list(windows), "latency_min": latency_min,
           "ascent_minutes": ascent_minutes, "level_time": "none; whole profile bounded by its TEMP-part receipt", "cycles": [], "summary": {}}
    for t in cycles:
        t = pd.Timestamp(t)
        sub = rep.loc[rep.file_cycle <= t]                      # only files of cycles up to t (no future file)
        pp = parts.loc[parts.file.isin(sub.file)]
        entry = {"cycle": t.isoformat(), "hour": int(t.hour)}
        for W in windows:
            sel = select_profiles(sub, pp, t, W, latency_min).loc[lambda d: d.n_temp_parts.fillna(0) > 0]
            s = sel.loc[sel.strict]
            lv = lev.loc[lev.profile_id.isin(s.profile_id)]
            bands = {name: {"profiles": int(sel.profile_id.isin(lv.loc[(lv.p_hpa >= p0) & (lv.p_hpa < p1), "profile_id"]).nunique()) if p1 <= 1100 else int(sel.profile_id.isin(lv.loc[lv.p_hpa >= p0, "profile_id"]).nunique()),
                            "profiles_with_T": int(sel.profile_id.isin(lv.loc[(lv.p_hpa >= p0) & (lv.p_hpa < p1) & lv.t_k.notna(), "profile_id"]).nunique()) if p1 <= 1100 else int(sel.profile_id.isin(lv.loc[(lv.p_hpa >= p0) & lv.t_k.notna(), "profile_id"]).nunique()),
                            "profiles_with_uv": int(sel.profile_id.isin(lv.loc[(lv.p_hpa >= p0) & (lv.p_hpa < p1) & lv.u_ms.notna(), "profile_id"]).nunique()) if p1 <= 1100 else int(sel.profile_id.isin(lv.loc[(lv.p_hpa >= p0) & lv.u_ms.notna(), "profile_id"]).nunique()),
                            "levels": int(((lv.p_hpa >= p0) & (lv.p_hpa < p1)).sum()) if p1 <= 1100 else int((lv.p_hpa >= p0).sum())} for name, (p0, p1) in zip(("ge850", "500_850", "lt500"), RADIOSONDE_BANDS)}
            mand = {str(p): {"T": int(lv.loc[lv.p_hpa.round(0) == p, "profile_id"][lv.t_k.notna()].nunique()), "uv": int(lv.loc[lv.p_hpa.round(0) == p, "profile_id"][lv.u_ms.notna()].nunique())} for p in MANDATORY}
            age = s.age_min.dropna()
            entry[f"W{W}"] = {"in_window": int(sel.time_ok.sum()), "strict": int(len(s)), "by_t": int(sel.by_t.sum()), "next_cycle": int((sel.time_ok & sel.received.notna() & (sel.received <= t + pd.Timedelta(minutes=390))).sum()),
                              "retrospective_only": int(sel.retrospective_only.sum()), "received_missing": int(sel.received_missing.sum()), "launch_basis_nominal": int((sel.time_basis == "nominal").sum()),
                              "strict_launched_ge_ascent_before_t": int((s.age_min >= ascent_minutes).sum()),
                              "age_min_p5_p50_p95": [float(np.percentile(age, 5)), float(np.percentile(age, 50)), float(np.percentile(age, 95))] if len(age) else None,
                              "strict_bands": bands, "strict_mandatory_level_profiles": mand,
                              "grid_1000km_strict": grid_coverage(s.lat.to_numpy(), s.lon.to_numpy()), "grid_1000km_time_ok": grid_coverage(sel.loc[sel.time_ok, "lat"].to_numpy(), sel.loc[sel.time_ok, "lon"].to_numpy()),
                              "grid_1000km_next_cycle": grid_coverage(sel.loc[sel.time_ok & sel.received.notna() & (sel.received <= t + pd.Timedelta(minutes=390)), "lat"].to_numpy(), sel.loc[sel.time_ok & sel.received.notna() & (sel.received <= t + pd.Timedelta(minutes=390)), "lon"].to_numpy())}
        out["cycles"].append(entry)
    # summary by phase and window
    summ = {}
    for W in windows:
        for ph in (0, 6, 12, 18):
            e = [c[f"W{W}"] for c in out["cycles"] if c["hour"] == ph]
            summ[f"W{W}_{ph:02d}Z"] = {"in_window_med": float(np.median([x["in_window"] for x in e])), "strict_med": float(np.median([x["strict"] for x in e])), "strict_min": int(min(x["strict"] for x in e)), "strict_max": int(max(x["strict"] for x in e)),
                                      "by_t_med": float(np.median([x["by_t"] for x in e])), "next_cycle_med": float(np.median([x["next_cycle"] for x in e])), "retro_med": float(np.median([x["retrospective_only"] for x in e])),
                                      "age_p50_med": float(np.median([x["age_min_p5_p50_p95"][1] for x in e if x["age_min_p5_p50_p95"]])) if any(x["age_min_p5_p50_p95"] for x in e) else None,
                                      "launched_ge_ascent_med": float(np.median([x["strict_launched_ge_ascent_before_t"] for x in e])),
                                      "area_strict_med_pct": 100 * float(np.median([x["grid_1000km_strict"]["fraction_area"] for x in e])), "area_time_ok_med_pct": 100 * float(np.median([x["grid_1000km_time_ok"]["fraction_area"] for x in e])),
                                      "area_next_cycle_med_pct": 100 * float(np.median([x["grid_1000km_next_cycle"]["fraction_area"] for x in e])),
                                      "T_profiles_ge850_med": float(np.median([x["strict_bands"]["ge850"]["profiles_with_T"] for x in e])), "T_profiles_500_850_med": float(np.median([x["strict_bands"]["500_850"]["profiles_with_T"] for x in e])), "T_profiles_lt500_med": float(np.median([x["strict_bands"]["lt500"]["profiles_with_T"] for x in e]))}
    out["summary"] = summ
    return out


def windows_markdown(res: dict, path: Path):
    L = ["# 历史探空可用性（过去 6/12/24 h，已到报，接收 ≤ t+30 min）", "",
         f"源：{res['source']}；{len(res['cycles'])} 个试点周期（2021-01/04/07/10 各 15–16 日 × 4 相位）；到报截止 t+{res['latency_min']} min；整条廓线受 TEMP 部分最晚到报时间限制（无逐层时间）；" 
         f"可证明的因果性上界：放球时刻 ≥ {res['ascent_minutes']:.0f} min 早于 t（典型升空时长）的严格廓线数。`next_cycle`（≤ t+6h30）与 `time_ok`（不看到报）仅作报告，**不用于实时主实验**。", "",
         "| 窗口 | 相位 | 窗口内 TEMP 廓线 (中位) | 严格组 中位 (min–max) | 其中放球 ≥90 min 前 | 年龄 p50 (min) | 收到 ≤ t | 收到 ≤ t+6h30 | 仅回顾组 | 面积 ≤1000 km：严格 / 下一周期 / 不看到报 | 严格组含 T 的廓线：≥850 / 500–850 / <500 |", "|---|---|---:|---|---:|---:|---:|---:|---:|---|---|"]
    for key, s in res["summary"].items():
        W, ph = key.split("_")
        L.append(f"| {W[1:]} h | {ph} | {s['in_window_med']:.0f} | **{s['strict_med']:.0f}** ({s['strict_min']}–{s['strict_max']}) | {s['launched_ge_ascent_med']:.0f} | {s['age_p50_med'] if s['age_p50_med'] is None else round(s['age_p50_med'])} | {s['by_t_med']:.0f} | {s['next_cycle_med']:.0f} | {s['retro_med']:.0f} | {s['area_strict_med_pct']:.1f}% / {s['area_next_cycle_med_pct']:.1f}% / {s['area_time_ok_med_pct']:.1f}% | {s['T_profiles_ge850_med']:.0f} / {s['T_profiles_500_850_med']:.0f} / {s['T_profiles_lt500_med']:.0f} |")
    L += ["", "## 逐周期严格组各规定层含 T 的廓线数（中位 over cycles）", "", "| 窗口 | 相位 | " + " | ".join(str(p) for p in MANDATORY) + " |", "|---|---|" + "---|" * len(MANDATORY)]
    for W in res["windows"]:
        for ph in (0, 6, 12, 18):
            e = [c[f"W{W}"]["strict_mandatory_level_profiles"] for c in res["cycles"] if c["hour"] == ph]
            L.append(f"| {W} h | {ph:02d}Z | " + " | ".join(f"{np.median([x[str(p)]['T'] for x in e]):.0f}" for p in MANDATORY) + " |")
    path.write_text("\n".join(L) + "\n")
