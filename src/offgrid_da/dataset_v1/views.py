"""D1/D4 — per-cycle views of the ACARS and drifting-buoy canonical records (window, receipt rule, de-duplication; no thinning).

For every analysis time t the two NNJA objects named t−6 h and t are read from the canonical layer (exact names: a file named t
holds reports observed ≈ t−3h15 … t+3h15, the file t−6 h the rest of the window; the t+6 h file never contributes).  Rule
(versioned in ``VIEW_PARAMS``):

  1. report-level QC pass (``canonical.REJECT`` bits clear), at least one usable variable, verifiable receipt;
  2. ``t − 6 h < obs_time ≤ t`` — **open lower bound** (``lower_bound="open"``); the historical C0/C0+ audits used ``≤`` on both
     ends (``"closed"``), kept here as a parameter so the old counts can be reproduced and the difference reported;
  3. ``received ≤ t + 30 min`` (no later correction is ever used in place of what was available at t);
  4. de-duplication by a stable key, earliest receipt wins (first transmission): ACARS (platform, obs minute, 0.001° position),
     drifters (platform, obs minute); a **masked** platform identifier (MASKSTID / absent) is replaced by a content key
     (0.01° position, obs minute) so anonymous platforms are never merged into one station.

Output per cycle ``cycles/<source>/<YYYY>/<YYYYMMDDTHH>.npz`` (physical units, nothing model-specific) + funnel; the per-year
manifest records the archive status of every cycle: ``ok`` | ``partial_archive`` (one of the two objects missing in the archive)
| ``archive_missing`` (both missing — confirmed unrecoverable gap → explicit empty block) | ``decode_failed`` | ``empty``
(objects present but no report passes steps 1–3 — a legitimate empty window).  Thinning, platform caps, normalisation, innovations
and neighbour selection are NOT part of this layer (``features.py`` / the dataset build them with their own signatures).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CYCLES, CANON, OUT, STREAMS, WINDOW_H, LATENCY_MIN, atomic_json, timestamp, git_head, read_json, canonical_path, stamp_of, stamp_to_ts, all_cycles
from .canonical import REJECT, V_T, V_UV, V_PMSL, SCHEMA_VERSION as CANON_SCHEMA

VIEW_PARAMS = {"window_h": WINDOW_H, "latency_min": LATENCY_MIN, "lower_bound": "open", "upper_bound": "closed", "dedup": "stable key, earliest receipt (first transmission wins)",
               "masked_platform_key": "content key (0.01 deg position, obs minute)", "read_range": "canonical objects named t-6h and t (exact names)", "thinning": "none"}
SCHEMA_VERSION = "dataset_v1.cycle_view/2"   # 2: no per-record object arrays (p_source / s1_class as int8 codes + code tables; platform ids only in the platform table)
STATUS = ("ok", "partial_archive", "archive_missing", "decode_failed", "empty")
EPOCH = pd.Timestamp("2018-01-01T00:00:00Z")     # canonical timestamps are tz-aware UTC


import os as _os
def view_dir(source: str) -> Path:
    """Directory of a source's cycle views; OFFGRID_DA_<SOURCE>_VIEW_DIR overrides it for layout comparisons (default CYCLES/<source>)."""
    return Path(_os.environ.get(f"OFFGRID_DA_{source.upper()}_VIEW_DIR", CYCLES / source))


def view_path(source: str, valid) -> Path:
    v = pd.Timestamp(valid)
    return view_dir(source) / f"{v.year}" / (stamp_of(valid) + ".npz")


def rule_sources() -> dict:
    """Source of the functions and constants that implement the view RULE (not the whole module: adding helpers does not change the signature)."""
    import inspect
    from . import canonical as C
    return {"build_view": inspect.getsource(build_view), "_platform_key": inspect.getsource(_platform_key), "thin_aircraft_legacy": "n/a (not applied in views)",
            "canonical_reject_bits": C.REJECT, "canonical_var_bits": [C.V_T, C.V_UV, C.V_PMSL], "canonical_std_atm": inspect.getsource(C.std_atm_pressure_hpa), "canonical_standardize": inspect.getsource(C.standardize_aircar) + inspect.getsource(C.standardize_sfcshp) + inspect.getsource(C._s1_class) + inspect.getsource(C.wind_uv) + inspect.getsource(C._base)}


def signature() -> str:
    return hashlib.sha256(json.dumps({"schema": SCHEMA_VERSION, "canonical_schema": CANON_SCHEMA, "params": VIEW_PARAMS, "rule": rule_sources()}, sort_keys=True).encode()).hexdigest()


def _read_canonical(stream: str, valid) -> tuple[pd.DataFrame | None, str]:
    p = canonical_path(stream, valid)
    if not p.exists():
        return None, "missing"
    df = pd.read_parquet(p)
    if not len(df):
        return df, "empty_file"
    return df, "ok"


def _platform_key(df: pd.DataFrame) -> pd.Series:
    masked = df["platform_masked"].to_numpy()
    key = df["platform_id"].astype(object).where(~df["platform_masked"], None)
    content = "MASKED:" + df["lat"].round(2).astype(str) + ":" + df["lon"].round(2).astype(str)
    return pd.Series(np.where(masked, content, key.astype(str)), index=df.index, dtype=object)


def build_view(source: str, valid, lower_bound: str = "open", latency_min: int = LATENCY_MIN, window_h: int = WINDOW_H) -> tuple[dict, dict]:
    """One cycle of one source → (arrays, funnel).  ``source`` is 'aircraft' or 'drifter'."""
    if source not in ("aircraft", "drifter"):
        raise ValueError(f"source must be 'aircraft' or 'drifter', got {source!r}")
    stream = "aircar" if source == "aircraft" else "sfcshp"
    valid = pd.Timestamp(valid).tz_localize("UTC") if pd.Timestamp(valid).tzinfo is None else pd.Timestamp(valid).tz_convert("UTC"); t0 = time.time()
    funnel = {"source": source, "stream": stream, "valid": valid.isoformat(), "params": {**VIEW_PARAMS, "lower_bound": lower_bound, "latency_min": latency_min, "window_h": window_h}, "files": {}}
    frames = []
    for dh in (-window_h, 0):
        f = valid + pd.Timedelta(hours=dh)
        df, st = _read_canonical(stream, f)
        funnel["files"][f.strftime("%Y%m%dT%H")] = {"status": st, "path": str(canonical_path(stream, f)), "rows": int(len(df)) if df is not None else 0,
                                                     "sha256": hashlib.sha256(canonical_path(stream, f).read_bytes()).hexdigest() if canonical_path(stream, f).exists() else None}
        if df is not None and len(df):
            df = df.copy(); df["file_idx"] = 0 if dh < 0 else 1; frames.append(df)
    sts = [v["status"] for v in funnel["files"].values()]
    if all(s == "missing" for s in sts):
        return _empty(source, valid, funnel, "archive_missing")
    if any(s == "missing" for s in sts) or any(s == "empty_file" for s in sts):
        funnel["archive_note"] = "one of the two window objects is absent/empty in the archive; the window is only partially covered"
        partial = True
    else:
        partial = False
    if not frames:
        return _empty(source, valid, funnel, "decode_failed" if not partial else "partial_archive")
    df = pd.concat(frames, ignore_index=True)
    funnel["n_raw_rows"] = int(len(df)); funnel["rows_by_file"] = {k: int(v["rows"]) for k, v in funnel["files"].items()}
    ok = ((df["qc_flags"].to_numpy() & REJECT) == 0) & (df["var_ok"].to_numpy() > 0)
    funnel["n_report_qc_pass"] = int(ok.sum())
    funnel["n_rejected_qc"] = int((~ok).sum())
    d = df.loc[ok]
    age = ((valid - d["obs_time"]).dt.total_seconds() / 3600.0).to_numpy()
    inwin = (age >= 0) & ((age < window_h) if lower_bound == "open" else (age <= window_h))
    funnel["n_future_after_t"] = int((age < 0).sum()); funnel["n_outside_window_before"] = int((age > window_h).sum()); funnel["n_on_lower_boundary_excluded"] = int((age == window_h).sum()) if lower_bound == "open" else 0
    d = d.loc[inwin]; funnel["n_in_window"] = int(len(d))
    receipt_ok = d["received"].notna().to_numpy() & (d["received"] <= valid + pd.Timedelta(minutes=latency_min)).to_numpy()
    funnel["n_receipt_missing_in_window"] = int((d["received"].isna()).sum()); funnel["n_receipt_after_cutoff_excluded"] = int((d["received"].notna() & (d["received"] > valid + pd.Timedelta(minutes=latency_min))).sum())
    d = d.loc[receipt_ok]; funnel["n_strict_before_dedup"] = int(len(d))
    if d.empty:
        return _empty(source, valid, funnel, "empty" if not partial else "partial_archive")
    # de-duplication: stable key, earliest receipt wins (first transmission), across both files
    d = d.assign(_pkey=_platform_key(d), _minute=d["obs_time"].dt.floor("min"))
    keys = ["_pkey", "_minute"] + (["lat3", "lon3"] if source == "aircraft" else [])
    if source == "aircraft":
        d = d.assign(lat3=d["lat"].round(3), lon3=d["lon"].round(3))
    d = d.sort_values(["received", "file_idx", "msg", "subset"], kind="stable")
    dup = d.duplicated(keys, keep="first")
    g = d.groupby(keys, sort=False)
    funnel["n_duplicates_dropped"] = int(dup.sum()); funnel["n_duplicate_groups"] = int((g.size() > 1).sum()); funnel["n_cross_file_duplicate_groups"] = int((g["file_idx"].nunique() > 1).sum())
    funnel["n_duplicate_values_mismatch"] = int(sum(1 for _, grp in g if len(grp) > 1 and not np.allclose(grp[["T_k", "u_ms", "v_ms"]].fillna(-9e9).to_numpy(), grp[["T_k", "u_ms", "v_ms"]].fillna(-9e9).to_numpy()[0])))
    funnel["n_after_dedup"] = int(len(d) - dup.sum())
    d = d.loc[~dup].reset_index(drop=True)
    # funnel by variable and platform
    vo = d["var_ok"].to_numpy()
    funnel.update({"n_tokens": int(len(d)), "n_with_T": int(((vo & V_T) > 0).sum()), "n_with_uv": int(((vo & V_UV) > 0).sum()), "n_with_pmsl": int(((vo & V_PMSL) > 0).sum()),
                   "n_platforms": int(d["_pkey"].nunique()), "n_platforms_masked": int(d.loc[d["platform_masked"], "_pkey"].nunique()),
                   "age_h_p50_p90": [round(float(x), 2) for x in np.percentile(-((d["obs_time"] - valid).dt.total_seconds() / 3600.0), [50, 90])],
                   "latency_min_p50_p95": [round(float(x), 1) for x in ((d["received"] - d["obs_time"]).dt.total_seconds() / 60.0).quantile([.5, .95])],
                   "p_hpa_p10_p50_p90": [round(float(x), 1) for x in d["p_hpa"].quantile([.1, .5, .9])] if source == "aircraft" else None,
                   "status": "ok" if not partial else "partial_archive"})
    if source == "drifter":
        funnel["tiwm_value_counts"] = {str(k): int(v) for k, v in d["tiwm"].value_counts(dropna=False).items()}
        funnel["s1_class_counts"] = {str(k): int(v) for k, v in d["s1_class"].value_counts().items()}
    else:
        funnel["p_source_counts"] = {str(k): int(v) for k, v in d["p_source"].value_counts().items()}
        funnel["frac_cruise_lt700"] = float((d["p_hpa"] < 700).mean())
    # compact arrays (physical units; locator = file_idx, msg, subset into the canonical objects)
    plats = pd.Index(sorted(d["_pkey"].unique()))
    pidx = plats.get_indexer(d["_pkey"])
    pid_display = d.groupby("_pkey")["platform_id"].first().reindex(plats)
    arr = {"schema_version": np.array(SCHEMA_VERSION), "signature": np.array(signature()), "valid_time": np.array(valid.isoformat()), "source": np.array(source),
           "file_idx": d["file_idx"].to_numpy(dtype=np.int8), "msg": d["msg"].to_numpy(dtype=np.int32), "subset": d["subset"].to_numpy(dtype=np.int32),
           "file_names": np.array([funnel["files"][k]["path"] for k in sorted(funnel["files"])] + [""] * (2 - len(funnel["files"])), dtype=object),
           "platform_idx": pidx.astype(np.int32), "platform_key": np.array(plats.to_numpy(dtype=object), dtype=object), "platform_id": np.array(pid_display.astype(object).where(pid_display.notna(), None).to_numpy(dtype=object), dtype=object),   # platform table (S entries)
           "platform_masked": d.groupby("_pkey")["platform_masked"].first().reindex(plats).fillna(True).to_numpy(dtype=bool),
           "lat": d["lat"].to_numpy(dtype=np.float64), "lon": d["lon"].to_numpy(dtype=np.float64), "elev_m": d["elev_m"].to_numpy(dtype=np.float32),
           "obs_s": ((d["obs_time"] - EPOCH).dt.total_seconds()).to_numpy(dtype=np.int64), "recv_s": ((d["received"] - EPOCH).dt.total_seconds()).to_numpy(dtype=np.int64),
           "qc_flags": d["qc_flags"].to_numpy(dtype=np.int32), "var_ok": d["var_ok"].to_numpy(dtype=np.int8),
           "T_k": d["T_k"].to_numpy(dtype=np.float32), "u_ms": d["u_ms"].to_numpy(dtype=np.float32), "v_ms": d["v_ms"].to_numpy(dtype=np.float32), "wdir_deg": d["wdir_deg"].to_numpy(dtype=np.float32), "wspd_ms": d["wspd_ms"].to_numpy(dtype=np.float32),
           "rsrd": d["rsrd"].fillna(-1).astype("int32").to_numpy(), "bbb_present": d["bbb"].notna().to_numpy(dtype=bool), "corn": d["corn"].fillna(-1).astype("int32").to_numpy(),
           "window_h": np.array(window_h), "lower_bound": np.array(lower_bound), "latency_min": np.array(latency_min)}
    if source == "aircraft":
        psrc_codes = ["prlc_direct", "flvl_std_atm", "flvlst_std_atm", "psal_std_atm", "ialt_std_atm"]
        pcode = d["p_source"].map({n: i for i, n in enumerate(psrc_codes)}).fillna(-1).astype(np.int8).to_numpy()
        arr.update({"p_hpa": d["p_hpa"].to_numpy(dtype=np.float32), "p_source_code": pcode, "p_source_codes": np.array(psrc_codes + ["none"], dtype=object),
                    "prlc_pa": d["prlc_pa"].to_numpy(dtype=np.float32), "ialt_m": d["ialt_m"].to_numpy(dtype=np.float32), "pof": d["pof"].fillna(-127).astype("int8").to_numpy(), "dpof": d["dpof"].fillna(-127).astype("int8").to_numpy(),
                    "qmat": d["qmat"].fillna(-1).astype("int8").to_numpy(), "qmwn": d["qmwn"].fillna(-1).astype("int8").to_numpy()})
    else:
        arr.update({"pmsl_pa": d["pmsl_pa"].to_numpy(dtype=np.float32), "pres_pa": d["pres_pa"].to_numpy(dtype=np.float32), "sst_k": d["sst_k"].to_numpy(dtype=np.float32),
                    "tiwm": d["tiwm"].fillna(-1).astype("int16").to_numpy(), "hsaws_m": d["hsaws_m"].to_numpy(dtype=np.float32),
                    "s1_class_code": np.zeros(len(d), np.int8), "s1_class_codes": np.array(["drifting_buoy"], dtype=object), "qmat": d["qmat"].fillna(-1).astype("int8").to_numpy(), "qmwn": d["qmwn"].fillna(-1).astype("int8").to_numpy(), "qmpr": d["qmpr"].fillna(-1).astype("int8").to_numpy()})
    arr["funnel"] = np.array(json.dumps(funnel, default=str))
    # invariants
    age_h = -arr["obs_s"] / 3600.0 + (valid - EPOCH).total_seconds() / 3600.0
    assert np.all(age_h >= 0) and np.all(age_h < window_h if lower_bound == "open" else age_h <= window_h)
    assert np.all(arr["recv_s"] <= (valid - EPOCH).total_seconds() + latency_min * 60)
    assert not pd.DataFrame({"k": arr["platform_idx"], "m": arr["obs_s"] // 60}).duplicated().any() if source == "drifter" else True   # dedup key unique (platform content key, obs minute)
    funnel["elapsed_seconds"] = round(time.time() - t0, 2)
    return arr, funnel


def _empty(source, valid, funnel, status):
    funnel["status"] = status; funnel["n_tokens"] = 0; funnel.setdefault("n_raw_rows", 0)
    arr = {"schema_version": np.array(SCHEMA_VERSION), "signature": np.array(signature()), "valid_time": np.array(pd.Timestamp(valid).isoformat()), "source": np.array(source), "status": np.array(status),
           "funnel": np.array(json.dumps(funnel, default=str)), "window_h": np.array(funnel["params"]["window_h"])}
    return arr, funnel


def _write(arr: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = path.with_suffix(path.suffix + ".tmp")
    with open(name, "wb") as f:
        np.savez_compressed(f, **arr)
    os.replace(name, path)
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def build(source: str, cycles, force: bool = False) -> list[dict]:
    sig = signature(); rows = []
    for valid in cycles:
        valid = pd.Timestamp(valid); path = view_path(source, valid)
        if path.exists() and not force:
            z = np.load(path, allow_pickle=True)
            if str(z["signature"]) == sig:
                f = json.loads(str(z["funnel"])); rows.append({k: v for k, v in f.items() if k not in ("files", "params")}); rows[-1]["status_file"] = "cached"; continue
        arr, funnel = build_view(source, valid)
        info = _write(arr, path)
        rows.append({**{k: v for k, v in funnel.items() if k not in ("files", "params")}, **info, "status_file": "built"})
    return rows


def _worker(args):
    source, day, sig = args
    return source, sig, build(source, pd.date_range(pd.Timestamp(day), periods=4, freq="6h"))


def run(sources=("aircraft", "drifter"), years=None, workers: int = 24) -> dict:
    import multiprocessing as mp
    from .common import storage_guard; storage_guard()
    years = years or (2018, 2019, 2020, 2021, 2022)
    sig = signature(); t0 = time.time()
    days = sorted({pd.Timestamp(c).normalize() for c in all_cycles(years)})
    tasks = [(s, d.isoformat(), sig) for s in sources for d in days]
    rows = {s: [] for s in sources}; n = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for source, s_, r in pool.imap_unordered(_worker, tasks, chunksize=4):
            assert s_ == sig; rows[source].extend(r); n += 1
            if n % 100 == 0:
                print(f"{n}/{len(tasks)} day-tasks {time.time() - t0:.0f}s", flush=True)
    out = {}
    for source in sources:
        df = pd.DataFrame(rows[source]).sort_values("valid")
        df["year"] = pd.to_datetime(df["valid"]).dt.year; df["month"] = pd.to_datetime(df["valid"]).dt.month; df["hour"] = pd.to_datetime(df["valid"]).dt.hour
        # archive status from the inventory for cycles that never got a view (should not happen: every cycle gets a file)
        CYCLES.joinpath(source).mkdir(parents=True, exist_ok=True)
        df.to_csv(CYCLES / source / "funnel.csv", index=False)
        man = {"generated": timestamp(), "git_head": git_head(), "schema": SCHEMA_VERSION, "signature": sig, "params": VIEW_PARAMS, "source": source, "years": list(years),
               "cycles": int(len(df)), "status_counts": {k: int(v) for k, v in df["status"].value_counts().items()} if len(df) else {},
               "bytes": int(df["bytes"].dropna().sum()) if len(df) else 0, "elapsed_seconds": round(time.time() - t0, 1), "sealed": "2023 not built"}
        atomic_json(CYCLES / source / "manifest.json", man)
        out[source] = man
        print(source, {k: v for k, v in man.items() if k != "params"}, flush=True)
    return out




def index_existing(sources=("aircraft", "drifter"), years=(2018, 2019, 2020, 2021, 2022)) -> dict:
    """Rebuild the per-source manifest and funnel table from the files on disk (after parallel / resumed builds); verifies every
    expected cycle of the years has a file with the current signature."""
    sig = signature(); out = {}
    for source in sources:
        rows = []; missing = []; stale = []
        for y in years:
            for v in stamp_iter(y):
                p = view_path(source, v)
                if not p.exists():
                    missing.append(stamp_of(v)); continue
                zz = np.load(p, allow_pickle=True)
                if str(zz["signature"]) != sig:
                    stale.append(stamp_of(v)); continue
                f = json.loads(str(zz["funnel"]))
                rows.append({"valid": f["valid"], "year": y, "month": pd.Timestamp(f["valid"]).month, "hour": pd.Timestamp(f["valid"]).hour, **{k: v2 for k, v2 in f.items() if k not in ("files", "params")}, "bytes": p.stat().st_size, "sha256": __import__("hashlib").sha256(p.read_bytes()).hexdigest()})
        df = pd.DataFrame(rows).sort_values("valid")
        df.to_csv(CYCLES / source / "funnel.csv", index=False)
        man = {"generated": timestamp(), "git_head": git_head(), "schema": SCHEMA_VERSION, "signature": sig, "params": VIEW_PARAMS, "source": source, "years": list(years), "cycles": int(len(df)),
               "cycles_expected": int(sum(len(stamp_iter(y)) for y in years)), "missing": missing, "stale_signature": stale,
               "status_counts": {k: int(v) for k, v in df["status"].value_counts().items()} if len(df) else {}, "bytes": int(df["bytes"].sum()) if len(df) else 0,
               "records_total": int(df["n_tokens"].sum()) if len(df) else 0, "records_median_per_cycle": float(df["n_tokens"].median()) if len(df) else None, "sealed": "2023 not built",
               "note": "manifest rebuilt from files (index_existing)"}
        atomic_json(CYCLES / source / "manifest.json", man); out[source] = man
        print(source, {k: v for k, v in man.items() if k not in ("params",)}, flush=True)
    return out


def stamp_iter(year):
    import pandas as pd
    return pd.date_range(f"{year}-01-01T00:00", f"{year}-12-31T18:00", freq="6h")




def _upgrade_one(args):
    """cycle_view/1 → /2 in place: per-record object arrays → int8 codes (+ code tables); per-record platform_id list dropped (table kept)."""
    source, valid, sig = args
    p = view_path(source, valid)
    if not p.exists():
        return 0
    zz = np.load(p, allow_pickle=True); arr = {k: zz[k] for k in zz.files}
    if str(arr["schema_version"]).endswith("/2"):
        return 0
    if "lat" in arr:
        if "p_source" in arr:
            codes = ["prlc_direct", "flvl_std_atm", "flvlst_std_atm", "psal_std_atm", "ialt_std_atm"]
            m = {n: i for i, n in enumerate(codes)}
            arr["p_source_code"] = np.array([m.get(str(v), -1) for v in arr["p_source"]], np.int8); arr["p_source_codes"] = np.array(codes + ["none"], dtype=object); del arr["p_source"]
        if "s1_class" in arr:
            arr["s1_class_code"] = np.zeros(len(arr["lat"]), np.int8); arr["s1_class_codes"] = np.array(["drifting_buoy"], dtype=object); del arr["s1_class"]
    arr["schema_version"] = np.array(SCHEMA_VERSION); arr["signature"] = np.array(sig)
    _write(arr, p)
    return 1


def upgrade_views(sources=("aircraft", "drifter"), years=(2018, 2019, 2020, 2021, 2022), workers: int = 24) -> dict:
    """One-off in-place upgrade of the cycle views to the compact schema /2 (same rule, same records; signature recomputed)."""
    sig = signature(); out = {}
    import multiprocessing as mp
    tasks = [(source, v, sig) for source in sources for y in years for v in stamp_iter(y)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_upgrade_one, tasks, chunksize=16)
    for source in sources:
        out[source] = {"upgraded": int(sum(1 for t, r in zip(tasks, res) if t[0] == source and r == 1)), "signature": sig}
        print(source, out[source], flush=True)
    index_existing(sources, years)
    return out


def _rewrite_one(args):
    source, valid, sig = args
    p = view_path(source, valid)
    zz = np.load(p, allow_pickle=True); arr = {k: zz[k] for k in zz.files}
    if str(arr["signature"]) == sig:
        return 0
    if "lat" in arr:
        t0 = (pd.Timestamp(str(arr["valid_time"])) - EPOCH).total_seconds(); age_h = (t0 - arr["obs_s"].astype(np.float64)) / 3600.0
        if not ((age_h >= 0) & (age_h < 6)).all() or (arr["recv_s"] > t0 + 1800).any():
            return -1
        if source == "drifter" and pd.DataFrame({"k": arr["platform_idx"], "m": arr["obs_s"] // 60}).duplicated().any():
            return -1
    arr["signature"] = np.array(sig); _write(arr, p)
    return 1


def rewrite_signature(sources=("aircraft", "drifter"), years=(2018, 2019, 2020, 2021, 2022), workers: int = 24) -> dict:
    """One-off after switching the signature to rule sources: files built with the identical rule keep their content; only the stored
    signature string is updated (invariants re-verified: window bounds, receipt cutoff, dedup key uniqueness)."""
    sig = signature(); out = {}
    import multiprocessing as mp
    tasks = [(source, v, sig) for source in sources for y in years for v in stamp_iter(y) if view_path(source, v).exists()]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(_rewrite_one, tasks, chunksize=16)
    for source in sources:
        idx = [i for i, t in enumerate(tasks) if t[0] == source]
        out[source] = {"rewritten": int(sum(1 for i in idx if res[i] == 1)), "already": int(sum(1 for i in idx if res[i] == 0)), "bad": [stamp_of(tasks[i][1]) for i in idx if res[i] == -1], "signature": sig}
        print(source, out[source], flush=True)
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "index":
    index_existing()
elif __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "rewrite":
    rewrite_signature(); index_existing()
elif __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "upgrade":
    upgrade_views()
elif __name__ == "__main__":
    run(workers=int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 24)
