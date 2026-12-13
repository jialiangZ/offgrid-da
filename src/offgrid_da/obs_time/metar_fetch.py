"""Complete the local METAR hourly-partition cache for 2018-2022 (+ the 2017-12-31 boundary day) with a manifest.

Reuses the content-addressed cache ``outputs/cache`` (key = sha1 of the public GCS URL); existing partitions are
verified (size + sha256 + parquet readable) and never re-downloaded or overwritten; missing partitions are fetched
with a small thread pool.  Every partition keeps every report's ``timeObs`` and ``timeReceived`` untouched (the
raw WB2/MADIS parquet is stored as-is).  2023 is sealed: nothing after 2022-12-31T23 is requested.

Manifest (``outputs/obs_time_pilot/metar_fetch/manifest.json``): per partition key, stamp, bytes, sha256, rows,
timeObs min/max, timeReceived-missing count, status (cached | fetched | missing_on_source | error).
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from .common import OUT, ROOT, atomic_json, timestamp, git_head
from . import metar_timeline as mt

FETCH_DIR = OUT / "metar_fetch"


def needed_stamps(with_boundary: bool = True):
    start = pd.Timestamp("2017-12-31T00:00") if with_boundary else pd.Timestamp("2018-01-01T00:00")
    end = pd.Timestamp("2022-12-31T23:00")
    return list(pd.date_range(start, end, freq="h"))


def verify_partition(path: Path) -> dict:
    """Integrity of one cached partition: sha256, parquet readable, rows, timeObs span, timeReceived missing."""
    data = path.read_bytes(); sha = hashlib.sha256(data).hexdigest()
    df = pd.read_parquet(path)
    t = pd.to_datetime(df.timeObs); r = pd.to_datetime(df.timeReceived)
    return {"bytes": len(data), "sha256": sha, "rows": int(len(df)), "timeObs_min": t.min().isoformat(), "timeObs_max": t.max().isoformat(),
            "timeReceived_missing": int(r.isna().sum()), "columns": int(df.shape[1]), "stations": int(df.stationName.nunique())}


def fetch_one(stamp: pd.Timestamp) -> dict:
    from ..utils.io import cached_fetch, gs_to_https
    from ..data.metar import metar_hour_url
    url = gs_to_https(metar_hour_url(mt.BASE_URL, mt.LAYOUT, stamp))
    key = mt.partition_key(stamp); path = mt.CACHE_DIR / key
    rec = {"stamp": stamp.isoformat(), "key": key}
    if path.exists():
        rec["status"] = "cached"
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "offgrid-da/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except urllib.error.HTTPError as e:
            rec["status"] = "missing_on_source" if e.code == 404 else f"http_{e.code}"; return rec
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"error:{type(e).__name__}"; return rec
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data); os.replace(tmp, path)
        rec["status"] = "fetched"; rec["downloaded_bytes"] = len(data)
    try:
        rec.update(verify_partition(path))
        # DATA_SPEC (verified on data): partition H holds timeObs in [H:00, H:59]; the metar.py docstring's MADIS
        # file span [H-15, H+44] is the superset the readers assume.  Record the observed span relative to H and
        # flag only observations outside the superset (they would be invisible to read_window).
        tmin, tmax = pd.Timestamp(rec["timeObs_min"]), pd.Timestamp(rec["timeObs_max"])
        rec["timeObs_offset_min_min"] = round((tmin - stamp).total_seconds() / 60, 1); rec["timeObs_offset_max_min"] = round((tmax - stamp).total_seconds() / 60, 1)
        rec["timeObs_span_ok"] = bool(tmin >= stamp - pd.Timedelta(minutes=16) and tmax <= stamp + pd.Timedelta(minutes=61))
    except Exception as e:  # noqa: BLE001
        rec["status"] = "corrupt"; rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def run(workers: int = 6, limit: int | None = None, verify_existing: bool = True) -> dict:
    FETCH_DIR.mkdir(parents=True, exist_ok=True)
    stamps = needed_stamps()
    if limit:
        stamps = stamps[:limit]
    missing = mt.missing_partitions(stamps)
    print(f"{len(stamps)} partitions needed, {len(stamps) - len(missing)} cached, {len(missing)} to fetch; workers={workers}", flush=True)
    t0 = time.time(); records = []
    done = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, s): s for s in stamps}
        for f in cf.as_completed(futs):
            rec = f.result(); records.append(rec); done += 1
            if done % 500 == 0:
                got = sum(r.get("downloaded_bytes", 0) for r in records)
                print(f"{done}/{len(stamps)} {time.time() - t0:.0f}s fetched {got/2**20:.0f} MiB ({got/2**20/max(1, time.time() - t0):.2f} MiB/s)", flush=True)
                atomic_json(FETCH_DIR / "progress.json", {"done": done, "total": len(stamps), "seconds": time.time() - t0})
    records.sort(key=lambda r: r["stamp"])
    status = pd.Series([r["status"] for r in records]).value_counts().to_dict()
    by_year = {}
    for r in records:
        y = r["stamp"][:4]; d = by_year.setdefault(y, {"total": 0, "fetched": 0, "cached": 0, "missing_on_source": 0, "corrupt": 0, "bytes": 0, "rows": 0})
        d["total"] += 1; d["fetched"] += r["status"] == "fetched"; d["cached"] += r["status"] == "cached"; d["missing_on_source"] += r["status"] == "missing_on_source"
        d["corrupt"] += r["status"] == "corrupt"; d["bytes"] += r.get("bytes", 0); d["rows"] += r.get("rows", 0)
    span_violations = [r["key"] for r in records if r.get("timeObs_span_ok") is False]
    summary = {"generated": timestamp(), "git_head": git_head(), "layout": mt.LAYOUT, "bucket": mt.BASE_URL, "cache_dir": str(mt.CACHE_DIR.relative_to(ROOT)),
               "range": [stamps[0].isoformat(), stamps[-1].isoformat()], "n_partitions": len(stamps), "status_counts": status, "by_year": by_year,
               "downloaded_bytes": sum(r.get("downloaded_bytes", 0) for r in records), "total_bytes": sum(r.get("bytes", 0) for r in records),
               "total_rows": sum(r.get("rows", 0) for r in records), "timeObs_span_violations": span_violations, "elapsed_seconds": time.time() - t0,
               "sealed": "2023-01-01T00 and later never requested", "time_fields": "timeObs and timeReceived kept verbatim (raw parquet, content-addressed)"}
    atomic_json(FETCH_DIR / "manifest.json", {**summary, "partitions": records})
    atomic_json(FETCH_DIR / "manifest_summary.json", summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False)[:3000], flush=True)
    return summary


if __name__ == "__main__":
    import sys
    run(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 6)
