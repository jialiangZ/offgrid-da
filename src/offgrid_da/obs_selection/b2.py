"""B2 supplementary screening (plan @ e2ef36b §B2.1–B2.4): frozen 2020 validation dates, an independent 4 GiB download ledger
(first-round ledger kept read-only and reported cumulatively), and B2-specific streams.

Validation dates (plan §B2.1): for month index m = 0..11 and day index d = 0,1,2 (days 5, 15, 25), UTC hour = 6 × [(m + d) mod 4]
→ 36 dates, 9 per phase, 9 per season.  Fit set stays 2018–2019 (first-round monthly-15th 00Z cycles, optionally extended to the
same design); 2021 pilot cycles are for engineering checks only; 2022 not used; 2023 sealed.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from .common import OUT, NNJA_BUCKET, NNJA_PREFIX, GIB, MIB, atomic_json, timestamp, git_head

B2_DIR = OUT / "b2"
B2_RAW = B2_DIR / "raw"
B2_DECODED = B2_DIR / "decoded"
B2_BUDGET_BYTES = 4 * GIB
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}

B2_STREAMS = {
    "S1_sfcshp": {"prefix": f"{NNJA_PREFIX}/conv/convbufr/sfcshp", "stem": "sfcshp.bufr_d.nr", "candidate": "S1", "note": "surface ship/marine BUFR (NCEP decode, receipt per report)"},
    "S2_adpsfc": {"prefix": f"{NNJA_PREFIX}/conv/convbufr/adpsfc", "stem": "adpsfc.bufr_d.nr", "candidate": "S2/S1", "note": "land surface BUFR (SYNOP + METAR copies) and possibly fixed buoys"},
    "S4_aircar": {"prefix": f"{NNJA_PREFIX}/conv/convbufr/aircar", "stem": "aircar.bufr_d.nr", "candidate": "S4", "note": "ACARS"},
    "S4_aircft": {"prefix": f"{NNJA_PREFIX}/conv/convbufr/aircft", "stem": "aircft.bufr_d.nr", "candidate": "S4", "note": "AMDAR"},
    "S5_ascatw": {"prefix": f"{NNJA_PREFIX}/conv/convbufr/ascatw", "stem": "ascatw.bufr_d.nr", "candidate": "S5", "note": "ASCAT 50 km wind (no receipt)"},
}


def validation_dates(year: int = 2020) -> pd.DataFrame:
    rows = []
    for m in range(12):
        for di, day in enumerate((5, 15, 25)):
            h = 6 * ((m + di) % 4)
            rows.append({"year": year, "month_idx": m, "day_idx": di, "date": f"{year}-{m + 1:02d}-{day:02d}", "hour": h, "season": SEASON[m + 1],
                         "cycle": pd.Timestamp(f"{year}-{m + 1:02d}-{day:02d} {h:02d}:00")})
    return pd.DataFrame(rows)


def round1_ledger() -> dict:
    return json.loads((OUT / "download_ledger.json").read_text())


def b2_ledger() -> dict:
    p = B2_DIR / "download_ledger.json"
    if not p.exists():
        r1 = round1_ledger()
        return {"generated": timestamp(), "git_head": git_head(), "budget_bytes": B2_BUDGET_BYTES, "round1_used_bytes": r1.get("total_bytes", 0), "round1_n_objects": len(r1.get("files", [])),
                "note": "B2 ledger is independent of (and additive to) the first-round ledger; first-round files reused from outputs/obs_selection_h6/raw are listed with bytes=0, reused=True", "files": []}
    return json.loads(p.read_text())


def b2_used_bytes() -> int:
    return int(sum(f["bytes"] for f in b2_ledger()["files"] if not f.get("reused")))


def record(stream: str, key: str, path: Path, seconds: float, reused: bool = False, version: str | None = None, note: str = "") -> dict:
    led = b2_ledger()
    entry = {"stream": stream, "key": key, "path": str(path), "bytes": 0 if reused else path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
             "seconds": round(seconds, 2), "reused": reused, "version": version, "note": note, "recorded": timestamp()}
    led["files"] = [f for f in led["files"] if f["key"] != key]
    led["files"].append(entry)
    led["used_bytes"] = int(sum(f["bytes"] for f in led["files"] if not f.get("reused")))
    led["cumulative_with_round1_bytes"] = led["used_bytes"] + led["round1_used_bytes"]
    atomic_json(B2_DIR / "download_ledger.json", led)
    return entry


def download(stream: str, valid, budget: int | None = None, round1_fallback: Path | None = None, note: str = "") -> Path:
    """Download one B2 stream object under the 4 GiB B2 ledger; if the identical object exists from round 1 (``round1_fallback``),
    it is hard-linked and recorded as reused (0 new bytes).  HEAD checks the size before committing budget."""
    s = B2_STREAMS[stream]; v = pd.Timestamp(valid)
    key = f"{s['prefix']}/{v.year}/{v.month:02d}/gdas.{v.strftime('%Y%m%d')}.t{v.hour:02d}z.{s['stem']}"
    dst = B2_RAW / stream / Path(key).name
    if dst.exists():
        return dst
    limit = B2_BUDGET_BYTES if budget is None else budget
    if round1_fallback is not None and round1_fallback.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        import os
        os.link(round1_fallback, dst)
        record(stream, key, dst, 0.0, reused=True, version="round1-object", note="hard link to first-round download; " + note)
        return dst
    req = urllib.request.Request(f"{NNJA_BUCKET}/{key}", method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Length"]); lm = r.headers.get("Last-Modified")
    if b2_used_bytes() + size > limit:
        raise RuntimeError(f"B2 budget exceeded: used {b2_used_bytes() / MIB:.1f} MiB + {size / MIB:.1f} MiB > {limit / GIB:.2f} GiB ({key})")
    dst.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with urllib.request.urlopen(f"{NNJA_BUCKET}/{key}", timeout=600) as r, dst.open("wb") as f:
        while True:
            chunk = r.read(8 * 2 ** 20)
            if not chunk:
                break
            f.write(chunk)
    record(stream, key, dst, time.time() - t0, version=lm, note=note)
    return dst
