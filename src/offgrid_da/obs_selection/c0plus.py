"""Phase C0+ (plan obs_selection_h6 @ c8f69b1): shared paths, download ledger and small helpers.

Outputs go to ``outputs/obs_selection_h6/c0plus/`` (never next to the C0/B2 products).  External downloads of this phase are limited
to (a) static scoring masks (ERA5 land-sea mask) and (b) adjacent NNJA files needed for the time-window / archive audit, under a
hard 1 GiB budget recorded object by object (``download_ledger.json``: url, bytes, sha256, seconds, Last-Modified).
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from .common import OUT as SELECTION_OUT, NNJA_BUCKET, NNJA_PREFIX, atomic_json, timestamp, git_head  # noqa: F401

C0PLUS_DIR = SELECTION_OUT / "c0plus"
RAW = C0PLUS_DIR / "raw"
MASK = C0PLUS_DIR / "mask"
DECODED = C0PLUS_DIR / "decoded"
AUDIT = C0PLUS_DIR / "audit"
PROFILE = C0PLUS_DIR / "profile"
LOGS = C0PLUS_DIR / "logs"
BUDGET_BYTES = 1 * 2 ** 30
ARCO_6H = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-6h-1440x721.zarr"
STREAMS = {"aircar": f"{NNJA_PREFIX}/conv/convbufr/aircar", "sfcshp": f"{NNJA_PREFIX}/conv/convbufr/sfcshp"}


def ledger() -> dict:
    p = C0PLUS_DIR / "download_ledger.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"created": timestamp(), "budget_bytes": BUDGET_BYTES, "files": []}


def used_bytes() -> int:
    return int(sum(f["bytes"] for f in ledger()["files"]))


def _record(entry: dict):
    led = ledger()
    led["files"] = [f for f in led["files"] if f["url"] != entry["url"]]
    led["files"].append(entry); led["used_bytes"] = int(sum(f["bytes"] for f in led["files"]))
    atomic_json(C0PLUS_DIR / "download_ledger.json", led)


def fetch(url: str, dst: Path, note: str = "") -> Path:
    """GET one object into ``dst`` under the phase budget (HEAD first); reuses an existing file (recorded, 0 new bytes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        known = any(f["url"] == url for f in ledger()["files"])
        _record({"url": url, "path": str(dst), "bytes": 0 if known else dst.stat().st_size, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "seconds": 0.0,
                 "reused": known, "version": "existing", "note": note + ("; already recorded" if known else "; file present from an earlier call in this phase (bytes counted)"), "recorded": timestamp()})
        return dst
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Length"]); lm = r.headers.get("Last-Modified")
    if used_bytes() + size > BUDGET_BYTES:
        raise RuntimeError(f"C0+ budget exceeded: used {used_bytes() / 2 ** 20:.1f} MiB + {size / 2 ** 20:.1f} MiB > 1 GiB ({url})")
    t0 = time.time()
    with urllib.request.urlopen(url, timeout=900) as r, dst.open("wb") as f:
        while True:
            chunk = r.read(8 * 2 ** 20)
            if not chunk:
                break
            f.write(chunk)
    _record({"url": url, "path": str(dst), "bytes": dst.stat().st_size, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 2),
             "reused": False, "version": lm, "note": note, "recorded": timestamp()})
    return dst


def nnja_url(stream: str, valid) -> tuple[str, str]:
    v = pd.Timestamp(valid)
    key = f"{STREAMS[stream]}/{v.year}/{v.month:02d}/gdas.{v.strftime('%Y%m%d')}.t{v.hour:02d}z.{stream}.bufr_d.nr"
    return f"{NNJA_BUCKET}/{key}", key


def nnja_exists(stream: str, valid) -> int | None:
    """Content-Length of the NNJA object or None when absent (HEAD only; no budget use)."""
    url, _ = nnja_url(stream, valid)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            return int(r.headers["Content-Length"])
    except Exception:  # noqa: BLE001
        return None
