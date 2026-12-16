"""obs_selection_h6 — Phase A/B resource survey for four additional observation sources on top of H6.

Experiment ID ``obs_selection_h6`` (plan: ``docs/OBSERVATION_SELECTION_PLAN.md``, commit e888f20).
Additive only: nothing under ``obs_time/``, frozen protocols, checkpoints or caches is modified.

Sources (plan §A1): S3q radiosonde humidity, S4 aircraft, S5 ASCAT, S6 AMV.  Everything is inventoried from the
public NNJA bucket (``s3://noaa-reanalyses-pds``, CC BY 4.0) by *listing only*; real samples are downloaded under a
hard 2 GiB budget (``DOWNLOAD_BUDGET_BYTES``) and recorded in a manifest with sha256.
Outputs live under ``outputs/obs_selection_h6/`` (git-ignored); only CSV/JSON/MD summaries are committed.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/obs_selection_h6"
RAW = OUT / "raw"
INV = OUT / "inventory"
DECODED = OUT / "decoded"
PROXY = OUT / "proxy"
PLAN_HEAD = "e888f20b05bccf15103bc95c1af3c24e9d3cad0d"  # plan version this survey executes
GIB = 2 ** 30
MIB = 2 ** 20
DOWNLOAD_BUDGET_BYTES = 2 * GIB          # plan §A1: A–B 新增外部下载合计上限
YEARS = (2018, 2019, 2020, 2021, 2022)   # train 2018–2020, val 2021, locked 2022; 2023 untouched
CYCLES_5Y = 7304                         # 5 years × 1460 6-hourly cycles (plan §A1.3 theoretical cap)
NNJA_BUCKET = "https://noaa-reanalyses-pds.s3.amazonaws.com"
NNJA_PREFIX = "observations/reanalysis"
VENV_BUFR = Path("/home/user/ssd/jialiang/offgrid-da/venv-bufr/bin/python")

# Stream registry.  ``subdir`` is appended under YYYY/MM/ when the archive nests files in a ``bufr/`` folder.
STREAMS = {
    "S3q_adpupa":   {"prefix": f"{NNJA_PREFIX}/conv/convbufr/adpupa", "subdir": "", "candidate": "S3q", "note": "upper-air BUFR (TEMP/PILOT, TMDP dew point per level); same files as S3"},
    "S4_aircar":    {"prefix": f"{NNJA_PREFIX}/conv/convbufr/aircar", "subdir": "", "candidate": "S4", "note": "AIRCAR (ACARS) aircraft reports, NCEP-decoded BUFR"},
    "S4_aircft":    {"prefix": f"{NNJA_PREFIX}/conv/convbufr/aircft", "subdir": "", "candidate": "S4", "note": "AIRCFT (AMDAR) aircraft reports, NCEP-decoded BUFR"},
    "S4_acftprof":  {"prefix": f"{NNJA_PREFIX}/conv/prepbufr.acft_profiles", "subdir": "bufr", "candidate": "S4", "note": "aircraft profiles extracted from prepbufr (prepbufr format)"},
    "S5_ascatw":    {"prefix": f"{NNJA_PREFIX}/conv/convbufr/ascatw", "subdir": "", "candidate": "S5", "note": "ASCAT wind BUFR (NOAA/NESDIS 50 km thinned as used by GDAS)"},
    "S5_ascatt":    {"prefix": f"{NNJA_PREFIX}/conv/convbufr/ascatt", "subdir": "", "candidate": "S5", "note": "ASCAT wind BUFR (EUMETSAT 25 km, full sampling)"},
    "S6_satwnd":    {"prefix": f"{NNJA_PREFIX}/amv/satwnd", "subdir": "bufr", "candidate": "S6", "note": "SATWND AMV BUFR, NOAA baseline blend (CFSR < 2010-05, GDAS stream after)"},
    "S6_merged":    {"prefix": f"{NNJA_PREFIX}/amv/merged", "subdir": "bufr", "candidate": "S6", "note": "EUMETSAT reprocessed AMV CDR R2 (MFG/MSG 0°); archive ends 2019"},
    "prepbufr":     {"prefix": f"{NNJA_PREFIX}/conv/prepbufr", "subdir": "", "candidate": "shared", "note": "shared container: all conventional types incl. aircraft, ASCAT, SATWND copies"},
}
CYCLE_RE = re.compile(r"(\d{8})\.t(\d{2})z")


def expected_cycles(year: int) -> set[str]:
    import pandas as pd
    return {f"{d:%Y%m%d}t{h:02d}" for d in pd.date_range(f"{year}-01-01", f"{year}-12-31") for h in (0, 6, 12, 18)}


def cycle_of_key(key: str) -> str | None:
    m = CYCLE_RE.search(key)
    return f"{m.group(1)}t{m.group(2)}" if m else None


def stream_key(stream: str, valid, subdir: str | None = None) -> str:
    import pandas as pd
    s = STREAMS[stream]; v = pd.Timestamp(valid)
    sub = s["subdir"] if subdir is None else subdir
    return f"{s['prefix']}/{v.year}/{v.month:02d}{('/' + sub) if sub else ''}/gdas.{v.strftime('%Y%m%d')}.t{v.hour:02d}z.{_stem(stream)}"


def _stem(stream: str) -> str:
    return {"S3q_adpupa": "adpupa.bufr_d.nr", "S4_aircar": "aircar.bufr_d.nr", "S4_aircft": "aircft.bufr_d.nr",
            "S4_acftprof": "prepbufr.acft_profiles.nr", "S5_ascatw": "ascatw.bufr_d.nr", "S5_ascatt": "ascatt.bufr_d.nr",
            "S6_satwnd": "satwnd.tm00.bufr_d", "S6_merged": "satwnd.tm00.bufr_d", "prepbufr": "prepbufr.nr"}[stream]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except Exception:  # noqa: BLE001
        return True


def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomic_json(path, value):
    import numpy as np
    import pandas as pd

    def default(o):
        if isinstance(o, (pd.Timestamp,)): return o.isoformat()
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o) if np.isfinite(o) else None
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, Path): return str(o)
        raise TypeError(type(o).__name__)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=default, ensure_ascii=False) + "\n")
    tmp.replace(path)


def budget_ledger_path() -> Path:
    return OUT / "download_ledger.json"


def budget_ledger() -> dict:
    p = budget_ledger_path()
    return json.loads(p.read_text()) if p.exists() else {"generated": timestamp(), "budget_bytes": DOWNLOAD_BUDGET_BYTES, "files": []}


def budget_used() -> int:
    return int(sum(f["bytes"] for f in budget_ledger()["files"]))


def record_download(stream: str, key: str, path: Path, seconds: float) -> None:
    led = budget_ledger()
    led["files"] = [f for f in led["files"] if f["key"] != key]
    led["files"].append({"stream": stream, "key": key, "path": str(Path(path).relative_to(ROOT)) if Path(path).is_relative_to(ROOT) else str(path),
                         "bytes": Path(path).stat().st_size, "sha256": sha256_file(path), "seconds": round(seconds, 2), "recorded": timestamp()})
    led["total_bytes"] = int(sum(f["bytes"] for f in led["files"]))
    led["total_seconds"] = round(float(sum(f["seconds"] for f in led["files"])), 1)
    atomic_json(budget_ledger_path(), led)


def download(stream: str, valid, subdir: str | None = None, budget: int | None = None) -> Path:
    """Download one NNJA object into ``outputs/obs_selection_h6/raw/<stream>/`` under the 2 GiB budget (ledgered)."""
    import urllib.request
    s = STREAMS[stream]; key = stream_key(stream, valid, subdir)
    dst = RAW / stream / Path(key).name
    if dst.exists():
        return dst
    limit = DOWNLOAD_BUDGET_BYTES if budget is None else budget
    # HEAD to learn the size before committing bytes to the budget
    req = urllib.request.Request(f"{NNJA_BUCKET}/{key}", method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        size = int(r.headers["Content-Length"])
    if budget_used() + size > limit:
        raise RuntimeError(f"download budget exceeded: used {budget_used()/MIB:.1f} MiB + {size/MIB:.1f} MiB > {limit/GIB:.2f} GiB ({key})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with urllib.request.urlopen(f"{NNJA_BUCKET}/{key}", timeout=600) as r, dst.open("wb") as f:
        while True:
            chunk = r.read(8 * 2 ** 20)
            if not chunk: break
            f.write(chunk)
    record_download(stream, key, dst, time.time() - t0)
    return dst
