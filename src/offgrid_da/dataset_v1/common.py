"""Dataset V1 (plan ``docs/OBSERVATION_SELECTION_PLAN.md`` @ 03c1ccd, Phase 0 Final §D0–D8).

Model-independent, versioned dataset of the three observation sources fixed by the research decision — METAR H6, ACARS (NNJA
``aircar``) and drifting buoys (NNJA ``sfcshp``) — together with the AIFS-single-1.1 +6 h backgrounds / ERA5 references and static
geographic fields.  Nothing in here trains, ranks sources or touches the frozen historical caches / checkpoints (they stay readable
through the legacy views).

Layers (plan §D4):

  raw        NNJA BUFR objects on the HDD array (sha256 ledger per object), the WB2/MADIS METAR hourly partitions (existing
             content-addressed cache under ``outputs/cache``), AIFS backgrounds and ERA5 references (existing, HDD-backed).
  canonical  per-report records in physical units with explicit presence masks and a QC status (parquet per NNJA object; per-cycle
             per-(station, variable, hourly bin) records for METAR).  No normalisation, no neighbours, no model dimension.
  derived    per-cycle views (window + receipt rule + de-duplication [+ thinning]), normalised features, innovations against a
             named background, K-neighbour selections — every derived cache key is a signature of its inputs (plan §D4).

Paths are configurable through environment variables so the layout can be relocated without touching the code.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP_ID = "dataset_v1"
# logical entry point of Dataset V1; after the v1.0.1 storage migration ``outputs/dataset_v1`` is a verified link onto the HDD copy.
# The root can be redirected with OFFGRID_DA_DATASET_V1_ROOT (tests / layout comparisons); ``storage.guard`` checks the device.
OUT = Path(os.environ.get("OFFGRID_DA_DATASET_V1_ROOT", ROOT / "outputs/dataset_v1"))
RAW_NNJA = Path(os.environ.get("OFFGRID_DA_NNJA_RAW", "/home/user/hdd/jialiang/offgrid-da/data/nnja"))
CANON = OUT / "canonical"
CYCLES = OUT / "cycles"
STATIC = OUT / "static"
STATS = OUT / "stats"
AUDIT = OUT / "audit"
LOGS = OUT / "logs"
RAW_DIR = OUT / "raw"                      # ledgers / inventory (small files); the objects themselves live in RAW_NNJA

YEARS = (2018, 2019, 2020, 2021, 2022)     # train 2018–2020, val 2021, 2022 locked (00Z subset for development re-evaluation)
SEALED_YEAR = 2023                         # integrity / availability check only; never read numerically in this phase
TRAIN_YEARS = (2018, 2019, 2020)
VAL_YEAR = 2021
LOCKED_YEAR = 2022
WINDOW_H = 6
LATENCY_MIN = 30
RECEIPT_CUTOFF_MIN = 30

STREAMS = ("aircar", "sfcshp")
SOURCE_OF = {"aircar": "aircraft", "sfcshp": "drifter"}
STREAM_OF = {"aircraft": "aircar", "drifter": "sfcshp", "metar": None}
SOURCES = ("metar", "aircraft", "drifter")

NNJA_BUCKET = "https://noaa-reanalyses-pds.s3.amazonaws.com"
NNJA_CONV = "observations/reanalysis/conv/convbufr"
NNJA_LICENSE = "NNJA: public domain (U.S. Government work; NOAA/NCEP), no redistribution restrictions known"

GRID_LAT = None  # filled lazily (numpy) to keep import light
GRID_LON = None


def grid_lat_lon():
    global GRID_LAT, GRID_LON
    import numpy as np
    if GRID_LAT is None:
        GRID_LAT = np.linspace(90, -90, 121)
        GRID_LON = np.arange(240) * 1.5
    return GRID_LAT, GRID_LON


# ---------------------------------------------------------------------------------------------- cycles
def expected_cycles(year: int) -> list:
    import pandas as pd
    return list(pd.date_range(f"{year}-01-01T00:00", f"{year}-12-31T18:00", freq="6h"))


def all_cycles(years=YEARS) -> list:
    import pandas as pd
    return list(pd.date_range(f"{min(years)}-01-01T00:00", f"{max(years)}-12-31T18:00", freq="6h"))


def cycle_stamp(valid) -> str:
    import pandas as pd
    v = pd.Timestamp(valid)
    return f"{v:%Y%m%d}t{v.hour:02d}z"


def stamp_of(valid) -> str:
    import pandas as pd
    return pd.Timestamp(valid).strftime("%Y%m%dT%H")


def stamp_to_ts(stamp: str):
    import pandas as pd
    return pd.Timestamp(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:00")


# ---------------------------------------------------------------------------------------------- NNJA objects
def nnja_name(stream: str, valid) -> str:
    import pandas as pd
    v = pd.Timestamp(valid)
    return f"gdas.{v:%Y%m%d}.t{v.hour:02d}z.{stream}.bufr_d.nr"


def nnja_key(stream: str, valid) -> str:
    import pandas as pd
    v = pd.Timestamp(valid)
    return f"{NNJA_CONV}/{stream}/{v.year}/{v.month:02d}/{nnja_name(stream, v)}"


def nnja_url(key: str) -> str:
    return f"{NNJA_BUCKET}/{key}"


def raw_path(stream: str, valid) -> Path:
    import pandas as pd
    v = pd.Timestamp(valid)
    return RAW_NNJA / stream / f"{v.year}" / f"{v.month:02d}" / nnja_name(stream, v)


def canonical_path(stream: str, valid) -> Path:
    """Canonical per-object parquet (one per NNJA object, all decoded rows with the V1 schema)."""
    import pandas as pd
    v = pd.Timestamp(valid)
    return CANON / stream / f"{v.year}" / f"{v.month:02d}" / (nnja_name(stream, v) + ".parquet")


# ---------------------------------------------------------------------------------------------- helpers
def sha256_file(path, chunk: int = 8 * 2 ** 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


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


def _json_default(o):
    import numpy as np
    import pandas as pd
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def atomic_json(path, value):
    import tempfile
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, default=_json_default, ensure_ascii=False); f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path):
    return json.loads(Path(path).read_text())


def storage_guard():
    """Resolve the dataset root and verify it sits on the device recorded at switch time (StorageError when the HDD mount is missing
    or the root fell back to another disk).  Imported lazily to avoid a circular import."""
    from .storage import guard
    return guard(OUT)


def disk_free(path) -> dict:
    st = os.statvfs(str(path))
    return {"free_bytes": st.f_bavail * st.f_frsize, "free_GiB": round(st.f_bavail * st.f_frsize / 2 ** 30, 1)}
