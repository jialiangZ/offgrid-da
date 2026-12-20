"""ERA5 1.5° targets (WB2 conservative 240×121) for Plan E: 2008–2016 fetched with the *unmodified* WB2 preparation module
(``experiments/archesweather-reproduction/scripts/prepare_era5_1998_2020.py`` — same source, variable / level selection, validation and
atomic staging; only its output directory is redirected into the Plan E run dir), 2017–2023 bound read-only to the existing
``era5_240/full`` files (validated, sha recorded, no re-download).  Target construction for a cycle follows
``scripts/run_full_update_v1.py::Data`` exactly (select time, latitude descending, longitude ascending, SURFACE order, LEVEL × PRESSURE).
"""
from __future__ import annotations

import importlib.util
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

_MOD = None
_TIME_INDEX: dict[int, dict[int, set]] = {}


def prep_module():
    """The WB2 preparation script imported as a module (``validate`` / ``job`` reused verbatim)."""
    global _MOD
    if _MOD is None:
        spec = importlib.util.spec_from_file_location("prepare_era5_1998_2020", C.ERA5_SCRIPT); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        mod.OUT = C.RUN_DIR / "era5/full"; mod.STAGE = C.RUN_DIR / "era5/staging"; mod.REPORT = C.RUN_DIR / "era5/prepare_report.json"
        mod.OUT.mkdir(parents=True, exist_ok=True); mod.STAGE.mkdir(parents=True, exist_ok=True)       # the WB2 job() renames staging → full: both must exist
        _MOD = mod
    return _MOD


def files_of_year(year: int) -> dict[int, Path]:
    root = C.ERA5_ARCHES_DIR if year >= 2017 else C.RUN_DIR / "era5/full"
    return {h: root / f"era5_240_{year}_{h}h.nc" for h in (0, 6, 12, 18)}


def ensure_year(year: int) -> dict:
    """Fetch (2008–2016) or bind (2017–2023) the four yearly files; every file is validated with the WB2 ``validate()`` (dims, exact daily
    time axis, grid, levels, finite boundaries) and sha256-recorded in ``era5/sha.json``.  Idempotent / resumable."""
    mod = prep_module(); sha_path = C.RUN_DIR / "era5/sha.json"
    shas = C.read_json(sha_path) if sha_path.exists() else {}
    out = {"year": year, "files": {}, "bytes_new": 0, "wall_s": 0.0, "reused": year >= 2017}
    for h, p in files_of_year(year).items():
        t0 = time.time(); existed = p.exists()
        if year >= 2017:
            if not p.exists():
                raise FileNotFoundError(f"ERA5 {year} shard missing in the read-only archive: {p}")
            size = mod.validate(p, year, h); status = "reused_read_only_validated"
        else:
            r = mod.job(year, h); size = r["bytes"]; status = r["status"]
            if status == "downloaded_verified":
                out["bytes_new"] += size
                C.ledger_add("download", stage="D5-era5", kind="era5_1p5_wb2_conservative", file=str(p), bytes=size, wall_s=round(time.time() - t0, 1), parallelism="serial", cache="cold", retries=0, objects=1)
        sha = C.sha256_file(p)
        shas[str(p)] = {"sha256": sha, "bytes": size, "status": status, "year": year, "hour": h}
        out["files"][str(h)] = {"path": str(p), "bytes": size, "sha256": sha, "status": status, "wall_s": round(time.time() - t0, 1)}
    C.atomic_json(sha_path, shas); out["wall_s"] = round(sum(f["wall_s"] for f in out["files"].values()), 1)
    C.atomic_json(C.RUN_DIR / "era5" / f"year_{year}.json", {**out, "generated": C.timestamp(), "source": mod.SRC, "validation": "prepare_era5_1998_2020.validate (dims, daily time axis, grid, levels, finite boundaries)"})
    return out


def time_index(year: int) -> dict[int, set]:
    """Valid times per hour-file from the NetCDF time coordinate (header only), cached per process."""
    if year in _TIME_INDEX:
        return _TIME_INDEX[year]
    import xarray as xr
    out = {}
    for h, p in files_of_year(year).items():
        if not p.exists():
            out[h] = set(); continue
        with xr.open_dataset(str(p)) as ds:
            out[h] = set(pd.to_datetime(pd.Index(ds["time"].values)))
    _TIME_INDEX[year] = out
    return out


def target(valid: pd.Timestamp) -> np.ndarray:
    """[82,121,240] float32 ERA5 target for a cycle — identical construction to run_full_update_v1.Data (sortby latitude desc, longitude asc)."""
    import xarray as xr
    v = pd.Timestamp(valid); p = files_of_year(v.year)[v.hour]
    ds = xr.open_dataset(str(p)).sel(time=np.datetime64(v)).sortby("latitude", ascending=False).sortby("longitude")
    np.testing.assert_allclose(ds.latitude, np.linspace(90, -90, 121)); np.testing.assert_allclose(ds.longitude, np.arange(240) * 1.5)
    np.testing.assert_array_equal(ds.level.values, C.PRESSURES)
    a = [ds[v_].transpose("latitude", "longitude").values for v_ in C.ERA5_SURFACE]
    for v_ in C.ERA5_LEVEL:
        for p_ in C.PRESSURES:
            a.append(ds[v_].sel(level=p_).transpose("latitude", "longitude").values)
    ds.close()
    arr = np.stack(a).astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite ERA5 target at {v}")
    return arr
