#!/usr/bin/env python
"""Phase C0+ §2.3: ERA5 static land-sea mask on the 1.5-degree scoring grid.

Source: ARCO-ERA5 ``ar/1959-2022-6h-1440x721.zarr`` variable ``land_sea_mask`` (ERA5 lsm, 0–1, 721×1440 at 0.25°, a single
blosc/lz4 chunk).  Alignment to 1.5° replicates the background convention verbatim (``run_aifs_background.box7_stride6``: 7×7 box
mean on the 0.25° grid with edge padding in both horizontal directions, then stride-6 sampling), giving the 121×240 grid of the
backgrounds (lat 90 → −90, lon 0 → 358.5).  Scoring masks: ocean = land fraction < 0.5 (main), < 0.1 (sensitivity).  The mask is
for scoring only; it never enters the model inputs.

  python scripts/c0plus_mask.py            # download (<= a few MiB, under the C0+ ledger), convert, verify, write mask/manifest.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def box7_stride6(a: np.ndarray) -> np.ndarray:
    """Verbatim convention of experiments/aifs-background/run_aifs_background.py::box7_stride6 (7×7 box mean, stride 6)."""
    p = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge")
    o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    return (o / 49).astype(np.float32)


def main():
    raw = CP.MASK / "raw"
    items = {}
    for rel in ("land_sea_mask/0.0", "land_sea_mask/.zarray", "land_sea_mask/.zattrs", "latitude/0", "latitude/.zarray", "longitude/0", "longitude/.zarray", "longitude/.zattrs", "time/.zattrs"):
        items[rel] = CP.fetch(f"{CP.ARCO_6H}/{rel}", raw / rel, note="ERA5 static lsm for the 1.5-deg scoring mask (C0+ §2.3)")
    import numcodecs
    zarray = json.loads(items["land_sea_mask/.zarray"].read_text()); c = zarray["compressor"]
    dec = numcodecs.Blosc(cname=c["cname"], clevel=c["clevel"], shuffle=c["shuffle"]).decode(items["land_sea_mask/0.0"].read_bytes())
    lsm = np.frombuffer(dec, dtype="<f4").reshape(zarray["shape"])                      # (721, 1440)
    def dec1(rel):
        za = json.loads(items[rel + "/.zarray"].read_text()); cc = za["compressor"]
        return np.frombuffer(numcodecs.Blosc(cname=cc["cname"], clevel=cc["clevel"], shuffle=cc["shuffle"]).decode(items[rel + "/0"].read_bytes()), dtype="<f4")
    lat025 = dec1("latitude"); lon025 = dec1("longitude")
    # --- grid verification: orientation, longitude range, poles ---
    checks = {"lat_first_last": [float(lat025[0]), float(lat025[-1])], "lat_step": float(lat025[0] - lat025[1]), "n_lat": int(len(lat025)),
              "lon_first_last": [float(lon025[0]), float(lon025[-1])], "lon_step": float(lon025[1] - lon025[0]), "n_lon": int(len(lon025)),
              "lsm_range": [float(lsm.min()), float(lsm.max())], "lsm_binary_fraction": float(np.mean((lsm == 0) | (lsm == 1))),
              "north_pole_row_lsm": float(lsm[0].mean()), "south_pole_row_lsm": float(lsm[-1].mean()),
              "sahara_23N_10E": float(lsm[np.argmin(np.abs(lat025 - 23.0)), np.argmin(np.abs(lon025 - 10.0))]),
              "central_pacific_0N_210E": float(lsm[np.argmin(np.abs(lat025)), np.argmin(np.abs(lon025 - 210.0))]),
              "global_land_fraction_area_weighted": float(np.average(lsm, axis=0, weights=np.cos(np.deg2rad(lat025))).mean())}
    assert abs(lat025[0] - 90) < 1e-4 and abs(lat025[-1] + 90) < 1e-4 and abs(lat025[0] - lat025[1] - 0.25) < 1e-4, checks
    assert abs(lon025[0]) < 1e-4 and abs(lon025[-1] - 359.75) < 1e-4, checks
    land = box7_stride6(lsm[None])[0]                                                        # (121, 240) land fraction on the scoring grid
    lat15 = np.linspace(90, -90, 121); lon15 = np.arange(240) * 1.5
    bg = np.load(ROOT / "outputs/single_da_12_aifs_background/backgrounds/background_20210115T00.npz")
    assert np.allclose(bg["latitude"], lat15) and np.allclose(bg["longitude"], lon15), "scoring grid differs from the background grid"
    w = np.cos(np.deg2rad(lat15)).clip(min=0)[:, None] * np.ones((1, 240))
    area = {k: float((w * m).sum() / w.sum()) for k, m in (("ocean_lt0.5", land < 0.5), ("ocean_lt0.1", land < 0.1), ("land_ge0.5", land >= 0.5), ("land_ge0.9", land >= 0.9))}
    cells = {"ocean_lt0.5": int((land < 0.5).sum()), "ocean_lt0.1": int((land < 0.1).sum()), "total": int(land.size)}
    out = CP.MASK / "era5_lsm_1p5.npz"
    np.savez(out, land_fraction=land, latitude=lat15, longitude=lon15, lsm_0p25=lsm.astype(np.float32), latitude_0p25=lat025, longitude_0p25=lon025)
    man = {"generated": timestamp(), "git_head": git_head(), "source": f"{CP.ARCO_6H}/land_sea_mask (ERA5 lsm, 0-1; single chunk, blosc lz4)",
           "raw_chunk_sha256": sha(items["land_sea_mask/0.0"]), "raw_bytes": items["land_sea_mask/0.0"].stat().st_size, "output": str(out.relative_to(ROOT)), "output_sha256": sha(out),
           "conversion": "box7_stride6 (run_aifs_background.py convention): 7x7 box mean on the 0.25-deg grid with edge padding, stride-6 sampling -> (121, 240); lat 90 -> -90, lon 0 -> 358.5 (background grid, verified against background_20210115T00.npz)",
           "grid_checks": checks, "area_fractions_cos_lat_weighted": area, "cells": cells,
           "scoring_masks": {"ocean_main": "land_fraction < 0.5", "ocean_sensitivity": "land_fraction < 0.1", "land": "land_fraction >= 0.5"},
           "usage": "scoring strata only (D main metrics: ocean T2M / MSLP); never a model input; the C0 'no METAR within 300 km' proxy is retired"}
    atomic_json(CP.MASK / "manifest.json", man)
    print(json.dumps({k: man[k] for k in ("raw_chunk_sha256", "output_sha256", "grid_checks", "area_fractions_cos_lat_weighted", "cells")}, indent=1))
    print("ledger used MiB", round(CP.used_bytes() / 2 ** 20, 2))


if __name__ == "__main__":
    main()
