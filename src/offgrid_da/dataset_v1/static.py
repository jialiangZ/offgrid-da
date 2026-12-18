"""D3 — static geographic fields on the 1.5° grid (8 candidate model-input channels + scoring masks), one copy, versioned.

Source: ARCO-ERA5 ``ar/1959-2022-6h-1440x721.zarr`` invariant fields at 0.25° (721×1440, single blosc/lz4 chunk each):
``land_sea_mask`` (the chunk already verified by C0+, sha ``03111ffe…``) and ``geopotential_at_surface`` (ERA5 model orography,
m² s⁻²).  Aggregation to 1.5° uses the background convention verbatim (``box7_stride6``: 7×7 fine-cell mean with edge padding,
stride 6 → 121×240, lat 90 → −90, lon 0 → 358.5).  The sub-grid roughness is computed **at source resolution first** (population
standard deviation of the 49 fine cells inside each box) — never from neighbouring 1.5° cells.

Channels (float32, [121, 240]):

  land_fraction     box mean of lsm (0–1)                                     — identical to the C0+ scoring field
  orography_m       box mean of ERA5 geopotential height Z / g0 (g0 = 9.80665 m s⁻²)
  orography_std_m   population std of Z/g0 over the 49 fine cells of the box  (sub-grid terrain roughness)
  sin_lat, cos_lat  sin / cos of the 1.5° latitude (radians)
  sin_lon, cos_lon  sin / cos of the 1.5° longitude (radians; periodic across 0/360)
  coast_distance_km great-circle distance from the 1.5° cell centre to the nearest 0.25° *coast cell* centre, where a coast cell is a
                    fine cell whose lsm differs from at least one of its 4 neighbours (periodic in longitude; haversine, R = 6371 km)

Scoring masks (stored next to the channels, never a model input): ``ocean_lt0.5`` (main), ``ocean_lt0.1`` (sensitivity), ``land_ge0.5``.
Availability record only (not downloaded, not required for V1): ``lake_cover``, ``lake_depth``, ``type_of_high_vegetation``,
``type_of_low_vegetation``, ``high_vegetation_cover``, ``low_vegetation_cover``, ``soil_type``.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from .common import STATIC, OUT, atomic_json, timestamp, git_head, sha256_file, grid_lat_lon

ARCO = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/1959-2022-6h-1440x721.zarr"
G0 = 9.80665
R_EARTH_KM = 6371.0
CHANNELS = ["land_fraction", "orography_m", "orography_std_m", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "coast_distance_km"]
MASKS = ["ocean_lt0.5", "ocean_lt0.1", "land_ge0.5"]
OPTIONAL_FIELDS = ["lake_cover", "lake_depth", "type_of_high_vegetation", "type_of_low_vegetation", "high_vegetation_cover", "low_vegetation_cover", "soil_type"]
SCHEMA_VERSION = "dataset_v1.static/1"
LSM_REUSED = OUT.parent / "obs_selection_h6/c0plus/mask/raw"     # the C0+ download of the lsm chunk (reused, sha re-verified)
LSM_C0PLUS_1P5 = OUT.parent / "obs_selection_h6/c0plus/mask/era5_lsm_1p5.npz"


def box7_stride6(a: np.ndarray) -> np.ndarray:
    """Verbatim convention of ``experiments/aifs-background/run_aifs_background.py::box7_stride6`` (7×7 box mean, edge padding, stride 6)."""
    p = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge")
    o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    return (o / 49).astype(np.float32)


def box7_stride6_std(a: np.ndarray) -> np.ndarray:
    """Population standard deviation over the same 7×7 fine cells (source-resolution roughness, then one value per 1.5° cell)."""
    p = np.pad(a, ((3, 3), (3, 3)), mode="edge")
    s = np.zeros((121, 240), dtype=np.float64); s2 = np.zeros((121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            x = p[di:di + 721:6, dj:dj + 1440:6].astype(np.float64)
            s += x; s2 += x * x
    var = np.clip(s2 / 49.0 - (s / 49.0) ** 2, 0.0, None)
    return np.sqrt(var).astype(np.float32)


def _fetch(rel: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        t0 = time.time()
        with urllib.request.urlopen(f"{ARCO}/{rel}", timeout=300) as r, dst.open("wb") as f:
            f.write(r.read())
        print(f"fetched {rel} {dst.stat().st_size} bytes in {time.time() - t0:.1f}s", flush=True)
    return dst


def _decode_chunk(raw: Path, zarray: dict) -> np.ndarray:
    import numcodecs
    c = zarray["compressor"]
    dec = numcodecs.Blosc(cname=c["cname"], clevel=c["clevel"], shuffle=c["shuffle"]).decode(raw.read_bytes())
    return np.frombuffer(dec, dtype="<f4").reshape(zarray["shape"])


def coast_cells(lsm: np.ndarray) -> np.ndarray:
    """0.25° cells whose lsm differs from at least one of their 4 neighbours (periodic longitude)."""
    land = lsm >= 0.5
    nb = np.zeros_like(land)
    nb[:, 1:] |= land[:, 1:] != land[:, :-1]; nb[:, :-1] |= land[:, :-1] != land[:, 1:]
    nb[:, 0] |= land[:, 0] != land[:, -1]; nb[:, -1] |= land[:, -1] != land[:, 0]       # longitude seam
    nb[1:, :] |= land[1:, :] != land[:-1, :]; nb[:-1, :] |= land[:-1, :] != land[1:, :]
    return nb


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2); dphi = p2 - p1; dl = np.deg2rad((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def coast_distance_km(lsm: np.ndarray, lat025: np.ndarray, lon025: np.ndarray) -> np.ndarray:
    """Distance from each 1.5° cell centre to the nearest 0.25° coast cell centre (KD-tree on the unit sphere, chord → great circle)."""
    from scipy.spatial import cKDTree
    cc = coast_cells(lsm)
    la, lo = np.meshgrid(lat025, lon025, indexing="ij")
    cla, clo = la[cc], lo[cc]

    def xyz(lat, lon):
        p, l = np.deg2rad(lat), np.deg2rad(lon)
        return np.stack((np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)), -1)
    glat, glon = grid_lat_lon(); gla, glo = np.meshgrid(glat, glon, indexing="ij")
    d, _ = cKDTree(xyz(cla, clo)).query(xyz(gla.ravel(), glo.ravel()))
    return (2 * R_EARTH_KM * np.arcsin(np.clip(d / 2, 0, 1))).reshape(121, 240).astype(np.float32)


def run() -> dict:
    t0 = time.time(); raw = STATIC / "raw"
    items = {}
    for var in ("land_sea_mask", "geopotential_at_surface"):
        items[var] = {"chunk": _fetch(f"{var}/0.0", (LSM_REUSED / var / "0.0") if var == "land_sea_mask" and (LSM_REUSED / var / "0.0").exists() else raw / var / "0.0"),
                      "zarray": _fetch(f"{var}/.zarray", raw / var / ".zarray"), "zattrs": _fetch(f"{var}/.zattrs", raw / var / ".zattrs")}
    for rel in ("latitude/0", "latitude/.zarray", "longitude/0", "longitude/.zarray"):
        items[rel] = {"chunk": _fetch(rel, raw / rel)}
    lsm = _decode_chunk(items["land_sea_mask"]["chunk"], json.loads(items["land_sea_mask"]["zarray"].read_text()))
    z = _decode_chunk(items["geopotential_at_surface"]["chunk"], json.loads(items["geopotential_at_surface"]["zarray"].read_text()))
    lat025 = _decode_chunk(items["latitude/0"]["chunk"], json.loads(items["latitude/.zarray"]["chunk"].read_text()))
    lon025 = _decode_chunk(items["longitude/0"]["chunk"], json.loads(items["longitude/.zarray"]["chunk"].read_text()))
    # grid checks
    checks = {"lat_first_last": [float(lat025[0]), float(lat025[-1])], "lat_step": float(lat025[0] - lat025[1]), "lon_first_last": [float(lon025[0]), float(lon025[-1])],
              "lsm_range": [float(lsm.min()), float(lsm.max())], "orography_m_range": [float(z.min() / G0), float(z.max() / G0)],
              "north_pole_row_lsm_orog_m": [float(lsm[0].mean()), float(z[0].mean() / G0)], "south_pole_row_lsm_orog_m": [float(lsm[-1].mean()), float(z[-1].mean() / G0)],
              "everest_region_max_m": float(z[np.abs(lat025 - 27.99).argmin(), np.abs(lon025 - 86.93).argmin()] / G0), "dead_sea_region_min_m": float(z[np.abs(lat025 - 31.5).argmin(), np.abs(lon025 - 35.5).argmin()] / G0),
              "ocean_mean_orography_m": float((z[(lsm < 0.5)] / G0).mean()), "land_mean_orography_m": float((z[(lsm >= 0.5)] / G0).mean()), "z_nan_count": int(np.isnan(z).sum())}
    assert abs(lat025[0] - 90) < 1e-4 and abs(lat025[-1] + 90) < 1e-4 and abs(lat025[0] - lat025[1] - 0.25) < 1e-4 and abs(lon025[-1] - 359.75) < 1e-4, checks
    assert not np.isnan(z).any() and checks["orography_m_range"][0] > -500 and checks["orography_m_range"][1] < 6000, checks
    orog = z / G0
    land_fraction = box7_stride6(lsm[None])[0]
    c0p = np.load(LSM_C0PLUS_1P5)
    assert np.array_equal(land_fraction, c0p["land_fraction"]), "land_fraction differs from the verified C0+ scoring field"
    channels = {"land_fraction": land_fraction, "orography_m": box7_stride6(orog[None])[0], "orography_std_m": box7_stride6_std(orog)}
    glat, glon = grid_lat_lon()
    channels["sin_lat"] = np.sin(np.deg2rad(glat))[:, None].repeat(240, 1).astype(np.float32); channels["cos_lat"] = np.cos(np.deg2rad(glat))[:, None].repeat(240, 1).astype(np.float32)
    channels["sin_lon"] = np.sin(np.deg2rad(glon))[None, :].repeat(121, 0).astype(np.float32); channels["cos_lon"] = np.cos(np.deg2rad(glon))[None, :].repeat(121, 0).astype(np.float32)
    channels["coast_distance_km"] = coast_distance_km(lsm, lat025, lon025)
    # seam / pole checks: a field built with periodic longitude must be continuous across the 0/360 seam
    seam = {"coast_distance_km_max_abs_diff_across_seam": float(np.abs(np.diff(channels["coast_distance_km"][:, [0, -1]], axis=1)).max()),
            "sin_lon_continuous": bool(abs(np.sin(0) - np.sin(2 * np.pi)) < 1e-6), "coast_distance_pole_rows_km": [float(channels["coast_distance_km"][0].mean()), float(channels["coast_distance_km"][-1].mean())],
            "coast_distance_km_range": [float(channels["coast_distance_km"].min()), float(channels["coast_distance_km"].max())], "n_coast_cells_0p25": int(coast_cells(lsm).sum())}
    masks = {"ocean_lt0.5": land_fraction < 0.5, "ocean_lt0.1": land_fraction < 0.1, "land_ge0.5": land_fraction >= 0.5}
    w = np.cos(np.deg2rad(glat)).clip(min=0)[:, None] * np.ones((1, 240))
    area = {k: float((w * m).sum() / w.sum()) for k, m in masks.items()}
    assert abs(area["ocean_lt0.5"] - 0.713) < 0.002 and abs(area["ocean_lt0.1"] - 0.668) < 0.002, area
    out = STATIC / "static_1p5.npz"
    np.savez(out, latitude=glat.astype(np.float32), longitude=glon.astype(np.float32), **{k: v.astype(np.float32) for k, v in channels.items()}, **{k: v.astype(np.bool_) for k, v in masks.items()},
             lsm_0p25=lsm, orography_0p25_m=orog.astype(np.float32), latitude_0p25=lat025, longitude_0p25=lon025)
    # availability of optional fields (HEAD / .zarray only)
    optional = {}
    for v in OPTIONAL_FIELDS:
        try:
            with urllib.request.urlopen(f"{ARCO}/{v}/.zarray", timeout=60) as r:
                za = json.loads(r.read())
            req = urllib.request.Request(f"{ARCO}/{v}/0.0", method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                size = int(r.headers.get("Content-Length", "0"))
            optional[v] = {"available": True, "shape": za["shape"], "chunk_bytes": size, "downloaded": False, "role": "recorded availability only; not a required V1 field"}
        except Exception as e:  # noqa: BLE001
            optional[v] = {"available": False, "error": str(e)[:80]}
    man = {"generated": timestamp(), "git_head": git_head(), "schema": SCHEMA_VERSION, "source": ARCO, "output": str(out.relative_to(OUT.parent.parent)), "output_sha256": sha256_file(out),
           "inputs": {k: {"chunk_sha256": sha256_file(v["chunk"]), "chunk_bytes": v["chunk"].stat().st_size, "reused_from_c0plus": "c0plus" in str(v["chunk"])} for k, v in items.items() if "chunk" in v},
           "constants": {"g0_m_s2": G0, "r_earth_km": R_EARTH_KM, "degree_to_radian": "np.deg2rad", "orography": "ERA5 geopotential_at_surface / g0 (geopotential height, m)", "land_fraction": "lsm box mean (0-1)",
                         "orography_std_m": "population std of the 49 fine-cell geopotential heights of the box (source resolution, before any coarsening)",
                         "coast": "0.25-deg cells whose lsm>=0.5 differs from any 4-neighbour (periodic longitude); distance = great-circle to the nearest coast-cell centre",
                         "resolution": {"source_deg": 0.25, "target_deg": 1.5, "aggregation": "box7_stride6 (background convention): 7x7 box with edge padding, stride 6; coarse coordinate lat 90-1.5i, lon 1.5j"},
                         "spherical_distance": "haversine / chord on unit sphere, R = 6371 km", "longitude_convention": "[0, 360); sin/cos of the radian angle make the 0/360 seam continuous"},
           "channels": CHANNELS, "scoring_masks": MASKS, "grid_checks": checks, "seam_and_pole_checks": seam, "area_fractions_cos_lat_weighted": area, "optional_fields_availability": optional,
           "elapsed_seconds": round(time.time() - t0, 1),
           "usage": "static data stored once; model input can be switched off (include_static); scoring masks are independent of the model input; the 82-channel state and the AIFS native interface are untouched"}
    atomic_json(STATIC / "manifest.json", man)
    print(json.dumps({k: man[k] for k in ("output_sha256", "grid_checks", "seam_and_pole_checks", "area_fractions_cos_lat_weighted")}, indent=1))
    print("optional:", {k: v.get("available") for k, v in optional.items()})
    return man


if __name__ == "__main__":
    run()
