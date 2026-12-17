"""Phase C0 (plan 2b027a6 §C): additional observation sources on top of H6 — ACARS (NNJA ``aircar``) and drifting buoys
(NNJA ``sfcshp``).  Everything is additive: the H6 cache, model default path, checkpoints and caches are not modified.

Record → token pipeline per source (per 6-hourly analysis time t):
  raw decoded parquet (B2 ``venv-bufr`` decoder) → validity/time rule (obs in (t−6h, t], receipt ≤ t+30 min, verifiable
  receipt) → source QC (ranges, height rule, class filter, units) → de-duplication (platform, minute; earliest receipt) →
  thinning (ACARS: per platform per 10 min per 50 hPa band + per-platform cap) → one token per record with the layout below
  → per-cycle cache file ``outputs/obs_selection_h6/c0/cache/<source>/<signature>/<YYYYMMDDTHH>.pt``.

Feature layouts (all already normalised; ``NUMERIC_DIMS`` are zeroed under the ``meta`` mode, ``WIND_MASK_DIMS`` under ``wind``):
  ACARS (18): logp_n, xyz(3), age_h/6, p_direct, band one-hot(3), cruise, has_T, has_uv, T_n, innov_T_n, u_n, v_n, innov_u_n, innov_v_n
  DRIFTER (16): xyz(3), age_h/6, has_T, has_uv, has_MSLP, tiwm_undocumented, T_n, innov_T_n, u_n, v_n, innov_u_n, innov_v_n, MSLP_n, innov_MSLP_n
Normalisation = train-only 2018–2020 82-channel moments (``normalization.json``): drifter uses the surface channels, ACARS the
nearest pressure-level channel of each variable; innovations are against the AIFS background of the cycle at the report point.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..obs_selection.common import OUT as SELECTION_OUT, ROOT
from offgrid_da.obs_time.common import LATENCY_MIN

C0_DIR = SELECTION_OUT / "c0"
CACHE_ROOT = C0_DIR / "cache"
WINDOW_H = 6
PRESS_LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
LEVELV = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"]
SURFACEV = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
NORMALIZATION = ROOT / "outputs/single_da_12_aifs_background/normalization.json"
BACKGROUNDS = ROOT / "outputs/single_da_12_aifs_background/backgrounds"

ACARS_LAYOUT = ["logp", "x", "y", "z", "age_h", "p_direct", "band_ge850", "band_500_850", "band_lt500", "cruise", "has_T", "has_uv",
                "T_n", "innov_T_n", "u_n", "v_n", "innov_u_n", "innov_v_n"]
DRIFTER_LAYOUT = ["x", "y", "z", "age_h", "has_T", "has_uv", "has_MSLP", "tiwm_undocumented", "T_n", "innov_T_n", "u_n", "v_n", "innov_u_n", "innov_v_n", "MSLP_n", "innov_MSLP_n"]
LAYOUTS = {"aircraft": ACARS_LAYOUT, "drifter": DRIFTER_LAYOUT}
NUMERIC_DIMS = {k: tuple(i for i, n in enumerate(v) if n.endswith("_n")) for k, v in LAYOUTS.items()}
WIND_MASK_DIMS = {"aircraft": tuple(i for i, n in enumerate(ACARS_LAYOUT) if n in ("T_n", "innov_T_n")),
                  "drifter": tuple(i for i, n in enumerate(DRIFTER_LAYOUT) if n in ("T_n", "innov_T_n", "MSLP_n", "innov_MSLP_n"))}
SOURCE_MODES = ("off", "meta", "wind", "full")
SOURCES = ("aircraft", "drifter")


def normalization():
    stats = json.loads(NORMALIZATION.read_text())
    return {n: (float(m), float(s)) for n, m, s in zip(stats["channel_names"], stats["input_mean"], stats["input_std"])}, stats


def nearest_level(p_hpa: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(p_hpa, float)[:, None] - PRESS_LEVELS[None, :]).argmin(1)


def bilinear(field: np.ndarray, latg: np.ndarray, lon: np.ndarray, la: np.ndarray, lo: np.ndarray) -> np.ndarray:
    from ..data.alignment import sample_background_at_obs
    return sample_background_at_obs(field, latg, lon, np.asarray(la, float), np.asarray(lo, float) % 360.0)


def background_fields(valid):
    """AIFS background of the cycle: surface [121,240] per SURFACEV, level [13,121,240] per LEVELV (physical units)."""
    z = np.load(BACKGROUNDS / f"background_{valid.strftime('%Y%m%dT%H')}.npz")
    surface = {v: z["surface"][i].reshape(121, 240).astype(np.float64) for i, v in enumerate(SURFACEV)}
    level = {v: z["level"][i].astype(np.float64) for i, v in enumerate(LEVELV)}
    return surface, level


def xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la = np.deg2rad(np.asarray(lat, float)); lo = np.deg2rad(np.asarray(lon, float) % 360.0)
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)


def sha256_files(paths) -> list[str]:
    return [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]


READ_RANGE_H = (-6, 0, 6)   # NNJA conv files read for cycle t: file stamps t-6h, t, t+6h (each file spans obs times of about t-3h15 .. t+3h15)


def read_range_files(stream: str, valid) -> list[str]:
    """Exact NNJA object names whose obs-time span can intersect (t−6h, t]: the file named t (≈ obs t−3h15 … t+3h15) and the one named
    t−6h (≈ t−9h15 … t+3h15); t+6h is listed for completeness (its first obs is ≈ t+2h45, never inside the window).  Verified empirically
    on 2021-01-15 (C0+ window audit): reading only the same-name file loses every report older than ≈3 h."""
    import pandas as pd
    v = pd.Timestamp(valid)
    return [f"gdas.{(v + pd.Timedelta(hours=dh)).strftime('%Y%m%d')}.t{(v + pd.Timedelta(hours=dh)).hour:02d}z.{stream}.bufr_d.nr" for dh in READ_RANGE_H]


def source_signature(source: str, params: dict) -> str:
    srcs = [Path(__file__), Path(__file__).parent / f"{source}.py", NORMALIZATION]
    h = hashlib.sha256(json.dumps({"source": source, "window_h": WINDOW_H, "latency_min": LATENCY_MIN, "layout": LAYOUTS[source], "params": params,
                                   "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in srcs}}, sort_keys=True).encode()).hexdigest()
    return h


def cache_path(source: str, signature: str, valid) -> Path:
    import pandas as pd
    return CACHE_ROOT / source / signature / (pd.Timestamp(valid).strftime("%Y%m%dT%H") + ".pt")


def empty_token_block(source: str):
    import torch
    F = len(LAYOUTS[source])
    return {"features": torch.zeros(0, F, dtype=torch.float32), "mask": torch.zeros(0, dtype=torch.bool), "locations": torch.zeros(0, 3, dtype=torch.float32), "platform_ids": []}
