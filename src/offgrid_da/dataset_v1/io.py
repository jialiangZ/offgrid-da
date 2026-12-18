"""State IO for Dataset V1: AIFS +6 h backgrounds and ERA5 references on the 1.5° grid, and the two state layouts.

Backgrounds: 2018–2021 from the assembled experiment set (``outputs/single_da_12_aifs_background/backgrounds``, manifest with
sha256 per file), 2022 from ``experiments/aifs-background/data/bg_aifs_2022`` (own manifest); both store ``surface`` [4, 1, 121, 240]
and ``level`` [6, 13, 121, 240] float32 with latitude / longitude / pressure_hpa coordinates and are returned as the flat 82-channel
state in ``data.full_state_data.CHANNELS`` order (surface 4, then for each level variable the 13 pressure levels).  The init time is
verified to be t − 6 h; the ERA5 reference is never mixed into the background.

References: ``era5_240_<year>_<hour>h.nc`` (HDD, xarray lazy open, one open dataset per (year, hour) kept in a module cache); the
selected time is sorted to lat 90 → −90 / lon 0 → 358.5 and stacked in the same channel order.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.full_state_data import CHANNELS, SURFACE, LEVEL, PRESSURE
from .common import ROOT
from .availability import background_index, ERA5_DIR

_LOCK = threading.Lock()
_BG_INDEX: dict | None = None
_NC: dict = {}


def flat_state(surface: np.ndarray, level: np.ndarray) -> np.ndarray:
    """surface [4, 121, 240] (or [4, 1, …]), level [6, 13, 121, 240] → [82, 121, 240] in CHANNELS order."""
    surface = np.asarray(surface); level = np.asarray(level)
    surface = surface.reshape(4, 121, 240); level = level.reshape(6, 13, 121, 240)
    return np.concatenate([surface, level.reshape(78, 121, 240)], axis=0).astype(np.float32)


def split_state(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[82, 121, 240] → surface [4, 121, 240], upper air [13, 6, 121, 240] (pressure-major: index [p, var])."""
    state = np.asarray(state)
    if state.shape[0] != 82:
        raise ValueError(f"expected 82 channels, got {state.shape}")
    return state[:4], state[4:].reshape(6, 13, *state.shape[1:]).transpose(1, 0, 2, 3)


def flatten_state(surface: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Inverse of ``split_state``."""
    upper = np.asarray(upper)
    if upper.shape[0] != 13 or upper.shape[1] != 6:
        raise ValueError("upper-air block must be [13 pressure levels, 6 variables, …]")
    return np.concatenate([np.asarray(surface), upper.transpose(1, 0, 2, 3).reshape(78, *upper.shape[2:])], axis=0).astype(np.float32)


def _index() -> dict:
    global _BG_INDEX
    with _LOCK:
        if _BG_INDEX is None:
            _BG_INDEX = background_index()
    return _BG_INDEX


def _naive(valid) -> pd.Timestamp:
    v = pd.Timestamp(valid)
    return v.tz_convert("UTC").tz_localize(None) if v.tzinfo is not None else v


def background_path(valid) -> tuple[Path, str]:
    e = _index().get(_naive(valid))
    if e is None or not e["path"].exists():
        raise FileNotFoundError(f"no background for {valid}")
    return Path(e["path"]), e["sha256"]


def read_background(valid, verify_sha: bool = False) -> np.ndarray:
    """AIFS +6 h background valid at t as the flat [82, 121, 240] float32 state (physical units)."""
    path, sha = background_path(valid)
    if verify_sha:
        from .common import sha256_file
        if sha256_file(path) != sha:
            raise ValueError(f"background checksum mismatch for {valid}: {path}")
    with np.load(path, allow_pickle=False) as z:
        surface, level = z["surface"], z["level"]
        if surface.shape == (4, 1, 121, 240):
            surface = surface[:, 0]
        if surface.shape != (4, 121, 240) or level.shape != (6, 13, 121, 240):
            raise ValueError(f"unexpected background layout {surface.shape} {level.shape} in {path}")
        np.testing.assert_allclose(z["latitude"], np.linspace(90, -90, 121)); np.testing.assert_allclose(z["longitude"], np.arange(240) * 1.5)
        np.testing.assert_array_equal(z["pressure_hpa"], PRESSURE)
        state = flat_state(surface, level)
    if not np.isfinite(state).all():
        raise ValueError(f"non-finite background for {valid}")
    return state


def _nc(year: int, hour: int):
    key = (year, hour)
    if key not in _NC:
        import xarray as xr
        p = ERA5_DIR / f"era5_240_{year}_{hour}h.nc"
        if not p.exists():
            raise FileNotFoundError(f"ERA5 reference file missing: {p}")
        _NC[key] = xr.open_dataset(str(p))
    return _NC[key]


def target_path(valid) -> Path:
    v = _naive(valid)
    return ERA5_DIR / f"era5_240_{v.year}_{v.hour}h.nc"


def read_target(valid) -> np.ndarray:
    """ERA5 reference valid at t as the flat [82, 121, 240] float32 state (physical units)."""
    v = _naive(valid)
    ds = _nc(v.year, v.hour).sel(time=np.datetime64(v)).sortby("latitude", ascending=False).sortby("longitude")
    np.testing.assert_allclose(ds["latitude"].values, np.linspace(90, -90, 121)); np.testing.assert_allclose(ds["longitude"].values, np.arange(240) * 1.5)
    np.testing.assert_array_equal(ds["level"].values, PRESSURE)
    a = [ds[v_].transpose("latitude", "longitude").values for v_ in SURFACE]
    for v_ in LEVEL:
        for p in PRESSURE:
            a.append(ds[v_].sel(level=p).transpose("latitude", "longitude").values)
    out = np.stack(a).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite reference for {valid}")
    return out


def channel_index(name: str) -> int:
    return CHANNELS.index(name)
