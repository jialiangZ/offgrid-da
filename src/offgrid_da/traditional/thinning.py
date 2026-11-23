"""Observation thinning utilities (declared restriction, PROTOCOL §5).

Dense surface networks have strongly correlated point-to-grid representativeness
errors; a diagonal R that treats co-located stations as independent over-weights
dense regions. Thinning keeps at most one observation per variable per
`block` x `block` grid-cell block, choosing the report closest to the analysis
time. Thinning density is a validation-tuned, fully recorded choice.
"""
from __future__ import annotations

import numpy as np

NLAT, NLON = 121, 240


def thin_observations(obs, block=1):
    """Keep <=1 obs per variable per block x block cells (nearest to valid time)."""
    if block <= 1:
        return obs
    variables = np.asarray(obs["variables"])
    lat = np.asarray(obs["lat"], dtype=np.float64)
    lon = np.mod(np.asarray(obs["lon"], dtype=np.float64), 360.0)
    if variables.size == 0:
        return obs
    i = np.clip(np.floor((90.0 - lat) / 1.5).astype(np.int64), 0, NLAT - 1) // block
    j = np.mod(np.floor(lon / 1.5).astype(np.int64), NLON) // block
    key = variables * (NLAT * NLON) + i * NLON + j
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, key_sorted[1:] != key_sorted[:-1]])
    ends = np.append(starts[1:], len(order))
    t = np.asarray(obs["time_offsets"], dtype=np.float64)[order]
    keep = np.zeros(len(order), dtype=bool)
    for s, e in zip(starts, ends):
        if e <= s:
            continue
        keep[s + int(np.argmax(t[s:e]))] = True  # offset closest to 0
    sel = np.sort(order[keep])
    return {k: (np.asarray(v)[sel] if isinstance(v, np.ndarray) else [v[s] for s in sel])
            for k, v in obs.items()}
