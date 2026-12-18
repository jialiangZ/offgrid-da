"""D5.1 — model-independent observation operator (numpy only).

Takes a background / reference state on the 1.5° grid (82 channels: 4 surface + 6 variables × 13 pressure levels, see
``data.full_state_data.CHANNELS``) and produces, at arbitrary (lat, lon[, p_hpa]) points:

  * ``bilinear``            periodic-longitude bilinear interpolation of a [121, 240] field (NaN + valid=False poleward / for NaN cells)
  * ``interp_logp``         bilinear in the horizontal, linear in log(p) between the two bracketing pressure levels; exactly on a level →
                            that level; outside [50, 1000] hPa → **invalid** (no extrapolation above the top or below the surface)
  * ``state_equiv``         background-equivalent of an observed quantity for a source / variable; quantities without a state
                            counterpart (METAR dew point) return ``supported=False`` (the observation is kept, never substituted)
  * ``orography_at`` / ``land_fraction_at``  static fields at the points (sub-grid orography difference for station-height checks)

Grid: lat 90 → −90 (121), lon 0 → 358.5 (240); longitude of the points is taken modulo 360.  Wind components are interpolated
individually (east/north on the lat-lon grid; no rotation needed).
"""
from __future__ import annotations

import numpy as np

from ..data.full_state_data import CHANNELS, SURFACE, LEVEL, PRESSURE

CH = {c: i for i, c in enumerate(CHANNELS)}
PRESSURE = np.asarray(PRESSURE, dtype=np.float64)
LOGP = np.log(PRESSURE)
SURF_CH = {"T2M": CH["2m_temperature"], "U10": CH["10m_u_component_of_wind"], "V10": CH["10m_v_component_of_wind"], "MSLP": CH["mean_sea_level_pressure"]}
LEVEL_CH = {v: {int(p): CH[f"{v}@{int(p)}hPa"] for p in PRESSURE} for v in LEVEL}
# how a background equivalent was obtained (per record): 0 log-p between levels, 1 exactly on a level, 2 clamped to the lowest level
# (1000 hPa) because the report pressure lies in (1000, clamp], 3 invalid (outside the supported range / NaN), 4 nearest level (legacy mode)
INTERP_LOGP, INTERP_EXACT, INTERP_CLAMPED, INTERP_INVALID, INTERP_NEAREST = 0, 1, 2, 3, 4
INTERP_NAMES = {INTERP_LOGP: "logp", INTERP_EXACT: "exact_level", INTERP_CLAMPED: "clamped_surface", INTERP_INVALID: "invalid", INTERP_NEAREST: "nearest_level"}
# which observed quantity maps to which state counterpart (None = no direct channel)
VARIABLES = {
    "metar": {"T2M": "surface:T2M", "U10": "surface:U10", "V10": "surface:V10", "Td": None, "MSLP": "surface:MSLP"},
    "drifter": {"T2M": "surface:T2M", "U10": "surface:U10", "V10": "surface:V10", "MSLP": "surface:MSLP"},
    "aircraft": {"T": "level:temperature", "U": "level:u_component_of_wind", "V": "level:v_component_of_wind"},
}


def _wrap_lon(lon):
    return np.mod(np.asarray(lon, dtype=np.float64), 360.0)


def _weights(latg: np.ndarray, long: np.ndarray, lat: np.ndarray, lon: np.ndarray):
    """Bilinear weights on the regular grid (lat descending 90→−90, lon ascending 0→…, periodic).  Points outside [−90, 90] get weight NaN."""
    lat = np.asarray(lat, dtype=np.float64); lon = _wrap_lon(lon)
    dlat = latg[0] - latg[1]; dlon = long[1] - long[0]
    fi = (latg[0] - lat) / dlat                       # 0 at latg[0]
    fj = (lon - long[0]) / dlon
    i0 = np.floor(fi).astype(np.int64); j0 = np.floor(fj).astype(np.int64)
    i0c = np.clip(i0, 0, len(latg) - 1); i1c = np.clip(i0 + 1, 0, len(latg) - 1)
    j0 = j0 % len(long); j1 = (j0 + 1) % len(long)
    wi = fi - i0; wj = fj - np.floor(fj)
    inside = (lat >= latg[-1]) & (lat <= latg[0])
    wi = np.where(inside, wi, np.nan)
    # at the last row (lat == -90) i0 == n-1 and i1 is clipped to n-1 with wi == 0 → fine
    return (i0c, i1c, j0, j1, wi, wj, inside)


def bilinear(field: np.ndarray, lat, lon, latg=None, long=None) -> tuple[np.ndarray, np.ndarray]:
    """Periodic-longitude bilinear interpolation.  Returns (values, valid)."""
    latg = np.linspace(90, -90, field.shape[0]) if latg is None else np.asarray(latg, float)
    long = np.arange(field.shape[1]) * (360.0 / field.shape[1]) if long is None else np.asarray(long, float)
    f = np.asarray(field, dtype=np.float64)
    i0, i1, j0, j1, wi, wj, inside = _weights(latg, long, lat, lon)
    v = (f[i0, j0] * (1 - wi) * (1 - wj) + f[i1, j0] * wi * (1 - wj) + f[i0, j1] * (1 - wi) * wj + f[i1, j1] * wi * wj)
    valid = inside & np.isfinite(v)
    return v, valid


def bracket_levels(p_hpa: np.ndarray, levels: np.ndarray = PRESSURE, surface_clamp_hpa: float | None = None):
    """k_lo (lower pressure / higher up), k_hi (higher pressure), w = weight of the lower-pressure level, inside.

    Linear in log p between the two bracketing levels; exactly on a level → k_lo == k_hi, w = 0; outside ]levels[0], levels[-1][ → inside=False.
    With ``surface_clamp_hpa`` (e.g. 1050) pressures in (levels[-1], surface_clamp_hpa] are evaluated AT the lowest level (flag
    ``clamped``) — near-surface reports in high-pressure regimes; above the top level nothing is extrapolated."""
    p_in = np.asarray(p_hpa, dtype=np.float64)
    clamped = np.zeros(len(np.atleast_1d(p_in)), dtype=bool)
    if surface_clamp_hpa is not None:
        clamped = (p_in > levels[-1]) & (p_in <= surface_clamp_hpa)
        p_in = np.where(clamped, levels[-1], p_in)
    lp = np.log(p_in); lv = np.log(np.asarray(levels, dtype=np.float64))
    exact = np.isin(lp, lv)
    inside = ((lp > lv[0]) & (lp < lv[-1]) & np.isfinite(lp)) | exact
    k_lo = np.clip(np.searchsorted(lv, lp, side="right") - 1, 0, len(lv) - 2)
    k_hi = k_lo + 1
    w = np.where(lv[k_hi] != lv[k_lo], (lv[k_hi] - lp) / (lv[k_hi] - lv[k_lo]), 0.0)
    k_exact = np.searchsorted(lv, lp)
    k_lo = np.where(exact, k_exact, k_lo); k_hi = np.where(exact, k_exact, k_hi); w = np.where(exact, 0.0, w)
    return k_lo, k_hi, w, inside, clamped


def interp_logp(level_stack: np.ndarray, lat, lon, p_hpa, latg=None, long=None, levels: np.ndarray = PRESSURE, surface_clamp_hpa: float | None = None):
    """level_stack [n_levels, 121, 240] (ordered like ``levels``) → values at (lat, lon, p) linear in log p.  Returns (values, valid, info)."""
    p = np.atleast_1d(np.asarray(p_hpa, dtype=np.float64)); lat = np.atleast_1d(np.asarray(lat, float)); lon = np.atleast_1d(lon)
    k_lo, k_hi, w, inside, clamped = bracket_levels(p, np.asarray(levels, float), surface_clamp_hpa)
    v_lo = np.full(len(p), np.nan); v_hi = np.full(len(p), np.nan); ok_lo = np.zeros(len(p), bool); ok_hi = np.zeros(len(p), bool)
    for k in np.unique(k_lo[inside]):
        m = inside & (k_lo == k); v_lo[m], ok_lo[m] = bilinear(level_stack[k], lat[m], lon[m], latg, long)
    for k in np.unique(k_hi[inside]):
        m = inside & (k_hi == k); v_hi[m], ok_hi[m] = bilinear(level_stack[k], lat[m], lon[m], latg, long)
    value = np.where(w > 0, w * v_lo + (1 - w) * v_hi, v_hi)
    valid = inside & ok_lo & ok_hi
    return value, valid, {"k_lo": k_lo, "k_hi": k_hi, "w": w, "inside": inside, "clamped": clamped}


def state_equiv(background: np.ndarray, source: str, lat, lon, p_hpa=None, variables=None, latg=None, long=None, mode: str = "logp", surface_clamp_hpa: float | None = None) -> dict:
    """Background-equivalent values per variable at the points.

    Returns {variable: {"value", "valid", "supported", "channel", "interp"}}; ``mode="logp"`` (V1) interpolates in log p between the
    bracketing levels, ``mode="nearest"`` takes the nearest pressure level (the historical C0 token convention, for the reference
    adapter only)."""
    background = np.asarray(background, dtype=np.float64)
    lat = np.atleast_1d(np.asarray(lat, float)); lon = np.atleast_1d(_wrap_lon(lon)); n = len(lat)
    out = {}
    for var in (variables or VARIABLES[source]):
        spec = VARIABLES[source][var]
        if spec is None:
            out[var] = {"value": np.full(n, np.nan), "valid": np.zeros(n, bool), "supported": False, "channel": None, "interp": None}
            continue
        kind, name = spec.split(":")
        if kind == "surface":
            v, ok = bilinear(background[SURF_CH[name]], lat, lon, latg, long)
            out[var] = {"value": v, "valid": ok, "supported": True, "channel": SURF_CH[name], "interp": "surface"}
        else:
            stack = np.stack([background[LEVEL_CH[name][int(p)]] for p in PRESSURE])
            if mode == "nearest":
                p = np.asarray(p_hpa, float); k = np.abs(p[:, None] - PRESSURE[None, :]).argmin(1)
                v = np.full(n, np.nan); ok = np.zeros(n, bool)
                for kk in np.unique(k):
                    m = k == kk; vv, oo = bilinear(stack[kk], lat[m], lon[m], latg, long); v[m] = vv; ok[m] = oo
                out[var] = {"value": v, "valid": ok, "supported": True, "channel": LEVEL_CH[name], "interp": "nearest_level", "interp_code": np.full(n, INTERP_NEAREST, np.int8)}
            else:
                v, ok, info = interp_logp(stack, lat, lon, p_hpa, latg, long, surface_clamp_hpa=surface_clamp_hpa)
                code = np.where(info["clamped"], INTERP_CLAMPED, np.where(info["k_lo"] == info["k_hi"], INTERP_EXACT, INTERP_LOGP)).astype(np.int8)
                code[~info["inside"]] = INTERP_INVALID
                out[var] = {"value": v, "valid": ok, "supported": True, "channel": LEVEL_CH[name], "interp": "logp", "k_lo": info["k_lo"], "k_hi": info["k_hi"], "w": info["w"], "clamped": info["clamped"], "interp_code": code}
    return out


class StaticFields:
    """The eight D3 channels + scoring masks (``static/static_1p5.npz``)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.lat = z["latitude"].astype(np.float64); self.lon = z["longitude"].astype(np.float64)
        self.channels = {k: z[k] for k in ("land_fraction", "orography_m", "orography_std_m", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "coast_distance_km")}
        self.masks = {k: z[k] for k in ("ocean_lt0.5", "ocean_lt0.1", "land_ge0.5") if k in z}
        self.manifest_sha = None
        z.close()                                                     # no open file handles: the object stays picklable for DataLoader workers

    def at(self, name: str, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        return bilinear(self.channels[name], lat, lon, self.lat, self.lon)

    def orography_at(self, lat, lon):
        return self.at("orography_m", lat, lon)

    def land_fraction_at(self, lat, lon):
        return self.at("land_fraction", lat, lon)

    def stack(self) -> np.ndarray:
        from .static import CHANNELS
        return np.stack([self.channels[c] for c in CHANNELS]).astype(np.float32)
