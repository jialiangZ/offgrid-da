"""Per-cycle metric records and pooled statistics for traditional DA v1.

One `cycle_metrics()` call scores every group on exactly the same fields and
denominators. Records are saved per cycle (small npz), so runs are resumable and
neural/traditional runners can execute in separate processes and be merged.

Metric definitions (PROTOCOL §1, §9):
- cos-latitude area weights, pooled over cycles (not a mean of per-cycle RMSE);
- 82-channel SSE, four surface variables, 82-channel error-balanced score;
- strata: season, latitude band, region, distance-to-nearest-context-obs, and
  context/held-out station positions (bilinear sampling of the error field);
- per-cycle SSE retained for day-block bootstrap (numerators AND denominators
  are resampled).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..data.alignment import sample_background_at_obs

NLAT, NLON = 121, 240
LAT = np.linspace(90.0, -90.0, NLAT)
LON = np.arange(NLON) * 1.5
COSW = np.maximum(np.cos(np.deg2rad(LAT)), 0.0)
SURFACE_CH = {"u10": 0, "v10": 1, "t2m": 2, "mslp": 3}
SURFACE_VARS = list(SURFACE_CH)
SEASONS = ("DJF", "MAM", "JJA", "SON")
LAT_BANDS = ((90, 60), (60, 30), (30, 0), (0, -30), (-30, -60), (-60, -90))
REGIONS = {"europe": (35, 70, -10, 40), "north_america": (25, 60, -130, -60),
           "east_asia": (20, 55, 100, 145)}
DIST_BINS = (0.0, 300.0, 600.0, 1000.0, np.inf)


def season_of(valid):
    m = int(valid.month) if hasattr(valid, "month") else int(str(valid)[5:7])
    return ("DJF", "MAM", "JJA", "SON")[(m % 12) // 3]


def _region_masks():
    lat2, lon2 = np.meshgrid(LAT, LON, indexing="ij")
    lon360 = np.mod(lon2, 360.0)
    masks, assigned = {}, np.zeros((NLAT, NLON), dtype=bool)
    for name, (la0, la1, lo0, lo1) in REGIONS.items():
        # REGIONS stores (south_lat, north_lat, west_lon, east_lon)
        lo_a, lo_b = lo0 % 360.0, lo1 % 360.0
        in_lon = (lon360 >= lo_a) & (lon360 <= lo_b) if lo_a <= lo_b else ((lon360 >= lo_a) | (lon360 <= lo_b))
        m = (lat2 >= la0) & (lat2 <= la1) & in_lon
        masks[name] = m
        assigned |= m
    masks["other"] = ~assigned
    return masks


REGION_MASKS = _region_masks()
LAT_BAND_MASKS = [((LAT >= b[1]) & (LAT <= b[0]))[:, None].repeat(NLON, 1) for b in LAT_BANDS]

# Guard: a silently empty region mask would produce 0/0 -> zero-error regions.
for _name, _m in REGION_MASKS.items():
    if _m.sum() == 0:
        raise ValueError(f"empty region mask: {_name}")


def unit_xyz(lat, lon):
    la = np.deg2rad(np.asarray(lat, dtype=np.float64))
    lo = np.deg2rad(np.mod(np.asarray(lon, dtype=np.float64), 360.0))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def denominators_at(valid, obs=None):
    """Group-independent metric denominators for one cycle."""
    d = {"den": float(COSW.sum()) * NLON,
         "den_season": np.full((len(SEASONS), 4), float(COSW.sum()) * NLON),
         "den_latband": np.array([[(COSW[:, None] * m).sum()] * 4 for m in LAT_BAND_MASKS]),
         "den_region": np.array([[(COSW[:, None] * REGION_MASKS[r]).sum()] * 4 for r in REGION_MASKS]),
         "den_dist": np.zeros((len(DIST_BINS) - 1, 4))}
    if obs is not None and len(obs["lat"]):
        tree = cKDTree(unit_xyz(obs["lat"], obs["lon"]))
        glat, glon = np.meshgrid(LAT, LON, indexing="ij")
        chord, _ = tree.query(unit_xyz(glat.ravel(), glon.ravel()), k=1)
        dist = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
        bidx = np.digitize(dist, DIST_BINS) - 1
        flat_cos = np.broadcast_to(COSW[:, None], (NLAT, NLON)).ravel()
        for b in range(len(DIST_BINS) - 1):
            d["den_dist"][b, :] = float(flat_cos[bidx == b].sum())
    return d


def cycle_metrics(valid, predictions, reference, den, obs=None, heldout=None):
    """Score one cycle for every group. predictions: dict name -> [82,H,W] physical."""
    season_i = SEASONS.index(season_of(valid))
    out = {}
    den_season = np.zeros((len(SEASONS), 4))
    den_season[season_i] = float(COSW.sum()) * NLON
    dist_masks = None
    if obs is not None and len(obs["lat"]):
        tree = cKDTree(unit_xyz(obs["lat"], obs["lon"]))
        glat, glon = np.meshgrid(LAT, LON, indexing="ij")
        chord, _ = tree.query(unit_xyz(glat.ravel(), glon.ravel()), k=1)
        dist = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
        bidx = np.digitize(dist, DIST_BINS) - 1
        dist_masks = [bidx == b for b in range(len(DIST_BINS) - 1)]
    for name, field in predictions.items():
        e = np.asarray(field, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
        e2 = e * e
        rec = {"sse": (e2 * COSW[:, None]).sum(axis=(1, 2))}
        sse_season = np.zeros((len(SEASONS), 4))
        sse_latband = np.zeros((len(LAT_BANDS), 4))
        sse_region = np.zeros((len(REGION_MASKS), 4))
        sse_dist = np.zeros((len(DIST_BINS) - 1, 4))
        for ci, ch in enumerate(SURFACE_CH.values()):
            ec = e2[ch] * COSW[:, None]
            sse_season[season_i, ci] = ec.sum()
            for bi, mask in enumerate(LAT_BAND_MASKS):
                sse_latband[bi, ci] = (ec * mask).sum()
            for ri, rname in enumerate(REGION_MASKS):
                sse_region[ri, ci] = (ec * REGION_MASKS[rname]).sum()
            if dist_masks is not None:
                flat = e2[ch].ravel()
                for b, m in enumerate(dist_masks):
                    sse_dist[b, ci] = float((flat[m] * np.broadcast_to(COSW[:, None], (NLAT, NLON)).ravel()[m]).sum())
        rec.update(sse_season=sse_season, sse_latband=sse_latband,
                   sse_region=sse_region, sse_dist=sse_dist)
        station_sse = np.zeros((2, 4))
        for r_id, role in enumerate((obs, heldout)):
            if role is None or len(role["lat"]) == 0:
                continue
            for ci, ch in enumerate(SURFACE_CH.values()):
                v = sample_background_at_obs(e[ch], LAT, LON, role["lat"], role["lon"])
                ok = np.isfinite(v)
                station_sse[r_id, ci] = float((v[ok] ** 2).sum())
        rec["sse_station"] = station_sse
        out[name] = rec
    out["_den"] = {"den_season": den_season}
    return out


# --------------------------------------------------------------------------- #
# storage
# --------------------------------------------------------------------------- #
def save_cycle(out_dir, valid, records, den, obs=None, heldout=None, extra=None):
    out_dir = Path(out_dir)
    (out_dir / "cycles").mkdir(parents=True, exist_ok=True)
    stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
    groups = [g for g in records if not g.startswith("_")]
    payload = {"time": np.array(str(valid)), "groups": np.array(groups),
               "den": np.float64(den["den"]),
               "den_season": records["_den"]["den_season"],
               "den_latband": den["den_latband"], "den_region": den["den_region"],
               "den_dist": den["den_dist"]}
    for key in ("sse", "sse_season", "sse_latband", "sse_region", "sse_dist", "sse_station"):
        payload[key] = np.stack([records[g][key] for g in groups])
    if obs is not None and len(obs.get("lat", [])):
        payload["station_n"] = np.array([len(obs["lat"]), 0 if heldout is None else len(heldout["lat"])])
    else:
        payload["station_n"] = np.array([0, 0 if heldout is None else len(heldout["lat"])])
    if extra:
        for k, v in extra.items():
            payload[f"extra_{k}"] = np.asarray(v)
    np.savez_compressed(out_dir / "cycles" / f"{stamp}.npz", **payload)
    return out_dir / "cycles" / f"{stamp}.npz"


class Pool:
    """Incremental pooling over saved per-cycle records (memory-light)."""

    def __init__(self):
        self.times, self.groups = [], []
        self.sse, self.den = [], []
        self.sse_season, self.sse_latband, self.sse_region = [], [], []
        self.sse_dist, self.sse_station = [], []
        self.den_season, self.den_latband, self.den_region, self.den_dist = [], [], [], []
        self.station_n = np.zeros(2)

    def add(self, payload):
        self.times.append(str(payload["time"]))
        self.groups.append(list(payload["groups"]))
        self.sse.append(payload["sse"])
        self.den.append(float(payload["den"]))
        self.sse_season.append(payload["sse_season"])
        self.sse_latband.append(payload["sse_latband"])
        self.sse_region.append(payload["sse_region"])
        self.sse_dist.append(payload["sse_dist"])
        self.sse_station.append(payload["sse_station"])
        self.den_season.append(payload["den_season"])
        self.den_latband.append(payload["den_latband"])
        self.den_region.append(payload["den_region"])
        self.den_dist.append(payload["den_dist"])
        self.station_n += payload["station_n"]

    def frame(self):
        groups = self.groups[0]
        if any(g != groups for g in self.groups):
            raise ValueError("inconsistent group lists across cycles")
        return {
            "times": np.asarray(self.times),
            "groups": groups,
            "sse": np.stack(self.sse),
            "den": np.asarray(self.den, dtype=np.float64),
            "sse_season": np.stack(self.sse_season),
            "sse_latband": np.stack(self.sse_latband),
            "sse_region": np.stack(self.sse_region),
            "sse_dist": np.stack(self.sse_dist),
            "sse_station": np.stack(self.sse_station),
            "den_season": np.sum(np.stack(self.den_season), axis=0),
            "den_latband": np.sum(np.stack(self.den_latband), axis=0),
            "den_region": np.sum(np.stack(self.den_region), axis=0),
            "den_dist": np.sum(np.stack(self.den_dist), axis=0),
            "station_n": self.station_n,
        }


def summarize(frame, loss_weights, physical_std, channels):
    """Pooled metrics from a frame (list of groups, per-cycle SSE arrays)."""
    groups = frame["groups"]
    den = frame["den"].sum()
    sse = frame["sse"].sum(axis=0)
    mse = sse / den
    rmse = np.sqrt(mse)
    out = {"cycles": int(len(frame["times"])), "denominator": float(den), "groups": groups,
           "period": [frame["times"][0], frame["times"][-1]],
           "surface_rmse": {g: {n: float(rmse[i, c]) for n, c in SURFACE_CH.items()}
                            for i, g in enumerate(groups)},
           "score": {}, "per_channel_rmse": {}, "season_rmse": {}, "latband_rmse": {},
           "region_rmse": {}, "dist_rmse": {}, "station_rmse": {}, "station_n":
               {"context": int(frame["station_n"][0]), "heldout": int(frame["station_n"][1])}}
    w = np.asarray(loss_weights, dtype=np.float64)
    ps = np.asarray(physical_std, dtype=np.float64)
    if ps.shape != (82,):
        raise ValueError("physical_std must have 82 channels")
    for i, g in enumerate(groups):
        # physical RMSE -> normalized MSE -> weighted dimensionless score
        out["score"][g] = float(np.sqrt(float((mse[i] / ps ** 2 * w).sum())))
        out["per_channel_rmse"][g] = {channels[c]: float(rmse[i, c]) for c in range(82)}
        out["season_rmse"][g] = {
            SEASONS[s]: {n: float(np.sqrt(frame["sse_season"][:, i, s, ci].sum() / max(frame["den_season"][s, ci], 1)))
                         for ci, n in enumerate(SURFACE_VARS)} for s in range(len(SEASONS))}
        out["latband_rmse"][g] = {
            f"{b[0]}..{b[1]}": {n: float(np.sqrt(frame["sse_latband"][:, i, k, ci].sum() / max(frame["den_latband"][k, ci], 1)))
                                for ci, n in enumerate(SURFACE_VARS)} for k, b in enumerate(LAT_BANDS)}
        out["region_rmse"][g] = {
            rn: {n: float(np.sqrt(frame["sse_region"][:, i, ri, ci].sum() / max(frame["den_region"][ri, ci], 1)))
                 for ci, n in enumerate(SURFACE_VARS)} for ri, rn in enumerate(REGION_MASKS)}
        out["dist_rmse"][g] = {
            f"{DIST_BINS[b]}..{DIST_BINS[b+1]}": {n: float(np.sqrt(frame["sse_dist"][:, i, b, ci].sum() / max(frame["den_dist"][b, ci], 1)))
                                                  for ci, n in enumerate(SURFACE_VARS)}
            for b in range(len(DIST_BINS) - 1)}
        out["station_rmse"][g] = {
            r: {n: float(np.sqrt(frame["sse_station"][:, i, rid, ci].sum() / max(frame["station_n"][rid], 1)))
                for ci, n in enumerate(SURFACE_VARS)} for rid, r in enumerate(("context", "heldout"))}
    return out


def bootstrap_paired(frame, groups, channel=2, n_boot=2000, block_days=14, seed=20261116):
    times = frame["times"]
    days = np.array([t[:10] for t in times])
    unique = np.unique(days)
    index = {d: np.where(days == d)[0] for d in unique}
    rng = np.random.default_rng(seed)
    G = len(groups)
    point = np.sqrt(frame["sse"][:, :, channel].sum(0) / frame["den"].sum())
    boots = np.empty((n_boot, G))
    nd = len(unique)
    nblocks = int(np.ceil(nd / block_days))
    for b in range(n_boot):
        starts = rng.integers(0, nd, nblocks)
        idx = np.concatenate([np.concatenate([index[unique[(s + k) % nd]] for k in range(block_days)])
                              for s in starts])
        boots[b] = np.sqrt(frame["sse"][idx][:, :, channel].sum(0) / frame["den"][idx].sum())
    out = {"groups": list(groups), "n_boot": n_boot, "block_days": int(block_days),
           "point": {g: float(point[i]) for i, g in enumerate(groups)},
           "ci95": {g: [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]
                    for i, g in enumerate(groups)},
           "paired": {}}
    for i in range(G):
        for j in range(i + 1, G):
            diff = boots[:, i] - boots[:, j]
            out["paired"][f"{groups[i]}-{groups[j]}"] = {
                "point": float(point[i] - point[j]),
                "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                "p_two_sided": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
            }
    return out
