"""Unified cycle data access for traditional DA v1 (all years, frozen caches).

Provides background (sha-verified manifest npz), ERA5 reference (local nc shards)
and multivar METAR tokens (frozen cache with raw-source hash verification) for
any valid time in 2018-2022. Mirrors the provenance checks of
MultivarMetarDataset.observation_sample / eval_independent_2022.TestYearDataset.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS, SURFACE, LEVEL, PRESSURE, read_state, digest  # noqa: E402
from offgrid_da.data.metar import metar_hour_url  # noqa: E402
from offgrid_da.data.metar_multivar import build_records, pack_records  # noqa: E402
from offgrid_da.data.multivar_dataset import MultivarMetarDataset  # noqa: E402
from offgrid_da.utils.io import gs_to_https  # noqa: E402

MANIFESTS = {
    "train_val": ROOT / "outputs/single_da_05_input82_ablation/backgrounds/manifest.json",
    "test_2022": ROOT / "outputs/fullstate_backgrounds_test_2022/manifest.json",
}
ERA5_DIR = ROOT / "experiments/archesweather-reproduction/data/era5_240/full"


class Era5ReferenceReader:
    def __init__(self, era5_dir=ERA5_DIR):
        self.dir = Path(era5_dir)
        self._nc: dict[tuple[int, int], xr.Dataset] = {}

    def read(self, valid: pd.Timestamp) -> np.ndarray:
        valid = pd.Timestamp(valid)
        key = (valid.year, valid.hour)
        if key not in self._nc:
            path = self.dir / f"era5_240_{valid.year}_{valid.hour}h.nc"
            self._nc[key] = xr.open_dataset(str(path))
        ds = self._nc[key].sel(time=np.datetime64(valid)).sortby("latitude", ascending=False).sortby("longitude")
        a = [ds[v].transpose("latitude", "longitude").values for v in SURFACE]
        for v in LEVEL:
            for p in PRESSURE:
                a.append(ds[v].sel(level=p).transpose("latitude", "longitude").values)
        state = np.stack(a).astype(np.float32)
        if not np.isfinite(state).all():
            raise ValueError(f"nonfinite reference at {valid}")
        return state

    def close(self):
        for ds in self._nc.values():
            ds.close()
        self._nc.clear()


class CycleData:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.manifests = {}
        self.rows_by_year: dict[int, list] = {}
        for name, path in MANIFESTS.items():
            m = json.loads(path.read_text())
            if m["channel_names"] != CHANNELS:
                raise ValueError("channel order mismatch")
            self.manifests[name] = (path.parent, m)
            for row in m["samples"]:
                y = int(row["valid_utc"][:4])
                self.rows_by_year.setdefault(y, []).append((path.parent, row))
        for y in self.rows_by_year:
            self.rows_by_year[y].sort(key=lambda t: t[1]["valid_utc"])
        # observation machinery (scales, reader, token signature, cache dir)
        self.mm = MultivarMetarDataset(self.root, "val")
        self.era5 = Era5ReferenceReader()

    def years(self):
        return sorted(self.rows_by_year)

    def rows(self, year):
        return self.rows_by_year[year]

    @staticmethod
    def valid_time(row):
        return pd.Timestamp(row["valid_utc"]).tz_convert("UTC").tz_localize(None)

    def background(self, item):
        bdir, row = item
        return read_state(bdir / row["file"], row["sha256"])

    def reference(self, valid):
        return self.era5.read(valid)

    def observation_sample(self, valid: pd.Timestamp):
        """Frozen multivar tokens for an explicit valid time (with provenance checks)."""
        valid = pd.Timestamp(valid)
        path = self.mm.cache / (valid.strftime("%Y%m%dT%H") + ".pt")
        stamps = pd.date_range((valid - pd.Timedelta(minutes=105)).floor("h"), valid.floor("h"), freq="h")
        sources = [self.root / "outputs/cache" / hashlib.sha1(
            gs_to_https(metar_hour_url(self.mm.reader.base_url, self.mm.reader.layout, t)).encode()).hexdigest()
            for t in stamps]

        def check_sources(sample):
            if len(sample["raw_sha256"]) != len(sources):
                return False
            return all(p.exists() and digest(p) == exp for p, exp in zip(sources, sample["raw_sha256"]))

        if path.exists():
            sample = torch.load(path, map_location="cpu", weights_only=False)
            if sample["token_signature"] != self.mm.token_signature or pd.Timestamp(sample["valid_time"]) != valid:
                raise ValueError("Token provenance mismatch")
            if not check_sources(sample):
                raise ValueError("Raw observation source changed")
            return sample
        raw = self.mm.reader.read_window(valid - pd.Timedelta(minutes=60), valid)
        records, report = build_records(raw, valid)
        sample = pack_records(records, valid, self.mm.scales)
        sample.update(qc_report=report, valid_time=valid, token_signature=self.mm.token_signature,
                      raw_sha256=[digest(p) for p in sources])
        for prefix in ("obs", "heldout_obs"):
            for suffix in ("values", "values_normalized", "locations", "time_offsets", "error", "error_normalized"):
                if not torch.isfinite(sample[prefix + "_" + suffix]).all():
                    raise ValueError("Nonfinite observation")
        fd, name = tempfile.mkstemp(prefix=path.name, dir=self.mm.cache)
        try:
            with os.fdopen(fd, "wb") as stream:
                torch.save(sample, stream)
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        return sample


def tuning_subset_2021():
    """Predeclared 122-cycle tuning subset (PROTOCOL §8): every 3rd day, rotating phase."""
    base = pd.Timestamp("2021-01-01")
    times = []
    for d in range(365):
        if d % 3 == 0:
            phase = (d // 3) % 4
            times.append(base + pd.Timedelta(days=d, hours=6 * phase))
    return times


def context_fourvar(sample):
    """Extract context observations for the four assimilated variables.

    Returns dict with variables, values (physical), lat, lon, elevation,
    time_offsets, quality, error_cached (instrument+representativeness quadrature).
    """
    v = sample["obs_variables"].numpy()
    keep = np.isin(v, [0, 1, 2, 4])
    loc = sample["obs_locations"].numpy()[keep]
    return {
        "variables": v[keep].astype(np.int64),
        "values": sample["obs_values"].numpy()[keep].astype(np.float64),
        "lat": loc[:, 0].astype(np.float64),
        "lon": loc[:, 1].astype(np.float64),
        "elevation": loc[:, 2].astype(np.float64),
        "time_offsets": sample["obs_time_offsets"].numpy()[keep].astype(np.float64),
        "quality": sample["obs_quality"].numpy()[keep],
        "error_cached": sample["obs_error"].numpy()[keep].astype(np.float64),
        "station_ids": [s for s, k in zip(sample["context_station_ids"], keep) if k],
    }
