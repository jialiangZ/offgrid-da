#!/usr/bin/env python3
"""Pilot: does a 0.25 deg grid lower the station innovation floor?

Re-runs the January-2020 audit behind docs/DATA_SPEC.md section 4 (fixed 6 h lead, 62 cycles at
06/18 UTC) with the project's own sample pipeline - METAR QC chain, 80/20 station split, bilinear
observation operator - twice:

  control : Pangu 1.5 deg + ERA5 1.5 deg (the archived WB2 240x121 zarrs, read by the ORIGINAL readers)
            -> must reproduce DATA_SPEC section 4, otherwise the pilot numbers are not comparable
  pilot   : Pangu 0.25 deg + ERA5 0.25 deg (WB2 1440x721 twins: same forecast model, same leads)
  pilot-6x6: the 0.25 deg fields block-averaged back to ~1.5 deg, to separate "finer grid" from
            "different forecast archive"

Only the grid changes between arms; observations, QC, split and operator are shared code.
Usage: .venv/bin/python scripts/pilot_res025_innovation.py [--out outputs/res025_pilot] [--limit N]
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from offgrid_da.data import dataset as dataset_mod
from offgrid_da.data.alignment import sample_background_at_obs
from offgrid_da.data.analysis import ERA5Reader
from offgrid_da.data.forecast import PanguReader
from offgrid_da.data.variables import GRID_VARIABLE_MAP
from offgrid_da.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
WB2 = "gs://weatherbench2/datasets/"
URLS = {
    "1.5": {
        "pangu": WB2 + "pangu/2018-2022_0012_240x121_equiangular_with_poles_conservative.zarr",
        "era5": WB2 + "era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
    },
    "0.25": {
        "pangu": WB2 + "pangu/2018-2022_0012_0p25.zarr",
        "era5": WB2 + "era5/1959-2022-6h-1440x721.zarr",
    },
}
# DATA_SPEC.md section 4 (Jan 2020, fixed 6 h lead, 62 cycles)
ARCHIVED = {"innov_mean": 0.071, "innov_std": 2.493, "innov_rmse": 2.494, "obs_era5_rmse_sample0": 2.475,
            "bg_era5_rmse_mean": 0.463, "bg_mean": 277.261, "bg_std": 20.044, "ref_mean": 277.256, "ref_std": 20.054,
            "stations_total": 5457, "stations_context": 4397, "stations_heldout": 1060,
            "obs_per_cycle_context": (3715, 3834, 3934)}


class GridReader:
    """Mixin: variables may be stored (..., latitude, longitude) in either orientation."""
    _lat_ascending: bool

    def _canonical(self, da) -> np.ndarray:
        v = np.asarray(da.transpose("latitude", "longitude").values, dtype=np.float32)
        return np.ascontiguousarray(v[::-1, :] if self._lat_ascending else v)

    def _axis(self) -> np.ndarray:
        lat = np.asarray(self.ds.latitude.values, dtype=np.float64)
        return (lat[::-1] if self._lat_ascending else lat).copy()

    def grid(self) -> dict[str, np.ndarray]:
        return {"latitude": self._axis(), "longitude": np.asarray(self.ds.longitude.values, dtype=np.float64).copy()}


class PanguReaderGrid(GridReader, PanguReader):
    def __init__(self, url: str) -> None:
        super().__init__(url)
        self._lat_ascending = bool(self.ds.latitude.values[0] < self.ds.latitude.values[-1])

    def read_background(self, init_time, lead_hours, variables=("2m_temperature",)) -> np.ndarray:
        init_time = pd.Timestamp(init_time)
        if not self.has_lead(lead_hours):
            raise KeyError(f"Pangu lead {lead_hours}h not available; available={sorted(set(self._lead_hours))}")
        lead_delta = (np.timedelta64(lead_hours, "h") if np.issubdtype(self.ds.prediction_timedelta.dtype, np.timedelta64)
                      else int(lead_hours))
        return np.stack([self._canonical(self.ds[GRID_VARIABLE_MAP[v]["pangu"]].sel(
            time=np.datetime64(init_time, "ns"), prediction_timedelta=lead_delta)) for v in variables], axis=0)


class ERA5ReaderGrid(GridReader, ERA5Reader):
    def __init__(self, url: str) -> None:
        super().__init__(url)
        self._lat_ascending = bool(self.ds.latitude.values[0] < self.ds.latitude.values[-1])

    def read_analysis(self, valid_time, variables=("2m_temperature",)) -> np.ndarray:
        valid_time = pd.Timestamp(valid_time)
        return np.stack([self._canonical(self.ds[GRID_VARIABLE_MAP[v]["era5"]].sel(time=np.datetime64(valid_time, "ns")))
                         for v in variables], axis=0)


def block_mean_6(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average a 721x1440 field (lat 90..-90 step 0.25) into 120x240 blocks of 6x6; the south-pole row
    (720) is dropped. Returns (field, block-centre latitudes)."""
    h, w = field.shape
    assert (h, w) == (721, 1440), field.shape
    f = field[:720].reshape(120, 6, 240, 6).mean(axis=(1, 3))
    lat = 90.0 - 0.25 * (6 * np.arange(120) + 2.5)
    return f, lat


def area_rmse(a: np.ndarray, b: np.ndarray, lat: np.ndarray) -> float:
    w = np.cos(np.deg2rad(lat))[:, None]
    e = a - b
    return float(np.sqrt((e ** 2 * w).sum() / (w.sum() * a.shape[1])))


def run_arm(label: str, cfg: dict, use_grid_readers: bool, limit: int | None, log) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg["time"]["lead_time_hours"] = 6                      # the audit's fixed 6 h lead
    cfg["data"]["pangu"]["url"] = URLS[label]["pangu"]
    cfg["data"]["era5"]["url"] = URLS[label]["era5"]
    dataset_mod.PanguReader = PanguReaderGrid if use_grid_readers else PanguReader
    dataset_mod.ERA5Reader = ERA5ReaderGrid if use_grid_readers else ERA5Reader
    t0 = time.time()
    ds = dataset_mod.SingleCycleDADataset(cfg, split="minimal")   # Jan 2020, the audit month
    log(f"[{label}] dataset ready in {time.time() - t0:.0f}s: {len(ds)} cycles, stations "
        f"{len(ds.context_stations)}/{len(ds.heldout_stations)} context/heldout, grid "
        f"{len(ds.pangu.grid()['latitude'])}x{len(ds.pangu.grid()['longitude'])}")
    # the grid-generic reader must reproduce the original reader bit-for-bit on the 1.5 deg zarr
    if use_grid_readers and label == "0.25":
        g = PanguReaderGrid(URLS["1.5"]["pangu"]); o = PanguReader(URLS["1.5"]["pangu"])
        row = ds.index.iloc[0]
        assert np.array_equal(g.read_background(row.init_time, 6), o.read_background(row.init_time, 6)), "grid reader != original on 1.5 deg"
        log(f"[{label}] grid-generic reader reproduces the original reader bit-for-bit on the 1.5 deg zarr")
    rows, innov_all, obs_ref_all, block_innov_all = [], [], [], []
    bg_cells_sum, bg_cells_sq, ref_cells_sum, ref_cells_sq, n_cells = 0.0, 0.0, 0.0, 0.0, 0
    n = len(ds) if limit is None else min(limit, len(ds))
    for i in range(n):
        t1 = time.time()
        s = ds[i]
        bg = s["background"][0].numpy().astype(np.float64)
        ref = s["reference"][0].numpy().astype(np.float64)
        glat = s["grid_latitude"].numpy().astype(np.float64)
        glon = s["grid_longitude"].numpy().astype(np.float64)
        for prefix, store in (("obs_", innov_all), ("heldout_obs_", None)):
            lat = s[f"{prefix}locations"][:, 0].numpy().astype(np.float64)
            lon = s[f"{prefix}locations"][:, 1].numpy().astype(np.float64)
            val = s[f"{prefix}values"].numpy().astype(np.float64)
            bgo = sample_background_at_obs(bg, glat, glon, lat, lon)
            refo = sample_background_at_obs(ref, glat, glon, lat, lon)
            ok = np.isfinite(bgo) & np.isfinite(refo)
            innov = val[ok] - bgo[ok]
            if prefix == "obs_":
                store.append(innov); obs_ref_all.append(val[ok] - refo[ok])
                n_ctx, innov_mean, innov_std, innov_rmse = int(ok.sum()), float(innov.mean()), float(innov.std()), float(np.sqrt((innov ** 2).mean()))
                obs_ref_rmse, dt_mean, dt_max = float(np.sqrt(((val[ok] - refo[ok]) ** 2).mean())), float(s["obs_time_offsets"].mean()), float(s["obs_time_offsets"].max())
            else:
                n_held = int(ok.sum())
        if bg.shape == (721, 1440):
            b6, lat6 = block_mean_6(bg)
            latc = s["obs_locations"][:, 0].numpy().astype(np.float64); lonc = s["obs_locations"][:, 1].numpy().astype(np.float64)
            b6o = sample_background_at_obs(b6, lat6, glon.reshape(240, 6).mean(axis=1), latc, lonc)
            okk = np.isfinite(b6o); block_innov_all.append(s["obs_values"].numpy().astype(np.float64)[okk] - b6o[okk])
        rows.append({"sample_id": s["sample_id"], "valid_time": str(s["valid_time"]), "n_obs_context": n_ctx, "n_obs_heldout": n_held,
                     "innov_mean_k": innov_mean, "innov_std_k": innov_std, "innov_rmse_k": innov_rmse, "obs_era5_rmse_k": obs_ref_rmse,
                     "bg_era5_rmse_k": area_rmse(bg, ref, glat), "obs_dt_min_mean": dt_mean, "obs_dt_min_max": dt_max, "seconds": time.time() - t1})
        bg_cells_sum += bg.sum(); bg_cells_sq += (bg ** 2).sum(); ref_cells_sum += ref.sum(); ref_cells_sq += (ref ** 2).sum(); n_cells += bg.size
        if (i + 1) % 10 == 0 or i == n - 1:
            log(f"[{label}] {i + 1}/{n} cycles, last {rows[-1]['valid_time']}, innov_rmse {innov_rmse:.3f} K, {time.time() - t1:.1f}s")
    pc = pd.DataFrame(rows)
    I = np.concatenate(innov_all); R = np.concatenate(obs_ref_all)
    summary = {
        "grid": f"{len(glat)}x{len(glon)}", "n_cycles": n, "valid_window": [rows[0]["valid_time"], rows[-1]["valid_time"]],
        "lead_hours": 6, "stations_context": len(ds.context_stations), "stations_heldout": len(ds.heldout_stations),
        "obs_per_cycle_context": {"min": int(pc.n_obs_context.min()), "mean": float(pc.n_obs_context.mean()), "max": int(pc.n_obs_context.max())},
        "innovation_obs_minus_bg_K": {"pooled_mean": float(I.mean()), "pooled_std": float(I.std()), "pooled_rmse": float(np.sqrt((I ** 2).mean())),
                                       "per_cycle_mean_of_mean": float(pc.innov_mean_k.mean()), "per_cycle_mean_of_std": float(pc.innov_std_k.mean()),
                                       "per_cycle_mean_of_rmse": float(pc.innov_rmse_k.mean())},
        "innovation_obs_minus_era5_K": {"pooled_rmse": float(np.sqrt((R ** 2).mean())), "sample0_rmse": float(pc.obs_era5_rmse_k.iloc[0])},
        "bg_vs_era5_area_rmse_K": {"mean": float(pc.bg_era5_rmse_k.mean()), "min": float(pc.bg_era5_rmse_k.min()), "max": float(pc.bg_era5_rmse_k.max())},
        "bg_t2m_K": {"mean": bg_cells_sum / n_cells, "std": float(np.sqrt(bg_cells_sq / n_cells - (bg_cells_sum / n_cells) ** 2)), "n_cells": n_cells},
        "ref_t2m_K": {"mean": ref_cells_sum / n_cells, "std": float(np.sqrt(ref_cells_sq / n_cells - (ref_cells_sum / n_cells) ** 2))},
    }
    if block_innov_all:
        B = np.concatenate(block_innov_all)
        summary["innovation_obs_minus_bg_6x6block_K"] = {"pooled_mean": float(B.mean()), "pooled_std": float(B.std()), "pooled_rmse": float(np.sqrt((B ** 2).mean())), "note": "0.25 deg fields block-averaged to ~1.5 deg before sampling"}
    return {"summary": summary, "per_cycle": pc}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/res025_pilot")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cycles (smoke)")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    cfg = load_config()
    log(f"config: minimal_window {cfg['minimal_window']}, station_split {cfg['station_split']}, metar {cfg['data']['metar']['layout']}")
    arms = {}
    for label, use_grid in (("1.5", False), ("0.25", True)):
        res = run_arm(label, cfg, use_grid, args.limit, log)
        res["per_cycle"].to_csv(out / f"per_cycle_{label.replace('.', '')}.csv", index=False)
        arms[label] = res["summary"]
        log(f"[{label}] SUMMARY {json.dumps(res['summary'], ensure_ascii=False)}")
    control = arms["1.5"]
    checks = {
        "innov_std": (control["innovation_obs_minus_bg_K"]["pooled_std"], ARCHIVED["innov_std"]),
        "innov_mean": (control["innovation_obs_minus_bg_K"]["pooled_mean"], ARCHIVED["innov_mean"]),
        "innov_rmse": (control["innovation_obs_minus_bg_K"]["pooled_rmse"], ARCHIVED["innov_rmse"]),
        "bg_era5_rmse_mean": (control["bg_vs_era5_area_rmse_K"]["mean"], ARCHIVED["bg_era5_rmse_mean"]),
        "bg_mean": (control["bg_t2m_K"]["mean"], ARCHIVED["bg_mean"]), "bg_std": (control["bg_t2m_K"]["std"], ARCHIVED["bg_std"]),
        "stations_context": (control["stations_context"], ARCHIVED["stations_context"]), "stations_heldout": (control["stations_heldout"], ARCHIVED["stations_heldout"]),
    }
    checks_ok = {k: abs(float(a) - float(b)) <= (0.005 if isinstance(b, float) and abs(b) < 1000 else 0.0) for k, (a, b) in checks.items()}
    log("control vs DATA_SPEC §4: " + ", ".join(f"{k} {a:.3f}/{b}" if isinstance(b, float) else f"{k} {a}/{b}" for k, (a, b) in checks.items()))
    log("control reproduces the archive: " + str(all(checks_ok.values())))
    summary = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               "urls": URLS, "archived_reference_DATA_SPEC_4": ARCHIVED, "control_reproduces_archive": checks_ok, "arms": arms}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {out / 'summary.json'}")
    return 0 if all(checks_ok.values()) else 2


if __name__ == "__main__":
    sys.exit(main())
