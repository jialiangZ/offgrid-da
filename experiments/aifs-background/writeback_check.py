#!/usr/bin/env python3
"""AIFS native-state write-back check (obs_time_pilot, parallel task; a few fixed samples, no full-year run).

Run in the PROJECT venv (computes the DA increments):
    .venv/bin/python experiments/aifs-background/writeback_check.py --stage increments --gpu 3
and in the AIFS v1.1 venv (native write-back + frozen +6 h forecasts):
    experiments/aifs-background/v1.1/.venv/bin/python experiments/aifs-background/writeback_check.py --stage aifs --gpu 3

Stage ``increments``: for the fixed analysis times t, analysis increments delta = analysis - background on the 1.5deg
82-channel state from the da_12 s42 (DA10) best checkpoint (read-only), saved as physical-unit npz.
Stage ``aifs``:
  A. baseline +6 h forecast from the native inputs [t-6h, t] (same code path as run_aifs_background.py) -> F0
  B. zero-increment write-back: identical inputs -> F_zero must equal F0 bitwise (run twice: determinism)
  C. surface non-zero increment: native ``2t`` at frame t += upsample(delta_2t)  (other inputs bitwise unchanged)
  D. upper-air non-zero increment: native ``t`` at 500 hPa at frame t += upsample(delta_t500)
  E. all 82 channels written back (the full analysis state) -> F_all
  F. verification against ERA5 at t+6h (era5_240): global cos-lat RMSE of 2t, t500, msl for F0 / F_zero / F_2t / F_t500 / F_all,
     and the round-trip check F0 (box-averaged to 1.5deg) == archived background state_<t+6h>.npz.
Constants (lsm/z/slor/sdor) and the date/forcing are never modified.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(HERE)]
OUT = ROOT / "outputs/obs_time_pilot/aifs_writeback"
SAMPLES = ["2021011500", "2021071500", "2021101512"]      # fixed analysis times t (inputs at t and t-6h exist locally)
SURFACE = ["10u", "10v", "2t", "msl"]; LEVEL_VARS = ["z", "u", "v", "t", "q", "w"]; PRESSURES = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
OUT_NAMES = SURFACE + [f"{b}_{lv}" for b in LEVEL_VARS for lv in PRESSURES]
CHANNELS = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"] + [f"{v}@{p}hPa" for v in ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"] for p in PRESSURES]
NATIVE_TO_CHANNEL = {OUT_NAMES[i]: CHANNELS[i] for i in range(82)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stage_increments(a):
    import torch
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    import step8_5_scaling_lib as lib
    from eval_step8_5_scaling import load_group_model
    from eval_independent_2022_da12 import AIFSTestYearDataset
    from offgrid_da.data.multivar_dataset import multivar_collate
    device = torch.device("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    for g, d, arm in (("da10_s42", lib.AIFS_EXP / "seed42/da/formal", "da"), ("nc30_s42", lib.run_dir("tiny", "nc", 42), "nc")):
        if (d / "best.pt").exists():
            models[g] = (load_group_model(d, "best", arm, "tiny", 42, None, device)[0], arm, sha(d / "best.pt"))
    ds = AIFSTestYearDataset(2021)
    index = {pd.Timestamp(r["valid_utc"]).strftime("%Y%m%d%H"): i for i, r in enumerate(ds.rows)}
    norm = json.loads((lib.AIFS_EXP / "normalization.json").read_text()); mean = np.array(norm["input_mean"]); std = np.array(norm["input_std"])
    man = {"samples": SAMPLES, "models": {k: v[2] for k, v in models.items()}, "files": {}}
    for s in SAMPLES:
        i = index[s]; sample = multivar_collate([ds[i]])
        x = sample["background_normalized"].to(device); obs = {k: sample[k].to(device) for k in lib.OBSERVATION_KEYS}
        for g, (m, arm, _) in models.items():
            with torch.inference_mode():
                f = m(x, lib.prepare_batch_obs(arm, obs))["analysis"]
            delta = (f - x)[0].cpu().numpy().astype(np.float64) * std[:, None, None]      # physical units [82,121,240]
            p = OUT / f"delta_{g}_{s}.npy"
            np.save(p, delta.astype(np.float32))
            man["files"][p.name] = {"sha256": sha(p), "rms_by_channel": {c: float(np.sqrt(np.nanmean((delta[k] * np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None]) ** 2))) for k, c in enumerate(CHANNELS) if c in ("2m_temperature", "temperature@500hPa", "mean_sea_level_pressure", "10m_u_component_of_wind")},
                                    "max_abs_t2m": float(np.abs(delta[2]).max()), "max_abs_t500": float(np.abs(delta[CHANNELS.index("temperature@500hPa")]).max())}
            print(s, g, {k: round(v, 4) for k, v in man["files"][p.name]["rms_by_channel"].items()}, flush=True)
    (OUT / "increments_manifest.json").write_text(json.dumps(man, indent=2) + "\n")


def _bilinear_upsample_1p5_to_0p25(field):
    """[C,121,240] (lat desc, lon 0..360) -> [C,721,1440] bilinear, periodic in longitude, edge-clamped in latitude."""
    import torch
    import torch.nn.functional as F
    t = torch.tensor(np.asarray(field, dtype=np.float32))[None]
    t = torch.cat([t, t[..., :1]], dim=-1)                       # periodic longitude
    up = F.interpolate(t, size=(721, 1440), mode="bilinear", align_corners=True)[0]
    return up.numpy().astype(np.float32)


def stage_aifs(a):
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    from anemoi.inference.runners.simple import SimpleRunner
    import anemoi.inference.runner as _R
    import zstd_io
    from run_aifs_background import input_channel_names, ensure_constants, CKPT, CONSTANTS

    def box7_stride6(a):
        """7x7 box mean on 0.25deg (covers each 1.5deg cell), then stride-6 sample (verbatim from run_aifs_background.py)."""
        p_ = np.pad(a, ((0, 0), (3, 3), (3, 3)), mode="edge")
        o = np.zeros((a.shape[0], 121, 240), dtype=np.float64)
        for di in range(7):
            for dj in range(7):
                o += p_[:, di:di + 721:6, dj:dj + 1440:6]
        return (o / 49).astype(np.float32)
    from earthkit.regrid.db import find as find_matrix
    _orig_run = _R.Runner.run

    def _run_bf16(self, *a_, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return _orig_run(self, *a_, **k)
    _R.Runner.run = _run_bf16
    runner = SimpleRunner(CKPT, device="cuda")
    z_in, _ = find_matrix({"grid": (0.25, 0.25)}, {"grid": "N320"}, "linear")
    z_025, _ = find_matrix({"grid": "N320"}, {"grid": (0.25, 0.25)}, "linear")
    in_dir = ROOT / "experiments/aifs-background/data/aifs_inputs/2021"
    consts = ensure_constants(in_dir.parent / "constants_0p25.npy")
    consts_n320 = (z_in @ consts.reshape(4, -1).T).T
    const_fields = {name: np.stack([v, v]) for name, v in zip(CONSTANTS, consts_n320)}
    names = input_channel_names()
    inc_man = json.loads((OUT / "increments_manifest.json").read_text())
    results = {"checkpoint": CKPT, "checkpoint_sha256": sha(CKPT), "native_input": {"variables": names, "n_variables": len(names), "frames": 2, "grid": "N320 (542080 points)",
                "constants": list(CONSTANTS)}, "channel_map_82_to_native": CHANNELS, "samples": {}}
    # ERA5 reference at t+6h
    import xarray as xr

    def era5(t):
        p = ROOT / f"experiments/archesweather-reproduction/data/era5_240/full/era5_240_{t.year}_{t.hour}h.nc"
        ds = xr.open_dataset(str(p)).sel(time=np.datetime64(t)).sortby("latitude", ascending=False).sortby("longitude")
        long = {"10u": "10m_u_component_of_wind", "10v": "10m_v_component_of_wind", "2t": "2m_temperature", "msl": "mean_sea_level_pressure", "z": "geopotential", "u": "u_component_of_wind", "v": "v_component_of_wind", "t": "temperature", "q": "specific_humidity", "w": "vertical_velocity"}
        arr = [ds[long[v]].transpose("latitude", "longitude").values for v in SURFACE]
        for v in LEVEL_VARS:
            for pr in PRESSURES:
                arr.append(ds[long[v]].sel(level=pr).transpose("latitude", "longitude").values)
        return np.stack(arr).astype(np.float64)

    def rmse(a_, b_):
        w = np.cos(np.deg2rad(np.linspace(90, -90, 121)))[:, None]
        return float(np.sqrt(((a_ - b_) ** 2 * w).sum() / (w * np.ones_like(b_)).sum()))

    def forecast(t, modify=None, scale=1.0, delta_file=None):
        t_prev = t - dt.timedelta(hours=6)
        cur = zstd_io.load_array(zstd_io.resolve(in_dir, t.strftime("%Y%m%d%H"), "npy")); prev = zstd_io.load_array(zstd_io.resolve(in_dir, t_prev.strftime("%Y%m%d%H"), "npy"))
        flat = np.empty((180, 721 * 1440), dtype=np.float32); flat[0::2] = np.asarray(prev, dtype=np.float32).reshape(90, -1); flat[1::2] = np.asarray(cur, dtype=np.float32).reshape(90, -1)
        n320 = (z_in @ flat.T).T
        fields = {name: n320[2 * i:2 * i + 2].copy() for i, name in enumerate(names)}
        fields.update({k: v.copy() for k, v in const_fields.items()})
        before = {k: v.copy() for k, v in fields.items()}
        if modify is not None:
            delta = np.load(OUT / delta_file)                               # [82,121,240] physical
            for native_name, ch in modify.items():
                d = _bilinear_upsample_1p5_to_0p25(delta[CHANNELS.index(ch)][None])[0]        # [721,1440]
                d320 = (z_in @ d.reshape(1, -1).T).T.reshape(-1)                            # N320
                fields[native_name][1] = (fields[native_name][1] + scale * d320).astype(np.float32)   # frame t only
        changed = {k: bool(not np.array_equal(before[k], fields[k])) for k in fields}
        state = dict(date=t, fields=fields)
        res = list(runner.run(input_state=state, lead_time="6h"))[-1]
        arr = np.stack([np.asarray(res["fields"][n], dtype=np.float32) for n in OUT_NAMES])
        return arr, changed

    for s in SAMPLES:
        t = dt.datetime(int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]))
        f0, ch0 = forecast(t)
        f0b, _ = forecast(t)
        fz, _ = forecast(t, modify={"2t": "2m_temperature"}, scale=0.0, delta_file=f"delta_da10_s42_{s}.npy")
        f2t, ch2t = forecast(t, modify={"2t": "2m_temperature"}, scale=1.0, delta_file=f"delta_da10_s42_{s}.npy")
        f2t5, _ = forecast(t, modify={"2t": "2m_temperature"}, scale=5.0, delta_file=f"delta_da10_s42_{s}.npy")
        ft500, cht = forecast(t, modify={"t_500": "temperature@500hPa"}, scale=1.0, delta_file=f"delta_da10_s42_{s}.npy")
        ft5005, _ = forecast(t, modify={"t_500": "temperature@500hPa"}, scale=5.0, delta_file=f"delta_da10_s42_{s}.npy")
        fall, chall = forecast(t, modify={n: NATIVE_TO_CHANNEL[n] for n in OUT_NAMES}, scale=1.0, delta_file=f"delta_da10_s42_{s}.npy")
        g = lambda arr: box7_stride6((z_025 @ arr.T).T.reshape(82, 721, 1440))
        G0, Gz, G2t, G2t5, Gt, Gt5, Gall = map(g, (f0, fz, f2t, f2t5, ft500, ft5005, fall))
        ref = era5(t + dt.timedelta(hours=6))
        arch_path = ROOT / f"outputs/single_da_12_aifs_background/backgrounds/background_{(t + dt.timedelta(hours=6)).strftime('%Y%m%dT%H')}.npz"
        arch = np.load(arch_path) if arch_path.exists() else None
        i2t, it500, imsl = OUT_NAMES.index("2t"), OUT_NAMES.index("t_500"), OUT_NAMES.index("msl")
        r = {"t": t.isoformat(), "valid": (t + dt.timedelta(hours=6)).isoformat(),
             "determinism_zero_increment_bitwise": bool(np.array_equal(f0, f0b)), "zero_increment_equals_baseline_bitwise": bool(np.array_equal(f0, fz)),
             "bf16_noise_floor_max_abs_F0_minus_F0b": {"2t": float(np.abs(f0[i2t] - f0b[i2t]).max()), "t500": float(np.abs(f0[it500] - f0b[it500]).max()), "all": float(np.abs(f0 - f0b).max())},
             "zero_increment_max_abs_diff": {"2t": float(np.abs(fz[i2t] - f0[i2t]).max()), "t500": float(np.abs(fz[it500] - f0[it500]).max())},
             "changed_inputs": {"2t": [k for k, v in ch2t.items() if v], "t_500": [k for k, v in cht.items() if v], "all": int(sum(chall.values()))},
             "max_abs_forecast_change_2t": {"scale1": float(np.abs(f2t[i2t] - f0[i2t]).max()), "scale5": float(np.abs(f2t5[i2t] - f0[i2t]).max())},
             "max_abs_forecast_change_t500": {"scale1": float(np.abs(ft500[it500] - f0[it500]).max()), "scale5": float(np.abs(ft5005[it500] - f0[it500]).max())},
             "rmse_1p5_vs_era5_t+6h": {"F0": {"2t": rmse(G0[i2t], ref[i2t]), "t500": rmse(G0[it500], ref[it500]), "msl": rmse(G0[imsl], ref[imsl])},
                                      "F_zero": {"2t": rmse(Gz[i2t], ref[i2t]), "t500": rmse(Gz[it500], ref[it500])},
                                      "F_2t": {"2t": rmse(G2t[i2t], ref[i2t]), "t500": rmse(G2t[it500], ref[it500]), "msl": rmse(G2t[imsl], ref[imsl])},
                                      "F_2t_x5": {"2t": rmse(G2t5[i2t], ref[i2t])},
                                      "F_t500": {"2t": rmse(Gt[i2t], ref[i2t]), "t500": rmse(Gt[it500], ref[it500])},
                                      "F_t500_x5": {"t500": rmse(Gt5[it500], ref[it500])},
                                      "F_all": {"2t": rmse(Gall[i2t], ref[i2t]), "t500": rmse(Gall[it500], ref[it500]), "msl": rmse(Gall[imsl], ref[imsl])}},
             "roundtrip_F0_vs_archived_background": None,
             "inputs_sha256": {"cur": sha(zstd_io.resolve(in_dir, s, "npy")), "prev": sha(zstd_io.resolve(in_dir, (t - dt.timedelta(hours=6)).strftime("%Y%m%d%H"), "npy"))},
             "increment_file_sha256": inc_man["files"][f"delta_da10_s42_{s}.npy"]["sha256"]}
        if arch is not None:
            arch_state = np.concatenate([arch["surface"][:, 0], arch["level"].reshape(78, 121, 240)])
            r["roundtrip_F0_vs_archived_background"] = {c: float(np.abs(G0[k] - arch_state[k]).max()) for k, c in enumerate(CHANNELS) if c in ("2m_temperature", "temperature@500hPa", "mean_sea_level_pressure")}
            r["roundtrip_rmse_F0_vs_archived_background"] = {c: float(np.sqrt(np.nanmean((G0[k].astype(np.float64) - arch_state[k]) ** 2))) for k, c in enumerate(CHANNELS) if c in ("2m_temperature", "temperature@500hPa", "mean_sea_level_pressure")}
        results["samples"][s] = r
        print(json.dumps(r, indent=1), flush=True)
    results["generated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (OUT / "writeback_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("written", OUT / "writeback_results.json")


if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("increments", "aifs")); ap.add_argument("--gpu", type=int, default=3)
    a = ap.parse_args()
    {"increments": stage_increments, "aifs": stage_aifs}[a.stage](a)
