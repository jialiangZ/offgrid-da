"""Frozen ArchesWeather-250k forecast runner for ensemble propagation.

Run with the geoarches environment:
    experiments/archesweather-reproduction/geoarches/.venv/bin/python

Loads the frozen checkpoint/config/statistics from
outputs/forecast_freeze/archesweather_250k_20261031 (sha256-verified, including
the geoarches worktree patch), and advances batches of physical full states:

    next(t+6h) = M(state(t), prev_state(t-6h), timestamp(t))

exactly as scripts/generate_full_state_backgrounds.py (fp32, TF32 disabled,
longitude roll +120 on entry / -120 on exit, forecast normalization stats).
The model is never trained or modified.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.data.full_state_data import CHANNELS, SURFACE, LEVEL, PRESSURE  # noqa: E402

FREEZE = ROOT / "outputs/forecast_freeze/archesweather_250k_20261031"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenArchesForecast:
    def __init__(self, device="cuda:0", batch_size=8):
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        manifest = json.loads((FREEZE / "manifest.json").read_text())
        ckpt = FREEZE / "checkpoint.ckpt"
        config = FREEZE / "config.yaml"
        stats_path = FREEZE / "normalization_stats.pt"
        for path, key in [(ckpt, "checkpoint"), (config, "config"), (stats_path, "normalization")]:
            if _sha256(path) != manifest[key]["sha256"]:
                raise ValueError(f"Frozen forecast file changed: {path}")
        geo = ROOT / "experiments/archesweather-reproduction/geoarches"
        head = subprocess.check_output(["git", "-C", str(geo), "rev-parse", "HEAD"]).decode().strip()
        patch = hashlib.sha256(subprocess.check_output(["git", "-C", str(geo), "diff", "--binary", "HEAD"])).hexdigest()
        if head != manifest["geoarches"]["head"] or patch != manifest["geoarches"]["worktree_patch_sha256"]:
            raise ValueError("Frozen forecast implementation changed")

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        cfg = OmegaConf.load(config)
        OmegaConf.resolve(cfg)
        model = instantiate(cfg.module.module, cfg.module)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["global_step"] != 250000:
            raise ValueError("Unexpected checkpoint step")
        model.load_state_dict(state["state_dict"], strict=True)
        del state
        self.model = model.eval().to(self.device)
        stats = torch.load(stats_path, map_location="cpu", weights_only=True)
        self.s_mean = stats["surface_mean"].to(self.device)
        self.s_std = stats["surface_std"].to(self.device)
        self.l_mean = stats["level_mean"].to(self.device)
        self.l_std = stats["level_std"].to(self.device)
        self.batch_size = int(batch_size)
        self.n_steps = 0

    def _split(self, states):
        states = np.asarray(states, dtype=np.float32)
        if states.shape[1:] != (82, 121, 240):
            raise ValueError("expected [k,82,121,240] physical states")
        surface = torch.from_numpy(states[:, :4]).unsqueeze(2)
        level = torch.from_numpy(states[:, 4:]).reshape(-1, 6, 13, 121, 240)
        return surface, level

    def _normalize_roll(self, surface, level):
        surface = (surface.to(self.device) - self.s_mean) / self.s_std
        level = (level.to(self.device) - self.l_mean) / self.l_std
        return surface.roll(120, -1), level.roll(120, -1)

    def propagate(self, prev_states, states, timestamp_s):
        """prev/states [k,82,121,240] physical at t-6h/t; timestamp int seconds at t.

        Returns physical full states at t+6h, [k,82,121,240] float32.
        """
        from tensordict import TensorDict

        k = len(states)
        timestamp_s = int(timestamp_s)
        out = np.empty((k, 82, 121, 240), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, k, self.batch_size):
                end = min(start + self.batch_size, k)
                ps, pl = self._split(prev_states[start:end])
                cs, cl = self._split(states[start:end])
                ps, pl = self._normalize_roll(ps, pl)
                cs, cl = self._normalize_roll(cs, cl)
                n = end - start
                batch = {
                    "state": TensorDict({"surface": cs, "level": cl}, batch_size=[n], device=self.device),
                    "prev_state": TensorDict({"surface": ps, "level": pl}, batch_size=[n], device=self.device),
                    "timestamp": torch.full((n,), timestamp_s, dtype=torch.int32),
                    "lead_time_hours": torch.full((n,), 6, dtype=torch.int32),
                }
                pred = self.model.forward(batch)
                surface = (pred["surface"] * self.s_std + self.s_mean).float().roll(-120, -1)
                level = (pred["level"] * self.l_std + self.l_mean).float().roll(-120, -1)
                if not (torch.isfinite(surface).all() and torch.isfinite(level).all()):
                    raise ValueError("Nonfinite forecast member")
                out[start:end, :4] = surface[:, :, 0].cpu().numpy()
                out[start:end, 4:] = level.reshape(n, 78, 121, 240).cpu().numpy()
                self.n_steps += n
        return out


def load_era5_state(valid, era5_dir=None):
    """Physical 82-channel ERA5 state at valid time (canonical grid), float32."""
    import pandas as pd
    import xarray as xr

    valid = pd.Timestamp(valid)
    era5_dir = Path(era5_dir or ROOT / "experiments/archesweather-reproduction/data/era5_240/full")
    path = era5_dir / f"era5_240_{valid.year}_{valid.hour}h.nc"
    with xr.open_dataset(str(path)) as ds:
        d = ds.sel(time=np.datetime64(valid)).sortby("latitude", ascending=False).sortby("longitude")
        a = [d[v].transpose("latitude", "longitude").values for v in SURFACE]
        for v in LEVEL:
            for p in PRESSURE:
                a.append(d[v].sel(level=p).transpose("latitude", "longitude").values)
    state = np.stack(a).astype(np.float32)
    if not np.isfinite(state).all():
        raise ValueError(f"nonfinite ERA5 state at {valid}")
    return state
