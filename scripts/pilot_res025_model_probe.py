#!/usr/bin/env python3
"""Engineering probe for the 0.25 deg pilot: what does the current DA model cost on a 721x1440 grid?

Builds the single_da_02 model (configs/da/single_cycle_v1.json) exactly as the trainer does, takes one real
January-2020 sample through single_cycle_collate, and measures a forward+backward step at
  (a) the native 1.5 deg shape [B,1,121,240]            (reference point)
  (b) the same sample upsampled 6x to [B,1,721,1440]    (0.25 deg shape; values are placeholders, only
      shapes drive the cost: conv stack ~ 36x, station->grid attention radius-based in km)
Reports peak CUDA memory and step time per (resolution, batch size).
Usage: CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/pilot_res025_model_probe.py [--out outputs/res025_pilot]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from offgrid_da.data.collate import single_cycle_collate
from offgrid_da.data.dataset import SingleCycleDADataset
from offgrid_da.models import CrossAttentionAnalysisModel
from offgrid_da.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
OBSERVATION_KEYS = ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask")


def upsample_batch(batch: dict, factor: int = 6) -> dict:
    out = dict(batch)
    for key in ("background", "background_normalized", "reference", "reference_normalized"):
        if key in batch:
            x = batch[key]
            out[key] = torch.repeat_interleave(torch.repeat_interleave(x, factor, dim=2), factor, dim=3)[:, :, :721, :1440].contiguous()
    out["grid_latitude"] = torch.linspace(90, -90, 721)
    out["grid_longitude"] = torch.arange(1440, dtype=torch.float32) * 0.25
    return out


def step(model, batch, device):
    x = batch["background_normalized"].to(device)
    y = batch["reference_normalized"].to(device)
    obs = {k: batch[k].to(device) for k in OBSERVATION_KEYS}
    model.zero_grad(set_to_none=True)
    loss = torch.mean((model(x, obs)["analysis"] - y) ** 2)
    loss.backward()
    return float(loss)


def measure(model, batch, device, label, log, repeat=3):
    try:
        torch.cuda.reset_peak_memory_stats(device)
        step(model, batch, device)                      # warm-up (allocation, cudnn autotune)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(repeat):
            step(model, batch, device)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / repeat
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
        log(f"  {label:<34} {dt:8.3f} s/step   peak {peak:7.2f} GiB")
        return {"label": label, "s_per_step": dt, "peak_gib": peak, "ok": True}
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        log(f"  {label:<34} OOM")
        return {"label": label, "ok": False}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/res025_pilot")
    ap.add_argument("--batch-sizes", default="1,4,16")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    logf = open(out / "model_probe.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    cfg = load_config()
    cfg["time"]["lead_time_hours"] = 6
    mcfg = json.load(open(ROOT / "configs/da/single_cycle_v1.json"))["model"]
    ds = SingleCycleDADataset(cfg, split="minimal")
    sample = ds[0]
    model = CrossAttentionAnalysisModel(**mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model {mcfg} -> {n_params / 1e6:.2f}M params; sample {sample['valid_time']}, "
        f"{int((sample['obs_locations'][:, 0] == sample['obs_locations'][:, 0]).sum())} context obs, "
        f"background {tuple(sample['background'].shape)}; GPU {torch.cuda.get_device_name(device)}")
    results = {"model_config": mcfg, "params": n_params, "gpu": torch.cuda.get_device_name(device),
               "radius_km": mcfg["radius_km"], "max_neighbors": mcfg["max_neighbors"], "measurements": []}
    for b in [int(v) for v in args.batch_sizes.split(",")]:
        batch = single_cycle_collate([sample] * b)
        results["measurements"].append(measure(model, batch, device, f"1.5 deg 121x240   B={b}", log))
        batch025 = upsample_batch(batch)
        results["measurements"].append(measure(model, batch025, device, f"0.25 deg 721x1440 B={b}", log))
    # effective footprint of the station->grid attention: distance to the k-th nearest grid cell
    import numpy as np
    for name, d in (("1.5 deg", 1.5), ("0.25 deg", 0.25)):
        k = mcfg["max_neighbors"]
        offs = np.array([(i, j) for i in range(-6, 7) for j in range(-6, 7)], dtype=float)
        dist = np.hypot(offs[:, 0] * d * 111.0, offs[:, 1] * d * 111.0 * np.cos(np.deg2rad(45.0)))
        results.setdefault("attention_footprint_km", {})[name] = float(np.sort(dist)[k - 1])
    log(f"attention footprint (distance of the {mcfg['max_neighbors']}th nearest grid cell, 45N): {results['attention_footprint_km']}")
    (out / "model_probe.json").write_text(json.dumps(results, indent=1) + "\n")
    log(f"wrote {out / 'model_probe.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
