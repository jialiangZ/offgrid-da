#!/usr/bin/env python
"""Phase C0+ §1 compute cost of the neighbour configurations (plan @ c8f69b1): same card, same batch, same warm-up.

Training step = forward + balanced loss + backward + clip + AdamW; inference = forward only.  Two warm-up steps, then the median of
10 measured steps, on a dense and a sparse design cycle, with a freshly initialised model per configuration (seed 42).  Memory =
peak allocated during the measured steps.  Output ``c0plus/profile/profile.csv`` (+ .json with the config and the cache signature).
The plan's rule compares every candidate with its single-source K12 (A_K12 / D_K12) and the joint default (AD_K12_K12).

  CUDA_VISIBLE_DEVICES=2 python scripts/c0plus_profile.py --gpu 2          # in tmux; one card
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
import obs_time_lib as olib  # noqa: E402
from error_balanced import balanced_loss  # noqa: E402
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

# (name, arm modes, selection, max_tokens_aircraft, max_tokens_drifter)
CONFIGS = [("A_K12", {"aircraft": "full", "drifter": "off"}, "nearest", 12, 12), ("A_K24", {"aircraft": "full", "drifter": "off"}, "nearest", 24, 24),
           ("A_K48", {"aircraft": "full", "drifter": "off"}, "nearest", 48, 48), ("A_S12", {"aircraft": "full", "drifter": "off"}, "stratified", 12, 12),
           ("A_S24", {"aircraft": "full", "drifter": "off"}, "stratified", 24, 24), ("A_S48", {"aircraft": "full", "drifter": "off"}, "stratified", 48, 48),
           ("D_K12", {"aircraft": "off", "drifter": "full"}, "nearest", 12, 12), ("D_K24", {"aircraft": "off", "drifter": "full"}, "nearest", 12, 24), ("D_K48", {"aircraft": "off", "drifter": "full"}, "nearest", 12, 48),
           ("AD_K12_K12", {"aircraft": "full", "drifter": "full"}, "nearest", 12, 12), ("AD_K12_K24", {"aircraft": "full", "drifter": "full"}, "nearest", 12, 24),
           ("AD_S12_K12", {"aircraft": "full", "drifter": "full"}, "stratified", 12, 12), ("AD_S12_K24", {"aircraft": "full", "drifter": "full"}, "stratified", 12, 24),
           ("AD_S24_K24", {"aircraft": "full", "drifter": "full"}, "stratified", 24, 24), ("AD_K48_K24", {"aircraft": "full", "drifter": "full"}, "nearest", 48, 24), ("AD_K48_K12", {"aircraft": "full", "drifter": "full"}, "nearest", 48, 12)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=2); ap.add_argument("--warmup", type=int, default=2); ap.add_argument("--steps", type=int, default=10); ap.add_argument("--only", nargs="*", default=None); a = ap.parse_args()
    global CONFIGS
    if a.only:
        CONFIGS = [c for c in CONFIGS if c[0] in a.only or c[0] in ("A_K12", "D_K12", "AD_K12_K12")]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == str(a.gpu), "run with CUDA_VISIBLE_DEVICES pinned to one card"
    device = torch.device("cuda:0"); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}
    ds = hlib.SourceExpData(ROOT, "train"); idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    cycles = {"dense": pd.Timestamp("2020-01-05T00:00"), "sparse": pd.Timestamp("2020-01-25T12:00")}
    pos = {i: pd.Timestamp(ds.valid_time(i)) for i in idx["validation_2020_train_split"]}
    batches = {}
    for i, v in pos.items():
        for k, c in cycles.items():
            if v == c:
                batches[k] = hlib.collate([ds[i]])
    stats = olib.lib.loss_statistics(); rows = []
    for name, modes, sel, ka, kd in CONFIGS:
        for dens, batch in batches.items():
            cfg = hlib.build_config("ad_full", 42, max_tokens=ka, max_tokens_drifter=kd, selection=sel)
            model = hlib.make_model(cfg, 42).to(device); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            x, obs, hist, y, sources = hlib.pack(batch, device)
            step_t = []; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            for i in range(a.warmup + a.steps):
                model.train(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); t0 = time.perf_counter()
                loss = balanced_loss(hlib.forward(model, x, obs, hist, sources, modes), y, stats["loss_weights"]); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); torch.cuda.synchronize()
                if i >= a.warmup:
                    step_t.append(time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            model.eval(); inf_t = []
            with torch.inference_mode():
                for i in range(3):
                    torch.cuda.synchronize(); t0 = time.perf_counter(); hlib.forward(model, x, obs, hist, sources, modes); torch.cuda.synchronize(); inf_t.append(time.perf_counter() - t0)
            rows.append({"config": name, "density": dens, "modes": json.dumps(modes), "aircraft_selection": sel, "max_tokens_aircraft": ka, "max_tokens_drifter": kd,
                         "aircraft_tokens": int(sources["aircraft"]["mask"].sum()), "drifter_tokens": int(sources["drifter"]["mask"].sum()), "metar_tokens": int(obs["observation_mask"].sum()),
                         "step_ms_median": 1000 * float(np.median(step_t)), "step_ms_p95": 1000 * float(np.percentile(step_t, 95)), "peak_MiB": peak, "inference_s_median": float(np.median(inf_t)),
                         "parameters": int(sum(p.numel() for p in model.parameters()))})
            print(rows[-1], flush=True)
            del model, opt; torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    base = {d: df[(df.config == "AD_K12_K12") & (df.density == d)].iloc[0] for d in batches}
    a12 = {d: df[(df.config == "A_K12") & (df.density == d)].iloc[0] for d in batches}; d12 = {d: df[(df.config == "D_K12") & (df.density == d)].iloc[0] for d in batches}
    rel = []
    for _, r in df.iterrows():
        ref = a12[r.density] if r.config.startswith("A_") else (d12[r.density] if r.config.startswith("D_") else base[r.density])
        rel.append({"step_vs_single_source_K12": r.step_ms_median / ref.step_ms_median - 1, "memory_vs_single_source_K12": r.peak_MiB / ref.peak_MiB - 1, "step_vs_AD_K12_K12": r.step_ms_median / base[r.density].step_ms_median - 1})
    df = pd.concat([df, pd.DataFrame(rel)], axis=1); CP.PROFILE.mkdir(parents=True, exist_ok=True); df.to_csv(CP.PROFILE / "profile.csv", index=False)
    atomic_json(CP.PROFILE / "profile.json", {"generated": timestamp(), "git_head": git_head(), "device": torch.cuda.get_device_name(0), "gpu": a.gpu, "warmup": a.warmup, "measured_steps": a.steps,
                "cache_signatures": hlib.cache_signatures(), "cycles": {k: v.isoformat() for k, v in cycles.items()}, "configs": [c[0] for c in CONFIGS],
                "rule": "candidate replaces K12 only if step time <= +15% and peak memory <= +20% vs its single-source K12 (joint: vs AD_K12_K12); then the audit's information criteria decide"})
    pd.set_option("display.width", 250); print(df[["config", "density", "aircraft_tokens", "drifter_tokens", "step_ms_median", "peak_MiB", "step_vs_single_source_K12", "memory_vs_single_source_K12", "step_vs_AD_K12_K12"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
