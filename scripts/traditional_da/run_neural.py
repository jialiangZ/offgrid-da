"""Neural-DA group runner (existing frozen checkpoints only; no retraining).

Groups: background, nc_s42/s43, da09_s42/s43, da11_s42/s43. Inputs exactly as
in the training/eval protocol: DA normalization stats (v2-regen, 82ch) and the
frozen multivar METAR tokens (5 variables including dewpoint, as the models were
trained). Each group scores through the shared evaluation module so that
denominators, strata and station definitions are identical to the traditional
methods.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.data.multivar_dataset import multivar_collate  # noqa: E402
from offgrid_da.traditional.cycledata import CycleData, context_fourvar, tuning_subset_2021  # noqa: E402
from offgrid_da.traditional import evaluation as ev  # noqa: E402
from step3_obs_content_diag import load_model, OBS_KEYS  # noqa: E402

CKPTS = {
    "nc_s42": ROOT / "outputs/single_da_09_full82_loss_balanced/seed42/neural_correction/formal/best.pt",
    "nc_s43": ROOT / "outputs/single_da_09_full82_loss_balanced/seed43/neural_correction/formal/best.pt",
    "da09_s42": ROOT / "outputs/single_da_09_full82_loss_balanced/seed42/da/formal/best.pt",
    "da09_s43": ROOT / "outputs/single_da_09_full82_loss_balanced/seed43/da/formal/best.pt",
    "da11_s42": ROOT / "outputs/single_da_11_multiscale/seed42/da/formal/best.pt",
    "da11_s43": ROOT / "outputs/single_da_11_multiscale/seed43/da/formal/best.pt",
}
NEURAL_GROUPS = tuple(CKPTS)


class NeuralWrapper:
    """Uniform interface for DA checkpoints and the NC convolutional branch."""

    def __init__(self, name, path, device):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if name.startswith("nc_"):
            from error_balanced_trainer import BackgroundCorrection
            from offgrid_da.models import CrossAttentionAnalysisModel
            cfg = {"dim": 128, "heads": 8, "depth": 4, "injection": "layered",
                   "radius_km": 1000.0, "max_neighbors": 80, "query_chunk": 256}
            model = BackgroundCorrection(CrossAttentionAnalysisModel(channels=82, **cfg))
            model.load_state_dict(ck["model"])
            model.to(device).eval()
            self.kind = "nc"
        else:
            model = load_model(path, device)
            self.kind = "da"
        self.model = model
        self.step = ck.get("step")

    def __call__(self, background_normalized, observed):
        if self.kind == "nc":
            return self.model(background_normalized, None)["analysis"]
        return self.model(background_normalized, observed)["analysis"]


def load_norm_stats():
    stats = json.loads((ROOT / "outputs/single_da_05_input82_ablation/normalization.json").read_text())
    mean = torch.tensor(stats["input_mean"], dtype=torch.float32)[:, None, None]
    std = torch.tensor(stats["input_std"], dtype=torch.float32)[:, None, None]
    return mean, std


def build_batch(cd, item, mean, std, mask_dewpoint=False):
    valid = cd.valid_time(item[1])
    bg = cd.background(item)
    ref = cd.reference(valid)
    bg_t = torch.from_numpy(bg)
    gn = (bg_t - mean) / std
    sample = cd.observation_sample(valid)
    sample.update(background=bg_t, reference=torch.from_numpy(ref),
                  background_normalized=gn, reference_normalized=(torch.from_numpy(ref) - mean) / std,
                  grid_state=gn, sample_id=item[1]["file"],
                  grid_latitude=torch.linspace(90, -90, 121),
                  grid_longitude=torch.arange(240) * 1.5)
    batch = multivar_collate([sample])
    if mask_dewpoint:
        var = batch["obs_variables"][0]
        keep = var != 3
        n = int(keep.sum())
        for key in list(batch):
            if key.startswith("obs_") and key != "observation_mask" and torch.is_tensor(batch[key]):
                batch[key] = batch[key][:, keep] if batch[key].ndim >= 2 else batch[key]
        batch["observation_mask"] = batch["observation_mask"][:, keep]
        for key in list(batch):
            if key.startswith("obs_") and torch.is_tensor(batch[key]) and batch[key].shape[1] == var.numel():
                batch[key] = batch[key][:, keep]
        batch["observation_mask"] = batch["observation_mask"][:, :n]
    return batch, valid, bg, ref


def run_group(names, year, cycles, out_dir, device, mask_dewpoint=False, log_every=40):
    torch.set_num_threads(4)
    cd = CycleData()
    mean, std = load_norm_stats()
    models = {n: NeuralWrapper(n, CKPTS[n], device) for n in names if n in CKPTS}
    groups = ["background"] + [n for n in names if n in CKPTS]
    if "background" not in groups:
        groups = ["background"] + groups
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    done = 0
    t0 = time.perf_counter()
    for item in cycles:
        valid = cd.valid_time(item[1])
        stamp = str(valid).replace(":", "").replace("-", "").replace(" ", "T")
        target = Path(out_dir) / "cycles" / f"{stamp}.npz"
        if target.exists():
            done += 1
            continue
        batch, valid, bg, ref = build_batch(cd, item, mean, std, mask_dewpoint)
        x = batch["background_normalized"].to(device)
        obs = {k: batch[k].to(device) for k in OBS_KEYS}
        preds_norm = {}
        with torch.inference_mode():
            for n, m in models.items():
                preds_norm[n] = m(x, obs)
        obs4 = context_fourvar(cd.observation_sample(valid))
        held = cd.observation_sample(valid)
        held4 = {"lat": held["heldout_obs_locations"].numpy()[:, 0],
                 "lon": held["heldout_obs_locations"].numpy()[:, 1]}
        physical = {"background": bg}
        for n in models:
            physical[n] = (preds_norm[n][0].cpu() * std + mean).numpy()
        den = ev.denominators_at(valid, obs4)
        records = ev.cycle_metrics(valid, physical, ref, den, obs4, held4)
        ev.save_cycle(out_dir, valid, records, den, obs4, held4)
        done += 1
        if done % log_every == 0:
            print(f"{done}/{len(cycles)} cycles {time.perf_counter()-t0:.0f}s", flush=True)
    print(f"DONE {done} cycles in {time.perf_counter()-t0:.0f}s -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="all")
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--cycles", default="all", choices=("all", "tuning"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mask-dewpoint", action="store_true")
    args = ap.parse_args()
    names = list(NEURAL_GROUPS) if args.groups == "all" else args.groups.split(",")
    cd = CycleData()
    if args.cycles == "tuning":
        wanted = set(tuning_subset_2021())
        cycles = [it for it in cd.rows(args.year) if cd.valid_time(it[1]) in wanted]
    else:
        cycles = cd.rows(args.year)
    print(f"{len(cycles)} cycles requested", flush=True)
    run_group(names, args.year, cycles, args.out, torch.device(args.device),
              mask_dewpoint=args.mask_dewpoint)


if __name__ == "__main__":
    main()
