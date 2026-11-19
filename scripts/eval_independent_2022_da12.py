#!/usr/bin/env python3
"""Independent-period confirmation for single_da_12 (AIFS-1.1 backgrounds).

Same-family sibling of eval_independent_2022.py (which froze the protocol and
whose 2021 anchors - background 0.4207 / da_09 s42 0.4122 - were reproduced to
4 decimals on 2026-11-18, outputs/step6_anchor_recheck_da12_line). Differences,
each forced by the matched-design requirement:

  - backgrounds: AIFS-single-1.1 (2022: experiments/aifs-background/data/
    bg_aifs_2022, 2021 anchor: the assembled experiment backgrounds), NOT the
    ArchesWeather full-state test backgrounds;
  - input normalization: the da_12 experiment-local normalization.json from
    prepare_full_state_input.py (the da_12 models were trained with it);
  - groups: da_12 s42/s43 formal best.pt + the AIFS background arm.

Everything else (stride/offset, metric conventions, loss statistics physical
units, distance bins, station stratification, obs token machinery and cache)
is inherited unchanged from the frozen script.

Outputs: outputs/step6_independent_2022_da12/{results_<year>_o<offset>.json}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from eval_independent_2022 import TestYearDataset, unit_xyz  # noqa: E402  (frozen protocol)
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.data.multivar_dataset import MultivarMetarDataset  # noqa: E402
from step3_obs_content_diag import load_model  # noqa: E402

EXP = ROOT / "outputs/single_da_12_aifs_background"
GROUPS = ["background", "da12_s42", "da12_s43"]
CKPTS = {
    "da12_s42": EXP / "seed42/da/formal/best.pt",
    "da12_s43": EXP / "seed43/da/formal/best.pt",
}
AIFS_MANIFEST = {
    2021: EXP / "backgrounds/manifest.json",
    2022: ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json",
}


class AIFSTestYearDataset(TestYearDataset):
    """TestYearDataset with the AIFS background source + da_12 normalization."""

    def __init__(self, year: int):
        self.year = year
        self.mm = MultivarMetarDataset(ROOT, "val", experiment=EXP)  # same obs machinery/cache namespace
        stats = json.loads((EXP / "normalization.json").read_text())
        self.mean = torch.tensor(stats["input_mean"], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(stats["input_std"], dtype=torch.float32)[:, None, None]
        manifest = json.loads(AIFS_MANIFEST[year].read_text())
        if manifest["channel_names"] != CHANNELS:
            raise ValueError("full-state channel order mismatch")
        self.background_dir = AIFS_MANIFEST[year].parent
        rows = [r for r in manifest["samples"] if r["valid_utc"].startswith(str(year))]
        self.rows = sorted(rows, key=lambda r: r["valid_utc"])
        self._nc: dict[int, object] = {}
        self.lat = torch.linspace(90, -90, 121)
        self.lon = torch.arange(240, dtype=torch.float64) * 1.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022, choices=(2021, 2022))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="outputs/step6_independent_2022_da12")
    ap.add_argument("--groups", default="all", help="'all' or comma list from " + ",".join(GROUPS))
    args = ap.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    group_names = GROUPS if args.groups == "all" else args.groups.split(",")
    models = {g: load_model(CKPTS[g], device) for g in group_names if g != "background"}

    ds = AIFSTestYearDataset(args.year)
    idxs = list(range(args.offset, len(ds), args.stride))
    print(f"year {args.year}: {len(ds)} cycles, stride {args.stride} offset {args.offset} -> {len(idxs)} evaluated", flush=True)

    # ---- evaluation core: verbatim from eval_independent_2022.py main() ----
    from scipy.spatial import cKDTree
    import pandas as pd
    from offgrid_da.data.alignment import sample_background_at_obs
    from offgrid_da.data.multivar_dataset import multivar_collate
    from step3_obs_content_diag import OBS_KEYS
    from error_balanced import metrics
    from eval_independent_2022 import CH, BINS, R_EARTH

    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    loss_w, phys_std = stats["loss_weights"], np.array(stats["physical_std"])
    n_groups = len(group_names)

    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5
    sse_global = np.zeros((n_groups, 82), dtype=np.float64)
    den_global = 0.0
    dist_sse = np.zeros((n_groups, len(BINS) - 1, len(CH)))
    dist_den = np.zeros((len(BINS) - 1, len(CH)))
    st_sse = np.zeros((n_groups, 2, len(CH)))
    st_n = np.zeros(2, dtype=np.int64)

    with torch.inference_mode():
        for n, i in enumerate(idxs):
            sample = ds[i]
            batch = multivar_collate([sample])
            x = batch["background_normalized"].to(device)
            y = batch["reference_normalized"].to(device)
            obs = {k: batch[k].to(device) for k in OBS_KEYS}
            preds = [x] + [models[g](x, obs)["analysis"] for g in group_names if g != "background"]
            preds = torch.stack(preds)
            err_n = (preds.double() - y.double())
            latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
            sse_global += (err_n.square() * latw[None, None, None, :, None]).sum((1, 3, 4)).cpu().numpy()
            den_global += float(latw.sum()) * x.shape[-1]
            err = err_n * torch.tensor(phys_std, device=device).double()[None, None, :, None, None]

            locs = batch["obs_locations"][0].numpy().astype(np.float64)
            locs = locs[batch["observation_mask"][0].numpy().astype(bool)]
            tree = cKDTree(unit_xyz(locs[:, 0], locs[:, 1]))
            glat, glon = np.meshgrid(latg, long, indexing="ij")
            chord, _ = tree.query(unit_xyz(glat.ravel(), glon.ravel()), k=1)
            dist_km = 2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1)).reshape(glat.shape)
            bidx = np.digitize(dist_km.ravel(), BINS) - 1
            cosw = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(long), 1).ravel()
            for ci, ch in enumerate(CH.values()):
                e = err[:, 0, ch].reshape(n_groups, -1).cpu().numpy()
                for b in range(len(BINS) - 1):
                    m = bidx == b
                    if m.any():
                        w = cosw[m]
                        dist_sse[:, b, ci] += (e[:, m] ** 2 * w).sum(1)
                        dist_den[b, ci] += w.sum()
            role_locs = [batch["obs_locations"][0].numpy().astype(np.float64),
                         batch["heldout_obs_locations"][0].numpy().astype(np.float64)]
            for r_id, loc_r in enumerate(role_locs):
                if len(loc_r) == 0:
                    continue
                rl, rn = loc_r[:, 0], loc_r[:, 1]
                st_n[r_id] += len(loc_r)
                for ci, ch in enumerate(CH.values()):
                    e = err[:, 0, ch].cpu().numpy()
                    for g in range(n_groups):
                        d = sample_background_at_obs(e[g], latg, long, rl, rn)
                        ok = np.isfinite(d)
                        st_sse[g, r_id, ci] += (d[ok] ** 2).sum()
            if (n + 1) % 40 == 0:
                print(f"{n + 1}/{len(idxs)} cycles", flush=True)

    rmse_global = np.sqrt(sse_global / den_global) * phys_std
    results = {"year": args.year, "cycles": len(idxs), "stride": args.stride, "offset": args.offset,
               "groups": group_names, "channels": list(CH), "bins_km": [list(BINS[:-1]) + ["inf"]],
               "global_surface_rmse": {g: {n: float(rmse_global[gi, c]) for n, c in CH.items()}
                                       for gi, g in enumerate(group_names)},
               "global_score": {g: float(metrics(sse_global[gi], den_global, loss_w, phys_std, CHANNELS)["score"])
                                for gi, g in enumerate(group_names)},
               "dist_rmse": {name: np.sqrt(dist_sse[:, :, k] / dist_den[None, :, k]).round(5).tolist()
                             for k, name in enumerate(CH)},
               "station_rmse": {name: {rname: np.sqrt(st_sse[:, r, k] / max(st_n[r], 1)).round(5).tolist()
                                       for r, rname in enumerate(("train", "heldout"))} for k, name in enumerate(CH)},
               "station_n": st_n.tolist()}
    # ---- end verbatim core ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results_{args.year}_o{args.offset}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["global_surface_rmse"], indent=1), flush=True)


if __name__ == "__main__":
    main()
