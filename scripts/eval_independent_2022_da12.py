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

2026-12-02 additions (observation-marginal cross-year check; see
docs/experiment_logs/2026-12-02_single_da_12_NC匹配与跨年观测增益_结果报告.md):

  - opt-in groups nc12_s42 / nc12_s43: the independently trained
    neural_correction (NC) arms, loaded exactly as trained
    (error_balanced_trainer.BackgroundCorrection wrapper around the DA
    architecture, strict state_dict). The legacy default group list
    (background, da12_s42, da12_s43) and the legacy results format are
    unchanged; NC groups are evaluated only when requested explicitly.
  - predictions are now built by group NAME. The old code always placed the
    background first, which silently mis-aligned any subset / re-ordering that
    did not start with 'background'.
  - --per-cycle DIR: append one JSON line per evaluated cycle holding the
    sufficient statistics of every accumulator (global cos-lat SSE per
    channel, T2M physical SSE / weight sum, distance-bin SSE / weights,
    station-role SSE / counts). The legacy aggregate is rebuilt from these
    lines, so (a) it is reproducible from the file, (b) paired per-date
    bootstrap is possible, and (c) an interrupted run resumes by sample_id
    without double counting.
  - --limit N (smoke tests only) and an overwrite guard (--overwrite) that
    protects historical results files.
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
from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.data.multivar_dataset import MultivarMetarDataset  # noqa: E402
from step3_obs_content_diag import load_model  # noqa: E402

EXP = ROOT / "outputs/single_da_12_aifs_background"
GROUPS = ["background", "da12_s42", "da12_s43"]  # legacy default (unchanged)
NC_GROUPS = ["nc12_s42", "nc12_s43"]  # opt-in since 2026-12-02
ALL_GROUPS = GROUPS + NC_GROUPS
CKPTS = {
    "da12_s42": EXP / "seed42/da/formal/best.pt",
    "da12_s43": EXP / "seed43/da/formal/best.pt",
    "nc12_s42": EXP / "seed42/neural_correction/formal/best.pt",
    "nc12_s43": EXP / "seed43/neural_correction/formal/best.pt",
}
AIFS_MANIFEST = {
    2021: EXP / "backgrounds/manifest.json",
    2022: ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json",
}
CH_T2M = CHANNELS.index("2m_temperature")


def load_nc_model(ckpt_path, device):
    """Load a neural_correction (NC) checkpoint exactly as it was trained.

    train_error_balanced.py builds NC as ``trainer.BackgroundCorrection(torch_model)``
    with ``torch_model = CrossAttentionAnalysisModel(channels=82, **cfg)`` taken from
    the arm's config.json. The NC state_dict holds only the convolutional branch
    (input / blocks / output); ``strict=True`` raises on any missing or unexpected
    key. A DA checkpoint (signature.kind == 'da') is rejected: a DA model fed with
    masked observations must never be passed off as the independently trained NC.
    """
    import error_balanced_trainer as trainer
    from offgrid_da.models import CrossAttentionAnalysisModel
    ckpt_path = Path(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kind = ck.get("signature", {}).get("kind")
    if kind != "neural_correction":
        raise ValueError(f"{ckpt_path}: signature.kind={kind!r}, expected 'neural_correction'")
    cfg_path = ckpt_path.parent / "config.json"
    if digest(cfg_path) != ck["signature"].get("config_sha256"):
        raise ValueError(f"{ckpt_path}: sibling config.json does not match the checkpoint signature")
    # architecture = the training-time config.json (defaults = the da_09/da_12 architecture
    # that step3_obs_content_diag.load_model hard-codes); strict loading below catches any mismatch
    cfg = {"dim": 128, "heads": 8, "depth": 4, "injection": "layered",
           "radius_km": 1000.0, "max_neighbors": 80, "query_chunk": 256}
    cfg.update({k: v for k, v in json.loads(cfg_path.read_text()).get("model", {}).items()
                if k in cfg and v is not None})
    cfg.setdefault("radius_schedule", None)
    cfg.setdefault("neighbors_schedule", None)
    template = CrossAttentionAnalysisModel(channels=82, **cfg)
    model = trainer.BackgroundCorrection(template)  # same wrapper as in training
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    return model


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


def load_records(path, group_names):
    """Read a per-cycle JSONL written by --per-cycle; every record must carry all requested groups."""
    records = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        missing = [g for g in group_names if g not in rec["sse_n"]]
        if missing:
            raise ValueError(f"{path}: record {rec['sample_id']} lacks groups {missing}; "
                             "resuming requires the same --groups as the interrupted run")
        records.append(rec)
    return records


def aggregate(records, group_names, n_channels=82):
    """Rebuild the accumulators of the frozen evaluation core from per-cycle sufficient statistics.

    Sequential float64 summation in valid_utc order - the same operation the
    original in-loop ``+=`` performed - so the legacy results are reproduced.
    """
    from eval_independent_2022 import CH, BINS
    nb, nch = len(BINS) - 1, len(CH)
    n_groups = len(group_names)
    sse_global = np.zeros((n_groups, n_channels), dtype=np.float64)
    den_global = 0.0
    dist_sse = np.zeros((n_groups, nb, nch))
    dist_den = np.zeros((nb, nch))
    st_sse = np.zeros((n_groups, 2, nch))
    st_n = np.zeros(2, dtype=np.int64)
    for rec in sorted(records, key=lambda r: r["valid_utc"]):
        sse_global += np.stack([rec["sse_n"][g] for g in group_names])
        den_global += rec["den"]
        dist_sse += np.stack([rec["dist_sse"][g] for g in group_names])
        dist_den += np.asarray(rec["dist_den"])
        st_sse += np.stack([rec["st_sse"][g] for g in group_names])
        st_n += np.asarray(rec["st_n"])
    return sse_global, den_global, dist_sse, dist_den, st_sse, st_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022, choices=(2021, 2022))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="outputs/step6_independent_2022_da12")
    ap.add_argument("--groups", default="all",
                    help="'all' = legacy default groups (background,da12_s42,da12_s43), or a comma list from "
                         + ",".join(ALL_GROUPS))
    ap.add_argument("--per-cycle", default=None, metavar="DIR",
                    help="append per-cycle sufficient statistics to DIR/per_cycle_<year>_o<offset>.jsonl; "
                         "an interrupted run resumes by sample_id and the aggregate is rebuilt from the file")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke tests only: evaluate just the first N selected cycles")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting an existing results JSON")
    args = ap.parse_args()
    requested = GROUPS if args.groups == "all" else args.groups.split(",")
    unknown = [g for g in requested if g not in ALL_GROUPS]
    if unknown:
        ap.error(f"unknown groups {unknown}; choose from {ALL_GROUPS}")
    if len(set(requested)) != len(requested):
        ap.error("duplicate groups")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / f"results_{args.year}_o{args.offset}.json"
    if results_path.exists() and not args.overwrite:
        raise SystemExit(f"{results_path} exists; pass --overwrite or choose another --out "
                         "(historical results are protected)")

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    group_names = requested
    models = {}
    for g in group_names:
        if g != "background":
            models[g] = load_nc_model(CKPTS[g], device) if g in NC_GROUPS else load_model(CKPTS[g], device)

    # ---- per-cycle sufficient statistics / resume ----
    per_cycle_path = None
    records, done = [], set()
    if args.per_cycle:
        pc_dir = Path(args.per_cycle)
        pc_dir.mkdir(parents=True, exist_ok=True)
        per_cycle_path = pc_dir / f"per_cycle_{args.year}_o{args.offset}.jsonl"
        if per_cycle_path.exists():
            records = load_records(per_cycle_path, group_names)
            done = {r["sample_id"] for r in records}
            print(f"resume: {len(done)} cycles already present in {per_cycle_path}", flush=True)

    ds = AIFSTestYearDataset(args.year)
    idxs = list(range(args.offset, len(ds), args.stride))
    if args.limit is not None:
        idxs = idxs[:args.limit]
    print(f"year {args.year}: {len(ds)} cycles, stride {args.stride} offset {args.offset} -> {len(idxs)} selected "
          f"({len(done)} already done), groups {group_names}", flush=True)

    # ---- evaluation core: verbatim from eval_independent_2022.py main() ----
    from scipy.spatial import cKDTree
    from offgrid_da.data.alignment import sample_background_at_obs
    from offgrid_da.data.multivar_dataset import multivar_collate
    from step3_obs_content_diag import OBS_KEYS
    from error_balanced import metrics
    from eval_independent_2022 import CH, BINS, R_EARTH

    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    loss_w, phys_std = stats["loss_weights"], np.array(stats["physical_std"])
    n_groups = len(group_names)
    nb, nch = len(BINS) - 1, len(CH)

    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5
    cosw = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(long), 1).ravel()
    glat, glon = np.meshgrid(latg, long, indexing="ij")
    grid_xyz = unit_xyz(glat.ravel(), glon.ravel())
    phys_std_dev = torch.tensor(phys_std, device=device).double()[None, None, :, None, None]

    stream = open(per_cycle_path, "a") if per_cycle_path else None
    try:
        with torch.inference_mode():
            for n, i in enumerate(idxs):
                sample = ds[i]
                if sample["sample_id"] in done:
                    continue
                batch = multivar_collate([sample])
                x = batch["background_normalized"].to(device)
                y = batch["reference_normalized"].to(device)
                obs = {k: batch[k].to(device) for k in OBS_KEYS}
                # by group NAME: 'background' is the identity arm wherever it sits in the list
                preds = torch.stack([x if g == "background" else models[g](x, obs)["analysis"] for g in group_names])
                if not torch.isfinite(preds).all():
                    raise ValueError(f"Nonfinite prediction at {sample['valid_time']}")
                err_n = (preds.double() - y.double())
                latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
                c_sse = (err_n.square() * latw[None, None, None, :, None]).sum((1, 3, 4)).cpu().numpy()  # (G, 82) normalized
                c_den = float(latw.sum()) * x.shape[-1]
                err = err_n * phys_std_dev  # physical units

                # distance to the nearest VALID INPUT observation token of this cycle
                locs = batch["obs_locations"][0].numpy().astype(np.float64)
                valid_mask = batch["observation_mask"][0].numpy().astype(bool)
                locs = locs[valid_mask]
                tree = cKDTree(unit_xyz(locs[:, 0], locs[:, 1]))
                chord, _ = tree.query(grid_xyz, k=1)
                dist_km = 2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1)).reshape(glat.shape)
                bidx = np.digitize(dist_km.ravel(), BINS) - 1
                c_dist_sse = np.zeros((n_groups, nb, nch))
                c_dist_den = np.zeros((nb, nch))
                for ci, ch in enumerate(CH.values()):
                    e = err[:, 0, ch].reshape(n_groups, -1).cpu().numpy()
                    for b in range(nb):
                        m = bidx == b
                        if m.any():
                            w = cosw[m]
                            c_dist_sse[:, b, ci] = (e[:, m] ** 2 * w).sum(1)
                            c_dist_den[b, ci] = w.sum()
                c_st_sse = np.zeros((n_groups, 2, nch))
                c_st_n = np.zeros(2, dtype=np.int64)
                role_locs = [batch["obs_locations"][0].numpy().astype(np.float64),
                             batch["heldout_obs_locations"][0].numpy().astype(np.float64)]
                for r_id, loc_r in enumerate(role_locs):
                    if len(loc_r) == 0:
                        continue
                    rl, rn = loc_r[:, 0], loc_r[:, 1]
                    c_st_n[r_id] = len(loc_r)
                    for ci, ch in enumerate(CH.values()):
                        e = err[:, 0, ch].cpu().numpy()
                        for g in range(n_groups):
                            d = sample_background_at_obs(e[g], latg, long, rl, rn)
                            ok = np.isfinite(d)
                            c_st_sse[g, r_id, ci] += (d[ok] ** 2).sum()
                rec = {"valid_utc": sample["valid_time"].isoformat(), "sample_id": sample["sample_id"],
                       "year": args.year, "n_obs_valid": int(valid_mask.sum()),
                       "den": c_den, "t2m_w": c_den,
                       "sse_n": {g: c_sse[gi].tolist() for gi, g in enumerate(group_names)},
                       "t2m_sse": {g: float(c_sse[gi, CH_T2M] * phys_std[CH_T2M] ** 2) for gi, g in enumerate(group_names)},
                       "dist_sse": {g: c_dist_sse[gi].tolist() for gi, g in enumerate(group_names)},
                       "dist_den": c_dist_den.tolist(),
                       "st_sse": {g: c_st_sse[gi].tolist() for gi, g in enumerate(group_names)},
                       "st_n": c_st_n.tolist()}
                records.append(rec)
                if stream:
                    stream.write(json.dumps(rec) + "\n")
                    stream.flush()
                if (n + 1) % 40 == 0:
                    print(f"{n + 1}/{len(idxs)} cycles", flush=True)
    finally:
        if stream:
            stream.close()

    if per_cycle_path:  # the file is the source of truth once it exists
        records = load_records(per_cycle_path, group_names)
    expected_ids = {ds.rows[i]["file"] for i in idxs}
    got_ids = [r["sample_id"] for r in records]
    if len(got_ids) != len(set(got_ids)) or set(got_ids) != expected_ids:
        raise ValueError("per-cycle records do not match the selected cycles exactly")
    sse_global, den_global, dist_sse, dist_den, st_sse, st_n = aggregate(records, group_names)
    # ---- end verbatim core ----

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
    if args.limit is not None:
        results["limit"] = args.limit
    results_path.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["global_surface_rmse"], indent=1), flush=True)


if __name__ == "__main__":
    main()
