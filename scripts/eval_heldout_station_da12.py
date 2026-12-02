#!/usr/bin/env python3
"""Step 8 (2026-12-02): heldout-station verification + dewpoint-masking ablation for da_12.

Question. Step 7 showed that, given the AIFS-single-1.1 background, the DA analysis beats the
no-observation NC by ~0.0023 K in global T2M RMSE against ERA5 at daily 00Z, with the gain
concentrated within 300 km of observations, and that at heldout-station *positions* the analysis
is ~0.016 K closer to ERA5. That station number interpolated the (analysis - ERA5) error field.
It did NOT ask whether the analysis is closer to the station's own measurement. Step 8 asks
exactly that, at stations that never enter the model (deterministic seed-42 / 20 % heldout split),
and adds the dewpoint ablation that the traditional-DA comparison flagged as decisive for da_11.

Arms (same AIFS background, same input observation tokens, same heldout reports, same H):
  background   H(x_b)
  nc12_s42/s43 H(NC(x_b))                      - independently trained, no observation input
  da12_s42/s43 H(DA(x_b, obs))                 - full five-variable METAR
  da12td_s42/s43 H(DA(x_b, obs w/o dewpoint))  - SAME DA weights, dewpoint tokens masked
  era5         H(ERA5)                          - reference, not an arm
H = bilinear sample_background_at_obs, the pipeline's grid -> station operator.

Per heldout T2M report r (station s, time t): e_g(r) = H(x_g)(s) - T_obs(r)  [K].
Pre-specified differences, positive = improvement:
  heldout observation gain = RMSE(NC_s) - RMSE(DA_s)        (primary; s = seed, then mean)
  dewpoint masking cost    = RMSE(DA_td_s) - RMSE(DA_s)      (secondary)
Stratification: distance from the heldout station to the nearest valid input token of the cycle.
Statistics: per-report pooled RMSE, per-station equal-weight RMSE, paired moving-block bootstrap
over dates (summarize_step8_heldout.py). The Step 7 ERA5 grid metrics are kept for every arm.

Per-cycle record (JSONL, resumable by sample_id, the unique key):
  valid_utc, sample_id, n_input_valid, n_td_masked, den, sse_n{arm: 82}, t2m_sse{arm},
  heldout_t2m: {station, lat, lon, elev_m, toff_min, t_obs, dist_any_km, dist_t2m_km,
                h{arm: H(x_arm)}, h_era5}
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

from eval_independent_2022 import CH, unit_xyz  # noqa: E402  (frozen protocol)
from eval_independent_2022_da12 import AIFSTestYearDataset, CKPTS, NC_GROUPS, load_nc_model  # noqa: E402
from offgrid_da.data.alignment import sample_background_at_obs  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS, digest  # noqa: E402
from offgrid_da.data.multivar_dataset import multivar_collate  # noqa: E402
from step3_obs_content_diag import OBS_KEYS, load_model  # noqa: E402

ARMS = ["background", "nc12_s42", "nc12_s43", "da12_s42", "da12_s43", "da12td_s42", "da12td_s43"]
TD_VAR = 3  # SPECS: 0 T2M, 1 U10, 2 V10, 3 2m dewpoint, 4 MSLP
T2M_VAR = 0
CH_T2M = CHANNELS.index("2m_temperature")


def mask_dewpoint(obs: dict) -> dict:
    """Return a copy of the observation batch with dewpoint tokens masked out of the attention.

    Equivalent to physically removing the tokens (traditional_da/run_neural.py convention): the
    encoder zeroes masked tokens and CrossAttentionAnalysisModel._local never selects an invalid
    token. Everything else (values, positions, variables, the other four variables) is untouched.
    """
    keep = obs["obs_variables"] != TD_VAR
    return {**obs, "observation_mask": obs["observation_mask"].bool() & keep}


def remove_dewpoint(obs: dict) -> dict:
    """Physical removal variant (reference for the smoke test's equivalence check)."""
    keep = (obs["obs_variables"][0] != TD_VAR)  # 1-D over the token axis
    return {k: v[:, keep] if v.ndim >= 2 and v.shape[1] == keep.numel() else v for k, v in obs.items()}


def heldout_t2m(batch):
    """Heldout T2M reports of the batch as numpy arrays (finite, unmasked only)."""
    var = batch["heldout_obs_variables"][0].numpy()
    m = batch["heldout_obs_mask"][0].numpy().astype(bool) & (var == T2M_VAR)
    loc = batch["heldout_obs_locations"][0].numpy().astype(np.float64)
    ok = m & np.isfinite(loc).all(1) & np.isfinite(batch["heldout_obs_values"][0].numpy())
    return {"idx": np.where(ok)[0], "lat": loc[ok, 0], "lon": loc[ok, 1], "elev": loc[ok, 2],
            "toff": batch["heldout_obs_time_offsets"][0].numpy().astype(np.float64)[ok],
            "t_obs": batch["heldout_obs_values"][0].numpy().astype(np.float64)[ok],
            "quality": batch["heldout_obs_quality"][0].numpy()[ok],
            "station": [batch["heldout_station_ids"][0][i] for i in np.where(ok)[0]]}


def nearest_input_km(batch, lat, lon, only_t2m=False):
    """Great-circle distance (km) from each (lat, lon) to the nearest valid input token."""
    from scipy.spatial import cKDTree
    var = batch["obs_variables"][0].numpy()
    valid = batch["observation_mask"][0].numpy().astype(bool)
    if only_t2m:
        valid = valid & (var == T2M_VAR)
    loc = batch["obs_locations"][0].numpy().astype(np.float64)[valid]
    if len(loc) == 0 or len(lat) == 0:
        return np.full(len(lat), np.inf)
    tree = cKDTree(unit_xyz(loc[:, 0], loc[:, 1]))
    chord, _ = tree.query(unit_xyz(lat, lon), k=1)
    return 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))


def load_records(path):
    records = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            missing = [a for a in ARMS if a not in rec["heldout_t2m"]["h"]]
            if missing:
                raise ValueError(f"{path}: record {rec['sample_id']} lacks arms {missing}")
            records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022, choices=(2021, 2022))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="outputs/step8_heldout_station_td_mask_da12")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / f"results_{args.year}_o{args.offset}.json"
    if results_path.exists() and not args.overwrite:
        raise SystemExit(f"{results_path} exists; pass --overwrite or choose another --out")

    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models = {}
    for seed in (42, 43):
        models[f"nc12_s{seed}"] = load_nc_model(CKPTS[f"nc12_s{seed}"], device)
        models[f"da12_s{seed}"] = load_model(CKPTS[f"da12_s{seed}"], device)
    ds = AIFSTestYearDataset(args.year)
    stats = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    phys_std = np.array(stats["physical_std"])
    mean_t, std_t = ds.mean.to(device), ds.std.to(device)  # the dataset's own normalization.json
    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5

    per_cycle_path = out / f"per_cycle_{args.year}_o{args.offset}.jsonl"
    records, done = [], set()
    if per_cycle_path.exists():
        records = load_records(per_cycle_path)
        done = {r["sample_id"] for r in records}
        print(f"resume: {len(done)} cycles already present", flush=True)
    idxs = list(range(args.offset, len(ds), args.stride))
    if args.limit is not None:
        idxs = idxs[:args.limit]
    print(f"year {args.year}: {len(ds)} cycles, stride {args.stride} offset {args.offset} -> {len(idxs)} selected "
          f"({len(done)} done), arms {ARMS}", flush=True)

    stream = open(per_cycle_path, "a")
    try:
        with torch.inference_mode():
            for n, i in enumerate(idxs):
                sample = ds[i]
                if sample["sample_id"] in done:
                    continue
                batch = multivar_collate([sample])
                if set(batch["context_station_ids"][0]) & set(batch["heldout_station_ids"][0]):
                    raise ValueError("Held-out stations entered model inputs")
                x = batch["background_normalized"].to(device)
                y = batch["reference_normalized"].to(device)
                obs = {k: batch[k].to(device) for k in OBS_KEYS}
                obs_td = mask_dewpoint(obs)
                n_td = int((obs["observation_mask"].sum() - obs_td["observation_mask"].sum()))
                fields = {"background": x}
                for seed in (42, 43):
                    fields[f"nc12_s{seed}"] = models[f"nc12_s{seed}"](x)["analysis"]
                    fields[f"da12_s{seed}"] = models[f"da12_s{seed}"](x, obs)["analysis"]
                    fields[f"da12td_s{seed}"] = models[f"da12_s{seed}"](x, obs_td)["analysis"]
                if not all(torch.isfinite(f).all() for f in fields.values()):
                    raise ValueError(f"Nonfinite analysis at {sample['valid_time']}")
                # ---- ERA5 grid metrics (Step 7 conventions) ----
                latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
                sse_n = {g: ((f.double() - y.double()).square() * latw[None, None, :, None]).sum((2, 3)).cpu().numpy()[0]
                         for g, f in fields.items()}
                den = float(latw.sum()) * x.shape[-1]
                # ---- heldout T2M reports: H(x_g) - T_obs ----
                h = heldout_t2m(batch)
                phys = {g: (f * std_t + mean_t)[0, CH_T2M].cpu().numpy().astype(np.float64) for g, f in fields.items()}
                phys["era5"] = (y * std_t + mean_t)[0, CH_T2M].cpu().numpy().astype(np.float64)
                hvals = {g: sample_background_at_obs(phys[g], latg, long, h["lat"], h["lon"]) for g in phys}
                ok = np.all([np.isfinite(v) for v in hvals.values()], axis=0)
                rec = {"valid_utc": sample["valid_time"].isoformat(), "sample_id": sample["sample_id"], "year": args.year,
                       "n_input_valid": int(obs["observation_mask"].sum()), "n_td_masked": n_td, "den": den,
                       "sse_n": {g: sse_n[g].tolist() for g in ARMS},
                       "t2m_sse": {g: float(sse_n[g][CH_T2M] * phys_std[CH_T2M] ** 2) for g in ARMS},
                       "qc_report": sample.get("qc_report"),
                       "heldout_t2m": {"station": [s for s, o in zip(h["station"], ok) if o],
                                       "lat": h["lat"][ok].tolist(), "lon": h["lon"][ok].tolist(),
                                       "elev_m": h["elev"][ok].tolist(), "toff_min": h["toff"][ok].tolist(),
                                       "t_obs": h["t_obs"][ok].tolist(), "quality": h["quality"][ok].tolist(),
                                       "dist_any_km": nearest_input_km(batch, h["lat"][ok], h["lon"][ok]).tolist(),
                                       "dist_t2m_km": nearest_input_km(batch, h["lat"][ok], h["lon"][ok], True).tolist(),
                                       "h": {g: hvals[g][ok].tolist() for g in list(ARMS) + ["era5"]}}}
                stream.write(json.dumps(rec) + "\n")
                stream.flush()
                if (n + 1) % 40 == 0:
                    print(f"{n + 1}/{len(idxs)} cycles", flush=True)
    finally:
        stream.close()

    records = load_records(per_cycle_path)
    expected = {ds.rows[i]["file"] for i in idxs}
    if {r["sample_id"] for r in records} != expected or len(records) != len(expected):
        raise ValueError("per-cycle records do not match the selected cycles exactly")
    # legacy-format grid results for the arms (ERA5 reference)
    from error_balanced import metrics
    records.sort(key=lambda r: r["valid_utc"])
    sse_global = np.zeros((len(ARMS), 82))
    den_global = 0.0
    for r in records:
        sse_global += np.stack([r["sse_n"][g] for g in ARMS])
        den_global += r["den"]
    rmse_global = np.sqrt(sse_global / den_global) * phys_std
    results = {"year": args.year, "cycles": len(records), "stride": args.stride, "offset": args.offset, "arms": ARMS,
               "reference": "ERA5 1.5deg (grid); see per_cycle JSONL for the heldout-METAR reference",
               "global_surface_rmse": {g: {nm: float(rmse_global[gi, c]) for nm, c in CH.items()} for gi, g in enumerate(ARMS)},
               "global_score": {g: float(metrics(sse_global[gi], den_global, stats["loss_weights"], phys_std, CHANNELS)["score"])
                                for gi, g in enumerate(ARMS)},
               "n_heldout_t2m_reports": int(sum(len(r["heldout_t2m"]["t_obs"]) for r in records))}
    if args.limit is not None:
        results["limit"] = args.limit
    results_path.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({g: results["global_surface_rmse"][g]["t2m"] for g in ARMS}, indent=1), flush=True)


if __name__ == "__main__":
    main()
