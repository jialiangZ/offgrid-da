#!/usr/bin/env python3
"""Unified locked evaluation for Step 8.5 (step8_5_scaling_da12) on 2022 daily 00Z (stride 4, offset 0).

Per-cycle sufficient statistics follow the Step 7 schema (``scripts/eval_independent_2022_da12.py``:
sse_n / t2m_sse / den / dist_sse / dist_den / st_sse / st_n) plus the Step 8 per-report held-out T2M
values (``h`` = bilinear H(x) at each held-out report) for every group, so one pass serves both
the grid (ERA5-reference) and the station-reference analyses with identical cycles and sample_ids.

Groups are discovered from completed runs; the file is resumed by sample_id and missing groups are
filled incrementally (new waves only compute the new arms).  The historical da_12 anchors
(da12_s42/s43 = best.pt, nc12_s42/s43) are always included and must reproduce the Step 7 numbers.

Usage:
  python scripts/eval_step8_5_scaling.py --gpu 2 [--limit N] [--scales tiny,small,base] [--d-stage]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import step8_5_scaling_lib as lib  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
EVAL_DIR = lib.OUT / "evaluation"
ARMS_ANCHOR = {"da": "da", "neural_correction": "nc"}


def discover_groups(scales, d_stage, include_last=True):
    """Return ordered list of (group_name, run_dir, which, arm, scale, seed, wide_dim)."""
    groups = [("background", None, None, None, None, None, None)]
    for seed in lib.SEEDS:
        for kind, arm in (("da", "da"), ("neural_correction", "nc")):
            d = lib.AIFS_EXP / f"seed{seed}" / kind / "formal"
            groups.append((f"{'da12' if arm == 'da' else 'nc12'}_s{seed}", d, "best", arm, "tiny", seed, None))
    for scale in scales:
        for arm in lib.MAIN_ARMS + (lib.CONTROL_ARMS if d_stage else ()):
            for seed in lib.SEEDS:
                d = lib.run_dir(scale, arm, seed)
                if not (d / "result.json").exists() or not (d / "best.pt").exists():
                    continue
                cfg = json.loads((d / "config.json").read_text())
                tag = {"da": "da", "nc": "nc", "nc_wide": "ncwide", "da_metadata": "dameta"}[arm]
                groups.append((f"{scale}_{tag}_s{seed}", d, "best", arm, scale, seed, cfg.get("nc_wide_dim")))
                if include_last and (d / "last.pt").exists():
                    groups.append((f"{scale}_{tag}_s{seed}_last", d, "last", arm, scale, seed, cfg.get("nc_wide_dim")))
    return groups


def load_group_model(run_dir, which, arm, scale, seed, wide_dim, device):
    cfg = json.loads((run_dir / "config.json").read_text())
    if "arm" not in cfg:  # historical da_12 layout: derive from the checkpoint signature and config
        ck = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=False)
        kind = ck["signature"]["kind"]; arm = ARMS_ANCHOR[kind]
        m = cfg["model"]
        if (m["dim"], m["depth"]) != (lib.SCALES["tiny"]["dim"], lib.SCALES["tiny"]["depth"]):
            raise ValueError("historical anchor is not the tiny architecture")
        qc = m.get("query_chunk", 256); seed = cfg["seed"]
    else:
        ck = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=False)
        qc = cfg["model"]["query_chunk"]
        if ck["signature"]["kind"] != arm:
            raise ValueError("checkpoint arm mismatch")
    model = lib.make_model(arm, scale, seed, wide_dim=wide_dim, query_chunk=qc).to(device)
    model.load_state_dict(ck["model"], strict=True); model.eval()
    return model, arm, {"step": int(ck["step"]), "sha256": hashlib.sha256((run_dir / f"{which}.pt").read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--year", type=int, default=2022, choices=(2021, 2022))
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--scales", default="tiny,small,base")
    ap.add_argument("--d-stage", action="store_true", help="include NC-Wide / DA-Metadata groups of the selected scale")
    ap.add_argument("--no-last", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N selected cycles")
    a = ap.parse_args()
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    from scipy.spatial import cKDTree
    from offgrid_da.data.alignment import sample_background_at_obs
    from offgrid_da.data.multivar_dataset import multivar_collate
    from eval_independent_2022 import CH, BINS, R_EARTH, unit_xyz
    from eval_independent_2022_da12 import AIFSTestYearDataset
    from eval_heldout_station_da12 import heldout_t2m, nearest_input_km
    from offgrid_da.data.full_state_data import CHANNELS
    CH_T2M = CHANNELS.index("2m_temperature")

    groups = discover_groups([s for s in a.scales.split(",") if s], a.d_stage, include_last=not a.no_last)
    names = [g[0] for g in groups]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    per_cycle_path = EVAL_DIR / f"per_cycle_{a.year}_o{a.offset}.jsonl"
    records = {}
    if per_cycle_path.exists():
        for line in per_cycle_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); records[r["sample_id"]] = r
    models, manifest = {}, {}
    for name, d, which, arm, scale, seed, wide in groups:
        if d is None:
            continue
        models[name], arm, info = load_group_model(d, which, arm, scale, seed, wide, device)
        manifest[name] = {"run_dir": str(d), "checkpoint": which, "arm": arm, "scale": scale, "seed": seed, "nc_wide_dim": wide, **info,
                          "config_sha256": hashlib.sha256((d / "config.json").read_bytes()).hexdigest()}
    ds = AIFSTestYearDataset(a.year)
    idxs = list(range(a.offset, len(ds), a.stride))
    if a.limit is not None:
        idxs = idxs[:a.limit]
    stats = lib.loss_statistics(); phys_std = np.array(stats["physical_std"])
    mean_t, std_t = ds.mean.to(device), ds.std.to(device)
    latg, long = np.linspace(90, -90, 121), np.arange(240) * 1.5
    cosw = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(long), 1).ravel()
    glat, glon = np.meshgrid(latg, long, indexing="ij"); grid_xyz = unit_xyz(glat.ravel(), glon.ravel())
    phys_std_dev = torch.tensor(phys_std, device=device).double()[None, None, :, None, None]
    nb, nch = len(BINS) - 1, len(CH.values())
    need = [(i, ds.rows[i]["file"]) for i in idxs if any(names_g not in records.get(ds.rows[i]["file"], {}).get("sse_n", {}) for names_g in names)]
    print(f"year {a.year}: {len(idxs)} selected cycles, {len(records)} recorded, {len(need)} need (re)compute; groups ({len(names)}): {names}", flush=True)
    t0 = time.time()
    stream = per_cycle_path.open("a")
    try:
        with torch.inference_mode():
            for k, (i, sid) in enumerate(need):
                sample = ds[i]
                if sample["sample_id"] != sid:
                    raise ValueError("sample_id mismatch")
                batch = multivar_collate([sample])
                if set(batch["context_station_ids"][0]) & set(batch["heldout_station_ids"][0]):
                    raise ValueError("Held-out stations entered model inputs")
                x = batch["background_normalized"].to(device); y = batch["reference_normalized"].to(device)
                obs = {kk: batch[kk].to(device) for kk in lib.OBSERVATION_KEYS}
                rec = records.get(sid) or {"valid_utc": sample["valid_time"].isoformat(), "sample_id": sid, "year": a.year}
                have = set(rec.get("sse_n", {}))
                todo = [g for g in names if g not in have]
                if not todo:
                    continue
                latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
                den = float(latw.sum()) * x.shape[-1]
                # geometry (group independent): recomputed whenever any group is missing (cheap)
                locs = batch["obs_locations"][0].numpy().astype(np.float64)
                valid_mask = batch["observation_mask"][0].numpy().astype(bool)
                tree = cKDTree(unit_xyz(locs[valid_mask, 0], locs[valid_mask, 1]))
                chord, _ = tree.query(grid_xyz, k=1)
                dist_km = 2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1)).reshape(glat.shape)
                bidx = np.digitize(dist_km.ravel(), BINS) - 1
                h = heldout_t2m(batch)
                role_locs = [batch["obs_locations"][0].numpy().astype(np.float64), batch["heldout_obs_locations"][0].numpy().astype(np.float64)]
                if "dist_den" not in rec:
                    rec.update(den=den, t2m_w=den, n_obs_valid=int(valid_mask.sum()), qc_report=sample.get("qc_report"))
                    dist_den = np.zeros((nb, nch))
                    for ci in range(nch):
                        for b in range(nb):
                            dist_den[b, ci] = float(cosw[bidx == b].sum())
                    rec["dist_den"] = dist_den.tolist()
                    rec["st_n"] = [int(len(r)) for r in role_locs]
                    phys = (y * std_t + mean_t)[0, CH_T2M].cpu().numpy().astype(np.float64)
                    rec["heldout_t2m"] = {"station": list(h["station"]), "lat": h["lat"].tolist(), "lon": h["lon"].tolist(), "elev_m": h["elev"].tolist(),
                                          "toff_min": h["toff"].tolist(), "t_obs": h["t_obs"].tolist(), "quality": h["quality"].tolist(),
                                          "dist_any_km": nearest_input_km(batch, h["lat"], h["lon"]).tolist(),
                                          "dist_t2m_km": nearest_input_km(batch, h["lat"], h["lon"], True).tolist(),
                                          "h": {"era5": sample_background_at_obs(phys, latg, long, h["lat"], h["lon"]).tolist()}}
                hlat, hlon = np.array(h["lat"]), np.array(h["lon"])
                for g in todo:
                    if g == "background":
                        f = x
                    else:
                        arm = manifest[g]["arm"]
                        f = models[g](x, lib.prepare_batch_obs(arm, obs))["analysis"]
                    if not torch.isfinite(f).all():
                        raise ValueError(f"Nonfinite prediction {g} at {sample['valid_time']}")
                    err_n = (f.double() - y.double())
                    sse_n = (err_n.square() * latw[None, None, :, None]).sum((0, 2, 3)).cpu().numpy()
                    err = (err_n * phys_std_dev[:, 0])[0].cpu().numpy().astype(np.float64)  # (82, 121, 240) physical
                    dist_sse = np.zeros((nb, nch))
                    for ci, ch in enumerate(CH.values()):
                        e2 = err[ch].ravel() ** 2
                        for b in range(nb):
                            m = bidx == b
                            if m.any():
                                dist_sse[b, ci] = (e2[m] * cosw[m]).sum()
                    st_sse = np.zeros((2, nch))
                    for r_id, loc_r in enumerate(role_locs):
                        if len(loc_r) == 0:
                            continue
                        for ci, ch in enumerate(CH.values()):
                            d_ = sample_background_at_obs(err[ch], latg, long, loc_r[:, 0], loc_r[:, 1])
                            st_sse[r_id, ci] = (d_[np.isfinite(d_)] ** 2).sum()
                    rec.setdefault("sse_n", {})[g] = sse_n.tolist()
                    rec.setdefault("t2m_sse", {})[g] = float(sse_n[CH_T2M] * phys_std[CH_T2M] ** 2)
                    rec.setdefault("dist_sse", {})[g] = dist_sse.tolist()
                    rec.setdefault("st_sse", {})[g] = st_sse.tolist()
                    phys_g = (f * std_t + mean_t)[0, CH_T2M].cpu().numpy().astype(np.float64)
                    rec["heldout_t2m"]["h"][g] = sample_background_at_obs(phys_g, latg, long, hlat, hlon).tolist()
                records[sid] = rec
                stream.write(json.dumps(rec) + "\n"); stream.flush()
                if (k + 1) % 20 == 0 or k == len(need) - 1:
                    el = time.time() - t0
                    print(f"{k + 1}/{len(need)} cycles  {el:.0f}s  eta {el / (k + 1) * (len(need) - k - 1):.0f}s", flush=True)
    finally:
        stream.close()
    # compact: keep the latest record per sample_id, sorted by valid_utc, verify coverage
    per_cycle_path.write_text("".join(json.dumps(records[s]) + "\n" for s in sorted(records, key=lambda s: records[s]["valid_utc"])))
    expected = {ds.rows[i]["file"] for i in idxs}
    if set(records) != expected and a.limit is None:
        raise ValueError(f"per-cycle records do not match the selected cycles: missing {len(expected - set(records))}")
    lib.atomic_json(EVAL_DIR / f"eval_manifest_{a.year}_o{a.offset}.json",
                    {"groups": names, "models": manifest, "cycles": len(idxs), "stride": a.stride, "offset": a.offset, "year": a.year,
                     "protocol": "Step 7 per-cycle sufficient statistics + Step 8 per-report heldout T2M; same sample_ids for all groups",
                     "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS), "git_head": subprocess_head(), "generated": time.strftime("%Y-%m-%dT%H:%M:%S")})
    # anchor self-check against the recorded Step 7 summary (same machine regenerates to <=1e-4)
    step7 = json.loads((ROOT / "outputs/step7_nc_gain_da12/summary.json").read_text())
    if a.year == 2022 and a.limit is None:
        w = np.array([records[s]["den"] for s in sorted(records, key=lambda s: records[s]["valid_utc"])])
        chk = {}
        for g in ("da12_s42", "da12_s43", "nc12_s42", "nc12_s43", "background"):
            sse = np.array([records[s]["t2m_sse"][g] for s in sorted(records, key=lambda s: records[s]["valid_utc"])])
            rm = float(np.sqrt(sse.sum() / w.sum())); ref = step7["years"]["2022"]["rmse_t2m_K"][g]
            chk[g] = {"ours": rm, "step7": ref, "abs_diff": abs(rm - ref)}
        print("ANCHOR CHECK", json.dumps(chk, indent=1))
        worst = max(v["abs_diff"] for v in chk.values())
        lib.atomic_json(EVAL_DIR / "anchor_check_2022.json", {"groups": chk, "max_abs_diff": worst, "tolerance": 1e-4, "pass": worst < 1e-4})
        if worst >= 1e-4:
            raise SystemExit(f"anchor check failed: max abs diff {worst:.2e} >= 1e-4")
    print("EVAL DONE", per_cycle_path, flush=True)


def subprocess_head():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


if __name__ == "__main__":
    main()
