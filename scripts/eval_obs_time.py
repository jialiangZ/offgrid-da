#!/usr/bin/env python3
"""Unified per-cycle evaluation for obs_time_pilot Phase D-METAR.

Groups (discovered from what exists): background; NC10/DA10 (da_12 s42/s43 best.pt); NC30/DA30 (Step 8.5 Tiny s42/s43
best.pt); M1/L6/H6 (obs_time s42/s43 best.pt).  Every group is evaluated on the SAME cycles with the SAME sufficient
statistics: cos-lat SSE per channel (normalised), physical wind-vector SSE (u10+v10), distance-to-nearest-token
strata (0/100/300/1000/inf km), observation-density strata (tokens within 1000 km: 0/20/80/200/inf) for the P0/P1
channels, station-role SSE, and Step 8 per-report held-out T2M (bilinear H(x) at each held-out report, alias flag).

Historical arms (NC10/DA10/NC30/DA30) consume the production token cache (1-h window, aliases included, no history);
M1/L6/H6 consume the obs_time cache (alias-excluded; arm-specific history visibility via obs_time_lib.ExpData.arm).
Usage:  python scripts/eval_obs_time.py --gpu 3 --year 2021 [--stride 1] [--limit N]
Output: outputs/obs_time_pilot/evaluation/per_cycle_<year>_o<offset>.jsonl (resumable by sample_id; incremental groups)
"""
from __future__ import annotations

import argparse
import hashlib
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
import obs_time_lib as olib  # noqa: E402
import step8_5_scaling_lib as lib  # noqa: E402

EVAL_DIR = olib.OUT / "evaluation"
DIST_BINS = (0., 100., 300., 1000., np.inf)
DENS_BINS = (0., 20., 80., 200., np.inf)
P1_CHANNELS = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure",
               "u_component_of_wind@850hPa", "v_component_of_wind@850hPa", "u_component_of_wind@500hPa", "v_component_of_wind@500hPa", "u_component_of_wind@250hPa", "v_component_of_wind@250hPa",
               "temperature@850hPa", "temperature@500hPa", "geopotential@500hPa"]
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
P1_IDX = [CHANNELS.index(c) for c in P1_CHANNELS]
IU, IV, IT = CHANNELS.index("10m_u_component_of_wind"), CHANNELS.index("10m_v_component_of_wind"), CHANNELS.index("2m_temperature")


def discover_groups():
    groups = [("background", None, None, None, None, None, None)]
    for seed in (42, 43):
        for name, d, arm in ((f"nc10_s{seed}", lib.AIFS_EXP / f"seed{seed}/neural_correction/formal", "nc"), (f"da10_s{seed}", lib.AIFS_EXP / f"seed{seed}/da/formal", "da")):
            groups.append((name, d, "best", arm, "tiny", seed, None))
        for name, arm in ((f"nc30_s{seed}", "nc"), (f"da30_s{seed}", "da")):
            d = lib.run_dir("tiny", arm, seed)
            if (d / "result.json").exists() and (d / "best.pt").exists():
                groups.append((name, d, "best", arm, "tiny", seed, None))
        for arm in olib.ARMS:
            d = olib.run_dir(arm, seed)
            if (d / "result.json").exists() and (d / "best.pt").exists():
                groups.append((f"{arm}_s{seed}", d, "best", arm, "tiny", seed, "obs_time"))
                if arm == "h6" and DIAGNOSTICS:
                    for v in DIAGNOSTICS:            # inference-time dependency diagnostics of the same H6 checkpoint
                        groups.append((f"h6{v}_s{seed}", d, "best", "h6", "tiny", seed, f"obs_time_diag:{v}"))
    return groups


DIAGNOSTICS = ("latest", "shuffle", "nowind", "notemp")   # H6-Latest / H6-Shuffle / H6-NoWindHistory / H6-NoTempHistory
DIAG_WIND_VARS = (1, 2); DIAG_TEMP_VARS = (0, 3)


def apply_diagnostic(hist, variant, generator):
    """Return (history copy, affected fraction of tokens). Slots and neighbours are untouched; only visibility/values change."""
    h = {k: v.clone() for k, v in hist.items()}
    m = h["mask"]; n = m.shape[0]
    latest = m.float().argmax(-1); is_latest = torch.nn.functional.one_hot(latest, m.shape[-1]).bool() & m
    if variant == "latest":
        affected = float(((m & ~is_latest).any(-1)).float().sum() / max(1, int(m.any(-1).sum())))
        h["mask"] = is_latest
    elif variant == "shuffle":
        vals = h["values"]; affected_tokens = 0
        for i in range(n):
            idx = torch.nonzero(m[i]).flatten()
            if len(idx) >= 2:
                perm = idx[torch.randperm(len(idx), generator=generator)]
                vals[i, idx] = h["values"][i, perm]; affected_tokens += 1
        affected = affected_tokens / max(1, int(m.any(-1).sum()))
    elif variant == "nowind":
        drop = torch.isin(h["variables"], torch.tensor(DIAG_WIND_VARS, device=h["variables"].device))
        affected = float(((m & ~is_latest) & drop[:, None]).any(-1).float().sum() / max(1, int(m.any(-1).sum())))
        h["mask"] = torch.where(drop[:, None], is_latest, m)
    elif variant == "notemp":
        drop = torch.isin(h["variables"], torch.tensor(DIAG_TEMP_VARS, device=h["variables"].device))
        affected = float(((m & ~is_latest) & drop[:, None]).any(-1).float().sum() / max(1, int(m.any(-1).sum())))
        h["mask"] = torch.where(drop[:, None], is_latest, m)
    else:
        raise ValueError(variant)
    return h, affected


def load_model(name, d, which, arm, scale, seed, wide, device):
    if name in ("background",):
        return None, arm
    cfg_path = d / "config.json"
    if not cfg_path.exists() and arm in olib.ARMS:                      # obs_time runs keep the config centrally
        cfg_path = olib.OUT / "configs" / f"{arm}_s{seed}.json"
        if cfg_path.exists():
            (d / "config.json").write_text(cfg_path.read_text())      # materialise for the generic loader
    if (d / "config.json").exists() and json.loads((d / "config.json").read_text()).get("arm") in olib.ARMS:
        ck = torch.load(d / f"{which}.pt", map_location="cpu", weights_only=False)
        if ck["signature"]["kind"] != arm:
            raise ValueError("checkpoint arm mismatch")
        qc = json.loads((d / "config.json").read_text())["model"]["query_chunk"]
        m = olib.make_model(arm, seed, query_chunk=qc).to(device)
        m.load_state_dict(ck["model"], strict=True); m.eval()
        return m, arm
    from eval_step8_5_scaling import load_group_model as lg
    m, a, info = lg(d, which, arm, scale, seed, wide, device)
    return m, a


class ObsTimeTestDataset:
    """Full-state test-year samples (AIFS backgrounds + ERA5 reference, as eval_independent_2022_da12.AIFSTestYearDataset)
    with TWO observation views: production tokens (historical arms) and the obs_time cache view for one arm."""

    def __init__(self, year: int, stride: int, offset: int):
        from eval_independent_2022_da12 import AIFSTestYearDataset
        self.base = AIFSTestYearDataset(year)
        idxs = list(range(offset, len(self.base), stride))
        self.idxs = idxs
        self.year = year
        self._cache = {}

    def __len__(self):
        return len(self.idxs)

    def cache_sample(self, valid):
        valid = pd.Timestamp(valid)
        p = olib.CACHE_DIR / (valid.strftime("%Y%m%dT%H") + ".pt")
        if not p.exists():
            raise FileNotFoundError(f"obs_time cache missing for {valid}")
        return torch.load(p, weights_only=False)

    def arm_view(self, valid, arm, n_max_hold=None):
        """(obs dict without batch dim, history dict, qc) for an obs_time arm from the cache."""
        s = self.cache_sample(valid)
        L6, H = s["L6"], s["H6"]
        idx = s["m1_index"] if arm == "m1" else torch.arange(len(L6["context_station_ids"]))
        obs = {k[4:]: L6[k][idx].clone() for k in L6 if k.startswith("obs_")}
        obs["values_normalized"] = obs.pop("values_normalized"); obs["mask"] = L6["observation_mask"][idx].clone()
        hist = {"values": H["history_values"][idx].clone(), "mask": H["history_mask"][idx].clone(), "age_hours": H["history_age_hours"][idx].clone(), "variables": H["history_variables"][idx].clone()}
        if arm == "m1":
            m = torch.zeros_like(hist["mask"]); m[:, 0] = hist["mask"][:, 0]; hist["mask"] = m
        elif arm == "l6":
            m = torch.zeros_like(hist["mask"]); latest = hist["mask"].float().argmax(-1); m[torch.arange(len(latest)), latest] = hist["mask"][torch.arange(len(latest)), latest]; hist["mask"] = m
        return obs, hist, s["funnel"]


def to_batch_obs(obs, device=None):
    """obs dict [N] -> batched OBSERVATION_KEYS tensors [1, N] (optionally moved to ``device``)."""
    mv = (lambda t: t[None]) if device is None else (lambda t: t[None].to(device))
    return {"obs_values_normalized": mv(obs["values_normalized"]), "obs_locations": mv(obs["locations"]), "obs_time_offsets": mv(obs["time_offsets"]),
            "obs_variables": mv(obs["variables"]), "obs_sources": mv(obs["sources"]), "obs_quality": mv(obs["quality"]), "observation_mask": mv(obs["mask"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=3); ap.add_argument("--year", type=int, default=2021, choices=(2021, 2022))
    ap.add_argument("--stride", type=int, default=None); ap.add_argument("--offset", type=int, default=0); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--groups", default=None, help="comma list to restrict (default: all discovered)")
    ap.add_argument("--diagnostics", action="store_true", help="also compute H6 inference diagnostics (latest/shuffle/nowind/notemp) for finished H6 checkpoints")
    a = ap.parse_args()
    stride = a.stride if a.stride is not None else (1 if a.year == 2021 else 4)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    from scipy.spatial import cKDTree
    from offgrid_da.data.alignment import sample_background_at_obs
    from eval_independent_2022 import unit_xyz
    from eval_heldout_station_da12 import heldout_t2m, nearest_input_km
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    per_cycle_path = EVAL_DIR / f"per_cycle_{a.year}_o{a.offset}.jsonl"
    global DIAGNOSTICS
    if not a.diagnostics:
        DIAGNOSTICS = ()
    groups = discover_groups()
    if a.groups:
        keep = set(a.groups.split(",")); groups = [g for g in groups if g[0] in keep]
    names = [g[0] for g in groups]
    models, manifest = {}, {}
    for name, d, which, arm, scale, seed, kind in groups:
        if d is None:
            continue
        if kind and kind.startswith("obs_time_diag:"):
            models[name] = None                                   # same checkpoint as h6_s<seed>; loaded below by reference
            manifest[name] = {"run_dir": str(d), "arm": "h6", "scale": scale, "seed": seed, "kind": kind, "checkpoint": which, "diagnostic": kind.split(":")[1],
                              "sha256": hashlib.sha256((d / f"{which}.pt").read_bytes()).hexdigest()}
            continue
        m, arm_ = load_model(name, d, which, arm, scale, seed, None, device)
        models[name] = m
        manifest[name] = {"run_dir": str(d), "arm": arm_, "scale": scale, "seed": seed, "kind": kind or "production_tokens", "checkpoint": which,
                          "sha256": hashlib.sha256((d / f"{which}.pt").read_bytes()).hexdigest()}
    for name, man in manifest.items():
        if man["kind"].startswith("obs_time_diag:"):
            models[name] = models[f"h6_s{man['seed']}"]
    ds = ObsTimeTestDataset(a.year, stride, a.offset)
    idxs = ds.idxs[:a.limit] if a.limit else ds.idxs
    stats = lib.loss_statistics(); phys_std = np.array(stats["physical_std"]); istd = olib.np.array(json.loads((lib.AIFS_EXP / "normalization.json").read_text())["input_std"])
    records = {}
    if per_cycle_path.exists():
        for line in per_cycle_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); records[r["sample_id"]] = r
    from offgrid_da.obs_time.aliases import load_exclusion
    alias_names = set(load_exclusion()[1]["exclude_from_input"]) | set(load_exclusion()[1]["heldout_twins"])
    latg, long_ = np.linspace(90, -90, 121), np.arange(240) * 1.5
    cosw = np.repeat(np.cos(np.deg2rad(latg))[:, None], len(long_), 1).ravel()
    gla, glo = np.meshgrid(latg, long_, indexing="ij"); grid_xyz = unit_xyz(gla.ravel(), glo.ravel())
    nd, nn = len(DIST_BINS) - 1, len(DENS_BINS) - 1
    need = [(i, ds.base.rows[i]["file"]) for i in idxs if any(g not in records.get(ds.base.rows[i]["file"], {}).get("sse_n", {}) for g in names)]
    print(f"year {a.year} stride {stride}: {len(idxs)} cycles, {len(records)} recorded, {len(need)} to compute; groups ({len(names)}): {names}", flush=True)
    t0 = time.time(); latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
    stream = per_cycle_path.open("a")
    try:
        with torch.inference_mode():
            for k, (i, sid) in enumerate(need):
                from offgrid_da.data.multivar_dataset import multivar_collate
                sample = multivar_collate([ds.base[i]])                       # batched like training/evaluation everywhere else
                x = sample["background_normalized"].to(device); y = sample["reference_normalized"].to(device)
                den = float(latw.sum()) * x.shape[-1]
                valid = pd.Timestamp(sample["valid_times"][0])
                prod = {kk: sample[kk].to(device) for kk in ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask")}
                views = {arm: ds.arm_view(valid, arm) for arm in olib.ARMS if any(n.startswith(arm + "_") for n in names) or (arm == "h6" and any(n.startswith("h6") and n not in ("h6_s42", "h6_s43") for n in names))}
                rec = records.get(sid) or {"valid_utc": valid.isoformat(), "sample_id": sid, "year": a.year}
                todo = [g for g in names if g not in rec.get("sse_n", {})]
                if not todo:
                    continue
                # geometry (recomputed every time a group is added; cheap)
                locs = sample["obs_locations"][0].numpy().astype(np.float64); vm = sample["observation_mask"][0].numpy().astype(bool)
                tree = cKDTree(unit_xyz(locs[vm, 0], locs[vm, 1])); chord, _ = tree.query(grid_xyz, k=1)
                dist_km = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1)).reshape(gla.shape)
                bidx = np.digitize(dist_km.ravel(), DIST_BINS) - 1
                rec.update(den=den, n_obs_valid_prod=int(vm.sum()), qc_report_prod=sample.get("qc_report"))
                if "dist_den" not in rec:
                    dist_den = np.zeros((nd, 82))
                    for ci in range(82):
                        for b in range(nd):
                            dist_den[b, ci] = float(cosw[bidx == b].sum())
                    rec["dist_den"] = dist_den.tolist(); rec["dist_bin_km"] = list(DIST_BINS)
                didx = None
                if "l6" in views:
                    ol = views["l6"][0]["locations"].numpy().astype(np.float64)
                    t2 = cKDTree(unit_xyz(ol[:, 0], ol[:, 1])); cnt = np.array(t2.query_ball_point(grid_xyz, r=2 * np.sin(1000.0 / (2 * 6371.0)), return_length=True))
                    didx = np.digitize(cnt, DENS_BINS) - 1
                    if "dens_den" not in rec:
                        dens_den = np.zeros((nn, len(P1_IDX)))
                        for j, ci in enumerate(P1_IDX):
                            for b in range(nn):
                                dens_den[b, j] = float(cosw[didx == b].sum())
                        rec["dens_den"] = dens_den.tolist(); rec["dens_bins"] = list(DENS_BINS); rec["n_obs_valid_L6"] = int(views["l6"][0]["mask"].sum())
                    if "l6" in views and "hist_len" not in rec:                      # FULL H6 history length per cycle (from the cache, not the L6-visible mask)
                        hm_full = ds.cache_sample(valid)["H6"]["history_mask"]
                        rec["hist_len"] = {"frac_ge2": float((hm_full.sum(-1) >= 2).float().mean()), "frac_ge4": float((hm_full.sum(-1) >= 4).float().mean()), "mean_slots": float(hm_full.sum(-1).float().mean())}
                h = heldout_t2m(sample); hlat, hlon = np.array(h["lat"]), np.array(h["lon"])
                if "heldout_t2m" not in rec:
                    norm = json.loads((lib.AIFS_EXP / "normalization.json").read_text()); mean_t = np.array(norm["input_mean"])
                    rec["heldout_t2m"] = {"station": list(h["station"]), "lat": h["lat"].tolist(), "lon": h["lon"].tolist(), "elev_m": h["elev"].tolist(), "toff_min": h["toff"].tolist(), "t_obs": h["t_obs"].tolist(),
                                          "quality": h["quality"].tolist(), "dist_any_km": nearest_input_km(sample, h["lat"], h["lon"]).tolist(), "dist_t2m_km": nearest_input_km(sample, h["lat"], h["lon"], True).tolist(),
                                          "alias": [s_ in alias_names for s_ in h["station"]],
                                          "h": {"era5": sample_background_at_obs((y[0, IT].cpu().numpy().astype(np.float64) * istd[IT] + mean_t[IT]), latg, long_, hlat, hlon).tolist()}}
                    rec["st_n"] = [int(vm.sum()), int(sample["heldout_obs_mask"][0].sum())]
                role_locs = [locs, sample["heldout_obs_locations"][0].numpy().astype(np.float64)]
                mean_t_dev = torch.tensor(json.loads((lib.AIFS_EXP / "normalization.json").read_text())["input_mean"], device=device)
                for g in todo:
                    if g == "background":
                        f = x
                    elif manifest[g]["kind"] == "obs_time":
                        o, hh, _ = views[g.rsplit("_", 1)[0]]
                        f = models[g](x, to_batch_obs(o, device), {kk: v[None].to(device) for kk, v in hh.items()})["analysis"]
                    elif manifest[g]["kind"].startswith("obs_time_diag:"):
                        o, hh, _ = views["h6"]
                        gen = torch.Generator(device="cpu").manual_seed(int(valid.strftime("%Y%m%d%H")) + 7919 * manifest[g]["seed"])
                        hd, affected = apply_diagnostic(hh, manifest[g]["diagnostic"], gen)
                        f = models[g](x, to_batch_obs(o, device), {kk: v[None].to(device) for kk, v in hd.items()})["analysis"]
                        rec.setdefault("diag_affected_fraction", {})[g] = affected
                    else:
                        f = models[g](x, lib.prepare_batch_obs(manifest[g]["arm"], prod))["analysis"]
                    if not torch.isfinite(f).all():
                        raise ValueError(f"Nonfinite prediction {g} at {valid}")
                    err_n = (f.double() - y.double())
                    sse_n = (err_n.square() * latw[None, None, :, None]).sum((0, 2, 3)).cpu().numpy()
                    err = (err_n * torch.tensor(phys_std, device=device).double()[None, :, None, None])[0].cpu().numpy().astype(np.float64)   # physical units [82,121,240]
                    rec.setdefault("sse_n", {})[g] = sse_n.tolist()
                    rec.setdefault("wind_sse", {})[g] = float(sse_n[IU] * istd[IU] ** 2 + sse_n[IV] * istd[IV] ** 2)
                    rec.setdefault("t2m_sse", {})[g] = float(sse_n[IT] * istd[IT] ** 2)
                    dist_sse = np.zeros((nd, 82))
                    for ci in range(82):
                        e2 = err[ci].ravel() ** 2
                        for b in range(nd):
                            m_ = bidx == b
                            if m_.any():
                                dist_sse[b, ci] = (e2[m_] * cosw[m_]).sum()
                    rec.setdefault("dist_sse", {})[g] = dist_sse.tolist()
                    dens_sse = np.zeros((nn, len(P1_IDX)))
                    if didx is not None:
                        for j, ci in enumerate(P1_IDX):
                            e2 = err[ci].ravel() ** 2
                            for b in range(nn):
                                m_ = didx == b
                                if m_.any():
                                    dens_sse[b, j] = (e2[m_] * cosw[m_]).sum()
                    rec.setdefault("dens_sse", {})[g] = dens_sse.tolist()
                    st_sse = np.zeros((2, 82))
                    for r_id, loc_r in enumerate(role_locs):
                        if len(loc_r) == 0:
                            continue
                        for ci in range(82):
                            d_ = sample_background_at_obs(err[ci], latg, long_, loc_r[:, 0], loc_r[:, 1])
                            st_sse[r_id, ci] = (d_[np.isfinite(d_)] ** 2).sum()
                    rec.setdefault("st_sse", {})[g] = st_sse.tolist()
                    phys_g = (f[0, IT] * torch.tensor(istd[IT], device=device) + mean_t_dev[IT]).cpu().numpy().astype(np.float64)
                    rec["heldout_t2m"].setdefault("h", {})[g] = sample_background_at_obs(phys_g, latg, long_, hlat, hlon).tolist()
                records[sid] = rec
                stream.write(json.dumps(rec) + "\n"); stream.flush()
                if (k + 1) % 25 == 0 or k == len(need) - 1:
                    el = time.time() - t0
                    print(f"{k + 1}/{len(need)} cycles {el:.0f}s eta {el / (k + 1) * (len(need) - k - 1):.0f}s", flush=True)
    finally:
        stream.close()
    per_cycle_path.write_text("".join(json.dumps(records[s]) + "\n" for s in sorted(records, key=lambda s: records[s]["valid_utc"])))
    lib.atomic_json(EVAL_DIR / f"eval_manifest_{a.year}_o{a.offset}.json", {"groups": names, "models": manifest, "cycles": len(idxs), "stride": stride, "offset": a.offset, "year": a.year,
                                                                          "protocol": "cos-lat SSE per channel + wind-vector SSE + distance/density strata + station-role SSE + per-report heldout T2M; same sample_ids for all groups",
                                                                          "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS), "git_head": subprocess_head(), "generated": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print("EVAL DONE", per_cycle_path, flush=True)


def subprocess_head():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    main()
