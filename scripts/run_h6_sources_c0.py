#!/usr/bin/env python
"""Phase C0 driver (plan obs_selection_h6 @ 2b027a6): configs, cycle index files, trial smoke runs, resume test, per-cycle
evaluation and the resource table for B0 / A / D / AD.  Nothing here downloads data or starts a formal (C1) training.

  python scripts/run_h6_sources_c0.py configs                 # configs for all arms × seeds 42/43 + cycle index files
  python scripts/run_h6_sources_c0.py smoke --gpu 1 --arms a_full d_full ad_full [--resume-test]
  python scripts/run_h6_sources_c0.py eval --gpu 1 [--arms ...]  # per-cycle sufficient statistics on the 2020 cycles
  python scripts/run_h6_sources_c0.py profile --gpu 1         # B0/A/D/AD resource table on 4 design cycles (one per phase)
  python scripts/run_h6_sources_c0.py coverage|neighbours    # per-source availability/QC/coverage and selected-neighbour statistics (2020 cycles)
  python scripts/run_h6_sources_c0.py tables                  # markdown tables from the JSON/CSV products
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
import obs_time_lib as olib  # noqa: E402
from offgrid_da.obs_sources import cache as sc  # noqa: E402
from offgrid_da.obs_sources.common import SOURCES, C0_DIR  # noqa: E402
from offgrid_da.obs_time.common import atomic_json, timestamp, git_head  # noqa: E402

PREPARATION = ROOT / "outputs/obs_time_pilot/preparation.json"
LOGS = C0_DIR / "logs"
EVAL_DIR = C0_DIR / "evaluation"
PROFILE_DIR = C0_DIR / "profile"
ARMS_SMOKE = ("a_full", "d_full", "ad_full")


def joint_cycles():
    """Cycles with BOTH sources cached: 2018–2019 fit subset (24) + 2020 design (36) + 2021-01-15 00Z."""
    sigs = hlib.cache_signatures()
    have = {}
    for s in SOURCES:
        d = sc.CACHE_ROOT / s / sigs[s]
        have[s] = {pd.Timestamp(p.stem) for p in d.glob("*.pt")}
    return sorted(have["aircraft"] & have["drifter"])


def cycle_indices(split_ds, cycles):
    """Index of each cycle inside a split dataset (exact valid_time match)."""
    out = {}
    for i in range(len(split_ds)):
        v = pd.Timestamp(split_ds.valid_time(i))
        if v in cycles:
            out[v] = i
    return out


def cmd_configs(a):
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}
    train = hlib.SourceExpData(ROOT, "train"); val = hlib.SourceExpData(ROOT, "val")
    cyc = joint_cycles()
    fit = [c for c in cyc if c.year in (2018, 2019)]; v2020 = [c for c in cyc if c.year == 2020]; pilot = [c for c in cyc if c.year == 2021]
    tri = cycle_indices(train, fit + v2020); vai = cycle_indices(val, pilot)
    missing = [c for c in fit + v2020 if c not in tri] + [c for c in pilot if c not in vai]
    if missing:
        raise RuntimeError(f"cycles not found in splits: {missing}")
    hlib.CONFIGS.mkdir(parents=True, exist_ok=True)
    idx = {"fit_2018_2019_train_split": [tri[c] for c in fit], "validation_2020_train_split": [tri[c] for c in v2020], "pilot_2021_val_split": [vai[c] for c in pilot],
           "fit_cycles": [c.isoformat() for c in fit], "validation_cycles": [c.isoformat() for c in v2020], "pilot_cycles": [c.isoformat() for c in pilot],
           "note": "C0 smoke only: 2020 cycles live in the train split (val_split=train); formal C1 validates on the 2021 split"}
    atomic_json(hlib.CONFIGS / "cycle_indices.json", idx)
    for arm in hlib.ARMS:
        for seed in (42, 43):
            cfg = hlib.build_config(arm, seed)
            p = hlib.CONFIGS / f"{arm}_s{seed}.json"
            p.write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str) + "\n")
    print("configs written:", len(hlib.ARMS) * 2, "| fit", len(fit), "val2020", len(v2020), "pilot", len(pilot), "| signatures", hlib.cache_signatures())


def _run(arm, seed, gpu, extra, log_name, out=None, wait=True):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    out = out or hlib.run_dir(arm, seed)
    cmd = [str(ROOT / ".venv/bin/python"), "scripts/train_h6_sources.py", "--config", str(hlib.CONFIGS / f"{arm}_s{seed}.json"), "--preparation", str(PREPARATION),
           "--output", str(out), "--arm", arm, "--loader-workers", "2", *extra]
    LOGS.mkdir(parents=True, exist_ok=True)
    f = (LOGS / log_name).open("a")
    f.write(f"# {timestamp()} {' '.join(cmd)}\n"); f.flush()
    prc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    if not wait:
        return prc, out
    prc.wait(); f.close()
    return prc.returncode, out


def cmd_smoke(a):
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    tri = hlib.CONFIGS / "smoke_train_indices.json"; vai = hlib.CONFIGS / "smoke_val_indices.json"
    tri.write_text(json.dumps(idx["fit_2018_2019_train_split"])); vai.write_text(json.dumps(idx["validation_2020_train_split"]))
    common = ["--trial", "--val-split", "train", "--val-indices-json", str(vai), "--train-indices-json", str(tri)]
    results = {}
    if len(a.gpus) > 1:                                   # one arm per GPU at a time (never two training processes on one card)
        pending = list(a.arms); running = {}; t0 = time.time()
        while pending or running:
            busy = {v[2] for v in running.values()}
            free = [g for g in a.gpus if g not in busy]
            while pending and free:
                arm = pending.pop(0); g = free.pop(0)
                prc, out = _run(arm, a.seed, g, common, f"smoke_{arm}_s{a.seed}.log", wait=False); running[arm] = (prc, out, g)
                print(f"{timestamp()} START {arm} on GPU {g}", flush=True)
            time.sleep(5)
            for arm in [k for k in running]:
                prc, out, g = running[arm]
                if prc.poll() is not None:
                    res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
                    results[arm] = {"rc": prc.returncode, "gpu": g, "seconds_parallel_wall": round(time.time() - t0), "result": res}
                    print(f"{timestamp()} END {arm} rc {prc.returncode} on GPU {g}", flush=True)
                    del running[arm]
    else:
        for arm in a.arms:
            t0 = time.time(); rc, out = _run(arm, a.seed, a.gpu, common, f"smoke_{arm}_s{a.seed}.log")
            res = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else None
            results[arm] = {"rc": rc, "seconds": round(time.time() - t0), "result": res}
            print(arm, "rc", rc, f"{time.time()-t0:.0f}s", "score", res["selected_validation"]["score"] if res else None, "checks", {k: v for k, v in (res or {}).get("checks", {}).items() if isinstance(v, bool)} if res else None, flush=True)
    if a.resume_test:
        arm = a.arms[-1]; out = hlib.run_dir(arm, a.seed); res_dir = hlib.RUNS / f"{arm}_resume" / f"seed{a.seed}"
        if res_dir.exists():
            import shutil; shutil.rmtree(res_dir)
        rc1, _ = _run(arm, a.seed, a.gpu, common + ["--stop-after-steps", "100"], f"smoke_{arm}_s{a.seed}_resume_part1.log", out=res_dir)
        rc2, _ = _run(arm, a.seed, a.gpu, common + ["--resume", str(res_dir / "last.pt")], f"smoke_{arm}_s{a.seed}_resume_part2.log", out=res_dir)
        full = hlib.run_dir(arm, a.seed)
        c1 = torch_load(res_dir / "last.pt"); c2 = torch_load(full / "last.pt")
        same_step = c1["step"] == c2["step"]; max_diff = max(float((c1["model"][k] - c2["model"][k]).abs().max()) for k in c2["model"]) if same_step else None
        r1 = json.loads((res_dir / "result.json").read_text())["selected_validation"]["score"]; r2 = json.loads((full / "result.json").read_text())["selected_validation"]["score"]
        results["resume_test"] = {"arm": arm, "rc_part1_rc_part2": [rc1, rc2], "same_final_step": same_step, "final_step": c2["step"], "max_param_abs_diff": max_diff,
                                 "validation_score_resumed": r1, "validation_score_uninterrupted": r2, "bitwise_equal": bool(same_step and max_diff == 0.0)}
        print("resume test", results["resume_test"])
    atomic_json(C0_DIR / f"smoke_results_s{a.seed}.json", {"generated": timestamp(), "git_head": git_head(), "gpu": a.gpu, "gpus": a.gpus, "arms": a.arms, "runs": results})


def torch_load(p):
    import torch
    return torch.load(p, map_location="cpu", weights_only=False)


def cmd_eval(a):
    """Per-cycle sufficient statistics for B0 (H6 checkpoint), A, D, AD smoke checkpoints on the 2020 validation cycles."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from offgrid_da.data.full_state_data import CHANNELS
    from error_balanced import latitude_weights, metrics
    from train_h6_sources import evaluate
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}
    train_ds = hlib.SourceExpData(ROOT, "train")
    stats = olib.lib.loss_statistics()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    groups = [("b0_h6_ckpt", None, None, {"aircraft": "off", "drifter": "off"})]
    for arm in a.arms:
        groups.append((f"{arm}_s{a.seed}_smoke", hlib.run_dir(arm, a.seed) / "best.pt", hlib.CONFIGS / f"{arm}_s{a.seed}.json", hlib.arm_modes(arm)))
    for name, ckpt, cfgp, modes in groups:
        if ckpt is None:
            model = olib.make_model("h6", a.seed); ck = torch_load(ROOT / f"outputs/obs_time_pilot/runs/h6/seed{a.seed}/best.pt"); model.load_state_dict(ck["model"], strict=True); cfg = None
        else:
            if not ckpt.exists():
                print("skip (no checkpoint)", name); continue
            cfg = json.loads(cfgp.read_text()); model = hlib.make_model(cfg, a.seed); model.load_state_dict(torch_load(ckpt)["model"], strict=True)
        model.to(f"cuda:0").eval()
        hlib.SourceExpData.sources = modes
        ds = hlib.SourceExpData(ROOT, "train")
        loader = DataLoader(Subset(ds, idx["validation_2020_train_split"]), batch_size=1, shuffle=False, collate_fn=hlib.collate, num_workers=0)
        path = EVAL_DIR / f"per_cycle_2020_{name}.jsonl"
        rows = []
        t_inf = []
        with torch.inference_mode():
            for bi, batch in enumerate(loader):
                x, obs, hist, y, sources = hlib.pack(batch, "cuda:0")
                torch.cuda.synchronize(); t0 = time.time()
                pred = hlib.forward(model, x, obs, hist, sources, modes)
                torch.cuda.synchronize(); t_inf.append(time.time() - t0)
                lat = latitude_weights(x).double()
                sse = ((pred.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy(); bg = ((x.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()
                den = float(lat.expand(len(x), 1, *x.shape[-2:]).sum())
                m = metrics(sse, den, stats["loss_weights"], np.array(stats["physical_std"]), CHANNELS); mb = metrics(bg, den, stats["loss_weights"], np.array(stats["physical_std"]), CHANNELS)
                pr = m["physical_rmse_by_channel"]
                # strata (provisional, registered in the report): ocean proxy = cells with zero METAR token within 300 km; ACARS coverage = >=1 ACARS token within 300 km
                import torch as T
                latg = T.linspace(90, -90, 121, device="cuda:0"); lon_ = T.arange(240, device="cuda:0") * 1.5
                gla, glo = T.meshgrid(latg, lon_, indexing="ij")
                metar = obs["obs_locations"]; ok = obs["observation_mask"] & T.isfinite(metar).all(-1)
                d_metar = _min_dist(gla, glo, metar[ok])
                d_ac = _min_dist(gla, glo, sources["aircraft"]["locations"][0][sources["aircraft"]["mask"][0]]) if int(sources["aircraft"]["mask"].sum()) else T.full_like(gla, 1e9)
                ocean = (d_metar > 300) & (gla.abs() < 70); acov = d_ac <= 300
                w = T.cos(T.deg2rad(gla)).clamp_min(0).double()
                IU250, IV250 = CHANNELS.index("u_component_of_wind@250hPa"), CHANNELS.index("v_component_of_wind@250hPa")
                IU500, IV500 = CHANNELS.index("u_component_of_wind@500hPa"), CHANNELS.index("v_component_of_wind@500hPa"); IU850, IV850 = CHANNELS.index("u_component_of_wind@850hPa"), CHANNELS.index("v_component_of_wind@850hPa")
                IT250 = CHANNELS.index("temperature@250hPa")
                IU10, IV10, IT2M, IMSLP = CHANNELS.index("10m_u_component_of_wind"), CHANNELS.index("10m_v_component_of_wind"), CHANNELS.index("2m_temperature"), CHANNELS.index("mean_sea_level_pressure")
                def uv_rmse(iu, iv, mask):                                                                                  # physical m/s vector RMSE = sqrt(sum((du*su)^2+(dv*sv)^2)*w / (2*sum w))
                    su = float(stats["physical_std"][iu]); sv = float(stats["physical_std"][iv]); ww = w * mask.double()
                    du = (pred.double()[0, iu] - y.double()[0, iu]) * su; dv = (pred.double()[0, iv] - y.double()[0, iv]) * sv
                    return float(T.sqrt(((du ** 2 + dv ** 2) * ww).sum() / (2 * ww.sum())))
                def uv_rmse_bg(iu, iv, mask):                                                                                # (C0+ erratum: the C0 version applied sqrt element-wise before summing)
                    su = float(stats["physical_std"][iu]); sv = float(stats["physical_std"][iv]); ww = w * mask.double()
                    du = (x.double()[0, iu] - y.double()[0, iu]) * su; dv = (x.double()[0, iv] - y.double()[0, iv]) * sv
                    return float(T.sqrt(((du ** 2 + dv ** 2) * ww).sum() / (2 * ww.sum())))
                def ch_rmse(ic, mask):
                    ww = w * mask.double(); return float(T.sqrt(((pred.double()[0, ic] - y.double()[0, ic]) ** 2 * ww).sum() / ww.sum())) * float(stats["physical_std"][ic])
                def ch_rmse_bg(ic, mask):
                    ww = w * mask.double(); return float(T.sqrt(((x.double()[0, ic] - y.double()[0, ic]) ** 2 * ww).sum() / ww.sum())) * float(stats["physical_std"][ic])
                glob = T.ones_like(gla, dtype=T.bool)
                r0 = model(x, obs, hist, sources=sources, source_modes=modes) if bi == 0 else None
                rows.append({"group": name, "sample_id": batch["sample_ids"][0], "valid": str(batch["valid_times"][0]), "score": m["score"], "baseline0_score": mb["score"], "cycles": 1,
                             "t2m_K": pr["2m_temperature"], "mslp_Pa": pr["mean_sea_level_pressure"], "wind10_ms": float(np.hypot(pr["10m_u_component_of_wind"], pr["10m_v_component_of_wind"])),
                             "u250_ms": pr["u_component_of_wind@250hPa"], "v250_ms": pr["v_component_of_wind@250hPa"],
                             "global_uv250_ms": uv_rmse(IU250, IV250, glob), "global_uv250_bg_ms": uv_rmse_bg(IU250, IV250, glob),
                             "global_uv500_ms": uv_rmse(IU500, IV500, glob), "global_uv500_bg_ms": uv_rmse_bg(IU500, IV500, glob),
                             "global_uv850_ms": uv_rmse(IU850, IV850, glob), "global_uv850_bg_ms": uv_rmse_bg(IU850, IV850, glob),
                             "global_t250_K": ch_rmse(IT250, glob), "global_t250_bg_K": ch_rmse_bg(IT250, glob),
                             "oceanproxy_uv10_ms": uv_rmse(IU10, IV10, ocean), "oceanproxy_uv10_bg_ms": uv_rmse_bg(IU10, IV10, ocean), "oceanproxy_frac_area": float((w * ocean.double()).sum() / w.sum()),
                             "oceanproxy_t2m_K": ch_rmse(IT2M, ocean), "oceanproxy_t2m_bg_K": ch_rmse_bg(IT2M, ocean), "oceanproxy_mslp_Pa": ch_rmse(IMSLP, ocean), "oceanproxy_mslp_bg_Pa": ch_rmse_bg(IMSLP, ocean),
                             "acars_cov_uv250_ms": uv_rmse(IU250, IV250, acov), "acars_cov_uv250_bg_ms": uv_rmse_bg(IU250, IV250, acov), "acars_cov_frac_area": float((w * acov.double()).sum() / w.sum()),
                             "src_tokens": batch["src_counts"][0].tolist(), "inference_seconds": t_inf[-1],
                             "active_first_cycle": {k: v for k, v in r0.items() if k.startswith("source_")} if r0 is not None else None})
        with path.open("w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        df = pd.DataFrame(rows)
        summ = {"group": name, "modes": modes, "cycles": len(df), "score_mean": df.score.mean(), "baseline0_score_mean": df.baseline0_score.mean(), "t2m_K_mean": df.t2m_K.mean(), "wind10_ms_mean": df.wind10_ms.mean(), "mslp_Pa_mean": df.mslp_Pa.mean(),
                "global_uv250_ms_mean": df.global_uv250_ms.mean(), "global_uv250_bg_ms_mean": df.global_uv250_bg_ms.mean(),
                "global_uv500_ms_mean": df.global_uv500_ms.mean(), "global_uv850_ms_mean": df.global_uv850_ms.mean(), "global_t250_K_mean": df.global_t250_K.mean(), "global_t250_bg_K_mean": df.global_t250_bg_K.mean(), "oceanproxy_uv10_ms_mean": df.oceanproxy_uv10_ms.mean(), "oceanproxy_uv10_bg_ms_mean": df.oceanproxy_uv10_bg_ms.mean(),
                "oceanproxy_frac_area_mean": df.oceanproxy_frac_area.mean(), "acars_cov_uv250_ms_mean": df.acars_cov_uv250_ms.mean(), "acars_cov_uv250_bg_ms_mean": df.acars_cov_uv250_bg_ms.mean(), "acars_cov_frac_area_mean": df.acars_cov_frac_area.mean(),
                "src_tokens_mean": {s: float(df.src_tokens.apply(lambda v, i=i: v[i]).mean()) for i, s in enumerate(SOURCES)},
                "inference_seconds_p50": df.inference_seconds.median(), "score_improved_dates_vs_bg": int((df.score < df.baseline0_score).sum())}
        atomic_json(EVAL_DIR / f"summary_2020_{name}.json", {"generated": timestamp(), **summ, "ocean_proxy_definition": "PROVISIONAL: 1.5-deg cells with no METAR token within 300 km and |lat| < 70 (no land-sea mask in the local archive; the formal mask must be frozen in the C1 pre-registration)"})
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in summ.items()})


def _min_dist(gla, glo, loc):
    import torch as T
    la = T.deg2rad(gla); lo = T.deg2rad(glo)
    g = T.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)
    olat = T.deg2rad(loc[:, 0]); olon = T.deg2rad(loc[:, 1] % 360.0)
    o = T.stack((olat.cos() * olon.cos(), olat.cos() * olon.sin(), olat.sin()), -1)
    sim = T.einsum("hwc,nc->hwn", g, o)
    chord = T.sqrt((2 - 2 * sim).clamp_min(0))
    return 2 * 6371.0 * T.arcsin((chord / 2).clamp(max=1.0)).amin(-1)


def cmd_profile(a):
    """Resource table: parameters, obs per cycle, tokens attending, peak memory, step time, inference time, 30-epoch estimate."""
    import torch
    from torch.utils.data import DataLoader
    from error_balanced import balanced_loss
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}
    split_ds = hlib.SourceExpData(ROOT, "train"); stats = olib.lib.loss_statistics()
    # profiling cycles: the 2020 design cycles (both sources cached), one per phase; the 2021-01-15 pilot has drifters only at 00Z
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    v2020 = [pd.Timestamp(c) for c in idx["validation_cycles"]]
    pilot = [next(c for c in v2020 if c.hour == h) for h in (0, 6, 12, 18)]
    indices = [i for i in idx["validation_2020_train_split"] if pd.Timestamp(split_ds.valid_time(i)) in pilot]
    val = split_ds
    cfg = hlib.build_config("ad_full", 42)
    dev = torch.device("cuda:0")
    configs = [("B0", {"aircraft": "off", "drifter": "off"}), ("A", {"aircraft": "full", "drifter": "off"}), ("D", {"aircraft": "off", "drifter": "full"}), ("AD", {"aircraft": "full", "drifter": "full"})]
    rows = []
    for name, modes in configs:
        model = hlib.make_model(cfg, 42).to(dev).eval()
        pr = olib.lib.parameter_report(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        step_times = []; inf_times = []; peaks = []; train_peaks = []; tokens = {s: [] for s in SOURCES}; active = {s: [] for s in SOURCES}; obs_counts = []
        for rep in range(3):
            for i in indices:
                batch = hlib.collate([val[i]])
                x, obs, hist, y, sources = hlib.pack(batch, dev)
                obs_counts.append(int(batch["src_counts"][0].sum()) + int(obs["observation_mask"].sum()))
                for s in SOURCES:
                    tokens[s].append(int(sources[s]["mask"].sum()))
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
                with torch.inference_mode():
                    out = model(x, obs, hist, sources=sources, source_modes=modes)
                torch.cuda.synchronize(); inf_times.append(time.time() - t0); peaks.append(torch.cuda.max_memory_allocated() / 2 ** 20)
                for s in SOURCES:
                    active[s].append(float(out.get(f"source_{s}_active_queries_fraction", 0.0)) if modes[s] != "off" else 0.0)   # share of grid cells with >=1 token within the radius
                if rep < 2:
                    model.train(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); t0 = time.time()
                    loss = balanced_loss(hlib.forward(model, x, obs, hist, sources, modes), y, stats["loss_weights"]); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize(); step_times.append(time.time() - t0)
                    train_peaks.append(torch.cuda.max_memory_allocated() / 2 ** 20)
                    # undo the optimiser step so that the model stays at its initial weights (profiling only)
                    model.load_state_dict(hlib.make_model(cfg, 42).state_dict()); opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
                    model.eval()
        steps = 131520
        rows.append({"config": name, "modes": json.dumps(modes), "parameters": pr["total"], "parameters_new_branches": pr["by_module"].get("source_branches", 0),
                     "obs_per_cycle_median": float(np.median(obs_counts)), "metar_tokens_median": float(np.median([o - sum(int(t) for t in tk) for o, tk in zip(obs_counts, zip(tokens["aircraft"], tokens["drifter"]))])),
                     "aircraft_tokens_median": float(np.median(tokens["aircraft"])), "drifter_tokens_median": float(np.median(tokens["drifter"])),
                     "aircraft_active_cell_fraction_median": float(np.median(active["aircraft"])), "drifter_active_cell_fraction_median": float(np.median(active["drifter"])),
                     "peak_MiB": float(np.max(train_peaks)), "inference_peak_MiB": float(np.max(peaks)), "step_ms_median": 1000 * float(np.median(step_times)), "step_ms_p95": 1000 * float(np.percentile(step_times, 95)),
                     "inference_s_per_cycle_median": float(np.median(inf_times)), "inference_s_per_cycle_p95": float(np.percentile(inf_times, 95)),
                     "estimated_30epoch_train_h": steps * float(np.median(step_times)) / 3600, "estimated_30epoch_inference_h": 1460 * 30 * float(np.median(inf_times)) / 3600,
                     "estimated_30epoch_total_h": (steps * float(np.median(step_times)) + 1460 * 30 * float(np.median(inf_times))) / 3600,
                     "step_vs_B0": None, "memory_vs_B0_MiB": None})
    b0 = rows[0]
    for r in rows:
        r["step_vs_B0"] = r["step_ms_median"] / b0["step_ms_median"] - 1; r["memory_vs_B0_MiB"] = r["peak_MiB"] - b0["peak_MiB"]
    df = pd.DataFrame(rows); PROFILE_DIR.mkdir(parents=True, exist_ok=True); df.to_csv(PROFILE_DIR / "resource_table.csv", index=False)
    atomic_json(PROFILE_DIR / "resource_table.json", {"generated": timestamp(), "git_head": git_head(), "device": torch.cuda.get_device_name(0), "gpu": a.gpu, "pilot_cycles": [c.isoformat() for c in pilot], "note": "untrained model; step = forward+backward+clip+AdamW step; medians over 4 pilot cycles × reps; 30-epoch estimate = 131,520 steps × step + 30 × 1,460 validation cycles × inference", "rows": rows})
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); print(df.round(3).T.to_string())


def _grid():
    import torch as T
    latg = T.linspace(90, -90, 121); lon_ = T.arange(240) * 1.5
    gla, glo = T.meshgrid(latg, lon_, indexing="ij")
    return gla, glo, T.cos(T.deg2rad(gla)).clamp_min(0)


def _xyz(lat, lon):
    import torch as T
    la = T.deg2rad(T.as_tensor(lat, dtype=T.float64)); lo = T.deg2rad(T.as_tensor(lon, dtype=T.float64) % 360.0)
    return T.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)


def _dist(gla, glo, lat, lon):
    import torch as T
    g = _xyz(gla, glo).reshape(-1, 3); o = _xyz(lat, lon)
    chord = T.sqrt((2 - 2 * (g @ o.T)).clamp_min(0))
    return (2 * 6371.0 * T.arcsin((chord / 2).clamp(max=1.0))).amin(-1).reshape(gla.shape)


def cmd_coverage(a):
    """Per-source availability / QC / coverage over the 2020 validation cycles (36) from the built caches (no model)."""
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    cyc = [pd.Timestamp(c) for c in idx["validation_cycles"]]
    hlib.SourceExpData.sources = {"aircraft": "off", "drifter": "off"}
    import torch as T
    ds = hlib.SourceExpData(ROOT, "train"); gla, glo, w = _grid()
    rows = []; per_cycle = []
    for s in SOURCES:
        sig = hlib.cache_signatures()[s]
        for c in cyc:
            x = torch_load(sc.cache_path(s, sig, c)); f = x["funnel"]
            lat = x["locations"][:, 0].numpy(); lon = x["locations"][:, 1].numpy()
            metar = torch_load(next((ROOT / "outputs/obs_time_pilot/metar_cache").glob("befdbf86*")) / (c.strftime("%Y%m%dT%H") + ".pt"))["L6"]["obs_locations"].numpy()
            d_metar = _dist(gla, glo, metar[:, 0], metar[:, 1] % 360)
            d_src = _dist(gla, glo, lat, lon) if len(lat) else T.full_like(gla, 1e9)
            wsum = float(w.sum())
            r = {"source": s, "valid": c.isoformat(), "hour": c.hour, "season": ["DJF", "MAM", "JJA", "SON"][(c.month % 12) // 3], "status": f["status"],
                 "n_raw": f.get("n_raw", 0), "n_future_after_t": f.get("n_future_after_t", 0), "n_strict": f.get("n_strict_receipt_le_t30", 0), "n_after_dedup": f.get("n_after_dedup", 0),
                 "n_tokens": int(x["mask"].sum()), "n_platforms": f.get("n_platforms", 0),
                 "latency_p50": (f.get("latency_min_p50_p95") or [None, None])[0], "latency_p95": (f.get("latency_min_p50_p95") or [None, None])[1], "age_p50_h": f.get("age_h_p50"),
                 "area_300km": float(((d_src <= 300).double() * w).sum() / wsum), "area_1000km": float(((d_src <= 1000).double() * w).sum() / wsum),
                 "new_area_300km_vs_H6": float((((d_src <= 300) & (d_metar > 300)).double() * w).sum() / wsum), "new_area_1000km_vs_H6": float((((d_src <= 1000) & (d_metar > 1000)).double() * w).sum() / wsum),
                 "frac_tokens_beyond_300km_of_any_METAR": float((T.as_tensor(_dist_to_points(lat, lon, metar)) > 300).float().mean()) if len(lat) else None,
                 "frac_cells_any_token_1000km": float(((d_src <= 1000).double() * w).sum() / wsum)}
            if s == "aircraft":
                r.update({"n_tokens_T": f.get("n_tokens_with_T"), "n_tokens_uv": f.get("n_tokens_with_uv"), "frac_cruise": f.get("frac_cruise"), "n_dropped_track": f.get("n_dropped_track_thinning"), "n_dropped_cap": f.get("n_dropped_platform_cap"),
                          "n_rejected_qmat": f.get("n_rejected_qmat", 0), "n_rejected_qmwn": f.get("n_rejected_qmwn", 0), "p50_hPa": (f.get("p_hpa_p10_p50_p90") or [None] * 3)[1]})
            else:
                r.update({"n_tokens_T": f.get("n_tokens_with_T"), "n_tokens_MSLP": f.get("n_tokens_with_MSLP"), "n_tokens_uv": f.get("n_tokens_with_uv"), "n_reports_wind": f.get("n_reports_with_wind"), "wind_rate": f.get("wind_effective_rate_if_tiwm_8_or_12"),
                          "lat_p50": (f.get("lat_p5_p50_p95") or [None] * 3)[1], "n_excluded_other_classes": f.get("n_excluded_other_classes")})
            per_cycle.append(r)
    df = pd.DataFrame(per_cycle); df.to_csv(C0_DIR / "coverage_2020.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    print(df.groupby("source").median(numeric_only=True).round(3).T.to_string())


def _dist_to_points(lat, lon, metar):
    import torch as T
    la = T.deg2rad(T.as_tensor(lat, dtype=T.float64)); lo = T.deg2rad(T.as_tensor(lon, dtype=T.float64) % 360)
    p = T.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)
    mla = T.deg2rad(T.as_tensor(metar[:, 0], dtype=T.float64)); mlo = T.deg2rad(T.as_tensor(metar[:, 1], dtype=T.float64) % 360)
    m = T.stack((mla.cos() * mlo.cos(), mla.cos() * mlo.sin(), mla.sin()), -1)
    out = []
    for i in range(0, len(p), 4096):
        chord = T.sqrt((2 - 2 * (p[i:i + 4096] @ m.T)).clamp_min(0)); out.append((2 * 6371.0 * T.arcsin((chord / 2).clamp(max=1.0))).amin(-1))
    return T.cat(out)


def cmd_neighbours(a):
    """Selected-neighbour statistics per source on the 2020 validation cycles: grid cells with >=1 token within the branch radius,
    in-radius tokens per active cell, and the truncation rate of the per-query budget (max_tokens).  Pure geometry (no model)."""
    import torch as T
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text())
    cyc = [pd.Timestamp(c) for c in idx["validation_cycles"]]
    cfg = hlib.build_config("ad_full", 42)["model"]["branches"]
    gla, glo, w = _grid(); grid = _xyz(gla, glo).reshape(-1, 3)
    rows = []
    for s in SOURCES:
        sig = hlib.cache_signatures()[s]; radius = float(a.radius or cfg[s]["radius_km"]); kmax = int(a.max_tokens or cfg[s]["max_tokens"]); cosr = np.cos(radius / 6371.0)
        for c in cyc:
            x = torch_load(sc.cache_path(s, sig, c)); X = x["features"]; m = x["mask"] & T.isfinite(X).all(-1)
            loc = x["locations"][m].double(); xyz = _xyz(loc[:, 0], loc[:, 1] % 360.0)
            counts = []
            for st in range(0, grid.shape[0], 4096):
                sim = grid[st:st + 4096] @ xyz.T
                counts.append((sim >= cosr).sum(-1))
            n_in = T.cat(counts).double(); active = n_in > 0
            ww = w.reshape(-1).double()
            rows.append({"source": s, "valid": c.isoformat(), "hour": c.hour, "tokens": int(m.sum()), "radius_km": radius, "max_tokens": kmax,
                         "active_cell_frac_area": float((ww * active).sum() / ww.sum()),
                         "nbr_per_active_mean": float(n_in[active].mean()) if active.any() else 0.0, "nbr_per_active_p50": float(n_in[active].median()) if active.any() else 0.0,
                         "nbr_per_active_p95": float(n_in[active].quantile(.95)) if active.any() else 0.0, "nbr_per_active_max": int(n_in.max()),
                         "cells_truncated_frac_of_active": float((n_in > kmax).sum() / active.sum()) if active.any() else 0.0,
                         "cells_truncated_frac_area": float((ww * (n_in > kmax)).sum() / ww.sum()),
                         "in_radius_pairs_dropped_frac": float((n_in.clamp_min(0) - n_in.clamp(max=kmax)).sum() / n_in.sum()) if active.any() else 0.0})
        print(s, "done", flush=True)
    df = pd.DataFrame(rows); tag = "" if (a.radius is None and a.max_tokens is None) else f"_r{int(radius)}_k{kmax}"
    df.to_csv(C0_DIR / f"neighbours_2020{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby("source")[["tokens", "active_cell_frac_area", "nbr_per_active_mean", "nbr_per_active_p50", "nbr_per_active_p95", "nbr_per_active_max", "cells_truncated_frac_of_active", "in_radius_pairs_dropped_frac"]].median().round(4).T.to_string())
    print(df.groupby(["source", "hour"])[["tokens", "active_cell_frac_area", "cells_truncated_frac_of_active"]].median().round(4).to_string())


def _md(df, digits=4):
    """GitHub-flavoured markdown table without the optional ``tabulate`` dependency (frozen environment)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else f"{v:.{digits}g}"
        if isinstance(v, (list, dict)):
            return json.dumps(v, ensure_ascii=False, default=str)
        return str(v)
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        out.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(out)


def cmd_tables(a):
    """Markdown tables for the report from the JSON/CSV products (smoke, profile, evaluation, coverage)."""
    pd.set_option("display.width", 250)
    L = []
    prof = pd.read_csv(PROFILE_DIR / "resource_table.csv")
    L += ["### 资源表（2020 设计周期 4 个相位；未训练模型；中位）", "", _md(pd.DataFrame(prof.drop(columns=["modes"])).set_index("config").T.reset_index().rename(columns={"index": "metric"}), 3), ""]
    cov = pd.read_csv(C0_DIR / "coverage_2020.csv")
    L += ["### 覆盖与 QC（2020 验证 36 周期；中位）", "", _md(cov.groupby("source").median(numeric_only=True).T.reset_index().rename(columns={"index": "metric"}), 4), ""]
    for p in sorted(C0_DIR.glob("smoke_results_s*.json")):
        sm = json.loads(p.read_text())
        rows = []
        for arm, r in sm["runs"].items():
            if not isinstance(r, dict) or "rc" not in r: continue
            res = r.get("result"); c = (res or {}).get("checks", {})
            rows.append({"arm": arm, "rc": r["rc"], "seconds": r["seconds"], "steps": (res or {}).get("steps"), "best_step": (res or {}).get("best_step"), "score": (res or {}).get("selected_validation", {}).get("score"),
                         "baseline0_score": (res or {}).get("selected_validation", {}).get("baseline0_score"), "t2m_K": (res or {}).get("selected_validation", {}).get("physical_rmse_by_channel", {}).get("2m_temperature"),
                         "params": (res or {}).get("parameters"), "peak_MiB": (res or {}).get("peak_memory_MiB"), "step_s": ((res or {}).get("training_compute_seconds") or 0) / max(1, (res or {}).get("steps") or 1),
                         "checks_bool": {k: v for k, v in c.items() if isinstance(v, bool)}, "sens": {k: v for k, v in c.items() if isinstance(v, float)}, "tokens": {k: v for k, v in c.items() if k.endswith("_tokens_in_batch")},
                         "grad": c.get("gradient_flow")})
        if rows:
            L += [f"### 冒烟（seed {p.stem[-3:]}，trial 256 步，验证 2020 36 周期）", "", _md(pd.DataFrame(rows).drop(columns=["checks_bool", "sens", "tokens", "grad"]).set_index("arm").T.reset_index().rename(columns={"index": "item"}), 4), "",
            "检查明细：" + json.dumps({r["arm"]: {"bool": r["checks_bool"], "sensitivity": r["sens"], "tokens": r["tokens"], "gradient_flow": r["grad"]} for r in rows}, ensure_ascii=False), ""]
        if "resume_test" in sm:
            L += ["### 断点恢复测试", "", json.dumps(sm["resume_test"], ensure_ascii=False), ""]
    ev = []
    for p in sorted(EVAL_DIR.glob("summary_2020_*.json")):
        d = json.loads(p.read_text()); ev.append({k: v for k, v in d.items() if k not in ("generated", "ocean_proxy_definition", "modes")})
    if ev:
        L += ["### 2020 逐周期评估（冒烟权重；非正式结果）", "", _md(pd.DataFrame(ev).set_index("group").T.reset_index().rename(columns={"index": "metric"}), 5), ""]
    (C0_DIR / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L)[:6000])


DOCS_TABLES = ROOT / "docs/experiment_logs/obs_selection_h6_c0_tables"


def cmd_export(a):
    """Copy the small self-contained products (tables, summaries, manifests, configs, test/smoke logs) next to the report."""
    import shutil
    DOCS_TABLES.mkdir(parents=True, exist_ok=True)
    items = [PROFILE_DIR / "resource_table.csv", PROFILE_DIR / "resource_table.json", C0_DIR / "coverage_2020.csv", C0_DIR / "neighbours_2020.csv",
             C0_DIR / "neighbours_2020_r300_k12.csv", C0_DIR / "neighbours_2020_r500_k12.csv", C0_DIR / "tables.md", hlib.CONFIGS / "cycle_indices.json",
             hlib.CONFIGS / "smoke_train_indices.json", hlib.CONFIGS / "smoke_val_indices.json"]
    items += sorted(C0_DIR.glob("smoke_results_s*.json")) + sorted(EVAL_DIR.glob("summary_2020_*.json")) + sorted(hlib.CONFIGS.glob("*_s42.json"))
    items += sorted(C0_DIR.glob("cache/*/ */manifest.json".replace(" ", ""))) + [C0_DIR / "logs" / "pytest_regression.log"]
    copied = []
    for src in items:
        if not src.exists():
            print("missing (skipped):", src); continue
        dst = DOCS_TABLES / (src.parent.parent.name + "_" + src.name if src.name == "manifest.json" and src.parent.parent.name in SOURCES else src.name)
        shutil.copy2(src, dst); copied.append(dst.name)
    for arm in hlib.ARMS:
        for pth in sorted(hlib.RUNS.glob(f"*/seed*/result.json")):
            shutil.copy2(pth, DOCS_TABLES / f"{pth.parent.parent.name}_{pth.parent.name}_result.json"); copied.append(f"{pth.parent.parent.name}_{pth.parent.name}_result.json")
    (DOCS_TABLES / "README.md").write_text("# obs_selection_h6 C0 小表副本\n\n由 `scripts/run_h6_sources_c0.py export` 从 `outputs/obs_selection_h6/c0/`（git 忽略）复制的小型自包含产物，供研究端在无服务器数据时复核。\n大文件（源缓存、checkpoint、逐周期 jsonl、训练日志）留在服务器，路径见报告。\n\n文件：" + "\n".join(f"- `{c}`" for c in sorted(set(copied))) + "\n")
    print("copied", len(set(copied)), "files to", DOCS_TABLES)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs").set_defaults(fn=cmd_configs)
    p = sub.add_parser("smoke"); p.add_argument("--gpu", type=int, default=1); p.add_argument("--gpus", type=int, nargs="+", default=[1]); p.add_argument("--seed", type=int, default=42); p.add_argument("--arms", nargs="+", default=list(ARMS_SMOKE)); p.add_argument("--resume-test", action="store_true"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("eval"); p.add_argument("--gpu", type=int, default=1); p.add_argument("--seed", type=int, default=42); p.add_argument("--arms", nargs="+", default=list(ARMS_SMOKE)); p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("profile"); p.add_argument("--gpu", type=int, default=1); p.set_defaults(fn=cmd_profile)
    sub.add_parser("coverage").set_defaults(fn=cmd_coverage)
    p = sub.add_parser("neighbours"); p.add_argument("--radius", type=float, default=None); p.add_argument("--max-tokens", type=int, default=None); p.set_defaults(fn=cmd_neighbours)
    sub.add_parser("tables").set_defaults(fn=cmd_tables)
    sub.add_parser("export").set_defaults(fn=cmd_export)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
