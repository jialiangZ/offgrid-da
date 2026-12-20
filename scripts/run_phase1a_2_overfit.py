#!/usr/bin/env python3
"""Phase 1A.2 driver: D2 overfitting diagnosis (read-only checkpoints), D3 early-stopping replay, D4 mitigation plan (design + cost only).

Experiment ID phase1a_2_nc_fix_overfit (plan docs/PHASE1A_2_NC_FIX_AND_OVERFITTING_PLAN.md @ e9c8985).  Read-only on the mother run
outputs/phase1a_nc_selection/20261219 and on outputs/phase1a_1_nc_audit/20261220; everything new goes to
outputs/phase1a_2_nc_fix_overfit/<run_id>/.  No training, no download, no 2022/2023, no AIFS, no Phase 1B.

  python scripts/run_phase1a_2_overfit.py --stage d2_curves        # CPU: ledger / curve checks of the six runs, parameter norms, figures
  python scripts/run_phase1a_2_overfit.py --stage d2_gpu --gpu 3   # GPU 2/3: 8 weights × 384 samples; 4 last.pt × full year; checkpoint-average proxy
  python scripts/run_phase1a_2_overfit.py --stage d2_analysis      # CPU: Δtrain / Δval / Δgap, breakdowns, hypothesis evidence
  python scripts/run_phase1a_2_overfit.py --stage d3 | d4 | report | all_cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import phase1a_nc_lib as lib  # noqa: E402
import phase1a_1_audit_lib as alib  # noqa: E402
import phase1a_2_lib as L  # noqa: E402
from error_balanced import GROUPS  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS, PRESSURE  # noqa: E402

SRC = ROOT / "outputs/phase1a_nc_selection" / lib.RUN_ID
PRIOR = ROOT / "outputs/phase1a_1_nc_audit" / alib.RUN_ID
OUT = ROOT / "outputs/phase1a_2_nc_fix_overfit" / L.RUN_ID
RUNS = ("A", 42), ("A", 43), ("S", 42), ("S", 43), ("T", 42), ("P", 42)
STRA = ("land", "ocean", "high_terrain", "low_terrain")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(m):
    print(now(), m, flush=True)


def git_head() -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def rel(p: Path) -> str:
    p = Path(p).resolve(); r = ROOT.resolve()
    return str(p.relative_to(r)) if r == p or r in p.parents else str(p)


def out_dir(args) -> Path:
    out = Path(args.out).resolve()
    allowed = (ROOT / "outputs/phase1a_2_nc_fix_overfit").resolve()
    if allowed not in out.parents:
        raise SystemExit(f"output must live under outputs/phase1a_2_nc_fix_overfit/: {out}")
    for ro in (SRC.resolve(), PRIOR.resolve()):
        if out == ro or out in ro.parents or ro in out.parents:
            raise SystemExit(f"refusing overlapping output / read-only paths: {out} vs {ro}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def run_path(arm, seed) -> Path:
    return SRC / "runs" / arm / f"seed{seed}"


# ---------------------------------------------------------------------------------------------
# D2 (CPU): ledger / curve checks, parameter norms
# ---------------------------------------------------------------------------------------------
def stage_d2_curves(args):
    out = out_dir(args); w = np.asarray(lib.loss_statistics()["loss_weights"])
    rep = {"generated": now(), "git": git_head(), "source": str(SRC), "runs": {}}
    fig_rows = {}
    for arm, seed in RUNS:
        d = run_path(arm, seed)
        cfg = json.loads((d / "config.json").read_text()); res = json.loads((d / "result.json").read_text())
        ep = alib.load_jsonl(d / "epochs.jsonl"); va = alib.load_jsonl(d / "validation.jsonl"); tr = alib.load_jsonl(d / "training.jsonl")
        a = L.analyse_run_ledger(cfg, ep, va, res, lib.lr_schedule, lib.TRAIN_CYCLES)
        name = f"{arm}_s{seed}"
        # sample order sha per epoch == mother generator
        a["checks"]["sample_order_sha_per_epoch"] = all(r["sample_order_sha256"] == lib.sample_order_hash(seed, r["epoch"]) for r in ep)
        # signatures
        a["checks"]["config_signatures"] = {"normalization": cfg["normalization_sha256"] == lib.sha256_file(lib.NORMALIZATION), "static_standardized": cfg["static_standardized_sha256"] == lib.static_sha(),
                                            "loss_statistics": cfg["loss_statistics_sha256"] == lib.sha256_file(lib.LOSS_STATS), "static_npz": cfg["static_npz_sha256"] == lib.sha256_file(lib.STATIC_NPZ)}
        a["checks"]["result_signature_config_sha"] = res["signature"]["config_sha256"] == lib.sha256_file(d / "config.json")
        # training ledger: steps contiguous, data wait, peak memory, no NaN
        steps = [r["step"] for r in tr]; les = cfg["log_every_steps"]; total = cfg["epochs"] * lib.TRAIN_CYCLES
        a["checks"]["training_ledger_contiguous"] = steps == [1] + list(range(les, total + 1, les))          # logged at step 1 and every log_every_steps
        a["training_ledger"] = {"rows": len(tr), "log_every_steps": les, "first_step": steps[0], "last_step": steps[-1]}
        a["checks"]["no_nan_in_training_ledger"] = all(math.isfinite(r["train_loss"]) and math.isfinite(r["gradient_norm"]) for r in tr)
        # weight decay parameter groups: single group over all parameters (AdamW(model.parameters(), wd)) — no exclusion of bias / LayerNorm
        a["optimizer_setup"] = {"type": "AdamW", "lr": cfg["optimizer"]["lr"], "weight_decay": cfg["optimizer"]["weight_decay"], "betas": cfg["optimizer"]["betas"], "param_groups": "one group: model.parameters() — weight decay applied to every parameter incl. LayerNorm weights and biases (no exclusion)",
                                "decoupled_decay_per_step_lr_x_wd": cfg["optimizer"]["lr"] * cfg["optimizer"]["weight_decay"], "warmup_steps": cfg["warmup_steps"], "cosine_floor": cfg["cosine_floor"], "gradient_clip": cfg["gradient_clip"], "batch_size": cfg["batch_size"],
                                "train_mode_dependent_layers": "none (LayerNorm only; no Dropout / BatchNorm) → train()/eval() switching cannot change numerics"}
        # checkpoint metadata + parameter norms (CPU)
        import torch
        norms = {}
        for tag in ("best.pt", "last.pt"):
            ck = torch.load(d / tag, map_location="cpu", weights_only=False)
            pn = L.parameter_norms(ck["model"]); pn.update(step=ck["step"], best_step=ck.get("best_step"), best_epoch_0based=ck.get("best_epoch"), sha256=lib.sha256_file(d / tag))
            norms[tag] = pn
        a["checkpoints"] = norms
        a["norm_growth_best_to_last"] = {"total_l2_ratio": norms["last.pt"]["total_l2"] / norms["best.pt"]["total_l2"], "by_module_l2_ratio": {m: math.sqrt(norms["last.pt"]["module_sq_norm"][m] / norms["best.pt"]["module_sq_norm"][m]) if norms["best.pt"]["module_sq_norm"].get(m, 0) > 0 else None for m in norms["last.pt"]["module_sq_norm"]}}
        a["checks"]["best_pt_step_matches_result"] = norms["best.pt"]["step"] == res["best_step"]
        a["checks"]["last_pt_step_is_final"] = norms["last.pt"]["step"] == cfg["epochs"] * lib.TRAIN_CYCLES
        a["data"] = {"train_cycles": res["train_cycles"], "validation_cycles": res["validation_cycles"], "cache_used": res["cache_used"], "data_signature": res["signature"]["data"], "device": res["device"]}
        rep["runs"][name] = a
        fig_rows[name] = a["curve"]
        rep["runs"][name]["checks_all_ok"] = all(bool(v) for k, v in a["checks"].items() if not isinstance(v, dict)) and all(all(v.values()) for v in a["checks"].values() if isinstance(v, dict))
    rep["all_checks_ok"] = all(r["checks_all_ok"] for r in rep["runs"].values())
    # balanced_loss vs score²: the training loss is the per-sample score² (cos-lat weighted, same weights) — demonstrated on the D2 replay later; here the definition
    rep["loss_definition"] = {"balanced_loss": "Σ_c w_c Σ_grid cosφ (pred − target)² / Σ_grid cosφ — with batch 1 this is exactly the per-sample score² of the validation metric (error_balanced.balanced_loss; cos-lat weighted)",
                              "validation_score": "sqrt(Σ_c w_c Σ_cycles SSE_c / (N · Σ cosφ)) — pooled over cycles; equal to the mean of per-sample score² because every cycle has the same denominator",
                              "online_caveat": "train_loss_mean per epoch averages losses of DIFFERENT weights (online); it is not the loss of the checkpoint saved at the epoch end"}
    lib.atomic_json(out / "d2_curves.json", alib.sanitize(rep))
    _curves_figure(out, fig_rows)
    print(json.dumps({"all_checks_ok": rep["all_checks_ok"], "per_run": {k: {"best_epoch": v["summary"]["best_epoch_1based"], "last_rel_worsening": round(v["summary"]["last_relative_worsening"] * 100, 2), "near_best_n": v["summary"]["near_best_band_n"], "sustained_start": v["summary"]["sustained_worsening_start_1based"], "ups/downs": [v["summary"]["ups_after_best"], v["summary"]["downs_after_best"]], "lr_frac_at_best": round(v["summary"]["lr_at_best_fraction_of_peak"], 3), "checks": v["checks_all_ok"]} for k, v in rep["runs"].items()}}, indent=1, default=str))


def _curves_figure(out: Path, fig: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [f"{a}_s{s}" for a, s in RUNS]
    fig_, axes = plt.subplots(6, 4, figsize=(18, 20), sharex=True)
    for i, n in enumerate(names):
        c = fig[n]; e = c["epoch_1based"]; b = int(np.argmin(c["val_score"])) + 1
        ax = axes[i]
        ax[0].plot(e, c["sqrt_train_loss"], "o-", ms=3, color="tab:orange", label="√(online train loss) ≈ train score"); ax[0].plot(e, c["val_score"], "o-", ms=3, color="tab:blue", label="2021 val score"); ax[0].axvline(b, ls="--", color="gray", lw=0.8); ax[0].set_ylabel(n); ax[0].set_title(f"{n}: best e{b} {min(c['val_score']):.4f} → e30 {c['val_score'][-1]:.4f}", fontsize=9); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
        ax[1].plot(e, c["val_t2m_K"], "o-", ms=3, color="tab:red"); ax[1].set_title("2021 T2M RMSE (K)", fontsize=9); ax[1].grid(alpha=.3)
        ax[2].plot(e, c["lr"], "o-", ms=3, color="tab:green"); ax[2].set_title("LR (cosine, 200-step warmup)", fontsize=9); ax[2].grid(alpha=.3)
        ax[3].plot(e, c["grad_norm_mean"], "o-", ms=3, color="tab:purple", label="grad-norm mean"); ax[3].plot(e, c["clip_fraction"], "s-", ms=3, color="tab:brown", label="clip fraction (> 1.0)"); ax[3].set_title("gradient norm / clipping", fontsize=9); ax[3].legend(fontsize=7); ax[3].grid(alpha=.3)
    for ax in axes[-1]:
        ax.set_xlabel("epoch (4,384 steps)")
    fig_.tight_layout(); (out / "figures").mkdir(exist_ok=True); fig_.savefig(out / "figures" / "d2_curves_six_runs.png", dpi=120); plt.close(fig_)


# ---------------------------------------------------------------------------------------------
# D2 (GPU): same-checkpoint train/val replay, full-year last.pt, checkpoint-average proxy
# ---------------------------------------------------------------------------------------------
def _gpu(args):
    import torch
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd != str(args.gpu):
        raise SystemExit(f"launch with CUDA_VISIBLE_DEVICES={args.gpu} (got {cvd!r}); GPU 0/1 reserved")
    dev = lib.device_guard(); os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    return torch, torch.device("cuda:0"), dev | {"deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()), "tf32": False, "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"), "precision": "float32"}


def _load_pair(cache: Path, split: str, stamp: pd.Timestamp):
    arr = np.load(cache / split / f"{stamp:%Y%m%dT%H}.npy")
    if arr.shape != (2, 82, 121, 240) or arr.dtype != np.float32:
        raise ValueError(f"corrupt cache file {split} {stamp}")
    return arr[0], arr[1]


def stage_d2_gpu(args):
    """8 weights × (192 train + 192 val) paired samples; 4 last.pt × full 2021; checkpoint-average proxy × full 2021.  Budget check: the total
    new diagnostic forward time of this stage must stay below 2 GPU·h (it is ~0.1)."""
    out = out_dir(args); rep_dir = out / "d2_replay"; rep_dir.mkdir(exist_ok=True)
    torch, device, devrec = _gpu(args)
    g = lib.static_tensor().to(device)[None]
    lat = lib.latitude_weights(torch.zeros(1, 1, 121, 240, device=device)).double(); den = float(lat.expand(1, 1, 121, 240).sum())
    sm = lib.stratum_masks({}); S_tr = {k: torch.from_numpy(np.asarray(v, np.float32)).to(device)[None, None].double() for k, v in sm.items()}
    val_rows = lib.availability_rows("val"); tr_rows = lib.availability_rows("train")
    sel = L.diagnostic_samples([pd.Timestamp(v) for v in val_rows.valid], [pd.Timestamp(v) for v in tr_rows.valid])
    if sel["missing"]:
        raise SystemExit(f"diagnostic samples missing: {sel['missing'][:5]}")
    val_stamps = [pd.Timestamp(val_rows.valid[i]) for i in sel["val"]]; tr_stamps = [pd.Timestamp(tr_rows.valid[i]) for i in sel["train"]]
    # load the 384 pairs once (resident on device)
    xs, ys, meta = [], [], []
    for split, stamps in (("train", tr_stamps), ("val", val_stamps)):
        for t in stamps:
            bgn, tgn = _load_pair(SRC / "cache", split, t); xs.append(torch.from_numpy(bgn)[None].to(device)); ys.append(torch.from_numpy(tgn)[None].to(device)); meta.append({"split": split, "valid_time": t.isoformat(), "hour": t.hour, "sample_id": f"{split}:{t:%Y%m%dT%H}"})
    x_all = torch.cat(xs); y_all = torch.cat(ys); del xs, ys
    n = len(meta)
    CH = 4                                                                                       # chunk size (windowed attention memory: A ≈ 0.6 GB per sample)
    def sse_of(model, xb, yb):
        out = []
        with torch.inference_mode():
            for i in range(0, xb.shape[0], CH):
                xs_, ys_ = xb[i:i + CH], yb[i:i + CH]
                p = xs_ if model is None else model(xs_, g.expand(xs_.shape[0], -1, -1, -1))["analysis"]
                out.append(((p.double() - ys_.double()).square() * lat).sum((2, 3)).cpu().numpy())            # per sample [B_chunk, 82]
        return np.concatenate(out)
    def strata_of(model, xb, yb):
        out = []
        with torch.inference_mode():
            for i in range(0, xb.shape[0], CH):
                xs_, ys_ = xb[i:i + CH], yb[i:i + CH]
                err = ((xs_ if model is None else model(xs_, g.expand(xs_.shape[0], -1, -1, -1))["analysis"]).double() - ys_.double()).square() * lat
                out.append(np.stack([(err * S_tr[k]).sum((2, 3)).cpu().numpy() for k in STRA], 1))            # per sample [B_chunk, 4, 82]
        return np.concatenate(out)
    # background on the same samples (data-path sanity + reference)
    bg_sse = np.concatenate([sse_of(None, x_all[:192], y_all[:192]), sse_of(None, x_all[192:], y_all[192:])])
    np.savez(rep_dir / "background_384.npz", sse=bg_sse, sample_id=np.asarray([m["sample_id"] for m in meta]), split=np.asarray([0 if m["split"] == "train" else 1 for m in meta]))
    def build(arm, seed, ckpt_path):
        m = lib.make_model(arm, seed).to(device); ck = torch.load(ckpt_path, map_location="cpu", weights_only=False); m.load_state_dict(ck["model"], strict=True); m.eval()
        return m, {"step": ck["step"], "best_step": ck.get("best_step"), "best_epoch_0based": ck.get("best_epoch"), "sha256": lib.sha256_file(ckpt_path), "ckpt": rel(ckpt_path)}
    ledger = {"generated": now(), "git": git_head(), "device": devrec, "sample_rule": sel["rule"], "n_val": sel["n_val"], "n_train": sel["n_train"], "den": den, "strata_den": {k: float((lat * v).sum()) for k, v in S_tr.items()},
              "settings": "FP32, TF32 off, deterministic algorithms (warn_only), eval + inference_mode, batch 192 resident input, compact-cache inputs; weights read-only", "weights": {}, "timing": {}}
    t_all0 = time.time(); budget = {"replay_384_s": 0.0, "last_year_s": 0.0, "avg_proxy_s": 0.0}
    wts = [("A", 42), ("A", 43), ("S", 42), ("S", 43)]
    for arm, seed in wts:
        for tag in ("best.pt", "last.pt"):
            name = f"{arm}_s{seed}_{tag[:-3]}"; t0 = time.time()
            if (rep_dir / f"{name}_384.npz").exists() and not args.force:
                ledger["weights"][name] = {"skipped_existing": str(rep_dir / f"{name}_384.npz")}; continue
            m, info = build(arm, seed, run_path(arm, seed) / tag)
            sse = np.concatenate([sse_of(m, x_all[:192], y_all[:192]), sse_of(m, x_all[192:], y_all[192:])])
            st = strata_of(m, x_all[192:], y_all[192:])
            torch.cuda.synchronize(); dt = time.time() - t0; budget["replay_384_s"] += dt
            np.savez(rep_dir / f"{name}_384.npz", sse=sse, strata_sse=st, sample_id=np.asarray([m_["sample_id"] for m_ in meta]), split=np.asarray([0 if m_["split"] == "train" else 1 for m_ in meta]), hours=np.asarray([m_["hour"] for m_ in meta]))
            ledger["weights"][name] = {**info, "seconds": dt, "sse_sha256": hashlib.sha256(sse.tobytes()).hexdigest()}
            log(f"D2 replay {name}: {dt:.1f}s")
    # ---- full-year last.pt × 4 (+ the mother best per-cycle files are reused for 'best') ------------------------------------------------------
    val_times = [pd.Timestamp(v) for v in val_rows.valid]
    xs = []; 
    for t in val_times:
        bgn, tgn = _load_pair(SRC / "cache", "val", t); xs.append((torch.from_numpy(bgn)[None].to(device), torch.from_numpy(tgn)[None].to(device)))
    path = rep_dir / "last_year_per_cycle.jsonl"
    with path.open("w") as f:
        f.write(json.dumps({"kind": "header", "format_version": 2, "generated": now(), "git": git_head(), "device": devrec, "n_cycles": len(val_times), "weights": {f"{a}_s{s}_last": None for a, s in wts},
                            "signatures": {"static_standardized_sha256": lib.static_sha(), "data_signature_val": json.loads((SRC / "preparation.json").read_text())["signatures"]["val"]}, "strata_den": {k: float((lat * v).sum()) for k, v in S_tr.items()}}) + "\n")
        acc = {f"{a}_s{s}_last": np.zeros((len(val_times), 82)) for a, s in wts}; acc_st = {f"{a}_s{s}_last": np.zeros((len(val_times), 4, 82)) for a, s in wts}
        models = {}
        for arm, seed in wts:
            m, info = build(arm, seed, run_path(arm, seed) / "last.pt"); models[f"{arm}_s{seed}_last"] = m
            f.write(json.dumps({"kind": "weight", "name": f"{arm}_s{seed}_last", **info}) + "\n")
        t0 = time.time()
        for i, t in enumerate(val_times):
            x, y = xs[i]; rec = {"kind": "record", "valid_time": t.isoformat(), "hour": t.hour, "index": i, "den": den, "models": {}}
            for k, m in models.items():
                with torch.inference_mode():
                    err = (m(x, g)["analysis"].double() - y.double()).square() * lat
                    sse = err.sum((0, 2, 3)).cpu().numpy(); st = np.stack([(err * S_tr[kk]).sum((0, 2, 3)).cpu().numpy() for kk in STRA], 0)
                acc[k][i] = sse; acc_st[k][i] = st; rec["models"][k] = {"sse": sse.tolist(), "strata": {kk: st[j].tolist() for j, kk in enumerate(STRA)}}
            f.write(json.dumps(rec) + "\n")
        torch.cuda.synchronize(); budget["last_year_s"] = time.time() - t0
    for k in acc:
        np.savez(rep_dir / f"{k}_year.npz", sse=acc[k], strata_sse=acc_st[k], valid_time=np.asarray([t.isoformat() for t in val_times]), hours=np.asarray([t.hour for t in val_times]))
    log(f"D2 last-year replay: {budget['last_year_s']:.1f}s")
    # ---- checkpoint-average (Polyak / EMA-style proxy) ending at the best step: trailing 3 / 5 saved step checkpoints, full 2021 -------------
    avg_rows = {}
    for arm, seed in wts:
        res = json.loads((run_path(arm, seed) / "result.json").read_text()); best_step = res["best_step"]
        steps = sorted(int(p.stem.split("_")[1]) for p in run_path(arm, seed).glob("step_*.pt") if int(p.stem.split("_")[1]) <= best_step)
        for k in (3, 5):
            use = steps[-k:]; m = lib.make_model(arm, seed).to(device); sd = None; shas = []
            for stp in use:
                ck = torch.load(run_path(arm, seed) / f"step_{stp}.pt", map_location="cpu", weights_only=False); shas.append(lib.sha256_file(run_path(arm, seed) / f"step_{stp}.pt"))
                sd = {kk: v.clone().double() if sd is None else sd[kk] + v.double() for kk, v in ck["model"].items()}
            m.load_state_dict({kk: (v / len(use)).float() for kk, v in sd.items()}, strict=True); m.eval(); del sd
            t0 = time.time(); sse = []; st = []
            with torch.inference_mode():
                for x, y in xs:
                    err = (m(x, g)["analysis"].double() - y.double()).square() * lat; sse.append(err.sum((0, 2, 3)).cpu().numpy()); st.append(np.stack([(err * S_tr[kk]).sum((0, 2, 3)).cpu().numpy() for kk in STRA], 0))
            torch.cuda.synchronize(); dt = time.time() - t0; budget["avg_proxy_s"] += dt
            sse = np.asarray(sse); st = np.asarray(st)
            np.savez(rep_dir / f"{arm}_s{seed}_avg{k}_year.npz", sse=sse, strata_sse=st, valid_time=np.asarray([t.isoformat() for t in val_times]), hours=np.asarray([t.hour for t in val_times]))
            sc = float(np.sqrt((sse.sum(0) / (len(sse) * den) * np.asarray(lib.loss_statistics()["loss_weights"])).sum()))
            avg_rows[f"{arm}_s{seed}_avg{k}"] = {"steps": use, "step_sha256": shas, "score_2021": sc, "seconds": dt, "rule": f"uniform average of the {k} saved step checkpoints (every 2000 steps) with step ≤ best_step ({best_step}); a Polyak/EMA-style proxy, not a trained EMA"}
            log(f"D2 avg{k} {arm}_s{seed}: steps {use} score {sc:.6f} ({dt:.1f}s)")
    ledger["timing"] = budget
    prior_384 = [json.loads((rep_dir / "d2_replay_ledger_384.json").read_text())] if (rep_dir / "d2_replay_ledger_384.json").exists() else []
    ledger["gpu_hours_total"] = (sum(budget.values()) + sum(v.get("seconds", 0.0) for v in (prior_384[0]["weights"].values() if prior_384 else ledger["weights"].values()))) / 3600
    ledger["gpu_hours_note"] = "sum of this run's forward timers (384-sample replays + last.pt full year + checkpoint-average proxies); when 384 npz were reused, their earlier timers are taken from d2_replay_ledger_384.json"
    ledger["budget_ok"] = ledger["gpu_hours_total"] <= 2.0
    ledger["checkpoint_average_proxy"] = avg_rows
    ledger["wall_seconds_total"] = time.time() - t_all0
    lib.atomic_json(rep_dir / "d2_replay_ledger.json", alib.sanitize(ledger))
    print(json.dumps({k: ledger[k] for k in ("gpu_hours_total", "budget_ok", "timing")} | {"avg_proxy_scores": {k: round(v["score_2021"], 6) for k, v in avg_rows.items()}}, indent=1))


# ---------------------------------------------------------------------------------------------
# D2 (CPU): analysis
# ---------------------------------------------------------------------------------------------
def _score2(sse, w, den=1.0):
    w = np.asarray(w, np.float64); return float((np.asarray(sse, np.float64).sum(0) / (len(sse) * den) * w).sum())


def stage_d2_analysis(args):
    out = out_dir(args); rep_dir = out / "d2_replay"; w = np.asarray(lib.loss_statistics()["loss_weights"])
    input_std = np.asarray(json.loads(lib.NORMALIZATION.read_text())["input_std"])
    led = json.loads((rep_dir / "d2_replay_ledger.json").read_text()); den = led["den"]; cur_ = json.loads((out / "d2_curves.json").read_text())
    rep = {"generated": now(), "git": git_head(), "sample_rule": led["sample_rule"], "n_val": led["n_val"], "n_train": led["n_train"], "gpu_hours_total": led["gpu_hours_total"], "budget_ok": led["budget_ok"], "per_weight_pair": {}, "A_vs_S": {}}
    Z = {}
    for arm in ("A", "S"):
        for seed in (42, 43):
            for tag in ("best", "last"):
                Z[(arm, seed, tag)] = np.load(rep_dir / f"{arm}_s{seed}_{tag}_384.npz")
    split = Z[("A", 42, "best")]["split"]; hours = Z[("A", 42, "best")]["hours"]; vi = split == 1; ti = split == 0
    ids_ok = all(np.array_equal(Z[("A", 42, "best")]["sample_id"], z["sample_id"]) for z in Z.values())
    rep["same_samples_all_weights"] = bool(ids_ok)
    bg = np.load(rep_dir / "background_384.npz")["sse"]
    def phys(sse, c):
        mse = np.asarray(sse, np.float64).mean(0) / den; return float(np.sqrt(mse[c]) * input_std[c])
    for arm in ("A", "S"):
        for seed in (42, 43):
            b, l = Z[(arm, seed, "best")], Z[(arm, seed, "last")]
            d = L.deltas(b["sse"][ti], l["sse"][ti], b["sse"][vi], l["sse"][vi], w, den)
            # train−val gap at the same checkpoint (score), and physical key channels on the val subset
            gaps = {"best": math.sqrt(_score2(b["sse"][ti], w, den)) - math.sqrt(_score2(b["sse"][vi], w, den)), "last": math.sqrt(_score2(l["sse"][ti], w, den)) - math.sqrt(_score2(l["sse"][vi], w, den))}
            ch = {c: {"best": phys(b["sse"][vi], CHANNELS.index(c)), "last": phys(l["sse"][vi], CHANNELS.index(c)), "rel": phys(l["sse"][vi], CHANNELS.index(c)) / phys(b["sse"][vi], CHANNELS.index(c)) - 1} for c in ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure", "geopotential@500hPa", "vertical_velocity@850hPa", "vertical_velocity@700hPa", "temperature@850hPa")}
            det = L.group_channel_deterioration(b["sse"][vi], l["sse"][vi], w, GROUPS, CHANNELS, den)
            det_tr = L.group_channel_deterioration(b["sse"][ti], l["sse"][ti], w, GROUPS, CHANNELS, den)
            # phase / strata on the val subset (192): shares by sample count / area
            ph_b = {f"{h:02d}Z": b["sse"][vi][hours[vi] == h] for h in L.PHASES}; ph_l = {f"{h:02d}Z": l["sse"][vi][hours[vi] == h] for h in L.PHASES}
            part = L.partition_delta(ph_b, ph_l, {f"{h:02d}Z": 1 / 4 for h in L.PHASES}, w, den)
            sd = led["strata_den"]; st_shares = {"land": sd["land"] / den, "ocean": sd["ocean"] / den, "high_terrain": sd["high_terrain"] / den, "low_terrain": sd["low_terrain"] / den}
            st_b = {k: b["strata_sse"][:, j] / sd[k] * den for j, k in enumerate(STRA)}; st_l = {k: l["strata_sse"][:, j] / sd[k] * den for j, k in enumerate(STRA)}   # rescale the stratum SSE to the global denominator
            part_st = L.partition_delta(st_b, st_l, st_shares, w, den)
            rep["per_weight_pair"][f"{arm}_s{seed}"] = {"deltas": d, "train_minus_val_score_gap_same_checkpoint": gaps, "val_subset_key_channels_physical": ch, "val_subset_deterioration": det, "train_subset_deterioration": det_tr,
                                                        "val_subset_by_phase": part, "val_subset_by_stratum": part_st, "background_val_subset_score": math.sqrt(_score2(bg[vi], w, den)), "background_train_subset_score": math.sqrt(_score2(bg[ti], w, den))}
    # ---- full-year best vs last (best per-cycle from the mother evaluation, last from the replay) ---------------------------------------------
    fy = {}
    for arm in ("A", "S"):
        for seed in (42, 43):
            name = f"{arm}_s{seed}"; best_rec = {r["valid_time"]: r for r in alib.load_jsonl(SRC / "evaluation" / f"per_cycle_{name}.jsonl")}
            z = np.load(rep_dir / f"{name}_last_year.npz"); times = list(z["valid_time"]); hours_y = z["hours"]
            sse_b = np.asarray([best_rec[t]["sse"] for t in times]); sse_l = z["sse"]
            st_b = np.asarray([[best_rec[t]["strata"][k]["sse"] for k in STRA] for t in times]); st_l = z["strata_sse"]
            det = L.group_channel_deterioration(sse_b, sse_l, w, GROUPS, CHANNELS, den)
            ph_sh = {f"{h:02d}Z": float((hours_y == h).mean()) for h in L.PHASES}
            part = L.partition_delta({f"{h:02d}Z": sse_b[hours_y == h] for h in L.PHASES}, {f"{h:02d}Z": sse_l[hours_y == h] for h in L.PHASES}, ph_sh, w, den)
            sd = led["strata_den"]
            part_st = L.partition_delta({k: st_b[:, j] / sd[k] * den for j, k in enumerate(STRA)}, {k: st_l[:, j] / sd[k] * den for j, k in enumerate(STRA)}, {k: sd[k] / den for k in STRA}, w, den)
            score_b = math.sqrt(_score2(sse_b, w, den)); score_l = math.sqrt(_score2(sse_l, w, den))
            # per pressure level (6 vars pooled) deterioration
            lvl = {}
            for li, p in enumerate(PRESSURE):
                ix = [4 + v * 13 + li for v in range(6)]; mse_b = sse_b.sum(0) / (len(sse_b) * den); mse_l = sse_l.sum(0) / (len(sse_l) * den)
                lvl[str(p)] = {"best": float(np.sqrt((mse_b[ix] * w[ix]).sum())), "last": float(np.sqrt((mse_l[ix] * w[ix]).sum())), "rel": float(np.sqrt((mse_l[ix] * w[ix]).sum() / (mse_b[ix] * w[ix]).sum()) - 1)}
            fy[name] = {"score_best": score_b, "score_last": score_l, "score2_best": score_b ** 2, "score2_last": score_l ** 2, "delta_score2_last_minus_best": score_l ** 2 - score_b ** 2, "relative_score_worsening": score_l / score_b - 1,
                        "deterioration": det, "by_phase": part, "by_stratum": part_st, "by_pressure_level": lvl, "physical_key": {c: {"best": float(np.sqrt(sse_b.sum(0)[CHANNELS.index(c)] / (len(sse_b) * den)) * input_std[CHANNELS.index(c)]), "last": float(np.sqrt(sse_l.sum(0)[CHANNELS.index(c)] / (len(sse_l) * den)) * input_std[CHANNELS.index(c)])} for c in ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure", "geopotential@500hPa", "vertical_velocity@850hPa")}}
    rep["full_year_best_vs_last"] = fy
    # two-seed means of the full-year deterioration shares
    rep["full_year_two_seed_mean"] = {arm: {"delta_score2": float(np.mean([fy[f"{arm}_s{s}"]["delta_score2_last_minus_best"] for s in (42, 43)])), "relative_score_worsening": float(np.mean([fy[f"{arm}_s{s}"]["relative_score_worsening"] for s in (42, 43)])),
                                              "group_share_of_delta": {g: float(np.mean([fy[f"{arm}_s{s}"]["deterioration"]["group_share_of_delta"][g] for s in (42, 43)])) for g in fy[f"{arm}_s42"]["deterioration"]["group_share_of_delta"]},
                                              "phase_contribution_share": {k: float(np.mean([fy[f"{arm}_s{s}"]["by_phase"]["parts"][k]["contribution"] for s in (42, 43)]) / np.mean([fy[f"{arm}_s{s}"]["delta_score2_last_minus_best"] for s in (42, 43)])) for k in fy[f"{arm}_s42"]["by_phase"]["parts"]},
                                              "stratum_contribution_share": {k: float(np.mean([fy[f"{arm}_s{s}"]["by_stratum"]["parts"][k]["contribution"] for s in (42, 43)]) / np.mean([fy[f"{arm}_s{s}"]["delta_score2_last_minus_best"] for s in (42, 43)])) for k in fy[f"{arm}_s42"]["by_stratum"]["parts"]}} for arm in ("A", "S")}
    # ---- A vs S on the same samples at best and at last (gap) -----------------------------------------------------------------------------------------------------
    av = {}
    for seed in (42, 43):
        for tag in ("best", "last"):
            a, s_ = Z[("A", seed, tag)], Z[("S", seed, tag)]
            av[f"s{seed}_{tag}"] = {"val_192_score2_A_minus_S": _score2(a["sse"][vi], w, den) - _score2(s_["sse"][vi], w, den), "train_192_score2_A_minus_S": _score2(a["sse"][ti], w, den) - _score2(s_["sse"][ti], w, den)}
    rep["A_vs_S"] = av
    # ---- checkpoint-average proxy vs the single best -------------------------------------------------------------------------------------------------------------
    avg = {}
    for k, v in led["checkpoint_average_proxy"].items():
        arm, seed = k.split("_s")[0], int(k.split("_s")[1].split("_")[0]); name = f"{arm}_s{seed}"
        best_score = fy[name]["score_best"]
        z = np.load(rep_dir / f"{k}_year.npz"); wu = Z[(arm, seed, "best")]
        # U10 / V10 group RMSE (single channels) for the wind-protection check
        mse = z["sse"].sum(0) / (len(z["sse"]) * den)
        best_rec = {r["valid_time"]: r for r in alib.load_jsonl(SRC / "evaluation" / f"per_cycle_{name}.jsonl")}; sse_b = np.asarray([best_rec[t]["sse"] for t in z["valid_time"]]); mse_b = sse_b.sum(0) / (len(sse_b) * den)
        avg[k] = {**v, "single_best_score_2021": best_score, "relative_vs_single_best": v["score_2021"] / best_score - 1, "u10_rel_vs_single_best": math.sqrt(mse[0] / mse_b[0]) - 1, "v10_rel_vs_single_best": math.sqrt(mse[1] / mse_b[1]) - 1,
                  "t2m_K": float(np.sqrt(mse[2]) * input_std[2]), "t2m_best_K": fy[name]["physical_key"]["2m_temperature"]["best"]}
    rep["checkpoint_average_proxy"] = avg
    # ---- hypothesis evidence (numbers from above; wording is the report's) -------------------------------------------------------------------------------------
    A42, A43, S42, S43 = (rep["per_weight_pair"][k] for k in ("A_s42", "A_s43", "S_s42", "S_s43"))
    rep["hypothesis_evidence"] = {
        "overfitting_signature": {"A_train_loss_monotone_decreasing_while_val_worsens": [rep_["summary"]["train_loss_monotone_decreasing"] for rep_ in [json.loads((out / "d2_curves.json").read_text())["runs"][k] for k in ("A_s42", "A_s43")]],
                                  "A_delta_train_score2_best_to_last": [A42["deltas"]["score2"]["delta_train_last_minus_best"], A43["deltas"]["score2"]["delta_train_last_minus_best"]], "S_delta_train_score2": [S42["deltas"]["score2"]["delta_train_last_minus_best"], S43["deltas"]["score2"]["delta_train_last_minus_best"]],
                                  "A_delta_val_score2": [A42["deltas"]["score2"]["delta_val_last_minus_best"], A43["deltas"]["score2"]["delta_val_last_minus_best"]], "S_delta_val_score2": [S42["deltas"]["score2"]["delta_val_last_minus_best"], S43["deltas"]["score2"]["delta_val_last_minus_best"]],
                                  "A_delta_gap": [A42["deltas"]["score2"]["delta_gap"], A43["deltas"]["score2"]["delta_gap"]], "S_delta_gap": [S42["deltas"]["score2"]["delta_gap"], S43["deltas"]["score2"]["delta_gap"]]},
        "lr_schedule": {"lr_fraction_of_peak_at_best": {"A": [cur_["runs"][k]["summary"]["lr_at_best_fraction_of_peak"] for k in ("A_s42", "A_s43")], "S": [cur_["runs"][k]["summary"]["lr_at_best_fraction_of_peak"] for k in ("S_s42", "S_s43")]},
                        "val_worsens_while_lr_decays": "A: from e11 (lr 72 % of peak) to e30 (5 %) the 2021 score rises monotonically in trend → the cosine decay does not rescue the validation error"},
        "regularisation": {"weight_decay_all_params": 0.01, "clip_fraction_first_best_last": {a: [cur_["runs"][f"{a}_s{s_}"]["summary"]["clip_fraction_first_best_last"] for s_ in (42, 43)] for a in ("A", "S")},
                           "param_l2_growth_best_to_last": {k: cur_["runs"][k]["norm_growth_best_to_last"]["total_l2_ratio"] for k in ("A_s42", "A_s43", "S_s42", "S_s43")}},
        "variable_imbalance": {"A_group_share_of_full_year_delta": rep["full_year_two_seed_mean"]["A"]["group_share_of_delta"], "S_group_share": rep["full_year_two_seed_mean"]["S"]["group_share_of_delta"]},
        "spatial": {"A_stratum_contribution_share_full_year": rep["full_year_two_seed_mean"]["A"]["stratum_contribution_share"], "A_phase_contribution_share_full_year": rep["full_year_two_seed_mean"]["A"]["phase_contribution_share"], "A_val_subset_by_stratum": {k: v["val_subset_by_stratum"]["parts"] for k, v in (("A_s42", A42), ("A_s43", A43))}},
        "year_shift": {"train_minus_val_gap_at_best_score": {"A": [A42["train_minus_val_score_gap_same_checkpoint"]["best"], A43["train_minus_val_score_gap_same_checkpoint"]["best"]], "S": [S42["train_minus_val_score_gap_same_checkpoint"]["best"], S43["train_minus_val_score_gap_same_checkpoint"]["best"]]},
                       "train_minus_val_gap_at_last_score": {"A": [A42["train_minus_val_score_gap_same_checkpoint"]["last"], A43["train_minus_val_score_gap_same_checkpoint"]["last"]], "S": [S42["train_minus_val_score_gap_same_checkpoint"]["last"], S43["train_minus_val_score_gap_same_checkpoint"]["last"]]},
                       "note": "train samples (2018–2020) are in-sample; the gap mixes memorisation and any year/distribution shift and cannot separate them without an unseen year"},
        "implementation": {"all_ledger_checks_ok": cur_["all_checks_ok"]}}
    lib.atomic_json(out / "d2_analysis.json", alib.sanitize(rep))
    print(json.dumps({"same_samples": ids_ok, "gpu_hours_total": led["gpu_hours_total"], "A_delta_val_score2": rep["hypothesis_evidence"]["overfitting_signature"]["A_delta_val_score2"], "A_delta_train_score2": rep["hypothesis_evidence"]["overfitting_signature"]["A_delta_train_score2_best_to_last"],
                      "A_delta_gap": rep["hypothesis_evidence"]["overfitting_signature"]["A_delta_gap"], "S_delta_gap": rep["hypothesis_evidence"]["overfitting_signature"]["S_delta_gap"],
                      "full_year_A_group_share": {k: round(v, 3) for k, v in rep["full_year_two_seed_mean"]["A"]["group_share_of_delta"].items()}, "full_year_A_phase_share": {k: round(v, 3) for k, v in rep["full_year_two_seed_mean"]["A"]["phase_contribution_share"].items()},
                      "full_year_A_stratum_share": {k: round(v, 3) for k, v in rep["full_year_two_seed_mean"]["A"]["stratum_contribution_share"].items()}, "avg_proxy": {k: round(v["relative_vs_single_best"] * 100, 3) for k, v in avg.items()}}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# D3: early-stopping replay
# ---------------------------------------------------------------------------------------------
def stage_d3(args):
    out = out_dir(args)
    cur = json.loads((out / "d2_curves.json").read_text())
    rep = {"generated": now(), "git": git_head(), "definition": "post-hoc replay on the RECORDED per-epoch 2021 scores with the original 30-epoch LR sequence: read epochs in order, improve = score < best − min_delta (ties keep the earlier weights), stop after `patience` consecutive non-improving epochs, restore the best seen; NOT a retraining and NOT evidence of better generalisation", "runs": {}}
    for name, r in cur["runs"].items():
        c = r["curve"]; sc = c["val_score"]
        rep["runs"][name] = {"best_epoch_full_run": r["summary"]["best_epoch_1based"], "best_score_full_run": min(sc),
                             "patience_3": L.early_stopping_replay(sc, 3), "patience_5": L.early_stopping_replay(sc, 5),
                             "fixed_epochs": [{**row, "t2m_K": row["t2m_K"]} for row in L.fixed_epoch_replay(c)], "steps_per_epoch": lib.TRAIN_CYCLES}
        for p in ("patience_3", "patience_5"):
            e = rep["runs"][name][p]; e["steps_used"] = e["epochs_run"] * lib.TRAIN_CYCLES; e["steps_total"] = e["epochs_total"] * lib.TRAIN_CYCLES; e["steps_saved_fraction"] = 1 - e["steps_used"] / e["steps_total"]
            e["restored_t2m_K"] = c["val_t2m_K"][e["restore_epoch_1based"] - 1]; e["premature"] = e["restored_score"] > min(sc)      # stopped before the true best of the full run
    A = {k: rep["runs"][k] for k in ("A_s42", "A_s43")}
    rep["plan_expectation_A_patience3"] = {"s42_stop_restore": [A["A_s42"]["patience_3"]["stop_epoch_1based"], A["A_s42"]["patience_3"]["restore_epoch_1based"]], "s43_stop_restore": [A["A_s43"]["patience_3"]["stop_epoch_1based"], A["A_s43"]["patience_3"]["restore_epoch_1based"]],
                                           "expected": {"s42": [14, 11], "s43": [13, 10]}, "matches": [A["A_s42"]["patience_3"]["stop_epoch_1based"], A["A_s42"]["patience_3"]["restore_epoch_1based"]] == [14, 11] and [A["A_s43"]["patience_3"]["stop_epoch_1based"], A["A_s43"]["patience_3"]["restore_epoch_1based"]] == [13, 10]}
    rep["premature_stops"] = {k: {"patience_3": rep["runs"][k]["patience_3"]["premature"], "patience_5": rep["runs"][k]["patience_5"]["premature"]} for k in rep["runs"]}
    rep["caveat"] = "same validation year used for selection and for this replay; a 15-epoch cosine re-schedule is a different training trajectory from the first 15 epochs of the 30-epoch schedule"
    lib.atomic_json(out / "d3_early_stopping.json", alib.sanitize(rep))
    print(json.dumps({k: {"p3": [v["patience_3"]["stop_epoch_1based"], v["patience_3"]["restore_epoch_1based"], round(v["patience_3"]["restored_score"], 6), "saved", round(v["patience_3"]["steps_saved_fraction"], 3)], "p5": [v["patience_5"]["stop_epoch_1based"], v["patience_5"]["restore_epoch_1based"], "premature", v["patience_5"]["premature"]],
                      "fixed": {row["epoch_1based"]: round(row["relative_to_full_best"] * 100, 3) for row in v["fixed_epochs"]}} for k, v in rep["runs"].items()} | {"plan_expectation_matches": rep["plan_expectation_A_patience3"]["matches"]}, indent=1, default=str))


# ---------------------------------------------------------------------------------------------
# D4: mitigation plan (design + cost only)
# ---------------------------------------------------------------------------------------------
def stage_d4(args):
    out = out_dir(args)
    cur = json.loads((out / "d2_curves.json").read_text()); an = json.loads((out / "d2_analysis.json").read_text()); d3 = json.loads((out / "d3_early_stopping.json").read_text())
    lit_p = out / "d1_literature" / "d1_papers.json"
    lit = json.loads(lit_p.read_text()) if lit_p.exists() else []
    epoch_s = {k: float(np.mean(v["curve"]["epoch_wall_s"])) for k, v in cur["runs"].items()}
    h_per_epoch = {k: epoch_s[k] / 3600 for k in epoch_s}
    A_best = {s: cur["runs"][f"A_s{s}"]["summary"]["best_score"] for s in (42, 43)}
    plan = {"generated": now(), "git": git_head(), "measured_epoch_hours": h_per_epoch, "original_best_A": A_best,
            "gates": {"benefit": "2021 full-year score of the intervention (same selection metric) at least 0.10 % below the original A best of the same seed (s42: ≤ 0.798824)", "wind_protection": "U10 and V10 group RMSE not worse than the original A best by more than 0.5 % (the A-vs-S cost is already +1.08 %; the intervention must not enlarge it)",
                      "tail_stability": "last-epoch score within 0.3 % of the run's best (A: currently +1.6–1.7 %)", "report_separately": ["best accuracy", "tail stability", "cost (GPU·h)", "wind cost vs S"], "control": "the original A best checkpoints (s42 0.799623 / s43 0.799923) are the strong control; a run 'wins' only on the gates above, never on last-epoch improvement alone"},
            "interventions": []}
    # (1) early stopping rule on the EXISTING recipe — no training
    plan["interventions"].append({"id": "ES", "name": "early stopping (patience 3) on the existing 30-epoch recipe", "needs_training": False, "evidence": "D3 replay: A s42 stops at e14 / restores e11, s43 stops at e13 / restores e10; S/T/P not stopped prematurely (patience 3 and 5)",
                                  "effect": "removes the late degradation at zero cost; does NOT change the best checkpoint (same weights as the registered candidate)", "gpu_hours": 0.0, "recommendation": "adopt as the default rule for any future run of this recipe (and already satisfied by the registered best.pt)"})
    # (2) 15-epoch cosine re-schedule (single factor: schedule length)
    plan["interventions"].append({"id": "COS15", "name": "cosine schedule compressed to 15 epochs (LR floor at epoch 15; different from the first 15 epochs of the 30-epoch schedule, where LR is still ~50 % of peak at e15)", "needs_training": True, "single_factor": "schedule length 30 → 15 epochs (everything else unchanged)",
                                  "hypothesis": "A's validation optimum (e10–11) is reached while LR is still 72 % of peak and the remaining decay (e12–30) never recovers; a schedule that decays fully around the optimum may settle at a lower validation error, and the overfitting tail is cut by construction",
                                  "design": {"A_s42": {"epochs": 15, "steps": 15 * lib.TRAIN_CYCLES}, "then": "s43 only if the s42 gates pass; optionally S s42 as a control (S is not yet at its optimum at e15: S best at e23–24, so S would need its own schedule — not part of this single-factor test)"},
                                  "gpu_hours": {"A_s42": 15 * h_per_epoch["A_s42"], "A_s43_if_gate_passes": 15 * h_per_epoch["A_s43"]}, "expected": "tail stability by construction; best-score gain uncertain (0 to ~0.5 %)", "side_effects": "if the optimum needs more steps, the best score may be slightly worse; must be compared against the strong control at equal metric"})
    # (3) DropPath (stochastic depth) on the windowed blocks — masks shared across levels per sample
    plan["interventions"].append({"id": "DP", "name": "DropPath (stochastic depth) in the ArchesPair blocks, rate 0.1 linearly scaled with block depth, 30-epoch recipe", "needs_training": True, "single_factor": "+ DropPath 0.1 (everything else unchanged)",
                                  "mask_rule": "one Bernoulli mask per SAMPLE shared across the 13 pressure levels, H, W and the feature dimension: drawn with shape [B, 1, 1, 1, 1] in the [B, L, H, W, d] layout BEFORE the horizontal attention folds the level axis into the batch; the unfolded (B·L) batch is never treated as independent samples (that would be a different, wrong regulariser)",
                                  "hypothesis": "the attention/MLP blocks co-adapt to the 4,384-sample training set; stochastic depth is the standard transformer regulariser (Swin / Pangu use 0.2 with wd 3e-6) and was reported to reduce overfitting in deep networks (Huang et al. 2016)",
                                  "design": {"A_s42": {"epochs": 30, "drop_path": 0.1}, "then": "s43 if gates pass"}, "gpu_hours": {"A_s42": 30 * h_per_epoch["A_s42"], "A_s43_if_gate_passes": 30 * h_per_epoch["A_s43"]}, "expected": "reduces late degradation; best-score gain plausible but uncertain (literature: test-error gains on CIFAR/ImageNet; no NC evidence)", "side_effects": "slower convergence (best may move to a later epoch); interaction with the zero-initialised head is benign (masks apply inside blocks, not the head)"})
    # (4) stronger weight decay — costed, not recommended as a first single factor
    plan["interventions"].append({"id": "WD", "name": "weight decay 0.01 → 0.05 (ArchesWeather paper value), 30-epoch recipe", "needs_training": True, "single_factor": "AdamW weight decay ×5", "gpu_hours": {"A_s42": 30 * h_per_epoch["A_s42"]},
                                  "evidence": "ArchesWeather (Couairon et al. 2024, §2.4 / App. A.1) trains with wd 0.05, batch 4; our cumulative decoupled decay per sample is ~11× weaker; AdamW (Loshchilov & Hutter 2019) shows the optimal wd shrinks as the number of updates grows — our 131k updates argue against a large increase", "expected": "unclear; risk of under-fitting the 4.2 M model", "rank": 4})
    # (5) EMA proxy evidence (no training)
    avg = an.get("checkpoint_average_proxy", {})
    plan["interventions"].append({"id": "EMA", "name": "weight EMA (or checkpoint averaging) during training", "needs_training": "EMA needs the training loop; the Polyak-style proxy below used existing checkpoints only", "proxy_result": {k: {"relative_vs_single_best": v["relative_vs_single_best"], "u10_rel": v["u10_rel_vs_single_best"], "v10_rel": v["v10_rel_vs_single_best"]} for k, v in avg.items()},
                                  "evidence": "Morales-Brotons et al. 2024 (TMLR): EMA gives consistent gains but 'peaks then deteriorates' as the LR decays; LayerNorm-only models avoid the BN caveat", "gpu_hours": 0.0, "rank": 2})
    plan["recommendation"] = {"needs_extra_training": True, "first_screen": "COS15 on A s42 (2.2 GPU·h) — the cheapest single-factor test with a mechanistic rationale (LR still 72 % of peak at A's optimum)", "second": "DropPath 0.1 on A s42 (4.4 GPU·h) only if COS15 fails the gates or as the complementary regulariser",
                              "budget_s42_screen_both": 15 * h_per_epoch["A_s42"] + 30 * h_per_epoch["A_s42"], "budget_with_s43_confirmation": 15 * h_per_epoch["A_s42"] + 30 * h_per_epoch["A_s42"] + (15 + 30) * h_per_epoch["A_s43"],
                              "not_recommended_now": "weight decay ×5 (uncertain, ArchesWeather's wd pairs with batch 4 and 300k steps); more epochs (A already overfits)", "stop_rule": "if neither COS15 nor DP passes the benefit gate on s42, keep the registered A best.pt + early stopping and move to Phase 1B"}
    lit_ids = [p.get("arxiv_id") or p.get("doi") for p in lit if isinstance(p, dict)]
    plan["literature_refs"] = {"n_verified": sum(1 for p in lit if isinstance(p, dict) and p.get("verified")), "ids": lit_ids, "file": rel(lit_p) if lit_p.exists() else None}
    lib.atomic_json(out / "d4_plan.json", alib.sanitize(plan))
    print(json.dumps({"epoch_hours": {k: round(v, 3) for k, v in h_per_epoch.items()}, "budget_s42_both": round(plan["recommendation"]["budget_s42_screen_both"], 2), "budget_with_s43": round(plan["recommendation"]["budget_with_s43_confirmation"], 2), "first": plan["recommendation"]["first_screen"]}, indent=1))


STAGES = {"d2_curves": stage_d2_curves, "d2_gpu": stage_d2_gpu, "d2_analysis": stage_d2_analysis, "d3": stage_d3, "d4": stage_d4}

# ---------------------------------------------------------------------------------------------
# report tables + figures (rendered from the JSON artefacts)
# ---------------------------------------------------------------------------------------------
def stage_report(args):
    out = out_dir(args)
    J = lambda n: json.loads((out / n).read_text()) if (out / n).exists() else None  # noqa: E731
    cur, an, d3, d4, led = J("d2_curves.json"), J("d2_analysis.json"), J("d3_early_stopping.json"), J("d4_plan.json"), J("d2_replay/d2_replay_ledger.json")
    r1 = J("r1_fixed_direction_anchors.json"); r2 = J("r2_rebuild_identity.json"); r3 = J("r3r4_corrections.json"); sh = J("f7_shadow_decision.json")
    o = []; P = o.append
    P(f"# Phase 1A.2 ｜ phase1a_2_nc_fix_overfit ｜ 机器表格（脚本生成 {now()}）\n\n母实验 `outputs/phase1a_nc_selection/20261219/` 与 phase1a_1 `outputs/phase1a_1_nc_audit/20261220/` 只读 ｜ 计划 `docs/PHASE1A_2_NC_FIX_AND_OVERFITTING_PLAN.md` @ e9c8985 ｜ git `{git_head()}`\n")
    P("## R1 ｜ 固定方向回归锚点\n")
    if r1:
        nr = r1["named_results"]
        P(f"- r = 100×(S−A)/S（numerator `{nr['unmasked']['numerator']}`，reference `{nr['unmasked']['reference']}`，unit {nr['unmasked']['unit']}，{nr['unmasked']['fixed_by']}）")
        P(f"- 未掩码 **{nr['unmasked']['r_point']:.6f} %**（计划锚点 0.276632）；二值掩码 **{nr['binary_masked']['r_point']:.6f} %**（锚点 0.266678），7 日区间 [{nr['binary_masked']['ci95'][0]:.6f}, {nr['binary_masked']['ci95'][1]:.6f}]（锚点 [0.226071, 0.309900]）；分数掩码 **{nr['fractional_masked']['r_point']:.6f} %**（锚点 0.264905）")
        P(f"- 与 phase1a_1 未舍入值最大差 {r1['max_abs_diff_vs_phase1a_1']:.1e}（≤1e-8：{r1['within_1e-8']}）；S 双种子获胜 → r < 0：{r1['S_wins_proof']['r_negative_when_S_wins']}，禁止登记 A：{r1['S_wins_proof']['registration_prohibited_when_S_wins']}（角色互换 r = {r1['S_wins_proof']['swapped_roles_on_real_records']['r_percent']:+.4f} %；合成 S 胜 r = {r1['S_wins_proof']['synthetic_S_better_both_seeds']['r_percent']:+.4f} %）")
        P(f"- **R1 通过：{r1['passed']}**\n")
    P("## R2 ｜ 前向文件校验与恢复一致性\n")
    if r2:
        P(f"- 逐周期文件 sha `{r2['per_cycle_sha256'][:16]}…`（phase1a_1 v1 格式，header 重建：{r2['header_reconstructed']}；strata_den 原始格点数 → cos-lat 面积显式转换并记录）；校验全部通过：{r2['validation_ok']}")
        P(f"- 正常结束 vs 摘要丢失恢复：去掉运行元数据（{', '.join(r2['stripped_keys'])}）后**一致：{r2['identical_after_stripping']}**（差异 {r2['n_differences']} 项）；未重跑前向：{r2['no_forward_pass_rerun']}")
        P(f"- 母实验分层表交叉核验最大差 {r2['strata_den_check']:.1e}（要求 ≤1e-9）；前向设备 {r2['recovery']['device_of_pass']}（来源：{r2['recovery']['device_of_pass_source']}）；恢复设备 {r2['recovery']['recovery_device']['kind']}@{r2['recovery']['recovery_device']['hostname']}；耗时来源 {r2['recovered_run_meta']['timing']['source']}（可用：{r2['recovered_run_meta']['timing']['available']}）")
        P(f"- **R2 通过：{r2['passed']}**\n")
    P("## R3–R4 ｜ 更正表（摘要；全表见 r3r4_corrections.md）\n")
    if r3:
        sm = r3["strata_seed_sqrt_mean"]; wa = r3["wind_attribution"]
        P("| 层（二值掩码后） | A 均值 | S 均值 | 与逐周期重算之差 |"); P("|---|---:|---:|---:|")
        for k in ("land", "ocean", "low_terrain", "high_terrain"):
            m = sm[k]["masked"]; P(f"| {k} | {m['A']['mean_of_per_seed']:.6f} | {m['S']['mean_of_per_seed']:.6f} | {r3['strata_cross_check'][k].get('abs_diff_A') if r3['strata_cross_check'][k].get('abs_diff_A') is not None else 'NA'} |" if m["A"]["mean_of_per_seed"] is not None else f"| {k} | NA | NA | 925/1000 hPa 无有效样本 |")
        P("\n| 归因组合 | U10 | V10 | 矢量风 |\n|---|---:|---:|---:|")
        for k, v in wa["combos"].items():
            P(f"| {k} | {v['u'] * 100:.2f} % | {v['v'] * 100:.2f} % | {v['vector'] * 100:.2f} % |")
        P(f"\n互斥划分加总全部 = 1：{wa['all_partitions_ok']}；更正条目 {len(r3['corrections'])} 条，影响决策：{[c['id'] for c in r3['corrections'] if c['affects_decision']] or '无'}。**R3–R4 通过：{r3['passed']}**\n")
    if sh:
        P(f"## F7 影子决策（具名分数逐对检查；不改旧 registry）\n\n- 未掩码：register {sh['unmasked']['register_candidate']}，prohibit {sh['unmasked']['prohibit_candidate']}，r = {sh['unmasked']['r_percent']:+.6f} %；掩码后：register {sh['masked']['register_candidate']}，r = {sh['masked']['r_percent']:+.6f} %；与旧登记一致：{sh['consistent_with_registry']}\n")
    P("## D2 ｜ 六次训练台账核验与曲线\n")
    if cur:
        P("| run | 最佳轮 | 最佳 score / T2M | 末轮 score | 末轮相对恶化 | 近最佳带（≤×1.001）轮数 | 持续恶化起点 | 最佳后升/降次数 | √train loss 最佳→末轮 | LR@最佳（峰值比） | 裁剪率 首/最佳/末 | 参数 L2 末/最佳 | 台账检查 |\n|---|---:|---|---:|---:|---:|---:|---|---|---:|---|---:|---|")
        for k, v in cur["runs"].items():
            s_ = v["summary"]; ng = v["norm_growth_best_to_last"]["total_l2_ratio"]
            P(f"| {k} | {s_['best_epoch_1based']} | {s_['best_score']:.6f} / {s_['best_t2m_K']:.4f} K | {s_['last_score']:.6f} | {s_['last_relative_worsening']:+.2%} | {s_['near_best_band_n']} | {s_['sustained_worsening_start_1based'] or '—（末轮仍最佳/振荡）'} | {s_['ups_after_best']}/{s_['downs_after_best']} | {s_['train_sqrt_loss_at_best']:.4f} → {s_['train_sqrt_loss_last']:.4f} | {s_['lr_at_best_fraction_of_peak']:.0%} | {'/'.join(f'{x:.2f}' for x in s_['clip_fraction_first_best_last'])} | {ng:.3f} | {v['checks_all_ok']} |")
        P(f"\n全部台账检查通过：{cur['all_checks_ok']}（epoch 索引、步数、LR 序列 = 余弦公式、验证基线逐轮不变、样本顺序 sha、签名、训练台账连续、best/last 步数）。{cur['loss_definition']['online_caveat']}。\n")
    P("## D2 ｜ 同 checkpoint 训练/验证重放（192 训练 + 192 验证同样本，配对；score² 为主）\n")
    if an:
        P("| 权重对 | 训练 score² 最佳→末轮 | 验证 score² 最佳→末轮 | Δtrain | Δval | **Δgap** | 验证 score 最佳→末轮 | 训练−验证差（score）@最佳 / @末轮 |\n|---|---|---|---:|---:|---:|---|---|")
        for k, v in an["per_weight_pair"].items():
            d = v["deltas"]; g = v["train_minus_val_score_gap_same_checkpoint"]
            P(f"| {k} | {d['score2']['train_best']:.5f} → {d['score2']['train_last']:.5f} | {d['score2']['val_best']:.5f} → {d['score2']['val_last']:.5f} | {d['score2']['delta_train_last_minus_best']:+.5f} | {d['score2']['delta_val_last_minus_best']:+.5f} | **{d['score2']['delta_gap']:+.5f}** | {d['score']['val_best']:.5f} → {d['score']['val_last']:.5f} | {g['best']:+.4f} / {g['last']:+.4f} |")
        P(f"\n同样本跨权重配对：{an['same_samples_all_weights']}；A−S（score²，192 验证样本）@最佳：{[round(an['A_vs_S'][f's{s}_best']['val_192_score2_A_minus_S'], 5) for s in (42, 43)]}，@末轮：{[round(an['A_vs_S'][f's{s}_last']['val_192_score2_A_minus_S'], 5) for s in (42, 43)]}（正值 = A 更差；**该 192 子集上 S 在最佳时即优于 A，与全年排名相反 → 子集不代表全年，仅用于同样本配对差值**）\n")
        P("| 验证子集 key 通道物理 RMSE 末轮/最佳−1 | T2M | U10 | V10 | MSLP | Z500 | w850 | w700 | T850 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in an["per_weight_pair"].items():
            ch = v["val_subset_key_channels_physical"]
            P(f"| {k} | " + " | ".join(f"{ch[c]['rel']:+.2%}" for c in ("2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure", "geopotential@500hPa", "vertical_velocity@850hPa", "vertical_velocity@700hPa", "temperature@850hPa")) + " |")
        P("\n## D2 ｜ 全年 2021 best → last（best 用母实验逐周期文件，last 为本次只读重放）\n")
        P("| run | score 最佳 → 末轮 | 相对恶化 | Δscore² | 十组 Δscore² 份额（T2M / MSLP / Z / U10 / V10 / 其余） | 相位份额 00/06/12/18 | 陆 / 海 | 高 / 低 | 参数 L2 |\n|---|---|---:|---:|---|---|---|---|---:|")
        for k, v in an["full_year_best_vs_last"].items():
            gs = v["deterioration"]["group_share_of_delta"]; ph = {p: x["contribution"] / v["delta_score2_last_minus_best"] for p, x in v["by_phase"]["parts"].items()}; st = {p: x["contribution"] / v["delta_score2_last_minus_best"] for p, x in v["by_stratum"]["parts"].items()}
            P(f"| {k} | {v['score_best']:.6f} → {v['score_last']:.6f} | {v['relative_score_worsening']:+.3%} | {v['delta_score2_last_minus_best']:+.6f} | {gs['2m_temperature']:.3f} / {gs['mean_sea_level_pressure']:.3f} / {gs['geopotential']:.3f} / {gs['10m_u_component_of_wind']:.3f} / {gs['10m_v_component_of_wind']:.3f} / {sum(gs.values()) - gs['2m_temperature'] - gs['mean_sea_level_pressure'] - gs['geopotential'] - gs['10m_u_component_of_wind'] - gs['10m_v_component_of_wind']:.3f} | {ph['00Z']:.2f} / {ph['06Z']:.2f} / {ph['12Z']:.2f} / {ph['18Z']:.2f} | {st['land']:.2f} / {st['ocean']:.2f} | {st['high_terrain']:.2f} / {st['low_terrain']:.2f} | {cur['runs'][k]['norm_growth_best_to_last']['total_l2_ratio']:.3f} |")
        P("\n按气压层（6 变量池化）末轮/最佳−1：\n\n| hPa | " + " | ".join(str(p) for p in PRESSURE) + " |\n|---|" + "---:|" * 13)
        for k, v in an["full_year_best_vs_last"].items():
            P(f"| {k} | " + " | ".join(f"{v['by_pressure_level'][str(p)]['rel']:+.2%}" for p in PRESSURE) + " |")
        P("\n## D2 ｜ checkpoint 平均代理（Polyak/EMA 风格，零训练；2021 全年）\n\n| 模型 | 平均的步 | 2021 score | 单一最佳 | 相对 | U10 相对 | V10 相对 | T2M K（最佳） |\n|---|---|---:|---:|---:|---:|---:|---|")
        for k, v in an["checkpoint_average_proxy"].items():
            P(f"| {k} | {v['steps']} | {v['score_2021']:.6f} | {v['single_best_score_2021']:.6f} | {v['relative_vs_single_best']:+.3%} | {v['u10_rel_vs_single_best']:+.3%} | {v['v10_rel_vs_single_best']:+.3%} | {v['t2m_K']:.4f}（{v['t2m_best_K']:.4f}） |")
        P(f"\n注意：平均窗口以验证选出的最佳步为终点 → 在选模年上评估，含选择偏差；为 EMA 类收益的上界估计。GPU 预算：本次新增诊断前向合计 **{an['gpu_hours_total']:.3f} GPU·h**（上限 2：{an['budget_ok']}）。\n")
    P("## D3 ｜ 早停回放（同一验证年事后回放；原 30 轮 LR 序列）\n")
    if d3:
        P("| run | 全程最佳（轮 / score） | patience 3：停止 / 恢复 / score / 节省 | patience 5：停止 / 恢复 / 节省 | 过早停止？ | 固定 e10 / e12 / e15 / e30 相对全程最佳 |\n|---|---|---|---|---|---|")
        for k, v in d3["runs"].items():
            p3, p5 = v["patience_3"], v["patience_5"]; fx = {r["epoch_1based"]: r["relative_to_full_best"] for r in v["fixed_epochs"]}
            P(f"| {k} | e{v['best_epoch_full_run']} / {v['best_score_full_run']:.6f} | e{p3['stop_epoch_1based']} / e{p3['restore_epoch_1based']} / {p3['restored_score']:.6f} / {p3['steps_saved_fraction']:.1%} | e{p5['stop_epoch_1based']} / e{p5['restore_epoch_1based']} / {p5['steps_saved_fraction']:.1%} | 3:{p3['premature']} 5:{p5['premature']} | {fx[10]:+.3%} / {fx[12]:+.3%} / {fx[15]:+.3%} / {fx[30]:+.3%} |")
        P(f"\nA patience=3：s42 e14→e11、s43 e13→e10（与计划预期一致：{d3['plan_expectation_A_patience3']['matches']}）；S/T/P 无过早停止。{d3['caveat']}。\n")
    P("## D4 ｜ 缓解实验预案（仅设计；本轮不训练）\n")
    if d4:
        P("| # | 干预 | 需训练 | 设计 | GPU·h | 预期 |\n|---|---|---|---|---|---|")
        for it in d4["interventions"]:
            P(f"| {it['id']} | {it['name']} | {it['needs_training']} | {it.get('design', it.get('proxy_result', it.get('evidence', '')))} | {it.get('gpu_hours', 0.0) if not isinstance(it.get('gpu_hours'), dict) else {k: round(v, 2) for k, v in it['gpu_hours'].items()}} | {it.get('expected', it.get('effect', it.get('evidence', '')))} |")
        P(f"\n门槛：{d4['gates']['benefit']}；{d4['gates']['wind_protection']}；{d4['gates']['tail_stability']}。推荐：{d4['recommendation']['first_screen']}；其次 {d4['recommendation']['second']}；s42 两项合计 {d4['recommendation']['budget_s42_screen_both']:.2f} GPU·h，含 s43 确认 {d4['recommendation']['budget_with_s43_confirmation']:.2f} GPU·h；停止规则：{d4['recommendation']['stop_rule']}\n")
    if led:
        P(f"## 实际算力\n\n- D2 GPU：{led['gpu_hours_total']:.3f} GPU·h（GPU {led['device']['physical_index']}，{led['device']['uuid'][:8]}…；384 样本重放 {led['timing']['replay_384_s']:.0f} s + 末轮全年 {led['timing']['last_year_s']:.0f} s + 平均代理 {led['timing']['avg_proxy_s']:.0f} s）；无训练、无下载、2022/2023 未读、默认 NC 未改、Phase 1B 未启动。")
    (out / "report_tables.md").write_text("\n".join(o) + "\n")
    _d2_figures(out, cur, an, d3)
    print(str(out / "report_tables.md"))


def _d2_figures(out: Path, cur, an, d3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = out / "figures"; fig_dir.mkdir(exist_ok=True)
    if an:
        names = ["A_s42", "A_s43", "S_s42", "S_s43"]
        fig_, axes = plt.subplots(1, 4, figsize=(18, 4.4))
        groups = list(an["full_year_best_vs_last"]["A_s42"]["deterioration"]["group_share_of_delta"])
        x = np.arange(len(groups)); wdt = 0.2
        for i, n in enumerate(names):
            axes[0].bar(x + (i - 1.5) * wdt, [an["full_year_best_vs_last"][n]["deterioration"]["group_share_of_delta"][g] for g in groups], wdt, label=n)
        axes[0].set_xticks(x); axes[0].set_xticklabels([g.replace("_component_of_wind", "").replace("mean_sea_level_pressure", "MSLP").replace("2m_temperature", "T2M") for g in groups], rotation=30, fontsize=8); axes[0].set_title("share of Δscore² (last − best), full year 2021", fontsize=9); axes[0].axhline(0, color="k", lw=0.5); axes[0].legend(fontsize=7)
        ph = ["00Z", "06Z", "12Z", "18Z"]
        for i, n in enumerate(names):
            fy = an["full_year_best_vs_last"][n]; axes[1].bar(np.arange(4) + (i - 1.5) * wdt, [fy["by_phase"]["parts"][p]["contribution"] / fy["delta_score2_last_minus_best"] for p in ph], wdt, label=n)
        axes[1].set_xticks(range(4)); axes[1].set_xticklabels(ph); axes[1].set_title("share of Δscore² by phase (25 % each would be uniform)", fontsize=9); axes[1].axhline(0.25, color="gray", ls="--", lw=0.8)
        st = ["land", "ocean", "high_terrain", "low_terrain"]; area = [0.287, 0.713, 0.042, 0.958]
        for i, n in enumerate(names):
            fy = an["full_year_best_vs_last"][n]; axes[2].bar(np.arange(4) + (i - 1.5) * wdt, [fy["by_stratum"]["parts"][k]["contribution"] / fy["delta_score2_last_minus_best"] for k in st], wdt, label=n)
        axes[2].scatter(range(4), area, marker="_", s=400, color="k", label="area share"); axes[2].set_xticks(range(4)); axes[2].set_xticklabels(["land", "ocean", "high ≥1500 m", "low"], fontsize=8); axes[2].set_title("share of Δscore² by stratum vs area share", fontsize=9); axes[2].legend(fontsize=7)
        for n in names:
            fy = an["full_year_best_vs_last"][n]; axes[3].plot(PRESSURE, [fy["by_pressure_level"][str(p)]["rel"] * 100 for p in PRESSURE], "o-", ms=3, label=n)
        axes[3].set_xscale("log"); axes[3].set_xlabel("hPa"); axes[3].set_title("pooled 6-var RMSE change last vs best (%)", fontsize=9); axes[3].legend(fontsize=7); axes[3].grid(alpha=.3)
        for ax in axes:
            ax.grid(alpha=.3, axis="y")
        fig_.tight_layout(); fig_.savefig(fig_dir / "d2_full_year_deterioration.png", dpi=130); plt.close(fig_)
        # same-checkpoint train/val
        fig_, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for n in names:
            d = an["per_weight_pair"][n]["deltas"]["score2"]
            ax[0].plot([0, 1], [d["train_best"], d["train_last"]], "o-", label=f"{n} train (192, in-sample)"); ax[0].plot([0, 1], [d["val_best"], d["val_last"]], "s--", label=f"{n} val (192)")
        ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["best ckpt", "last ckpt"]); ax[0].set_ylabel("score² on the same 192 samples"); ax[0].set_title("same-checkpoint train vs val (paired samples)", fontsize=9); ax[0].legend(fontsize=6, ncol=2)
        gaps = [an["per_weight_pair"][n]["deltas"]["score2"]["delta_gap"] for n in names]
        ax[1].bar(names, gaps, color=["tab:red", "tab:red", "tab:blue", "tab:blue"]); ax[1].set_title("Δgap = Δval − Δtrain (score², best → last)", fontsize=9); ax[1].grid(alpha=.3, axis="y")
        fig_.tight_layout(); fig_.savefig(fig_dir / "d2_same_checkpoint_gap.png", dpi=130); plt.close(fig_)
        # checkpoint-average proxy
        avg = an["checkpoint_average_proxy"]
        fig_, ax = plt.subplots(figsize=(8, 4))
        labels = list(avg); bests = [avg[k]["single_best_score_2021"] for k in labels]; vals = [avg[k]["score_2021"] for k in labels]
        xx = np.arange(len(labels)); ax.bar(xx - 0.2, bests, 0.4, label="single best ckpt"); ax.bar(xx + 0.2, vals, 0.4, label="checkpoint average (proxy)")
        ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=20, fontsize=8); ax.set_ylim(0.795, 0.804); ax.set_ylabel("2021 full-year score"); ax.set_title("Polyak/EMA-style proxy vs single best (validation year; selection bias)", fontsize=9); ax.legend()
        for i, k in enumerate(labels):
            ax.text(xx[i] + 0.2, vals[i], f"{avg[k]['relative_vs_single_best'] * 100:+.2f}%", ha="center", va="bottom", fontsize=7)
        fig_.tight_layout(); fig_.savefig(fig_dir / "d2_checkpoint_average_proxy.png", dpi=130); plt.close(fig_)


STAGES["report"] = stage_report



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES) + ["all_cpu"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="redo the 384-sample replays even if their npz exist")
    args = ap.parse_args()
    if args.stage == "all_cpu":
        for st in ("d2_curves", "d2_analysis", "d3", "d4", "report"):
            log(f"== {st}"); STAGES[st](args)
        return
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
