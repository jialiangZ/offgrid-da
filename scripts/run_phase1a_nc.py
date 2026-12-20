#!/usr/bin/env python3
"""Phase 1A driver: preflight / cache / smoke / profile / budget / prepare / queue / select / eval / latency / decide / report / status.

Experiment ID phase1a_nc_selection (plan docs/PHASE1A_NC_SELECTION_PLAN.md @ 2a3af4b).

  python scripts/run_phase1a_nc.py --stage preflight --gpu 2
  python scripts/run_phase1a_nc.py --stage cache [--workers 8]
  python scripts/run_phase1a_nc.py --stage smoke --arm A --gpu 3
  python scripts/run_phase1a_nc.py --stage profile --gpu 2
  python scripts/run_phase1a_nc.py --stage budget
  python scripts/run_phase1a_nc.py --stage prepare
  python scripts/run_phase1a_nc.py --stage queue --gpus 2 3          # s42 four arms → stage-1 selection → s43 finalists → eval → decide → report
  python scripts/run_phase1a_nc.py --stage select1 | eval --gpu 2 | latency --gpu 2 | decide | report | status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import phase1a_nc_lib as lib  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
SMOKE_SAMPLES, SMOKE_WARMUP, SMOKE_TIMED, SMOKE_FIT_STEPS = 8, 32, 128, 300


def git_state() -> dict:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"head": head, "dirty": dirty}
    except Exception as e:  # noqa: BLE001
        return {"head": None, "dirty": None, "error": str(e)}


def tmux_state() -> list[str]:
    try:
        return subprocess.check_output(["tmux", "ls"], text=True, stderr=subprocess.DEVNULL).strip().splitlines()
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------------------------
# preflight
# ---------------------------------------------------------------------------------------------
def legacy_anchor_eval(gpu: int, cache: Path | None) -> dict:
    """Evaluate the frozen Tiny NC30 s42 / s43 best.pt through the Phase 1A adapter with the historical CNN layout."""
    cmd = [PY, "-u", __file__, "--stage", "_anchor", "--gpu", str(gpu)] + (["--cache", str(cache)] if cache else [])
    out = subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT)
    return json.loads(out.strip().splitlines()[-1])


def _anchor_worker(args):
    import torch
    from torch.utils.data import DataLoader
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dev = lib.device_guard()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    stats = lib.loss_statistics()
    out = {}
    for split in ("val",):
        ds = lib.NCStateDataset(split, cache_dir=Path(args.cache) if args.cache else None)
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lib.nc_collate, num_workers=4, pin_memory=True)
        base = lib.evaluate(None, loader, device, stats)
        out["background"] = {"score": base["score"], "t2m": base["physical_rmse_by_channel"]["2m_temperature"], "cycles": base["cycles"]}
        for tag, d, exp_score, exp_t2m in (("s42", lib.LEGACY_TINY_NC30_S42, 0.811382, 0.374729), ("s43", lib.LEGACY_TINY_NC30_S43, 0.811670, 0.374862)):
            if not (d / "best.pt").exists():
                out[tag] = {"present": False}; continue
            ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
            sd = {k[len("model."):]: v for k, v in ck["model"].items()} if any(k.startswith("model.") for k in ck["model"]) else ck["model"]
            model = lib.models.LegacyCNN(128, 4)
            model.load_state_dict(sd, strict=True); model.to(device).eval()
            res = lib.evaluate(model, loader, device, stats)
            t2m = res["physical_rmse_by_channel"]["2m_temperature"]
            out[tag] = {"present": True, "score": res["score"], "t2m": t2m, "expected": {"score": exp_score, "t2m": exp_t2m}, "abs_diff": {"score": abs(res["score"] - exp_score), "t2m": abs(t2m - exp_t2m)},
                        "within_1e-5": bool(abs(res["score"] - exp_score) <= 1e-5 and abs(t2m - exp_t2m) <= 1e-5), "best_step": ck.get("step"), "best_pt_sha256": lib.sha256_file(d / "best.pt")}
    out["data_signature"] = ds.signature
    out["cache"] = bool(args.cache)
    print(json.dumps(out))


def stage_preflight(args):
    import torch
    lib.PREFLIGHT.mkdir(parents=True, exist_ok=True)
    rec = {"generated": lib.now(), "git": git_state(), "tmux": tmux_state(), "gpu_state": lib.gpu_state(), "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform()}
    rec["freeze_v1_0_1"] = {"path": str(lib.FREEZE_V101), "status": json.loads(lib.FREEZE_V101.read_text()).get("status"), "sha256": lib.sha256_file(lib.FREEZE_V101)}
    if rec["freeze_v1_0_1"]["status"] != "FROZEN":
        raise SystemExit("Dataset V1.0.1 is not FROZEN")
    rec["storage_guard"] = lib.storage_guard()
    stats = lib.loss_statistics()
    rec["loss_statistics"] = {"path": str(lib.LOSS_STATS), "sha256": lib.sha256_file(lib.LOSS_STATS), "cycles": stats["cycles"], "complete": stats["complete"], "group_names": [g for g, _ in lib.GROUPS], "group_training_balanced_mse": {g: float((np.asarray(stats["loss_weights"])[ix] * np.asarray(stats["training_normalized_background_mse"])[ix]).sum()) for g, ix in lib.GROUPS}}
    mean, std, norm_sha = lib.state_normalization()
    rec["normalization"] = {"path": str(lib.NORMALIZATION), "sha256": norm_sha, "train_cycles": lib.TRAIN_CYCLES, "equals_dataset_v1_legacy_moments": True, "T2M_input_std": float(std[2, 0, 0])}
    rec["splits"] = lib.split_checks()
    _, _, masks = lib.static_standardization()
    _, sinfo, _ = lib.static_raw()
    rec["static"] = sinfo
    rec["static_standardization"] = {k: v for k, v in json.loads(lib.STATIC_STD_PATH.read_text()).items() if k in ("rule", "mean", "std", "standardized_sha256", "npz_sha256")}
    pm = lib.parameter_match()
    rec["parameter_match"] = {"target": pm["target"], "chosen": {a: {"config": c["config"], "trainable_parameters": c["trainable_parameters"], "gap_fraction": c["gap_fraction"]} for a, c in pm["chosen"].items()},
                              "within_tolerance": {a: bool(pm["chosen"][a].get("within_tolerance", True)) for a in lib.ARMS}, "note": pm["note"]}
    # ---- legacy anchor through the new adapter (direct path) ------------------------------------------------------------
    lib.log("preflight: legacy Tiny NC30 anchor through the Phase 1A adapter (direct path)")
    anchor = legacy_anchor_eval(args.gpu, None)
    rec["legacy_anchor_direct"] = anchor
    if not anchor["s42"].get("within_1e-5"):
        raise SystemExit(f"legacy anchor mismatch: {anchor['s42']}")
    if lib.CACHE.exists() and (lib.CACHE / "manifest_val.json").exists() and (lib.PREFLIGHT / "cache.json").exists():
        lib.log("preflight: legacy anchor through the compact cache")
        rec["legacy_anchor_cache"] = legacy_anchor_eval(args.gpu, lib.CACHE)
        if rec["legacy_anchor_cache"]["s42"]["score"] != anchor["s42"]["score"]:
            raise SystemExit("legacy anchor differs between direct path and compact cache")
    rec["optimizer_defaults"] = {"betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False, "note": "torch.optim.AdamW defaults; lr / weight_decay from the plan"}
    rec["passed"] = True
    lib.atomic_json(lib.PREFLIGHT / "preflight.json", rec)
    print(json.dumps({k: rec[k] for k in ("legacy_anchor_direct", "parameter_match")}, indent=1, default=str)[:3000])


# ---------------------------------------------------------------------------------------------
# compact cache
# ---------------------------------------------------------------------------------------------
def stage_cache(args):
    lib.CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for split in ("val", "train"):
        lib.log(f"cache: building {split}")
        man = lib.build_cache(split, lib.CACHE, workers=args.workers)
        out[split] = {"n": man["n"], "complete": man["complete"], "seconds": man["seconds"], "signature": man["signature"]}
    lib.log("cache: verifying against the direct path")
    ver = {s: lib.verify_cache(s, lib.CACHE, n_sample=args.verify) for s in ("train", "val")}
    size = sum(p.stat().st_size for p in lib.CACHE.rglob("*.npy"))
    rec = {"built": out, "verified": all(v["all_bitwise_equal"] for v in ver.values()), "verify": {s: {k: v[k] for k in ("n_checked", "all_bitwise_equal", "cache_signature", "direct_signature", "cache_manifest_sha256")} for s, v in ver.items()},
           "bytes": size, "GiB": size / 2**30, "dir": str(lib.CACHE), "finished": lib.now(), "git": git_state()}
    lib.atomic_json(lib.PREFLIGHT / "cache.json", rec)
    if not rec["verified"]:
        raise SystemExit("cache verification failed")
    _update_preparation({"cache": {"verified": True, "dir": str(lib.CACHE), "record": str((lib.PREFLIGHT / "cache.json").relative_to(ROOT))}})
    print(json.dumps(rec, indent=1))


def _preparation_path() -> Path:
    return lib.OUT / "preparation.json"


def _update_preparation(extra: dict) -> dict:
    p = _preparation_path()
    rec = json.loads(p.read_text()) if p.exists() else {"complete": False}
    rec.update(extra)
    lib.atomic_json(p, rec)
    return rec


# ---------------------------------------------------------------------------------------------
# smoke: same 8 training samples for every arm, 32 warm-up + 128 timed steps + short fit
# ---------------------------------------------------------------------------------------------
def _smoke_worker(args):
    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dev = lib.device_guard()
    device = torch.device("cuda:0")
    torch.manual_seed(0); torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    stats = lib.loss_statistics()
    ds = lib.NCStateDataset("train", cache_dir=Path(args.cache) if args.cache else None)
    idx = lib.sample_order(lib.SEED_SCREEN, 0)[:SMOKE_SAMPLES]                       # identical samples for all arms
    xs, ys = [], []
    for i in idx:
        s = ds[i]; xs.append(s["background_normalized"]); ys.append(s["target_normalized"])
    x = torch.stack(xs).to(device); y = torch.stack(ys).to(device)
    g = lib.static_tensor().to(device).expand(SMOKE_SAMPLES, -1, -1, -1)
    w = torch.tensor(stats["loss_weights"], device=device)[None, :, None, None]
    lat = lib.latitude_weights(x)

    def loss_fn(p, yy):
        return ((p - yy).square() * lat * w).sum() / lat.expand(yy.shape[0], 1, 121, 240).sum()

    arm = args.arm
    model = lib.make_model(arm, lib.SEED_SCREEN).to(device)
    n_params = lib.models.parameter_count(model)
    with torch.no_grad():
        model.eval(); out0 = model(x, g)["analysis"]
    identity_exact = bool(torch.equal(out0, x))
    modules = [n for n, _ in model.named_children()]
    opt = torch.optim.AdamW(model.parameters(), lr=lib.LR, weight_decay=lib.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lib.lr_schedule(s, lib.WARMUP_STEPS, lib.EPOCHS * lib.TRAIN_CYCLES))
    grad_reach = {"step1": {}, "step2": {}}

    def step(k):
        nonlocal model
        model.train(); opt.zero_grad(set_to_none=True)
        p = model(x, g)["analysis"]; l = loss_fn(p, y); l.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), lib.GRADIENT_CLIP, error_if_nonfinite=True)
        if k is not None and not grad_reach[k]:
            for n, m in model.named_children():
                grad_reach[k][n] = sum(float(pp.grad.abs().sum()) for pp in m.parameters() if pp.grad is not None)
        opt.step(); sched.step(); torch.cuda.synchronize()
        return float(l.detach()), float(gn), bool(torch.isfinite(p).all())

    losses = []
    for k in range(SMOKE_WARMUP):
        l, gn, fin = step("step1" if k == 0 else ("step2" if k == 1 else None)); losses.append(l)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for k in range(SMOKE_TIMED):
        l, gn, fin = step(None); losses.append(l)
    torch.cuda.synchronize(); timed_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    # batch-1 training step (the formal batch size): time and peak memory
    model.train(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    for k in range(SMOKE_TIMED // 4):
        i = k % SMOKE_SAMPLES
        model.train(); opt.zero_grad(set_to_none=True)
        l1 = loss_fn(model(x[i:i + 1], g[i:i + 1])["analysis"], y[i:i + 1]); l1.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), lib.GRADIENT_CLIP, error_if_nonfinite=True); opt.step()
    torch.cuda.synchronize(); timed1_s = time.time() - t0
    peak1 = torch.cuda.max_memory_allocated() / 2**20
    model.eval(); torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad():
        for _ in range(20):
            model(x, g)
    torch.cuda.synchronize(); infer_ms = (time.time() - t0) / 20 * 1000
    with torch.no_grad():
        model(x[:1], g[:1]); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(20):
            model(x[:1], g[:1])
        torch.cuda.synchronize(); infer1_ms = (time.time() - t0) / 20 * 1000
    # static response once the head is non-zero
    with torch.no_grad():
        o1 = model(x, g)["analysis"]; o2 = model(x, torch.zeros_like(g))["analysis"]
        static_resp = float((o1 - o2).abs().max())
    # ---- short fit on the 8 samples from a fresh initialisation ----------------------------------------------------------
    model = lib.make_model(arm, lib.SEED_SCREEN).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=lib.WEIGHT_DECAY)
    fit = []

    def fit_step(k):
        model.train(); opt.zero_grad(set_to_none=True)
        i = k % SMOKE_SAMPLES
        p = model(x[i:i + 1], g[i:i + 1])["analysis"]; l = loss_fn(p, y[i:i + 1]); l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), lib.GRADIENT_CLIP, error_if_nonfinite=True); opt.step()
        return float(l)
    for k in range(SMOKE_FIT_STEPS):
        fit.append(fit_step(k))
    first, last = float(np.mean(fit[:8])), float(np.mean(fit[-8:]))
    rec = {"arm": arm, "seed": lib.SEED_SCREEN, "sample_indices": idx, "sample_valid_times": [ds.valid_times[i].isoformat() for i in idx], "n_params": n_params,
           "identity_at_init_exact": identity_exact, "finite_all_steps": bool(all(np.isfinite(losses))), "warmup_steps": SMOKE_WARMUP, "timed_steps": SMOKE_TIMED,
           "ms_per_step_timed_batch8": timed_s / SMOKE_TIMED * 1000, "ms_per_step_timed": timed_s / SMOKE_TIMED * 1000, "ms_per_sample_batch8": timed_s / SMOKE_TIMED * 1000 / SMOKE_SAMPLES,
           "ms_per_step_timed_batch1": timed1_s / (SMOKE_TIMED // 4) * 1000, "peak_memory_MiB_batch8": peak, "peak_memory_MiB": peak1, "peak_memory_MiB_batch1": peak1,
           "infer_ms_batch8": infer_ms, "infer_ms_batch1": infer1_ms, "loss_first_warmup": losses[0], "loss_last_timed": losses[-1],
           "static_response_after_warmup_normalized": static_resp, "grad_reach": grad_reach, "short_fit": {"steps": SMOKE_FIT_STEPS, "lr": 1e-3, "no_warmup": True, "loss_first8_mean": first, "loss_last8_mean": last, "loss_max": float(np.max(fit)), "loss_at_half": float(np.mean(fit[len(fit) // 2 - 4:len(fit) // 2 + 4])),
                    "decreased": bool(last < first), "ratio": last / first, "identity_loss": float(loss_fn(x, y))},
           "device": dev, "torch_version": torch.__version__, "cache": bool(args.cache), "finished": lib.now()}
    # verdict
    head_only_step1 = all(v == 0 for k, v in grad_reach["step1"].items() if not k.startswith("heads_out") and k != "output")
    rec["checks"] = {"identity_exact": identity_exact, "finite": rec["finite_all_steps"], "loss_decreases_short_fit": rec["short_fit"]["decreased"],
                     "gradient_reaches_head_step1": (grad_reach["step1"].get("heads_out", grad_reach["step1"].get("output", 0)) > 0),
                     "zero_head_blocks_upstream_step1": head_only_step1, "gradient_reaches_all_modules_step2": all(v > 0 for v in grad_reach["step2"].values()),
                     "static_responds_after_head_nonzero": static_resp > 0}
    rec["passed"] = all(rec["checks"].values())
    print(json.dumps(rec))


def stage_smoke(args):
    out_dir = lib.SMOKE / f"{args.arm}_s{lib.SEED_SCREEN}"; out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", __file__, "--stage", "_smoke", "--arm", args.arm, "--gpu", str(args.gpu)] + (["--cache", str(lib.CACHE)] if args.use_cache else [])
    lib.log("smoke: " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (out_dir / "smoke.log").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    if res.returncode != 0:
        print(res.stdout[-2000:], res.stderr[-4000:]); raise SystemExit(f"smoke failed rc={res.returncode}")
    rec = json.loads(res.stdout.strip().splitlines()[-1])
    lib.atomic_json(out_dir / "smoke.json", rec)
    print(json.dumps({k: rec[k] for k in ("arm", "n_params", "ms_per_step_timed", "peak_memory_MiB", "short_fit", "checks", "passed")}, indent=1))


# ---------------------------------------------------------------------------------------------
# profile: loader throughput (direct vs cache, single vs concurrent), validation throughput, budget
# ---------------------------------------------------------------------------------------------
def _reader_worker(args):
    """Sequential read of N cycles through a 4-worker DataLoader (no GPU): prints samples/s."""
    import time as _t
    import torch
    from torch.utils.data import DataLoader
    ds = lib.NCStateDataset(args.split, cache_dir=Path(args.cache) if args.cache else None)
    idx = lib.sample_order(0, 0)[: args.n]
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=1, shuffle=False, collate_fn=lib.nc_collate, num_workers=4, pin_memory=False,
                        multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4)
    n = 0; t0 = None
    for _ in loader:
        if n == 8:                                  # skip the warm-up (page cache, worker start)
            t0 = _t.time()
        n += 1
    dt = _t.time() - t0
    print(json.dumps({"split": args.split, "cache": bool(args.cache), "n_timed": n - 8, "seconds": dt, "samples_per_s": (n - 8) / dt, "bytes_per_sample": 2 * 82 * 121 * 240 * 4}))


def _io_probe(split: str, cache: Path | None, n: int, concurrent: int) -> dict:
    cmd = [PY, "-u", __file__, "--stage", "_reader", "--split", split, "--n", str(n)] + (["--cache", str(cache)] if cache else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    procs = [subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(concurrent)]
    outs = []
    for p in procs:
        o, e = p.communicate()
        if p.returncode != 0:
            raise SystemExit(f"reader failed: {e[-2000:]}")
        outs.append(json.loads(o.strip().splitlines()[-1]))
    total = sum(r["samples_per_s"] for r in outs)
    return {"split": split, "source": "cache" if cache else "direct", "concurrent_processes": concurrent, "samples_per_s_total": total, "samples_per_s_per_process": [r["samples_per_s"] for r in outs],
            "MiB_per_s_total": total * 2 * 82 * 121 * 240 * 4 / 2**20, "n_timed_per_process": n - 8}


def _val_worker(args):
    """Validation-pass throughput of one arm's untrained model (inference only, batch 1, resident-free loader with cache)."""
    import torch
    from torch.utils.data import DataLoader, Subset
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dev = lib.device_guard(); device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    model = lib.make_model(args.arm, 42).to(device).eval()
    ds = lib.NCStateDataset("val", cache_dir=Path(args.cache) if args.cache else None)
    idx = list(range(args.n))
    loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False, collate_fn=lib.nc_collate, num_workers=4, pin_memory=True, multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4)
    g = lib.static_tensor().to(device)[None]                                 # [1, 8, 121, 240]
    torch.cuda.reset_peak_memory_stats(); n = 0; t0 = None; torch.cuda.synchronize()
    with torch.inference_mode():
        for b in loader:
            if n == 4:
                torch.cuda.synchronize(); t0 = time.time()
            model(b["background_normalized"].to(device, non_blocking=True), g.expand(b["background_normalized"].shape[0], -1, -1, -1))
            n += 1
    torch.cuda.synchronize(); dt = time.time() - t0
    # resident-input latency (no I/O): warm-up then timed
    x = torch.randn(1, 82, 121, 240, device=device)
    with torch.inference_mode():
        for _ in range(10):
            model(x, g)
        torch.cuda.synchronize(); t1 = time.time()
        for _ in range(50):
            model(x, g)
        torch.cuda.synchronize()
    print(json.dumps({"arm": args.arm, "n_timed": n - 4, "seconds": dt, "samples_per_s": (n - 4) / dt, "resident_infer_ms": (time.time() - t1) / 50 * 1000, "peak_memory_MiB_infer": torch.cuda.max_memory_allocated() / 2**20, "device": dev}))


def stage_profile(args):
    lib.PROFILE.mkdir(parents=True, exist_ok=True)
    rec = {"generated": lib.now(), "git": git_state(), "gpu_state_before": lib.gpu_state()}
    lib.log("profile: loader throughput, direct path (1 process, then 2 concurrent)")
    rec["io_direct_1"] = _io_probe("train", None, args.io_n, 1)
    rec["io_direct_2"] = _io_probe("train", None, args.io_n, 2)
    if args.use_cache:
        lib.log("profile: loader throughput, compact cache (1 process, then 2 concurrent)")
        rec["io_cache_1"] = _io_probe("train", lib.CACHE, args.io_n, 1)
        rec["io_cache_2"] = _io_probe("train", lib.CACHE, args.io_n, 2)
    rec["hdd_concurrency_penalty_direct"] = rec["io_direct_2"]["samples_per_s_total"] / rec["io_direct_1"]["samples_per_s_total"]
    rec["serialise_if_hdd_pressed"] = rec["hdd_concurrency_penalty_direct_direct"] if False else (rec["io_direct_2"]["samples_per_s_total"] < 1.5 * rec["io_direct_1"]["samples_per_s_total"])
    lib.log("profile: validation-pass throughput per arm")
    rec["val_throughput"] = {}
    for arm in lib.ARMS:
        cmd = [PY, "-u", __file__, "--stage", "_val", "--arm", arm, "--gpu", str(args.gpu), "--n", str(args.val_n)] + (["--cache", str(lib.CACHE)] if args.use_cache else [])
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr[-3000:]); raise SystemExit(f"val throughput failed for {arm}")
        rec["val_throughput"][arm] = json.loads(res.stdout.strip().splitlines()[-1])
        lib.log(f"  {arm}: {rec['val_throughput'][arm]['samples_per_s']:.1f} samples/s (val pass), resident infer {rec['val_throughput'][arm]['resident_infer_ms']:.1f} ms")
    rec["smoke"] = {a: json.loads((lib.SMOKE / f"{a}_s{lib.SEED_SCREEN}" / "smoke.json").read_text()) for a in lib.ARMS if (lib.SMOKE / f"{a}_s{lib.SEED_SCREEN}" / "smoke.json").exists()}
    lib.atomic_json(lib.PROFILE / "profile.json", rec)
    stage_budget(args)


def stage_budget(args):
    rec = json.loads((lib.PROFILE / "profile.json").read_text())
    rec["smoke"] = {a: json.loads((lib.SMOKE / f"{a}_s{lib.SEED_SCREEN}" / "smoke.json").read_text()) for a in lib.ARMS if (lib.SMOKE / f"{a}_s{lib.SEED_SCREEN}" / "smoke.json").exists()}   # always the current smoke records
    cache_rec = json.loads((lib.PREFLIGHT / "cache.json").read_text()) if (lib.PREFLIGHT / "cache.json").exists() else None
    use_cache = bool(cache_rec and cache_rec.get("verified"))
    io = rec["io_cache_1" if use_cache else "io_direct_1"]["samples_per_s_total"] if ("io_cache_1" in rec or not use_cache) else rec["io_direct_1"]["samples_per_s_total"]
    io2 = rec["io_cache_2" if use_cache else "io_direct_2"]["samples_per_s_total"] if ("io_cache_2" in rec or not use_cache) else rec["io_direct_2"]["samples_per_s_total"]
    if not all("ms_per_step_timed_batch1" in v for v in rec["smoke"].values()):
        raise SystemExit("smoke records lack batch-1 timings; re-run --stage smoke for every arm")
    steps = lib.EPOCHS * lib.TRAIN_CYCLES
    arms = {}
    for arm, s in rec["smoke"].items():
        vt = rec["val_throughput"][arm]
        ms1 = s["ms_per_step_timed_batch1"]
        t_train_compute = steps * ms1 / 1000
        val_pass_s = lib.VAL_CYCLES / min(vt["samples_per_s"], 1000.)
        n_val = lib.EPOCHS + 1
        # wall per run: per step max(compute, loader-limited) (loader measured with 4 workers; the loader wait is hidden behind compute
        # up to its throughput) + validation passes; one process alone vs two concurrent processes sharing the I/O source
        wall_io1 = steps * max(ms1 / 1000, 1.0 / max(io, 1e-6)) + n_val * max(val_pass_s, lib.VAL_CYCLES / max(io, 1e-6))
        wall_io2 = steps * max(ms1 / 1000, 1.0 / max(io2 / 2, 1e-6)) + n_val * max(val_pass_s, lib.VAL_CYCLES / max(io2 / 2, 1e-6))
        arms[arm] = {"ms_per_step": ms1, "ms_per_step_batch8": s["ms_per_step_timed_batch8"], "train_compute_h": t_train_compute / 3600, "validation_pass_s": val_pass_s, "n_validation_passes": n_val, "validation_h": n_val * val_pass_s / 3600,
                     "wall_h_single_process": wall_io1 / 3600, "wall_h_two_concurrent": wall_io2 / 3600, "peak_memory_MiB": s["peak_memory_MiB_batch1"], "params": s["n_params"], "data_source": "cache" if use_cache else "direct",
                     "loader_workers": 4, "io_samples_per_s_single": io, "io_samples_pers_total_two_concurrent": io2, "io_limited": bool(1.0 / max(io, 1e-6) > ms1 / 1000)}
    order = sorted(arms, key=lambda a: -arms[a]["wall_h_two_concurrent"])
    two_most_expensive = order[:2]
    s42 = sum(arms[a]["wall_h_two_concurrent"] for a in lib.ARMS)
    s43 = sum(arms[a]["wall_h_two_concurrent"] for a in two_most_expensive)
    eval_h = sum(lib.VAL_CYCLES / max(rec["val_throughput"][a]["samples_per_s"], 1e-6) for a in lib.ARMS) / 3600 + 0.5
    total = s42 + s43 + eval_h
    out = {"generated": lib.now(), "data_source": "cache" if use_cache else "direct", "per_arm": arms, "s42_four_arms_gpu_h": s42, "s43_two_most_expensive": two_most_expensive, "s43_gpu_h": s43,
           "evaluation_and_latency_gpu_h": eval_h, "total_gpu_h_estimate": total, "budget_cap_gpu_h": lib.BUDGET_GPU_H, "within_budget": bool(total <= lib.BUDGET_GPU_H),
           "wall_estimate_two_gpus_h": (s42 + s43) / 2 + eval_h, "peak_memory_max_MiB": max(a["peak_memory_MiB"] for a in arms.values()), "gpu_total_MiB": lib.gpu_state()[2]["memory_total_MiB"],
           "disk_cache_GiB": cache_rec["GiB"] if cache_rec else None,
           "hdd_wait_note": "with the verified compact cache the loader reads NVMe; the direct-path concurrency penalty is recorded in profile.json",
           "parallel_plan": "two independent single-card lanes on physical GPU 2 and 3 (one training process per card, 4 loader workers each); no third card; tests/eval serialised per card",
           "stop_rule": "if the estimate exceeded 120 GPU·h the feasible budget would be reported instead of shortening any arm"}
    lib.atomic_json(lib.PROFILE / "budget.json", out)
    print(json.dumps(out, indent=1)[:4000])


# ---------------------------------------------------------------------------------------------
# prepare: configs + preparation.json
# ---------------------------------------------------------------------------------------------
def stage_prepare(args):
    pre = json.loads((lib.PREFLIGHT / "preflight.json").read_text())
    if not pre.get("passed"):
        raise SystemExit("preflight has not passed")
    mean, std, norm_sha = lib.state_normalization()
    cache_ok = bool(json.loads((lib.PREFLIGHT / "cache.json").read_text())["verified"]) if (lib.PREFLIGHT / "cache.json").exists() else False
    prep = {"complete": True, "signatures": {}, "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS), "normalization_sha256": norm_sha, "static_standardized_sha256": lib.static_sha(),
            "static_npz_sha256": lib.sha256_file(lib.STATIC_NPZ), "cache": {"verified": cache_ok, "dir": str(lib.CACHE) if cache_ok else None},
            "legacy_anchor": {"s42": pre["legacy_anchor_direct"]["s42"]}, "parameter_match_record": str(lib.arm_config_path().relative_to(ROOT)), "git_head": lib.git_head(), "prepared": lib.now(),
            "note": "Phase 1A: cycles from dataset_v1 availability.csv (pair_ok), backgrounds/targets via dataset_v1.io, legacy_state normalisation, no observations"}
    for split in ("train", "val"):
        ds = lib.NCStateDataset(split, cache_dir=lib.CACHE if cache_ok else None)
        prep["signatures"][split] = ds.signature
        prep[f"n_{split}"] = len(ds)
    lib.atomic_json(_preparation_path(), prep)
    for arm in lib.ARMS:
        for seed in (lib.SEED_SCREEN, lib.SEED_CONFIRM):
            d = lib.run_dir(arm, seed); d.mkdir(parents=True, exist_ok=True)
            cfg = lib.build_config(arm, seed)
            p = d / "config.json"
            if p.exists() and json.loads(p.read_text()) != cfg:
                raise SystemExit(f"config drift for {d}: refusing to overwrite")
            if not p.exists():
                p.write_text(json.dumps(cfg, indent=1) + "\n")
    lib.log(f"prepare: preparation.json + 8 configs written under {lib.OUT}")
    print(json.dumps(prep, indent=1)[:2000])


# ---------------------------------------------------------------------------------------------
# queue
# ---------------------------------------------------------------------------------------------
def _train_cmd(arm: str, seed: int, out: Path, resume: Path | None, cache: Path | None, checkpoint_blocks: bool) -> list[str]:
    cmd = [PY, "-u", str(ROOT / "scripts/phase1a_nc_train.py"), "--config", str(lib.run_dir(arm, seed) / "config.json"), "--preparation", str(_preparation_path()), "--output", str(out), "--arm", arm]
    if resume:
        cmd += ["--resume", str(resume)]
    if cache:
        cmd += ["--cache", str(cache)]
    if checkpoint_blocks:
        cmd += ["--checkpoint-blocks"]
    return cmd


def _run_job(arm: str, seed: int, gpu: int, state: dict, checkpoint_blocks: bool = False, attempt: int = 1) -> int:
    d = lib.run_dir(arm, seed)
    if (d / "result.json").exists():
        lib.log(f"skip complete {arm}/s{seed}"); return 0
    prep = json.loads(_preparation_path().read_text())
    cache = Path(prep["cache"]["dir"]) if prep["cache"]["verified"] else None
    used, _ = lib.gpu_free(gpu)
    if used > 2000:
        lib.log(f"GPU {gpu} has {used} MiB in use; waiting up to 30 min")
        for _ in range(60):
            time.sleep(30)
            used, _ = lib.gpu_free(gpu)
            if used <= 2000:
                break
        if used > 2000:
            raise SystemExit(f"GPU {gpu} busy; refusing to start {arm}/s{seed}")
    resume = d / "last.pt" if (d / "last.pt").exists() else None
    cmd = _train_cmd(arm, seed, d, resume, cache, checkpoint_blocks)
    lp = lib.LOGS / f"{arm}_s{seed}.log"; lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a") as lf:
        lf.write(f"# {lib.now()} CUDA_VISIBLE_DEVICES={gpu} attempt={attempt} resume={bool(resume)} checkpoint_blocks={checkpoint_blocks}\n"); lf.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2"), stdout=lf, stderr=subprocess.STDOUT)
        state["jobs"][-1].update(pid=p.pid, started=lib.now(), log=str(lp.relative_to(ROOT)), command=" ".join(cmd), cuda_visible_devices=str(gpu))
        lib.atomic_json(lib.OUT / "queue_status.json", state)
        lib.log(f"spawn {arm}/s{seed} on GPU {gpu} pid={p.pid} attempt={attempt} resume={bool(resume)}")
        rc = p.wait()
    lib.log(f"done {arm}/s{seed} on GPU {gpu} rc={rc}")
    return rc


def _lane(gpu: int, jobs: list, state: dict, phase: str) -> dict:
    """Run jobs sequentially on one physical GPU; returns {job: rc}."""
    codes = {}
    for arm, seed in jobs:
        for attempt in (1, 2):
            state["jobs"].append({"phase": phase, "arm": arm, "seed": seed, "gpu": gpu, "attempt": attempt})
            rc = _run_job(arm, seed, gpu, state, checkpoint_blocks=(attempt == 2 and rc_is_oom(arm, seed)), attempt=attempt)
            state["jobs"][-1].update(rc=rc, finished=lib.now())
            lib.atomic_json(lib.OUT / "queue_status.json", state)
            codes[(arm, seed)] = rc
            if rc == 0:
                break
            if attempt == 1 and rc_is_oom(arm, seed):
                lib.log(f"{arm}/s{seed} hit OOM; retrying once with activation checkpointing (lossless)")
                continue
            break
    return codes


def rc_is_oom(arm: str, seed: int) -> bool:
    p = lib.LOGS / f"{arm}_s{seed}.log"
    if not p.exists():
        return False
    tail = p.read_text()[-20000:]
    return "out of memory" in tail.lower() or "CUDA error: out of memory" in tail or "OutOfMemoryError" in tail


def stage_select1(args) -> dict:
    """Stage 1 (plan §4.1): ascending s42 score; exact ties → lower batch-1 inference latency, fewer parameters, ID order.  phase1a_1_nc_audit
    F1: the tie-break latency is the real batch-1 p50 (``summary/latency.json`` when it exists, otherwise the smoke batch-1 timing); the
    smoke batch-8 timing is carried separately (``latency_p50_ms_batch8_smoke``) and never enters the sort key.  The historical
    selection_stage1.json / ranking are not re-written (no tie occurred; batch-8 vs batch-1 ordering is the same)."""
    import phase1a_1_audit_lib as alib
    rows = []
    for arm in lib.ARMS:
        r = lib.result_summary(arm, lib.SEED_SCREEN)
        lat = lib.SMOKE / f"{arm}_s42" / "smoke.json"
        if r is None:
            rows.append({"arm": arm, "complete": False}); continue
        r["complete"] = True
        rows.append(r)
    lat_path = lib.SUMMARY / "latency.json"
    latency_runs = json.loads(lat_path.read_text())["runs"] if lat_path.exists() else {}
    batch1 = {r["arm"]: latency_runs[f"{r['arm']}_s42"]["latency_p50_ms"] for r in rows if r.get("complete") and f"{r['arm']}_s42" in latency_runs}
    smoke = {}
    for r in rows:
        p = lib.SMOKE / f"{r['arm']}_s42" / "smoke.json"
        if p.exists():
            s = json.loads(p.read_text()); smoke[r["arm"]] = s
    batch1_fallback = {a: s["infer_ms_batch1"] for a, s in smoke.items() if a not in batch1}
    batch8 = {a: s["infer_ms_batch8"] for a, s in smoke.items()}
    complete = [r for r in rows if r.get("complete")]
    if len(complete) < len(lib.ARMS):
        missing = [r["arm"] for r in rows if not r.get("complete")]
        sel = {"status": "incomplete", "missing_arms": missing, "finalists": None, "rule": "no winner is announced with a missing arm"}
        lib.atomic_json(lib.SUMMARY / "selection_stage1.json", sel); print(json.dumps(sel)); return sel
    complete = alib.screen_rows_with_latency(complete, {**batch1_fallback, **batch1}, batch8)
    for r in complete:
        r["latency_source"] = "batch-1 p50 (summary/latency.json)" if r["arm"] in batch1 else ("batch-1 smoke timing (infer_ms_batch1)" if r["arm"] in batch1_fallback else "missing")
    ranked = lib.rank_screen(complete)
    sel = {"status": "complete", "ranked": [{k: r.get(k) for k in ("arm", "score", "t2m_K", "parameters", "best_epoch", "latency_p50_ms", "latency_source", "latency_p50_ms_batch8_smoke")} for r in ranked], "finalists": [r["arm"] for r in ranked[:2]],
           "rule": "ascending s42 2021 score; exact ties → lower batch-1 p50 inference latency, fewer parameters, ID order; only the two finalists get seed 43 (single-seed screening may miss good models)",
           "not_replaced_if_A_absent": True, "latency_note": "tie-break uses the real batch-1 p50; the smoke batch-8 timing is reported separately and does not enter the ranking", "generated": lib.now()}
    lib.atomic_json(lib.SUMMARY / "selection_stage1.json", sel)
    print(json.dumps(sel, indent=1)); return sel


def stage_queue(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                     # the driver itself never touches a GPU
    lib.LOGS.mkdir(parents=True, exist_ok=True); lib.SUMMARY.mkdir(parents=True, exist_ok=True)
    lock = lib.OUT / "queue.lock"
    if lock.exists():
        old = lock.read_text().strip()
        try:
            os.kill(int(old), 0); lib.log(f"queue already running pid={old}"); return 0
        except Exception:  # noqa: BLE001
            pass
    lock.write_text(str(os.getpid()))
    for g in args.gpus:
        if g not in (2, 3):
            raise SystemExit("only physical GPU 2 / 3 are allowed")
    prep = json.loads(_preparation_path().read_text())
    if not prep.get("complete"):
        raise SystemExit("run --stage prepare first")
    budget = json.loads((lib.PROFILE / "budget.json").read_text())
    if not budget["within_budget"]:
        raise SystemExit(f"budget estimate {budget['total_gpu_h_estimate']:.1f} GPU·h exceeds {lib.BUDGET_GPU_H}; report a feasible budget instead of shortening arms")
    try:
        state = {"pid": os.getpid(), "gpus": args.gpus, "started": lib.now(), "git": git_state(), "jobs": [], "phase": args.phase, "budget_total_gpu_h_estimate": budget["total_gpu_h_estimate"]}
        if (lib.OUT / "queue_status.json").exists():
            old = json.loads((lib.OUT / "queue_status.json").read_text()); state["restarts"] = old.get("restarts", []) + [{k: old.get(k) for k in ("pid", "started", "finished", "phase")}]
            state["jobs"] = old.get("jobs", [])
        # lanes: the two longest arms first (one per card), then the two shortest
        order = sorted(lib.ARMS, key=lambda a: -budget["per_arm"][a]["wall_h_two_concurrent"])
        lanes = {args.gpus[0]: [(order[0], 42), (order[2], 42)], args.gpus[1]: [(order[1], 42), (order[3], 42)]}
        state["lanes_s42"] = {str(k): v for k, v in lanes.items()}
        lib.atomic_json(lib.OUT / "queue_status.json", state)
        import threading
        results = {}

        def lane_worker(gpu):
            results[gpu] = _lane(gpu, lanes[gpu], state, "s42")
        ths = [threading.Thread(target=lane_worker, args=(g,)) for g in args.gpus]
        for t in ths: t.start()
        for t in ths: t.join()
        s42_rc = {k: v for g in results for k, v in results[g].items()}
        state["s42_rc"] = {f"{a}_s{s}": rc for (a, s), rc in s42_rc.items()}
        if any(rc != 0 for rc in s42_rc.values()):
            state["phase"] = "s42_failed"; lib.atomic_json(lib.OUT / "queue_status.json", state)
            lib.log("an s42 arm failed twice; no winner will be announced — stopping before selection"); return 1
        state["phase"] = "select1"; lib.atomic_json(lib.OUT / "queue_status.json", state)
        sel = stage_select1(args)
        if sel["status"] != "complete":
            state["phase"] = "select1_incomplete"; lib.atomic_json(lib.OUT / "queue_status.json", state); return 1
        fins = sel["finalists"]
        f_order = sorted(fins, key=lambda a: -budget["per_arm"][a]["wall_h_two_concurrent"])
        lanes43 = {args.gpus[0]: [(f_order[0], 43)], args.gpus[1]: [(f_order[1], 43)]}
        state["lanes_s43"] = {str(k): v for k, v in lanes43.items()}; state["phase"] = "s43"; lib.atomic_json(lib.OUT / "queue_status.json", state)
        results = {}
        ths = [threading.Thread(target=lambda g=g: results.update({g: _lane(g, lanes43[g], state, "s43")})) for g in args.gpus]
        for t in ths: t.start()
        for t in ths: t.join()
        rc43 = {k: v for g in results for k, v in results[g].items()}
        state["s43_rc"] = {f"{a}_s{s}": rc for (a, s), rc in rc43.items()}
        if any(rc != 0 for rc in rc43.values()):
            state["phase"] = "s43_failed"; lib.atomic_json(lib.OUT / "queue_status.json", state); lib.log("an s43 arm failed twice; stopping before decision"); return 1
        state["phase"] = "eval"; lib.atomic_json(lib.OUT / "queue_status.json", state)
        for stage in ("eval", "latency"):
            cmd = [PY, "-u", __file__, "--stage", stage, "--gpu", str(args.gpus[0])]
            rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpus[0])))
            if rc != 0:
                state["phase"] = f"{stage}_failed"; lib.atomic_json(lib.OUT / "queue_status.json", state); return 1
        state["phase"] = "decide"; lib.atomic_json(lib.OUT / "queue_status.json", state)
        subprocess.call([PY, "-u", __file__, "--stage", "decide"], cwd=ROOT)
        subprocess.call([PY, "-u", __file__, "--stage", "report"], cwd=ROOT)
        state["phase"] = "done"; state["finished"] = lib.now(); lib.atomic_json(lib.OUT / "queue_status.json", state)
    finally:
        lock.unlink(missing_ok=True)
    lib.log("queue finished")
    return 0


# ---------------------------------------------------------------------------------------------
# evaluation (per-cycle sufficient statistics of the best checkpoint), latency
# ---------------------------------------------------------------------------------------------
def _eval_worker(args):
    import torch
    from torch.utils.data import DataLoader
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dev = lib.device_guard(); device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    stats = lib.loss_statistics()
    ds = lib.NCStateDataset("val", cache_dir=Path(args.cache) if args.cache else None)
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lib.nc_collate, num_workers=4, pin_memory=True, multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4)
    strata = lib.stratum_masks({})
    per = []
    if args.kind == "background":
        res = lib.evaluate(None, loader, device, stats, per_cycle=per, strata=strata); model_info = {"kind": "background", "parameters": 0}
    elif args.kind == "legacy":
        ck = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        sd = {k[len("model."):]: v for k, v in ck["model"].items()} if any(k.startswith("model.") for k in ck["model"]) else ck["model"]
        model = lib.models.LegacyCNN(128, 4); model.load_state_dict(sd, strict=True); model.to(device).eval()
        res = lib.evaluate(model, loader, device, stats, per_cycle=per, strata=strata); model_info = {"kind": "legacy_tiny_nc30", "parameters": lib.models.parameter_count(model), "ckpt": args.ckpt, "ckpt_sha256": lib.sha256_file(Path(args.ckpt))}
    else:
        arm, seed = args.arm, int(args.seed)
        ckpt = lib.run_dir(arm, seed) / "best.pt"
        model = lib.make_model(arm, seed).to(device); model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"], strict=True); model.eval()
        torch.cuda.reset_peak_memory_stats()
        res = lib.evaluate(model, loader, device, stats, per_cycle=per, strata=strata); model_info = {"kind": arm, "seed": seed, "parameters": lib.models.parameter_count(model), "ckpt": str(ckpt), "ckpt_sha256": lib.sha256_file(ckpt), "peak_memory_MiB_infer": torch.cuda.max_memory_allocated() / 2**20}
    name = args.name
    with (lib.EVAL / f"per_cycle_{name}.jsonl").open("w") as f:
        for r in per:
            f.write(json.dumps(r) + "\n")
    import phase1a_1_audit_lib as alib
    sse_tot = np.sum([r["sse"] for r in per], 0)
    out = {"name": name, **model_info, "score": res["score"], "t2m_K": res["physical_rmse_by_channel"]["2m_temperature"], "cycles": res["cycles"], "denominator": res["denominator"],
           "group_weighted_mse": res["group_weighted_mse"], "group_fraction": res["group_fraction"], "group_diagnostics": lib.group_diagnostics(sse_tot, res["denominator"], np.asarray(stats["loss_weights"])),
           "group_metrics_v2": alib.group_metrics(sse_tot, res["denominator"], stats["loss_weights"]),   # phase1a_1_nc_audit F2: explicit contribution-sqrt / normalised-RMSE / share semantics
           "physical_rmse_by_channel": res["physical_rmse_by_channel"], "baseline0_score": res["baseline0_score"], "data_signature": ds.signature, "device": dev, "cache": bool(args.cache), "finished": lib.now(),
           "per_cycle_file": str((lib.EVAL / f"per_cycle_{name}.jsonl").relative_to(ROOT))}
    lib.atomic_json(lib.EVAL / f"summary_{name}.json", out)
    print(json.dumps({k: out[k] for k in ("name", "score", "t2m_K", "cycles")}))


def stage_eval(args):
    lib.EVAL.mkdir(parents=True, exist_ok=True)
    prep = json.loads(_preparation_path().read_text())
    cache = Path(prep["cache"]["dir"]) if prep["cache"]["verified"] else None
    jobs = [("background", "background", [])]
    for tag, d in (("legacy_nc30_s42", lib.LEGACY_TINY_NC30_S42), ("legacy_nc30_s43", lib.LEGACY_TINY_NC30_S43)):
        if (d / "best.pt").exists():
            jobs.append((tag, "legacy", ["--ckpt", str(d / "best.pt")]))
    done = []
    for arm in lib.ARMS:
        for seed in (lib.SEED_SCREEN, lib.SEED_CONFIRM):
            if lib.result_summary(arm, seed):
                jobs.append((lib.run_name(arm, seed), "arm", ["--arm", arm, "--seed", str(seed)]))
    anchor_ok = None
    for name, kind, extra in jobs:
        if (lib.EVAL / f"summary_{name}.json").exists() and not args.force:
            done.append(name); continue
        cmd = [PY, "-u", __file__, "--stage", "_eval", "--gpu", str(args.gpu), "--kind", kind, "--name", name] + extra + (["--cache", str(cache)] if cache else [])
        rc = subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)))
        if rc != 0:
            raise SystemExit(f"eval failed for {name}")
        s = json.loads((lib.EVAL / f"summary_{name}.json").read_text())
        if name == "legacy_nc30_s42":
            anchor_ok = abs(s["score"] - lib.LEGACY_ANCHOR["score"]) <= 1e-5 and abs(s["t2m_K"] - lib.LEGACY_ANCHOR["t2m"]) <= 1e-5
            if not anchor_ok:
                raise SystemExit(f"legacy anchor mismatch in eval: {s['score']} {s['t2m_K']}")
        if kind == "arm":                                      # the post-hoc pass must reproduce the training-time best score
            r = lib.result_summary(*_parse_name(name))
            if abs(r["score"] - s["score"]) > 1e-6:
                raise SystemExit(f"post-hoc score {s['score']} differs from training-time best {r['score']} for {name}")
        done.append(name)
    # consistency: all files share the same cycle list and the same background SSE
    rec = {"evaluated": done, "legacy_anchor_ok": anchor_ok, "generated": lib.now()}
    lib.atomic_json(lib.EVAL / "index.json", rec); print(json.dumps(rec))


def _parse_name(name: str):
    arm, seed = name.split("_s"); return arm, int(seed)


def _latency_worker(args):
    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    dev = lib.device_guard(); device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    out = {}
    for arm in lib.ARMS:
        for seed in (lib.SEED_SCREEN, lib.SEED_CONFIRM):
            ck = lib.run_dir(arm, seed) / "best.pt"
            if not ck.exists():
                continue
            model = lib.make_model(arm, seed).to(device); model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"], strict=True); model.eval()
            x = torch.randn(1, 82, 121, 240, device=device); g = lib.static_tensor().to(device)[None]
            with torch.inference_mode():
                for _ in range(lib.LATENCY_WARMUP):
                    model(x, g)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(lib.LATENCY_RUNS):
                    torch.cuda.synchronize(); t0 = time.perf_counter(); model(x, g); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
            ts = np.asarray(ts)
            out[lib.run_name(arm, seed)] = {"latency_p50_ms": float(np.median(ts)), "latency_p95_ms": float(np.percentile(ts, 95)), "latency_mean_ms": float(ts.mean()), "n": int(len(ts)), "warmup": lib.LATENCY_WARMUP,
                                            "peak_memory_MiB_infer": torch.cuda.max_memory_allocated() / 2**20, "parameters": lib.models.parameter_count(model), "batch": 1, "io": "resident input, no loader", "device": dev, "ckpt_sha256": lib.sha256_file(ck)}
            lib.log(f"latency {arm}_s{seed}: p50 {out[lib.run_name(arm, seed)]['latency_p50_ms']:.2f} ms p95 {out[lib.run_name(arm, seed)]['latency_p95_ms']:.2f} ms")
    lib.atomic_json(lib.SUMMARY / "latency.json", {"measured": lib.now(), "runs": out})
    print(json.dumps({k: {kk: round(v[kk], 3) for kk in ("latency_p50_ms", "latency_p95_ms", "peak_memory_MiB_infer")} for k, v in out.items()}, indent=1))


def stage_latency(args):
    lib.SUMMARY.mkdir(parents=True, exist_ok=True)
    rc = subprocess.call([PY, "-u", __file__, "--stage", "_latency", "--gpu", str(args.gpu)], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu)))
    if rc != 0:
        raise SystemExit("latency measurement failed")


# ---------------------------------------------------------------------------------------------
# decision + report
# ---------------------------------------------------------------------------------------------
def _load_per_cycle(name: str):
    recs = lib.load_jsonl(lib.EVAL / f"per_cycle_{name}.jsonl")
    recs.sort(key=lambda r: r["valid_time"])
    return recs


def _day_matrix(recs: list[dict]):
    """Day mapping of one model's per-cycle records.  phase1a_1_nc_audit F1: the axis is first validated against the frozen 2021 six-hourly
    UTC axis (sorted / unique / four phases per day / hour field consistent; missing, duplicated or shifted cycles raise) and the mapping
    is built from the validated axis — never from a date set, an intersection or another arm's mapping."""
    import phase1a_1_audit_lib as alib
    ax = alib.validate_time_axis([r["valid_time"] for r in recs], [r.get("hour") for r in recs])
    if not ax["ok"]:
        raise SystemExit(f"per-cycle time axis invalid: {ax['failures']}")
    times = [pd.Timestamp(r["valid_time"]) for r in recs]
    days, day_of_cycle, den_by_day = alib.day_axis(times, [r["den"] for r in recs])
    return days, day_of_cycle, den_by_day


def decide_core(records_by_model: dict, latency_runs: dict, group_rmse_by_model: dict, history_by_model: dict, legacy_scores: dict, candidate_scores: dict,
                weights, seeds=(42, 43), n_boot: int | None = None) -> dict:
    """Pure stage-2 decision (plan §4) on already loaded inputs — used by ``stage_decide`` and by the phase1a_1_nc_audit recomputation
    (which never writes into the mother run directory).  ``records_by_model``: {name: per-cycle records} for background, the two finalists
    × two seeds; ``latency_runs`` / ``group_rmse_by_model`` {name: …}; ``history_by_model`` {(arm, seed): ledger rows}; ``legacy_scores``
    {seed: score}; ``candidate_scores`` {arm: {seed: score}} of every candidate with a result.  The per-cycle records of all models are
    aligned on the frozen axis with full checks (``phase1a_1_audit_lib.align_records``)."""
    import phase1a_1_audit_lib as alib
    fins = sorted({n.split("_s")[0] for n in records_by_model if n != "background"})
    if len(fins) != 2:
        raise ValueError(f"exactly two finalists expected, got {fins}")
    aligned = alib.align_records(records_by_model)                        # raises PairedDataError listing every failure
    sse_by_model = {(a, s): aligned["sse"][f"{a}_s{s}"] for a in fins for s in seeds}
    rec = alib.recompute_decision_from_models(sse_by_model, aligned["den"], aligned["day_of_cycle"], np.asarray(weights), seeds=seeds, n_boot=n_boot)
    boot = rec["bootstrap"]
    costs_by_arm = {arm: {"latency_p50_ms": float(np.mean([latency_runs[lib.run_name(arm, s)]["latency_p50_ms"] for s in seeds])), "peak_memory_MiB": max(latency_runs[lib.run_name(arm, s)]["peak_memory_MiB_infer"] for s in seeds),
                           "parameters": latency_runs[lib.run_name(arm, 42)]["parameters"], "arm": arm} for arm in fins}
    costs = {f"{arm}_s{s}": latency_runs[lib.run_name(arm, s)] for arm in fins for s in seeds}
    groups = {arm: {g: {"mean": float(np.mean([group_rmse_by_model[lib.run_name(arm, s)][g] for s in seeds])), "per_seed": {str(s): group_rmse_by_model[lib.run_name(arm, s)][g] for s in seeds}} for g in group_rmse_by_model[lib.run_name(arm, seeds[0])]} for arm in fins}
    final_scores = {arm: {str(s): rec["scores"][f"{arm}_s{s}"] for s in seeds} for arm in fins}
    dec = lib.decide(final_scores, costs_by_arm, boot["7"], {}, {})
    if dec.get("recommended"):
        trend = lib.trend_review({s: history_by_model[(dec["recommended"], s)] for s in seeds})
        grp = lib.group_review(groups, dec["recommended"], dec["H"] if dec["recommended"] == dec["L"] else dec["L"])
        dec = lib.decide(final_scores, costs_by_arm, boot["7"], trend, grp)
        dec["trend_detail"] = trend["detail"]; dec["group_detail"] = grp["detail"]
    legacy_mean = float(np.mean([legacy_scores[s] for s in seeds])) if all(s in legacy_scores for s in seeds) else None
    verdict = alib.candidates_vs_legacy(candidate_scores, legacy_scores, required_seeds=seeds)
    dec.update(finalists=fins, finalist_scores=final_scores, bootstrap=boot, costs_by_arm=costs_by_arm, costs_per_seed=costs, group_diagnostics_2seed_mean=groups,
               legacy_reference={"per_seed": {f"legacy_nc30_s{s}": {"score": v} for s, v in legacy_scores.items()}, "mean_score": legacy_mean},
               all_complete_candidates_behind_legacy=verdict["verdict_all_complete_candidates_behind_legacy"], candidates_vs_legacy=verdict,
               note_on_scope="intervals reflect only the temporal sampling variability of the 2021 validation year; they do not cover model selection, screening or the seed population; 2022/2023 untouched; analysis field only (no forecast claim)",
               paired_checks=aligned["checks"], generated=lib.now(), git=git_state())
    return dec


def stage_decide(args):
    import phase1a_1_audit_lib as alib
    sel = json.loads((lib.SUMMARY / "selection_stage1.json").read_text())
    if sel["status"] != "complete":
        raise SystemExit("stage-1 selection incomplete")
    fins = sel["finalists"]
    stats = lib.loss_statistics(); weights = np.asarray(stats["loss_weights"])
    lat = json.loads((lib.SUMMARY / "latency.json").read_text())["runs"]
    records = {"background": _load_per_cycle("background")}
    group_rmse, hist = {}, {}
    for arm in fins:
        for seed in (lib.SEED_SCREEN, lib.SEED_CONFIRM):
            name = lib.run_name(arm, seed)
            records[name] = _load_per_cycle(name)
            s = json.loads((lib.EVAL / f"summary_{name}.json").read_text())
            group_rmse[name] = {g: v["group_rmse_normalized"] for g, v in s["group_diagnostics"].items()}
            hist[(arm, seed)] = lib.load_jsonl(lib.run_dir(arm, seed) / "epochs.jsonl")
    legacy = {}
    for tag in ("legacy_nc30_s42", "legacy_nc30_s43"):
        p = lib.EVAL / f"summary_{tag}.json"
        if p.exists():
            legacy[int(tag[-2:])] = json.loads(p.read_text())["score"]
    candidate_scores = {arm: {s: r["score"] for s in (42, 43) if (r := lib.result_summary(arm, s)) is not None} for arm in lib.ARMS}
    candidate_scores = {a: v for a, v in candidate_scores.items() if v}
    dec = decide_core(records, lat, group_rmse, hist, legacy, candidate_scores, weights)
    def _rel(p):
        return str(p.relative_to(ROOT)) if ROOT in Path(p).parents else str(p)
    dec["candidate_list"] = [{"arm": a, "seed": s, "checkpoint": _rel(lib.run_dir(a, s) / "best.pt"), "sha256": lib.sha256_file(lib.run_dir(a, s) / "best.pt") if (lib.run_dir(a, s) / "best.pt").exists() else None, "score": dec["finalist_scores"][a][str(s)]} for a in fins for s in (42, 43)]
    dec["default_nc_overwritten"] = False; dec["phase1b_started"] = False
    lib.atomic_json(lib.SUMMARY / "decision.json", dec)
    print(json.dumps({k: dec[k] for k in ("L", "H", "r_percent", "ci95_7day", "same_direction_both_seeds", "status", "recommended", "decision", "needs_manual_review", "review_flags", "all_complete_candidates_behind_legacy")}, indent=1, default=str))


def stage_report(args):
    from phase1a_report import write_report
    write_report(lib)


STAGES = {"preflight": stage_preflight, "cache": stage_cache, "smoke": stage_smoke, "profile": stage_profile, "budget": stage_budget, "prepare": stage_prepare, "queue": stage_queue,
          "select1": stage_select1, "eval": stage_eval, "latency": stage_latency, "decide": stage_decide, "report": stage_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--arm", default=None, choices=lib.ARMS)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--phase", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify", type=int, default=64)
    ap.add_argument("--io-n", type=int, default=96)
    ap.add_argument("--val-n", type=int, default=48)
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--kind", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()
    if args.stage == "_anchor":
        _anchor_worker(args); return
    if args.stage == "_smoke":
        _smoke_worker(args); return
    if args.stage == "_reader":
        _reader_worker(args); return
    if args.stage == "_val":
        _val_worker(args); return
    if args.stage == "_eval":
        _eval_worker(args); return
    if args.stage == "_latency":
        _latency_worker(args); return
    if args.stage == "status":
        out = {"queue": json.loads((lib.OUT / "queue_status.json").read_text()) if (lib.OUT / "queue_status.json").exists() else None, "gpu": lib.gpu_state(), "tmux": tmux_state(),
               "runs": [lib.result_summary(a, s) for a in lib.ARMS for s in (42, 43) if lib.result_summary(a, s)], "selection": json.loads((lib.SUMMARY / "selection_stage1.json").read_text()) if (lib.SUMMARY / "selection_stage1.json").exists() else None,
               "decision": {k: v for k, v in json.loads((lib.SUMMARY / "decision.json").read_text()).items() if k in ("status", "recommended", "r_percent", "ci95_7day", "decision")} if (lib.SUMMARY / "decision.json").exists() else None}
        for p in sorted(lib.RUNS.glob("*/seed*/")):
            if not (p / "result.json").exists():
                tj = p / "training.jsonl"; ep = p / "epochs.jsonl"
                out["runs"].append({"run": str(p.relative_to(lib.OUT)), "status": "running-or-interrupted", "step": lib.load_jsonl(tj)[-1]["step"] if tj.exists() else 0, "epochs_done": len(lib.load_jsonl(ep))})
        print(json.dumps(out, indent=1, default=str)); return
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
