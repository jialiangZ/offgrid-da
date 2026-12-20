"""Trainer process for one Phase 1A arm (``phase1a_nc_selection``).

The optimisation loop mirrors ``scripts/train_step8_5_scaling.py::main`` step by step (same seeding, same ``randperm(seed + epoch)``
sample order, same AdamW / warmup-cosine schedule, same balanced loss and the same 82-channel 2021 validation metric, same
checkpoints and per-epoch ledger).  Differences, all deliberate and recorded in ``config.json``: static background-correction
models (T / S / A / P) taking ``xb`` + the standardised static fields, the Phase 1A read-only data adapter (optionally through the
verified compact cache), and an optional activation-checkpointing flag (lossless memory saving, recorded when used).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import error_balanced_trainer as trainer  # noqa: E402  (atomic_checkpoint only)
from error_balanced import balanced_loss  # noqa: E402
import phase1a_nc_lib as lib  # noqa: E402


def reload_checks(model, output_dir: Path, x: torch.Tensor, g: torch.Tensor, build_clone, best_loader, strict: bool = True) -> dict:
    """End-of-training reload checks (phase1a_1_nc_audit F3 naming).  ``model`` is in the trained *last* state; ``last.pt`` is reloaded into a
    freshly built clone and must reproduce the in-memory output bitwise (``last_checkpoint_reload_exact``); then ``best_loader(ckpt)`` puts
    ``model`` into the selected state, ``best.pt`` is reloaded into another fresh clone and must reproduce it bitwise
    (``best_checkpoint_reload_exact``), and analysis must equal xb + increment exactly.  ``strict`` raises on any mismatch.  No training
    is involved, so the function is unit-tested on CPU with a tiny model."""
    output_dir = Path(output_dir)
    g1 = g.expand(x.shape[0], -1, -1, -1)
    with torch.inference_mode():
        model.eval()
        out = model(x, g1)["analysis"]
        out_zero_static = model(x, torch.zeros_like(g1))["analysis"]
        out_shifted_static = model(x, torch.roll(g1, 60, dims=-1))["analysis"]
        clone = build_clone()
        clone.load_state_dict(torch.load(output_dir / "last.pt", map_location="cpu", weights_only=False)["model"], strict=True)
        clone.eval()
        out_clone = clone(x, g1)["analysis"]
        last_exact = bool(torch.equal(out_clone, out)); last_diff = float((out_clone - out).abs().max())
        best_ckpt = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=False)
        best_loader(best_ckpt)                                           # model ← selected state (strict load, eval)
        o_best = model(x, g1)
        clone2 = build_clone()
        clone2.load_state_dict(best_ckpt["model"], strict=True)
        clone2.eval()
        out_best_clone = clone2(x, g1)["analysis"]
        best_exact = bool(torch.equal(out_best_clone, o_best["analysis"])); best_diff = float((out_best_clone - o_best["analysis"]).abs().max())
        add_exact = bool(torch.equal(o_best["analysis"], x + o_best["increment"]))
    hist0 = lib.load_jsonl(output_dir / "validation.jsonl")[0]
    checks = {"observations_unused": True,
              "last_checkpoint_reload_exact": last_exact, "best_checkpoint_reload_exact": best_exact, "checkpoint_reload_exact": last_exact,   # legacy alias (measured last.pt only)
              "output_finite": bool(torch.isfinite(out).all()), "best_output_finite": bool(torch.isfinite(o_best["analysis"]).all()),
              "analysis_equals_xb_plus_increment_exact_best": add_exact,
              "static_sensitivity_normalized_last_state": float((out - out_zero_static).abs().max()), "static_roll_sensitivity_normalized_last_state": float((out - out_shifted_static).abs().max()),
              "identity_at_init": bool(abs(hist0["score"] - hist0["baseline0_score"]) == 0.),
              "last_reload_max_abs_diff": last_diff, "best_reload_max_abs_diff": best_diff, "best_step_in_checkpoint": best_ckpt.get("step"), "best_epoch_in_checkpoint_0based": best_ckpt.get("best_epoch"),
              "checks_semantics": "last_checkpoint_reload_exact: fresh clone reloaded from last.pt reproduces the in-memory last state bitwise; best_checkpoint_reload_exact: fresh clone reloaded from best.pt reproduces the in-memory selected state bitwise; the historical key checkpoint_reload_exact measured last.pt only and is kept as an alias"}
    if strict and not (last_exact and best_exact and add_exact):
        raise RuntimeError(f"checkpoint reload check failed: {checks}")
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--preparation", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--arm", choices=lib.ARMS, required=True)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-after-steps", type=int, default=None, help="debug/test hook: save last.pt and exit after this many steps in this process")
    ap.add_argument("--cache", type=Path, default=None, help="compact float32 cache directory (verified against the direct path in preflight)")
    ap.add_argument("--checkpoint-blocks", action="store_true", help="activation checkpointing per block (lossless memory saving)")
    ap.add_argument("--loader-workers", type=int, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["arm"] != args.arm:
        raise ValueError("config arm mismatch")
    config_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    seed = int(cfg["seed"]); arm = args.arm
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device_info = lib.device_guard()                     # raises unless exactly one allowed physical GPU (2 / 3) with matching UUID
    device = torch.device("cuda:0")
    print(f"DEVICE cuda:0 -> {device_info['name']} | physical GPU {device_info['physical_index']} uuid {device_info['uuid']} | "
          f"free/total MiB {torch.cuda.mem_get_info()[0] // 2**20}/{torch.cuda.mem_get_info()[1] // 2**20} | arm={arm} seed={seed} checkpoint_blocks={args.checkpoint_blocks}", flush=True)
    prep = json.loads(args.preparation.read_text())
    if not prep["complete"]:
        raise ValueError("Phase 1A preparation did not pass")
    stats = lib.loss_statistics()
    if prep["loss_statistics_sha256"] != cfg["loss_statistics_sha256"] or prep["loss_statistics_sha256"] != lib.sha256_file(lib.LOSS_STATS):
        raise ValueError("Loss statistics changed")
    if prep["static_standardized_sha256"] != cfg["static_standardized_sha256"] or prep["static_standardized_sha256"] != lib.static_sha():
        raise ValueError("Static standardisation changed")
    if prep["normalization_sha256"] != cfg["normalization_sha256"]:
        raise ValueError("Normalisation changed")
    cache_dir = Path(args.cache) if args.cache else None
    if cache_dir is not None and not prep.get("cache", {}).get("verified", False):
        raise ValueError("compact cache requested but not verified in preparation.json")
    data = {s: lib.NCStateDataset(s, cache_dir=cache_dir) for s in ("train", "val")}
    for s, d in data.items():
        if prep["signatures"][s] != d.signature:
            raise ValueError(f"Prepared data signature changed for {s}")
    if len(data["train"]) != lib.TRAIN_CYCLES or len(data["val"]) != lib.VAL_CYCLES:
        raise ValueError("unexpected split sizes")
    g_static = lib.static_tensor().to(device)
    if args.trial:
        val_indices = np.linspace(0, len(data["val"]) - 1, cfg["trial_validation_cycles"], dtype=int).tolist()
    else:
        val_indices = list(range(len(data["val"])))
    workers = int(args.loader_workers if args.loader_workers is not None else cfg["loader_workers"])
    loader_args = {"batch_size": cfg["batch_size"], "collate_fn": lib.nc_collate, "num_workers": workers, "pin_memory": True} if not workers else \
        {"batch_size": cfg["batch_size"], "collate_fn": lib.nc_collate, "num_workers": workers, "pin_memory": True, "multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 4}
    val_loader = DataLoader(Subset(data["val"], val_indices), shuffle=False, **loader_args)
    batches_per_epoch = math.ceil(len(data["train"]) / cfg["batch_size"])
    max_steps = cfg["trial_steps"] if args.trial else cfg["epochs"] * batches_per_epoch
    model = lib.make_model(arm, seed, checkpoint_blocks=args.checkpoint_blocks).to(device)
    n_params = lib.models.parameter_count(model)
    if n_params != cfg["model_trainable_parameters"]:
        raise ValueError(f"parameter count {n_params} differs from the frozen config {cfg['model_trainable_parameters']}")
    params_by_module = {n: int(sum(p.numel() for p in m.parameters())) for n, m in model.named_children()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"],
                                  betas=tuple(cfg["optimizer"]["betas"]), eps=cfg["optimizer"]["eps"], amsgrad=cfg["optimizer"]["amsgrad"])
    warmup = min(cfg["warmup_steps"], max_steps // 4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lib.lr_schedule(step, warmup, max_steps))
    args.output.mkdir(parents=True, exist_ok=True)
    step, best, best_step, best_epoch, bad_epochs = 0, float("inf"), None, None, 0
    resume_signature = {"config_sha256": config_sha, "data": prep["signatures"], "kind": arm, "trial": args.trial, "max_steps": max_steps, "cache": bool(cache_dir)}
    # activation checkpointing is numerically identical (unit-tested) and therefore not part of the resume signature; it is recorded in result.json
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt["signature"] != resume_signature:
            raise ValueError("Incompatible checkpoint/config/data on resume")
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        step, best, bad_epochs = ckpt["step"], ckpt["best"], ckpt["bad_epochs"]
        best_step, best_epoch = ckpt.get("best_step"), ckpt.get("best_epoch")
        random.setstate(ckpt["rng_python"]); np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"]); torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    start_step = step

    def save(name):
        trainer.atomic_checkpoint(args.output / name, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "step": step, "best": best, "best_step": best_step, "best_epoch": best_epoch, "bad_epochs": bad_epochs, "signature": resume_signature,
            "arm": arm, "seed": seed, "model_config": cfg["model"], "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all()})

    def validate(epoch=None):
        nonlocal best, best_step, best_epoch, bad_epochs
        t0 = time.time()
        result = lib.evaluate(model, val_loader, device, stats)
        result.update(step=step, learning_rate=optimizer.param_groups[0]["lr"], epoch=epoch, validation_seconds=time.time() - t0)
        with (args.output / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        print("VALIDATION", json.dumps({k: result[k] for k in ("step", "epoch", "score", "baseline0_score", "cycles", "learning_rate", "validation_seconds")}),
              "t2m", result["physical_rmse_by_channel"]["2m_temperature"], flush=True)
        if result["score"] < best:                           # strict: an exact tie keeps the earlier checkpoint
            best = result["score"]; best_step = step; best_epoch = epoch; bad_epochs = 0; save("best.pt")
        else:
            bad_epochs += 1
        return result

    if not args.resume:
        validate(epoch=-1)                                   # step-0 identity check (zero head → score == baseline0)
    train_seconds = 0.; data_seconds = 0.
    peak_step_MiB = 0.
    while step < max_steps:
        epoch = step // batches_per_epoch
        offset = (step % batches_per_epoch) * cfg["batch_size"]
        order = lib.sample_order(seed, epoch, len(data["train"]))[offset:]
        train_loader = DataLoader(Subset(data["train"], order), shuffle=False, generator=torch.Generator().manual_seed(seed + epoch), **loader_args)
        acc = {"loss_sum": 0., "gn_sum": 0., "clip_count": 0, "n": 0, "epoch_wall0": time.time()}
        t_prev_end = time.perf_counter()
        for batch in train_loader:
            model.train()
            x = batch["background_normalized"].to(device, non_blocking=True)
            target = batch["target_normalized"].to(device, non_blocking=True)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            data_wait = begin - t_prev_end                   # everything since the previous step ended: loader wait + host-to-device copy
            data_seconds += data_wait
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, g_static.expand(x.shape[0], -1, -1, -1))["analysis"]
            loss = balanced_loss(prediction, target, stats["loss_weights"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            train_seconds += elapsed
            t_prev_end = time.perf_counter()
            acc["loss_sum"] += float(loss); acc["gn_sum"] += float(gradient_norm)
            acc["clip_count"] += int(gradient_norm > cfg["gradient_clip"]); acc["n"] += 1
            step += 1
            if step % cfg["log_every_steps"] == 0 or step == 1:
                peak = torch.cuda.max_memory_allocated() / 2**20
                item = {"step": step, "epoch": epoch, "train_loss": float(loss), "gradient_norm": float(gradient_norm), "step_seconds": elapsed,
                        "data_wait_seconds": data_wait, "peak_memory_MiB": peak}
                with (args.output / "training.jsonl").open("a") as stream:
                    stream.write(json.dumps(item) + "\n")
                if step % (cfg["log_every_steps"] * 25) == 0:
                    print("TRAIN", json.dumps(item), flush=True)
            if step % cfg["save_every_steps"] == 0:
                save(f"step_{step}.pt"); save("last.pt")
            validate_now = step % cfg["trial_validate_every"] == 0 if args.trial else step % batches_per_epoch == 0
            if validate_now or step == max_steps:
                val = validate(epoch=epoch)
                if not args.trial and acc["n"]:
                    record = {"epoch": epoch, "step": step, "train_loss_mean": acc["loss_sum"] / acc["n"], "gradient_norm_mean": acc["gn_sum"] / acc["n"],
                              "clip_fraction": acc["clip_count"] / acc["n"], "steps": acc["n"], "epoch_wall_seconds": time.time() - acc["epoch_wall0"],
                              "validation_seconds": val["validation_seconds"], "validation_score": val["score"],
                              "validation_t2m_rmse_K": val["physical_rmse_by_channel"]["2m_temperature"], "baseline0_score": val["baseline0_score"],
                              "learning_rate_end": val["learning_rate"], "is_best_so_far": val["score"] == best,
                              "sample_order_sha256": lib.sample_order_hash(seed, epoch, len(data["train"])), "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20,
                              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
                    with (args.output / "epochs.jsonl").open("a") as stream:
                        stream.write(json.dumps(record) + "\n")
                    print("EPOCH", json.dumps(record), flush=True)
                    acc = {"loss_sum": 0., "gn_sum": 0., "clip_count": 0, "n": 0, "epoch_wall0": time.time()}
                if not args.trial and epoch == 9 and step == 10 * batches_per_epoch:
                    save("epoch10.pt")
            if step >= max_steps or (not args.trial and bad_epochs >= cfg["patience_epochs"]):
                break
            if args.stop_after_steps and (step - start_step) >= args.stop_after_steps:
                save("last.pt"); print("STOP_AFTER_STEPS", step, flush=True); return
        if not args.trial and bad_epochs >= cfg["patience_epochs"]:
            break
    if lib.load_jsonl(args.output / "validation.jsonl")[-1]["step"] != step:
        validate(epoch=step // batches_per_epoch if step % batches_per_epoch == 0 else None)
    save("last.pt")
    # ---- checks on the trained (last) state and on the selected (best) checkpoint --------------------------------
    # phase1a_1_nc_audit F3: the historical key ``checkpoint_reload_exact`` measured the reload of **last.pt** only; it is now named
    # ``last_checkpoint_reload_exact`` (old key kept as an alias with the same value) and the selected ``best.pt`` gets its own check.
    model.eval()
    first_batch = next(iter(val_loader))
    x = first_batch["background_normalized"].to(device)
    checks = reload_checks(model, args.output, x, g_static, lambda: lib.make_model(arm, seed, checkpoint_blocks=args.checkpoint_blocks).to(device),
                           best_loader=lambda ck: (model.load_state_dict(ck["model"], strict=True), model.eval()))
    best_ckpt = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"], strict=True)
    selected = lib.evaluate(model, val_loader, device, stats)
    hist = lib.load_jsonl(args.output / "validation.jsonl")
    result = {"kind": arm, "arm_label": cfg["arm_label"], "seed": seed, "trial": args.trial, "steps": step, "best_step": best_ckpt["step"], "best_epoch": best_ckpt.get("best_epoch"),
              "train_cycles": len(data["train"]), "validation_cycles": len(val_indices), "selected_validation": selected, "checks": checks,
              "parameters": n_params, "parameters_trainable": n_params, "parameters_by_module": params_by_module, "model_config": cfg["model"],
              "loss_statistics_sha256": cfg["loss_statistics_sha256"], "checkpoint_blocks": bool(args.checkpoint_blocks), "cache_used": bool(cache_dir),
              "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20, "device": device_info, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch_version": torch.__version__, "training_compute_seconds": train_seconds, "data_wait_seconds": data_seconds, "wall_seconds": time.time() - started,
              "signature": resume_signature, "git_head": lib.git_head(), "finished": lib.now(),
              "validation_history": [{k: r[k] for k in ("step", "epoch", "score", "baseline0_score", "learning_rate", "validation_seconds")} | {"t2m_rmse_K": r["physical_rmse_by_channel"]["2m_temperature"]} for r in hist]}
    lib.atomic_json(args.output / "result.json", result)
    print("COMPLETE", json.dumps({k: result[k] for k in ("kind", "seed", "steps", "best_step", "best_epoch", "parameters", "peak_memory_MiB")}), "score", selected["score"], flush=True)


if __name__ == "__main__":
    main()
