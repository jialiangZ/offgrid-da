"""Trainer for one obs_time arm (m1 / l6 / h6; experiment ID obs_time_pilot, Phase D-METAR).

Step-by-step mirror of ``scripts/train_step8_5_scaling.py`` (which mirrors the da_12 recipe): same seeding,
same ``randperm(seed + epoch)`` sample order, same AdamW / lambda-cosine schedule, same balanced loss and
82-channel validation metric, 30 epochs with early stopping disabled, epoch-10 checkpoint, per-epoch ledger,
resumable ``last.pt`` with full RNG state.  Differences: the observation inputs come from the obs_time token
cache (L6 token set; m1 restricted to the 1-h latest index) and the model carries the temporal module; the arm
controls only which history slots are visible (m1: latest slot with age <= 1 h; l6: latest slot; h6: all 6).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys_path = [str(ROOT / "src"), str(ROOT / "scripts")]
import sys
for p in sys_path:
    if p not in sys.path:
        sys.path.insert(0, p)

import error_balanced_trainer as trainer  # noqa: E402
from error_balanced import balanced_loss, latitude_weights, metrics  # noqa: E402
from offgrid_da.data.arches_training import atomic_json  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.obs_time.common import atomic_json as aj  # noqa: E402
import obs_time_lib as olib  # noqa: E402


def evaluate(model, loader, device, stats):
    if model:
        model.eval()
    sse = np.zeros(82); baseline = np.zeros(82); den = 0.; cycles = 0
    physical_std = np.array(stats["physical_std"])
    with torch.inference_mode():
        for batch in loader:
            x, o, hist, y = olib.pack(batch, device)
            prediction = x if model is None else model(x, o, hist)["analysis"]
            if not torch.isfinite(prediction).all():
                raise ValueError("Nonfinite evaluation")
            lat = latitude_weights(x).double()
            sse += ((prediction.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()
            baseline += ((x.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()
            den += float(lat.expand(len(x), 1, *x.shape[-2:]).sum()); cycles += len(x)
    result = metrics(sse, den, stats["loss_weights"], physical_std, CHANNELS)
    bg = metrics(baseline, den, stats["loss_weights"], physical_std, CHANNELS)
    return {**result, "baseline0_score": bg["score"], "baseline": bg, "cycles": cycles, "selection_metric": "dimensionless training-error-balanced RMSE"}


def observation_checks(model, batch, device, arm):
    """All-empty identity; sensitivity to the latest values; history visibility exactly as pre-registered."""
    model.eval()
    x, obs, hist, _ = olib.pack(batch, device)
    with torch.inference_mode():
        expected = model(x, obs, hist)["analysis"]
        empty = {k: v.clone() for k, v in obs.items()}; empty["observation_mask"].zero_()
        ehist = {**hist, "mask": torch.zeros_like(hist["mask"])}
        if not torch.equal(model(x, empty, ehist)["analysis"], x):
            raise ValueError("No-observation identity violated")
        changed = {k: v.clone() for k, v in obs.items()}
        changed["obs_values_normalized"][obs["observation_mask"]] += 1.
        sens = float((model(x, changed, hist)["analysis"] - expected).abs().max())
        if sens <= 1e-9:
            raise ValueError("Trained model is insensitive to observations")
        checks = {"empty_exact_identity": True, "value_sensitivity_normalized": sens}
        hmask = hist["mask"]                                   # [B, N, T]
        latest = hmask.float().argmax(-1)                      # [B, N] first valid slot = the latest report
        is_latest = torch.nn.functional.one_hot(latest, hmask.shape[-1]).bool() & hmask
        other = hmask & ~is_latest                             # slots other than the latest (visible only in h6)
        frac_other = float(other.sum() / hmask.sum().clamp_min(1))
        hist2 = {**hist, "values": hist["values"].clone()}
        hist2["values"][other] += 1.
        out2 = model(x, obs, hist2)["analysis"]
        hist_sens = float((out2 - expected).abs().max())
        checks["history_slots_other_than_latest_fraction"] = frac_other
        checks["history_sensitivity_normalized"] = hist_sens
        if arm == "h6":
            if other.any() and hist_sens <= 1e-9:
                raise ValueError("H6 model is insensitive to history slots")
        else:
            if hist_sens != 0.:
                raise ValueError(f"{arm} output depends on masked history slots")
    return checks


def lr_schedule(step, warmup, max_steps):
    if warmup and step < warmup:
        return max(1, step) / warmup
    phase = min(1., max(0., (step - warmup) / max(1, max_steps - warmup)))
    return .05 + .95 * .5 * (1 + math.cos(math.pi * phase))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--preparation", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--arm", choices=olib.ARMS, required=True)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-after-steps", type=int, default=None)
    ap.add_argument("--val-indices-json", type=Path, default=None, help="smoke only: explicit validation indices (list of ints)")
    ap.add_argument("--train-indices-json", type=Path, default=None, help="smoke only: restrict the training set to these indices (list of ints)")
    ap.add_argument("--consistency-record", default=None, help="formal runs: PASS record of scripts/consistency_check.py (default: newest record valid for the current code; AGENTS.md 'Scientific Consistency Check')")
    args = ap.parse_args()
    from offgrid_da.consistency.guard import enforce_formal_launch, label_unchecked
    if args.trial:
        label_unchecked("trial / diagnostic run")
    else:
        enforce_formal_launch(args.consistency_record, what="train_obs_time formal run", require_gpu_evidence=True)
    cfg = json.loads(args.config.read_text())
    if cfg["arm"] != args.arm:
        raise ValueError("config arm mismatch")
    if not args.trial:
        args.output.mkdir(parents=True, exist_ok=True)
        if not (args.output / "config.json").exists():
            (args.output / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")   # same convention as Step 8.5 run dirs
    config_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    seed = int(cfg["seed"]); arm = args.arm
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("An explicitly assigned GPU is required for this experiment")
    device = torch.device("cuda:0")
    print(f"DEVICE cuda:0 -> {torch.cuda.get_device_name(0)} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')} | "
          f"free/total MiB {torch.cuda.mem_get_info()[0] // 2**20}/{torch.cuda.mem_get_info()[1] // 2**20} | arm={arm}", flush=True)
    prep = json.loads(args.preparation.read_text())
    if not prep["complete"]:
        raise ValueError("Full train/validation preparation did not pass")
    olib.ExpData.arm = arm
    physical = {s: olib.ExpData(ROOT, s) for s in ("train", "val")}
    for s, dataset in physical.items():
        if prep["signatures"][s] != dataset.signature:
            raise ValueError("Prepared data signature changed")
    if prep["loss_statistics_sha256"] != cfg["loss_statistics_sha256"]:
        raise ValueError("Loss statistics changed")
    if prep["cache_signature"] != olib.CACHE_SIG:
        raise ValueError("obs_time cache signature changed")
    stats = olib.lib.loss_statistics()
    data = dict(physical)
    if args.train_indices_json is not None:
        from torch.utils.data import Subset as _Subset
        data["train"] = _Subset(physical["train"], [int(i) for i in json.loads(args.train_indices_json.read_text())])
    if args.val_indices_json is not None:
        val_indices = [int(i) for i in json.loads(args.val_indices_json.read_text())]
    elif args.trial:
        val_indices = np.linspace(0, len(data["val"]) - 1, cfg["trial_validation_cycles"], dtype=int).tolist()
    else:
        val_indices = list(range(len(data["val"])))
    val_data = Subset(data["val"], val_indices)
    loader_args = {"batch_size": cfg["batch_size"], "collate_fn": olib.collate, "num_workers": cfg["loader_workers"], "pin_memory": True,
                   "multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 2} if cfg["loader_workers"] \
        else {"batch_size": cfg["batch_size"], "collate_fn": olib.collate, "num_workers": 0, "pin_memory": True}
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    batches_per_epoch = math.ceil(len(data["train"]) / cfg["batch_size"])
    max_steps = cfg["trial_steps"] if args.trial else cfg["epochs"] * batches_per_epoch
    model = olib.make_model(arm, seed, query_chunk=cfg["model"]["query_chunk"]).to(device)
    params = olib.lib.parameter_report(model)
    conv_sha = olib.convolution_sha256(model)
    optimizer = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    warmup = min(cfg["warmup_steps"], max_steps // 4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_schedule(step, warmup, max_steps))
    args.output.mkdir(parents=True, exist_ok=True)
    step, best, best_step, bad_epochs = 0, float("inf"), None, 0
    resume_signature = {"config_sha256": config_sha, "data": prep["signatures"], "kind": arm, "trial": args.trial, "max_steps": max_steps,
                        "query_chunk": cfg["model"]["query_chunk"], "cache": olib.CACHE_SIG}
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt["signature"] != resume_signature:
            raise ValueError("Incompatible checkpoint/config/data on resume")
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"]); scheduler.load_state_dict(ckpt["scheduler"])
        step, best, bad_epochs = ckpt["step"], ckpt["best"], ckpt["bad_epochs"]; best_step = ckpt.get("best_step")
        random.setstate(ckpt["rng_python"]); np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"]); torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        print(f"RESUME from {args.resume} at step {step} (epoch {step // batches_per_epoch}), best {best} @ {best_step}, lr {optimizer.param_groups[0]['lr']:.3e}", flush=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats()
    start_step = step

    def save(name):
        trainer.atomic_checkpoint(args.output / name, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "step": step, "best": best, "best_step": best_step, "bad_epochs": bad_epochs, "signature": resume_signature,
            "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()})

    def validate(epoch=None):
        nonlocal best, best_step, bad_epochs
        t0 = time.time()
        result = evaluate(model, val_loader, device, stats)
        result.update(step=step, learning_rate=optimizer.param_groups[0]["lr"], epoch=epoch, validation_seconds=time.time() - t0)
        with (args.output / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        print("VALIDATION", json.dumps({k: result[k] for k in ("step", "epoch", "score", "baseline0_score", "cycles", "learning_rate")}),
              "t2m", result["physical_rmse_by_channel"]["2m_temperature"], flush=True)
        if result["score"] < best:
            best = result["score"]; best_step = step; bad_epochs = 0; save("best.pt")
        else:
            bad_epochs += 1
        return result

    if not args.resume:
        validate(epoch=-1)
    train_seconds = 0.; data_seconds = 0.
    while step < max_steps:
        epoch = step // batches_per_epoch
        offset = (step % batches_per_epoch) * cfg["batch_size"]
        order = olib.lib.sample_order(seed, epoch, len(data["train"]))[offset:]
        train_loader = DataLoader(Subset(data["train"], order), shuffle=False, generator=torch.Generator().manual_seed(seed + epoch), **loader_args)
        acc = {"loss_sum": 0., "gn_sum": 0., "clip_count": 0, "n": 0, "epoch_wall0": time.time()}
        for batch in train_loader:
            model.train()
            t_data = time.perf_counter()
            x, obs, hist, target = olib.pack(batch, device)
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, obs, hist)["analysis"]
            loss = balanced_loss(prediction, target, stats["loss_weights"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            train_seconds += elapsed; data_seconds += begin - t_data
            acc["loss_sum"] += float(loss.detach()); acc["gn_sum"] += float(gradient_norm)
            acc["clip_count"] += int(gradient_norm > cfg["gradient_clip"]); acc["n"] += 1
            step += 1
            if step % cfg["log_every_steps"] == 0 or step == 1:
                item = {"step": step, "epoch": epoch, "train_loss": float(loss.detach()), "gradient_norm": float(gradient_norm), "step_seconds": elapsed,
                        "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20, "history_slots_visible_fraction": float(hist["mask"].sum() / max(1, int(hist["mask"].numel())))}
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
                              "sample_order_sha256": olib.lib.sample_order_hash(seed, epoch, len(data["train"])), "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20}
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
    if (args.output / "validation.jsonl").exists():
        last_step_val = json.loads((args.output / "validation.jsonl").read_text().splitlines()[-1])["step"]
    else:
        last_step_val = -1
    if last_step_val != step:
        validate(epoch=step // batches_per_epoch if step % batches_per_epoch == 0 else None)
    save("last.pt")
    first_batch = next(iter(val_loader))
    checks = observation_checks(model, first_batch, device, arm)
    clone = olib.make_model(arm, seed, query_chunk=cfg["model"]["query_chunk"]).to(device)
    clone.load_state_dict(torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    clone.eval(); model.eval()
    x, obs, hist, _ = olib.pack(first_batch, device)
    with torch.inference_mode():
        torch.testing.assert_close(clone(x, obs, hist)["analysis"], model(x, obs, hist)["analysis"], rtol=0, atol=0)
    checks["checkpoint_reload_exact"] = True
    best_ckpt = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"], strict=True)
    selected = evaluate(model, val_loader, device, stats)
    hist_raw = [json.loads(l) for l in (args.output / "validation.jsonl").read_text().splitlines()]
    result = {"kind": arm, "arm_label": cfg["arm_label"], "scale": "tiny", "seed": seed, "trial": args.trial, "steps": step, "best_step": best_ckpt["step"],
              "train_cycles": len(data["train"]), "validation_indices": val_indices, "selected_validation": selected, "checks": checks,
              "parameters": params["total"], "parameters_trainable": params["trainable"], "parameters_by_module": params["by_module"],
              "convolution_sha256": conv_sha, "loss_statistics_sha256": cfg["loss_statistics_sha256"], "model_config": cfg["model"], "cache_signature": olib.CACHE_SIG,
              "observations": cfg["observations"], "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2**20, "device": torch.cuda.get_device_name(0),
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"), "torch_version": torch.__version__,
              "training_compute_seconds": train_seconds, "data_wait_seconds": data_seconds, "wall_seconds": time.time() - started, "signature": resume_signature,
              "validation_history": [{**{k: v for k, v in row.items() if k in ("step", "epoch", "score", "baseline0_score", "cycles", "learning_rate", "validation_seconds")},
                                      "t2m_rmse_K": raw["physical_rmse_by_channel"]["2m_temperature"]} for row, raw in zip(hist_raw, hist_raw)]}
    aj(args.output / "result.json", result)
    print("COMPLETE", json.dumps({k: result[k] for k in ("kind", "seed", "steps", "best_step", "parameters", "peak_memory_MiB")}), "score", selected["score"], flush=True)


if __name__ == "__main__":
    main()
