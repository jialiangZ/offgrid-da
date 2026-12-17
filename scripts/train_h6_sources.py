"""Trainer for one H6 + sources arm (experiment ID obs_selection_h6, Phase C0 smoke / Phase C1 formal).

Step-by-step mirror of ``scripts/train_obs_time.py`` (same seeding, ``randperm(seed + epoch)`` sample order, AdamW / warmup 200 /
lambda-cosine schedule, balanced loss with the da_09 frozen weights, 82-channel validation score, per-epoch ledger, resumable
``last.pt`` with full RNG state).  Differences: the batch carries the additional source token blocks (ACARS / drifting buoys) and
the model has two independent ``SourceBranch`` modules whose per-source mode (off / meta / wind / full) comes from the config.
``--val-split train --val-indices-json`` allows the C0 smoke to validate on the 2020 cycles (which live in the train split);
formal C1 runs validate on the 2021 split as before.

Usage:
  python scripts/train_h6_sources.py --config outputs/obs_selection_h6/c0/configs/a_full_s42.json --preparation outputs/obs_time_pilot/preparation.json \
      --output outputs/obs_selection_h6/c0/runs/a_full/seed42 --arm a_full [--trial] [--val-split train --val-indices-json ...] [--resume last.pt] [--stop-after-steps N]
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
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.obs_time.common import atomic_json as aj  # noqa: E402
from offgrid_da.obs_sources.common import SOURCES, SOURCE_MODES  # noqa: E402
import h6_sources_lib as hlib  # noqa: E402


def evaluate(model, loader, device, stats, modes):
    model.eval()
    sse = np.zeros(82); baseline = np.zeros(82); den = 0.; cycles = 0; src_tokens = np.zeros(len(SOURCES)); src_missing = np.zeros(len(SOURCES), dtype=int)
    physical_std = np.array(stats["physical_std"])
    with torch.inference_mode():
        for batch in loader:
            x, obs, hist, y, sources = hlib.pack(batch, device)
            prediction = x if model is None else hlib.forward(model, x, obs, hist, sources, modes)
            if not torch.isfinite(prediction).all():
                raise ValueError("Nonfinite evaluation")
            lat = latitude_weights(x).double()
            sse += ((prediction.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()
            baseline += ((x.double() - y.double()).square() * lat).sum((0, 2, 3)).cpu().numpy()
            den += float(lat.expand(len(x), 1, *x.shape[-2:]).sum()); cycles += len(x)
            src_tokens += batch["src_counts"].sum(0).numpy(); src_missing += batch["src_archive_missing"].sum(0).numpy()
    result = metrics(sse, den, stats["loss_weights"], physical_std, CHANNELS)
    bg = metrics(baseline, den, stats["loss_weights"], physical_std, CHANNELS)
    return {**result, "baseline0_score": bg["score"], "baseline": bg, "cycles": cycles, "selection_metric": "dimensionless training-error-balanced RMSE",
            "source_tokens": {s: int(v) for s, v in zip(SOURCES, src_tokens)}, "source_archive_missing_cycles": {s: int(v) for s, v in zip(SOURCES, src_missing)}}


def source_checks(model, batch, device, modes):
    """Per-source identities and sensitivities on one real batch (inference mode):
    all-off == model without branches (same weights); a switched-off source contributes nothing; value sensitivity per source;
    meta-mode insensitivity to perturbed measurements (bitwise identical output)."""
    model.eval()
    x, obs, hist, _, sources = hlib.pack(batch, device)
    checks = {}
    with torch.inference_mode():
        base = hlib.forward(model, x, obs, hist, sources, modes)
        off = {s: "off" for s in SOURCES}
        checks["all_off_equals_h6_path"] = bool(torch.equal(hlib.forward(model, x, obs, hist, sources, off), model(x, obs, hist)["analysis"]))
        for s in SOURCES:
            others = {k: ("off" if k == s else modes[k]) for k in SOURCES}
            without = hlib.forward(model, x, obs, hist, sources, others)
            checks[f"{s}_off_contributes_nothing"] = bool(torch.equal(hlib.forward(model, x, obs, hist, sources, {**modes, s: "off"}), without))
            n = int(sources[s]["mask"].sum())
            checks[f"{s}_tokens_in_batch"] = n
            if n == 0 or modes[s] == "off":
                continue
            numeric = list(hlib.NUMERIC_DIMS[s])
            f = sources[s]["features"].clone(); valid = sources[s]["mask"]
            sub = f[valid].clone(); sub[:, numeric] += 1.0; f[valid] = sub      # ONLY the measurement dims (values + innovations) of valid tokens
            assert not torch.equal(f, sources[s]["features"]) and torch.equal(f[..., [i for i in range(f.shape[-1]) if i not in numeric]], sources[s]["features"][..., [i for i in range(f.shape[-1]) if i not in numeric]])
            pert = {**sources[s], "features": f}
            sp = {**sources, s: pert}
            checks[f"{s}_value_sensitivity"] = float((hlib.forward(model, x, obs, hist, sp, modes) - base).abs().max())
            if modes[s] == "full":
                if checks[f"{s}_value_sensitivity"] == 0.0:
                    raise ValueError(f"{s}: the analysis is insensitive to a +1 perturbation of the measurement dims after training")
            elif modes[s] == "meta":                                              # Meta arm: the measurement dims must be invisible (bitwise)
                if checks[f"{s}_value_sensitivity"] != 0.0:
                    raise ValueError(f"{s}: Meta mode reads the measurement dims")
            meta = {**modes, s: "meta"}
            meta_ref = hlib.forward(model, x, obs, hist, sources, meta)
            checks[f"{s}_meta_insensitive_to_perturbed_values"] = bool(torch.equal(hlib.forward(model, x, obs, hist, sp, meta), meta_ref))
            # A-Wind / D-Wind: the wind-masked dims (T and its innovation; D also MSLP) are invisible in mode 'wind', the wind dims still act
            if s == "aircraft":
                wm = list(hlib.WIND_MASK_DIMS[s]); f2 = sources[s]["features"].clone(); sub2 = f2[valid].clone(); sub2[:, wm] += 1.0; f2[valid] = sub2
                wind_mode = {**modes, s: "wind"}; wind_ref = hlib.forward(model, x, obs, hist, sources, wind_mode)
                checks[f"{s}_wind_mode_insensitive_to_perturbed_T"] = bool(torch.equal(hlib.forward(model, x, obs, hist, {**sources, s: {**sources[s], "features": f2}}, wind_mode), wind_ref))
                sub3 = sources[s]["features"][valid].clone(); sub3[:, [14, 15, 16, 17]] += 1.0; f3 = sources[s]["features"].clone(); f3[valid] = sub3
                checks[f"{s}_wind_mode_responds_to_wind"] = float((hlib.forward(model, x, obs, hist, {**sources, s: {**sources[s], "features": f3}}, wind_mode) - wind_ref).abs().max())
                if not checks[f"{s}_wind_mode_insensitive_to_perturbed_T"]:
                    raise ValueError("aircraft: wind mode reads the temperature dims")
                if checks[f"{s}_wind_mode_responds_to_wind"] == 0.0:
                    raise ValueError("aircraft: wind mode does not respond to the wind dims after training")
            # neighbour identity (Meta vs Full vs perturbed values): the selection reads only locations/mask, so it must be bitwise identical
            idx0, good0 = model.selected_neighbours(s, sources); idx1, good1 = model.selected_neighbours(s, sp)
            checks[f"{s}_neighbour_ids_identical_under_perturbed_values"] = bool(torch.equal(idx0, idx1) and torch.equal(good0, good1))
            tokmask = sources[s]["mask"][0]; g = good0[0]; sel = idx0[0][g]
            checks[f"{s}_neighbours_valid_tokens"] = bool(tokmask[sel].all()) if sel.numel() else True
            per_q = [r[gi].tolist() for r, gi in zip(idx0[0], g)]
            checks[f"{s}_neighbours_unique_per_query"] = all(len(set(r)) == len(r) for r in per_q)
            checks[f"{s}_active_cells_fraction"] = float(g.any(-1).float().mean())
            checks[f"{s}_selected_per_active_cell_mean"] = float(g.sum() / max(1, g.any(-1).sum()))
            empty = {**sources, s: {k: v[:, :0] for k, v in sources[s].items()}}
            checks[f"{s}_empty_equals_off"] = bool(torch.equal(hlib.forward(model, x, obs, hist, empty, modes), without))
    return checks


def history_checks(model, batch, device):
    """H6 identity: no observation (METAR + history + sources) -> analysis == background; sensitivity to the latest METAR values."""
    model.eval()
    x, obs, hist, _, sources = hlib.pack(batch, device)
    with torch.inference_mode():
        empty = {k: v.clone() for k, v in obs.items()}; empty["observation_mask"].zero_()
        ehist = {**hist, "mask": torch.zeros_like(hist["mask"])}
        off = {s: "off" for s in SOURCES}
        if not torch.equal(hlib.forward(model, x, empty, ehist, sources, off), x):
            raise ValueError("No-observation identity violated")
        expected = hlib.forward(model, x, obs, hist, sources, off)
        changed = {k: v.clone() for k, v in obs.items()}; changed["obs_values_normalized"][obs["observation_mask"]] += 1.
        sens = float((hlib.forward(model, x, changed, hist, sources, off) - expected).abs().max())
        if sens <= 1e-9:
            raise ValueError("Trained model is insensitive to METAR observations")
        hmask = hist["mask"]; latest = hmask.float().argmax(-1)
        is_latest = torch.nn.functional.one_hot(latest, hmask.shape[-1]).bool() & hmask; other = hmask & ~is_latest
        hist2 = {**hist, "values": hist["values"].clone()}; hist2["values"][other] += 1.
        hist_sens = float((hlib.forward(model, x, obs, hist2, sources, off) - expected).abs().max())
    return {"empty_exact_identity": True, "metar_value_sensitivity_normalized": sens, "history_sensitivity_normalized": hist_sens,
            "history_slots_other_than_latest_fraction": float(other.sum() / hmask.sum().clamp_min(1))}


def gradient_checks(model, batch, device, modes, steps: int = 2):
    """Gradient flow per branch: the frozen design zero-initialises the output head (step 0 blocks gradients to every new module by
    construction, as for the temporal module); after ``steps`` optimiser steps each active source branch must receive a non-zero
    gradient on its encoder and attention parameters.  A switched-off branch receives exactly zero."""
    import copy
    model = copy.deepcopy(model)                     # the optimiser steps must not touch the trained weights
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x, obs, hist, y, sources = hlib.pack(batch, device)
    grads = {}
    for step_i in range(steps):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = balanced_loss(hlib.forward(model, x, obs, hist, sources, modes), y, None) if False else ((hlib.forward(model, x, obs, hist, sources, modes) - y) ** 2).mean()
        loss.backward()
        if step_i == steps - 1:
            for name, prm in model.named_parameters():
                if name.startswith("source_branches."):
                    grads[name] = float(prm.grad.abs().sum()) if prm.grad is not None else 0.0
        else:
            opt.step()
    out = {}
    for s in SOURCES:
        g = {k: v for k, v in grads.items() if k.startswith(f"source_branches.{s}.")}
        out[s] = {"mode": modes[s], "grad_abs_sum": sum(g.values()), "grad_nonzero": sum(g.values()) > 0, "n_param_tensors": len(g),
                  "encoder_grad": sum(v for k, v in g.items() if ".proj." in k), "attention_grad": sum(v for k, v in g.items() if ".attention." in k)}
    return out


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
    ap.add_argument("--arm", choices=hlib.ARMS, required=True)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-after-steps", type=int, default=None)
    ap.add_argument("--val-indices-json", type=Path, default=None)
    ap.add_argument("--train-indices-json", type=Path, default=None)
    ap.add_argument("--val-split", choices=("val", "train"), default="val")
    ap.add_argument("--loader-workers", type=int, default=None)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["arm"] != args.arm:
        raise ValueError("config arm mismatch")
    modes = cfg["sources"]
    if not args.trial:
        args.output.mkdir(parents=True, exist_ok=True)
        if not (args.output / "config.json").exists():
            (args.output / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    config_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    seed = int(cfg["seed"]); arm = args.arm
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("An explicitly assigned GPU is required for this experiment")
    device = torch.device("cuda:0")
    print(f"DEVICE cuda:0 -> {torch.cuda.get_device_name(0)} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')} | arm={arm} modes={modes}", flush=True)
    prep = json.loads(args.preparation.read_text())
    if not prep["complete"]:
        raise ValueError("Full train/validation preparation did not pass")
    hlib.SourceExpData.sources = modes
    physical = {s: hlib.SourceExpData(ROOT, s) for s in ("train", "val")}
    base_sigs = {s: hlib.olib.ExpData(ROOT, s).signature for s in physical}      # the base (H6) part must match the preparation
    for s in physical:
        if prep["signatures"][s] != base_sigs[s]:
            raise ValueError("Prepared base data signature changed")
    if prep["loss_statistics_sha256"] != cfg["loss_statistics_sha256"]:
        raise ValueError("Loss statistics changed")
    if prep["cache_signature"] != hlib.olib.CACHE_SIG:
        raise ValueError("obs_time cache signature changed")
    stats = hlib.olib.lib.loss_statistics()
    data = dict(physical)
    if args.train_indices_json is not None:
        data["train"] = Subset(physical["train"], [int(i) for i in json.loads(args.train_indices_json.read_text())])
    if args.val_indices_json is not None:
        val_indices = [int(i) for i in json.loads(args.val_indices_json.read_text())]
    elif args.trial:
        val_indices = np.linspace(0, len(data["val"]) - 1, cfg["trial_validation_cycles"], dtype=int).tolist()
    else:
        val_indices = list(range(len(data["val"])))
    val_data = Subset(physical[args.val_split], val_indices)      # full split: the 2020 smoke-validation indices refer to the unrestricted train split
    workers = cfg["loader_workers"] if args.loader_workers is None else args.loader_workers
    loader_args = {"batch_size": cfg["batch_size"], "collate_fn": hlib.collate, "num_workers": workers, "pin_memory": True,
                   "multiprocessing_context": "spawn", "persistent_workers": True, "prefetch_factor": 2} if workers \
        else {"batch_size": cfg["batch_size"], "collate_fn": hlib.collate, "num_workers": 0, "pin_memory": True}
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    batches_per_epoch = math.ceil(len(data["train"]) / cfg["batch_size"])
    max_steps = cfg["trial_steps"] if args.trial else cfg["epochs"] * batches_per_epoch
    model = hlib.make_model(cfg, seed).to(device)
    params = hlib.olib.lib.parameter_report(model)
    conv_sha = hlib.olib.convolution_sha256(model)
    optimizer = torch.optim.AdamW(model.parameters(), **cfg["optimizer"])
    warmup = min(cfg["warmup_steps"], max_steps // 4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_schedule(step, warmup, max_steps))
    args.output.mkdir(parents=True, exist_ok=True)
    step, best, best_step, bad_epochs = 0, float("inf"), None, 0
    resume_signature = {"config_sha256": config_sha, "data": {s: physical[s].signature for s in physical}, "kind": arm, "modes": modes, "trial": args.trial, "max_steps": max_steps,
                        "query_chunk": cfg["model"]["query_chunk"], "cache": hlib.olib.CACHE_SIG, "source_caches": hlib.cache_signatures(), "val_split": args.val_split,
                        "val_indices_sha256": hashlib.sha256(json.dumps(val_indices).encode()).hexdigest(), "train_indices_sha256": hashlib.sha256(args.train_indices_json.read_bytes()).hexdigest() if args.train_indices_json else None}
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
        result = evaluate(model, val_loader, device, stats, modes)
        result.update(step=step, learning_rate=optimizer.param_groups[0]["lr"], epoch=epoch, validation_seconds=time.time() - t0)
        with (args.output / "validation.jsonl").open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        print("VALIDATION", json.dumps({k: result[k] for k in ("step", "epoch", "score", "baseline0_score", "cycles", "learning_rate", "source_tokens")}),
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
        order = hlib.olib.lib.sample_order(seed, epoch, len(data["train"]))[offset:]
        train_loader = DataLoader(Subset(data["train"], order), shuffle=False, generator=torch.Generator().manual_seed(seed + epoch), **loader_args)
        acc = {"loss_sum": 0., "gn_sum": 0., "clip_count": 0, "n": 0, "epoch_wall0": time.time()}
        t_wait = time.perf_counter()
        for batch in train_loader:
            model.train()
            t_data = time.perf_counter()                 # loader blocking time = t_data − t_wait (previous step end → batch available)
            x, obs, hist, target, sources = hlib.pack(batch, device)
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            prediction = hlib.forward(model, x, obs, hist, sources, modes)
            loss = balanced_loss(prediction, target, stats["loss_weights"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step(); scheduler.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            train_seconds += elapsed; data_seconds += t_data - t_wait; t_wait = time.perf_counter()
            acc["loss_sum"] += float(loss.detach()); acc["gn_sum"] += float(gradient_norm)
            acc["clip_count"] += int(gradient_norm > cfg["gradient_clip"]); acc["n"] += 1
            step += 1
            if step % cfg["log_every_steps"] == 0 or step == 1:
                item = {"step": step, "epoch": epoch, "train_loss": float(loss.detach()), "gradient_norm": float(gradient_norm), "step_seconds": elapsed,
                        "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2 ** 20, "history_slots_visible_fraction": float(hist["mask"].sum() / max(1, int(hist["mask"].numel()))),
                        "src_counts": batch["src_counts"][0].tolist()}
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
                              "sample_order_sha256": hlib.olib.lib.sample_order_hash(seed, epoch, len(data["train"])), "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2 ** 20}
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
    checks = history_checks(model, first_batch, device)
    checks.update(source_checks(model, first_batch, device, modes))
    checks["gradient_flow"] = gradient_checks(model, first_batch, device, modes)
    clone = hlib.make_model(cfg, seed).to(device)
    clone.load_state_dict(torch.load(args.output / "last.pt", map_location="cpu", weights_only=False)["model"], strict=True)
    clone.eval(); model.eval()
    x, obs, hist, _, sources = hlib.pack(first_batch, device)
    with torch.inference_mode():
        torch.testing.assert_close(clone(x, obs, hist, sources=sources, source_modes=modes)["analysis"], hlib.forward(model, x, obs, hist, sources, modes), rtol=0, atol=0)
    checks["checkpoint_reload_exact"] = True
    best_ckpt = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model"], strict=True)
    selected = evaluate(model, val_loader, device, stats, modes)
    hist_raw = [json.loads(l) for l in (args.output / "validation.jsonl").read_text().splitlines()]
    result = {"kind": arm, "arm_label": cfg["arm_label"], "phase": "C0" if args.trial else "C1", "scale": "tiny", "seed": seed, "trial": args.trial, "steps": step, "best_step": best_ckpt["step"],
              "train_cycles": len(data["train"]), "val_split": args.val_split, "validation_indices": val_indices, "selected_validation": selected, "checks": checks,
              "parameters": params["total"], "parameters_trainable": params["trainable"], "parameters_by_module": params["by_module"],
              "convolution_sha256": conv_sha, "loss_statistics_sha256": cfg["loss_statistics_sha256"], "model_config": cfg["model"], "sources": modes, "cache_signature": hlib.olib.CACHE_SIG,
              "source_cache_signatures": hlib.cache_signatures(), "observations": cfg["metar"], "source_configs": cfg["source_configs"], "peak_memory_MiB": torch.cuda.max_memory_allocated() / 2 ** 20,
              "device": torch.cuda.get_device_name(0), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all"), "torch_version": torch.__version__,
              "training_compute_seconds": train_seconds, "data_wait_seconds": data_seconds, "wall_seconds": time.time() - started, "signature": resume_signature,
              "validation_history": [{k: v for k, v in row.items() if k in ("step", "epoch", "score", "baseline0_score", "cycles", "learning_rate", "validation_seconds")} for row in hist_raw]}
    aj(args.output / "result.json", result)
    print("COMPLETE", json.dumps({k: result[k] for k in ("kind", "seed", "steps", "best_step", "parameters", "peak_memory_MiB")}), "score", selected["score"], flush=True)


if __name__ == "__main__":
    main()
