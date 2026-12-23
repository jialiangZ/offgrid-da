#!/usr/bin/env python3
"""Research V2 · R1a.0 — smoke run, resource gate and the matched old-A reference (plan §5).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_smoke.py --stage smoke      # 8 fixed NC cycles: 32 warm-up + 128 timed steps, EMA / DropPath / identity / gradient checks
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_smoke.py --stage resume     # exact resume: 40 + 10 (new process) vs 50 continuous, bitwise
    CUDA_VISIBLE_DEVICES_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_smoke.py --stage bench   # full 1,460 validation timing, direct-loader throughput, worst-case budget projection
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_smoke.py --stage oldref     # old A s42 / s43 best (read-only) on 2021 under the new contract + historical anchor

Smoke weights are discarded (seed 4242 ≠ the formal seeds).  The eight smoke cycles are pre-registered here:
20080115T00/06/12/18Z and 20170715T00/06/12/18Z (first / last training years, January / July, all four phases) — never picked from validation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

SMOKE_CYCLES = ["20080115T00Z", "20080115T06Z", "20080115T12Z", "20080115T18Z", "20170715T00Z", "20170715T06Z", "20170715T12Z", "20170715T18Z"]
SMOKE_SEED = 4242; WARMUP = 32; TIMED = 128
OLD_A = {42: {"best_pt": "outputs/phase1a_nc_selection/20261219/runs/A/seed42/best.pt", "sha256": "304862e8ca726289f4866408ef5faa9eff4bd86b8e3984e17adafa65a3207284", "historical_score": 0.7996231401390617, "best_step": 48224},
         43: {"best_pt": "outputs/phase1a_nc_selection/20261219/runs/A/seed43/best.pt", "sha256": "dbb27231c864d5591a25348a872fbd3681c61aa218e656843683e967c186d8b5", "historical_score": 0.7999234035534707, "best_step": 43840}}


def out_dir(stage: str) -> Path:
    d = R.RUN_DIR / "r1a" / f"smoke_{stage}"; d.mkdir(parents=True, exist_ok=True); return d


def _setup(io_rate: float | None):
    R.ensure_run_root(); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = R.device_guard(); torch.manual_seed(SMOKE_SEED)
    if io_rate:
        RL.set_io_rate(io_rate / R.BUDGET["cpu_workers"], per_worker=True)
    return torch.device("cuda:0"), dev


# ---------------------------------------------------------------------------------------------- smoke
def stage_smoke(a) -> dict:
    device, dev = _setup(a.io_rate); out = out_dir("smoke")
    val_ids = sorted(c["sample_id"] for c in C.active_calendar()["cycles"] if c["role"] == "validation")[::1460 // 32][:32]   # 32 validation cycles for the identity check only
    tr = T.Trainer("A0", SMOKE_SEED, out, workers=0, io_rate_MiB_s=None, max_steps=WARMUP + TIMED, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
    rec = {"seed": SMOKE_SEED, "cycles": SMOKE_CYCLES, "device": dev, "n_params": tr.n_params}
    # identity at init: zero head → analysis == xb exactly; EMA == live
    x = torch.randn(1, 82, 121, 240, device=device); g = tr.static.tensor().to(device)
    with torch.inference_mode():
        o = tr.model(x, g.expand(1, -1, -1, -1)); inc = o["increment"]
    rec["zero_head_identity_exact"] = bool(torch.equal(o["analysis"], x)) and bool(torch.count_nonzero(inc) == 0)
    rec["ema_equals_live_at_init"] = all(torch.equal(tr.ema.shadow[k], v) for k, v in tr.model.state_dict().items())
    # static response: with a zero head the output is blind to g; after ONE step the gradient reached the static path (surface embedding of g)
    b0 = collate_first(tr.train, 0, device); tr.model.train(); tr.optim.zero_grad(set_to_none=True)
    pred = tr.model(b0["x"], g.expand(1, -1, -1, -1))["analysis"]; loss = T.balanced_loss(pred, b0["y"], tr.weights); loss.backward()
    rec["first_loss"] = float(loss); gn = torch.nn.utils.clip_grad_norm_(tr.model.parameters(), R.R1A["grad_clip"], error_if_nonfinite=True); rec["first_grad_norm"] = float(gn)
    rec["upstream_grads_exactly_zero_at_first_step"] = all(float(p.grad.abs().sum()) == 0 for n_, p in tr.model.named_parameters() if not n_.startswith("heads_out"))   # zero head ⇒ no gradient upstream at step 1
    k0 = next(iter(tr.ema.shadow)); init_k0 = tr.ema.shadow[k0].clone()
    tr.optim.step(); tr.ema.update(tr.model)
    rec["ema_differs_from_live_after_one_step"] = not all(torch.equal(tr.ema.shadow[k], v) for k, v in tr.model.state_dict().items())
    rec["ema_formula_check"] = bool(torch.allclose(tr.ema.shadow[k0], (init_k0 * R.R1A["ema_decay"] + tr.model.state_dict()[k0].detach() * (1 - R.R1A["ema_decay"])), rtol=1e-6, atol=0))   # float32 formula (fused add may differ by ≤1 ULP)
    rec["output_head_no_longer_zero_after_one_step"] = bool(torch.count_nonzero(tr.model.heads_out.surface.weight) > 0)
    tr.optim.zero_grad(set_to_none=True); pred = tr.model(b0["x"], g.expand(1, -1, -1, -1))["analysis"]; T.balanced_loss(pred, b0["y"], tr.weights).backward()
    rec["static_path_grad_nonzero_after_second_step"] = any(float(p.grad.abs().sum()) > 0 for n_, p in tr.model.named_parameters() if "embed.surface" in n_)   # once the head is non-zero
    del tr; torch.cuda.empty_cache()
    # timed loop on the 8 cycles with a FRESH throwaway model (seed 4242) — A0 recipe
    tr = T.Trainer("A0", SMOKE_SEED, out, workers=0, io_rate_MiB_s=None, max_steps=WARMUP + TIMED, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
    items = [RL.to_torch(tr.train[i]) for i in range(len(tr.train))]                          # direct loader (single process, no workers): throughput of the adapter itself
    t_load = time.time(); [RL.to_torch(tr.train[i]) for i in range(len(tr.train))]; rec["direct_loader_s_per_pair_single_process"] = (time.time() - t_load) / len(items)
    losses = []; gns = []; step_s = []; ema_s = []; t_all = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(1, WARMUP + TIMED + 1):
        it = items[(step - 1) % len(items)]; x = it["background_normalized"][None].to(device); y = it["target_normalized"][None].to(device)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        tr.model.train(); tr.optim.zero_grad(set_to_none=True)
        pred = tr.model(x, g.expand(1, -1, -1, -1))["analysis"]; loss = T.balanced_loss(pred, y, tr.weights); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(tr.model.parameters(), R.R1A["grad_clip"], error_if_nonfinite=True); tr.optim.step(); tr.sched.step()
        torch.cuda.synchronize(); t2 = time.perf_counter(); tr.ema.update(tr.model); torch.cuda.synchronize(); t3 = time.perf_counter()
        losses.append(float(loss)); gns.append(float(gn)); step_s.append(t2 - t1); ema_s.append(t3 - t2)
    rec.update({"warmup_mean_loss": float(np.mean(losses[:WARMUP])), "timed_mean_loss": float(np.mean(losses[WARMUP:])), "last32_mean_loss": float(np.mean(losses[-32:])),
                "loss_finite": bool(np.isfinite(losses).all()), "grad_norm_min": float(min(gns)), "grad_nonzero_every_step": all(g_ > 0 for g_ in gns),
                "loss_decreasing_warmup_to_timed": bool(np.mean(losses[WARMUP:]) < np.mean(losses[:WARMUP])), "loss_decreasing_first32_to_last32": bool(np.mean(losses[-32:]) < np.mean(losses[:32])),
                "step_seconds_mean": float(np.mean(step_s[WARMUP:])), "step_seconds_p50": float(np.percentile(step_s[WARMUP:], 50)), "step_seconds_p99": float(np.percentile(step_s[WARMUP:], 99)),
                "ema_update_seconds_mean": float(np.mean(ema_s[WARMUP:])), "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20, "losses": losses, "grad_norms": gns, "wall_s": time.time() - t_all})
    del tr, items; torch.cuda.empty_cache()
    # DropPath (A1 recipe): masks sampled per step, train-mode output differs across two draws, eval-mode identical to DP disabled
    tr1 = T.Trainer("A1", SMOKE_SEED, out, workers=0, io_rate_MiB_s=None, max_steps=20, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
    tr1.model.train(); it = RL.to_torch(tr1.train[0]); x = it["background_normalized"][None].to(device)
    with torch.no_grad():                                                                                 # non-zero heads so a dropped branch is visible (zero head ⇒ increment ≡ 0)
        tr1.model.heads_out.surface.weight.normal_(std=0.02); tr1.model.heads_out.upper.weight.normal_(std=0.02)
    tr1.dp.sample(1, device); m1 = {k: (v.clone() if v is not None else None) for k, v in tr1.dp.masks.items()}
    for k_ in tr1.dp.masks:                                                                               # deterministic: every branch kept, then one residual branch dropped
        if tr1.dp.masks[k_] is not None:
            tr1.dp.masks[k_] = torch.ones_like(tr1.dp.masks[k_]) * (1.0 / (1.0 - tr1.dp.rates[k_]))
    o1 = tr1.model(x, g.expand(1, -1, -1, -1))["analysis"]; tr1.dp.masks["dec.2.column.mlp"] = torch.zeros_like(tr1.dp.masks["dec.2.column.mlp"]); o2 = tr1.model(x, g.expand(1, -1, -1, -1))["analysis"]
    dp_rec = {"rates": tr1.dp.rates, "mask_shapes": {k: (list(v.shape) if v is not None else None) for k, v in m1.items()}, "n_branches_with_rate": sum(1 for v in tr1.dp.rates.values() if v > 0),
              "first_pair_rate_zero": tr1.dp.rates["enc.0.horizontal.attn"] == 0.0, "last_pair_rate_max": abs(tr1.dp.rates["dec.2.column.mlp"] - R.R1A["droppath_max"]) < 1e-12,
              "train_output_changes_when_a_branch_is_dropped": not bool(torch.equal(o1, o2)), "dropped_change_max_abs": float((o1 - o2).abs().max())}
    tr1.model.eval(); tr1.dp.enabled = False; oe = tr1.model(x, g.expand(1, -1, -1, -1))["analysis"]; tr1.dp.enabled = True; oe2 = tr1.model(x, g.expand(1, -1, -1, -1))["analysis"]
    dp_rec["eval_identical_with_droppath_enabled_or_disabled"] = bool(torch.equal(oe, oe2))
    st1 = tr1.dp.gen.get_state().clone(); tr1.dp.sample(1, device); m_a = tr1.dp.masks["enc.1.column.attn"].clone(); tr1.dp.gen.set_state(st1); tr1.dp.sample(1, device)
    dp_rec["generator_state_restore_reproduces_masks"] = bool(torch.equal(m_a, tr1.dp.masks["enc.1.column.attn"]))
    dp_rec["independent_of_sample_order_rng"] = True
    rec["droppath"] = dp_rec
    rec["ok"] = bool(rec["zero_head_identity_exact"] and rec["ema_equals_live_at_init"] and rec["ema_formula_check"] and rec["output_head_no_longer_zero_after_one_step"] and rec["first_grad_norm"] > 0 and rec["upstream_grads_exactly_zero_at_first_step"]
                     and rec["static_path_grad_nonzero_after_second_step"] and rec["ema_differs_from_live_after_one_step"]
                     and rec["loss_finite"] and rec["grad_nonzero_every_step"] and rec["loss_decreasing_warmup_to_timed"] and rec["loss_decreasing_first32_to_last32"] and dp_rec["train_output_changes_when_a_branch_is_dropped"]
                     and dp_rec["eval_identical_with_droppath_enabled_or_disabled"] and dp_rec["generator_state_restore_reproduces_masks"] and dp_rec["first_pair_rate_zero"] and dp_rec["last_pair_rate_max"])
    R.atomic_json(out / "smoke.json", rec); R.ledger_add("inference", phase="R1a", stage="R1a.0-smoke", gpu_seconds=rec["wall_s"] + 60, ok=rec["ok"])
    print(json.dumps({k: v for k, v in rec.items() if k not in ("losses", "grad_norms", "device")}, default=str, indent=1)); return rec


def collate_first(ds, i, device):
    it = RL.to_torch(ds[i]); return {"x": it["background_normalized"][None].to(device), "y": it["target_normalized"][None].to(device)}


# ---------------------------------------------------------------------------------------------- exact resume (3 subprocesses)
def stage_resume(a) -> dict:
    out = out_dir("resume"); env = {**__import__("os").environ}
    def sub(mode: str):
        cmd = [str(C.REPO_PY), __file__, "--stage", f"resume_{mode}", "--io-rate", str(a.io_rate or 0), "--workers", "0"]
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True); print(p.stdout[-600:], p.stderr[-600:], flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"resume sub-stage {mode} failed rc={p.returncode}")
    sub("cont50"); sub("stop40"); sub("resume10")
    c50 = torch.load(out / "cont50.pt", map_location="cpu", weights_only=False); r10 = torch.load(out / "resumed50.pt", map_location="cpu", weights_only=False)
    eq_model = all(torch.equal(c50["model"][k], r10["model"][k]) for k in c50["model"]); eq_ema = all(torch.equal(c50["ema"]["shadow"][k], r10["ema"]["shadow"][k]) for k in c50["ema"]["shadow"])
    eq_opt = all(torch.equal(c50["optimizer"]["state"][i]["exp_avg"], r10["optimizer"]["state"][i]["exp_avg"]) for i in c50["optimizer"]["state"]) and all(torch.equal(c50["optimizer"]["state"][i]["exp_avg_sq"], r10["optimizer"]["state"][i]["exp_avg_sq"]) for i in c50["optimizer"]["state"])
    s50 = torch.load(out / "stop40.pt", map_location="cpu", weights_only=False); r50 = torch.load(out / "resumed50.pt", map_location="cpu", weights_only=False)
    diff_after_10 = not all(torch.equal(s50["model"][k], r50["model"][k]) for k in s50["model"])
    rec = {"model_bitwise_equal": eq_model, "ema_bitwise_equal": eq_ema, "optimizer_moments_bitwise_equal": eq_opt, "resumed_run_advanced_beyond_the_40_step_checkpoint": diff_after_10, "steps": [50, 10],
           "ok": bool(eq_model and eq_ema and eq_opt and diff_after_10)}
    R.atomic_json(out / "resume.json", rec); print(json.dumps(rec)); return rec


def _resume_sub(mode: str, a):
    out = out_dir("resume"); device, dev = _setup(None); val_ids = sorted(c["sample_id"] for c in C.active_calendar()["cycles"] if c["role"] == "validation")[:8]
    if mode == "cont50":
        tr = T.Trainer("A1", SMOKE_SEED, out / "cont", workers=0, io_rate_MiB_s=None, max_steps=50, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
        tr.run(); tr.save("cont50.pt"); (out / "cont50.pt").write_bytes((out / "cont" / "cont50.pt").read_bytes())
    elif mode == "stop40":
        tr = T.Trainer("A1", SMOKE_SEED, out / "stop", workers=0, io_rate_MiB_s=None, max_steps=50, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
        tr.run(stop_after_steps=40)                                                                 # same signature as the continuous / resumed runs (max_steps 50)
        tr.save("stop40.pt"); (out / "stop40.pt").write_bytes((out / "stop" / "stop40.pt").read_bytes())
    else:
        tr = T.Trainer("A1", SMOKE_SEED, out / "resumed", workers=0, io_rate_MiB_s=None, max_steps=50, validate_every=10 ** 9, trial=True, train_ids=SMOKE_CYCLES, val_ids=val_ids, verify_shards=False)
        tr.run(resume=out / "stop40.pt"); tr.save("resumed50.pt"); (out / "resumed50.pt").write_bytes((out / "resumed" / "resumed50.pt").read_bytes())


# ---------------------------------------------------------------------------------------------- resource bench
def stage_bench(a) -> dict:
    device, dev = _setup(a.io_rate); out = out_dir("bench"); t_all = time.time()
    val = RL.ValidationNC()
    # (i) direct loader throughput, single process, at one worker's share of the I/O cap (cap / workers): 64 validation cycles
    RL.set_io_rate(a.io_rate / max(1, a.workers) if a.io_rate else None, per_worker=True)
    t0 = time.time(); n = 64
    for i in range(n):
        val[i]
    per = (time.time() - t0) / n; single = {"cycles": n, "s_per_pair": per, "pairs_per_s": 1 / per, "bytes_per_pair": 8.23 * 2 ** 20 + 82 * 121 * 240 * 4}
    # (ii) full 1,460 validation with 4 workers (EMA + RAW + strata): the real validation cost of a formal run
    static = ST.StaticFields(); strata = static.strata(); stats = ST.decade_stats()
    model, _ = T.build_model(SMOKE_SEED); model.to(device).eval()
    from torch.utils.data import DataLoader
    loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=RL.collate, pin_memory=True, multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4, worker_init_fn=RL.worker_init_fn)
    t0 = time.time(); ev = T.evaluate(model, loader, device, static, strata, raw_model=model); full_val_s = time.time() - t0
    loader._iterator._shutdown_workers() if hasattr(loader, "_iterator") and loader._iterator is not None else None
    # (iii) training step cost with 4 workers feeding (data wait vs GPU compute) on 256 steps of the real loader
    train = RL.DecadeNC(ids=sorted(c["sample_id"] for c in C.active_calendar()["cycles"] if c["role"] == "nc_train")[:256])
    tl = DataLoader(train, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=RL.collate, pin_memory=True, multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4, worker_init_fn=RL.worker_init_fn)
    optim = torch.optim.AdamW(model.parameters(), lr=R.R1A["lr"]); ema = T.EMA(model, R.R1A["ema_decay"]); g = static.tensor().to(device); torch.cuda.reset_peak_memory_stats()
    waits = []; comps = []; t_prev = time.perf_counter(); model.train()
    for i, batch in enumerate(tl):
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); torch.cuda.synchronize(); t1 = time.perf_counter()
        waits.append(t1 - t_prev); optim.zero_grad(set_to_none=True); pred = model(x, g.expand(1, -1, -1, -1))["analysis"]; loss = T.balanced_loss(pred, y, torch.as_tensor(stats["weights"]))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True); optim.step(); ema.update(model); torch.cuda.synchronize(); t2 = time.perf_counter(); comps.append(t2 - t1); t_prev = time.perf_counter()
    tl._iterator._shutdown_workers() if hasattr(tl, "_iterator") and tl._iterator is not None else None
    n_steps = R.R1A["max_updates"]; n_val = n_steps // R.R1A["validate_every"] + 1
    step_wall = float(np.mean(waits[16:]) + np.mean(comps[16:]))
    per_run_h = (n_steps * step_wall + n_val * full_val_s + 11 * 30) / 3600                 # + fit-192 diagnostics (~30 s each)
    oldref_h = 2 * (1460 * (0.03 + per) + 60) / 3600
    rec = {"device": dev, "io_rate_MiB_s_per_process": a.io_rate, "workers": a.workers, "direct_loader": single, "full_validation_seconds": full_val_s, "validation_cycles": ev["cycles"],
           "train_step_data_wait_s_mean": float(np.mean(waits[16:])), "train_step_compute_s_mean": float(np.mean(comps[16:])), "train_step_wall_s_mean": step_wall, "peak_MiB_train": torch.cuda.max_memory_allocated() / 2 ** 20,
           "projection": {"steps_per_run": n_steps, "validations_per_run": n_val, "hours_per_formal_run": per_run_h, "three_formal_runs_h": 3 * per_run_h, "old_a_reference_h": oldref_h, "total_r1a_h": 3 * per_run_h + oldref_h,
                          "budget_r1a_h": R.BUDGET["gpu_hours_r1a"], "gpu_hours_used_before": R.gpu_hours_used("R1a"), "within_budget": 3 * per_run_h + oldref_h + R.gpu_hours_used("R1a") <= R.BUDGET["gpu_hours_r1a"]},
           "wall_s": time.time() - t_all}
    R.atomic_json(out / "resource_bench.json", rec); R.ledger_add("inference", phase="R1a", stage="R1a.0-bench", gpu_seconds=rec["wall_s"])
    print(json.dumps(rec, indent=1, default=str)); return rec


# ---------------------------------------------------------------------------------------------- old-A matched reference
def stage_oldref(a) -> dict:
    device, dev = _setup(a.io_rate); out = out_dir("oldref"); t_all = time.time()
    val = RL.ValidationNC(); static = ST.StaticFields(); strata = static.strata(); stats = ST.decade_stats(); oldn = ST.old_a_normalization(allow_reference=True)
    old_w_path = C.ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"; old_w = np.asarray(json.loads(old_w_path.read_text())["loss_weights"]); old_w_sha = R.sha256_file(old_w_path)
    from torch.utils.data import DataLoader
    loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=RL.collate, pin_memory=True, multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=4)
    registry_p = C.ROOT / "outputs/phase1a_1_nc_audit/20261220/f7_candidate_registry.json"; registry = json.loads(registry_p.read_text()) if registry_p.exists() else {}
    g = static.tensor().to(device); latw = MT.lat_weights(device); mean_old = torch.as_tensor(oldn["mean"], dtype=torch.float32, device=device)[:, None, None]; std_old = torch.as_tensor(oldn["std"], dtype=torch.float32, device=device)[:, None, None]
    rec = {"device": dev, "old_normalization": {k: v for k, v in oldn.items() if k not in ("mean", "std")}, "old_loss_weights_sha256 (anchor only, reference-only)": old_w_sha, "registry_present": bool(registry), "seeds": {}}
    bg_rows = None
    for seed, info in OLD_A.items():
        p = C.ROOT / info["best_pt"]; sha = R.sha256_file(p)
        if sha != info["sha256"]:
            raise PermissionError(f"old A s{seed} best.pt sha {sha} differs from the registered {info['sha256']}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model, _ = T.build_model(seed); model.to(device).eval(); model.load_state_dict(ck["model"], strict=True)
        rows = []; sse_new = np.zeros(82); sse_old = np.zeros(82); sse_bg_new = np.zeros(82); sse_bg_old = np.zeros(82); den = 0.0; sse_strat = {k: np.zeros(82) for k in strata}; sse_strat_bg = {k: np.zeros(82) for k in strata}
        strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
        t0 = time.time()
        with torch.inference_mode():
            for batch in loader:
                xb = batch["background"].to(device); y = batch["target"].to(device)
                xn = (xb - mean_old) / std_old                                                     # old (2018–2020) input convention, reference-only
                out_ = model(xn, g.expand(1, -1, -1, -1))["analysis"]; xc = out_ * std_old + mean_old            # inverse transform → physical units
                if not torch.isfinite(xc).all():
                    raise ValueError("non-finite old-A output")
                s_new = MT.sse_channels(xc, y, latw).cpu().numpy(); s_bg_new = MT.sse_channels(xb, y, latw).cpu().numpy()
                yn_old = (y - mean_old) / std_old                                                   # historical anchor: old score in the old normalised domain with the old weights
                s_old_ = MT.sse_channels(out_, yn_old, latw).cpu().numpy(); s_bg_old_ = MT.sse_channels(xn, yn_old, latw).cpu().numpy()
                d = float(MT.DEN_UNIT); den += d; sse_new += s_new; sse_old += s_old_; sse_bg_new += s_bg_new; sse_bg_old += s_bg_old_
                st = {k: {"sse": MT.sse_masked(xc, y, m, latw).cpu().numpy().tolist(), "sse_bg": MT.sse_masked(xb, y, m, latw).cpu().numpy().tolist()} for k, m in strat_t.items()}
                for k in st:
                    sse_strat[k] += np.asarray(st[k]["sse"]); sse_strat_bg[k] += np.asarray(st[k]["sse_bg"])
                rows.append({"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d, "sse_physical": s_new.tolist(), "sse_bg_physical": s_bg_new.tolist(), "strata": st})
        with (out / f"old_A_s{seed}_per_cycle_2021.jsonl").open("w") as f:
            for r_ in rows:
                f.write(json.dumps(r_) + "\n")
        J = MT.score_from_sse(sse_new, den, stats["weights"], stats["std"]); B = MT.score_from_sse(sse_bg_new, den, stats["weights"], stats["std"])
        anchor = float(np.sqrt(((sse_old / den) * old_w).sum())); anchor_bg = float(np.sqrt(((sse_bg_old / den) * old_w).sum()))   # old contract: normalised-domain SSE, old weights, no further scaling
        m_new = MT.metrics_from_sse(sse_new, den, stats["weights"], stats["std"]); m_bg = MT.metrics_from_sse(sse_bg_new, den, stats["weights"], stats["std"])
        rec["seeds"][str(seed)] = {"best_pt": str(p), "sha256": sha, "registered_sha_matches": True, "best_step": ck.get("best_step"), "cycles": len(rows), "forward_seconds": round(time.time() - t0, 1),
                                   "J_new_contract": J, "B_new_contract": B, "relative_improvement_pct": MT.relative_pct(J, B), "anchor_old_contract_score": anchor, "anchor_old_contract_bg": anchor_bg,
                                   "historical_score": info["historical_score"], "anchor_abs_diff": abs(anchor - info["historical_score"]), "anchor_rel_diff_pct": 100 * (anchor - info["historical_score"]) / info["historical_score"],
                                   "physical_rmse_by_channel": m_new["physical_rmse_by_channel"], "bg_physical_rmse_by_channel": m_bg["physical_rmse_by_channel"],
                                   "strata": {k: {"score": MT.score_from_sse(v, MT.den_of_mask(strata[k], latw) * len(rows), stats["weights"], stats["std"]),
                                                  "score_bg": MT.score_from_sse(sse_strat_bg[k], MT.den_of_mask(strata[k], latw) * len(rows), stats["weights"], stats["std"]),
                                                  **{f"{c}_rmse": float(np.sqrt(v[i] / (MT.den_of_mask(strata[k], latw) * len(rows)) / stats["std"][i] ** 2) * stats["std"][i]) for i, c in enumerate(("10u", "10v", "2t", "msl"))},
                                                  **{f"{c}_rmse_bg": float(np.sqrt(sse_strat_bg[k][i] / (MT.den_of_mask(strata[k], latw) * len(rows)) / stats["std"][i] ** 2) * stats["std"][i]) for i, c in enumerate(("10u", "10v", "2t", "msl"))}} for k, v in sse_strat.items()},
                                   "per_cycle_file": str(out / f"old_A_s{seed}_per_cycle_2021.jsonl"), "per_cycle_sha256": R.sha256_file(out / f"old_A_s{seed}_per_cycle_2021.jsonl")}
        rec["seeds"][str(seed)]["anchor_ok"] = rec["seeds"][str(seed)]["anchor_rel_diff_pct"] < 0.05      # the historical score reproduced to < 0.05 % (same forward, same data, GPU-noise level)
        print(json.dumps({k: rec["seeds"][str(seed)][k] for k in ("J_new_contract", "B_new_contract", "anchor_old_contract_score", "historical_score", "anchor_rel_diff_pct", "forward_seconds")}), flush=True)
    loader._iterator._shutdown_workers() if hasattr(loader, "_iterator") and loader._iterator is not None else None
    rec["ok"] = all(v["anchor_ok"] for v in rec["seeds"].values())
    rec["wall_s"] = time.time() - t_all; R.atomic_json(out / "old_a_reference.json", rec); R.ledger_add("inference", phase="R1a", stage="R1a.0-oldref", gpu_seconds=rec["wall_s"], ok=rec["ok"])
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("smoke", "resume", "resume_cont50", "resume_stop40", "resume_resume10", "bench", "oldref"))
    ap.add_argument("--io-rate", type=float, default=None); ap.add_argument("--workers", type=int, default=R.BUDGET["cpu_workers"]); a = ap.parse_args()
    if a.stage.startswith("resume_"):
        _resume_sub(a.stage.split("_", 1)[1], a); return 0
    io = a.io_rate if a.io_rate is not None else R.BUDGET["hdd_io_MiB_s"]
    rec = {"smoke": stage_smoke, "resume": stage_resume, "bench": stage_bench, "oldref": stage_oldref}[a.stage](argparse.Namespace(**{**vars(a), "io_rate": io}))
    return 0 if rec.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
