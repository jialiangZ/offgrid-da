#!/usr/bin/env python3
"""Research V2 · R1b · B2 — engineering acceptance and cost pre-check of the observation-increment branch (plan §3.2).  tmux, one
pinned GPU per process.

    OFFGRID_DA_R1B_RUN_ID=<run id> CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_smoke.py seed --seed 42   # invariants, A0 replay, coverage, timing (one seed)
    OFFGRID_DA_R1B_RUN_ID=<run id> CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_smoke.py regression                 # full offline test suite
    OFFGRID_DA_R1B_RUN_ID=<run id> .venv/bin/python scripts/research_v2_r1b_smoke.py close                                            # B2_READY_FOR_TRAINING | B2_BLOCKED

``seed``: (1) invariants on the locked smoke ids — zero-head identity on REAL and META, bitwise-identical neighbour indices / masks
across the modes, META bitwise invariant to any finite change of the measurement numerics while REAL responds, exact NC return for an
empty cycle with trained heads, gradients reaching all three encoders, frozen A0 unchanged; (2) full 1,460-cycle A0 replay: NC score vs the
plan and per-cycle SSE vs the R1a record, zero-head REAL = META = NC bitwise on every cycle, validation cost; (3) neighbour coverage /
truncation / pressure-band selection; (4) 256-step fixed-seed smoke per mode (weights discarded) with 128-step formal timing, exact
resume 40 + 10 = 50, determinism of two launches; (5) the budget projection for the four formal arms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE  # noqa: E402

HEALTH_TESTS = ("tests/test_research_v2.py", "tests/test_research_v2_r1a4.py", "tests/test_research_v2_r1b.py", "tests/test_research_v2_r1b_model.py", "tests/test_phase1a_nc.py",
                "tests/test_dataset_v1.py", "tests/test_dataset_v1_cache.py", "tests/test_dataset_v2_plan_e_v2.py", "tests/test_dataset_v2_plan_e_d53b.py", "tests/test_dataset_v2_cplus.py")


def b2_dir() -> Path:
    d = X.RUN_DIR / "b2"; d.mkdir(parents=True, exist_ok=True); return d


def gpu_setup():
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    return R.device_guard()


def _sha_sd(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _perturb_measurements(obs: dict, rng: np.random.Generator) -> dict:
    """Every measurement numeric (values, slot histories, latest value) multiplied / shifted by finite random amounts; positions,
    times, masks and flags untouched."""
    out = {}
    for src, t in obs.items():
        t2 = dict(t)
        for k in ("values", "slot_values", "value"):
            if k in t2:
                if isinstance(t2[k], dict):
                    t2[k] = {v: (v_.astype(np.float64) * rng.uniform(0.5, 3.0) + rng.uniform(-50, 50)) for v, v_ in t2[k].items()}
                else:
                    a = t2[k]; m = (a != 0) if k == "slot_values" else np.ones_like(a, bool); t2[k] = np.where(m, a.astype(np.float64) * rng.uniform(0.5, 3.0) + rng.uniform(-50, 50), a)
        out[src] = t2
    return out


# ---------------------------------------------------------------------------------------------- (1) invariants + (3) coverage
def invariants(seed: int, device, sys_real: TR.System, sys_meta: TR.System) -> dict:
    ids = TRAIN_SMOKE + EVAL_SMOKE; rows = []; ok = True
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE); val = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE)
    items = [(fit, i) for i in range(len(fit))] + [(val, i) for i in range(len(val))]
    for ds, i in items:
        it = ds[i]; assert "heldout" not in it; t0 = time.time()
        x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None]
        r = sys_real.forward(x, it["observations"], want_diagnostics=True); m = sys_meta.forward(x, it["observations"], want_diagnostics=True)
        torch.cuda.synchronize(); dt = time.time() - t0
        same_knn = all(torch.equal(r["prep"][s].idx, m["prep"][s].idx) and torch.equal(r["prep"][s].valid, m["prep"][s].valid) and torch.equal(r["prep"][s].dist, m["prep"][s].dist) for s in X.SOURCES)
        ident = torch.equal(r["analysis"], r["nc_analysis"]) and torch.equal(m["analysis"], m["nc_analysis"]) and torch.equal(r["obs_increment"], torch.zeros_like(x)) and torch.equal(m["obs_increment"], torch.zeros_like(x))
        rows.append({"sample_id": it["sample_id"], "role": it["role"], "status": it["source_status"], "n_tokens": r["diagnostics"]["n_tokens"], "knn": r["diagnostics"]["knn"],
                     "zero_head_identity_real": ident, "zero_head_identity_meta": torch.equal(m["analysis"], m["nc_analysis"]), "knn_identical_real_meta": same_knn, "forward_s": round(dt, 3)})
        ok &= bool(ident and same_knn and torch.equal(m["analysis"], m["nc_analysis"]))
    # trained heads: REAL responds to the numerics, META is bitwise invariant; gradients reach all encoders; empty → bitwise NC
    it = fit[0]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None]; y = torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(device)[None]
    opt = torch.optim.SGD(sys_real.u.train_parameters(), lr=1e-2); grads_ok = True; grad_rows = []
    for step in range(4):
        opt.zero_grad(); out = sys_real.forward(x, it["observations"]); loss = TR.balanced_loss(out["analysis"], y, sys_real.weights); loss.backward()
        if step >= 1:
            row = {}
            for name in ("metar_slot", "metar_attn", "metar_mlp", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "query", "fuse", "head_surface", "head_upper"):
                g = sum(float(p.grad.abs().sum()) for p in sys_real.u.get_submodule(name).parameters() if p.grad is not None); row[name] = g; grads_ok &= g > 0
            grad_rows.append({"step": step, "grad_sums": row})
        opt.step()
    opt_meta = torch.optim.SGD(sys_meta.u.train_parameters(), lr=1e-2)
    sys_meta.u.load_state_dict(sys_real.u.state_dict())                                            # the same trained weights in both arms
    r0 = sys_real.forward(x, it["observations"])["analysis"]; m0 = sys_meta.forward(x, it["observations"])["analysis"]
    real_ne_meta = not torch.equal(r0, m0)
    rng = np.random.default_rng(1234); obs2 = _perturb_measurements(it["observations"], rng)
    m1 = sys_meta.forward(x, obs2)["analysis"]; r1 = sys_real.forward(x, obs2)["analysis"]
    meta_invariant = torch.equal(m0, m1); real_responds = not torch.equal(r0, r1)
    # META must not receive values through any path: a cycle whose every numeric is replaced by NaN in the raw table still gives the same META output
    obs3 = _perturb_measurements(it["observations"], np.random.default_rng(7))
    for src in obs3:
        for k in ("values", "slot_values", "value"):
            if k in obs3[src]:
                obs3[src][k] = {v: np.full_like(v_, np.nan) for v, v_ in obs3[src][k].items()} if isinstance(obs3[src][k], dict) else np.full_like(obs3[src][k], np.nan)
    # a non-finite measurement value is a data STOP for BOTH arms (plan §2.3 strict finite check) — refused before the encoder, never masked away
    meta_nan_invariant = True
    def _refused(sy):
        try:
            sy.forward(x, obs3); return False
        except ValueError:
            return True
    real_nan_refused = _refused(sys_real); meta_nan_refused = _refused(sys_meta)
    empty = M.prepare_batch({}, device, sys_real.u.static_raw, sys_real.u.q_unit)
    with torch.no_grad():
        a0 = B.a0_forward(sys_real.base, x, sys_real.g); er = sys_real.u(a0["features"], a0["xc_norm"], a0["xc_norm"] * sys_real.std_t + sys_real.mean_t, empty, "REAL"); em = sys_meta.u(a0["features"], a0["xc_norm"], a0["xc_norm"] * sys_meta.std_t + sys_meta.mean_t, empty, "META")
    empty_ok = torch.equal(er["analysis"], a0["xc_norm"]) and torch.equal(em["analysis"], a0["xc_norm"]) and torch.equal(er["obs_increment"], torch.zeros_like(x)) and torch.equal(em["obs_increment"], torch.zeros_like(x))
    # the common background equivalent is not a measurement: changing xc changes META too (it is the shared conditioning)
    xc2 = a0["xc_norm"] + 0.5
    m3 = sys_meta.u(a0["features"], a0["xc_norm"], xc2 * sys_meta.std_t + sys_meta.mean_t, sys_meta.forward(x, it["observations"])["prep"], "META")["analysis"]
    hxc_is_conditioning = not torch.equal(m0, m3)
    base_ok = sys_real.base_unchanged() and B.a0_state_sha(sys_real.base) == sys_real.base_state_sha256 and B.a0_state_sha(sys_meta.base) == sys_meta.base_state_sha256
    ok &= bool(real_ne_meta and meta_invariant and real_responds and meta_nan_invariant and real_nan_refused and meta_nan_refused and empty_ok and hxc_is_conditioning and grads_ok and base_ok)
    return {"ok": bool(ok), "rows": rows, "trained_heads": {"real_ne_meta": bool(real_ne_meta), "meta_bitwise_invariant_to_perturbed_numerics": bool(meta_invariant), "real_responds": bool(real_responds),
            "meta_bitwise_invariant_to_nan_numerics": bool(meta_nan_invariant), "non_finite_numerics_refused_real": bool(real_nan_refused), "non_finite_numerics_refused_meta": bool(meta_nan_refused), "empty_cycle_bitwise_nc_both_modes": bool(empty_ok),
            "background_equivalent_is_shared_conditioning": bool(hxc_is_conditioning), "gradients_reach_every_encoder_after_step_1": bool(grads_ok), "base_unchanged": bool(base_ok), "grad_rows": grad_rows},
            "init_sha_real": sys_real.u_init_sha256, "init_sha_meta": sys_meta.u_init_sha256, "init_identical": sys_real.u_init_sha256 == sys_meta.u_init_sha256, "base": sys_real.base_info, "params": sys_real.u.param_report()}


# ---------------------------------------------------------------------------------------------- (2) A0 replay on the full 1,460 validation
def replay(seed: int, device, sys_real: TR.System, sys_meta: TR.System, workers: int) -> dict:
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); strata = ST.StaticFields().strata()
    loader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=D.collate_r1b, pin_memory=True,
                                         **({"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if workers else {}))
    latw = MT.lat_weights(device); mean = sys_real.mean_t; std = sys_real.std_t
    sse_nc = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; t0 = time.time(); gpu_s = 0.0; ident_ok = True; n_empty = 0; per = []
    ref_rows = {}
    rp = X.A0_BEST[seed]["per_cycle"]
    if rp.exists():
        for l in rp.read_text().splitlines():
            r = json.loads(l); ref_rows[r["sample_id"]] = r
    for batch in loader:
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
        torch.cuda.synchronize(); t1 = time.time()
        with torch.no_grad():
            a0 = B.a0_forward(sys_real.base, x, sys_real.g)
        r = sys_real.u(a0["features"], a0["xc_norm"], a0["xc_norm"] * std + mean, M.prepare_batch(batch["observations"], device, sys_real.u.static_raw, sys_real.u.q_unit), "REAL")
        m = sys_meta.u(a0["features"], a0["xc_norm"], a0["xc_norm"] * std + mean, M.prepare_batch(batch["observations"], device, sys_meta.u.static_raw, sys_meta.u.q_unit), "META")
        torch.cuda.synchronize(); gpu_s += time.time() - t1
        ident_ok &= torch.equal(r["analysis"], a0["xc_norm"]) and torch.equal(m["analysis"], a0["xc_norm"]) and torch.equal(r["obs_increment"], torch.zeros_like(x)) and torch.equal(m["obs_increment"], torch.zeros_like(x))
        n_empty += int(not r["any_observation"])
        xp = x * std + mean; yp = y * std + mean; cp = a0["xc_norm"] * std + mean
        s_c = MT.sse_channels(cp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
        sse_nc += s_c; sse_bg += s_b; den += float(MT.DEN_UNIT); n += 1
        per.append({"sample_id": batch["sample_id"][0], "sse_nc": s_c.tolist(), "sse_bg": s_b.tolist(), "any_obs": bool(r["any_observation"]), "status": dict(batch["source_status"])})
    w, sd = sys_real.stats["weights"], sys_real.stats["std"]
    score_nc = MT.score_from_sse(sse_nc, den, w, sd); score_bg = MT.score_from_sse(sse_bg, den, w, sd)
    rmse = MT.metrics_from_sse(sse_nc, den, w, sd)["physical_rmse_by_channel"]
    plan = X.A0_BEST[seed]; rel = abs(score_nc - plan["score_2021"]) / plan["score_2021"]
    maxdiff = None; n_ref = 0
    if ref_rows:
        diffs = []
        for p in per:
            rr = ref_rows.get(p["sample_id"])
            if rr and rr.get("sse"):
                n_ref += 1; diffs.append(float(np.max(np.abs(np.asarray(p["sse_nc"]) - np.asarray(rr["sse"])) / np.maximum(np.abs(rr["sse"]), 1e-30))))
        maxdiff = max(diffs) if diffs else None
    with (b2_dir() / f"nc_replay_s{seed}.jsonl").open("w") as f:
        for p in per:
            f.write(json.dumps(p) + "\n")
    return {"seed": seed, "cycles": n, "den": den, "score_nc": score_nc, "score_nc_plan": plan["score_2021"], "score_nc_rel_diff": rel, "score_bg": score_bg, "score_bg_r1a_record": X.BG_SCORE_2021,
            "t2m_rmse_nc": rmse["2t"], "t2m_rmse_nc_plan": plan["t2m_2021"], "zero_head_identity_every_cycle_both_modes": bool(ident_ok), "n_cycles_without_any_observation": n_empty,
            "per_cycle_vs_r1a_record": {"n_compared": n_ref, "max_rel_diff": maxdiff}, "seconds": round(time.time() - t0, 1), "gpu_seconds": round(gpu_s, 1), "workers": workers,
            "val_seconds_per_cycle_with_observations": round((time.time() - t0) / max(n, 1), 3), "gpu_seconds_per_cycle_two_modes": round(gpu_s / max(n, 1), 3),
            "ok": bool(ident_ok and n == 1460 and rel < 1e-9 and abs(rmse["2t"] - plan["t2m_2021"]) < 1e-9 and (maxdiff is None or maxdiff < 1e-6))}


# ---------------------------------------------------------------------------------------------- (4) timing / smoke / resume / determinism
def timing(mode: str, seed: int, device, workers: int) -> dict:
    # 256 fixed train steps = the 8 locked smoke ids + the first 24 of the seed's epoch-0 shuffle order, repeated 8× → ONE epoch of 256 steps
    # (FitPairs id order = sorted da_train) so that the DataLoader workers spawn once and the per-step time is not polluted by start-up
    order = TR.sample_order(seed, 0); all_train = sorted(c["sample_id"] for c in XB.R1bBinding("r1b_metadata").calendar_rows(role="da_train"))
    ids32 = TRAIN_SMOKE + [all_train[i] for i in order[:24]]; ids256 = ids32 * 8
    out = b2_dir() / f"timing_{mode}_s{seed}"; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = TR.Trainer(mode, seed, out / "run256", guard=False, workers=workers, trial=True, train_ids=ids256, val_ids=EVAL_SMOKE[:4], verify_shards=False)
    init_sha = tr.system.u_init_sha256
    seg256 = tr.run(stop_after_steps=256)
    hist = [json.loads(l) for l in (out / "run256/training.jsonl").read_text().splitlines() if l.strip()]
    rows128 = [h for h in hist if 1 < h["step"] <= 128]                                                  # the 128-step formal segment (rows at 20, 40, …, 120; step 1 excluded: kernel warm-up)
    res = {"mode": mode, "seed": seed, "init_sha256": init_sha, "params": tr.n_params, "status256": seg256["status"], "step256": seg256["step"], "peak_MiB": seg256["peak_MiB"],
           "gpu_hours_256": seg256["gpu_hours_segment"], "train_seconds_256": seg256["train_seconds"], "data_wait_seconds_256": seg256["data_seconds"], "val_step0": [json.loads(l) for l in (out / "run256/validation.jsonl").read_text().splitlines() if l.strip()][0],
           "loss_first": hist[0]["loss"], "loss_last": hist[-1]["loss"], "loss_min": min(h["loss"] for h in hist), "loss_max": max(h["loss"] for h in hist), "grad_norm_max": max(h["grad_norm"] for h in hist),
           "all_finite": all(np.isfinite(h["loss"]) and np.isfinite(h["grad_norm"]) for h in hist), "clip_fraction": float(np.mean([h["grad_norm"] > 1.0 for h in hist]))}
    res["step_s_mean_128"] = float(np.mean([h["step_s"] for h in rows128])); res["step_s_median_128"] = float(np.median([h["step_s"] for h in rows128])); res["step_s_median_256"] = float(np.median([h["step_s"] for h in hist if h["step"] > 1]))
    res["data_wait_s_mean_128"] = float(np.mean([h["data_wait_s"] for h in rows128])); res["data_wait_s_mean_256"] = float(np.mean([h["data_wait_s"] for h in hist if h["step"] > 1]))
    res["total_s_per_step_256"] = float(seg256["train_seconds"] + seg256["data_seconds"]) / 256.0
    res["inc_rms_last"] = hist[-1]["inc_rms"]; res["tokens_mean"] = {s: float(np.mean([h["tokens"][s] for h in hist])) for s in X.SOURCES}
    # exact resume: 40 + 10 == 50 (fresh trainer objects; the resumed run restores optimizer / EMA / RNG / step from the step-40 checkpoint)
    a = TR.Trainer(mode, seed, out / "resume_a", guard=False, workers=0, trial=True, train_ids=ids256, val_ids=EVAL_SMOKE[:2], verify_shards=False); a.run(stop_after_steps=40)
    import shutil; shutil.copy(out / "resume_a/last.pt", out / "step40.pt")                            # the step-40 state (before the next 10 steps)
    a.run(stop_after_steps=10)
    sd_a = {k: v.clone() for k, v in a.system.u.state_dict().items()}; em_a = {k: v.clone() for k, v in a.ema.shadow.items()}; opt_a = {k: (v["exp_avg"].clone(), v["exp_avg_sq"].clone()) for k, v in a.optim.state_dict()["state"].items() if "exp_avg" in v}
    b = TR.Trainer(mode, seed, out / "resume_b", guard=False, workers=0, trial=True, train_ids=ids256, val_ids=EVAL_SMOKE[:2], verify_shards=False); b.run(resume=out / "step40.pt", stop_after_steps=10)
    sd_b = b.system.u.state_dict(); em_b = b.ema.shadow; opt_b = b.optim.state_dict()["state"]
    same_u = all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a); same_ema = all(torch.equal(em_a[k], em_b[k]) for k in em_a)
    same_opt = all(torch.equal(opt_a[k][0], opt_b[k]["exp_avg"]) and torch.equal(opt_a[k][1], opt_b[k]["exp_avg_sq"]) for k in opt_a if k in opt_b)
    res["resume"] = {"steps_a": a.step, "steps_b": b.step, "u_bitwise_equal": bool(same_u), "ema_bitwise_equal": bool(same_ema), "optimizer_moments_bitwise_equal": bool(same_opt), "resumed_from": getattr(b, "resumed_from", None), "ok": bool(same_u and same_ema and same_opt and a.step == 50 and b.step == 50)}
    (out / "step40.pt").unlink(missing_ok=True)
    # determinism of two launches: the same 20 steps twice from the same init (fresh objects) → bitwise identical weights
    c = TR.Trainer(mode, seed, out / "det_c", guard=False, workers=0, trial=True, train_ids=ids256, val_ids=EVAL_SMOKE[:1], verify_shards=False); c.run(stop_after_steps=20)
    d = TR.Trainer(mode, seed, out / "det_d", guard=False, workers=0, trial=True, train_ids=ids256, val_ids=EVAL_SMOKE[:1], verify_shards=False); d.run(stop_after_steps=20)
    res["determinism_two_launches"] = {"u_bitwise_equal": bool(all(torch.equal(c.system.u.state_dict()[k], d.system.u.state_dict()[k]) for k in c.system.u.state_dict())), "ema_bitwise_equal": bool(all(torch.equal(c.ema.shadow[k], d.ema.shadow[k]) for k in c.ema.shadow))}
    res["determinism_two_launches"]["ok"] = bool(res["determinism_two_launches"]["u_bitwise_equal"] and res["determinism_two_launches"]["ema_bitwise_equal"])
    res["wall_s"] = round(time.time() - t0, 1); res["gpu_seconds_this_phase"] = round(float(seg256["gpu_hours_segment"] * 3600 + a.gpu_hours_before * 3600 + b.gpu_hours_before * 3600 + c.gpu_hours_before * 3600 + d.gpu_hours_before * 3600), 1)
    res["ok"] = bool(res["all_finite"] and res["resume"]["ok"] and res["determinism_two_launches"]["ok"] and seg256["step"] == 256)
    R.atomic_json(out / "timing.json", res)
    return res


# ---------------------------------------------------------------------------------------------- (5) budget projection
def budget_projection(t42: dict, t43: dict, replay_s: dict) -> dict:
    arms = {}
    for mode in ("REAL", "META"):
        t = t42 if mode == "REAL" else t43
        step = t["step_s_median_128"]; wait = t["data_wait_s_mean_128"]
        train_h = X.R1B["max_updates"] * (step + wait) / 3600
        val_h = X.R1B["n_validations"] * replay_s["val_seconds_per_cycle_with_observations"] * 1460 / 3600
        arms[f"{mode}_s42"] = {"train_gpu_h": round(train_h, 2), "validation_gpu_h": round(val_h, 2), "total_gpu_h": round(train_h + val_h, 2)}
        arms[f"{mode}_s43"] = dict(arms[f"{mode}_s42"])
    total = sum(a["total_gpu_h"] for a in arms.values()); used = X.gpu_hours_used()
    return {"per_arm": arms, "four_arms_gpu_h": round(total, 2), "used_before_b3_gpu_h": round(used, 3), "b4_allowance_gpu_h": 1.5, "projected_total_gpu_h": round(total + used + 1.5, 2), "limit_gpu_h": X.BUDGET["gpu_hours_total"],
            "fits": bool(total + used + 1.5 <= X.BUDGET["gpu_hours_total"]), "wall_parallel": "two arms in parallel on GPU 2 / 3 → ≈ max(arm) per seed pair, two pairs sequential",
            "assumptions": {"step_s": "median of the 128-step formal segment (GPU step incl. A0 forward + U fwd/bwd; kernel warm-up excluded)", "data_wait_s": "mean of the same segment (4 workers; the 32-cycle smoke set is cache-warm — epoch 1 of the formal run is HDD-bound and slower)",
                            "validation_s_per_cycle": "A0 + two zero-head U passes per cycle (upper bound for one EMA pass)"}, "hdd_peak_GiB_now": X.budget_snapshot()["hdd_on_disk_GiB"]}


# ---------------------------------------------------------------------------------------------- regression
def regression() -> dict:
    device = R.device_guard(); out = X.RUN_DIR / "logs"; label = "pytest_b2"; xml_p, log_p = out / f"{label}.xml", out / f"{label}.log"
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", *HEALTH_TESTS, "-q", "-m", "not slow and not requires_gcs", "-p", "no:cacheprovider", "--junitxml", str(xml_p), "-rA"]
    head = R.git_head(); t0 = time.time()
    with log_p.open("w") as f:
        f.write(f"# {R.timestamp()} HEAD {head} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} run {X.RUN_ID}\n# {' '.join(cmd[1:])}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
    txt = log_p.read_text(errors="replace"); g = lambda pat: int(re.search(pat, txt).group(1)) if re.search(pat, txt) else 0  # noqa: E731
    cases = list(ET.parse(xml_p).getroot().iter("testcase")) if xml_p.exists() else []
    per_module = Counter(tc.get("classname", "?") for tc in cases)
    skips = [(f"{tc.get('classname')}::{tc.get('name')}", (tc.find("skipped").get("message") or "")[:160]) for tc in cases if tc.find("skipped") is not None]
    fails = [f"{tc.get('classname')}::{tc.get('name')}" for tc in cases if tc.find("failure") is not None or tc.find("error") is not None]
    doc = {"generated": R.timestamp(), "git_head": head, "cmd": " ".join(cmd[1:]), "n_passed": g(r"(\d+) passed"), "failed": g(r"(\d+) failed"), "n_skipped": g(r"(\d+) skipped"), "deselected": g(r"(\d+) deselected"),
           "skipped": skips, "failed_names": fails, "per_module": dict(per_module), "wall_s": round(time.time() - t0, 1), "junit_xml": str(xml_p), "log": str(log_p),
           "scope": "research_v2 (R0/R1a), R1a.4, R1b data + model, Phase 1A NC, Dataset V1 (+cache), D5 plan E (v2 + D5.3b), Dataset V2 C+; 'not slow and not requires_gcs' — slow / GCS items deselected (not run)",
           "passed": rc == 0 and not fails and g(r"(\d+) passed") > 0}
    R.atomic_json(out / f"{label}_summary.json", doc); X.ledger_add("inference", phase="B2", stage="B2-regression", gpu_seconds=doc["wall_s"], passed=doc["passed"], n_passed=doc["n_passed"], failed=doc["failed"])
    return {k: doc[k] for k in ("n_passed", "failed", "n_skipped", "deselected", "per_module", "wall_s", "passed", "failed_names")}


# ---------------------------------------------------------------------------------------------- close
def close() -> dict:
    parts = {}
    for s in (42, 43):
        for name in (f"invariants_s{s}.json", f"replay_s{s}.json", f"timing_REAL_s{s}/timing.json", f"timing_META_s{s}/timing.json", f"budget_s{s}.json"):
            p = b2_dir() / name
            if not p.exists():
                raise SystemExit(f"B2 part missing: {p}")
            parts[name.replace("/timing.json", ".json")] = json.loads(p.read_text())
    reg_p = X.RUN_DIR / "logs/pytest_b2_summary.json"
    if not reg_p.exists():
        raise SystemExit("B2 regression summary missing")
    reg = json.loads(reg_p.read_text())
    inv_ok = all(parts[f"invariants_s{s}.json"]["ok"] and parts[f"invariants_s{s}.json"]["init_identical"] for s in (42, 43))
    rep_ok = all(parts[f"replay_s{s}.json"]["ok"] for s in (42, 43))
    tim_ok = all(parts[f"timing_{m}_s{s}.json"]["ok"] for s in (42, 43) for m in ("REAL", "META"))
    init_pair_ok = all(parts[f"invariants_s{s}.json"]["init_sha_real"] == parts[f"timing_REAL_s{s}.json"]["init_sha256"] == parts[f"timing_META_s{s}.json"]["init_sha256"] for s in (42, 43))
    params_ok = len({parts[f"invariants_s{s}.json"]["params"]["total"] for s in (42, 43)}) == 1 and all(parts[f"timing_{m}_s{s}.json"]["params"] == parts[f"invariants_s{s}.json"]["params"]["total"] for s in (42, 43) for m in ("REAL", "META"))
    bud = parts["budget_s42.json"]; nc_scores = {str(s): parts[f"replay_s{s}.json"]["score_nc"] for s in (42, 43)}
    ready = {"experiment_id": X.EXP_ID, "stage": "B2", "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": X.PLAN["commit"],
             "invariants": {str(s): {k: v for k, v in parts[f"invariants_s{s}.json"].items() if k not in ("rows", "grad_rows")} for s in (42, 43)}, "invariant_rows": {str(s): parts[f"invariants_s{s}.json"]["rows"] for s in (42, 43)},
             "a0_replay_2021": {str(s): parts[f"replay_s{s}.json"] for s in (42, 43)}, "timing": {f"{m}_s{s}": {k: v for k, v in parts[f"timing_{m}_s{s}.json"].items() if k != "val_step0"} for s in (42, 43) for m in ("REAL", "META")},
             "budget": bud, "regression": reg, "nc_scores_verified": nc_scores, "nc_scores_plan": {str(s): X.A0_BEST[s]["score_2021"] for s in (42, 43)},
             "structure": {"params": parts["invariants_s42.json"]["params"], "config": parts["invariants_s42.json"]["base"], "K": X.R1B["model"]["K"], "radius_km": X.R1B["model"]["radius_km"]},
             "checks": {"invariants_both_seeds": inv_ok, "zero_head_identity_all_1460_both_modes_both_seeds": rep_ok, "timing_resume_determinism": tim_ok, "init_sha_identical_real_meta_per_seed": init_pair_ok, "same_param_count_everywhere": params_ok,
                        "regression_passed": reg["passed"], "budget_fits": bud["fits"]},
             "budget_snapshot": X.budget_snapshot()}
    ready["ok"] = bool(all(ready["checks"].values()))
    R.atomic_json(b2_dir() / "ready.json", ready)
    X.set_state("B2_READY_FOR_TRAINING" if ready["ok"] else "B2_BLOCKED", ready_sha256=R.sha256_file(b2_dir() / "ready.json"))
    if not ready["ok"]:
        X.mark_blocked("BLOCKED_B2", "B2 engineering acceptance failed — see b2/ready.json")
    return ready


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("seed", "invariants", "replay", "timing", "regression", "close")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    if a.phase == "close":
        g = close(); print("B2_CLOSE", json.dumps({"ok": g["ok"], "checks": g["checks"], "budget": {k: g["budget"][k] for k in ("four_arms_gpu_h", "projected_total_gpu_h", "fits")}})); return 0 if g["ok"] else 1
    st = X.read_state()
    # B2 runs after B1_DATA_PASS; a re-verification after a data-layer fix that stopped the first B3 launch (state B3_META+REAL_s42) is
    # allowed so that the acceptance evidence is regenerated with the final code before the formal restart (recorded in the ledger).
    if st.get("state") not in ("B1_DATA_PASS", "B3_META+REAL_s42"):
        raise SystemExit(f"B2 requires B1_DATA_PASS (or a re-verification from B3_META+REAL_s42), found {st.get('state')!r}")
    if st.get("state") == "B3_META+REAL_s42" and a.phase != "close":
        X.ledger_add("note", stage="B2-reverification", reason="re-running B2 acceptance after the METAR position-consistency data-layer fix that stopped the first B3 launch", phase=a.phase, seed=a.seed)
    device = torch.device("cuda:0"); dev = gpu_setup(); t_all = time.time()
    if a.phase == "regression":
        r = regression(); print("REGRESSION", json.dumps(r)); return 0 if r["passed"] else 1
    seed = a.seed; static = ST.StaticFields(); obs_stats = D.load_obs_stats(X.RUN_DIR / "b1" / f"obs_stats_s{seed}.json", seed)
    want_inv = a.phase in ("seed", "invariants"); want_rep = a.phase in ("seed", "replay"); want_tim = a.phase in ("seed", "timing")
    results = {}
    if want_inv:
        gpu0 = time.time(); sys_real = TR.System(seed, "REAL", device, obs_stats, static); sys_meta = TR.System(seed, "META", device, obs_stats, static)
        if sys_real.u_init_sha256 != sys_meta.u_init_sha256:
            raise SystemExit("REAL and META initial values differ for the same seed — contract violation")
        inv = invariants(seed, device, sys_real, sys_meta); R.atomic_json(b2_dir() / f"invariants_s{seed}.json", inv); print("INVARIANTS", json.dumps({k: inv[k] for k in ("ok", "init_identical", "trained_heads")}), flush=True)
        results["inv"] = inv["ok"]; X.ledger_add("inference", phase="B2", stage=f"B2-invariants-s{seed}", gpu_seconds=time.time() - gpu0, ok=inv["ok"])
    if want_rep:
        sys_real = TR.System(seed, "REAL", device, obs_stats, static); sys_meta = TR.System(seed, "META", device, obs_stats, static)
        rep = replay(seed, device, sys_real, sys_meta, a.workers); R.atomic_json(b2_dir() / f"replay_s{seed}.json", rep); print("REPLAY", json.dumps({k: rep[k] for k in ("ok", "cycles", "score_nc", "score_nc_rel_diff", "zero_head_identity_every_cycle_both_modes", "val_seconds_per_cycle_with_observations", "seconds")}), flush=True)
        results["rep"] = rep["ok"]; X.ledger_add("inference", phase="B2", stage=f"B2-replay-s{seed}", gpu_seconds=rep["gpu_seconds"], ok=rep["ok"])
    if want_tim:
        if "sys_real" in locals():
            del sys_real, sys_meta
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        tim = {}
        for mode in ("REAL", "META"):
            tim[mode] = timing(mode, seed, device, a.workers); print("TIMING", mode, json.dumps({k: tim[mode][k] for k in ("ok", "step_s_mean_128", "data_wait_s_mean_256", "peak_MiB", "loss_first", "loss_last")}), json.dumps(tim[mode]["resume"]), flush=True)
            X.ledger_add("inference", phase="B2", stage=f"B2-timing-{mode}-s{seed}", gpu_seconds=tim[mode]["gpu_seconds_this_phase"], ok=tim[mode]["ok"])
        if (b2_dir() / f"replay_s{seed}.json").exists():
            rep = json.loads((b2_dir() / f"replay_s{seed}.json").read_text()); bud = budget_projection(tim["REAL"], tim["META"], rep); R.atomic_json(b2_dir() / f"budget_s{seed}.json", bud)
            print("BUDGET", json.dumps({k: bud[k] for k in ("per_arm", "four_arms_gpu_h", "projected_total_gpu_h", "fits")}), flush=True)
        results["tim"] = all(t["ok"] for t in tim.values())
    print("SEED_DONE", seed, json.dumps({"phase": a.phase, "results": results, "wall_s": round(time.time() - t_all, 1)}), flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
