#!/usr/bin/env python3
"""Research V2 · R1a.4 · D3 — frozen-feature minimal targeted compensation head (recipe A0-HEAD, plan §4); only after a D2 scientific failure.

    CUDA_VISIBLE_DEVICES=3 OFFGRID_DA_RESEARCH_V2_RUN_ID=<run> .venv/bin/python scripts/research_v2_r1a4_head.py --seed 42 --smoke
    CUDA_VISIBLE_DEVICES=3 OFFGRID_DA_RESEARCH_V2_RUN_ID=<run> .venv/bin/python scripts/research_v2_r1a4_head.py --seed 42            # train (≤ 1 decade pass) + decision
    CUDA_VISIBLE_DEVICES=3 … --seed 42 --resume                                                                          # exact resume from last.pt
    CUDA_VISIBLE_DEVICES=3 … --seed 42 --final-only                                                                      # reload best → full 2021 → decision

Smoke (synthetic tests live in tests/test_research_v2_r1a4.py; here the first 8 fit-192 training samples by date): zero-δ full-82
identity, routing, gradients only on the new head, one optimizer/EMA step leaves the base and the 76 non-target channels bitwise
invariant, reload, finite, exact resume (3 + 2 == 5, bitwise).  Smoke weights are discarded.
Training: A0 EMA (own seed) frozen eval/no_grad; six zero-init Linear(96, 4) heads (2,328 params); AdamW lr 3e-5 wd .01, clip 1,
warmup 200 → cosine to 0.05×lr over 14,612 updates; EMA .999 on the head only; loss = frozen-w_c-weighted normalised MSE on the six
target channels (cos-lat area); full 1,460 validation (EMA + RAW, per-cycle physical SSE + strata + 76-channel identity) at
3,653 / 7,306 / 10,959 / 14,612; checkpoint = lowest full-82 EMA composite (ties → earlier); patience 3.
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
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import r1a4 as X  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

SAVE_EVERY = 1000


def run_dir(s: int) -> Path:
    d = X.out_dir() / f"A0_HEAD_s{s}"; d.mkdir(parents=True, exist_ok=True); return d


def loader_of(ds, workers: int, shuffle_order: list[int] | None = None):
    sub = Subset(ds, shuffle_order) if shuffle_order is not None else ds
    return DataLoader(sub, batch_size=1, shuffle=False, num_workers=workers, collate_fn=RL.collate, pin_memory=True, worker_init_fn=RL.worker_init_fn,
                      **({"multiprocessing_context": "spawn", "prefetch_factor": 4} if workers else {}))


def shutdown(loader):
    if hasattr(loader, "_iterator") and loader._iterator is not None:
        loader._iterator._shutdown_workers()


def head_sha(head) -> str:
    h = hashlib.sha256()
    for k, v in sorted(head.heads.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class HeadEMA:
    def __init__(self, head, decay: float):
        self.decay = decay; self.shadow = {k: v.detach().clone() for k, v in head.heads.state_dict().items()}

    @torch.no_grad()
    def update(self, head):
        for k, v in head.heads.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)


@torch.inference_mode()
def eval_head_both(head_raw, shadow: dict, loader, device, base, stats, strata) -> tuple[dict, dict]:
    """One pass over the loader: per-cycle physical SSE of the EMA head (full record incl. strata + 76-channel identity vs the base alone)
    and pooled SSE of the RAW head on the same batches — the two never see different data."""
    mean = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[:, None, None]; std = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[:, None, None]
    clone = X.A0Head(base, device); clone.heads.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); clone.eval(); head_raw.eval()
    g = X.static_tensor(device); latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    nt = [X.IDX[c] for c in X.NON_TARGETS]
    sse = np.zeros(82); sse_bg = np.zeros(82); sse_a0 = np.zeros(82); sse_raw = np.zeros(82); den = 0.0; n = 0; t0 = time.time(); per = []; identity_ok = True; checks = 0
    strat_acc = {k: {"sse": np.zeros(82), "sse_bg": np.zeros(82), "sse_a0": np.zeros(82), "den": MT.den_of_mask(v, latw)} for k, v in strata.items()}
    for batch in loader:
        x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); g1 = g.expand(x.shape[0], -1, -1, -1)
        o = clone(x, g1); o_raw = head_raw(x, g1); ref = X.a0_forward(base, x, g)
        ok = all(torch.equal(t_[:, nt], ref["inc_norm"][:, nt]) for t_ in (o["inc_norm"], o["inc_norm_a0"], o_raw["inc_norm"], o_raw["inc_norm_a0"])) and all(torch.equal(t_[:, nt], ref["analysis_norm"][:, nt]) for t_ in (o["analysis_norm"], o["analysis_norm_a0"], o_raw["analysis_norm"], o_raw["analysis_norm_a0"]))
        identity_ok &= bool(ok); checks += 1
        xp = X.to_phys(x, mean, std); yp = X.to_phys(y, mean, std); pp = X.to_phys(o["analysis_norm"], mean, std); pp0 = X.to_phys(o["analysis_norm_a0"], mean, std); pr = X.to_phys(o_raw["analysis_norm"], mean, std)
        s_m = MT.sse_channels(pp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy(); s_0 = MT.sse_channels(pp0, yp, latw).cpu().numpy(); s_r = MT.sse_channels(pr, yp, latw).cpu().numpy()
        d_b = float(MT.DEN_UNIT) * x.shape[0]; sse += s_m; sse_bg += s_b; sse_a0 += s_0; sse_raw += s_r; den += d_b; n += 1
        rec_ = {"sample_id": batch["sample_id"][0], "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": s_m.tolist(), "sse_a0": s_0.tolist(), "sse_bg": s_b.tolist(), "strata": {}}
        for k, mk in strat_t.items():
            e = MT.sse_masked(pp, yp, mk, latw).cpu().numpy(); e0 = MT.sse_masked(pp0, yp, mk, latw).cpu().numpy(); b_ = MT.sse_masked(xp, yp, mk, latw).cpu().numpy()
            strat_acc[k]["sse"] += e; strat_acc[k]["sse_a0"] += e0; strat_acc[k]["sse_bg"] += b_; rec_["strata"][k] = {"sse": e.tolist(), "sse_a0": e0.tolist(), "sse_bg": b_.tolist()}
        per.append(rec_)
    ev = {"sse": sse, "sse_bg": sse_bg, "sse_a0": sse_a0, "den": den, "cycles": n, "seconds": round(time.time() - t0, 1), "strata": strat_acc, "per_cycle": per, "identity_76_ok": bool(identity_ok), "identity_checks": checks}
    ev_raw = {"sse": sse_raw, "den": den, "cycles": n, "seconds": ev["seconds"], "identity_76_ok": bool(identity_ok)}
    return ev, ev_raw


def eval_head_with(head, shadow: dict, loader, device, base, stats, strata):
    """Full validation of the EMA (or raw) head weights on a fresh A0Head clone (frozen base shared): per-cycle physical SSE, strata,
    76-channel identity vs the base alone on every batch."""
    clone = X.A0Head(base, device); clone.heads.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); clone.eval()
    return X.eval_candidate(clone, loader, device, stats, strata, base_model=base, identity_check=True)


def signature(seed: int, base_info: dict, order_sha: str, stats: dict) -> dict:
    return {"recipe": "A0-HEAD", "seed": seed, "purpose": "research_nc_fit", "head": {k: X.HEAD[k] for k in ("n_params", "lr", "wd", "betas", "eps", "amsgrad", "clip", "warmup", "floor", "ema_decay", "validate_every", "max_updates", "patience", "batch")},
            "base_a0_ema_sha256": base_info["sha256"], "base_state_sha256": base_info["base_state_sha256"], "order_sha256": order_sha, "train_signature": {"n": 14612, "calendar": "nc_train 2008–2017 (signed ResearchBinding research_nc_fit)"},
            "stats": {"state": stats["state_stats_sha256"], "loss": stats["loss_weights_sha256"]}, "targets": X.TARGETS, "research_code_sha256": R.research_code_sha256()["sha256"], "deterministic": X.T.DETERMINISTIC["CUBLAS_WORKSPACE_CONFIG"]}


def smoke(seed: int, device, workers: int, pace: float | None, out: Path) -> dict:
    stats = ST.decade_stats(); base, info = X.load_a0_ema(seed, device); g = X.static_tensor(device)
    train, _ = X.datasets(workers=0, pace_mib_s=None, train_ids=sorted(T.fit192())[:8])
    items = [RL.to_torch(train[i]) for i in range(len(train))]
    rec = {"seed": seed, "samples": [it["sample_id"] for it in items], "base_sha": info["sha256"]}
    torch.manual_seed(seed); head = X.A0Head(base, device); base_state0 = {k: v.clone() for k, v in base.state_dict().items()}; base_sha0 = X._sha_state(base_state0)
    x0 = items[0]["background_normalized"][None].to(device); y0 = items[0]["target_normalized"][None].to(device)
    with torch.no_grad():
        o = head(x0, g); ref = X.a0_forward(base, x0, g)
    rec["zero_delta_full82_bitwise"] = bool(torch.equal(o["inc_norm"], ref["inc_norm"]) and torch.equal(o["analysis_norm"], ref["analysis_norm"]))
    rec["zero_delta_physical_bitwise"] = bool(torch.equal(X.to_phys(o["analysis_norm"], torch.as_tensor(stats["mean"], device=device)[:, None, None], torch.as_tensor(stats["std"], device=device)[:, None, None]), X.to_phys(ref["analysis_norm"], torch.as_tensor(stats["mean"], device=device)[:, None, None], torch.as_tensor(stats["std"], device=device)[:, None, None])))
    with torch.no_grad():
        head.heads[4].bias.fill_(0.1)
    o4 = head(x0, g); ch4 = X.IDX[X.TARGETS[4]]
    rec["single_layer_routing_only_channel_changed"] = [c for c in range(82) if not torch.equal(o4["inc_norm"][0, c], ref["inc_norm"][0, c])] == [ch4]
    with torch.no_grad():
        head.heads[4].bias.zero_(); head.heads[2].weight.normal_(std=0.02)
    head.zero_grad(set_to_none=True); loss = X.head_loss(head(x0, g)["analysis_norm"], y0, stats["weights"]); loss.backward()
    rec["grads_only_on_head"] = all(p.grad is None for p in head.base.parameters()) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.head_parameters())
    opt = torch.optim.AdamW(head.head_parameters(), lr=X.HEAD["lr"], weight_decay=X.HEAD["wd"], betas=X.HEAD["betas"], eps=X.HEAD["eps"], amsgrad=False); ema = HeadEMA(head, X.HEAD["ema_decay"])
    torch.nn.utils.clip_grad_norm_(head.head_parameters(), 1.0, error_if_nonfinite=True); opt.step(); ema.update(head)
    o5 = head(x0, g); nt = [X.IDX[c] for c in X.NON_TARGETS]
    rec["base_bitwise_unchanged_after_step"] = X._sha_state({k: v.clone() for k, v in base.state_dict().items()}) == base_sha0
    rec["non_target_76_bitwise_invariant_after_step"] = bool(torch.equal(o5["inc_norm"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(o5["analysis_norm"][:, nt], ref["analysis_norm"][:, nt]))
    rec["finite"] = bool(torch.isfinite(o5["analysis_norm"]).all()) and bool(math.isfinite(float(loss)))
    clone = X.A0Head(base, device); clone.load_state_dict(head.state_dict(), strict=True)
    rec["reload_bitwise"] = bool(torch.equal(clone(x0, g)["analysis_norm"], o5["analysis_norm"]))
    # exact resume: 3 steps + save + 2 steps in a NEW head == 5 continuous steps (deterministic kernels; RNG / optimizer / EMA / order restored)
    def fresh():
        torch.manual_seed(seed); h = X.A0Head(base, device); o_ = torch.optim.AdamW(h.head_parameters(), lr=X.HEAD["lr"], weight_decay=X.HEAD["wd"], betas=X.HEAD["betas"], eps=X.HEAD["eps"]); return h, o_, HeadEMA(h, X.HEAD["ema_decay"])
    def steps(h, o_, e_, xs, n):
        for i in range(n):
            x = xs[i]["background_normalized"][None].to(device); y = xs[i]["target_normalized"][None].to(device); o_.zero_grad(set_to_none=True)
            l = X.head_loss(h(x, g)["analysis_norm"], y, stats["weights"]); l.backward(); torch.nn.utils.clip_grad_norm_(h.head_parameters(), 1.0); o_.step(); e_.update(h)
    h1, o1, e1 = fresh(); steps(h1, o1, e1, items, 3)
    import copy
    ckpt = {"heads": {k: v.clone() for k, v in h1.heads.state_dict().items()}, "opt": copy.deepcopy(o1.state_dict()), "ema": {k: v.clone() for k, v in e1.shadow.items()}, "rng": torch.get_rng_state().clone(), "step": 3}   # deep copy: the continuous run mutates its optimizer state in place
    steps(h1, o1, e1, items[3:], 2)                                                            # continuous: steps 4–5 use samples 4–5
    h2, o2, e2 = fresh(); h2.heads.load_state_dict(ckpt["heads"]); o2.load_state_dict(ckpt["opt"]); e2.shadow = {k: v.clone() for k, v in ckpt["ema"].items()}; torch.set_rng_state(ckpt["rng"]); steps(h2, o2, e2, items[3:], 2)
    rec["resume_exact_3plus2_eq_5"] = all(torch.equal(h1.heads.state_dict()[k], h2.heads.state_dict()[k]) for k in h1.heads.state_dict()) and all(torch.equal(e1.shadow[k], e2.shadow[k]) for k in e1.shadow) \
        and all(torch.equal(o1.state_dict()["state"][i]["exp_avg"], o2.state_dict()["state"][i]["exp_avg"]) for i in o1.state_dict()["state"])
    rec["smoke_weights_discarded"] = True
    rec["ok"] = all(v is True for k, v in rec.items() if isinstance(v, bool))
    R.atomic_json(out / "head_identity.json", rec); R.ledger_add("inference", phase="D3", stage="D3-smoke", seed=seed, gpu_seconds=0.0, ok=rec["ok"])
    print(json.dumps(rec, indent=1)); return rec


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True, choices=(42, 43)); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--pace", type=float, default=50.0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--authorized-reason", default=None); ap.add_argument("--dry-run", action="store_true", help="exercise the full loop on tiny subsets (outputs under A0_HEAD_s{seed}_dryrun; never a candidate)")
    a = ap.parse_args(); R.ensure_run_root(); s = a.seed; out = X.out_dir(); rd = run_dir(s); t_all = time.time()
    dry_ids = None
    if a.dry_run:
        X.HEAD.update({"validate_every": 8, "max_updates": 16, "warmup": 4}); rd = X.out_dir() / f"A0_HEAD_s{s}_dryrun"; rd.mkdir(exist_ok=True); a.workers = 0; a.pace = None
        dry_ids = {"train": sorted(T.fit192())[:24], "val": sorted(c["sample_id"] for c in C.active_calendar()["cycles"] if c["role"] == "validation")[:32]}
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    d2 = json.loads((out / f"d2_decision_s{s}.json").read_text()) if (out / f"d2_decision_s{s}.json").exists() else None
    if not a.smoke and not a.bench_only and not (d2 and d2["verdict"] in ("FAIL", "INCONCLUSIVE")) and not a.authorized_reason:
        raise SystemExit("D3 is only authorised after a D2 scientific failure (d2_decision verdict FAIL / INCONCLUSIVE)")
    R.check_gpu_budget("D3", planned_gpu_seconds=X.BUDGET["D3"] * 3600)
    dev = X.gpu_guard(); device = torch.device("cuda:0"); stats = ST.decade_stats(); w = stats["weights"]; strata = ST.StaticFields().strata()
    base, info = X.load_a0_ema(s, device); g = X.static_tensor(device); head_token = [X._token_index(c) for c in X.TARGETS]
    if a.smoke:
        rec = smoke(s, device, a.workers, a.pace, out); return 0 if rec["ok"] else 1
    # ---- data, order, signature
    if dry_ids:
        train, val = X.datasets(workers=0, pace_mib_s=None, train_ids=dry_ids["train"], val_ids=dry_ids["val"])
    else:
        train, val = X.datasets(workers=a.workers, pace_mib_s=a.pace)
    order = T.sample_order(s, 0, n=len(train)); order_sha = T.order_digest(order); sig = signature(s, info, order_sha, stats)
    if a.dry_run:
        sig["dry_run"] = True
    vloader = loader_of(val, a.workers)
    def cfg_doc():
        return {"recipe": "A0-HEAD", "seed": s, "head": X.HEAD, "targets": X.TARGETS, "token_index": head_token, "order_sha256": order_sha, "n_train": len(train), "signature": sig, "device": dev, "git_head": R.git_head(), "created": R.timestamp(),
                "pace_MiB_s_per_process": (a.pace / max(1, a.workers)) if a.pace else None, "workers": a.workers, "loss": "frozen-w_c-weighted normalised MSE on the six target channels, cos-lat area-normalised", "selection": "lowest full-82 EMA composite on the 1,460 validation at 3,653 / 7,306 / 10,959 / 14,612; ties → earlier; patience 3"}
    # ---- bench: 60 steps + one full validation → projection against the D3 budget
    if a.bench_only:
        torch.manual_seed(s); head = X.A0Head(base, device); head_token = [X._token_index(c) for c in X.TARGETS]
        opt = torch.optim.AdamW(head.head_parameters(), lr=X.HEAD["lr"], weight_decay=X.HEAD["wd"], betas=X.HEAD["betas"], eps=X.HEAD["eps"]); ema = HeadEMA(head, X.HEAD["ema_decay"])
        tl = loader_of(train, a.workers, order[:60]); t_prev = time.perf_counter(); waits = []; comps = []
        for batch in tl:
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); torch.cuda.synchronize(); t1 = time.perf_counter(); waits.append(t1 - t_prev)
            opt.zero_grad(set_to_none=True); loss = X.head_loss(head(x, g)["analysis_norm"], y, w); loss.backward(); torch.nn.utils.clip_grad_norm_(head.head_parameters(), 1.0); opt.step(); ema.update(head); torch.cuda.synchronize(); t2 = time.perf_counter(); comps.append(t2 - t1); t_prev = time.perf_counter()
        shutdown(tl); tv = time.time(); ev = eval_head_with(head, ema.shadow, vloader, device, base, stats, strata); val_s = time.time() - tv; shutdown(vloader)
        step_wall = float(np.mean(waits[10:]) + np.mean(comps[10:])); proj = {"step_wait_s": float(np.mean(waits[10:])), "step_compute_s": float(np.mean(comps[10:])), "step_wall_s": step_wall, "validation_s": val_s,
                    "projected_hours_per_seed": (X.HEAD["max_updates"] * step_wall + 4 * val_s + 60) / 3600, "two_seeds_h": 2 * (X.HEAD["max_updates"] * step_wall + 4 * val_s + 60) / 3600, "gpu_hours_used_D3_before": R.gpu_hours_used("D3"), "budget_D3_h": X.BUDGET["D3"]}
        proj["within_budget"] = proj["two_seeds_h"] + R.gpu_hours_used("D3") <= X.BUDGET["D3"] and proj["projected_hours_per_seed"] + R.gpu_hours_used("D3") <= X.BUDGET["D3"]
        R.atomic_json(out / f"head_bench_s{s}.json", proj); R.ledger_add("inference", phase="D3", stage="D3-bench", seed=s, gpu_seconds=time.time() - t_all, device=dev["uuid"])
        print(json.dumps(proj, indent=1)); return 0 if proj["within_budget"] else 2
    # ---- training
    torch.manual_seed(s); head = X.A0Head(base, device)
    opt = torch.optim.AdamW(head.head_parameters(), lr=X.HEAD["lr"], weight_decay=X.HEAD["wd"], betas=X.HEAD["betas"], eps=X.HEAD["eps"], amsgrad=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: X.head_lr(st)); ema = HeadEMA(head, X.HEAD["ema_decay"])
    base_sha = X._sha_state(base.state_dict()); step = 0; best = float("inf"); best_step = None; bad = 0; stopped = False; hist = []; gpu_before = 0.0
    def save(name, extra=None):
        tmp = rd / (name + ".tmp"); torch.save({"heads": head.heads.state_dict(), "ema": ema.shadow, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "best": best, "best_step": best_step, "bad": bad, "stopped": stopped, "sig": sig,
                                               "base_state_sha256": base_sha, "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(), "order_sha256": order_sha,
                                               "gpu_hours_before": gpu_before, "hist": hist, **(extra or {})}, tmp); os.replace(tmp, rd / name)
    if a.resume and (rd / "last.pt").exists():
        ck = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
        if ck["sig"] != sig or ck["base_state_sha256"] != base_sha:
            raise PermissionError("resume refused: signature / base SHA differs")
        head.heads.load_state_dict(ck["heads"]); ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}; opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, best, best_step, bad, stopped = ck["step"], ck["best"], ck["best_step"], ck["bad"], ck["stopped"]; gpu_before = float(ck.get("gpu_hours_before", 0.0)); hist = ck.get("hist", [])
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"]); torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all([torch.as_tensor(x, dtype=torch.uint8).cpu() for x in ck["rng_cuda"]])
    R.atomic_json(rd / "head_config.json", cfg_doc())
    if not a.final_only:
        if (rd / "result.json").exists() and not a.resume:
            print("already finished"); return 0
        torch.cuda.reset_peak_memory_stats(); t_gpu0 = time.time()
        if step == 0:
            # step-0 anchor: the zero head IS A0 (identity verified on real batches) — not a candidate; reference only.  Deterministic → an existing anchor is reused.
            ap_ = rd / "validation_step0_anchor.json"
            if ap_.exists():
                hist.append(json.loads(ap_.read_text())["history"]); print("step-0 anchor reused (deterministic)", flush=True)
            else:
                ev0 = eval_head_with(head, ema.shadow, vloader, device, base, stats, strata); sc0 = MT.score_from_sse(ev0["sse"], ev0["den"], w, stats["std"])
                R.ledger_add("inference", phase="D3", stage="D3-validation", seed=s, step=0, score=sc0, score_a0=MT.score_from_sse(ev0["sse_a0"], ev0["den"], w, stats["std"]), identity_ok=ev0["identity_76_ok"], gpu_seconds=ev0["seconds"])
                hist.append({"step": 0, "score": sc0, "score_raw": sc0, "score_a0": MT.score_from_sse(ev0["sse_a0"], ev0["den"], w, stats["std"]), "label": "step0_anchor", "t2m_rmse": float(np.sqrt(ev0["sse"][X.IDX["2t"]] / ev0["den"])), "lr": X.head_lr(0), "val_seconds": ev0["seconds"], "identity_76_ok": ev0["identity_76_ok"]})
                R.atomic_json(ap_, {"history": hist[-1], "strata": X.score_terms(ev0, w, stats["std"])["strata"]})
        acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0, "delta": 0.0}
        while step < X.HEAD["max_updates"] and not stopped:
            tl = loader_of(train, a.workers, order[step:]); t_prev = time.perf_counter()
            for batch in tl:
                x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); torch.cuda.synchronize(); t1 = time.perf_counter()
                opt.zero_grad(set_to_none=True); o = head(x, g); loss = X.head_loss(o["analysis_norm"], y, w)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite head loss")
                loss.backward(); gn = torch.nn.utils.clip_grad_norm_(head.head_parameters(), 1.0, error_if_nonfinite=True); opt.step(); ema.update(head); sched.step(); torch.cuda.synchronize()
                acc["loss"] += float(loss); acc["gn"] += float(gn); acc["clip"] += int(gn > 1.0); acc["n"] += 1; acc["delta"] += float(o["delta"].abs().max()); step += 1
                if step % 50 == 0:
                    with (rd / "head_training.jsonl").open("a") as f:
                        f.write(json.dumps({"step": step, "loss": float(loss), "grad_norm": float(gn), "lr": opt.param_groups[0]["lr"], "delta_max_abs": float(o["delta"].abs().max()), "head_l2": float(torch.sqrt(sum((p ** 2).sum() for p in head.head_parameters()))), "step_s": time.perf_counter() - t1, "data_wait_s": t1 - t_prev, "peak_MiB": torch.cuda.max_memory_allocated() / 2 ** 20}) + "\n")
                t_prev = time.perf_counter()
                if R.stop_requested() and step % 500 == 0:
                    save("last.pt"); print("STOP requested — saved last.pt at", step, flush=True); return 0
                if step % SAVE_EVERY == 0:
                    save("last.pt")
                if step % X.HEAD["validate_every"] == 0 or step == X.HEAD["max_updates"]:
                    if X._sha_state(base.state_dict()) != base_sha:
                        raise PermissionError("frozen A0 base changed during head training")
                    ev, ev_raw = eval_head_both(head, ema.shadow, vloader, device, base, stats, strata)     # EMA + RAW on the same batches (one I/O pass)
                    sc = MT.score_from_sse(ev["sse"], ev["den"], w, stats["std"]); sc_a0 = MT.score_from_sse(ev["sse_a0"], ev["den"], w, stats["std"]); sc_raw = MT.score_from_sse(ev_raw["sse"], ev_raw["den"], w, stats["std"])
                    hrec = {"step": step, "label": f"step{step}", "score": sc, "score_raw": sc_raw, "score_a0": sc_a0, "score_bg": MT.score_from_sse(ev["sse_bg"], ev["den"], w, stats["std"]), "t2m_rmse": float(np.sqrt(ev["sse"][X.IDX["2t"]] / ev["den"])),
                            "t2m_rmse_a0": float(np.sqrt(ev["sse_a0"][X.IDX["2t"]] / ev["den"])), "u10_rmse": float(np.sqrt(ev["sse"][0] / ev["den"])), "v10_rmse": float(np.sqrt(ev["sse"][1] / ev["den"])), "mslp_rmse": float(np.sqrt(ev["sse"][3] / ev["den"])),
                            "lr": opt.param_groups[0]["lr"], "val_seconds": ev["seconds"], "identity_76_ok": ev["identity_76_ok"], "train_loss_mean": acc["loss"] / max(acc["n"], 1), "grad_norm_mean": acc["gn"] / max(acc["n"], 1), "clip_fraction": acc["clip"] / max(acc["n"], 1),
                            "delta_max_abs_mean": acc["delta"] / max(acc["n"], 1), "head_l2": float(torch.sqrt(sum((p ** 2).sum() for p in head.head_parameters()))), "fit_gap_note": "fit-192 gap recorded in head_fit192.jsonl at each validation"}
                    # train-side fixed-192 gap (diagnostic only) under the same EMA head
                    fit_ids = [i for i in T.fit192() if i in train.ids]; fit_l = loader_of(Subset(train, [train.ids.index(i) for i in fit_ids]), 2); ef = eval_head_with(head, ema.shadow, fit_l, device, base, stats, strata); shutdown(fit_l)
                    hrec["fit192_score"] = MT.score_from_sse(ef["sse"], ef["den"], w, stats["std"]); hrec["fit192_score_a0"] = MT.score_from_sse(ef["sse_a0"], ef["den"], w, stats["std"])
                    with (rd / "head_fit192.jsonl").open("a") as f:
                        f.write(json.dumps({"step": step, "fit192_score": hrec["fit192_score"], "fit192_score_a0": hrec["fit192_score_a0"], "val_score": sc, "val_score_a0": sc_a0}) + "\n")
                    np.savez_compressed(rd / f"d3_cycle_sse_{hrec['label']}.npz", sample_id=np.array([p["sample_id"] for p in ev["per_cycle"]]), hour=np.array([p["hour"] for p in ev["per_cycle"]]), month=np.array([p["month"] for p in ev["per_cycle"]]), den=np.array([p["den"] for p in ev["per_cycle"]]),
                                         sse=np.array([p["sse"] for p in ev["per_cycle"]]), sse_a0=np.array([p["sse_a0"] for p in ev["per_cycle"]]), sse_bg=np.array([p["sse_bg"] for p in ev["per_cycle"]]))
                    with (rd / f"d3_cycle_sse_{hrec['label']}.jsonl").open("w") as f:
                        for p in ev["per_cycle"]:
                            f.write(json.dumps(p) + "\n")
                    hist.append(hrec); R.atomic_json(rd / f"head_validation_{hrec['label']}.json", {"history": hrec, "strata": X.score_terms(ev, w, stats["std"])["strata"]})
                    with (rd / "head_validation_curves.jsonl").open("a") as f:
                        f.write(json.dumps(hrec) + "\n")
                    print("VALIDATION", json.dumps({k: hrec[k] for k in ("step", "score", "score_raw", "score_a0", "score_bg", "t2m_rmse", "t2m_rmse_a0", "fit192_score", "identity_76_ok", "val_seconds")}), flush=True)
                    R.ledger_add("inference", phase="D3", stage="D3-validation", seed=s, step=step, score=sc, score_raw=sc_raw, score_a0=sc_a0, identity_ok=ev["identity_76_ok"], gpu_seconds=ev["seconds"] + ev_raw["seconds"] + ef["seconds"])
                    if sc < best:
                        best, best_step, bad = sc, step, 0; save("best.pt", {"score": sc, "hist": hist})
                    else:
                        bad += 1
                    save("last.pt"); acc = {"loss": 0.0, "gn": 0.0, "clip": 0, "n": 0, "delta": 0.0}
                    if bad >= X.HEAD["patience"]:
                        stopped = True; break
                if step >= X.HEAD["max_updates"]:
                    break
            shutdown(tl)
        gpu_before += (time.time() - t_gpu0) / 3600
        R.ledger_add("inference", phase="D3", stage="D3-train-segment", seed=s, gpu_seconds=time.time() - t_gpu0, steps=step)
        save("last.pt")
    # ---- final: reload best (fresh clone) → full 2021 → reproduce best → decision
    bk = torch.load(rd / "best.pt", map_location="cpu", weights_only=False)
    clone = X.A0Head(base, device); clone.heads.load_state_dict({k: v.to(device) for k, v in bk["ema"].items()}, strict=True); clone.eval()
    ev = X.eval_candidate(clone, vloader, device, stats, strata, base_model=base); shutdown(vloader)
    sc = MT.score_from_sse(ev["sse"], ev["den"], w, stats["std"])
    dec = X.single_seed_decision(ev["per_cycle"], [h for h in hist if h["step"] > 0], s, "A0-HEAD", stats, ev["identity_76_ok"])
    last_h = [h for h in hist if h["step"] > 0][-1] if any(h["step"] > 0 for h in hist) else None
    dec.update({"best_step": best_step, "best_score_recorded": best, "best_score_reloaded": sc, "reload_reproduces_best": abs(sc - best) <= 1e-12 * max(1, best), "identity_76_ok_final": ev["identity_76_ok"], "base_sha_unchanged": X._sha_state(base.state_dict()) == base_sha == info["base_state_sha256"],
                "early_stopped": stopped, "steps": step, "last_validation": last_h, "history": hist, "head_sha256_best": head_sha(clone), "base_a0_ema_sha256": info["sha256"], "order_sha256": order_sha, "gpu_hours_D3_total": R.gpu_hours_used("D3"),
                "device": dev, "git_head": R.git_head(), "at": R.timestamp(), "wall_s_this_process": round(time.time() - t_all, 1)})
    with (rd / "d3_cycle_sse_selected.jsonl").open("w") as f:
        for p in ev["per_cycle"]:
            f.write(json.dumps(p) + "\n")
    R.atomic_json(rd / "result.json", dec)
    if not a.dry_run:
        R.atomic_json(out / f"d3_decision_s{s}.json", dec); R.set_state("R1A4_D3_S42" if s == 42 else "R1A4_D3_DONE", d3_s=s, verdict=dec["verdict"], best_step=best_step)
    pd.DataFrame(hist).to_csv(rd / "head_validation_curves.csv", index=False)
    print(json.dumps({"seed": s, "verdict": dec["verdict"], "hard_failures": dec["hard_failures"], "manual_review_flags": dec["manual_review_flags"], "best_step": best_step, "score": sc, "score_a0": dec["score_a0"], "score_old_a": dec["score_old_a"], "t2m": dec["t2m"],
                      "target_z": {k: dec["target_layer_review"][k] for k in ("z_group_degradation_pct", "z_group_flag", "z_adjacent_flag", "target_resolved", "w_1000_degradation_pct")}, "early_stopped": stopped, "steps": step, "reload_ok": dec["reload_reproduces_best"], "identity": ev["identity_76_ok"], "gpu_hours_D3": R.gpu_hours_used("D3")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
