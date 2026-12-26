#!/usr/bin/env python3
"""Research V2 · R1b-fix · F2 — single-seed strictly matched retraining of REAL seed 42 with the unit-correct innovation (plan §4; resume
protocol docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md §1 / §4).  tmux, GPU 2/3 pinned, ≤ 4.75 GPU·h (17,100 s) in the resumed allowance, never
borrowing from F3, cumulative ≤ 6 GPU·h, checked WHILE the GPU is occupied (watchdog every 500 steps and before every validation, with a
safe-exit reserve) — a budget stop saves last.pt, marks BLOCKED_RESOURCE and is never auto-resumed.

    export OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_train.py run            # from the ORIGINAL seed-42 init (no warm start)
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_train.py run --resume   # exact resume of an interrupted segment (signature-bound, state-bound)
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_train.py run --final-only  # training finished (43,840 steps in last.pt): final checks + result only
    .venv/bin/python scripts/research_v2_r1b_fix_train.py pair                                 # init / order / NC evidence vs the old META s42 arm (CPU)

Every entry verifies the resume authorization (fail-closed) and that f1/ready.json is bound to it; ``--resume`` / ``--final-only`` never bypass
these gates.  Configuration strictly inherits B3: 4,384 × 10 epochs = 43,840 steps, batch 1, AdamW 3e-4 / wd .01 / betas (.9,.999) / eps 1e-8 /
clip 1.0, warmup 500 → cosine floor .05, EMA .999, FP32 deterministic kernels, only U updates, full normalised ERA5 82-channel
area-weighted MSE with the frozen decade weights; every epoch the full 2021 validation; selection = min EMA composite (ties → earlier);
no early stop.  META s42 is the read-only matched reference (F1 META_REUSE_VERIFIED) — never retrained here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

T_IMPORT0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402

F = X.R1BFIX; OLD = X.OLD_R1B_RUN_DIR; SEED = 42; RS = X.RESUME
GPU_TOUCHED = False                                                                                                       # set before the Trainer is constructed (the card is reserved from then on)


def out_dir() -> Path:
    d = X.RUN_DIR / "f2/REAL_s42_fix"; d.mkdir(parents=True, exist_ok=True); return d


def old_meta_evidence() -> dict:
    res = json.loads((OLD / "b3/META_s42/result.json").read_text()); epochs = [json.loads(l) for l in (OLD / "b3/META_s42/epochs.jsonl").read_text().splitlines() if l.strip()]
    return {"u_init_sha256": res["u_init_sha256"], "order_sha256_per_epoch": res["order_sha256_per_epoch"], "best_score": res["best_score"], "best_step": res["best_step"], "steps": res["steps"], "epochs": epochs}


def precheck(require_ready_state: bool = True) -> dict:
    """Common F2 entry: no active block, valid authorization (fail-closed), f1/ready.json bound to it (evidence SHAs unchanged), META reuse verified."""
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    auth = X.resume_authorization(); st = X.read_state()
    X.require_formal_authorization(auth, "F2 REAL s42 retraining"); X.refuse_decision_scope(auth, "F2 REAL s42 retraining (GPU)")   # rev6: decision-only — no re-training
    if require_ready_state and st.get("state") not in ("F1_READY_FOR_S42", "F2_REAL_S42_FIX_RUNNING"):
        raise SystemExit(f"F2 requires R1BFIX_READY_FOR_S42 (state F1_READY_FOR_S42), found {st.get('state')!r}")
    ready = json.loads((X.RUN_DIR / "f1/ready.json").read_text())
    bound = bool(ready.get("ok") and ready.get("resume_authorization_sha256") == R.sha256_file(X.resume_authorization_path()) and all(R.sha256_file(X.RUN_DIR / "f1" / n) == sha for n, sha in ready.get("evidence_sha256", {}).items()))
    if not bound:
        raise SystemExit("F1 ready.json is missing, not ok, or not bound to the current authorization / evidence — REAL retraining is not authorised")
    if ready["checks"]["meta_verdict"] != "META_REUSE_VERIFIED":
        raise SystemExit("F1 did not verify the META reuse — REAL retraining is not authorised")
    if not require_ready_state or True:                                                                                    # formal run: the v3 consistency record bound to the authorisation must be valid for THIS tree
        from offgrid_da.consistency.guard import enforce_formal_launch
        enforce_formal_launch(auth.get("consistency", {}).get("record"), repo_root=R.ROOT, what="F2 REAL s42 retraining")
    return {"auth": auth, "state": st, "ready": ready}


def budget_projection(ready: dict, out: Path | None = None, step: int | None = None) -> dict:
    """Exact seconds: F2 remaining allowance vs the bench estimate (whole run) or the remaining steps of an interrupted run; cumulative 6 h with
    F3's allowance reserved; the safe-exit reserve kept free."""
    proj = ready["summary"]["resource"]; b = X.resume_budget(); reserve = RS["reserve_seconds"]["F2_safe_exit"]; caps = b["caps"]
    if step is None:
        est = float(proj["F2_real_s42_estimate_s"]); per_step = None
    else:
        hist = [json.loads(l) for l in (out / "training.jsonl").read_text().splitlines() if l.strip()] if (out / "training.jsonl").exists() else []
        rows = [h for h in hist if h["step"] > 1]; per_step = float(np_quantile([h["step_s"] + h["data_wait_s"] for h in rows], 0.9)) if rows else float(proj["step_s_p90"] + proj["data_wait_s_p90"])
        remaining_steps = X.R1B["max_updates"] - step; remaining_vals = len([s for s in range(X.R1B["validate_every"], X.R1B["max_updates"] + 1, X.R1B["validate_every"]) if s > step])
        vpc = float(proj["val_seconds_per_cycle_replay"]); est = 60.0 + remaining_steps * per_step + (remaining_vals + 1) * 1460 * vpc * 1.15 + 120.0
    f3_est = float(proj["F3_estimate_s"])
    return {"estimate_s": round(est, 1), "per_step_p90_s": per_step, "remaining": {k: round(v, 1) for k, v in b["remaining"].items()}, "remaining_total": round(b["remaining_total"], 1), "reserve_s": reserve, "caps": caps,
            "f2_fits": bool(est + reserve <= b["remaining"]["F2"]), "f3_still_fits_after": bool(f3_est + RS["reserve_seconds"]["F3_safe_exit"] <= min(b["remaining"]["F3"], b["remaining_total"] - est - reserve)),
            "total_fits": bool(b["used_total_seconds"] + est + f3_est <= caps["total"] - reserve), "projection_source": "bench (whole run)" if step is None else f"interrupted run at step {step}"}


def np_quantile(v, q):
    import numpy as np
    return np.quantile(v, q)


def make_watchdog(tr, ledgered_f2_before_run: float):
    """Checked every 500 steps and before every validation: ledgered seconds of ALL stages + this segment's not-yet-ledgered occupancy must keep
    ``reserve`` seconds free inside the F2 allowance and inside the cumulative 6 h (F3 reserved); before a validation the estimated validation
    cost must also fit.  Returns a stop reason (str) or None."""
    def wd(self, before_validation: bool = False):
        running = max(0.0, time.time() - self.t_run0) - self.val_ledgered_s
        b = X.resume_budget({"F2": running})
        reserve = RS["reserve_seconds"]["F2_safe_exit"]
        if b["remaining"]["F2"] < reserve or b["remaining_total"] < reserve:
            return f"BUDGET: F2 live remaining {b['remaining']['F2']:.1f} s / total {b['remaining_total']:.1f} s < reserve {reserve:.0f} s (step {self.step})"
        if before_validation:
            try:
                v_est = float(json.loads((X.RUN_DIR / 'f1/ready.json').read_text())["summary"]["resource"]["val_seconds_per_cycle_replay"]) * 1460 * 1.2
            except Exception:  # noqa: BLE001
                v_est = 730.0                                                                                                   # conservative default (0.5 s × 1,460 cycles) when no bench record is readable
            v_est = self._last_val_s * 1.2 if getattr(self, "_last_val_s", None) else v_est
            if b["remaining"]["F2"] < v_est + reserve or b["remaining_total"] < v_est + reserve:
                return f"BUDGET: validation (~{v_est:.0f} s) + reserve would exceed the allowance (F2 live {b['remaining']['F2']:.1f} s, total {b['remaining_total']:.1f} s) at step {self.step}"
        return None
    orig_validate = tr.validate
    def validate(*a, **k):
        rec = orig_validate(*a, **k); tr._last_val_s = float(rec["val_seconds"]); return rec
    tr.validate = validate
    return wd


def cmd_run(a) -> int:
    pre = precheck(); out = out_dir(); res_p = out / "result.json"
    if res_p.exists() and not a.final_only:
        print("already finished:", res_p); return 0
    proj = pre["ready"]["summary"]["resource"]; caps = X.resume_budget()["caps"]
    # ---- the planned occupancy must fit BEFORE the GPU is reserved (whole run for a fresh start; remaining steps for a resume)
    if a.resume:
        if pre["state"].get("state") != "F2_REAL_S42_FIX_RUNNING" or not (out / "last.pt").exists():
            raise SystemExit("--resume requires state F2_REAL_S42_FIX_RUNNING and an existing last.pt (a budget stop is never auto-resumed)")
    elif a.final_only:
        if not (out / "last.pt").exists():
            raise SystemExit("--final-only requires last.pt (training must have reached 43,840 steps)")
    else:
        if pre["state"].get("state") != "F1_READY_FOR_S42":
            raise SystemExit(f"a fresh F2 start requires F1_READY_FOR_S42, found {pre['state'].get('state')!r}")
        bp = budget_projection(pre["ready"])
        if not (bp["f2_fits"] and bp["total_fits"] and bp["f3_still_fits_after"]):
            X.mark_blocked("BLOCKED_RESOURCE", f"F2 projection does not fit the resumed allowance: {json.dumps(bp)}"); raise SystemExit("BLOCKED_RESOURCE")
        R.pick_idle_gpu(2)
    global GPU_TOUCHED
    GPU_TOUCHED = True; t_init = time.time()
    tr = TR.Trainer("REAL", SEED, out, workers=a.workers, io_rate_MiB_s=X.BUDGET["hdd_io_MiB_s_per_parallel_process"], obs_stats_path=OLD / "b1/obs_stats_s42.json", ledger_phase="F2")
    oldm = old_meta_evidence(); proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text())
    init_ok = tr.system.u_init_sha256 == oldm["u_init_sha256"] == proto["branch_identity"]["init_sha256_new"] == proto["branch_identity"]["init_sha256_old_REAL_s42_result"]
    if not init_ok:
        raise SystemExit("the seed-42 initial values differ from the original R1b arms — refusing to train (no warm start, same init required)")
    if tr.sig["model_config"].get("innovation_contract") != F["innovation_contract"]:
        raise SystemExit("trainer signature lacks the unit-correct innovation contract")
    if tr.obs_stats_sha256 != F["obs_stats_s42_sha256"]:
        raise SystemExit("observation statistics sha differs from the locked record")
    X.ledger_add("inference", phase="F2", stage="F2-startup", gpu_seconds=round(time.time() - T_IMPORT0, 1), note="imports, shard-ledger verification (stat-bound), trainer construction, signature / init / contract checks")
    if a.resume or a.final_only:
        ck = torch_load_step(out / "last.pt"); bp = budget_projection(pre["ready"], out, None if a.final_only else ck)
        if a.final_only and ck != X.R1B["max_updates"]:
            raise SystemExit(f"--final-only: last.pt is at step {ck}, not {X.R1B['max_updates']}")
        if not a.final_only and not bp["f2_fits"]:
            X.mark_blocked("BLOCKED_RESOURCE", f"resume projection does not fit: {json.dumps(bp)}"); raise SystemExit("BLOCKED_RESOURCE")
    if not (a.resume or a.final_only):
        X.set_state("F2_REAL_S42_FIX_RUNNING", init_sha256=tr.system.u_init_sha256, started=R.timestamp(), authorization_sha256=R.sha256_file(X.resume_authorization_path()))
        X.ledger_add("note", stage="F2-start-REAL-s42-fix", init_sha256=tr.system.u_init_sha256, base_sha256=tr.system.base_info["sha256"], obs_stats_sha256=tr.obs_stats_sha256, code_sha256=tr.sig["research_code_sha256"]["sha256"],
                     cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), workers=a.workers, projection=bp, budget=X.resume_budget())
    ledgered_before = X.gpu_seconds_used("F2")
    tr.watchdog = make_watchdog(tr, ledgered_before); t0 = time.time()
    seg = {"status": "FINAL_ONLY"} if a.final_only else tr.run(resume=(out / "last.pt") if a.resume else None)
    if seg["status"] in ("STOPPED", "STOP_AFTER_STEPS", "STOP_WATCHDOG"):
        print(json.dumps(seg, default=str), flush=True)
        if seg["status"] == "STOP_WATCHDOG" or X.blocked():
            X.set_state("F2_BLOCKED", reason=seg.get("reason"), step=seg["step"]); X.mark_blocked("BLOCKED_RESOURCE", f"F2 stopped by the budget watchdog at step {seg['step']}: {seg.get('reason')}")
        return 1
    if seg["step"] != X.R1B["max_updates"]:
        raise SystemExit(f"training ended at step {seg['step']} ≠ {X.R1B['max_updates']} without a stop status")
    # ---- final checks on the same GPU (one full validation): ledgered, and inside the allowance
    X.resume_guard("F2", running_unledgered=0.0, reserve=RS["reserve_seconds"]["F2_safe_exit"] + 1460 * proj["val_seconds_per_cycle_replay"])
    t_fc = time.time(); checks = tr.final_checks(out / "per_cycle_val_selected.jsonl"); X.ledger_add("inference", phase="F2", stage="F2-final-checks", gpu_seconds=round(time.time() - t_fc, 1))
    hist = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines() if l.strip()]
    epochs = [json.loads(l) for l in (out / "epochs.jsonl").read_text().splitlines() if l.strip()] if (out / "epochs.jsonl").exists() else []
    orders_equal = [e["order_sha256"] for e in epochs] == [e["order_sha256"] for e in oldm["epochs"]]
    b = X.resume_budget()
    result = {"mode": "REAL", "seed": SEED, "experiment_id": F["exp_id"], "innovation_contract": F["innovation_contract"], "finished": R.timestamp(), "git_head": R.git_head(), "status": seg["status"], "steps": seg.get("step"),
              "best_step": tr.best_step, "best_score": tr.best, "best_is_final": tr.best_step == X.R1B["max_updates"], "final_score": hist[-1]["score"] if hist else None,
              "gpu_hours_total": seg.get("gpu_hours_total"), "gpu_hours_segment": seg.get("gpu_hours_segment"), "train_seconds": seg.get("train_seconds"), "data_wait_seconds": seg.get("data_seconds"), "peak_MiB": seg.get("peak_MiB"),
              "parameters": tr.n_params, "signature": tr.sig, "device": tr.device_info, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "checks": checks,
              "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_nc", "score_bg", "t2m_rmse", "t2m_rmse_nc", "lr", "val_seconds")} for h in hist],
              "order_sha256_per_epoch": [{"epoch": e["epoch"], "order_sha256": e["order_sha256"], "offset_start": e["offset_start"], "train_loss_mean": e["train_loss_mean"], "inc_rms_mean": e["inc_rms_mean"]} for e in epochs],
              "order_sha256_identical_to_old_META_s42": orders_equal, "init_sha256": tr.system.u_init_sha256, "init_identical_to_old_arms": init_ok, "base": {k: tr.system.base_info[k] for k in ("sha256", "base_state_sha256", "best_score_recorded")},
              "obs_stats_sha256": tr.obs_stats_sha256, "best_pt_sha256": R.sha256_file(out / "best.pt") if (out / "best.pt").exists() else None, "last_pt_sha256": R.sha256_file(out / "last.pt") if (out / "last.pt").exists() else None,
              "wall_s_this_process": time.time() - t0, "resumed_from": getattr(tr, "resumed_from", None), "workers": a.workers, "old_REAL_s42_buggy_for_diagnostic_only": proto["old_results_for_reference"]["REAL_s42_old_buggy_diagnostic_only"],
              "resume_authorization_sha256": R.sha256_file(X.resume_authorization_path()), "budget_seconds": {"F2_used": round(b["used_seconds"]["F2"], 1), "F2_cap": caps["F2"], "used_total": round(b["used_total_seconds"], 1), "total_cap": caps["total"]}}
    R.atomic_json(res_p, result)
    X.ledger_add("note", stage="F2-finished-REAL-s42-fix", status=result["status"], steps=result["steps"], best_score=result["best_score"], gpu_hours_total=result["gpu_hours_total"], budget_seconds=result["budget_seconds"])
    X.set_state("F2_REAL_S42_FIX_DONE", result_sha256=R.sha256_file(res_p))
    print("COMPLETE", json.dumps({k: result[k] for k in ("status", "steps", "best_step", "best_score", "final_score", "gpu_hours_total", "order_sha256_identical_to_old_META_s42", "budget_seconds")}), flush=True)
    return 0 if checks["ok"] and orders_equal else 1


def torch_load_step(p: Path) -> int:
    import torch
    return int(torch.load(p, map_location="cpu", weights_only=False)["step"])


def cmd_pair(a) -> int:
    pre = precheck(require_ready_state=False)
    if pre["state"].get("state") not in ("F2_REAL_S42_FIX_DONE", "F2_REAL_S42_FIX_RUNNING"):
        raise SystemExit(f"pair requires F2_REAL_S42_FIX_DONE, found {pre['state'].get('state')!r}")
    res = json.loads((out_dir() / "result.json").read_text()); oldm = old_meta_evidence(); proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text())
    pair = {"init_sha256_identical_to_old_META_s42_and_old_REAL_s42": res["init_sha256"] == oldm["u_init_sha256"] == proto["branch_identity"]["init_sha256_old_REAL_s42_result"],
            "order_sha256_per_epoch_identical": [o["order_sha256"] for o in res["order_sha256_per_epoch"]] == [e["order_sha256"] for e in oldm["epochs"]],
            "obs_stats_identical": res["obs_stats_sha256"] == F["obs_stats_s42_sha256"], "base_identical": res["base"]["sha256"] == X.A0_BEST[SEED]["sha256"], "innovation_contract": res["innovation_contract"],
            "nc_scores": {"REAL_fix_replay": res["checks"]["selected_score_nc"], "plan": X.A0_BEST[SEED]["score_2021"]}, "nc_scores_match_plan": abs(res["checks"]["selected_score_nc"] - X.A0_BEST[SEED]["score_2021"]) < 1e-9,
            "both_max_steps": res["steps"] == 43840 == oldm["steps"], "best": {"REAL_s42_fix": {"step": res["best_step"], "score": res["best_score"], "final": res["final_score"], "best_pt_sha256": res["best_pt_sha256"]},
                                                                                         "META_s42_old_reused": {"step": oldm["best_step"], "score": oldm["best_score"]}},
            "resume_authorization_sha256": R.sha256_file(X.resume_authorization_path()), "result_sha256": R.sha256_file(out_dir() / "result.json")}
    pair["ok"] = bool(pair["init_sha256_identical_to_old_META_s42_and_old_REAL_s42"] and pair["order_sha256_per_epoch_identical"] and pair["obs_stats_identical"] and pair["base_identical"] and pair["nc_scores_match_plan"] and pair["both_max_steps"] and res["checks"]["ok"])
    R.atomic_json(X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json", pair); print("PAIR", json.dumps(pair)); return 0 if pair["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "pair")); ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); a = ap.parse_args()
    rc = 1
    try:
        rc = cmd_run(a) if a.cmd == "run" else cmd_pair(a)
        return rc
    finally:
        if a.cmd == "run" and GPU_TOUCHED:
            # exact accounting: everything GPU-occupied in this process that the Trainer did not ledger (start-up, final checks, result writing)
            X.ledger_add("inference", phase="F2", stage="F2-process-overhead", gpu_seconds=round(max(0.0, (time.time() - T_IMPORT0) - X.gpu_seconds_used("F2")), 1), note="process wall minus the F2 events already ledgered", exit_code=rc)


if __name__ == "__main__":
    sys.exit(main())
