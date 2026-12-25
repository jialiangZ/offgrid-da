#!/usr/bin/env python3
"""Research V2 · R1b-fix · F2 — single-seed strictly matched retraining of REAL seed 42 with the unit-correct innovation (plan §4).
tmux, GPU 2/3 pinned, ≤ 5 GPU·h (new ledger).

    export OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_train.py run            # from the ORIGINAL seed-42 init (no warm start)
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_train.py run --resume   # exact resume (signature-bound; old checkpoints refused)
    .venv/bin/python scripts/research_v2_r1b_fix_train.py pair                                 # init / order / NC evidence vs the old META s42 arm

Configuration strictly inherits B3: 4,384 × 10 epochs = 43,840 steps, batch 1, AdamW 3e-4 / wd .01 / betas (.9,.999) / eps 1e-8 /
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402

F = X.R1BFIX; OLD = X.OLD_R1B_RUN_DIR; SEED = 42


def out_dir() -> Path:
    d = X.RUN_DIR / "f2/REAL_s42_fix"; d.mkdir(parents=True, exist_ok=True); return d


def old_meta_evidence() -> dict:
    res = json.loads((OLD / "b3/META_s42/result.json").read_text()); epochs = [json.loads(l) for l in (OLD / "b3/META_s42/epochs.jsonl").read_text().splitlines() if l.strip()]
    return {"u_init_sha256": res["u_init_sha256"], "order_sha256_per_epoch": res["order_sha256_per_epoch"], "best_score": res["best_score"], "best_step": res["best_step"], "steps": res["steps"], "epochs": epochs}


def cmd_run(a) -> int:
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    st = X.read_state()
    if st.get("state") not in ("F1_READY_FOR_S42", "F2_REAL_S42_FIX_RUNNING") and not (a.resume or a.final_only):
        raise SystemExit(f"F2 requires R1BFIX_READY_FOR_S42 (state F1_READY_FOR_S42), found {st.get('state')!r}")
    ready = json.loads((X.RUN_DIR / "f1/ready.json").read_text())
    if not ready["ok"] or ready["checks"]["meta_verdict"] != "META_REUSE_VERIFIED":
        raise SystemExit("F1 did not verify the META reuse — REAL retraining is not authorised")
    out = out_dir(); res_p = out / "result.json"
    if res_p.exists() and not a.final_only:
        print("already finished:", res_p); return 0
    proj = ready["summary"]["resource"]; used = X.gpu_hours_used()
    if not (a.resume or a.final_only):
        if used + proj["F2_real_s42_estimate_h"] + proj["F3_estimate_h"] > F["budget_gpu_h"]["total"]:
            X.mark_blocked("BLOCKED_RESOURCE", f"budget: used {used:.3f} h + F2 est {proj['F2_real_s42_estimate_h']} + F3 est {proj['F3_estimate_h']} > {F['budget_gpu_h']['total']}"); raise SystemExit("BLOCKED_RESOURCE")
        R.pick_idle_gpu(2)
    tr = TR.Trainer("REAL", SEED, out, workers=a.workers, io_rate_MiB_s=X.BUDGET["hdd_io_MiB_s_per_parallel_process"], obs_stats_path=OLD / "b1/obs_stats_s42.json")
    oldm = old_meta_evidence(); proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text())
    init_ok = tr.system.u_init_sha256 == oldm["u_init_sha256"] == proto["branch_identity"]["init_sha256_new"] == proto["branch_identity"]["init_sha256_old_REAL_s42_result"]
    if not init_ok:
        raise SystemExit("the seed-42 initial values differ from the original R1b arms — refusing to train (no warm start, same init required)")
    if tr.sig["model_config"].get("innovation_contract") != F["innovation_contract"]:
        raise SystemExit("trainer signature lacks the unit-correct innovation contract")
    if tr.obs_stats_sha256 != F["obs_stats_s42_sha256"]:
        raise SystemExit("observation statistics sha differs from the locked record")
    if not (a.resume or a.final_only):
        X.set_state("F2_REAL_S42_FIX_RUNNING", init_sha256=tr.system.u_init_sha256, started=R.timestamp())
        X.ledger_add("note", stage="F2-start-REAL-s42-fix", init_sha256=tr.system.u_init_sha256, base_sha256=tr.system.base_info["sha256"], obs_stats_sha256=tr.obs_stats_sha256, code_sha256=tr.sig["research_code_sha256"]["sha256"],
                     cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), workers=a.workers, projected_h=proj["F2_real_s42_estimate_h"], gpu_hours_used_before=used)
    t0 = time.time()
    seg = {"status": "FINAL_ONLY"} if a.final_only else tr.run(resume=(out / "last.pt") if a.resume else None)
    if seg["status"] in ("STOPPED", "STOP_AFTER_STEPS"):
        print(json.dumps(seg)); return 0
    if X.gpu_hours_used() > F["budget_gpu_h"]["total"]:
        X.mark_blocked("BLOCKED_RESOURCE", "total budget exceeded during F2"); raise SystemExit("BLOCKED_RESOURCE")
    checks = tr.final_checks(out / "per_cycle_val_selected.jsonl")
    hist = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines() if l.strip()]
    epochs = [json.loads(l) for l in (out / "epochs.jsonl").read_text().splitlines() if l.strip()] if (out / "epochs.jsonl").exists() else []
    orders_equal = [e["order_sha256"] for e in epochs] == [e["order_sha256"] for e in oldm["epochs"]]
    result = {"mode": "REAL", "seed": SEED, "experiment_id": F["exp_id"], "innovation_contract": F["innovation_contract"], "finished": R.timestamp(), "git_head": R.git_head(), "status": seg["status"], "steps": seg.get("step"),
              "best_step": tr.best_step, "best_score": tr.best, "best_is_final": tr.best_step == X.R1B["max_updates"], "final_score": hist[-1]["score"] if hist else None,
              "gpu_hours_total": seg.get("gpu_hours_total"), "gpu_hours_segment": seg.get("gpu_hours_segment"), "train_seconds": seg.get("train_seconds"), "data_wait_seconds": seg.get("data_seconds"), "peak_MiB": seg.get("peak_MiB"),
              "parameters": tr.n_params, "signature": tr.sig, "device": tr.device_info, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "checks": checks,
              "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_nc", "score_bg", "t2m_rmse", "t2m_rmse_nc", "lr", "val_seconds")} for h in hist],
              "order_sha256_per_epoch": [{"epoch": e["epoch"], "order_sha256": e["order_sha256"], "offset_start": e["offset_start"], "train_loss_mean": e["train_loss_mean"], "inc_rms_mean": e["inc_rms_mean"]} for e in epochs],
              "order_sha256_identical_to_old_META_s42": orders_equal, "init_sha256": tr.system.u_init_sha256, "init_identical_to_old_arms": init_ok, "base": {k: tr.system.base_info[k] for k in ("sha256", "base_state_sha256", "best_score_recorded")},
              "obs_stats_sha256": tr.obs_stats_sha256, "best_pt_sha256": R.sha256_file(out / "best.pt") if (out / "best.pt").exists() else None, "last_pt_sha256": R.sha256_file(out / "last.pt") if (out / "last.pt").exists() else None,
              "wall_s_this_process": time.time() - t0, "resumed_from": getattr(tr, "resumed_from", None), "workers": a.workers, "old_REAL_s42_buggy_for_diagnostic_only": proto["old_results_for_reference"]["REAL_s42_old_buggy_diagnostic_only"]}
    R.atomic_json(res_p, result)
    X.ledger_add("note", stage="F2-finished-REAL-s42-fix", status=result["status"], steps=result["steps"], best_score=result["best_score"], gpu_hours_total=result["gpu_hours_total"], gpu_hours_ledger=X.gpu_hours_used())
    X.set_state("F2_REAL_S42_FIX_DONE", result_sha256=R.sha256_file(res_p))
    print("COMPLETE", json.dumps({k: result[k] for k in ("status", "steps", "best_step", "best_score", "final_score", "gpu_hours_total", "order_sha256_identical_to_old_META_s42")}), flush=True)
    return 0 if checks["ok"] and orders_equal else 1


def cmd_pair(a) -> int:
    res = json.loads((out_dir() / "result.json").read_text()); oldm = old_meta_evidence(); proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text())
    pair = {"init_sha256_identical_to_old_META_s42_and_old_REAL_s42": res["init_sha256"] == oldm["u_init_sha256"] == proto["branch_identity"]["init_sha256_old_REAL_s42_result"],
            "order_sha256_per_epoch_identical": [o["order_sha256"] for o in res["order_sha256_per_epoch"]] == [e["order_sha256"] for e in oldm["epochs"]],
            "obs_stats_identical": res["obs_stats_sha256"] == F["obs_stats_s42_sha256"], "base_identical": res["base"]["sha256"] == X.A0_BEST[SEED]["sha256"], "innovation_contract": res["innovation_contract"],
            "nc_scores": {"REAL_fix_replay": res["checks"]["selected_score_nc"], "plan": X.A0_BEST[SEED]["score_2021"]}, "nc_scores_match_plan": abs(res["checks"]["selected_score_nc"] - X.A0_BEST[SEED]["score_2021"]) < 1e-9,
            "both_max_steps": res["steps"] == 43840 == oldm["steps"], "best": {"REAL_s42_fix": {"step": res["best_step"], "score": res["best_score"], "final": res["final_score"], "best_pt_sha256": res["best_pt_sha256"]},
                                                                                        "META_s42_old_reused": {"step": oldm["best_step"], "score": oldm["best_score"]}}}
    pair["ok"] = bool(pair["init_sha256_identical_to_old_META_s42_and_old_REAL_s42"] and pair["order_sha256_per_epoch_identical"] and pair["obs_stats_identical"] and pair["base_identical"] and pair["nc_scores_match_plan"] and pair["both_max_steps"] and res["checks"]["ok"])
    R.atomic_json(X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json", pair); print("PAIR", json.dumps(pair)); return 0 if pair["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "pair")); ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_pair(a)


if __name__ == "__main__":
    sys.exit(main())
