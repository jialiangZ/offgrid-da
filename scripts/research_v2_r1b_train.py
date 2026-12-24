#!/usr/bin/env python3
"""Research V2 · R1b · B3 — formal paired training entry (plan §4): one mode / seed per process, in tmux, GPU 2/3 pinned.

    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_train.py run --mode META --seed 42
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_train.py run --mode REAL --seed 42
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_train.py run --mode META --seed 42 --resume    # exact resume from last.pt
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_train.py run --mode META --seed 42 --final-only  # end-of-run checks + result.json
    .venv/bin/python scripts/research_v2_r1b_train.py pair --seed 42                                                           # pairing evidence of a finished seed pair

Writes ``b3/<mode>_s<seed>/``.  Refuses to start unless B2 passed (state) or the seed pair is the authorised one, the budget admits
the projected worst case (from the B2 timing), the GPU is idle / allowed, and the real root is unblocked.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402


def run_dir(mode: str, seed: int) -> Path:
    d = X.RUN_DIR / "b3" / f"{mode}_s{seed}"; d.mkdir(parents=True, exist_ok=True); return d


def projected_hours(mode: str, seed: int) -> dict:
    b = json.loads((X.RUN_DIR / "b2" / f"budget_s{seed}.json").read_text()); arm = b["per_arm"][f"{mode}_s{seed}"]
    return {"train_gpu_h": arm["train_gpu_h"], "validation_gpu_h": arm["validation_gpu_h"], "total_gpu_h": arm["total_gpu_h"], "worst_case_gpu_h": round(arm["total_gpu_h"] * 1.25 + 0.5, 2)}


def cmd_run(a) -> int:
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    st = X.read_state(); state = st.get("state")
    seed_stage = {"B2_READY_FOR_TRAINING": 42, "B3_META+REAL_s42": 42, "B3_PAIR_s42_VERIFIED": 43, "B3_META+REAL_s43": 43}   # the s42 pair starts right after B2 passed
    if state not in seed_stage or seed_stage[state] != a.seed:
        if not (a.resume or a.final_only):
            raise SystemExit(f"gate order: {a.mode} s{a.seed} is not authorised in state {state!r} (s42 pair first, s43 pair after the s42 pair is verified)")
    if a.mode not in X.R1B["modes"] or a.seed not in X.R1B["seeds"]:
        raise SystemExit("mode must be META / REAL and seed 42 / 43")
    out = run_dir(a.mode, a.seed); res_p = out / "result.json"
    if res_p.exists() and not a.final_only:
        print("already finished:", res_p); return 0
    proj = projected_hours(a.mode, a.seed); R.pick_idle_gpu(2 if a.seed == 42 else 3)
    if not (a.resume or a.final_only):
        X.check_gpu_budget(proj["worst_case_gpu_h"] * 3600)
    io_rate = None if getattr(a, "no_pace", False) else X.BUDGET["hdd_io_MiB_s_per_parallel_process"]
    tr = TR.Trainer(a.mode, a.seed, out, workers=a.workers, io_rate_MiB_s=io_rate)
    if not (a.resume or a.final_only):
        if state == "B2_READY_FOR_TRAINING":
            X.set_state("B3_META+REAL_s42", first_arm=f"{a.mode}_s{a.seed}")
        X.ledger_add("note", stage=f"B3-start-{a.mode}-s{a.seed}", mode=a.mode, seed=a.seed, projected=proj, io_rate_MiB_s_per_process=io_rate, workers=a.workers,
                     cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"), init_sha256=tr.system.u_init_sha256, base_sha256=tr.system.base_info["sha256"], obs_stats_sha256=tr.obs_stats_sha256)
    t0 = time.time()
    seg = {"status": "FINAL_ONLY"} if a.final_only else tr.run(resume=(out / "last.pt") if a.resume else None)
    if seg["status"] in ("STOPPED", "STOP_AFTER_STEPS"):
        print(json.dumps(seg)); return 0
    checks = tr.final_checks(out / "per_cycle_val_selected.jsonl")
    hist = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines() if l.strip()]
    epochs = [json.loads(l) for l in (out / "epochs.jsonl").read_text().splitlines() if l.strip()] if (out / "epochs.jsonl").exists() else []
    result = {"mode": a.mode, "seed": a.seed, "experiment_id": X.EXP_ID, "finished": R.timestamp(), "git_head": R.git_head(), "status": seg["status"], "steps": seg.get("step"), "best_step": tr.best_step, "best_score": tr.best,
              "best_is_final": tr.best_step == X.R1B["max_updates"], "final_score": hist[-1]["score"] if hist else None, "gpu_hours_total": seg.get("gpu_hours_total"), "gpu_hours_segment": seg.get("gpu_hours_segment"),
              "train_seconds": seg.get("train_seconds"), "data_wait_seconds": seg.get("data_seconds"), "peak_MiB": seg.get("peak_MiB"), "parameters": tr.n_params, "signature": tr.sig, "device": tr.device_info,
              "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "torch_version": __import__("torch").__version__, "checks": checks,
              "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_nc", "score_bg", "t2m_rmse", "t2m_rmse_nc", "lr", "val_seconds", "n_empty_cycles")} for h in hist],
              "order_sha256_per_epoch": [{"epoch": e["epoch"], "order_sha256": e["order_sha256"], "offset_start": e["offset_start"]} for e in epochs],
              "best_pt_sha256": R.sha256_file(out / "best.pt") if (out / "best.pt").exists() else None, "last_pt_sha256": R.sha256_file(out / "last.pt") if (out / "last.pt").exists() else None,
              "u_init_sha256": tr.system.u_init_sha256, "base": {k: tr.system.base_info[k] for k in ("sha256", "base_state_sha256", "best_score_recorded")}, "obs_stats_sha256": tr.obs_stats_sha256,
              "wall_s_this_process": time.time() - t0, "resumed_from": getattr(tr, "resumed_from", None), "io_rate_MiB_s_per_process": io_rate, "workers": a.workers, "projected": proj}
    R.atomic_json(res_p, result)
    X.ledger_add("note", stage=f"B3-run-finished-{a.mode}-s{a.seed}", mode=a.mode, seed=a.seed, status=result["status"], steps=result["steps"], best_score=result["best_score"], gpu_hours_total=result["gpu_hours_total"])
    print("COMPLETE", json.dumps({k: result[k] for k in ("mode", "seed", "status", "steps", "best_step", "best_score", "final_score", "gpu_hours_total")}), flush=True)
    return 0 if checks["ok"] else 1


def cmd_pair(a) -> int:
    """Pairing evidence of a finished seed: bit-identical init SHA, identical per-epoch order SHAs, identical data / base / stats signatures;
    both runs MAX_STEPS with the planned 10 validations; NC per-cycle SSE identical between the two arms (same frozen A0)."""
    seed = a.seed; out = X.RUN_DIR / "b3"; rows = {}
    for mode in X.R1B["modes"]:
        p = out / f"{mode}_s{seed}" / "result.json"
        if not p.exists():
            raise SystemExit(f"{mode}_s{seed} has no result.json — run it first")
        rows[mode] = json.loads(p.read_text())
    m, r = rows["META"], rows["REAL"]
    orders_equal = m["order_sha256_per_epoch"] == r["order_sha256_per_epoch"] and len(m["order_sha256_per_epoch"]) == 10
    init_equal = m["u_init_sha256"] == r["u_init_sha256"]; base_equal = m["base"] == r["base"]; stats_equal = m["obs_stats_sha256"] == r["obs_stats_sha256"]
    data_equal = m["signature"]["train"] == r["signature"]["train"] and m["signature"]["val"] == r["signature"]["val"]
    code_equal = m["signature"]["research_code_sha256"]["sha256"] == r["signature"]["research_code_sha256"]["sha256"]
    steps_ok = m["steps"] == X.R1B["max_updates"] == r["steps"] and len(m["validation_history"]) == 11 == len(r["validation_history"]) and m["status"] == r["status"] == "MAX_STEPS"
    # NC per-cycle SSE identical across the two arms (the same frozen A0 forward on the same batches)
    def nc(p):
        return {json.loads(l)["sample_id"]: json.loads(l)["sse_nc"] for l in (out / p / "per_cycle_val_selected.jsonl").read_text().splitlines() if l.strip()}
    nm, nr = nc(f"META_s{seed}"), nc(f"REAL_s{seed}")
    import numpy as np
    nc_max = max(float(np.max(np.abs(np.asarray(nm[k]) - np.asarray(nr[k])) / np.maximum(np.abs(nr[k]), 1e-30))) for k in nr) if nm.keys() == nr.keys() else None
    nc_score = {mode: rows[mode]["checks"]["selected_score_nc"] for mode in rows}
    pair = {"seed": seed, "init_sha256_identical": init_equal, "order_sha256_per_epoch_identical": orders_equal, "base_identical": base_equal, "obs_stats_identical": stats_equal, "data_signatures_identical": data_equal,
            "code_identical": code_equal, "both_max_steps_with_10_validations": steps_ok, "nc_per_cycle_sse_max_rel_diff_between_arms": nc_max, "nc_scores": nc_score, "nc_scores_plan": X.A0_BEST[seed]["score_2021"],
            "nc_scores_match_plan": all(abs(v - X.A0_BEST[seed]["score_2021"]) < 1e-9 for v in nc_score.values()),
            "best": {mode: {"step": rows[mode]["best_step"], "score": rows[mode]["best_score"], "final": rows[mode]["final_score"], "gpu_hours": rows[mode]["gpu_hours_total"], "best_pt_sha256": rows[mode]["best_pt_sha256"]} for mode in rows},
            "n_validations": {mode: len(rows[mode]["validation_history"]) for mode in rows}, "at": R.timestamp()}
    pair["ok"] = bool(init_equal and orders_equal and base_equal and stats_equal and data_equal and code_equal and steps_ok and (nc_max is not None and nc_max < 1e-9) and pair["nc_scores_match_plan"]
                      and all(rows[mode]["checks"]["ok"] for mode in rows))
    R.atomic_json(out / f"pair_s{seed}.json", pair)
    if pair["ok"]:
        X.set_state(f"B3_PAIR_s{seed}_VERIFIED", pair_sha256=R.sha256_file(out / f"pair_s{seed}.json"))
        if seed == 42:
            X.set_state("B3_META+REAL_s43", pair_sha256=R.sha256_file(out / "pair_s42.json"))
    print("PAIR", json.dumps({k: pair[k] for k in ("seed", "ok", "init_sha256_identical", "order_sha256_per_epoch_identical", "nc_per_cycle_sse_max_rel_diff_between_arms", "best", "nc_scores")}))
    return 0 if pair["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("run", "pair")); ap.add_argument("--mode", default=None, choices=("META", "REAL")); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); ap.add_argument("--no-pace", action="store_true")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_pair(a)


if __name__ == "__main__":
    sys.exit(main())
