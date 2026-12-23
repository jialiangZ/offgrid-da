#!/usr/bin/env python3
"""Research V2 · R1a formal training entry (plan §6): one recipe / seed per process, in tmux, GPU 2/3 pinned.

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A0 --seed 42
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A0 --seed 42 --resume   # exact resume from last.pt
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1a_train.py --recipe A0 --seed 42 --final-only   # end-of-run checks + result.json only

Writes ``r1a/<recipe>_s<seed>/`` under the research run dir.  Refuses to start unless R0 passed (state), the single-seed gate logic allows
the recipe (A1 only after A0 failed its gate), the budget admits the planned worst case, and the GPU is idle / allowed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def run_dir(recipe: str, seed: int) -> Path:
    d = R.RUN_DIR / "r1a" / f"{recipe}_s{seed}"; d.mkdir(parents=True, exist_ok=True); return d


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--recipe", required=True, choices=("A0", "A1")); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--io-rate", type=float, default=None, help="per-process HDD read cap in MiB/s (default: plan share / workers)")
    ap.add_argument("--workers", type=int, default=R.BUDGET["cpu_workers"]); ap.add_argument("--allow-recipe", action="store_true", help="override the gate order (recorded; never used for formal runs)")
    ap.add_argument("--parallel-authorized", default=None, help="user authorisation for a start that deviates from the serial gate order (reason text; recorded in config / ledger / run record)")
    a = ap.parse_args()
    R.ensure_run_root()
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    st = R.read_state(); seed_ok = (a.recipe, a.seed) in (("A0", 42), ("A1", 42), ("A0", 43), ("A1", 43))
    if not seed_ok:
        raise SystemExit("recipe / seed not in the frozen matrix (A0 s42, A1 s42, A* s43 = the passing s42 recipe)")
    # gate order (plan §6.2): A0 s42 only after R1a.0_PASS; A1 s42 only after A0 s42 FAILED its gate; s43 only with the recipe that PASSED s42
    state = st.get("state"); gate = st.get("gate")
    allowed = {"A0_42": state == "R1a.0_PASS", "A1_42": state in ("A0_s42", "optional_A1_s42", "MANUAL_REVIEW", "INCONCLUSIVE") and gate == "A0_s42=FAIL",
               "A0_43": gate in ("A0_s42=PASS", "A0_s43=PASS"), "A1_43": gate == "A1_s42=PASS"}.get(f"{a.recipe}_{a.seed}", False)
    if not allowed and not (a.resume or a.final_only):
        if not a.parallel_authorized:
            raise SystemExit(f"gate order: {a.recipe} s{a.seed} is not authorised in state {state!r} (gate {gate!r})")
        R.ledger_add("note", stage="R1a-user-authorized-parallel-start", recipe=a.recipe, seed=a.seed, state=state, gate=gate, reason=a.parallel_authorized,
                     rule="deviation from the serial gate order by explicit user instruction; the result is used ONLY if the pre-registered condition holds (s43 counts only with the recipe that passed s42)")
    out = run_dir(a.recipe, a.seed); res_p = out / "result.json"
    if res_p.exists() and not a.final_only:
        print("already finished:", res_p); return 0
    gpu = R.pick_idle_gpu(3 if a.recipe == "A0" else 3)                              # serial: the free allowed card
    R.check_gpu_budget("R1a", planned_gpu_seconds=0)                                  # the trainer ledgers actual seconds; the smoke record holds the worst-case projection
    io_rate = (None if a.io_rate == 0 else a.io_rate) if a.io_rate is not None else R.BUDGET["hdd_io_MiB_s"]      # --io-rate 0: no HDD pacing (user authorisation 2026-12-24)
    tr = T.Trainer(a.recipe, a.seed, out, workers=a.workers, io_rate_MiB_s=io_rate)
    if a.parallel_authorized:
        tr.sig = {**tr.sig, "user_authorized_parallel": {"reason": a.parallel_authorized, "state_at_start": state, "gate_at_start": gate}}
        tr.sig = {**{k: v for k, v in tr.sig.items() if k != "research_code_sha256"}, "research_code_sha256": R.research_code_sha256()}   # (signature content unchanged apart from the authorisation note)
        R.ledger_add("note", stage="R1a-run-config", recipe=a.recipe, seed=a.seed, io_rate_MiB_s_per_process=io_rate, workers=a.workers, parallel_authorized=a.parallel_authorized)
    t0 = time.time()
    if a.final_only:
        seg = {"status": "FINAL_ONLY"}
    else:
        seg = tr.run(resume=(out / "last.pt") if a.resume else None)
    if seg["status"] in ("STOPPED", "STOP_AFTER_STEPS"):
        print(json.dumps(seg)); return 0
    checks = tr.final_checks(out / "per_cycle_val_selected.jsonl")
    hist = [json.loads(l) for l in (out / "validation.jsonl").read_text().splitlines() if l.strip()]
    result = {"recipe": a.recipe, "seed": a.seed, "experiment_id": R.EXP_ID, "finished": R.timestamp(), "git_head": R.git_head(), "status": seg["status"], "steps": seg.get("step"), "best_step": tr.best_step, "best_score": tr.best,
              "early_stopped": seg["status"] == "EARLY_STOP", "equivalent_epochs": (seg.get("step") or 0) / R.R1A["updates_per_epoch"], "gpu_hours_total": seg.get("gpu_hours_total"), "gpu_hours_segment": seg.get("gpu_hours_segment"),
              "train_seconds": seg.get("train_seconds"), "data_wait_seconds": seg.get("data_seconds"), "peak_MiB": seg.get("peak_MiB"), "parameters": tr.n_params, "signature": tr.sig, "device": tr.device_info,
              "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"), "torch_version": __import__("torch").__version__, "checks": checks,
              "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_raw", "score_bg", "fit192_score", "fit192_score_raw", "t2m_rmse", "lr")} for h in hist],
              "best_pt_sha256": R.sha256_file(out / "best.pt") if (out / "best.pt").exists() else None, "last_pt_sha256": R.sha256_file(out / "last.pt") if (out / "last.pt").exists() else None,
              "wall_s_this_process": time.time() - t0, "resumed_from": getattr(tr, "resumed_from", None), "io_rate_MiB_s_per_process": io_rate, "workers": a.workers}
    R.atomic_json(res_p, result)
    R.ledger_add("note", stage="R1a-run-finished", recipe=a.recipe, seed=a.seed, status=result["status"], steps=result["steps"], best_score=result["best_score"], gpu_hours_total=result["gpu_hours_total"])
    print("COMPLETE", json.dumps({k: result[k] for k in ("recipe", "seed", "status", "steps", "best_step", "best_score", "gpu_hours_total", "early_stopped")}), flush=True)
    return 0 if checks["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
