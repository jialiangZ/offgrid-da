#!/usr/bin/env python3
"""Research V2 · R1a.0 roll-up (plan §5): smoke, exact resume, resource bench (worst-case projection within §1), matched old-A reference
(anchor vs the historical scores) → ``R1a.0_PASS`` or ``BLOCKED_RESOURCE``.  No training is started here.

    .venv/bin/python scripts/research_v2_r1a0_rollup.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402


def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    R.ensure_run_root(); d = R.RUN_DIR / "r1a"
    smoke = j(d / "smoke_smoke/smoke.json"); resume = j(d / "smoke_resume/resume.json"); bench = j(d / "smoke_bench/resource_bench.json"); old = j(d / "smoke_oldref/old_a_reference.json")
    pre = R.read_state()
    out = {"at": R.timestamp(), "git_head": R.git_head(), "state_before": pre.get("state"),
           "r0_pass": pre.get("state") == "R0_PASS/READY_FOR_R1A", "smoke_ok": bool(smoke and smoke["ok"]), "resume_exact_ok": bool(resume and resume["ok"]),
           "bench": bench and {k: bench[k] for k in ("direct_loader", "full_validation_seconds", "train_step_data_wait_s_mean", "train_step_compute_s_mean", "train_step_wall_s_mean", "peak_MiB_train", "projection", "io_rate_MiB_s_per_process", "workers")},
           "old_a_reference": old and {"ok": old["ok"], "seeds": {s: {k: v[k] for k in ("J_new_contract", "B_new_contract", "anchor_old_contract_score", "historical_score", "anchor_rel_diff_pct", "anchor_ok", "sha256", "best_step", "cycles")} for s, v in old["seeds"].items()}},
           "gpu_hours_r1a_used": R.gpu_hours_used("R1a"), "gpu_hours_total_used": R.gpu_hours_used(), "budget": R.budget_snapshot("R1a")}
    out["resource_ok"] = bool(bench and bench["projection"]["within_budget"])
    out["ok"] = bool(out["r0_pass"] and out["smoke_ok"] and out["resume_exact_ok"] and out["resource_ok"] and out["old_a_reference"]["ok"])
    out["verdict"] = "R1a.0_PASS" if out["ok"] else ("BLOCKED_RESOURCE" if not out["resource_ok"] else "R1a.0_FAIL")
    R.atomic_json(d / "r1a0_summary.json", out)
    if out["ok"]:
        R.set_state("R1a.0_PASS", gpu_hours_r1a=out["gpu_hours_r1a_used"], worst_case_h=bench["projection"]["total_r1a_h"])
    else:
        R.set_state("BLOCKED" if out["verdict"] == "BLOCKED_RESOURCE" else "INCONCLUSIVE", reason=out["verdict"])
    print(json.dumps({k: out[k] for k in ("verdict", "ok", "smoke_ok", "resume_exact_ok", "resource_ok", "gpu_hours_r1a_used", "state_before")}, indent=1))
    print(json.dumps(out["bench"]["projection"], indent=1)); print(json.dumps(out["old_a_reference"], indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
