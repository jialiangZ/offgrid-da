"""CLI for D4 readiness, batch list and run manifest (wired into ``scripts/dataset_v2_cplus.py``)."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from . import readiness as R
from .common import RUN_DIR, ROOT, read_json, atomic_json, timestamp, git_head, sha256_file, BUDGET

OUT = RUN_DIR / "d4"


def add_parser(sub):
    p = sub.add_parser("readiness"); p.add_argument("--tests-json", default=None); p.set_defaults(fn=cmd_readiness)
    p = sub.add_parser("run-tests"); p.add_argument("--mark", default=None, help="pytest -m expression (default: not slow and not requires_gcs)"); p.set_defaults(fn=cmd_tests)
    p = sub.add_parser("run-manifest"); p.set_defaults(fn=cmd_manifest)


def _tests_summary(path: Path | None) -> dict | None:
    if path and Path(path).exists():
        return read_json(path)
    p = OUT / "tests_summary.json"
    return read_json(p) if p.exists() else None


def cmd_readiness(args):
    OUT.mkdir(parents=True, exist_ok=True)
    audit = read_json(RUN_DIR / "audit/availability_summary.json")
    pilot = read_json(RUN_DIR / "pilot/pilot_summary.json") if (RUN_DIR / "pilot/pilot_summary.json").exists() else None
    cost = read_json(RUN_DIR / "cost/cost.json") if (RUN_DIR / "cost/cost.json").exists() else None
    env = read_json(RUN_DIR / "d0_environment.json") if (RUN_DIR / "d0_environment.json").exists() else None
    lin = read_json(RUN_DIR / "audit/lineage.json") if (RUN_DIR / "audit/lineage.json").exists() else None
    tests = _tests_summary(args.tests_json and Path(args.tests_json))
    rd = R.evaluate(audit, pilot, cost, tests, env, lin)
    batches = R.batch_list(rd, cost)
    out = R.write(rd, batches, OUT)
    print(json.dumps({"overall": rd["overall"], **{k: {"blockers": v["blockers"], "conditions": v["conditions"]} for k, v in rd["batches"].items()}}, indent=1, ensure_ascii=False))
    return rd


def cmd_tests(args):
    """Run the new tests plus the offline regression with a JUnit XML → tests_summary.json (passed/failed/skipped, durations)."""
    OUT.mkdir(parents=True, exist_ok=True); xml = OUT / "pytest_full.xml"; log = OUT / "pytest_full.log"
    mark = args.mark or "not slow and not requires_gcs"
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", "tests", "-q", "-m", mark, f"--junitxml={xml}", "-p", "no:cacheprovider"]
    t0 = time.time()
    with log.open("w") as f:
        f.write(f"### {timestamp()} cmd={' '.join(cmd)}\n"); f.flush()
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    import xml.etree.ElementTree as ET
    root = ET.parse(xml).getroot(); suites = root.findall("testsuite") if root.tag == "testsuites" else [root]
    tot = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    new = [tc for tc in root.iter("testcase") if tc.get("classname", "").endswith("test_dataset_v2_cplus")]
    new_fail = [tc.get("name") for tc in new if tc.find("failure") is not None or tc.find("error") is not None]
    summ = {"generated": timestamp(), "git_head": git_head(), "cmd": cmd, "mark": mark, "exit_code": p.returncode, "wall_s": round(time.time() - t0, 1),
            "tests": tot["tests"], "passed": tot["tests"] - tot["failures"] - tot["errors"] - tot["skipped"], "failed": tot["failures"] + tot["errors"], "skipped": tot["skipped"],
            "skipped_names": [tc.get("name") for tc in root.iter("testcase") if tc.find("skipped") is not None][:60],
            "new_module": {"tests": len(new), "failed": new_fail}, "log": str(log), "xml": str(xml)}
    atomic_json(OUT / "tests_summary.json", summ); print(json.dumps(summ, indent=1)); return summ


def cmd_manifest(args):
    """Collect ledger, stage logs, budget, tests, SHAs → run_manifest.json (commands, exit codes, failures/retries, recovery)."""
    OUT.mkdir(parents=True, exist_ok=True)
    led = [json.loads(l) for l in (RUN_DIR / "ledger.jsonl").read_text().splitlines()] if (RUN_DIR / "ledger.jsonl").exists() else []
    pled = [json.loads(l) for l in (RUN_DIR / "pilot/pilot_ledger.jsonl").read_text().splitlines()] if (RUN_DIR / "pilot/pilot_ledger.jsonl").exists() else []
    logs = {}
    log_files = sorted((RUN_DIR / "logs").glob("*.log")) if (RUN_DIR / "logs").exists() else []
    log_files += sorted((RUN_DIR / "pilot/logs").glob("*.log")) if (RUN_DIR / "pilot/logs").exists() else []
    for p in log_files:
        txt = p.read_text(errors="replace"); cmds = re.findall(r"### (\S+) (.*)", txt); exits = re.findall(r"^EXIT=(\d+)", txt, re.M)
        logs[str(p.relative_to(RUN_DIR))] = {"bytes": p.stat().st_size, "commands": [{"at": a, "cmd": c[:300]} for a, c in cmds], "exit_codes": exits, "sha256": sha256_file(p)}
    chain_logs = {str(p.relative_to(RUN_DIR)): {"exit_codes": re.findall(r"Exit status: (\d+)", p.read_text(errors="replace")), "sha256": sha256_file(p)} for p in (RUN_DIR / "pilot/logs").glob("chain_*.log")} if (RUN_DIR / "pilot/logs").exists() else {}
    for k, v in chain_logs.items():
        logs.setdefault(k, v); logs[k]["exit_codes"] = v["exit_codes"]
    arte = {}
    for p in sorted(RUN_DIR.rglob("*")):
        if p.is_file() and not p.is_symlink() and p.suffix in (".json", ".csv", ".sha256", ".jsonl") and "download" not in p.parts and p.stat().st_size < 200 * 2 ** 20:
            arte[str(p.relative_to(RUN_DIR))] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    pilot_budget = read_json(RUN_DIR / "pilot/pilot_summary.json")["budget"] if (RUN_DIR / "pilot/pilot_summary.json").exists() else None
    tests = _tests_summary(None); env = read_json(RUN_DIR / "d0_environment.json") if (RUN_DIR / "d0_environment.json").exists() else {}
    failures = [e for e in led + pled if e.get("status") not in ("ok",)]
    man = {"experiment": "dataset_v2_cplus", "run_id": RUN_DIR.name, "generated": timestamp(), "git_head_at_manifest": git_head(), "git_head_at_d0": env.get("git_head"), "plan": env.get("plan"),
           "run_dir": str(RUN_DIR), "storage": env.get("storage", {}).get("device"), "budget_caps": BUDGET, "budget_consumed": {"pilot": pilot_budget, "audit_metadata_traffic_total_of_probing_runs": {"bytes": sum(e.get("traffic", {}).get("bytes", 0) for e in led if e.get("stage") == "audit"), "MiB": round(sum(e.get("traffic", {}).get("bytes", 0) for e in led if e.get("stage") == "audit") / 2 ** 20, 2),
                                                        "probing_runs": sum(1 for e in led if e.get("stage") == "audit" and e.get("traffic", {}).get("requests", 0) > 0), "reused_runs_zero_traffic": sum(1 for e in led if e.get("stage") == "audit" and e.get("traffic", {}).get("requests", 0) == 0)},
                                    "gpu_seconds_total_including_probes": round(sum(float(e.get("gpu_seconds", 0) or 0) for e in pled) + sum(float(e.get("gpu_seconds", 0) or 0) for e in led), 1)},
           "ledger": led, "pilot_ledger": pled, "failures_or_retries": failures, "logs": logs, "artefacts": arte, "tests": tests,
           "recovery": {"audit": "idempotent: re-run `audit` (reuses audit/remote_evidence.json → zero traffic)", "pilot_stage": "idempotent: symlinks recreated, existing outputs kept", "pilot_download": "prepare_aifs_inputs.py skips existing shards (resume)", "pilot_chain": "run_aifs_background.py skips existing state_*.npz (resume); GPU step must be re-launched in tmux with CUDA_VISIBLE_DEVICES=<uuid>",
                        "tests": "re-run `run-tests`", "readiness": "re-run `readiness`"}, "tmux_sessions_at_manifest": __import__("offencode_sessions", fromlist=["x"]).sessions() if False else None}
    try:
        man["tmux_sessions_at_manifest"] = [l.split(":")[0] for l in subprocess.run(["tmux", "ls"], capture_output=True, text=True).stdout.splitlines() if ":" in l]
    except Exception:  # noqa: BLE001
        man["tmux_sessions_at_manifest"] = []
    atomic_json(OUT / "run_manifest.json", man)
    print(json.dumps({k: man[k] for k in ("git_head_at_d0", "git_head_at_manifest", "budget_consumed", "failures_or_retries", "tmux_sessions_at_manifest")}, indent=1, default=str)[:3000])
    return man
