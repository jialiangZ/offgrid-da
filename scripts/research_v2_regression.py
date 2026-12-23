#!/usr/bin/env python3
"""Research V2 · offline regression (plan §5 R0.3): the full test suite with ``-m 'not slow and not requires_gcs'`` on one pinned GPU 2/3,
junit XML + a small JSON summary in the RESEARCH run dir (the D5 run root is not written).

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_regression.py --label pytest_r0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--label", default="pytest_research"); ap.add_argument("--mark", default="not slow and not requires_gcs"); ap.add_argument("--k", default=None); a = ap.parse_args()
    R.ensure_run_root(); dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuids = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    allowed = {"2", "3"} | {u.strip().lower().replace("gpu-", "") for i, u in (l.split(",") for l in uuids.splitlines() if "," in l) if i.strip() in ("2", "3")}
    if dev.lower().replace("gpu-", "") not in allowed:
        raise SystemExit(f"pin exactly one permitted GPU (CUDA_VISIBLE_DEVICES=2|3 or its UUID), got {dev!r}")
    logs = R.RUN_DIR / "logs"; logs.mkdir(parents=True, exist_ok=True); xml_p, log_p = logs / f"{a.label}.xml", logs / f"{a.label}.log"
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", "tests", "-q", "-m", a.mark, "-p", "no:cacheprovider", "--junitxml", str(xml_p), "-rA"] + (["-k", a.k] if a.k else [])
    head = R.git_head(); t0 = time.time()
    with log_p.open("w") as f:
        f.write(f"# {R.timestamp()} HEAD {head} CUDA_VISIBLE_DEVICES={dev} run {R.RUN_ID}\n# {' '.join(cmd)}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
    out = log_p.read_text(errors="replace"); g = lambda pat: int(re.search(pat, out).group(1)) if re.search(pat, out) else 0
    n_pass, n_fail, n_skip, n_des = g(r"(\d+) passed"), g(r"(\d+) failed"), g(r"(\d+) skipped"), g(r"(\d+) deselected")
    cases = list(ET.parse(xml_p).getroot().iter("testcase")) if xml_p.exists() else []
    per_module = Counter(tc.get("classname", "?") for tc in cases); skips = [(f"{tc.get('classname')}::{tc.get('name')}", (tc.find("skipped").get("message") or "")[:160]) for tc in cases if tc.find("skipped") is not None]
    fails = [f"{tc.get('classname')}::{tc.get('name')}" for tc in cases if tc.find("failure") is not None or tc.find("error") is not None]
    doc = {"generated": R.timestamp(), "git_head": head, "cmd": " ".join(cmd[1:]), "cuda_visible_devices": dev, "tests": n_pass + n_fail + n_skip, "passed": rc == 0 and n_fail == 0 and n_pass > 0,
           "n_passed": n_pass, "failed": n_fail, "n_skipped": n_skip, "deselected": n_des, "skipped_names": skips, "failed_names": fails, "per_module": dict(per_module),
           "research_v2_tests": sum(v for k, v in per_module.items() if "research_v2" in k), "d53b_tests": sum(v for k, v in per_module.items() if "d53b" in k), "plan_e_tests": sum(v for k, v in per_module.items() if "plan_e" in k),
           "wall_s": round(time.time() - t0, 1), "junit_xml": str(xml_p), "log": str(log_p), "note": "skipped items are NOT counted as passed; slow / requires_gcs deselected (not run)"}
    R.atomic_json(logs / f"{a.label}_summary.json", doc); R.ledger_add("inference", phase="R0", stage="R0.3-regression", gpu_seconds=doc["wall_s"], passed=doc["passed"], n_passed=n_pass, failed=n_fail, skipped=n_skip)
    print(json.dumps({k: doc[k] for k in ("tests", "n_passed", "failed", "n_skipped", "deselected", "research_v2_tests", "d53b_tests", "plan_e_tests", "wall_s", "passed")}, indent=1))
    if fails:
        print("FAILED:", fails[:20])
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
