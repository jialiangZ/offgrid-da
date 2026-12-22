"""Offline regression for Plan E (D4.2 re-issue prerequisite): full CPU test suite with one GPU pinned, junit XML + a small JSON summary that
``dataset_v2_plan_e.py issue-ready --regression <json>`` binds into the release record.

    CUDA_VISIBLE_DEVICES=2 OFFGRID_DA_PLAN_E_RUN_ID=<run> .venv/bin/python scripts/dataset_v2_plan_e_regression.py --run-id <run> --note "..." [--tmux-session plan_e_regrNN]

Run it inside tmux (AGENTS.md: anything longer than a few minutes).  ``passed`` is True only when failed == 0.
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


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--run-id", required=True); ap.add_argument("--note", default=""); ap.add_argument("--tmux-session", default="")
    ap.add_argument("--mark", default="not slow and not requires_gcs"); ap.add_argument("--label", default="pytest_full")
    ap.add_argument("--summarize-only", action="store_true", help="do not run pytest; summarise the existing <label>.log/.xml of a finished run (same fields, cmd says so)"); a = ap.parse_args()
    os.environ["OFFGRID_DA_PLAN_E_RUN_ID"] = a.run_id
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuids = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout
    allowed = {"2", "3"} | {u.strip() for i, u in (l.split(",") for l in uuids.splitlines() if "," in l) if i.strip() in ("2", "3")}
    assert dev in allowed, f"pin exactly one permitted GPU (CUDA_VISIBLE_DEVICES=2|3 or the UUID of GPU 2/3), got {dev!r}"
    from offgrid_da.dataset_v2.plan_e import common as C
    assert C.RUN_ID == a.run_id, (C.RUN_ID, a.run_id)
    logs = C.RUN_DIR / "logs"; logs.mkdir(parents=True, exist_ok=True)
    xml_p, log_p = logs / f"{a.label}.xml", logs / f"{a.label}.log"
    py = str(C.REPO_PY)
    cmd = [py, "-m", "pytest", "tests", "-q", "-m", a.mark, "-p", "no:cacheprovider", "--junitxml", str(xml_p), "-rA"]
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
    t0 = time.time()
    if a.summarize_only:
        out = log_p.read_text(errors="replace"); hm = re.search(r"HEAD ([0-9a-f]{40})", out); head = hm.group(1) if hm else head
        wm = re.search(r"in ([0-9.]+)s", out); wall = float(wm.group(1)) if wm else 0.0
        rc = int(re.search(r"^(\d+) failed", out, re.M) is not None)
    else:
        with log_p.open("w") as f:
            f.write(f"# {C.timestamp()} HEAD {head} CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} run {a.run_id}\n# {' '.join(cmd)}\n"); f.flush()
            rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
        wall = round(time.time() - t0, 1)
        out = log_p.read_text(errors="replace")
    m = re.search(r"(\d+) passed", out); n_pass = int(m.group(1)) if m else 0
    m = re.search(r"(\d+) failed", out); n_fail = int(m.group(1)) if m else 0
    m = re.search(r"(\d+) skipped", out); n_skip = int(m.group(1)) if m else 0
    m = re.search(r"(\d+) deselected", out); n_desel = int(m.group(1)) if m else 0
    skip_names, skip_reasons, per_module = [], [], Counter()
    if xml_p.exists():
        for tc in ET.parse(xml_p).getroot().iter("testcase"):
            per_module[tc.get("classname", "?")] += 1
            sk = tc.find("skipped")
            if sk is not None:
                skip_names.append(f"{tc.get('classname')}::{tc.get('name')}"); skip_reasons.append((sk.get("message") or "")[:160])
    passed = rc == 0 and n_fail == 0 and n_pass > 0
    doc = {"generated": C.timestamp(), "cmd": f"{Path(py).name} -m pytest tests -q -m '{a.mark}' -p no:cacheprovider (CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} OFFGRID_DA_PLAN_E_RUN_ID={a.run_id}, tmux {a.tmux_session or 'n/a'}; {a.note}{' — summary produced with --summarize-only from the finished run log/junit' if a.summarize_only else ''})",
           "git_head": head, "tests": n_pass + n_fail + n_skip, "passed": passed, "n_passed": n_pass, "failed": n_fail, "n_skipped": n_skip, "skipped_names": skip_names, "skip_reasons": skip_reasons,
           "deselected": n_desel, "mark": a.mark, "new_modules": {k: v for k, v in per_module.items() if "plan_e" in k}, "wall_s": wall, "junit_xml": str(xml_p) + " (HDD run dir)", "pytest_rc": rc, "log": str(log_p)}
    out_p = logs / f"{a.label}_summary.json"; C.atomic_json(out_p, doc)
    print(json.dumps({k: v for k, v in doc.items() if k not in ("skipped_names", "skip_reasons", "new_modules")}, indent=1)); print("SUMMARY_JSON", out_p)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
