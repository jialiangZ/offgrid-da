#!/usr/bin/env python
"""Dataset V1 pipeline driver (plan §D0–D8).  Every step is idempotent / resumable and writes its own manifest; long steps must run
inside tmux (AGENTS.md).  Order:

  inventory → download → verify → decode (follows the download) → metar_view → static → views → availability → stats → audit →
  checks (legacy / order) → tests → freeze

  .venv/bin/python scripts/dataset_v1.py <step> [args]        # one step
  .venv/bin/python scripts/dataset_v1.py status               # what exists / what is complete

Steps that need the isolated BUFR environment are executed with venv-bufr automatically.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
PY = str(ROOT / ".venv/bin/python")
PY_BUFR = "/home/user/ssd/jialiang/offgrid-da/venv-bufr/bin/python"
ENV1 = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def status() -> dict:
    from offgrid_da.dataset_v1.common import OUT, RAW_DIR, CANON, CYCLES, STATIC, STATS, AUDIT, read_json
    from offgrid_da.dataset_v1.raw import INVENTORY
    out = {}
    if INVENTORY.exists():
        inv = read_json(INVENTORY); out["inventory"] = inv["totals"]
    for name, p in (("download", RAW_DIR / "ledger_summary.json"), ("verify", RAW_DIR / "verify.json"), ("canonical", CANON / "summary.json"), ("metar_view", CYCLES / "metar/manifest.json"),
                    ("aircraft_view", CYCLES / "aircraft/manifest.json"), ("drifter_view", CYCLES / "drifter/manifest.json"), ("static", STATIC / "manifest.json"), ("stats", STATS / "current.json"),
                    ("availability", AUDIT / "availability_summary.json"), ("validation", AUDIT / "validation_summary.json"), ("legacy_h6", AUDIT / "legacy_h6_check.json"), ("tests", AUDIT / "tests_summary.json"), ("freeze", OUT / "dataset_v1.json")):
        out[name] = "present" if p.exists() else "missing"
        if p.exists() and name in ("download", "canonical", "metar_view", "aircraft_view", "drifter_view", "validation", "tests", "freeze"):
            try:
                j = read_json(p); out[name] = {k: j.get(k) for k in ("status", "objects", "cycles", "cycles_ok", "status_counts", "passed", "failed", "version") if k in j}
            except Exception:  # noqa: BLE001
                pass
    return out


STEPS = {
    "inventory": [PY, "scripts/dataset_v1_raw.py", "inventory"],
    "download": [PY, "scripts/dataset_v1_raw.py", "download", "--workers", "16"],
    "verify": [PY, "scripts/dataset_v1_raw.py", "verify"],
    "decode": [PY_BUFR, "-m", "offgrid_da.dataset_v1.decode", "--follow", "--workers", "80"],
    "metar_view": [PY, "-m", "offgrid_da.dataset_v1.metar_view", "24"],
    "static": [PY, "-m", "offgrid_da.dataset_v1.static"],
    "views": [PY, "scripts/dataset_v1_views.py"],
    "availability": [PY, "-m", "offgrid_da.dataset_v1.availability"],
    "assets": [PY, "-m", "offgrid_da.dataset_v1.assets"],
    "stats": [PY, "-m", "offgrid_da.dataset_v1.stats", "24"],
    "audit": [PY, "-m", "offgrid_da.dataset_v1.audit", "24"],
    "checks": [PY, "scripts/dataset_v1_checks.py", "legacy", "--gpu", "2"],
    "order": [PY, "scripts/dataset_v1_checks.py", "order"],
    "tests": [PY, "scripts/dataset_v1_checks.py", "tests"],
    "freeze": [PY, "-m", "offgrid_da.dataset_v1.freeze"],
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "status":
        print(json.dumps(status(), indent=1)); sys.exit(0)
    step = sys.argv[1]
    if step not in STEPS:
        raise SystemExit(f"unknown step {step}; choose from {list(STEPS)}")
    env = {**os.environ, **ENV1, "PYTHONPATH": str(ROOT / "src")}
    cmd = STEPS[step] + sys.argv[2:]
    print("running:", " ".join(cmd), flush=True)
    sys.exit(subprocess.call(cmd, cwd=ROOT, env=env))
