#!/usr/bin/env python3
"""Research V2 · R0.2 driver: native write-back smoke on the eight fixed 2020 cycles (plan §4).  Run in tmux with ONE allowed GPU pinned.

    tmux new-session -d -s r2_r02_wb 'cd <repo> && CUDA_VISIBLE_DEVICES=3 set -o pipefail && .venv/bin/python scripts/research_v2_r0_writeback.py 2>&1 | tee -a <run>/logs/r0_writeback.log'

The driver (project venv) prepares and analyses; the AIFS-venv worker (``research_v2_r0_writeback_aifs.py``) runs in a subprocess pinned to
the SAME physical GPU (UUID) — explicit index / UUID verification happens in the worker (device_guard) and the driver records both.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import writeback as WB  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu", type=int, default=3, help="physical GPU index (2 or 3); must equal CUDA_VISIBLE_DEVICES if set"); a = ap.parse_args()
    R.ensure_run_root()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() not in (str(a.gpu),) and not cvd.strip().lower().startswith("gpu-"):
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={cvd!r} differs from --gpu {a.gpu}")
    if a.gpu not in R.BUDGET["gpu_indices_allowed"]:
        raise SystemExit("GPU 0 / 1 are reserved for other users")
    st = R.read_state()
    if R.blocked():
        raise SystemExit(f"BLOCKED: {R.blocked()}")
    # gate order: R0.1 must have passed (reconciliation ok) before the R0.2 numeric run
    recon_p = R.RUN_DIR / "r0/reconciliation_96.json"
    if not recon_p.exists() or not json.loads(recon_p.read_text()).get("all_ok"):
        raise SystemExit("R0.1 reconciliation has not passed — R0.2 is not authorised yet")
    summary = WB.main_gpu(a.gpu)
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
