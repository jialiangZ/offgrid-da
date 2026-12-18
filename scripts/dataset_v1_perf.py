#!/usr/bin/env python
"""Storage-layout performance harness (plan §P0.4 / §P4.3).  Must run as a script (DataLoader spawn workers re-import __main__).

  .venv/bin/python scripts/dataset_v1_perf.py hashes                         # fixed-sample content hashes → audit/fixed_sample_hashes.json
  .venv/bin/python scripts/dataset_v1_perf.py measure --name <layout> [--repeats 3] [--workers 1 4] [--limit N]
                                                                              # components + DataLoader → audit/storage_perf/<layout>.{json,csv}
Layouts are selected with environment variables before the call, e.g.
  OFFGRID_DA_DATASET_V1_ROOT=/home/user/hdd/jialiang/offgrid-da/data/dataset_v1 ... measure --name all_hdd
  OFFGRID_DA_METAR_VIEW_DIR=<nvme copy>/cycles/metar ... measure --name hdd_plus_metar_nvme
"""
import argparse
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from offgrid_da.dataset_v1 import perf as P  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hashes")
    p = sub.add_parser("measure"); p.add_argument("--name", required=True); p.add_argument("--repeats", type=int, default=3); p.add_argument("--workers", type=int, nargs="*", default=[1, 4]); p.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cyc = P.fixed_samples()
    if getattr(a, "limit", None):
        cyc = cyc[:a.limit]
    if a.cmd == "hashes":
        r = P.baseline_hashes(cyc); print(json.dumps({k: v for k, v in r.items() if k != "samples"}, indent=1))
    else:
        r = P.measure_layout(a.name, cyc, repeats=a.repeats, workers=tuple(a.workers)); print(json.dumps({k: v for k, v in r.items() if k not in ("components",)}, indent=1)[:3000])
