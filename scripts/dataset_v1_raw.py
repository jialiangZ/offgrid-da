#!/usr/bin/env python
"""Dataset V1 raw layer: NNJA inventory (listing), full 2018–2022 download (ledgered, resumable), verification (plan §D0/D2).

  python scripts/dataset_v1_raw.py inventory          # S3 listing 2018–2022 (+ 2017-12 boundary, 2023 listing only) -> outputs/dataset_v1/raw/inventory.json
  python scripts/dataset_v1_raw.py download [--workers 16]   # parallel resumable download with per-object sha256 ledger
  python scripts/dataset_v1_raw.py verify             # re-hash every object against the ledger
  python scripts/dataset_v1_raw.py status             # progress of a running / finished download
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from offgrid_da.dataset_v1 import raw as R  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory")
    p = sub.add_parser("download"); p.add_argument("--workers", type=int, default=R.DOWNLOAD_WORKERS)
    sub.add_parser("verify")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    if a.cmd == "inventory":
        R.run_inventory()
    elif a.cmd == "download":
        s = R.run_download(workers=a.workers)
        if s["status"] != "complete":
            sys.exit(1)
    elif a.cmd == "verify":
        v = R.verify()
        if not v["ok"]:
            sys.exit(1)
    elif a.cmd == "status":
        idx = R.ledger_index()
        plan = R.download_plan()
        ok = [o for o in plan if o["key"] in idx and Path(o["path"]).exists() and Path(o["path"]).stat().st_size == o["bytes"]]
        print(f"{len(ok)}/{len(plan)} objects, {sum(o['bytes'] for o in ok) / 2**30:.2f} / {sum(o['bytes'] for o in plan) / 2**30:.2f} GiB")
        for p in (R.RAW_DIR / "progress.json", R.RAW_DIR / "ledger_summary.json"):
            if p.exists():
                print(p.name, json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k != "failures"}))


if __name__ == "__main__":
    main()
