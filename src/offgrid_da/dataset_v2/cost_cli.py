"""CLI for D3 cost tables (wired into ``scripts/dataset_v2_cplus.py``)."""
from __future__ import annotations

import json

from . import cost as K
from .common import RUN_DIR, read_json

COST_DIR = RUN_DIR / "cost"


def add_parser(sub):
    p = sub.add_parser("cost"); p.set_defaults(fn=cmd_cost)


def cmd_cost(args):
    pilot_root = RUN_DIR / "pilot"
    summ = read_json(RUN_DIR / "audit/availability_summary.json")
    doc = K.build(pilot_root, summ, COST_DIR)
    import pandas as pd
    t = pd.read_csv(COST_DIR / "cost_by_batch.csv")
    print(t.to_string(index=False))
    print(json.dumps(doc["totals"], indent=1)); print(json.dumps(doc.get("stage_breakdown_seconds"), indent=1))
    return doc
