#!/usr/bin/env python3
"""Plan E driver — Dataset V2 ten-year NC build (2008–2017) and sealed 2023 preparation (docs/DATASET_V2_PLAN_E.md @ b4eb73b, E-v1).

    python scripts/dataset_v2_plan_e.py d0                      # D4.1 pre-run: env, storage, GPU, protocol registration (run SHA)
    python scripts/dataset_v2_plan_e.py d41                     # D4.1 R4 (coverage classes) + R5 (V1 reconciliation) tables
    python scripts/dataset_v2_plan_e.py calibrate [--gpu 3]     # D4.1 R2: 32-cycle calibration → locked thresholds → validation (GPU)
    python scripts/dataset_v2_plan_e.py download-loop [--from 2008-01] [--to 2017-12] [--workers 2]     # D5.0/D5.1 downloader (tmux)
    python scripts/dataset_v2_plan_e.py process-loop [--from 2008-01] [--to 2017-12] [--gpu 3]           # D5.0/D5.1 processor (tmux, GPU)
    python scripts/dataset_v2_plan_e.py month --year Y --month M [--gpu 3]                                # one month, processor step
    python scripts/dataset_v2_plan_e.py status                  # month statuses, budget, ledger
    python scripts/dataset_v2_plan_e.py stats                   # D5.2: float64 chunked NC statistics + loss weights (nc_train only)
    python scripts/dataset_v2_plan_e.py freeze                  # D5.2: version manifest, NC_READY / NC_INCOMPLETE, reload test
    python scripts/dataset_v2_plan_e.py prep2023 --i-accept-prep-only   # D5.3: isolated preparation of 2023 (scoring sealed)
    python scripts/dataset_v2_plan_e.py seal2023               # D5.3: close the entry, negative tests
    python scripts/dataset_v2_plan_e.py export-tables          # small machine tables for Git

Long loops run inside tmux (AGENTS.md); every step is resumable and writes to <run>/ledger/events.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import months as M, calibrate as CAL, coverage as COV, era5 as E5  # noqa: E402


def _months(spec_from: str, spec_to: str) -> list[tuple[int, int]]:
    a = tuple(int(x) for x in spec_from.split("-")); b = tuple(int(x) for x in spec_to.split("-"))
    return [(y, m) for (y, m) in C.NC_MONTHS if (y, m) >= a and (y, m) <= b]


def cmd_d0(args):
    root = C.ensure_run_root(create=True)
    gpus = C.gpu_snapshot(); env = C.env_versions(); cal = C.active_calendar()
    head = C.git_head()
    snap = {"plan": {"version": C.PLAN_VERSION, "path": C.PLAN_PATH, "sha": C.PLAN_SHA, "file_sha256": C.sha256_file(ROOT / C.PLAN_PATH), "plan_commit_is_ancestor": subprocess.run(["git", "merge-base", "--is-ancestor", C.PLAN_SHA, "HEAD"], cwd=ROOT).returncode == 0},
            "run_id": C.RUN_ID, "git_head": head, "git_dirty": C.git_dirty(), "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip(),
            "active_calendar": {k: v for k, v in cal.items() if k != "cycles"}, "storage": root, "gpu": gpus, "gpu_allowed": [g for g in gpus if g["index"] in (2, 3)], "env": env, "budget": C.BUDGET,
            "chain": {"old_chain_sha256": C.sha256_file(C.OLD_CHAIN), "prepare_script_sha256": C.sha256_file(C.PREPARE_SCRIPT), "checkpoint_sha256": C.sha256_file(C.AIFS_CKPT), "constants_sha256": C.sha256_file(C.CONSTANTS)},
            "protocol": {"calibration": {"year": 2019, "months": CAL.CAL_MONTHS, "calibration_day": CAL.CAL_DAY, "validation_day": CAL.VAL_DAY, "phases": CAL.PHASES, "cycles": [c["sample_id"] for c in CAL.protocol_cycles()]},
                         "tolerance_algorithm": "per channel × statistic (bias, rmse, |Δ| P99, P99.9, max; cos-lat area weights; physical units): calibration new-new upper bound × 1.5; zero → strict equality; locked (sha) before validation; new-old listed separately",
                         "replay_sample": "15th of each month, phase rotating with the month index", "gpu_policy": "physical GPU 2 or 3 only, pinned by UUID, idle check before every launch",
                         "resource_caps": C.BUDGET, "recovery": "frames: prepare_aifs_inputs skips existing; backgrounds: run_aifs_background skips existing state_*.npz; every piece re-verified (sha + load) after any interruption; months isolated; nothing pruned before publish"},
            "tmux_sessions": C.tmux_sessions() if hasattr(C, "tmux_sessions") else [], "at": C.timestamp()}
    C.atomic_json(C.RUN_DIR / "d0_protocol_registration.json", snap)
    C.ledger_add("note", stage="D0-protocol-registration", git_head=head, run_id=C.RUN_ID, plan_sha=C.PLAN_SHA)
    C.storage_checkpoint(stage="D0")
    print(json.dumps({k: snap[k] for k in ("git_head", "branch", "plan", "storage", "gpu_allowed", "active_calendar")}, indent=1, default=C._json_default))
    return snap


def cmd_d41(args):
    C.ensure_run_root(create=False)
    man = C.CPLUS_RUN / "audit/split_manifest.csv"; v1 = ROOT / "outputs/dataset_v1/audit/availability.csv"
    d = COV.run_d41(C.RUN_DIR, man, v1); r5 = COV.run_r5(C.RUN_DIR)
    C.ledger_add("note", stage="D4.1-R4-R5", checks=d["checks"], anchor=d["anchor_2023_aircar"]["matches_plan_anchor"], r5=d and r5["finding"])
    print(json.dumps({"coverage": d["checks"], "anchor_2023": d["anchor_2023_aircar"], "r5": r5["finding"], "r5_erratum": r5["erratum"]}, indent=1, ensure_ascii=False))
    return d


def cmd_calibrate(args):
    C.ensure_run_root(create=False)
    res = CAL.calibrate(C.RUN_DIR, gpu_index=args.gpu, force=args.force)
    for line in CAL.summary_lines(res):
        print(line)
    if not res["verdict"]["pass"]:
        print("CALIBRATION VERDICT: FAIL — batch publication not allowed", file=sys.stderr); sys.exit(2)
    return res


def cmd_download_loop(args):
    C.ensure_run_root(create=False); months = _months(args.from_, args.to)
    stop = C.RUN_DIR / "STOP" if args.stop_file is None else Path(args.stop_file)
    out = M.downloader_loop(months, workers=args.workers, stop_file=stop)
    print(json.dumps(out, indent=1)); return out


def cmd_process_loop(args):
    C.ensure_run_root(create=False); months = _months(args.from_, args.to)
    if not (C.RUN_DIR / "calibration/thresholds.json").exists():
        raise SystemExit("locked thresholds missing — run `calibrate` first (D4.1 R2)")
    stop = C.RUN_DIR / "STOP" if args.stop_file is None else Path(args.stop_file)
    out = M.processor_loop(months, gpu_index=args.gpu, stop_file=stop)
    print(json.dumps(out, indent=1, default=C._json_default)); return out


def cmd_month(args):
    C.ensure_run_root(create=False)
    r = M.process(args.year, args.month, gpu_index=args.gpu); print(json.dumps(r, indent=1, default=C._json_default)); return r


def cmd_status(args):
    C.ensure_run_root(create=False)
    st = M.all_months_status(); b = C.budget_snapshot()
    counts = {k: sum(1 for v in st.values() if v == k) for k in ("published", "failed", "generating", "downloaded", "pending")}
    cal = C.read_json(C.RUN_DIR / "calibration/calibration.json") if (C.RUN_DIR / "calibration/calibration.json").exists() else None
    out = {"months": counts, "budget": b, "calibration": ({"verdict": cal["verdict"], "gpu_s": cal["gpu_seconds_this_calibration"]} if cal else None),
           "last_events": [{k: v for k, v in e.items() if k in ("at", "event", "stage", "month", "bytes", "wall_s", "gpu_seconds", "objects")} for e in C.ledger_events()[-8:]],
           "not_published": [k for k, v in st.items() if v != "published"][:10]}
    print(json.dumps(out, indent=1, default=C._json_default)); return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("d0").set_defaults(fn=cmd_d0); sub.add_parser("d41").set_defaults(fn=cmd_d41)
    p = sub.add_parser("calibrate"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.add_argument("--force", action="store_true"); p.set_defaults(fn=cmd_calibrate)
    for name in ("download-loop", "process-loop"):
        p = sub.add_parser(name); p.add_argument("--from", dest="from_", default="2008-01"); p.add_argument("--to", default="2017-12"); p.add_argument("--stop-file", default=None)
        p.add_argument("--workers", type=int, default=2); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_download_loop if name == "download-loop" else cmd_process_loop)
    p = sub.add_parser("month"); p.add_argument("--year", type=int, required=True); p.add_argument("--month", type=int, required=True); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_month)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    for mod_name in ("stats_freeze", "prep2023_cli"):
        try:
            mod = __import__(f"offgrid_da.dataset_v2.plan_e.{mod_name}", fromlist=[mod_name]); mod.add_parser(sub)
        except ImportError as e:
            print(f"[warn] {mod_name} not available yet: {e}", file=sys.stderr)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
