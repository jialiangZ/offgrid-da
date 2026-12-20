#!/usr/bin/env python3
"""dataset_v2_cplus — D0–D4 driver (plan docs/DATASET_V2_CPLUS_PLAN.md @ ffb17d8).

    python scripts/dataset_v2_cplus.py d0          # environment / storage / GPU snapshot, run root on the HDD, budget ledger
    python scripts/dataset_v2_cplus.py split       # D1: build + sign the 26,300-cycle C+ calendar
    python scripts/dataset_v2_cplus.py audit       # D2: availability (metadata only), missing, lineage → split_manifest
    python scripts/dataset_v2_cplus.py pilot ...   # D3: replay / old-year pilots (stages; GPU step runs in the AIFS venv)
    python scripts/dataset_v2_cplus.py cost        # D3: measured vs extrapolated cost tables
    python scripts/dataset_v2_cplus.py readiness   # D4: READY_FOR_PREP / CONDITIONAL / BLOCKED per batch
    python scripts/dataset_v2_cplus.py run-manifest# D4: commands, exit codes, budget, failures/retries, recovery

Every stage is idempotent and appends to ``<run>/ledger.jsonl``; long stages are meant to run inside tmux (see run-manifest).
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

from offgrid_da.dataset_v2 import common as C  # noqa: E402
from offgrid_da.dataset_v2 import split as S, manifest as M, audit as AU, lineage as L  # noqa: E402


def _ledger(stage: str, status: str, **kw):
    C.RUN_DIR.mkdir(parents=True, exist_ok=True)
    entry = {"at": C.timestamp(), "stage": stage, "status": status, "git_head": C.git_head(), "git_dirty": C.git_dirty(), "pid": os.getpid(), **kw}
    with (C.RUN_DIR / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(entry, default=C._json_default, ensure_ascii=False) + "\n")
    return entry


def _run(cmd: list[str], log: Path, cwd: Path | None = None, env: dict | None = None, timeout: int | None = None) -> dict:
    """Run a command, tee stdout+stderr to ``log``; return exit code, wall time and the last lines."""
    log.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
    e = dict(os.environ); e.update(env or {})
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} cwd={cwd or ROOT} cmd={' '.join(cmd)}\n"); f.flush()
        p = subprocess.run(cmd, cwd=str(cwd or ROOT), stdout=f, stderr=subprocess.STDOUT, env=e, timeout=timeout)
    tail = log.read_text(errors="replace").splitlines()[-40:]
    return {"cmd": cmd, "cwd": str(cwd or ROOT), "exit_code": p.returncode, "wall_s": round(time.time() - t0, 1), "log": str(log), "tail": tail}


# ---------------------------------------------------------------------------------------------- D0
def d0(args):
    root = C.ensure_run_root(create=True)
    gpus = C.gpu_snapshot(); env = C.env_snapshot()
    plan_sha = C.sha256_file(ROOT / C.PLAN_PATH) if (ROOT / C.PLAN_PATH).exists() else None
    head = C.git_head()
    try:
        plan_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", C.PLAN_PATH], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        plan_commit = None
    snap = {"experiment": C.EXP_ID, "run_id": C.RUN_ID, "generated": C.timestamp(), "git_head": head, "git_dirty": C.git_dirty(), "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip(),
            "plan": {"path": C.PLAN_PATH, "file_sha256": plan_sha, "last_commit": plan_commit, "expected_plan_sha": C.PLAN_SHA, "plan_commit_is_ancestor_of_HEAD": subprocess.run(["git", "merge-base", "--is-ancestor", C.PLAN_SHA, "HEAD"], cwd=ROOT).returncode == 0},
            "storage": root, "gpu": gpus, "gpu_allowed": [g for g in gpus if g["index"] in (2, 3)], "env": env, "tmux_sessions": C.tmux_sessions(), "budget": C.BUDGET,
            "read_only_inputs": {"aifs_data": str(C.AIFS_DIR), "aifs_inputs": str(C.AIFS_INPUTS), "era5_1p5": str(C.ERA5_1P5_DIR), "dataset_v1": str(ROOT / "outputs/dataset_v1")},
            "host": {"hostname": os.uname().nodename, "cpus": os.cpu_count(), "mem_GiB": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)}}
    C.atomic_json(C.RUN_DIR / "d0_environment.json", snap)
    _ledger("d0", "ok", plan_commit=plan_commit, git_head=head, storage=root["resolved"])
    print(json.dumps({k: snap[k] for k in ("git_head", "branch", "plan", "storage", "tmux_sessions")}, indent=1, default=C._json_default))
    print("GPU allowed:", [(g["index"], g["uuid"]) for g in snap["gpu_allowed"]])
    return snap


# ---------------------------------------------------------------------------------------------- D1
def cmd_split(args):
    out = C.RUN_DIR; out.mkdir(parents=True, exist_ok=True)
    path = out / "split_calendar.json"
    info = M.write_calendar(path)
    doc = M.load_document(path, "split_calendar")                      # re-load + verify signature
    sm = M.SplitManifest(doc, path)
    df = M.calendar_rows(doc); df.to_csv(out / "split_calendar.csv", index=False)
    # forecast grouping / denominators (00/12 UTC inits per year, +240 h): cross-partition leads and reference-year needs
    fd = {}
    for y in S.YEARS:
        inits = [t for t in S.cycles_of_year(y) if t.hour in (0, 12)]
        fd[str(y)] = S.forecast_denominator(inits, 240)
    C.atomic_json(out / "forecast_batch_denominators.json", {"generated": C.timestamp(), "git_head": C.git_head(), "rule": "grouped by initial year; labels must stay in the partition; dropped leads reported per year", "per_year": fd,
                                                             "reference_years_needed_total": sorted({ry for v in fd.values() for py in v["per_init_year"].values() for ry in py["reference_years_needed"]})})
    _ledger("split", "ok", signature=doc["signature"], n=doc["n_cycles"])
    print(json.dumps({"signature": doc["signature"], "n": doc["n_cycles"], "verification": doc["verification"]["role_counts"], "counts": sm.counts()}, indent=1))
    return doc


# ---------------------------------------------------------------------------------------------- D2
def cmd_audit(args):
    out = C.RUN_DIR / "audit"; out.mkdir(parents=True, exist_ok=True)
    cal = C.RUN_DIR / "split_calendar.json"
    if not cal.exists():
        cmd_split(args)
    t0 = time.time()
    res = AU.run_audit(cal, out, probe_remote=not args.no_remote, metar_head_threads=args.threads, remote_evidence=(Path(args.remote_evidence) if args.remote_evidence else (out / "remote_evidence.json")))
    _ledger("audit", "ok", wall_s=round(time.time() - t0, 1), traffic=res["summary"]["traffic_metadata"])
    lin = L.build(remote=res["summary"]["remote"], checkpoint_sha=res["summary"]["local"]["aifs_checkpoint_sha256"])
    lw = L.write(lin, out / "lineage.json")
    _ledger("lineage", "ok", **lw)
    by = res["by_year"]
    print(by[["year", "role", "theoretical", "aifs_input_t-6h_readable_local", "aifs_input_t-6h_registered", "aifs_background_readable_local", "era5_1p5_readable_local", "era5_1p5_registered", "metar_readable_local", "metar_registered", "aircar_readable_local", "aircar_registered", "sfcshp_readable_local", "sfcshp_registered", "pairable"]].to_string(index=False))
    print(json.dumps({"traffic": res["summary"]["traffic_metadata"], "remote_wb2_metar": {k: v for k, v in res["summary"]["remote"]["wb2_metar"].items()}, "remote_nnja": res["summary"]["remote"]["nnja"]}, indent=1, default=C._json_default))
    return res


# ---------------------------------------------------------------------------------------------- D4: small machine tables for Git
def cmd_tables(args):
    """Copy the small, self-contained machine tables into docs/experiment_logs/dataset_v2_cplus_tables/ (Git); big files stay on the HDD."""
    import shutil
    import pandas as pd
    dst = ROOT / "docs/experiment_logs/dataset_v2_cplus_tables"; dst.mkdir(parents=True, exist_ok=True)
    R = C.RUN_DIR
    small = {"d0_environment.json": R / "d0_environment.json", "forecast_batch_denominators.json": R / "forecast_batch_denominators.json",
             "availability_by_year.csv": R / "audit/availability_by_year.csv", "availability_month_phase.csv": R / "audit/availability.csv", "lineage.json": R / "audit/lineage.json", "lineage.csv": R / "audit/lineage.csv",
             "availability_summary.json": R / "audit/availability_summary.json", "pilot_summary.json": R / "pilot/pilot_summary.json", "determinism.json": R / "pilot/determinism.json", "stage_profile.json": R / "pilot/stage_profile.json",
             "cost_by_batch.csv": R / "cost/cost_by_batch.csv", "cost.json": R / "cost/cost.json", "readiness.json": R / "d4/readiness.json", "batches.json": R / "d4/batches.json", "tests_summary.json": R / "d4/tests_summary.json",
             "run_manifest.json": R / "d4/run_manifest.json", "acceptance_checks.json": R / "d4/acceptance_checks.json", "pilot_ledger.jsonl": R / "pilot/pilot_ledger.jsonl"}
    copied = {}
    for name, src in small.items():
        if src.exists() and src.stat().st_size < 20 * 2 ** 20:
            shutil.copyfile(src, dst / name); copied[name] = src.stat().st_size
    # reduced views of the big artefacts (the full files stay in the run dir; sha recorded in run_manifest)
    man = C.read_json(R / "audit/split_manifest.json")
    C.atomic_json(dst / "split_manifest_summary.json", {k: v for k, v in man.items() if k != "cycles"})
    C.atomic_json(dst / "split_calendar_summary.json", {k: v for k, v in C.read_json(R / "split_calendar.json").items() if k != "cycles"})
    ev = C.read_json(R / "audit/remote_evidence.json") if (R / "audit/remote_evidence.json").exists() else {}
    C.atomic_json(dst / "remote_evidence_summary.json", {**{k: v for k, v in ev.items() if k not in ("arco_time_set_6h", "wb2_era5_time_sets", "nnja_objects", "metar_2023_ok_hours", "metar_2024_2025_ok_hours")},
                                                             "n_arco_time_6h": len(ev.get("arco_time_set_6h", [])), "n_wb2_era5_times": {k: len(v) for k, v in ev.get("wb2_era5_time_sets", {}).items()},
                                                             "n_nnja_objects": {s_: {y: len(d) for y, d in yy.items()} for s_, yy in ev.get("nnja_objects", {}).items()}, "n_metar_2023_ok_hours": len(ev.get("metar_2023_ok_hours", []))})
    for n in ("replay_2019", "y2008", "y2012", "y2017"):
        cp = R / f"pilot/{n}/comparison.json"
        if cp.exists():
            d = C.read_json(cp)
            if "cycles" in d:
                for c in d["cycles"]:
                    c.pop("per_channel", None)
            C.atomic_json(dst / f"pilot_{n}_comparison.json", d)
    tbl = pd.DataFrame([{"file": k, "bytes": v} for k, v in sorted(copied.items())]); tbl.to_csv(dst / "_index.csv", index=False)
    _ledger("tables", "ok", n=len(copied) + 7, dst=str(dst))
    print(json.dumps({"dst": str(dst), "copied": copied}, indent=1)); return dst


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("d0").set_defaults(fn=d0)
    sub.add_parser("split").set_defaults(fn=cmd_split)
    a = sub.add_parser("audit"); a.add_argument("--no-remote", action="store_true"); a.add_argument("--threads", type=int, default=12); a.add_argument("--remote-evidence", default=None, help="reuse a cached remote_evidence.json (no probes, no traffic)"); a.set_defaults(fn=cmd_audit)
    sub.add_parser("export-tables").set_defaults(fn=cmd_tables)
    for mod_name in ("pilot_cli", "cost_cli", "readiness_cli"):
        try:
            mod = __import__(f"offgrid_da.dataset_v2.{mod_name}", fromlist=[mod_name]); mod.add_parser(sub)
        except ImportError as e:  # keep D0–D2 usable while later stages are still being written
            print(f"[warn] {mod_name} not available: {e}", file=sys.stderr)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
