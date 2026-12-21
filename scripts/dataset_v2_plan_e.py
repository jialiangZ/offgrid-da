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
                         "resource_caps": C.BUDGET, "recovery": "frames: prepare_aifs_inputs skips existing; backgrounds: run_aifs_background skips existing state_*.npz; every piece re-verified (sha + load) after any interruption; months isolated; nothing pruned before publish",
                         "e_v2": {"plan": f"{C.E2_PLAN_PATH} @ {C.E2_PLAN_SHA}",
                                  "calibration": "2019 months 1/4/7/10 days 5+20, 4 phases, 32 cycles, 96 new-new comparisons (E-v1 A0/A1/B0 forwards reused read-only); T[c,m] = 2 x linear quantile(0.999) of |bias|/rmse/P99/P99.9/max; zero -> strict zero",
                                  "validation": "2020 months 1/4/7/10 days 5+20, 4 phases, 32 new cycles; A twice + restarted B once; 3 new-new + 3 new-old per cycle; main = |bias|, rmse, P99, P99.9 (one re-check per cycle); abs_max alarm only; new-old bias direction >= 30/32 -> drift review",
                                  "release": "CALIBRATING -> LOCKED -> VALIDATED -> READY_FOR_D5; signature binds plan SHA, pipeline code, inputs manifest, thresholds, device env, validation / recompute / fault-injection / regression SHAs; no authority string, threshold file or old acceptance opens D5",
                                  "d5": "serial: D5.0 (2008-01 only) -> D5.1 (download <= 1 month ahead, monthly) -> freeze (set-exact 120 manifests) -> prep2023 -> seal2023; supervisor = systemd user unit Restart=on-failure StartLimitBurst=3, single-instance lock, STOP-aware, BLOCKED never revived",
                                  "budget": "E-v1 totals carried over (GPU 0.197 h); D4.2 extra GPU cap 1 h within the 36 h total; external 4 TiB incl. retries; HDD peak 1 TiB; NVMe 32 GiB",
                                  "gpu_policy": "physical GPU 2 or 3 only, pinned by UUID, idle check before every launch; 1 heavy I/O path; <= 4 CPU workers"},
                         "pipeline_code_sha256": C.pipeline_code_sha256()["sha256"]},
            "tmux_sessions": C.tmux_sessions() if hasattr(C, "tmux_sessions") else [], "at": C.timestamp()}
    C.atomic_json(C.RUN_DIR / "d0_protocol_registration.json", snap)
    C.ledger_add("note", stage="D0-protocol-registration", git_head=head, run_id=C.RUN_ID, plan_sha=C.PLAN_SHA)
    C.storage_checkpoint(stage="D0")
    print(json.dumps({k: snap[k] for k in ("git_head", "branch", "plan", "storage", "gpu_allowed", "active_calendar")}, indent=1, default=C._json_default))
    return snap


def cmd_d41(args):
    C.ensure_run_root(create=False)
    man = C.CPLUS_RUN / "audit/split_manifest.csv"; v1 = ROOT / "outputs/dataset_v1/audit/availability.csv"
    d = COV.run_d41(C.RUN_DIR, man, v1); r5 = COV.run_r5(C.RUN_DIR); r6 = COV.run_r6(C.RUN_DIR)
    C.ledger_add("note", stage="D4.1-R4-R5-R6", checks=d["checks"], anchor=d["anchor_2023_aircar"]["matches_plan_anchor"], r5=d and r5["finding"], transfer_TiB_planned=r6["external_transfer_TiB_planned"])
    print(json.dumps({"coverage": d["checks"], "anchor_2023": d["anchor_2023_aircar"], "r5": r5["finding"], "r6": {k: v for k, v in r6.items() if k not in ("reusable_items",)}, "reusable_verified": sum(1 for it in r6["reusable_items"] if it["verified"])}, indent=1, ensure_ascii=False))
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
    from offgrid_da.dataset_v2.plan_e import release as REL
    REL.require_ready("D5.1 processing loop")                              # E-v2: the only gate (thresholds_e2 is bound inside the record)
    stop = C.RUN_DIR / "STOP" if args.stop_file is None else Path(args.stop_file)
    out = M.processor_loop(months, gpu_index=args.gpu, stop_file=stop)
    print(json.dumps(out, indent=1, default=C._json_default)); return out


def cmd_month(args):
    C.ensure_run_root(create=False)
    r = M.process(args.year, args.month, gpu_index=args.gpu); print(json.dumps(r, indent=1, default=C._json_default)); return r


def cmd_d50(args):
    C.ensure_run_root(create=False)
    from offgrid_da.dataset_v2.plan_e import release as REL
    REL.require_ready("D5.0 pilot")                                     # E-v2: the only gate (thresholds_e2 is bound inside the record)
    acc = M.d50_pilot(gpu_index=args.gpu); print(json.dumps({k: v for k, v in acc.items() if k != "projections"}, indent=1, default=C._json_default)); return acc


def cmd_ratify(args):
    raise SystemExit("ratify-thresholds is withdrawn (E-v2): thresholds are issued only by the D4.2b calibration and a READY_FOR_D5 release record; no authority string can open D5")


def _withdrawn(args):
    raise SystemExit("withdrawn (E-v2)")


def cmd_d42a(args):
    C.ensure_run_root(create=True)
    from offgrid_da.dataset_v2.plan_e import recompute_d41 as R41
    d = R41.recompute(C.RUN_DIR); print(json.dumps({k: v for k, v in d.items() if k != "e2_alternative_rules"}, indent=1, ensure_ascii=False)[:3000])
    print(json.dumps({k: v for k, v in d["e2_alternative_rules"].items() if k not in ("day5_only_thresholds_on_2019_validation", "merged_thresholds_on_2019_validation", "merged_thresholds_on_same_merged_data")}, indent=1)[:2000])
    print("day5-only → validation:", d["e2_alternative_rules"]["day5_only_thresholds_on_2019_validation"]["violations_cells"], "/410 ; merged → validation:", d["e2_alternative_rules"]["merged_thresholds_on_2019_validation"]["violations_cells"], "/410 ; merged → same data:", d["e2_alternative_rules"]["merged_thresholds_on_same_merged_data"]["violations_cells"])
    if d["status"] != "reproduced":
        raise SystemExit(2)
    return d


def cmd_calibrate_e2(args):
    C.ensure_run_root(create=True)
    from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV, release as REL
    if REL.state() == "NONE":
        REL.write({"state": "CALIBRATING"})
    d = CV.calibrate(C.RUN_DIR); fi = CV.fault_injection(C.RUN_DIR)
    print(json.dumps({"state": REL.state(), "thresholds_sha256": d["thresholds_sha256"], "n_comparisons": d["n_comparisons"], "key": d["key_channel_thresholds"], "q_100_noise_over_std": d["q_100_noise_over_std"], "fault_injection": fi}, indent=1)[:3500])
    if not fi["pass"]:
        raise SystemExit(2)
    return d


def cmd_validate_2020(args):
    C.ensure_run_root(create=True)
    from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV
    d = CV.validate(C.RUN_DIR, gpu_index=args.gpu)
    print(json.dumps({k: v for k, v in d.items() if k not in ("records", "new_old")}, indent=1, default=C._json_default)[:4000]); print("new-old drift channels:", d["new_old"]["drift_channels_ge_30_of_32"])
    if d["verdict"] != "VALIDATED":
        raise SystemExit(2)
    return d


def cmd_issue_ready(args):
    C.ensure_run_root(create=True)
    from offgrid_da.dataset_v2.plan_e import calibration_v2 as CV
    rec = CV.issue_ready(C.RUN_DIR, Path(args.regression), reissue=args.reissue); print(json.dumps({"state": rec["state"], "signature": rec["signature"]}, indent=1)); return rec


def cmd_supervisor(args):
    from offgrid_da.dataset_v2.plan_e import supervisor as SV
    sys.exit(SV.main(args.run_id, gpu=args.gpu))


def cmd_d51_run(args):
    from offgrid_da.dataset_v2.plan_e import supervisor as SV
    C.ensure_run_root(create=True); sys.exit(SV.d51_run(gpu_index=args.gpu))


def cmd_ratify_withdrawn(args):
    import shutil
    from offgrid_da.dataset_v2.plan_e import compare as CMP
    C.ensure_run_root(create=False)
    cur = C.RUN_DIR / "calibration/thresholds.json"; locked = C.RUN_DIR / "calibration/thresholds_locked_v1.json"
    if not locked.exists() and cur.exists():
        shutil.copyfile(cur, locked)
    new = C.read_json(args.file)
    assert set(new["channels"]) == set(C.CHANNELS_SHORT) and all(set(v) >= set(C.STATS) for v in new["channels"].values()), "thresholds must cover 82 channels × 5 statistics"
    ch = {c: {st: float(new["channels"][c][st]) for st in C.STATS} for c in C.CHANNELS_SHORT}
    doc = {"version": "E-v1", "rule": args.rule or new.get("rule", "ratified revision"), "factor": new.get("factor"), "channels": ch, "stats": list(C.STATS), "n_calibration_comparisons": new.get("n_calibration_comparisons"),
           "ratified": {"authority": args.authority, "at": C.timestamp(), "git_head": C.git_head(), "source_file": str(args.file)}, "supersedes": C.sha256_file(locked) if locked.exists() else None}
    doc["sha256"] = C.sha256_text(json.dumps(ch, sort_keys=True))
    C.atomic_json(cur, doc); C.ledger_add("note", stage="thresholds-ratified", authority=args.authority, sha256=doc["sha256"])
    print(json.dumps({"written": str(cur), "sha256": doc["sha256"], "authority": args.authority})); return doc


def cmd_tables(args):
    """Small machine tables for Git (docs/experiment_logs/dataset_v2_plan_e_tables/); big files stay on the HDD."""
    import shutil
    dst = ROOT / "docs/experiment_logs/dataset_v2_plan_e_tables"; dst.mkdir(parents=True, exist_ok=True)
    R = C.RUN_DIR; copied = {}
    for name, p in {"d0_protocol_registration.json": R / "d0_protocol_registration.json", "release.json": R / "release/release.json", "supervisor_stage.json": R / "supervisor/stage.json", "supervisor_history.jsonl": R / "supervisor/history.jsonl",
                    "recompute_d41.json": R / "d42a/recompute_d41.json", "pair_channel_stats_with_ids.csv": R / "d42a/pair_channel_stats_with_ids.csv", "e2_thresholds_day5_only_2019.json": R / "d42a/e2_thresholds_day5_only_2019.json", "e2_thresholds_merged_2019.json": R / "d42a/e2_thresholds_merged_2019.json",
                    "calibration_e2.json": R / "calibration/calibration_e2.json", "thresholds_e2.json": R / "calibration/thresholds_e2.json", "calibration_e2_key_channels.csv": R / "calibration/calibration_e2_key_channels.csv", "inputs_manifest.json": R / "calibration/inputs_manifest.json",
                    "validation_2020_summary.json": R / "d42b/validation_2020_summary.json", "validation_2020_cycles.csv": R / "d42b/validation_2020_cycles.csv", "validation_2020_alarms.csv": R / "d42b/validation_2020_alarms.csv", "validation_2020_new_old_bias_direction.csv": R / "d42b/validation_2020_new_old_bias_direction.csv",
                    "fault_injection.json": R / "d42b/fault_injection.json", "offline_regression.json": R / "d42b/offline_regression.json", "acceptance_v2.json": R / "d50/acceptance_v2.json", "NC_status.json": R / "freeze/NC_status.json",
                    "state_stats.json": R / "stats/state_stats.json", "loss_weights.json": R / "stats/loss_weights.json", "implementation_check.json": R / "stats/implementation_check.json",
                    "summary_2023.json": R / "prep2023/tables/summary_2023.json", "subsets.json": R / "prep2023/tables/subsets.json", "cycles_2023_status.csv": R / "prep2023/tables/cycles_2023_status.csv", "by_season.csv": R / "prep2023/tables/by_season.csv", "by_month.csv": R / "prep2023/tables/by_month.csv", "by_phase.csv": R / "prep2023/tables/by_phase.csv",
                    "backgrounds_manifest_2023.json": R / "prep2023/backgrounds_manifest.json", "era5_identity.json": R / "prep2023/era5_identity.json", "SEALED.json": R / "prep2023/SEALED.json", "backgrounds_manifest.json": R / "prep2023/backgrounds_manifest.json", "coverage_classes_by_year.csv": R / "d41/coverage_classes_by_year.csv", "coverage_classes_month_phase.csv": R / "d41/coverage_classes_month_phase.csv",
                    "coverage_classes.json": R / "d41/coverage_classes.json", "gap_categories.csv": R / "d41/gap_categories.csv", "v1_reconciliation_r5.json": R / "d41/v1_reconciliation_r5.json", "resource_plan_r6.json": R / "d41/resource_plan_r6.json",
                    "calibration_summary.json": R / "calibration/calibration_summary.json", "thresholds_locked_v1.json": R / "calibration/thresholds.json", "key_channels_by_pair.csv": R / "calibration/key_channels_by_pair.csv",
                    "new_old_bias_by_channel.csv": R / "calibration/new_old_bias_by_channel.csv", "pairs_overview.csv": R / "calibration/pairs_overview.csv", "channel_absmax_cal_vs_val.csv": R / "calibration/channel_absmax_cal_vs_val.csv",
                    "all_pair_channel_stats.csv": R / "calibration/all_pair_channel_stats.csv", "budget.json": R / "ledger/budget.json"}.items():
        if p.exists() and p.stat().st_size < 30 * 2 ** 20:
            shutil.copyfile(p, dst / name); copied[name] = p.stat().st_size
    # compact validation summary (records stripped) for the new run
    vp = R / "d42b/validation_2020.json"
    if vp.exists() and vp.stat().st_size < 200 * 2 ** 20:
        v = C.read_json(vp); C.atomic_json(R / "d42b/validation_2020_summary.json", {k: x for k, x in v.items() if k != "records"}); shutil.copyfile(R / "d42b/validation_2020_summary.json", dst / "validation_2020_summary.json"); copied["validation_2020_summary.json"] = (R / "d42b/validation_2020_summary.json").stat().st_size
    for extra in ("months", "d50", "d51", "stats/computation.json", "stats/implementation_check.json", "prep2023/tables/by_season_phase.csv", "prep2023/metar_fetch_summary.json", "prep2023/tables/coverage_classes_2023.csv"):
        pass
    # month summaries / manifests (small)
    for mp in sorted((R / "months").glob("*/summary.json")):
        if mp.stat().st_size < 2 ** 20:
            shutil.copyfile(mp, dst / f"month_{mp.parent.name}_summary.json"); copied[f"month_{mp.parent.name}_summary.json"] = mp.stat().st_size
    # compact calibration summary (records stripped of per-channel tables) — E-v1 layout
    cal = C.read_json(R / "calibration/calibration.json") if (R / "calibration/calibration.json").exists() else None
    if cal is None:
        print(json.dumps({"dst": str(dst), "copied": copied}, indent=1)); return dst
    summ = {k: v for k, v in cal.items() if k not in ("records", "calibration_new_old_exceedances", "validation_new_old_exceedances", "thresholds", "rechecks")}
    summ["rechecks_compact"] = [{"sample_id": r["sample_id"], "trigger": r["trigger"], "n_exceedances_after_recheck": len(r["exceedances"])} for r in cal.get("rechecks", [])]
    summ["thresholds_channels_key"] = {c: cal["thresholds"]["channels"][c] for c in ("2t", "10u", "10v", "msl", "t_850", "u_500", "z_500", "q_850", "q_100", "w_500")}
    summ["validation_new_old_exceedances_n"] = len(cal["validation_new_old_exceedances"]); summ["calibration_new_old_exceedances_n"] = len(cal["calibration_new_old_exceedances"])
    C.atomic_json(R / "calibration/calibration_summary.json", summ); shutil.copyfile(R / "calibration/calibration_summary.json", dst / "calibration_summary.json")
    print(json.dumps({"dst": str(dst), "copied": copied}, indent=1)); return dst


def cmd_status(args):
    C.ensure_run_root(create=False)
    from offgrid_da.dataset_v2.plan_e import release as REL, supervisor as SV
    st = M.all_months_status(); b = C.budget_snapshot()
    counts = {k: sum(1 for v in st.values() if v == k) for k in ("published", "failed", "generating", "downloaded", "pending")}
    cal = C.read_json(C.RUN_DIR / "calibration/calibration.json") if (C.RUN_DIR / "calibration/calibration.json").exists() else None
    out = {"run_id": C.RUN_ID, "release_state": REL.state(), "supervisor_stage": (C.read_json(C.RUN_DIR / "supervisor/stage.json") if (C.RUN_DIR / "supervisor/stage.json").exists() else None), "blocked": C.blocked(), "stop": C.stop_requested(),
           "months": counts, "budget": b, "calibration": ({"verdict": cal["verdict"], "gpu_s": cal["gpu_seconds_this_calibration"]} if cal else None),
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
        p.add_argument("--workers", type=int, default=M.DOWNLOAD_WORKERS); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_download_loop if name == "download-loop" else cmd_process_loop)
    p = sub.add_parser("month"); p.add_argument("--year", type=int, required=True); p.add_argument("--month", type=int, required=True); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_month)
    p = sub.add_parser("d50"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_d50)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("d42a").set_defaults(fn=cmd_d42a)
    sub.add_parser("calibrate-e2").set_defaults(fn=cmd_calibrate_e2)
    p = sub.add_parser("validate-2020"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_validate_2020)
    p = sub.add_parser("issue-ready"); p.add_argument("--regression", required=True, help="offline regression summary json (passed=True, failed=0)"); p.add_argument("--reissue", action="store_true", help="correct the bindings of a READY record that its own gate rejects (no D5 artefact may exist)"); p.set_defaults(fn=cmd_issue_ready)
    p = sub.add_parser("supervisor"); p.add_argument("--run-id", required=True); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_supervisor)
    p = sub.add_parser("d51-run"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_d51_run)
    p = sub.add_parser("ratify-thresholds"); p.add_argument("--file", default=None); p.add_argument("--authority", default=None); p.add_argument("--rule", default=None); p.set_defaults(fn=cmd_ratify)   # withdrawn: always refuses
    sub.add_parser("export-tables").set_defaults(fn=cmd_tables)
    for mod_name in ("stats_freeze", "prep2023_cli"):
        try:
            mod = __import__(f"offgrid_da.dataset_v2.plan_e.{mod_name}", fromlist=[mod_name]); mod.add_parser(sub)
        except ImportError as e:
            print(f"[warn] {mod_name} not available yet: {e}", file=sys.stderr)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    main()
