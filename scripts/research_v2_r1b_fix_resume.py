#!/usr/bin/env python3
"""Research V2 · R1b-fix · resume protocol M0 (docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md §2) — CPU only, CUDA hidden.

    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py verify                  # M0.1 → resume_01/m0_verification.json
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize 1 "<reason>"   # M0.2 → resume_authorization.json; BLOCKED_RESOURCE archived; F1_RESUMED
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize 2 "<engineering fix n>"  # re-binding after an allowed pure-engineering fix
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize --resume-02 "<reason>"  # FINAL_RESUME_PLAN (resume_02): archives resume_01, F1 cap = resume_01 used + 900 s
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize --resume-03 "<reason>"  # GPU_FINAL_EXECUTION_PLAN (resume_03): rev5 DIAGNOSTIC (F1 bench only), caps inherited
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize --resume-03 --complete --consistency <PASS record>  # rev5 FORMAL: the gate's PASS (bench evidence bound) completes the same authorisation
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py authorize --resume-06 --consistency <PASS record>  # REV6 plan: decision-only closeout (rev6; zero GPU; inherits rev5 / F1 / F2 / F3)
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_resume.py status

``verify``: the invariant chain re-checked without any numeric read of sealed years (D5.3b / 2023 seal successor / CURRENT / NC_READY via the R0.0
version audit, the 148-check real-root opener gate, pinned originals, the old R1b run root unchanged, the stat-bound ERA5 shard ledger valid for
every shard the resumed splits touch — so no GPU ever waits for a re-hash), the F0 / F1 evidence as it stands, the exact ledger seconds, and the
code-identity proof that lets the F1 equivalence / sensitivity evidence be reused (the numeric paths are byte-identical since the commit that
produced them; only ``PreparedSource.__init__`` gained a default-preserving ``knn`` keyword).

``authorize``: the ONE allowed recovery (F1_BLOCKED / BLOCKED_RESOURCE → F1_RESUMED) for THIS run id only — refuses any other state, any other
block, a started F2 / F3, a dirty or un-pushed research tree, a failed verification / preflight.  The active block marker is archived (never
deleted) with its sha; the ledger is never cleared; nothing is re-labelled compliant.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from research_v2_r0_prereg import version_audit  # noqa: E402
from research_v2_r1b_fix_prereg import gate_matrix  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402

F = X.R1BFIX; RS = X.RESUME; RS2 = X.RESUME2; RS3 = X.RESUME3; RS6 = X.RESUME6; OLD = X.OLD_R1B_RUN_DIR; SEED = 42
EQUIV_SENS_COMMIT = "6b5f774"                                                                                               # HEAD when physical_feature_equivalence / sensitivity were computed (ledger 16:00:20 / 16:00:36)
HISTORY_FILES = ("f0/protocol.json", "f0/f0_close.json", "f0/f0_close_attempt1_2failed.json", "f1/partial_summary.json", "f1/completion_checks_at_stop.json",
                 "f1/physical_feature_equivalence.json", "f1/sensitivity_gradients.json", "f1/obs_stats_replay_attempt3_pure_atol_check.json", "f1/obs_stats_replay_attempt4_gpu_fma_residual.json", "BLOCKED_RESOURCE")
NUMERIC_PATH_FILES = ("obs.py", "base.py", "data.py", "binding.py", "fixref.py")                                             # must be byte-identical since EQUIV_SENS_COMMIT


def rdir() -> Path:
    d = X.RUN_DIR / RS["dir"]; d.mkdir(parents=True, exist_ok=True); return d


def rdir2() -> Path:
    d = X.RUN_DIR / RS2["dir"]; d.mkdir(parents=True, exist_ok=True); return d


def rdir3() -> Path:
    d = X.RUN_DIR / RS3["dir"]; d.mkdir(parents=True, exist_ok=True); return d


def rdir6() -> Path:
    d = X.RUN_DIR / RS6["dir"]; d.mkdir(parents=True, exist_ok=True); return d


def git(*args) -> str:
    return subprocess.check_output(["git", *args], cwd=R.ROOT, text=True).strip()


def _hunk_ranges(path: str, since: str) -> list[tuple[int, int]]:
    """old-side (start, end) line ranges of every hunk of ``git diff since..HEAD -- path``."""
    import re
    d = git("diff", f"{since}..HEAD", "--", path); out = []
    for l in d.splitlines():
        m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", l)
        if m:
            s0, n0, s1, n1 = (int(v) if v is not None else 1 for v in m.groups()); out.append((s0, s0 + n0, s1, s1 + n1))
    return out


def _line_span(src: str, start_marker: str, end_marker: str | None) -> tuple[int, int]:
    a = src[:src.index(start_marker)].count("\n") + 1; b = (src[:src.index(end_marker, src.index(start_marker) + len(start_marker))].count("\n") + 1) if end_marker else src.count("\n") + 2
    return a, b


def reuse_proof() -> dict:
    """Why the F1 equivalence / sensitivity evidence may be reused: every module on those computation paths is byte-identical since the commit
    that produced them; the only other changes are confined to (a) ``PreparedSource.__init__`` in model.py — a default-preserving ``knn=True``
    keyword (unit test: knn=False gives the same h_phys / h_norm; the GPU smoke reproduces an equivalence row bitwise), (b) the ``Trainer``
    class in train.py (ledger / watchdog), (c) the STATES line + the appended RESUME section in common.py.  No numeric function changed."""
    since = EQUIV_SENS_COMMIT; out = {"equiv_sens_commit": since, "files": {}}
    for f in NUMERIC_PATH_FILES:
        d = git("diff", f"{since}..HEAD", "--", f"src/offgrid_da/research_v2/r1b/{f}"); out["files"][f] = {"changed_lines": len([l for l in d.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]), "byte_identical": d == ""}
    for f, start_m, end_m, label in (("model.py", "class PreparedSource", "\nclass ", "only_inside_PreparedSource_class"), ("train.py", "class Trainer", None, "only_inside_Trainer_class")):
        path = f"src/offgrid_da/research_v2/r1b/{f}"; d = git("diff", f"{since}..HEAD", "--", path); old_src = git("show", f"{since}:{path}")
        hunks = _hunk_ranges(path, since); o0, o1 = _line_span(old_src, start_m, end_m)
        out["files"][f] = {"changed_lines": len([l for l in d.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]), "hunks_old_side": hunks, "allowed_old_line_span": [o0, o1], label: bool(hunks) and all(o0 <= a and b_ <= o1 + 1 for a, b_, _, _ in hunks)}
    # common.py: the only removals may be the two STATES lines (now carrying F1_RESUMED / STATES_BEFORE_RESUME); every addition sits in the STATES
    # block or in the appended RESUME section after the last line of the old file
    path = "src/offgrid_da/research_v2/r1b/common.py"; d = git("diff", f"{since}..HEAD", "--", path); old_src = git("show", f"{since}:{path}"); n_old = old_src.count("\n") + 1
    o0, o1 = _line_span(old_src, "STATES = [", "\n# ---------------------------------------------------------------------------------------------- run root")
    removals, additions, new_ln, old_ln, in_hunk = [], [], 0, 0, False
    for l in d.splitlines():
        m = __import__("re").match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", l)
        if m:
            new_ln = int(m.group(2)); old_ln = int(m.group(1)); in_hunk = True; continue
        if not in_hunk:
            continue
        if l.startswith("-") and not l.startswith("---"):
            removals.append([old_ln, l[1:]]); old_ln += 1
        elif l.startswith("+") and not l.startswith("+++"):
            additions.append(new_ln); new_ln += 1
        elif l.startswith(" ") or l == "":
            new_ln += 1; old_ln += 1
    ok_c = bool(removals and all(o0 <= a <= o1 for a, t in removals) and additions and all((o0 <= a <= o1 + 2) or a >= n_old - 2 for a in additions))
    out["files"]["common.py"] = {"changed_lines": len([l for l in d.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))]), "removals": removals, "n_additions": len(additions), "addition_lines_min_max": [min(additions), max(additions)] if additions else None,
                                 "old_file_lines": n_old, "states_span_old": [o0, o1], "only_STATES_lines_and_appended_resume_section": ok_c}
    out["ok"] = bool(all(out["files"][f]["byte_identical"] for f in NUMERIC_PATH_FILES) and out["files"]["model.py"]["only_inside_PreparedSource_class"] and out["files"]["train.py"]["only_inside_Trainer_class"] and out["files"]["common.py"]["only_STATES_lines_and_appended_resume_section"])
    out["empirical_check"] = "the GPU smoke recomputes one equivalence row (train + eval id, every source × variable) and requires it bitwise equal to the recorded row; the F1 replay checks the pinned original vs the fixed code bitwise on the 16 smoke ids"
    return out


def verify() -> dict:
    X.require_run_id(); X.ensure_run_root(); t0 = time.time(); sha = R.sha256_file; out = {"at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "run_dir": str(X.RUN_DIR)}
    va, _ = version_audit(); out["version_audit"] = {"ok": va["ok"], "seal_2023": {k: va["seal_2023"][k] for k in ("SEALED_sha256", "successor_sha256", "current_points_to_successor", "OPEN_exists")},
                                                    "nc_ready": va.get("nc_ready", va.get("checks", {}).get("nc_ready")), "keys": sorted(va.keys())[:30]}
    gm = gate_matrix(); out["real_root_gate"] = {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_expected")}
    proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text()); bi = proto["branch_identity"]
    out["pinned_originals"] = {"a0_s42_best": sha(X.A0_BEST[SEED]["path"]) == X.A0_BEST[SEED]["sha256"], "old_meta_s42_best": sha(OLD / "b3/META_s42/best.pt") == F["old_meta_s42_best_sha256"],
                               "old_real_s42_best_diagnostic_only": sha(OLD / "b3/REAL_s42/best.pt") == F["old_real_s42_best_sha256"], "obs_stats_s42_content": ST_json_sha(OLD / "b1/obs_stats_s42.json") == F["obs_stats_s42_sha256"],
                               "stations_csv": sha(R.ROOT / "outputs/dataset_v1/cycles/metar/stations.csv") == F["stations_csv_sha256"], "nc_decade_stats": ST.decade_stats()["files_sha256"]["state_stats"] == R.FROZEN["state_stats_sha256"],
                               "init_sha_protocol": bi["init_sha256_new"], "init_sha_equal_across_new_pinned_old_REAL_old_META": len({bi["init_sha256_new"], bi["init_sha256_pinned_old"], bi["init_sha256_old_REAL_s42_result"], bi["init_sha256_old_META_s42_result"]}) == 1,
                               "parameters": bi.get("parameters"), "innovation_contract": bi.get("innovation_contract"), "state_dict_keys_identical": bi.get("state_dict_keys_identical")}
    occ = json.loads((OLD / "b4/completion_checks.json").read_text())
    out["old_r1b_root_unchanged"] = {"ok": all(sha(OLD / "b4" / n) == s for n, s in occ["b4_artefact_sha256"].items()) and all(sha(OLD / "b3" / f"{m}_s{s}" / "best.pt") == occ["b3_best_pt"][f"{m}_s{s}"] for m in ("META", "REAL") for s in (42, 43)),
                                     "b4_artefacts": len(occ["b4_artefact_sha256"]), "b3_best_pts": 4}
    # ---- the stat-bound ERA5 shard ledger must cover every shard the resumed splits touch (no GPU will ever wait for a re-hash)
    shards = {}
    for purpose, ids in (("r1b_fit", None), ("r1b_eval_context", None)):
        b = XB.R1bBinding(purpose); cal = b.calendar["cycles"]; ids_ = ids or sorted(c["sample_id"] for c in cal if c["role"] == ("da_train" if purpose == "r1b_fit" else "validation"))
        for sid in ids_:
            p, _, _, _ = b.canonical(sid, "era5"); k = str(p)
            if k in shards:
                continue
            try:
                shards[k] = b._era5_shas.ensure_verified(p, allow_compute=False).get("status")
            except Exception as e:  # noqa: BLE001
                shards[k] = f"{type(e).__name__}: {e}"
    for sid in stats_cycle_ids():
        p, _, _, _ = XB.R1bBinding("r1b_fit").canonical(sid, "era5"); k = str(p)
        if k not in shards:
            shards[k] = XB.R1bBinding("r1b_fit")._era5_shas.ensure_verified(p, allow_compute=False).get("status")
    out["era5_shard_ledger"] = {"ledger": str(XB.era5_ledger_path()), "n_shards_touched": len(shards), "statuses": sorted(set(shards.values())), "all_stat_bound_valid": all(v == "stat_unchanged_since_verified" for v in shards.values()),
                                "n_ledger_entries": len(json.loads(XB.era5_ledger_path().read_text()))}
    # ---- F0 / F1 evidence as it stands
    f0c = json.loads((X.RUN_DIR / "f0/f0_close.json").read_text()); f0a = json.loads((X.RUN_DIR / "f0/f0_close_attempt1_2failed.json").read_text())
    out["f0"] = {"protocol_sha256": sha(X.RUN_DIR / "f0/protocol.json"), "close_sha256": sha(X.RUN_DIR / "f0/f0_close.json"), "regression_passed": f0c["n_passed"], "regression_failed": f0c["failed"], "regression_skipped": f0c.get("skipped"), "failed_names": f0c.get("failed_names"),
                 "attempt1": {"passed": f0a["n_passed"], "failed": f0a["failed"]}, "stage_cap_deviation_recorded": bool(proto.get("f0_budget_accounting"))}
    f1 = {}
    for p in sorted((X.RUN_DIR / "f1").glob("*.json")):
        d = json.loads(p.read_text()); f1[p.name] = {"sha256": sha(p), "ok": d.get("ok"), "verdict": d.get("verdict")}
    out["f1"] = {"parts": f1, "missing": [n for n in ("obs_stats_replay.json", "meta_reuse.json", "heldout_identity_audit.json", "resource_bench.json") if not (X.RUN_DIR / "f1" / n).exists()]}
    st = X.read_state(); ev = X.ledger_events(); gpu = [e for e in ev if float(e.get("gpu_seconds", 0) or 0) > 0]
    out["state"] = {"state": st["state"], "history": st["history"], "blocks": sorted(p.name for p in X.RUN_DIR.glob("BLOCKED*") if p.is_file()), "block_text": (X.RUN_DIR / "BLOCKED_RESOURCE").read_text().strip() if (X.RUN_DIR / "BLOCKED_RESOURCE").exists() else None}
    out["ledger"] = {"n_events": len(ev), "n_gpu_events": len(gpu), "gpu_seconds": {"F0": round(X.gpu_seconds_used("F0"), 3), "F1": round(X.gpu_seconds_used("F1"), 3), "total": round(X.gpu_seconds_used(), 3)},
                     "gpu_seconds_by_stage": {e["stage"]: float(e["gpu_seconds"]) for e in gpu}, "prefix_sha256": R.sha256_text("\n".join((X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines()))}
    out["f2_f3_not_started"] = {"f2_dir_exists": (X.RUN_DIR / "f2").exists(), "f3_dir_exists": (X.RUN_DIR / "f3").exists(), "real_s42_fix_exists": (X.RUN_DIR / "f2/REAL_s42_fix").exists()}
    out["reuse_proof"] = reuse_proof()
    out["resources"] = {"tmux": os.popen("tmux ls 2>&1").read().strip()[:120], "gpus": R.gpu_snapshot(), "hdd_GiB": X.budget_snapshot()["hdd_on_disk_GiB"], "shared": {k: v for k, v in R.shared_load_snapshot().items() if k in ("loadavg_1_5_15", "mem_GiB")}}
    out["plan_checks"] = {"original": X.plan_checks(), "resume": X.resume_plan_checks()}
    out["seconds"] = round(time.time() - t0, 1)
    out["ok"] = bool(va["ok"] and gm["failed"] == 0 and gm["opener_calls_total"] == 0 and gm["passed"] == gm["checks"] and all(v is True for k, v in out["pinned_originals"].items() if isinstance(v, bool)) and out["old_r1b_root_unchanged"]["ok"]
                      and out["era5_shard_ledger"]["all_stat_bound_valid"] and out["reuse_proof"]["ok"] and out["plan_checks"]["original"]["ok"] and out["plan_checks"]["resume"]["ok"] and f0c["failed"] == 0 and f0c["n_passed"] > 0)
    R.atomic_json(rdir() / "m0_verification.json", out)
    print(json.dumps({"ok": out["ok"], "version_audit": va["ok"], "gate": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total")}, "shards": out["era5_shard_ledger"]["n_shards_touched"], "shards_ok": out["era5_shard_ledger"]["all_stat_bound_valid"],
                      "pinned": all(v is True for k, v in out["pinned_originals"].items() if isinstance(v, bool)), "old_root": out["old_r1b_root_unchanged"]["ok"], "reuse_proof": out["reuse_proof"]["ok"], "ledger": out["ledger"]["gpu_seconds"], "state": st["state"]}, default=str))
    return out


def ST_json_sha(p: Path) -> str:
    return json.loads(Path(p).read_text())["sha256"]


def snapshot_history() -> dict:
    """Read-only copies (content + sha) of every historical record before the transition; originals stay in place."""
    dst = rdir() / "history_snapshot"; dst.mkdir(exist_ok=True); man = {}
    for rel in HISTORY_FILES + ("state.json", "ledger/events.jsonl"):
        p = X.RUN_DIR / rel
        if p.exists():
            q = dst / rel; q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q); man[rel] = {"sha256": R.sha256_file(p), "bytes": p.stat().st_size, "copy_sha256": R.sha256_file(q)}
    (dst / "logs").mkdir(exist_ok=True)
    for p in sorted((X.RUN_DIR / "logs").glob("*")):
        q = dst / "logs" / p.name; shutil.copy2(p, q); man[f"logs/{p.name}"] = {"sha256": R.sha256_file(p), "bytes": p.stat().st_size, "copy_sha256": R.sha256_file(q)}
    R.atomic_json(dst / "manifest.json", {"at": R.timestamp(), "files": man, "n": len(man)}); return man


def consistency_record(path: str | None) -> dict:
    """The PASS record of scripts/consistency_check.py that the resumed run is launched under (AGENTS.md 'Scientific Consistency Check'): an
    explicit path, or the newest record in outputs/consistency whose git_head is HEAD; its sha256 is re-computed and bound."""
    cands = [R.ROOT / path] if path else sorted((R.ROOT / "outputs/consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)
    for p in cands:
        if not p.exists():
            continue
        rec = json.loads(p.read_text())
        if rec.get("status") == "PASS" and (path or rec.get("git_head") == R.git_head()):
            return {"record": str(p.relative_to(R.ROOT)), "sha256": R.sha256_file(p), "git_head": rec["git_head"], "diff_ref": rec.get("diff_ref"), "status": "PASS", "areas": rec.get("areas"), "tests": {k: rec.get("tests", {}).get(k) for k in ("passed", "failed", "skipped", "errors")}}
    raise SystemExit(f"no PASS consistency record at HEAD ({R.git_head()}) — run scripts/consistency_check.py --diff <base> first (AGENTS.md: FAIL / no record blocks the launch)")


def authorize(revision: int, reason: str, consistency: str | None = None) -> dict:
    X.require_run_id(); X.ensure_run_root(); head = R.git_head(); origin = git("rev-parse", "origin/main"); cons = consistency_record(consistency)
    pc = X.resume_plan_checks(); oc = X.plan_checks()
    if not (pc["ok"] and oc["ok"]):
        raise SystemExit(f"plan checks failed: resume {pc} original {oc}")
    if X.research_code_dirty():
        raise SystemExit("the research code has uncommitted changes — commit (and push) the tree that will execute, then authorize")
    if head != origin:
        raise SystemExit(f"HEAD {head[:12]} != origin/main {origin[:12]}: push the executing tree first (fail-closed)")
    ver_p = rdir() / "m0_verification.json"; pre_p = rdir() / "preflight.json"
    if not ver_p.exists() or not json.loads(ver_p.read_text())["ok"]:
        raise SystemExit("M0.1 verification missing or failed — run `verify` first")
    if revision == 1 and (not pre_p.exists() or not json.loads(pre_p.read_text())["ok"]):
        raise SystemExit("CPU preflight missing or failed — run scripts/research_v2_r1b_fix_preflight.py first")
    st = X.read_state(); blocks = sorted(p.name for p in X.RUN_DIR.glob("BLOCKED*") if p.is_file()); hist = st["history"]
    prev_p = X.resume_authorization_path(); prev = json.loads(prev_p.read_text()) if prev_p.exists() else None
    if revision == 1:
        if prev is not None:
            raise SystemExit("an authorization already exists — use a revision number > 1 for an allowed engineering re-binding")
        if st["state"] != RS["allowed_from_state"] or blocks != [RS["allowed_block"]]:
            raise SystemExit(f"the only authorised recovery is {RS['allowed_from_state']} / {RS['allowed_block']} → {RS['state_resumed']}; found state {st['state']!r}, blocks {blocks}")
        bt = (X.RUN_DIR / RS["allowed_block"]).read_text()
        if "resource gate" not in bt:
            raise SystemExit("the active BLOCKED_RESOURCE is not the historical F1 resource block — refusing")
        if (X.RUN_DIR / "f2/REAL_s42_fix").exists() or (X.RUN_DIR / "f3").exists():
            raise SystemExit("F2 / F2 artefacts already exist — the resume only covers the remaining F1 acceptance")
        if not hist or hist[-1]["state"] != "F0_PREREGISTERED" or st["state"] != "F1_BLOCKED":
            raise SystemExit(f"unexpected state history {hist}")
    else:
        if prev is None or revision != int(prev["revision"]) + 1:
            raise SystemExit(f"revision must be previous + 1 (previous {prev and prev.get('revision')})")
        if revision - 1 > RS["max_engineering_fixes_before_F1_gate"]:
            raise SystemExit(f"more than {RS['max_engineering_fixes_before_F1_gate']} pure-engineering fixes before the F1 gate are not authorised")
        if st["state"] != RS["state_resumed"] or blocks:
            raise SystemExit(f"an engineering re-binding is only possible from {RS['state_resumed']} with no active block; found {st['state']!r} / {blocks}")
        if not (rdir() / f"engineering_fix_{revision - 1}.json").exists():
            raise SystemExit("an engineering re-binding needs its record resume_01/engineering_fix_<n>.json (what failed, what changed, GPU seconds spent)")
        shutil.copy2(prev_p, rdir() / f"authorization_rev{revision - 1}.json")
    man = snapshot_history() if revision == 1 else prev["historical_evidence"]["files"]
    ev = X.ledger_events(); lines = (X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines(); gpu = [e for e in ev if float(e.get("gpu_seconds", 0) or 0) > 0]
    proto = json.loads((X.RUN_DIR / "f0/protocol.json").read_text()); bi = proto["branch_identity"]; caps = RS["budget_gpu_seconds"]
    # the per-stage accounting boundary is the FIRST authorization and never moves: a re-binding must not reclassify seconds spent in the
    # resumed run as "historical" (that would reset the new-F1 allowance — an under-count the protocol forbids)
    # the earliest authorization (revision 1, kept as resume_01/authorization_rev1.json) fixes the boundary even when a later revision
    # written before this rule lacks the field
    earliest = None
    if revision > 1 and prev:
        cands = [prev] + [json.loads(q.read_text()) for q in sorted(rdir().glob("authorization_rev*.json"))]
        earliest = min(cands, key=lambda c_: c_.get("accounting_since") or c_["authorized_at"])
    since = (earliest.get("accounting_since") or earliest["authorized_at"]) if earliest else R.timestamp()
    if earliest:
        hist_seconds = dict(earliest["historical_gpu_seconds"])
    else:
        hist_seconds = {"F0": X.gpu_seconds_used("F0"), "F1": X.gpu_seconds_used("F1"), "F2": 0.0, "F3": 0.0}; hist_seconds["total"] = X.gpu_seconds_used()
    files = {rel: R.sha256_file(X.RUN_DIR / rel) for rel in man if (X.RUN_DIR / rel).exists() and not rel.startswith("logs/") and rel not in ("state.json", "ledger/events.jsonl")}
    if revision == 1:
        blk = X.RUN_DIR / RS["allowed_block"]; blk_sha = R.sha256_file(blk); blk_text = blk.read_text().strip()
    else:
        blk = rdir() / "BLOCKED_RESOURCE.archived"; blk_sha = R.sha256_file(blk); blk_text = blk.read_text().strip(); files[RS["dir"] + "/BLOCKED_RESOURCE.archived"] = blk_sha
    auth = {"experiment_id": F["exp_id"], "run_id": X.RUN_ID, "revision": revision, "authorized_at": R.timestamp(), "accounting_since": since, "reason": reason,
            "user_approval": {"research_decision_at": RS["research_decision_at"], "channel": "explicit user approval in the executing session (RESUME_PLAN header: 用户已明确批准续跑)", "scope": "one bounded continuation per the supplementary protocol; not unlimited engineering retries; no relaxed scientific success condition"},
            "plans": {"original": {"path": F["plan_path"], "commit": F["plan_commit"], "content_sha256": F["plan_content_sha256"], "checks": oc}, "resume": {"path": RS["plan_path"], "commit": RS["plan_commit"], "content_sha256": RS["plan_content_sha256"], "checks": pc}},
            "baseline": {"stop_delivery_sha": RS["baseline"], "resume_delivery_sha": RS["delivery_sha"], "executing_head": head, "origin_main": origin},
            "code": {"git_head": head, "origin_main": origin, "research_code_sha256": X.research_code_sha256()["sha256"], "research_code_files": X.research_code_sha256()["files"], "clean": True},
            "historical_evidence": {"files": files, "ledger_n_events": len(ev), "ledger_prefix_sha256": R.sha256_text("\n".join(lines)), "state_history_before": hist, "block": {"name": RS["allowed_block"], "sha256": blk_sha, "text": blk_text},
                                    "snapshot_manifest": str(rdir() / "history_snapshot/manifest.json")},
            "historical_gpu_seconds": {**hist_seconds, "n_gpu_events": len(gpu), "by_stage": {e["stage"]: float(e["gpu_seconds"]) for e in gpu}, "reported_hours_at_stop": round(hist_seconds["total"] / 3600, 4)},
            "remaining_seconds": {"F1": caps["F1"], "F2": caps["F2"], "F3": caps["F3"], "total_cap": caps["total"], "cumulative_remaining_at_authorization": caps["total"] - hist_seconds["total"],
                                  "rule": "stage remaining = min(cap − used since authorization, 6 h − used − reserved later stages); F3's allowance is never borrowed"},
            "allowed_recovery": {"from_state": RS["allowed_from_state"], "block": RS["allowed_block"], "to_state": RS["state_resumed"], "scope": "this run id only; any new STOP / BLOCKED after the resume takes effect immediately"},
            "frozen": {"a0_s42_best_sha256": X.A0_BEST[SEED]["sha256"], "u_init_sha256": bi["init_sha256_new"], "obs_stats_s42_sha256": F["obs_stats_s42_sha256"], "stations_csv_sha256": F["stations_csv_sha256"], "old_meta_s42_best_sha256": F["old_meta_s42_best_sha256"],
                       "innovation_contract": F["innovation_contract"], "parameters": 385204, "steps": 43840, "epochs": 10, "selection": "min EMA composite per full 2021 validation", "verdict_thresholds": {"main_gain_min_pct": F["main_gain_min_pct"], "boot": F["boot"]}},
            "not_authorised": ["A0 retraining", "architecture / loss / data / KNN change", "reading 2008–2017 / 2022 / 2023 numerics", "2024+", "seed 43", "R2", "AIFS forecast / cycling", "META retraining", "warm start from the old buggy REAL", "relaxing any scientific gate or the F3 allowance"],
            "m0_verification_sha256": R.sha256_file(ver_p), "preflight_sha256": R.sha256_file(pre_p) if pre_p.exists() else None, "engineering_fixes_so_far": revision - 1, "consistency": cons}
    R.atomic_json(prev_p, auth)
    if revision == 1:
        os.replace(X.RUN_DIR / RS["allowed_block"], rdir() / "BLOCKED_RESOURCE.archived")                                               # archive (atomic rename), never delete
        files.pop(RS["allowed_block"], None); files[RS["dir"] + "/BLOCKED_RESOURCE.archived"] = blk_sha; auth["historical_evidence"]["files"] = files; R.atomic_json(prev_p, auth)
        X.ledger_add("note", stage="resume-authorized", revision=revision, authorization_sha256=R.sha256_file(prev_p), archived_block_sha256=blk_sha, historical_gpu_seconds=hist_seconds)
        X.set_state(RS["state_resumed"], authorization_sha256=R.sha256_file(prev_p), authorization_revision=revision)
    else:
        X.ledger_add("note", stage="resume-rebound-engineering-fix", revision=revision, authorization_sha256=R.sha256_file(prev_p), reason=reason[:300])
    chk = X.resume_authorization()
    R.atomic_json(rdir() / "resume_preflight.json", {"at": R.timestamp(), "authorization_sha256": R.sha256_file(prev_p), "authorization_checks": chk["_checks"], "m0_verification_sha256": auth["m0_verification_sha256"], "preflight_sha256": auth["preflight_sha256"],
                                                     "state": X.read_state()["state"], "budget": X.resume_budget(), "engineering_fixes_so_far": revision - 1})
    print(json.dumps({"authorized": True, "revision": revision, "state": X.read_state()["state"], "checks": chk["_checks"], "budget": {k: round(v, 1) for k, v in X.resume_budget()["remaining"].items()}, "consistency": cons}, default=str))
    return auth


def authorize_resume_02(reason: str, consistency: str | None) -> dict:
    """FINAL_RESUME_PLAN (resume_02): the LAST authorised continuation.  Only allowed from this baseline's F1_BLOCKED / BLOCKED_RESOURCE (the
    resume_01 resource stop) with F2 / F3 not started; archives the resume_01 block + authorisations + evidence (SHAs, never rewritten); keeps
    the FIRST authorisation's accounting boundary and the frozen historical seconds; the cumulative F1 cap becomes resume_01's exact used +
    900 s (never reset); F2 ≤ 16,200 s, F3 ≤ 1,800 s, total ≤ 21,600 s; binds the v3 consistency record and the engineering-fix-3 record."""
    X.require_run_id(); X.ensure_run_root(); head = R.git_head(); origin = git("rev-parse", "origin/main")
    pc2 = X.resume2_plan_checks(); pc1 = X.resume_plan_checks(); oc = X.plan_checks()
    if not (pc2["ok"] and pc1["ok"] and oc["ok"]):
        raise SystemExit(f"plan checks failed: final {pc2} resume {pc1} original {oc}")
    if X.research_code_dirty():
        raise SystemExit("the executed research code has uncommitted changes — commit (and push) the tree that will execute, then authorize")
    if head != origin:
        raise SystemExit(f"HEAD {head[:12]} != origin/main {origin[:12]}: push the executing tree first (fail-closed)")
    ver_p = rdir() / "m0_verification.json"; pre2_p = rdir2() / "preflight.json"; fix3_p = rdir2() / RS2["engineering_fix_record"]
    if not ver_p.exists() or not json.loads(ver_p.read_text())["ok"]:
        raise SystemExit("M0.1 verification missing or failed — run `verify` first")
    if not pre2_p.exists() or not json.loads(pre2_p.read_text()).get("ok"):
        raise SystemExit("resume_02 preflight missing or failed — run scripts/research_v2_r1b_fix_preflight.py first")
    if not fix3_p.exists():
        raise SystemExit(f"engineering fix record missing: {fix3_p}")
    st = X.read_state(); blocks = sorted(p_.name for p_ in X.RUN_DIR.glob("BLOCKED*") if p_.is_file()); hist = st["history"]
    prev_p = X.resume_authorization_path(); prev = json.loads(prev_p.read_text()) if prev_p.exists() else None
    if prev is None or prev.get("resume_id") == RS2["resume_id"]:
        raise SystemExit("resume_02 requires the resume_01 authorisation in place and has no second edition (the FINAL_RESUME_PLAN authorises one continuation)")
    if st["state"] != RS2["allowed_from_state"] or blocks != [RS2["allowed_block"]]:
        raise SystemExit(f"the only authorised recovery is {RS2['allowed_from_state']} / {RS2['allowed_block']} (the resume_01 resource stop); found {st['state']!r} / {blocks}")
    bt = (X.RUN_DIR / RS2["allowed_block"]).read_text()
    if RS2["block_text_marker"] not in bt:
        raise SystemExit("the active BLOCKED_RESOURCE is not the resume_01 resource stop — refusing")
    if (X.RUN_DIR / "f2/REAL_s42_fix").exists() or (X.RUN_DIR / "f3").exists():
        raise SystemExit("F2 / F3 artefacts already exist — resume_02 only covers the remaining F1 acceptance")
    cons = consistency_record(consistency)
    try:
        from offgrid_da.consistency.guard import require_pass_record
        rec = require_pass_record(cons["record"], repo_root=R.ROOT, quiet=True); cons = {**cons, "require_pass_record_ok": True, "code_fingerprint": rec.get("code_fingerprint"), "tool_version": rec.get("tool_version")}
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"consistency record not valid for the current tree (v3): {e}")
    # ---- archive resume_01 (never rewrite): authorisations, block, evidence with SHAs
    shutil.copy2(prev_p, rdir2() / f"authorization_resume_01_rev{prev['revision']}.json")
    for q in sorted(rdir().glob("authorization_rev*.json")):
        shutil.copy2(q, rdir2() / f"resume_01_{q.name}")
    blk = X.RUN_DIR / RS2["allowed_block"]; blk_sha = R.sha256_file(blk); blk_text = blk.read_text().strip()
    ev_files = {}
    for q in sorted(list((X.RUN_DIR / "f1").glob("smoke_attempt*/*.json")) + list((X.RUN_DIR / "f1").glob("smoke_attempt*/f3/*.json")) + list((X.RUN_DIR / "f1").glob("preflight_cpu/*.json")) + list(rdir().glob("*.json")) + [X.RUN_DIR / "f1/partial_summary.json", X.RUN_DIR / "f1/completion_checks_at_stop.json"]):
        if q.is_file():
            ev_files[str(q.relative_to(X.RUN_DIR))] = R.sha256_file(q)
    R.atomic_json(rdir2() / "resume_01_evidence.json", {"at": R.timestamp(), "resume_id": "resume_01", "stop_state": "F1_BLOCKED / BLOCKED_RESOURCE of 2026-12-25 22:11", "files": ev_files,
                                                       "authorization_sha256_at_stop": R.sha256_file(prev_p), "ledger_events_at_stop": len(X.ledger_events())})
    os.replace(blk, rdir2() / "BLOCKED_RESOURCE.archived")
    # ---- accounting: the boundary NEVER moves; the F1 counter is never reset
    since = prev["accounting_since"]; r1_used = X.gpu_seconds_used("F1", since=since)
    caps = {"F1": r1_used + RS2["f1_remaining_from_authorization"], "F2": RS2["f2_cap"], "F3": RS2["f3_cap"], "total": RS2["total_cap"]}
    ev = X.ledger_events(); lines = (X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines()
    files = dict(prev["historical_evidence"]["files"]); files[RS2["dir"] + "/BLOCKED_RESOURCE.archived"] = blk_sha; files.update(ev_files); files[RS2["dir"] + "/resume_01_evidence.json"] = R.sha256_file(rdir2() / "resume_01_evidence.json")
    auth = {**prev, "revision": int(prev["revision"]) + 1, "authorized_at": R.timestamp(), "accounting_since": since, "resume_id": RS2["resume_id"], "reason": reason,
            "supersedes": {"revision": prev["revision"], "authorization_sha256": R.sha256_file(rdir2() / f"authorization_resume_01_rev{prev['revision']}.json"), "resume_id": "resume_01"},
            "plan2": {"path": RS2["plan_path"], "commit": RS2["plan_commit"], "content_sha256": RS2["plan_content_sha256"], "checks": pc2},
            "user_approval": {**prev.get("user_approval", {}), "final_resume_approval_at": RS2["user_approval_at"], "scope": "ONE last continuation: finish the remaining F1 acceptance → REAL s42 from the original init → F3; no further engineering fix or continuation afterwards"},
            "code": {"git_head": head, "origin_main": origin, "research_code_sha256": X.research_code_sha256()["sha256"], "research_code_files": X.research_code_sha256()["files"], "clean": True},
            "historical_evidence": {"files": files, "ledger_n_events": len(ev), "ledger_prefix_sha256": R.sha256_text("\n".join(lines)), "state_history_before": hist, "block": {"name": RS2["allowed_block"], "sha256": blk_sha, "text": blk_text, "archived_to": RS2["dir"] + "/BLOCKED_RESOURCE.archived"}},
            "historical_gpu_seconds": prev["historical_gpu_seconds"],
            "resume_02": {"resume_01_used_seconds_at_stop": r1_used, "f1_remaining_from_authorization": RS2["f1_remaining_from_authorization"], "engineering_fix_3_sha256": R.sha256_file(fix3_p), "engineering_fixes_resume_01": 2,
                          "engineering_fixes_resume_02": 1, "stop_state_of_resume_01": "F1_BLOCKED / BLOCKED_RESOURCE of 2026-12-25 22:11", "cumulative_f1_cap_rule": "resume_01 exact used since the first authorization + 900 s; never reset by re-issue"},
            "caps": caps, "remaining_seconds": {"F1": RS2["f1_remaining_from_authorization"], "F2": caps["F2"], "F3": caps["F3"], "total_cap": caps["total"], "cumulative_remaining_at_authorization": caps["total"] - X.gpu_seconds_used(),
                                                "rule": "stage remaining = min(cap − used since the FIRST authorization, 6 h − used − reserved later stages); F3's allowance is never borrowed; no re-issue resets any counter"},
            "allowed_recovery": {"from_state": RS2["allowed_from_state"], "block": RS2["allowed_block"], "to_state": RS["state_resumed"], "resume_id": RS2["resume_id"], "scope": "this run id only; one continuation; any new STOP / BLOCKED takes effect immediately"},
            "not_authorised": RS2["not_authorised"], "consistency": cons, "m0_verification_sha256": R.sha256_file(ver_p), "preflight_sha256": R.sha256_file(pre2_p), "engineering_fixes_so_far": 3}
    R.atomic_json(prev_p, auth)
    X.ledger_add("note", stage="resume-02-authorized", revision=auth["revision"], authorization_sha256=R.sha256_file(prev_p), archived_block_sha256=blk_sha, resume_01_used_seconds_at_stop=round(r1_used, 1), caps=caps)
    X.set_state(RS["state_resumed"], resume_id=RS2["resume_id"], authorization_sha256=R.sha256_file(prev_p), authorization_revision=auth["revision"])
    chk = X.resume_authorization()
    R.atomic_json(rdir2() / "resume_preflight.json", {"at": R.timestamp(), "authorization_sha256": R.sha256_file(prev_p), "authorization_checks": chk["_checks"], "m0_verification_sha256": auth["m0_verification_sha256"], "preflight_sha256": auth["preflight_sha256"],
                                                     "state": X.read_state()["state"], "budget": X.resume_budget(), "resume_01_used_seconds_at_stop": r1_used})
    print(json.dumps({"authorized": True, "resume_id": RS2["resume_id"], "revision": auth["revision"], "state": X.read_state()["state"], "checks": chk["_checks"], "resume_01_used_s": round(r1_used, 1), "caps": caps,
                      "remaining": {k: round(v, 1) for k, v in X.resume_budget()["remaining"].items()}, "consistency": cons}, default=str))
    return auth


def authorize_resume_03(reason: str, consistency: str | None, complete: bool = False) -> dict:
    """GPU_FINAL_EXECUTION_PLAN (resume_03) — ONE rev5 authorisation with two states.

    diagnostic (default): from this baseline's F1_BLOCKED / BLOCKED_F1 (the resume_02 bench stop: the standalone bench lacked its two cost inputs) with
    F2 / F3 not started; archives the resume_02 block + authorisation + evidence (SHAs, never rewritten); the caps are rev4's verbatim (F1 counter
    never reset; boundary = the FIRST authorisation); NO consistency claim (the changed tree has no PASS record yet) → the F1 bench phase only, on the
    pinned GPU, labelled unchecked.  The M0.1 verification (148/148 gate, shard ledger, pinned originals) is re-used sha-bound from resume_01; the
    code-identity proof of the numeric paths is re-checked with git only (no historical CPU preflight is re-run, none is required).

    complete (--complete): after the formal consistency gate bound the pinned-GPU bench evidence → ``mode: formal`` with the PASS record; the ledger
    prefix grows to include the bench events (never shrinks); close / F2 / F3 require this state."""
    X.require_run_id(); X.ensure_run_root(); head = R.git_head(); origin = git("rev-parse", "origin/main")
    pc3 = X.resume3_plan_checks(); pc2 = X.resume2_plan_checks(); pc1 = X.resume_plan_checks(); oc = X.plan_checks()
    if not (pc3["ok"] and pc2["ok"] and pc1["ok"] and oc["ok"]):
        raise SystemExit(f"plan checks failed: resume_03 {pc3} final {pc2} resume {pc1} original {oc}")
    if X.research_code_dirty():
        raise SystemExit("the executed research code has uncommitted changes — commit (and push) the tree that will execute, then authorize")
    if head != origin:
        raise SystemExit(f"HEAD {head[:12]} != origin/main {origin[:12]}: push the executing tree first (fail-closed)")
    ver_p = rdir() / "m0_verification.json"; fix4_p = rdir3() / RS3["engineering_fix_record"]
    if not ver_p.exists() or not json.loads(ver_p.read_text())["ok"]:
        raise SystemExit("M0.1 verification (re-used from resume_01, sha-bound in every authorisation) missing or failed")
    if not fix4_p.exists():
        raise SystemExit(f"engineering fix #4 record missing: {fix4_p}")
    rp = reuse_proof()
    if not rp["ok"]:
        raise SystemExit("the numeric paths (obs / base / data / binding / fixref) are no longer byte-identical since the F1 equivalence / sensitivity evidence — the F1 evidence cannot be re-used")
    st = X.read_state(); blocks = sorted(p_.name for p_ in X.RUN_DIR.glob("BLOCKED*") if p_.is_file()); hist = st["history"]
    prev_p = X.resume_authorization_path(); prev = json.loads(prev_p.read_text()) if prev_p.exists() else None
    d3 = rdir3(); code = {"git_head": head, "origin_main": origin, "research_code_sha256": X.research_code_sha256()["sha256"], "research_code_files": X.research_code_sha256()["files"], "clean": True}
    if not complete:
        if prev is None or prev.get("resume_id") != RS2["resume_id"]:
            raise SystemExit("resume_03 requires the resume_02 authorisation (rev4) in place and has no second diagnostic edition (after the formal gate use --resume-03 --complete)")
        if st["state"] != RS3["allowed_from_state"] or blocks != [RS3["allowed_block"]]:
            raise SystemExit(f"the only authorised recovery is {RS3['allowed_from_state']} / {RS3['allowed_block']} (the resume_02 bench stop); found {st['state']!r} / {blocks}")
        bt = (X.RUN_DIR / RS3["allowed_block"]).read_text()
        if RS3["block_text_marker"] not in bt:
            raise SystemExit("the active BLOCKED_F1 is not the resume_02 bench stop — refusing")
        if (X.RUN_DIR / "f2/REAL_s42_fix").exists() or (X.RUN_DIR / "f3").exists() or (X.RUN_DIR / "f1/resource_bench.json").exists():
            raise SystemExit("F1 bench / F2 / F3 artefacts already exist — resume_03 only covers the missing bench cost inputs and the formal close")
        bad = [rel for rel, sha in prev["historical_evidence"]["files"].items() if not (X.RUN_DIR / rel).exists() or R.sha256_file(X.RUN_DIR / rel) != sha]
        if bad:
            raise SystemExit(f"historical evidence bound by rev4 changed: {bad[:5]}")
        # ---- archive resume_02 (never rewrite): authorisation, block, evidence with SHAs
        shutil.copy2(prev_p, d3 / f"authorization_resume_02_rev{prev['revision']}.json")
        blk = X.RUN_DIR / RS3["allowed_block"]; blk_sha = R.sha256_file(blk); blk_text = blk.read_text().strip()
        ev_files = {}
        for q in sorted(list((X.RUN_DIR / "f1").glob("*.json")) + list((X.RUN_DIR / "f1/smoke").glob("*.json")) + list((X.RUN_DIR / "f1/run1_replay_double_count").glob("*.json")) + list(rdir2().glob("*.json"))):
            if q.is_file() and q.name != "ready.json":
                ev_files[str(q.relative_to(X.RUN_DIR))] = R.sha256_file(q)
        R.atomic_json(d3 / "resume_02_evidence.json", {"at": R.timestamp(), "resume_id": RS2["resume_id"], "stop_state": "F1_BLOCKED / BLOCKED_F1 of 2026-12-26 00:32", "files": ev_files,
                                                        "authorization_sha256_at_stop": R.sha256_file(prev_p), "ledger_events_at_stop": len(X.ledger_events()),
                                                        "passed_in_resume_02": ["short GPU check after spawn (bitwise)", "xc-dump 288 lossless", "independent statistics bitwise vs locked", "META full 1,460 replay META_REUSE_VERIFIED (bitwise)", "held-out true-station identity audit ok"],
                                                        "not_completed": ["resource bench projection (two None cost inputs)", "close / ready"]})
        os.replace(blk, d3 / "BLOCKED_F1.archived")
        # ---- accounting: the boundary NEVER moves; the F1 counter is never reset; the caps are rev4's verbatim
        since = prev["accounting_since"]; r2_used = X.gpu_seconds_used("F1", since=since); caps = dict(prev["caps"])
        ev = X.ledger_events(); lines = (X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines()
        files = dict(prev["historical_evidence"]["files"]); files[RS3["dir"] + "/BLOCKED_F1.archived"] = blk_sha; files.update(ev_files); files[RS3["dir"] + "/resume_02_evidence.json"] = R.sha256_file(d3 / "resume_02_evidence.json")
        files[RS3["dir"] + "/authorization_resume_02_rev" + str(prev["revision"]) + ".json"] = R.sha256_file(d3 / f"authorization_resume_02_rev{prev['revision']}.json")
        auth = {**prev, "revision": int(prev["revision"]) + 1, "authorized_at": R.timestamp(), "accounting_since": since, "resume_id": RS3["resume_id"], "mode": "diagnostic", "reason": reason,
                "supersedes": {"revision": prev["revision"], "authorization_sha256": R.sha256_file(d3 / f"authorization_resume_02_rev{prev['revision']}.json"), "resume_id": RS2["resume_id"]},
                "plan3": {"path": RS3["plan_path"], "commit": RS3["plan_commit"], "content_sha256": RS3["plan_content_sha256"], "checks": pc3},
                "user_approval": {**prev.get("user_approval", {}), "resume_03_approval_at": RS3["user_approval_at"], "scope": "minimal closeout: fix the standalone bench's two cost inputs → F1 close → REAL s42 from the original init → F3; no new acceptance layer, no further engineering fix, no counter reset"},
                "code": code,
                "historical_evidence": {"files": files, "ledger_n_events": len(ev), "ledger_prefix_sha256": R.sha256_text("\n".join(lines)), "state_history_before": hist,
                                        "block": {"name": RS3["allowed_block"], "sha256": blk_sha, "text": blk_text, "archived_to": RS3["dir"] + "/BLOCKED_F1.archived"}},
                "historical_gpu_seconds": prev["historical_gpu_seconds"],
                "resume_03": {"resume_02_used_seconds_at_stop": r2_used, "rev4_caps": dict(prev["caps"]), "engineering_fix_4_sha256": R.sha256_file(fix4_p), "engineering_fixes_resume_03": 1,
                              "stop_state_of_resume_02": "F1_BLOCKED / BLOCKED_F1 of 2026-12-26 00:32", "f1_remaining_rule": "rev4 cap − used since the FIRST authorization; never reset by this re-issue",
                              "numeric_path_reuse_proof_git_only": {f: {k: v for k, v in rp["files"][f].items() if k in ("byte_identical", "changed_lines", "only_inside_PreparedSource_class", "only_inside_Trainer_class", "only_STATES_lines_and_appended_resume_section")} for f in rp["files"]}},
                "caps": caps, "remaining_seconds": {"F1": caps["F1"] - r2_used, "F2": caps["F2"], "F3": caps["F3"], "total_cap": caps["total"], "cumulative_remaining_at_authorization": caps["total"] - X.gpu_seconds_used(),
                                                    "rule": "stage remaining = min(cap − used since the FIRST authorization, 6 h − used − reserved later stages); F3's allowance is never borrowed; no re-issue resets any counter"},
                "allowed_recovery": {"from_state": RS3["allowed_from_state"], "block": RS3["allowed_block"], "to_state": RS["state_resumed"], "resume_id": RS3["resume_id"],
                                     "scope": "this run id only; diagnostic = the F1 bench only (no PASS claim, no ready); formal = close / F2 / F3 after the gate bound the bench evidence; any new STOP / BLOCKED takes effect immediately"},
                "not_authorised": RS3["not_authorised"], "consistency": None, "m0_verification_sha256": R.sha256_file(ver_p), "preflight_sha256": None, "engineering_fixes_so_far": 4}
        R.atomic_json(prev_p, auth)
        X.ledger_add("note", stage="resume-03-authorized-diagnostic", revision=auth["revision"], authorization_sha256=R.sha256_file(prev_p), archived_block_sha256=blk_sha, resume_02_used_seconds_at_stop=round(r2_used, 1), caps=caps, mode="diagnostic")
        X.set_state(RS["state_resumed"], resume_id=RS3["resume_id"], authorization_sha256=R.sha256_file(prev_p), authorization_revision=auth["revision"], authorization_mode="diagnostic")
        chk = X.resume_authorization()
        R.atomic_json(d3 / "resume_authorization_checks.json", {"at": R.timestamp(), "mode": "diagnostic", "authorization_sha256": R.sha256_file(prev_p), "authorization_checks": chk["_checks"], "m0_verification_sha256": auth["m0_verification_sha256"],
                                                                "state": X.read_state()["state"], "budget": X.resume_budget(), "resume_02_used_seconds_at_stop": r2_used})
        print(json.dumps({"authorized": True, "resume_id": RS3["resume_id"], "mode": "diagnostic", "revision": auth["revision"], "state": X.read_state()["state"], "checks": chk["_checks"], "resume_02_used_s": round(r2_used, 1), "caps": caps,
                          "remaining": {k: round(v, 1) for k, v in X.resume_budget()["remaining"].items()}}, default=str))
        return auth
    # ---- complete: the diagnostic rev5 → the formal rev5 (the formal consistency gate bound the pinned-GPU bench evidence)
    if prev is None or prev.get("resume_id") != RS3["resume_id"] or prev.get("mode") != "diagnostic":
        raise SystemExit("--complete requires the resume_03 authorisation in its diagnostic state (rev5, mode diagnostic)")
    if st["state"] != RS["state_resumed"] or blocks:
        raise SystemExit(f"--complete requires {RS['state_resumed']} with no active block; found {st['state']!r} / {blocks}")
    rb_p = X.RUN_DIR / "f1/resource_bench.json"; rb = json.loads(rb_p.read_text()) if rb_p.exists() else {}
    if not (rb.get("ok") and (rb.get("cost_provenance") or {}).get("ok") and rb.get("steps") == 128):
        raise SystemExit("the standalone bench has not produced an ok 128-step resource_bench.json with a complete cost provenance — run the F1 bench (diagnostic) first")
    cons = consistency_record(consistency)
    try:
        from offgrid_da.consistency.guard import require_pass_record
        rec = require_pass_record(cons["record"], repo_root=R.ROOT, quiet=True, require_gpu_evidence=True)
        if not rec.get("gpu_evidence"):
            raise SystemExit("the PASS record carries no pinned-GPU evidence — re-run the gate with --gpu-evidence <bench evidence>:r1b_fix_bench")
        cons = {**cons, "require_pass_record_ok": True, "code_fingerprint": rec.get("code_fingerprint"), "tool_version": rec.get("tool_version"), "gpu_evidence": rec.get("gpu_evidence"), "gpu_code_touched": rec.get("gpu_code_touched")}
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"consistency record not valid for the current tree: {e}")
    bench_files = {str(q.relative_to(X.RUN_DIR)): R.sha256_file(q) for q in sorted(d3.glob("bench_evidence/**/*")) if q.is_file()}
    shutil.copy2(prev_p, d3 / "authorization_rev5_diagnostic.json")
    ev = X.ledger_events(); lines = (X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines()
    files = dict(prev["historical_evidence"]["files"]); files["f1/resource_bench.json"] = R.sha256_file(rb_p); files.update(bench_files)
    auth = {**prev, "completed_at": R.timestamp(), "mode": "formal", "reason": reason or prev.get("reason"), "consistency": cons, "code": code,
            "historical_evidence": {**prev["historical_evidence"], "files": files, "ledger_n_events": len(ev), "ledger_prefix_sha256": R.sha256_text("\n".join(lines)), "diagnostic_ledger_n_events": prev["historical_evidence"]["ledger_n_events"]},
            "resume_03": {**prev["resume_03"], "formal_completed_at": R.timestamp(), "bench_evidence_sha256": files["f1/resource_bench.json"], "gpu_evidence": [e.get("path") for e in rec.get("gpu_evidence") or []]},
            "allowed_recovery": {**prev["allowed_recovery"], "scope": "this run id only; formal: close / F2 / F3 under the PASS record that bound the bench evidence; any new STOP / BLOCKED takes effect immediately"}}
    R.atomic_json(prev_p, auth)
    X.ledger_add("note", stage="resume-03-completed-formal", revision=auth["revision"], authorization_sha256=R.sha256_file(prev_p), consistency=cons["record"], consistency_sha256=cons["sha256"], bench_evidence_sha256=files["f1/resource_bench.json"], mode="formal")
    chk = X.resume_authorization()
    R.atomic_json(d3 / "resume_authorization_checks.json", {"at": R.timestamp(), "mode": "formal", "authorization_sha256": R.sha256_file(prev_p), "authorization_checks": chk["_checks"], "m0_verification_sha256": auth["m0_verification_sha256"],
                                                            "state": X.read_state()["state"], "budget": X.resume_budget(), "consistency": cons, "resume_02_used_seconds_at_stop": prev["resume_03"]["resume_02_used_seconds_at_stop"]})
    print(json.dumps({"authorized": True, "resume_id": RS3["resume_id"], "mode": "formal", "revision": auth["revision"], "state": X.read_state()["state"], "checks": chk["_checks"], "consistency": {k: cons.get(k) for k in ("record", "sha256", "require_pass_record_ok", "gpu_evidence")},
                      "remaining": {k: round(v, 1) for k, v in X.resume_budget()["remaining"].items()}}, default=str))
    return auth


# ---------------------------------------------------------------------------------------------- rev6 — decision-only closeout (REV6_DECISION_CLOSEOUT_PLAN §2–§3)
def strata_t2m_rmse_from_pooled_sse(fin: dict, sk: str, k: str) -> float:
    """The stratum T2M RMSE exactly as ``decide()`` now computes it: the pooled (82,) SSE of the stratum, channel ``MT.IDX['2t']``, over the stratum's
    own cos-lat denominator, square root last (plan §2: same denominator, same unit)."""
    from offgrid_da.research_v2 import metrics as MT
    sse = np.asarray(fin["strata_sse"][sk][k], dtype=np.float64); den = float(fin["strata_den"][sk])
    if sse.shape != (82,) or not (den > 0 and math.isfinite(den)):
        raise ValueError(f"strata_sse[{sk}][{k}] must be the pooled (82,) SSE with a positive finite denominator — got {sse.shape} / {den}")
    return float(np.sqrt(sse[MT.IDX["2t"]] / den))


def verify_strata_pooling(fin: dict, per: list[dict]) -> dict:
    """Independent recomputation (plan §2): pool the per-cycle stratum SSE of channel 2 from ``final_s42.jsonl`` and compare with the accumulated
    ``strata_sse`` of ``final_s42.json`` for EVERY stratum × arm; the T2M RMSE from both paths must agree.  Returns ok + the worst deviation."""
    from offgrid_da.research_v2 import metrics as MT
    i2t = MT.IDX["2t"]; out = {"n_strata": len(fin["strata_sse"]), "n_arms": None, "shape_82_all": True, "denominators_positive": True, "max_abs_sse_diff": 0.0, "max_rel_rmse_diff": 0.0, "ok": False}
    for sk, arms in fin["strata_sse"].items():
        den = float(fin["strata_den"][sk]); out["denominators_positive"] &= bool(den > 0 and math.isfinite(den)); out["n_arms"] = len(arms)
        for k, sse in arms.items():
            a = np.asarray(sse, dtype=np.float64); out["shape_82_all"] &= a.shape == (82,)
            if a.shape != (82,) or not out["denominators_positive"]:
                continue                                                                                                                   # not the (82,) contract / no positive denominator → reported, never computed
            pooled = np.asarray([r["strata"][sk][k] for r in per], dtype=np.float64).sum(0)
            out["max_abs_sse_diff"] = max(out["max_abs_sse_diff"], float(np.max(np.abs(a - pooled))))
            r1 = float(np.sqrt(a[i2t] / den)); r2 = float(np.sqrt(pooled[i2t] / den)); out["max_rel_rmse_diff"] = max(out["max_rel_rmse_diff"], abs(r1 - r2) / max(r1, 1e-30))
    out["ok"] = bool(out["shape_82_all"] and out["denominators_positive"] and out["max_abs_sse_diff"] <= 1e-6 * max(1.0, float(np.max([np.abs(np.asarray(v)).max() for arms in fin["strata_sse"].values() for v in arms.values()]))) and out["max_rel_rmse_diff"] <= 1e-9)
    return out


def code_diff_proof() -> dict:
    """Plan §3: the training / GPU-final computation paths are byte-identical since the rev5 executing commit; the F3 / F2 / F1 entry scripts
    differ from it ONLY where rev6 is allowed to touch them (the one stratum-index line inside ``decide()`` and the decision-only refusals /
    binding in the pre-check functions); ``common.py`` / ``resume.py`` carry the rev6 wiring only."""
    ex = RS6["executing_commit_rev5"]; out = {"executing_commit_rev5": ex, "byte_identical": {}, "scripts": {}}
    numeric = [f"src/offgrid_da/research_v2/r1b/{f}" for f in ("obs.py", "base.py", "data.py", "binding.py", "fixref.py", "model.py", "train.py")] + \
              ["src/offgrid_da/research_v2/metrics.py", "src/offgrid_da/research_v2/stats.py", "src/offgrid_da/research_v2/common.py", "src/offgrid_da/dataset_v1/operator.py", "src/offgrid_da/dataset_v1/metar_view.py", "scripts/launch_guarded.py", "scripts/consistency_check.py", "src/offgrid_da/consistency/guard.py"]
    for f in numeric:
        out["byte_identical"][f] = git("diff", f"{ex}..HEAD", "--", f) == ""
    # score.py: every hunk inside decide() / f3_precheck() / main(); exactly one removed line carrying the wrong index and one added line carrying the repaired index
    path = "scripts/research_v2_r1b_fix_score.py"; d = git("diff", f"{ex}..HEAD", "--", path); old_src = git("show", f"{ex}:{path}")
    spans = [_line_span(old_src, "def decide(", "\ndef f3_precheck("), _line_span(old_src, "def f3_precheck(", "\ndef main() -> int:"), (_line_span(old_src, "def main() -> int:", None)[0], old_src.count("\n") + 2)]   # the last span runs to the end of the file (trailing context)
    hunks = _hunk_ranges(path, ex); removed = [l[1:] for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]; added = [l[1:] for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")]
    out["scripts"][path] = {"changed_lines": len(removed) + len(added), "hunks_old_side": hunks, "allowed_old_spans": spans, "only_inside_decide_precheck_main": bool(hunks) and all(any(a0 <= a and b_ <= a1 + 1 for a0, a1 in spans) for a, b_, _, _ in hunks),
                            "wrong_index_removed_once": sum("[:, 2]" in l for l in removed) == 1 and sum("[:, 2]" in l for l in added) == 0, "repaired_index_added_once": sum('[MT.IDX["2t"]]' in l for l in added) == 1,
                            "removed": [l.strip()[:160] for l in removed], "added": [l.strip()[:160] for l in added]}   # display truncated; the counts above use the full lines
    ok = out["scripts"][path]["only_inside_decide_precheck_main"] and out["scripts"][path]["wrong_index_removed_once"] and out["scripts"][path]["repaired_index_added_once"]
    # train.py / audit.py: only decision-only refusal lines
    for path, marker in (("scripts/research_v2_r1b_fix_train.py", "refuse_decision_scope"), ("scripts/research_v2_r1b_fix_audit.py", "refuse_decision_scope")):
        d = git("diff", f"{ex}..HEAD", "--", path); removed = [l[1:].strip() for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]; added = [l[1:].strip() for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")]
        out["scripts"][path] = {"removed": len(removed), "added": added, "only_decision_only_refusals": bool(added) and not [l for l in removed if "require_formal_authorization" not in l] and all(marker in l for l in added)}
        ok = ok and out["scripts"][path]["only_decision_only_refusals"]
    out["ok"] = bool(all(out["byte_identical"].values()) and ok)
    return out


def authorize_resume_06(reason: str, consistency: str | None) -> dict:
    """REV6_DECISION_CLOSEOUT_PLAN: the decision-only closeout.  Recoverable ONLY from this baseline's ``F2_REAL_S42_FIX_DONE + BLOCKED_F3`` whose block
    text names the exact L272 IndexError; F1 (ready), F2 (43,840 steps + pair) and F3 ``final`` (1,460 × 6 arms, bitwise reproduction, not smoke /
    stand-in) must be complete and unchanged.  The rev5 authorisation, the original F1 certificate and every F2 / F3 artefact are archived read-only
    with SHAs; the caps, the FIRST accounting boundary, the ledger prefix and the spent seconds are inherited verbatim (nothing is re-issued); the
    new PASS record of the repaired tree is bound; ``gpu_seconds_added_by_rev6`` is pinned to 0 and re-verified by every later entry."""
    X.require_run_id(); X.ensure_run_root(); head = R.git_head(); origin = git("rev-parse", "origin/main")
    plans = {"resume_06": X.resume6_plan_checks(), "resume_03": X.resume3_plan_checks(), "resume_02": X.resume2_plan_checks(), "resume_01": X.resume_plan_checks(), "original": X.plan_checks()}
    if not all(p["ok"] for p in plans.values()):
        raise SystemExit(f"plan checks failed: {plans}")
    if X.research_code_dirty():
        raise SystemExit("the executed research code has uncommitted changes — commit (and push) the tree that will execute, then authorize")
    if head != origin:
        raise SystemExit(f"HEAD {head[:12]} != origin/main {origin[:12]}: push the executing tree first (fail-closed)")
    ver_p = rdir() / "m0_verification.json"; fix5_p = rdir6() / RS6["fix_record"]
    if not ver_p.exists() or not json.loads(ver_p.read_text())["ok"]:
        raise SystemExit("M0.1 verification (re-used, sha-bound since resume_01) missing or failed")
    if not fix5_p.exists():
        raise SystemExit(f"engineering fix #5 record missing: {fix5_p}")
    st = X.read_state(); blocks = sorted(p_.name for p_ in X.RUN_DIR.glob("BLOCKED*") if p_.is_file()); hist = st["history"]
    prev_p = X.resume_authorization_path(); prev = json.loads(prev_p.read_text()) if prev_p.exists() else None
    if prev is None or prev.get("resume_id") != RS3["resume_id"] or prev.get("mode") != "formal" or prev.get("revision") != 5:
        raise SystemExit("rev6 requires the resume_03 rev5 formal authorisation in place (the F1 / F2 / F3 facts) and has no second edition")
    if st["state"] != RS6["allowed_from_state"] or blocks != [RS6["allowed_block"]]:
        raise SystemExit(f"the only authorised recovery is {RS6['allowed_from_state']} / {RS6['allowed_block']} (the L272 decide stop); found {st['state']!r} / {blocks}")
    bt = (X.RUN_DIR / RS6["allowed_block"]).read_text()
    if not all(m in bt for m in RS6["block_text_markers"]):
        raise SystemExit("the active BLOCKED_F3 is not the L272 decide stop — refusing")
    # ---- F1 / F2 / F3 complete, unchanged, not smoke / stand-in (metadata of the saved artefacts only; no raw numerics are opened)
    from offgrid_da.research_v2 import metrics as MT
    ready = json.loads((X.RUN_DIR / "f1/ready.json").read_text()); f2res = json.loads((X.RUN_DIR / "f2/REAL_s42_fix/result.json").read_text()); pair = json.loads((X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json").read_text())
    fin = json.loads((X.RUN_DIR / "f3/final_s42.json").read_text()); held = json.loads((X.RUN_DIR / "f3/heldout_s42.json").read_text()); per = _read_jsonl(X.RUN_DIR / "f3/final_s42.jsonl")
    if not (ready.get("ok") and all(v is True or v == "META_REUSE_VERIFIED" for v in ready["checks"].values())):
        raise SystemExit("F1 ready.json is not ok — rev6 inherits a complete F1 gate only")
    if not (f2res.get("steps") == X.R1B["max_updates"] and f2res.get("checks", {}).get("ok") and pair.get("ok") and f2res.get("order_sha256_identical_to_old_META_s42") and f2res.get("init_identical_to_old_arms")):
        raise SystemExit("F2 is not complete / verified (43,840 steps, final checks, pair) — rev6 inherits a complete F2 only")
    if not (fin.get("cycles") == X.R1B["val_cycles"] and fin.get("stand_in") is False and not fin.get("limit") and all(v is True for v in fin["selected_records_reproduced_bitwise"].values()) and fin["checkpoints"]["META_ema"].get("plan_sha_ok")):
        raise SystemExit("F3 final is not a complete formal scoring (1,460 cycles, not stand-in, not limited, bitwise reproduction) — rev6 inherits the complete F3 final only")
    if not (held["roster"]["n_unique_heldout_names_reporting_2021"] == 1084 and held["roster"]["per_variable"]["T2M"] == 1083 and held["roster"]["subset_of_frozen_1137"] and not held["identity"]["time_mismatches"] and not held["identity"]["context_heldout_name_overlaps"] and not held["identity"]["heldout_roles_not_in_frozen_list"]):
        raise SystemExit("the held-out TRUE-station identity anchor (1,084 / 1,137; T2M 1,083) is not intact in the saved scoring")
    ids = [r["sample_id"] for r in per]; old_ids = {json.loads(l)["sample_id"] for l in (OLD / "b3/META_s42/per_cycle_val_selected.jsonl").read_text().splitlines() if l.strip()}; f2_ids = {json.loads(l)["sample_id"] for l in (X.RUN_DIR / "f2/REAL_s42_fix/per_cycle_val_selected.jsonl").read_text().splitlines() if l.strip()}
    calendar = {"n_records": len(per), "unique_ids": len(set(ids)), "equal_old_META_selected_ids": set(ids) == old_ids, "equal_F2_selected_ids": set(ids) == f2_ids, "same_denominator_every_cycle": all(float(r["den"]) == float(MT.DEN_UNIT) for r in per) and abs(float(fin["den"]) - X.R1B["val_cycles"] * float(MT.DEN_UNIT)) <= 1e-6}
    if not (calendar["n_records"] == calendar["unique_ids"] == X.R1B["val_cycles"] and calendar["equal_old_META_selected_ids"] and calendar["equal_F2_selected_ids"] and calendar["same_denominator_every_cycle"]):
        raise SystemExit(f"the saved F3 scoring is not the complete 2021 calendar with one denominator: {calendar}")
    pool = verify_strata_pooling(fin, per)
    if not pool["ok"]:
        raise SystemExit(f"strata pooling verification failed (accumulated vs per-cycle recomputation): {pool}")
    cdp = code_diff_proof()
    if not cdp["ok"]:
        raise SystemExit(f"the code diff since the rev5 executing commit is not confined to the authorised change: {cdp}")
    manifest = {rel: {"expected": sha, "actual": R.sha256_file(X.RUN_DIR / rel)} for rel, sha in RS6["manifest_expectations"].items()}
    if any(m["expected"] != m["actual"] for m in manifest.values()):
        raise SystemExit(f"MANIFEST anchors of the plan do not match the HDD artefacts: {manifest}")
    va, _ = version_audit()
    frozen = {"version_audit_ok": va["ok"], "seal_2023_current_points_to_successor": va["seal_2023"]["current_points_to_successor"], "seal_open_exists": va["seal_2023"]["OPEN_exists"],
              "a0_s42_best": R.sha256_file(X.A0_BEST[SEED]["path"]) == X.A0_BEST[SEED]["sha256"], "old_meta_s42_best": R.sha256_file(OLD / "b3/META_s42/best.pt") == F["old_meta_s42_best_sha256"],
              "old_r1b_root_unchanged": all(R.sha256_file(OLD / "b4" / n) == s for n, s in json.loads((OLD / "b4/completion_checks.json").read_text())["b4_artefact_sha256"].items())}
    if not (va["ok"] and frozen["a0_s42_best"] and frozen["old_meta_s42_best"] and frozen["old_r1b_root_unchanged"] and not frozen["seal_open_exists"]):
        raise SystemExit(f"frozen chain / seal verification failed: {frozen}")
    bad = [rel for rel, sha in prev["historical_evidence"]["files"].items() if not (X.RUN_DIR / rel).exists() or R.sha256_file(X.RUN_DIR / rel) != sha]
    if bad:
        raise SystemExit(f"historical evidence bound by rev5 changed: {bad[:5]}")
    cons = consistency_record(consistency)
    try:
        from offgrid_da.consistency.guard import require_pass_record
        rec = require_pass_record(cons["record"], repo_root=R.ROOT, quiet=True)
        cons = {**cons, "require_pass_record_ok": True, "code_fingerprint": rec.get("code_fingerprint"), "tool_version": rec.get("tool_version"), "gpu_code_touched": rec.get("gpu_code_touched"), "gpu_evidence": rec.get("gpu_evidence") or []}
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"consistency record not valid for the current tree: {e}")
    # ---- archive rev5 + the L272 block + the original F1 certificate (never rewrite)
    d6 = rdir6(); shutil.copy2(prev_p, d6 / "authorization_resume_03_rev5_formal.json"); shutil.copy2(X.RUN_DIR / "f1/ready.json", d6 / "ready_rev5_original.json")
    blk = X.RUN_DIR / RS6["allowed_block"]; blk_sha = R.sha256_file(blk); blk_text = blk.read_text().strip(); os.replace(blk, d6 / "BLOCKED_F3.archived")
    ev_files = {}
    for q in sorted(list((X.RUN_DIR / "f2").glob("*.json")) + list((X.RUN_DIR / "f2/REAL_s42_fix").glob("*.json")) + list((X.RUN_DIR / "f2/REAL_s42_fix").glob("*.jsonl")) + list((X.RUN_DIR / "f3").glob("*.json")) + list((X.RUN_DIR / "f3").glob("*.jsonl")) + [X.RUN_DIR / "f1/ready.json"] + list(rdir3().glob("*.json")) + list((X.RUN_DIR / "logs/resume_03").glob("*.log"))):
        if q.is_file():
            ev_files[str(q.relative_to(X.RUN_DIR))] = R.sha256_file(q)
    R.atomic_json(d6 / "rev5_evidence.json", {"at": R.timestamp(), "resume_id": RS3["resume_id"], "stop_state": "F2_REAL_S42_FIX_DONE + BLOCKED_F3 of 2026-12-26 06:06", "files": ev_files, "authorization_sha256_at_stop": R.sha256_file(prev_p),
                                                "ledger_events_at_stop": len(X.ledger_events()), "completed_under_rev5": ["F1 close 18/18 → F1_READY_FOR_S42", "F2 REAL_s42_fix 43,840 steps + final checks + pair", "F3 final 1,460 × 6 arms (bitwise reproduction)"],
                                                "not_completed_under_rev5": ["decide() — IndexError at L272 (strata-table export)"]})
    # ---- accounting: the boundary, the caps, the ledger prefix and the spent seconds are inherited verbatim — nothing is re-issued
    since = prev["accounting_since"]; caps = dict(prev["caps"])
    spent = {"F1_since_first_authorization": X.gpu_seconds_used("F1", since=since), "F2": X.gpu_seconds_used("F2"), "F3": X.gpu_seconds_used("F3"), "total": X.gpu_seconds_used()}
    ev = X.ledger_events(); lines = (X.RUN_DIR / "ledger/events.jsonl").read_text().splitlines()
    files = dict(prev["historical_evidence"]["files"]); files.update(ev_files)
    for rel in (RS6["dir"] + "/BLOCKED_F3.archived", RS6["dir"] + "/authorization_resume_03_rev5_formal.json", RS6["dir"] + "/ready_rev5_original.json", RS6["dir"] + "/rev5_evidence.json", RS6["dir"] + "/" + RS6["fix_record"]):
        files[rel] = R.sha256_file(X.RUN_DIR / rel)
    auth = {**prev, "revision": 6, "authorized_at": R.timestamp(), "accounting_since": since, "resume_id": RS6["resume_id"], "mode": "formal", "scope": RS6["scope"], "reason": reason,
            "supersedes": {"revision": prev["revision"], "authorization_sha256": R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json"), "resume_id": RS3["resume_id"]},
            "plan6": {"path": RS6["plan_path"], "commit": RS6["plan_commit"], "content_sha256": RS6["plan_content_sha256"], "checks": plans["resume_06"]},
            "user_approval": {**prev.get("user_approval", {}), "rev6_approval_at": RS6["user_approval_at"], "scope": "decision-only closeout: the one L272 index repair + the rev6 binding; CPU statistics on the EXISTING F3 scoring; zero GPU seconds; no re-training / re-scoring / new experiment"},
            "code": {"git_head": head, "origin_main": origin, "research_code_sha256": X.research_code_sha256()["sha256"], "research_code_files": X.research_code_sha256()["files"], "clean": True},
            "historical_evidence": {"files": files, "ledger_n_events": len(ev), "ledger_prefix_sha256": R.sha256_text("\n".join(lines)), "state_history_before": hist,
                                    "block": {"name": RS6["allowed_block"], "sha256": blk_sha, "text": blk_text, "archived_to": RS6["dir"] + "/BLOCKED_F3.archived"}},
            "historical_gpu_seconds": prev["historical_gpu_seconds"],
            "resume_06": {"rev5_authorization_sha256": R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json"), "rev5_ready_sha256": R.sha256_file(X.RUN_DIR / "f1/ready.json"), "rev5_consistency": {k: (prev.get("consistency") or {}).get(k) for k in ("record", "sha256")},
                          "caps_inherited": caps, "spent_seconds_at_rev6": spent, "gpu_seconds_added_by_rev6": 0.0, "fix_5_sha256": R.sha256_file(fix5_p), "allowed_entry": RS6["allowed_entry"],
                          "strata_pooling_verification": pool, "code_diff_proof": cdp, "manifest_anchors": manifest, "calendar_and_denominator": calendar, "heldout_identity_anchor": {"n_true_stations": held["roster"]["n_unique_heldout_names_reporting_2021"], "T2M": held["roster"]["per_variable"]["T2M"]},
                          "frozen_chain": frozen, "stop_state_of_resume_03": "F2_REAL_S42_FIX_DONE + BLOCKED_F3 of 2026-12-26 06:06"},
            "caps": caps, "remaining_seconds": {"F1": caps["F1"] - spent["F1_since_first_authorization"], "F2": caps["F2"] - spent["F2"], "F3": caps["F3"] - spent["F3"], "total_cap": caps["total"], "cumulative_remaining": caps["total"] - spent["total"],
                                                "rule": "inherited verbatim from rev5 (no re-issue, no reset); rev6 adds 0 GPU seconds — the ledgered total must stay equal to spent_seconds_at_rev6.total"},
            "allowed_recovery": {"from_state": RS6["allowed_from_state"], "block": RS6["allowed_block"], "to_state": RS6["allowed_from_state"], "resume_id": RS6["resume_id"],
                                 "scope": "this run id only; decision-only: scripts/research_v2_r1b_fix_score.py decide on the existing F3 scoring; every GPU entry (final / train / bench / F1 phases / close) is refused; any new STOP / BLOCKED takes effect immediately"},
            "not_authorised": RS6["not_authorised"], "consistency": cons, "m0_verification_sha256": R.sha256_file(ver_p), "preflight_sha256": None, "engineering_fixes_so_far": 5}
    R.atomic_json(prev_p, auth)
    X.ledger_add("note", stage="resume-06-authorized-decision-only", revision=auth["revision"], authorization_sha256=R.sha256_file(prev_p), archived_block_sha256=blk_sha, spent_seconds=spent, caps=caps, gpu_seconds_added=0.0, consistency=cons["record"])
    chk = X.resume_authorization()
    R.atomic_json(d6 / "resume_authorization_checks.json", {"at": R.timestamp(), "mode": "formal", "scope": RS6["scope"], "authorization_sha256": R.sha256_file(prev_p), "authorization_checks": chk["_checks"], "state": X.read_state()["state"],
                                                            "budget": X.resume_budget(), "spent_seconds_at_rev6": spent, "strata_pooling_verification": pool, "code_diff_proof": cdp, "manifest_anchors": manifest, "consistency": cons})
    print(json.dumps({"authorized": True, "resume_id": RS6["resume_id"], "scope": RS6["scope"], "revision": auth["revision"], "state": X.read_state()["state"], "checks": chk["_checks"], "spent": {k: round(v, 1) for k, v in spent.items()},
                      "consistency": {k: cons.get(k) for k in ("record", "sha256", "require_pass_record_ok", "gpu_code_touched")}, "strata_pooling": {k: pool[k] for k in ("ok", "max_abs_sse_diff", "max_rel_rmse_diff")}, "code_diff_proof_ok": cdp["ok"]}, default=str))
    return auth


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def status() -> dict:
    X.require_run_id(); st = X.read_state(); out = {"state": st["state"], "blocks": sorted(p.name for p in X.RUN_DIR.glob("BLOCKED*") if p.is_file())}; a = None
    try:
        a = X.resume_authorization(require=False)
        if a:
            out["authorization"] = {"ok": a["ok"], "checks": a["_checks"], "revision": a["revision"], "authorized_at": a["authorized_at"]}; out["budget"] = X.resume_budget()
    except Exception as e:  # noqa: BLE001
        out["authorization_error"] = str(e)
    out["ledger"] = {"F0": round(X.gpu_seconds_used("F0"), 1), "F1": round(X.gpu_seconds_used("F1"), 1), "F2": round(X.gpu_seconds_used("F2"), 1), "F3": round(X.gpu_seconds_used("F3"), 1), "total": round(X.gpu_seconds_used(), 1),
                     "F1_since_first_authorization": round(X.gpu_seconds_used("F1", since=(a.get("accounting_since") if a else None)), 1) if a else None}
    print(json.dumps(out, default=str, indent=1)); return out


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("verify", "authorize", "status")); ap.add_argument("revision", nargs="?", type=int, default=1); ap.add_argument("reason", nargs="?", default="")
    ap.add_argument("--resume-02", action="store_true", help="FINAL_RESUME_PLAN: the last authorised continuation (archives resume_01, F1 cap = resume_01 used + 900 s)")
    ap.add_argument("--resume-03", action="store_true", help="GPU_FINAL_EXECUTION_PLAN: rev5 DIAGNOSTIC (F1 bench only; caps inherited from rev4) — with --complete: rev5 FORMAL after the gate bound the bench evidence")
    ap.add_argument("--complete", action="store_true", help="with --resume-03: complete the diagnostic rev5 → formal (binds the PASS record that carried the pinned-GPU bench evidence)")
    ap.add_argument("--resume-06", action="store_true", help="REV6_DECISION_CLOSEOUT_PLAN: decision-only closeout (rev6; zero GPU; inherits rev5 / F1 / F2 / F3; binds the new PASS record)")
    ap.add_argument("--consistency", default=None, help="PASS record of scripts/consistency_check.py (default: newest PASS record at HEAD)")
    a = ap.parse_args()
    if a.cmd == "verify":
        v = verify(); return 0 if v["ok"] else 1
    if a.cmd == "authorize" and a.resume_06:
        authorize_resume_06(a.reason or "decision-only closeout per docs/RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md", a.consistency); return 0
    if a.cmd == "authorize" and a.resume_03:
        if a.complete:
            authorize_resume_03(a.reason or "formal completion of rev5 after the consistency gate bound the pinned-GPU bench evidence", a.consistency, complete=True); return 0
        authorize_resume_03(a.reason or "minimal closeout per docs/RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md", a.consistency); return 0
    if a.cmd == "authorize" and a.resume_02:
        authorize_resume_02(a.reason or "final continuation per docs/RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md", a.consistency); return 0
    if a.cmd == "authorize":
        authorize(a.revision, a.reason or "resume per the supplementary protocol", a.consistency); return 0
    status(); return 0


if __name__ == "__main__":
    sys.exit(main())
