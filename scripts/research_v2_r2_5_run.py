#!/usr/bin/env python3
"""Research V2 · R2.5 orchestrator: da → diag → thresholds → ready → formal → finalize.

Every GPU process is a subprocess pinned to an idle physical GPU 2/3 and its whole-process wall is
ledgered in the new R2.5 6.0 GPU-h budget.  DA/forecast exchange only SHA-verified candidate
manifests; targets are read only inside the scoring process.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.consistency.guard import require_pass_record  # noqa: E402

_LEDGER_LOCK = threading.Lock()
ALLOWED_KEYS = ["NC", "META", "REAL", "E4", "E5", "E6", "E7", "E8", "E9", "P3"]


def _gpu_uuid(index: int) -> str | None:
    for g in RX.gpu_snapshot():
        if g["index"] == index:
            return g.get("uuid")
    return None


def _run_stage(cmd: list[str], *, stage: str, scope: str, gpu_index: int | None = None, sample_id: str | None = None,
               env_extra: dict | None = None, timeout: int | None = None) -> dict:
    log_dir = RX.RUN_DIR / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scope}_{stage}" + (f"_{sample_id}" if sample_id else "")
    log = log_dir / f"{tag}.log"
    env = dict(os.environ); env.update(env_extra or {})
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    t0 = time.time(); rc = None
    with log.open("a") as f:
        f.write(f"\n### {RX.timestamp()} stage={stage} gpu={gpu_index} sample={sample_id} cmd={' '.join(cmd)}\n"); f.flush()
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124; f.write(f"\nTIMEOUT after {timeout}s\n")
    wall = round(time.time() - t0, 2)
    ev = {"event": "inference" if gpu_index is not None else "note", "phase": "R25", "stage": stage, "scope": scope,
          "sample_id": sample_id, "gpu_index": gpu_index, "gpu_uuid": _gpu_uuid(gpu_index) if gpu_index is not None else None,
          "gpu_seconds": wall if gpu_index is not None else 0.0, "wall_s": wall, "rc": rc, "log": str(log), "cmd": " ".join(cmd)}
    with _LEDGER_LOCK:
        RX.ledger_add(**ev)
    print(f"STAGE {stage} {sample_id or ''} gpu={gpu_index} rc={rc} wall={wall}s", flush=True)
    return {**ev, "returncode": rc}


def _check_gpu_idle(gpu: int) -> dict:
    if gpu not in RX.DEVICE_INDICES:
        raise PermissionError(f"physical GPU {gpu} not allowed")
    snap = {g["index"]: g for g in RX.gpu_snapshot()}
    g = snap.get(gpu)
    if g is None or g["memory_used_MiB"] >= 1024 or g["utilization_pct"] >= 10:
        raise RuntimeError(f"GPU {gpu} is not idle: {g}")
    return g


def _build_candidate_manifest(scope: str, sid: str) -> tuple[Path, str]:
    da = RX.RUN_DIR / scope / "da"; seeds = {}
    for s in RX.SEEDS:
        meta = RX.read_json(da / f"s{s}" / f"meta_{sid}_s{s}.json")
        rel = f"s{s}/candidates_{sid}_s{s}.npz"; fp = da / rel
        if not fp.is_file() or RX.sha_file(fp) != meta["candidate_delta_file"]["sha256"]:
            raise PermissionError(f"candidate file SHA mismatch for {sid} seed {s}")
        if meta["sample_id"] != sid or meta["seed"] != s:
            raise PermissionError("candidate meta cycle/seed mismatch")
        if meta.get("candidate_keys") != ALLOWED_KEYS:
            raise PermissionError(f"candidate keys differ for {sid} s{s}")
        if not meta.get("candidate_physical_checks", {}).get("E5", {}).get("ok"):
            raise PermissionError(f"E5 physical check failed for {sid} s{s}")
        seeds[str(s)] = {"file": rel, "sha256": meta["candidate_delta_file"]["sha256"], "keys": sorted(ALLOWED_KEYS),
                         "obs_stats_sha256": meta["obs_stats"]["content_sha256"]}
    cfg = RX.cycle_by_id(sid)
    man = {"schema": "research_v2_r2_5.candidate_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": scope, "cycle": sid,
           "valid_utc": cfg["valid_utc"], "leads_forecast_h": list(RX.LEADS_FORECAST), "seeds": seeds,
           "note": "DA→AIFS exchange manifest: candidate delta arrays only (NC/META/REAL/E4/E5/E6/E7/E8/E9/P3); no observations, no target/ERA5"}
    path = da / f"cycle_{sid}_candidate_manifest.json"; RX.atomic_json(path, man)
    return path, RX.sha_file(path)


def _prune_cycle_fields(scope: str, sid: str, keep: bool) -> dict:
    base = RX.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    if keep:
        return {"kept_fields": True, "cycle": sid}
    removed = []; freed = 0
    for p in sorted(base.glob("*.npz")):
        try:
            sz = p.stat().st_size; p.unlink(); removed.append(p.name); freed += sz
        except FileNotFoundError:
            pass
    shutil.rmtree(base / "work", ignore_errors=True)
    return {"kept_fields": False, "cycle": sid, "n_removed_npz": len(removed), "bytes_freed": freed, "sample_removed": removed[:5]}


def _run_da(scope: str, ids: list[str], lock_p: Path, gpu: int, seed: int) -> dict:
    out = RX.RUN_DIR / scope / "da" / f"s{seed}"
    cmd = [str(RX.REPO_PY), "scripts/research_v2_r2_5_da.py", "--seed", str(seed), "--out", str(out), "--lock", str(lock_p),
           "--ids", *ids, "--scope", scope]
    r = _run_stage(cmd, stage="R25-da", scope=scope, gpu_index=gpu, sample_id=f"s{seed}", timeout=3600)
    mp = out / f"manifest_s{seed}.json"
    if r["returncode"] != 0 or not mp.is_file():
        raise SystemExit(f"{scope} DA failed seed {seed} rc={r['returncode']} log={r['log']}")
    m = RX.read_json(mp)
    if m.get("n_cycles") != len(ids):
        raise SystemExit(f"{scope} DA seed {seed} incomplete n={m.get('n_cycles')} != {len(ids)}")
    return {"seed": seed, "gpu": gpu, "wall_s": r["wall_s"], "manifest_sha256": RX.sha_file(mp)}


def _run_cycle(scope: str, sid: str, lock_p: Path, gpu: int, *, is_diag: bool, keep_fields: bool) -> dict:
    if scope == "diag":
        dm = RX.RUN_DIR / "diag/cycles" / f"cycle_{sid}_DONE.json"
        cs = RX.RUN_DIR / "diag/score/cycles" / sid / "cycle_summary.json"
        if dm.is_file() and cs.is_file():
            try:
                if RX.read_json(dm).get("ok") and RX.read_json(cs).get("ok"):
                    print(f"RECOVER_DIAG {sid}: completed DONE marker + cycle summary, skip", flush=True)
                    return {"sample_id": sid, "gpu": gpu, "ok": True, "recovered_done": True}
            except Exception:
                pass
    out = RX.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    if is_diag and out.exists() and scope != "formal":
        pass
    out.mkdir(parents=True, exist_ok=True)
    man_p, man_sha = _build_candidate_manifest(scope, sid)
    recp = out / f"trajectory_record_{sid}.json"
    rrp = out / f"restart_{sid}.json"
    recovered = False
    if scope == "diag" and recp.is_file() and rrp.is_file():
        try:
            rec0 = RX.read_json(recp); rr0 = RX.read_json(rrp)
            sample_files = list(out.glob("pred_lead6_*.npz"))
            recovered = bool(rec0.get("ok") and rr0.get("ok") and len(sample_files) >= 37)
        except Exception:
            recovered = False
    if recovered:
        rec = RX.read_json(recp); walls = {"traj_wall": None, "restart_wall": None, "recovered_from_completed_trajectory_and_restart": True}
        print(f"RECOVER_DIAG {sid}: skip completed trajectory/restart, score only", flush=True)
    else:
        cmd = [str(RX.AIFS_VENV_PY), "scripts/research_v2_r2_5_aifs.py", "trajectory", "--cycle", sid, "--out", str(out),
               "--candidate-manifest", str(man_p), "--candidate-manifest-sha", man_sha, "--scope", scope, "--lock", str(lock_p)]
        r = _run_stage(cmd, stage="R25-traj", scope=scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=7200)
        if r["returncode"] != 0 or not recp.is_file() or not RX.read_json(recp).get("ok"):
            return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "trajectory", "rc": r["returncode"], "log": r["log"]}
        rec = RX.read_json(recp)
        walls = {"traj_wall": r["wall_s"]}
        if scope == "diag":
            rc = rec["restart_control"]; state_p = out / rc["state_file"]
            cmd2 = [str(RX.AIFS_VENV_PY), "scripts/research_v2_r2_5_aifs.py", "restart", "--cycle", sid, "--out", str(out),
                    "--state", str(state_p), "--state-sha", rc["sha256"], "--lock", str(lock_p)]
            r2 = _run_stage(cmd2, stage="R25-restart", scope=scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=3600)
            if r2["returncode"] != 0 or not rrp.is_file() or not RX.read_json(rrp).get("ok"):
                return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "rc": r2["returncode"], "log": r2["log"]}
            rr = RX.read_json(rrp)
            if rr.get("new_process_pid") == rec.get("env", {}).get("pid"):
                return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "reason": "same pid"}
            state_p.unlink(missing_ok=True)
            walls["restart_wall"] = r2["wall_s"]
    sc_out = RX.RUN_DIR / scope / "score"
    cmd3 = [str(RX.REPO_PY), "scripts/research_v2_r2_5_score.py", "cycle", "--scope", scope, "--cycle", sid, "--out", str(sc_out), "--lock", str(lock_p)]
    r3 = _run_stage(cmd3, stage="R25-score-cycle", scope=scope, gpu_index=gpu, sample_id=sid, timeout=7200)
    csum = sc_out / "cycles" / sid / "cycle_summary.json"
    if r3["returncode"] != 0 or not csum.is_file() or not RX.read_json(csum).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "score_cycle", "rc": r3["returncode"], "log": r3["log"]}
    walls["score_wall"] = r3["wall_s"]
    prune = _prune_cycle_fields(scope, sid, keep=keep_fields)
    done = {"schema": "research_v2_r2_5.cycle_done/1", "scope": scope, "cycle": sid, "ok": True, "at": RX.timestamp(),
            "trajectory_record_sha256": RX.sha_file(recp), "restart_record_sha256": RX.sha_file(out / f"restart_{sid}.json") if scope == "diag" else None,
            "cycle_summary_sha256": RX.sha_file(csum), "walls": walls, "prune": prune, "code_sha256": RX.code_sha256()["sha256"], "git_head": RX.git_head()}
    RX.atomic_json(RX.RUN_DIR / scope / "cycles" / f"cycle_{sid}_DONE.json", done)
    return {"sample_id": sid, "gpu": gpu, "ok": True, **walls}


def _selfcheck(lock_p: Path, out_p: Path, scope: str) -> dict:
    cmd = [str(RX.REPO_PY), "scripts/research_v2_r2_5_selfcheck.py", "--out", str(out_p), "--lock", str(lock_p), "--scope", scope]
    r = _run_stage(cmd, stage="R25-selfcheck", scope=scope, gpu_index=None, timeout=1800)
    if not out_p.is_file():
        return {"ok": False, "rc": r["returncode"], "log": r["log"]}
    return {"ok": bool(RX.read_json(out_p).get("ok")), "path": str(out_p), "sha256": RX.sha_file(out_p)}


def cmd_da(a) -> int:
    RX.require_run_id()
    st = RX.read_state().get("state")
    if st not in ("R25_PREREGISTERED",):
        raise SystemExit(f"da requires R25_PREREGISTERED, found {st!r}")
    lock_p = RX.RUN_DIR / "prereg/input_lock.json"
    gpu = int(a.gpu); _check_gpu_idle(gpu)
    snap = {g["index"]: g for g in RX.gpu_snapshot()}
    avail = [i for i in RX.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
    if not avail:
        raise SystemExit("no idle authorised GPU 2/3")
    gpus = avail[:2]
    RX.check_budget(600.0, reserve=300.0)
    res = {"schema": "research_v2_r2_5.da_summary/1", "run_id": RX.RUN_ID, "gpus": gpus, "formal": {}, "diag": {}}
    for scope, ids in (("formal", list(RX.FIXED_IDS)), ("diag", list(RX.DIAG_IDS))):
        def _q(s, g):
            return _run_da(scope, ids, lock_p, g, s)
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = [ex.submit(_q, s, gpus[i % len(gpus)]) for i, s in enumerate(RX.SEEDS)]
            for f in futs:
                rr = f.result(); res[scope][str(rr["seed"])] = rr
    # global E5 physical checks from all DA metas
    e5 = {"n_checks": 0, "all_ok": True, "failures": []}
    for scope, ids in (("formal", RX.FIXED_IDS), ("diag", RX.DIAG_IDS)):
        for s in RX.SEEDS:
            for sid in ids:
                mp = RX.RUN_DIR / scope / "da" / f"s{s}" / f"meta_{sid}_s{s}.json"
                if not mp.is_file():
                    continue
                m = RX.read_json(mp)
                for act in RX.ACTION_ORDER:
                    pc = m["candidate_physical_checks"][act]
                    e5["n_checks"] += 1
                    if not pc["ok"]:
                        e5["all_ok"] = False; e5["failures"].append({"scope": scope, "sid": sid, "seed": s, "action": act, "gross": pc["gross"]})
                if not m["candidate_checks"].get("endpoint_tol_ok"):
                    e5["all_ok"] = False; e5["failures"].append({"scope": scope, "sid": sid, "seed": s, "endpoint_checks": m["candidate_checks"]})
    res["e5_and_candidate_physical"] = e5
    RX.atomic_json(RX.RUN_DIR / "da/da_summary.json", res)
    if not e5["all_ok"]:
        RX.mark_blocked("BLOCKED_E5_PHYSICAL_OR_CANDIDATE", json.dumps(e5["failures"][:5]))
        print("DA_BLOCKED", json.dumps(e5["failures"][:3]), flush=True)
        return 1
    RX.ledger_add("note", stage="R25-B1-da-done", e5_all_ok=True, gpus=gpus)
    print("DA_DONE", json.dumps({"gpu_s": RX.gpu_seconds_used(), "e5_checks": e5["n_checks"]}), flush=True)
    return 0


def cmd_diag(a) -> int:
    RX.require_run_id()
    if RX.read_state().get("state") != "R25_PREREGISTERED":
        raise SystemExit(f"diag requires R25_PREREGISTERED, found {RX.read_state().get('state')!r}")
    if not (RX.RUN_DIR / "da/da_summary.json").is_file():
        raise SystemExit("DA summary missing — run da first")
    lock_p = RX.RUN_DIR / "prereg/input_lock.json"
    gpu = int(a.gpu); _check_gpu_idle(gpu)
    ids = list(RX.DIAG_IDS)
    # conservative reserve for diagnostic stage before measuring; cap still hard
    b = RX.check_budget(3600.0, reserve=300.0)
    snap = {g["index"]: g for g in RX.gpu_snapshot()}
    avail = [i for i in RX.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
    gpus = avail[:2] if (gpu in avail and len(avail) >= 2) else [gpu]
    by_gpu = {g: [] for g in gpus}
    for sid in ids:
        c = RX.cycle_by_id(sid)["cluster"]
        by_gpu[gpus[0] if (len(gpus) == 1 or c < 6) else gpus[1]].append(sid)
    results = []
    def _q(g, sids):
        out = []
        for sid in sids:
            rem = RX.budget_snapshot()["remaining_seconds"]
            if rem < 1500.0:
                out.append({"sample_id": sid, "gpu": g, "ok": False, "reason": f"budget stop diag remaining {rem:.1f}s"}); return out, False
            out.append(_run_cycle("diag", sid, lock_p, g, is_diag=True, keep_fields=(sid == ids[0])))
            if not out[-1].get("ok"):
                return out, False
        return out, True
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(_q, g, by_gpu[g]) for g in gpus]
        for f in futs:
            rr, ok = f.result(); results.extend(rr)
    if any(not r.get("ok") for r in results) or len(results) != 4:
        RX.atomic_json(RX.RUN_DIR / "diag/diag_failures.json", {"results": results})
        print("DIAG_FAILED", json.dumps([r for r in results if not r.get("ok")]), flush=True)
        return 1
    sc_out = RX.RUN_DIR / "diag/score"
    rm = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_5_score.py", "merge", "--scope", "diag", "--out", str(sc_out), "--lock", str(lock_p)],
                    stage="R25-diag-score-merge", scope="diag", gpu_index=gpu, timeout=3600)
    if rm["returncode"] != 0 or not (sc_out / "score_summary.json").is_file():
        RX.atomic_json(RX.RUN_DIR / "diag/diag_failures.json", {"results": results, "merge_rc": rm["returncode"], "log": rm["log"]})
        print("DIAG_MERGE_FAILED", json.dumps(rm), flush=True); return 1
    sc = RX.read_json(sc_out / "score_summary.json")
    selfchk = _selfcheck(lock_p, RX.RUN_DIR / "diag/selfcheck.json", "diag")
    if not selfchk.get("ok"):
        print("DIAG_SELFCHECK_FAILED", json.dumps(selfchk), flush=True); return 1
    # freeze eta/delta after diag, before any formal scoring
    tp = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_5_thresholds.py"], stage="R25-thresholds", scope="diag", gpu_index=None, timeout=1800)
    if tp["returncode"] != 0 or not (RX.RUN_DIR / "prereg/decision_thresholds.json").is_file():
        print("THRESHOLD_FAILED", json.dumps(tp), flush=True); return 1
    # resource bench for formal (measured diag timings, 20% margin + 300s reserve)
    ev = [e for e in RX.ledger_events() if e.get("scope") == "diag" and float(e.get("gpu_seconds", 0) or 0) > 0]
    used_diag = sum(float(e.get("gpu_seconds", 0)) for e in ev)
    def last_wall(stage, sid):
        hits = [float(e["gpu_seconds"]) for e in ev if e.get("stage") == stage and e.get("sample_id") == sid and int(e.get("rc", -1)) == 0]
        return hits[-1] if hits else None
    traj_w = []; rest_w = []; score_w = []; arm_secs = []; overheads = []
    for sid in ids:
        tr = RX.read_json(RX.RUN_DIR / "diag/aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json")
        tw = last_wall("R25-traj", sid); sw = last_wall("R25-score-cycle", sid); rw = last_wall("R25-restart", sid)
        if tw is None or sw is None or rw is None:
            raise RuntimeError("missing successful diag timing evidence")
        traj_w.append(tw); score_w.append(sw); rest_w.append(rw)
        tsum = 0.0
        for ad in tr["arms"].values():
            for td in ad["trajectories"].values():
                tsum += float(td["trajectory_seconds"]); arm_secs.append(float(td["trajectory_seconds"]))
        zsum = float(tr.get("zero_writeback_control", {}).get("trajectory_seconds", 0.0))
        overheads.append(max(5.0, float(tr["wall_seconds"]) - tsum - zsum))
    formal_traj_est = 14.0 * max(arm_secs) + max(overheads)
    per_cycle_est = float(formal_traj_est + max(score_w) + 10.0)
    proj = 48.0 * per_cycle_est
    proj_safe = proj * 1.20 + 300.0
    remaining = RX.BUDGET_GPU_SECONDS - RX.gpu_seconds_used()
    bench = {"schema": "research_v2_r2_5.resource_bench/1", "scope": "diag", "ids": ids, "gpus": gpus,
             "diag_gpu_seconds_used": used_diag, "diag_gpu_hours": used_diag / 3600.0,
             "measurements": {"diag_traj_wall_s": traj_w, "restart_wall_s": rest_w, "score_cycle_wall_s": score_w,
                              "single_trajectory_s_max": float(max(arm_secs)), "overhead_est_s": float(max(overheads)),
                              "formal_traj_est_s": float(formal_traj_est)},
             "conservative_per_formal_cycle_est_s": per_cycle_est, "projected_formal_gpu_seconds": proj,
             "projected_formal_with_1p20_margin_s": proj_safe, "remaining_gpu_seconds_after_diag": remaining,
             "budget_cap_s": RX.BUDGET_GPU_SECONDS, "reserve_s": 300.0,
             "projection_ok": bool(proj_safe <= remaining), "at": RX.timestamp()}
    RX.atomic_json(RX.RUN_DIR / "diag/resource_bench.json", bench)
    gates = {"all_4_diag_cycles": len(results) == 4 and sc.get("ok"),
             "diag_records_592": sc.get("n_records") == 592 and sc.get("n_lead0_records") == 168,
             "diag_anchor_cycles_ok": bool(sc.get("anchor_cycles_ok")), "diag_control_gate_ok": bool(sc.get("control_gate_ok")),
             "diag_ws10_ok": bool(sc.get("ws10_crosscheck_ok")), "old_replay_reconciliation_ok": bool(sc.get("old_reuse", {}).get("old_replay_reconciliation_ok")),
             "selfcheck_ok": bool(selfchk.get("ok")), "thresholds_frozen": True, "projection_ok": bool(bench["projection_ok"]),
             "budget_used_within_cap": bool(RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS)}
    ok = all(gates.values())
    # pinned-GPU evidence summary (attached to formal consistency record)
    gpu_ev = {"schema": "research_v2_r2_5.gpu_evidence/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "at": RX.timestamp(),
              "gpus": RX.gpu_snapshot(), "allowed_gpu_indices": list(RX.DEVICE_INDICES),
              "ledger_diag_events": [e for e in RX.ledger_events() if e.get("scope") == "diag" and float(e.get("gpu_seconds", 0) or 0) > 0],
              "da_events": [e for e in RX.ledger_events() if e.get("stage") == "R25-da"],
              "trajectory_records": {sid: {"path": str(RX.RUN_DIR / "diag/aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json"),
                                           "sha256": RX.sha_file(RX.RUN_DIR / "diag/aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json")} for sid in ids},
              "score_summary": {"path": str(sc_out / "score_summary.json"), "sha256": RX.sha_file(sc_out / "score_summary.json")},
              "selfcheck": selfchk, "gates": gates, "diag_gpu_seconds": used_diag,
              "budget": RX.budget_snapshot(), "code_sha256": RX.code_sha256()["sha256"], "git_head": RX.git_head()}
    RX.atomic_json(RX.RUN_DIR / "diag/gpu_evidence.json", gpu_ev)
    summary = {"schema": "research_v2_r2_5.diagnostic_summary/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": "diag",
               "ids": ids, "gates": gates, "ok": ok, "diag_gpu_seconds": used_diag, "projected_formal_s": proj_safe,
               "resource_bench": bench, "thresholds_sha256": RX.sha_file(RX.RUN_DIR / "prereg/decision_thresholds.json"),
               "score_summary_sha256": RX.sha_file(sc_out / "score_summary.json"), "selfcheck": selfchk,
               "gpu_evidence_logical_path": f"outputs/research_v2_r2_5/{RX.RUN_ID}/diag/gpu_evidence.json",
               "gpu_evidence_sha256": RX.sha_file(RX.RUN_DIR / "diag/gpu_evidence.json"),
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_p), "at": RX.timestamp()}
    RX.atomic_json(RX.RUN_DIR / "diag/diagnostic_summary.json", summary)
    RX.ledger_add("note", stage="R25-B2-diag-done", ok=ok, gates=gates, diag_gpu_seconds=used_diag, projected_formal_s=proj_safe)
    if not ok:
        RX.mark_blocked("BLOCKED_DIAG", "diag gates failed: " + json.dumps({k: v for k, v in gates.items() if not v}), resource=not gates["projection_ok"])
        print("DIAG_BLOCKED", json.dumps(gates), flush=True); return 1
    print("DIAG_DONE", json.dumps({"ok": ok, "gates": gates, "diag_gpu_seconds": used_diag, "projected_formal_s": proj_safe,
                                   "remaining_s": remaining}), flush=True)
    return 0


def cmd_ready(a) -> int:
    RX.require_run_id()
    diag_p = RX.RUN_DIR / "diag/diagnostic_summary.json"
    if not diag_p.is_file() or not RX.read_json(diag_p).get("ok"):
        raise SystemExit("diagnostic summary missing or not ok")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    ready = {"schema": "research_v2_r2_5.ready/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "state": "R25_FORMAL_READY",
             "at": RX.timestamp(), "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"],
             "code_fingerprint": rec["code_fingerprint"], "record_git_head": rec["git_head"], "current_git_head": RX.git_head(),
             "areas": rec.get("areas"), "gpu_evidence": rec.get("gpu_evidence"),
             "diagnostic_summary_sha256": RX.sha_file(diag_p), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"]}
    RX.atomic_json(RX.RUN_DIR / "diag/ready.json", ready)
    RX.set_state("R25_FORMAL_READY", ready_sha256=RX.sha_file(RX.RUN_DIR / "diag/ready.json"), consistency_record=rec["_record_path"],
                 consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    RX.ledger_add("note", stage="R25-B2-ready", ok=True, consistency_record=rec["_record_path"], sha256=rec["_record_sha256"])
    print("READY", json.dumps({"state": "R25_FORMAL_READY", "record": rec["_record_path"], "record_sha256": rec["_record_sha256"]}), flush=True)
    return 0


def cmd_formal(a) -> int:
    RX.require_run_id()
    st = RX.read_state().get("state")
    if st != "R25_FORMAL_READY":
        raise SystemExit(f"formal requires R25_FORMAL_READY, found {st!r}")
    if not (RX.RUN_DIR / "diag/ready.json").is_file():
        raise SystemExit("diag/ready.json missing")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    scope = "formal"; base = RX.RUN_DIR / scope
    if (base / "score/records.jsonl").exists() or (base / "run_manifest.json").exists() or (base / "aifs").exists():
        raise SystemExit("formal outputs already exist — refusing to overwrite (archive or new run id)")
    for d in ("da", "aifs", "score", "cycles"):
        (base / d).mkdir(parents=True, exist_ok=True)
    lock_p = RX.RUN_DIR / "prereg/input_lock.json"
    snap = {g["index"]: g for g in RX.gpu_snapshot()}
    avail = [i for i in RX.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
    if not avail:
        raise SystemExit(f"no idle authorised GPU 2/3: {snap}")
    gpus = avail[:2]
    bench = RX.read_json(RX.RUN_DIR / "diag/resource_bench.json")
    planned = float(bench["projected_formal_with_1p20_margin_s"])
    b = RX.check_budget(planned, reserve=300.0)
    per_cycle_est = float(bench["conservative_per_formal_cycle_est_s"])
    RX.ledger_add("note", stage="R25-E2-formal-start", gpus=gpus, planned_gpu_seconds=planned, budget_before=b,
                  consistency_record=rec["_record_path"], consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    cluster_gpu = {c: (gpus[0] if (len(gpus) == 1 or c < 6) else gpus[1]) for c in range(12)}
    cycles_by_gpu = {g: [] for g in gpus}
    for cfg in RX.CYCLES:
        cycles_by_gpu[cluster_gpu[cfg["cluster"]]].append(cfg["sample_id"])
    RX.atomic_json(base / "cluster_gpu_assignment.json", {"cluster_gpu": {str(k): v for k, v in cluster_gpu.items()}, "cycles_by_gpu": cycles_by_gpu,
                                                          "rule": "date clusters 0–5 on first idle GPU, 6–11 on second idle GPU; all 14 new action arms on one GPU per cycle"})
    failures = []; results = []; keep_sample_sid = "20210105T00Z"
    def run_queue(g, ids_for_g):
        for sid in ids_for_g:
            if RX.stop_requested():
                failures.append({"sample_id": sid, "gpu": g, "reason": "STOP requested"}); return
            rem = RX.budget_snapshot()["remaining_seconds"]
            if rem < per_cycle_est + 300.0:
                failures.append({"sample_id": sid, "gpu": g, "reason": f"budget stop: remaining {rem:.1f}s < per-cycle est {per_cycle_est:.1f}s + 300s reserve"})
                RX.atomic_json(base / "formal_budget_stop.json", {"at": RX.timestamp(), "sample_id": sid, "remaining_seconds": rem, "per_cycle_est_s": per_cycle_est})
                return
            try:
                rr = _run_cycle(scope, sid, lock_p, g, is_diag=False, keep_fields=(sid == keep_sample_sid))
            except Exception as e:  # noqa: BLE001
                rr = {"sample_id": sid, "gpu": g, "ok": False, "reason": repr(e)}
            results.append(rr)
            if not rr.get("ok"):
                failures.append(rr); return
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_queue, g, cycles_by_gpu[g]) for g in gpus]
        for f in futs:
            f.result()
    if failures:
        RX.atomic_json(base / "formal_failures.json", {"failures": failures, "results": results})
        RX.ledger_add("note", stage="R25-E2-formal-failed", failures=failures[:5])
        print("FORMAL_FAILED", json.dumps({"failures": failures[:3]}), flush=True); return 1
    # score merge + selfcheck
    rm = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_5_score.py", "merge", "--scope", "formal", "--out", str(base / "score"), "--lock", str(lock_p)],
                    stage="R25-formal-score-merge", scope="formal", gpu_index=gpus[0], timeout=3600)
    if rm["returncode"] != 0 or not (base / "score/score_summary.json").is_file():
        RX.atomic_json(base / "formal_failures.json", {"merge_rc": rm["returncode"], "log": rm["log"]})
        print("FORMAL_MERGE_FAILED", json.dumps(rm), flush=True); return 1
    sc = RX.read_json(base / "score/score_summary.json")
    selfchk = _selfcheck(lock_p, base / "selfcheck.json", "formal")
    if not selfchk.get("ok") or not sc.get("ok"):
        print("FORMAL_SELFCHECK_FAILED", json.dumps({"selfcheck": selfchk, "score_ok": sc.get("ok")}), flush=True); return 1
    # completion manifest
    manifest = {"schema": "research_v2_r2_5.formal_run_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID,
                "stage": "R25_FORMAL_COMPLETE", "at": RX.timestamp(), "git_head": RX.git_head(),
                "code_sha256": RX.code_sha256()["sha256"], "plan": RX.plan_checks(),
                "input_lock_sha256": RX.sha_file(lock_p), "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
                "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"],
                "code_fingerprint": rec["code_fingerprint"], "gpus": gpus, "cluster_gpu": {str(k): v for k, v in cluster_gpu.items()},
                "cycles_by_gpu": cycles_by_gpu, "cycle_done": {sid: {"sha256": RX.sha_file(base / "cycles" / f"cycle_{sid}_DONE.json")} for sid in RX.FIXED_IDS},
                "score_summary": {"path": str(base / "score/score_summary.json"), "sha256": RX.sha_file(base / "score/score_summary.json")},
                "selfcheck": selfchk, "resource_bench": bench, "thresholds_sha256": RX.sha_file(RX.RUN_DIR / "prereg/decision_thresholds.json"),
                "n_new_trajectories": 48 * 2 * len(RX.NEW_ACTIONS), "n_new_forecast_steps": 48 * 2 * len(RX.NEW_ACTIONS) * 4,
                "n_lead0_new_trajectories": 48 * 2 * len(RX.NEW_ACTIONS),
                "old_arms_reused": sc.get("old_reuse"), "budget": RX.budget_snapshot(), "wall_seconds": None}
    RX.atomic_json(base / "run_manifest.json", manifest); RX.atomic_json(base / "forecast_complete.json", {"ok": True, "at": RX.timestamp()})
    RX.set_state("R25_FORMAL_COMPLETE", run_manifest_sha256=RX.sha_file(base / "run_manifest.json"), score_summary_sha256=RX.sha_file(base / "score/score_summary.json"))
    RX.ledger_add("note", stage="R25-E2-formal-complete", ok=True, budget=RX.budget_snapshot())
    print("FORMAL_DONE", json.dumps({"ok": True, "records": sc.get("n_records"), "budget": RX.budget_snapshot()}), flush=True)
    return 0


def cmd_finalize(a) -> int:
    RX.require_run_id()
    if RX.read_state().get("state") != "R25_FORMAL_COMPLETE":
        raise SystemExit(f"finalize requires R25_FORMAL_COMPLETE, found {RX.read_state().get('state')!r}")
    scope = "formal"; base = RX.RUN_DIR / scope
    out = base / "analysis"
    if out.exists() and any(out.glob("decision.json")):
        raise SystemExit("analysis already exists — refusing to overwrite")
    r = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_5_analyze.py", "--run-dir", str(RX.RUN_DIR), "--out", str(out), "--figures"],
                   stage="R25-analyze", scope="formal", gpu_index=None, timeout=7200)
    dec_p = out / "decision.json"
    if r["returncode"] != 0 or not dec_p.is_file():
        print("FINALIZE_FAILED", json.dumps(r), flush=True); return 1
    dec = RX.read_json(dec_p)
    ok = bool(dec.get("ok", dec.get("complete", False))) and dec.get("status") == "R25_COMPLETE"
    if not ok:
        RX.mark_blocked("BLOCKED_FINALIZE", "analysis decision gates failed: " + json.dumps(dec.get("gates")))
        print("FINALIZE_BLOCKED", json.dumps(dec.get("gates")), flush=True); return 1
    files = {}
    for p in sorted(out.glob("*")):
        if p.is_file():
            files[p.name] = {"bytes": p.stat().st_size, "sha256": RX.sha_file(p)}
    final = {"schema": "research_v2_r2_5.final_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID,
             "status": dec.get("status"), "decision": dec, "analysis_files": files,
             "decision_sha256": RX.sha_file(dec_p), "formal_manifest_sha256": RX.sha_file(base / "run_manifest.json"),
             "input_lock_sha256": RX.sha_file(RX.RUN_DIR / "prereg/input_lock.json"),
             "thresholds_sha256": RX.sha_file(RX.RUN_DIR / "prereg/decision_thresholds.json"),
             "budget": RX.budget_snapshot(), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "at": RX.timestamp()}
    RX.atomic_json(base / "final_state.json", final)
    RX.set_state("R25_COMPLETE", final_manifest_sha256=RX.sha_file(base / "final_state.json"), decision_sha256=RX.sha_file(dec_p))
    RX.ledger_add("note", stage="R25-E3-finalize-complete", ok=True, status=dec.get("status"), recommendation=dec.get("recommendation"))
    print("FINALIZE_DONE", json.dumps({"status": dec.get("status"), "recommendation": dec.get("recommendation"),
                                       "main_gain_pct": dec.get("main_oracle_gap", {}).get("point_rel_rmse_gain_pct"),
                                       "budget": RX.budget_snapshot()}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("da", "diag"):
        f = sub.add_parser(name); f.add_argument("--gpu", type=int, default=2)
    f = sub.add_parser("ready"); f.add_argument("--record", default="auto")
    f = sub.add_parser("formal"); f.add_argument("--record", default="auto")
    sub.add_parser("finalize")
    a = ap.parse_args()
    return {"da": cmd_da, "diag": cmd_diag, "ready": cmd_ready, "formal": cmd_formal, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
