#!/usr/bin/env python3
"""Research V2 · R2-ext orchestrator: diag (E1) → ready → formal (E2) → finalize (E3).

Every GPU process (DA / native 72 h trajectory / new-process restart / streaming scoring) is a subprocess pinned to an
idle physical GPU 2/3 and its whole-process wall is ledgered in the new R2-ext budget (≤21,600 GPU s).  DA and forecast
communicate only through SHA-verified delta manifests; targets are read only inside the evaluation process.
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
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.consistency.guard import require_pass_record  # noqa: E402

_LEDGER_LOCK = threading.Lock()


def _sha(p) -> str:
    return RX.sha_file(p)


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
    ev = {"event": "inference" if gpu_index is not None else "note", "phase": "R2ext", "stage": stage, "scope": scope,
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


def _build_delta_manifest(scope: str, sid: str) -> tuple[Path, str]:
    da = RX.RUN_DIR / scope / "da"; seeds = {}
    for s in RX.SEEDS:
        meta = RX.read_json(da / f"s{s}" / f"meta_{sid}_s{s}.json")
        rel = f"s{s}/delta_{sid}_s{s}.npz"; fp = da / rel
        if not fp.is_file() or _sha(fp) != meta["delta_file"]["sha256"]:
            raise PermissionError(f"delta file SHA mismatch for {sid} seed {s}")
        if meta["sample_id"] != sid or meta["seed"] != s:
            raise PermissionError("delta meta cycle/seed mismatch")
        seeds[str(s)] = {"file": rel, "sha256": meta["delta_file"]["sha256"], "arms": {"NC": "NC", "META": "META", "REAL": "REAL"},
                         "obs_stats_sha256": meta["obs_stats"]["content_sha256"]}
    cfg = RX.cycle_by_id(sid)
    man = {"schema": "research_v2_r2_ext.delta_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": scope, "cycle": sid,
           "valid_utc": cfg["valid_utc"], "leads_forecast_h": list(RX.LEADS_FORECAST), "seeds": seeds,
           "note": "DA→AIFS exchange manifest: delta arrays NC/META/REAL only; no observations, no target / ERA5"}
    path = da / f"cycle_{sid}_delta_manifest.json"; RX.atomic_json(path, man)
    return path, _sha(path)


def _prune_cycle_fields(scope: str, sid: str, keep: bool) -> dict:
    """Delete large per-cycle temporary trajectory fields after successful scoring; keep one audited sample cycle."""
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


def _run_da(scope: str, ids: list[str], lock_p: Path, gpu: int, seed: int, stage_prefix: str = "R2ext") -> dict:
    out = RX.RUN_DIR / scope / "da" / f"s{seed}"
    cmd = [str(RX.REPO_PY), "scripts/research_v2_r2_ext_da.py", "--seed", str(seed), "--out", str(out), "--lock", str(lock_p),
           "--ids", *ids, "--scope", scope]
    r = _run_stage(cmd, stage=f"{stage_prefix}-{scope}-da", scope=scope, gpu_index=gpu, sample_id=f"s{seed}", timeout=3600)
    mp = out / f"manifest_s{seed}.json"
    if r["returncode"] != 0 or not mp.is_file():
        raise SystemExit(f"{scope} DA failed seed {seed} rc={r['returncode']} log={r['log']}")
    m = RX.read_json(mp)
    if m.get("n_cycles") != len(ids):
        raise SystemExit(f"{scope} DA seed {seed} incomplete n={m.get('n_cycles')} != {len(ids)}")
    return {"seed": seed, "gpu": gpu, "wall_s": r["wall_s"], "manifest_sha256": _sha(mp)}


def _run_cycle(scope: str, sid: str, lock_p: Path, gpu: int, *, is_diag: bool, keep_fields: bool, stage_prefix: str = "R2ext") -> dict:
    out = RX.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    if scope in ("diag", "debug"):
        # revalidation/debug cycle: replace only this cycle's outputs after recording failure evidence under logs
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    man_p, man_sha = _build_delta_manifest(scope, sid)
    cmd = [str(RX.AIFS_VENV_PY), "scripts/research_v2_r2_ext_aifs.py", "trajectory", "--cycle", sid, "--out", str(out),
           "--delta-manifest", str(man_p), "--delta-manifest-sha", man_sha, "--scope", scope, "--lock", str(lock_p)]
    r = _run_stage(cmd, stage=f"{stage_prefix}-{scope}-traj", scope=scope, gpu_index=gpu, sample_id=sid,
                   env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=7200)
    recp = out / f"trajectory_record_{sid}.json"
    if r["returncode"] != 0 or not recp.is_file() or not RX.read_json(recp).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "trajectory", "rc": r["returncode"], "log": r["log"]}
    rec = RX.read_json(recp)
    walls = {"traj_wall": r["wall_s"]}
    if scope == "diag":
        rc = rec["restart_control"]
        state_p = out / rc["state_file"]
        cmd2 = [str(RX.AIFS_VENV_PY), "scripts/research_v2_r2_ext_aifs.py", "restart", "--cycle", sid, "--out", str(out),
                "--state", str(state_p), "--state-sha", rc["sha256"], "--lock", str(lock_p)]
        r2 = _run_stage(cmd2, stage=f"{stage_prefix}-{scope}-restart", scope=scope, gpu_index=gpu, sample_id=sid,
                        env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=3600)
        rrp = out / f"restart_{sid}.json"
        if r2["returncode"] != 0 or not rrp.is_file() or not RX.read_json(rrp).get("ok"):
            return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "rc": r2["returncode"], "log": r2["log"]}
        rr = RX.read_json(rrp)
        if rr.get("new_process_pid") == rec.get("env", {}).get("pid"):
            return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "reason": "same pid"}
        state_p.unlink(missing_ok=True)  # state bytes verified; hash recorded in trajectory/restart records
        walls["restart_wall"] = r2["wall_s"]
    # scoring process (future target only here)
    sc_out = RX.RUN_DIR / scope / "score"
    cmd3 = [str(RX.REPO_PY), "scripts/research_v2_r2_ext_score.py", "cycle", "--scope", scope, "--cycle", sid, "--out", str(sc_out), "--lock", str(lock_p)]
    r3 = _run_stage(cmd3, stage=f"{stage_prefix}-{scope}-score-cycle", scope=scope, gpu_index=gpu, sample_id=sid, timeout=7200)
    csum = sc_out / "cycles" / sid / "cycle_summary.json"
    if r3["returncode"] != 0 or not csum.is_file() or not RX.read_json(csum).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "score_cycle", "rc": r3["returncode"], "log": r3["log"]}
    walls["score_wall"] = r3["wall_s"]
    prune = _prune_cycle_fields(scope, sid, keep=keep_fields)
    done = {"schema": "research_v2_r2_ext.cycle_done/1", "scope": scope, "cycle": sid, "ok": True, "at": RX.timestamp(),
            "trajectory_record_sha256": _sha(recp), "restart_record_sha256": _sha(out / f"restart_{sid}.json") if scope == "diag" else None,
            "cycle_summary_sha256": _sha(csum), "walls": walls, "prune": prune, "code_sha256": RX.code_sha256()["sha256"],
            "git_head": RX.git_head()}
    RX.atomic_json(RX.RUN_DIR / scope / "cycles" / f"cycle_{sid}_DONE.json", done)
    return {"sample_id": sid, "gpu": gpu, "ok": True, **walls}


def _selfcheck(lock_p: Path, out_p: Path, scope: str, gpu: int | None = None) -> dict:
    cmd = [str(RX.REPO_PY), "scripts/research_v2_r2_ext_selfcheck.py", "--out", str(out_p), "--lock", str(lock_p), "--scope", scope]
    r = _run_stage(cmd, stage=f"R2ext-{scope}-selfcheck", scope=scope, gpu_index=gpu, timeout=1800)
    if not out_p.is_file():
        return {"ok": False, "rc": r["returncode"], "log": r["log"]}
    return {"ok": bool(RX.read_json(out_p).get("ok")), "path": str(out_p), "sha256": _sha(out_p)}


def cmd_diag(a) -> int:
    RX.require_run_id()
    st = RX.read_state().get("state")
    if st not in ("R2EXT_PREREGISTERED", "R2EXT_READY_FOR_FORECAST"):
        raise SystemExit(f"diag requires R2EXT_PREREGISTERED or R2EXT_READY_FOR_FORECAST (revalidation), found {st!r}")
    if st == "R2EXT_READY_FOR_FORECAST":
        RX.ledger_add("note", stage="R2ext-E1-diag-revalidation", reason="engineering revalidation before formal")
    ids = list(a.ids) if a.ids else list(RX.DIAG_IDS)
    for sid in ids:
        if sid not in RX.FIXED_IDS:
            raise SystemExit(f"non-cohort id {sid}")
    lock_p = RX.RUN_DIR / "prereg/input_lock.json"
    gpu = int(a.gpu); _check_gpu_idle(gpu)
    scope = "diag"
    # DA for both seeds on diag ids (reuses frozen context path; independent root)
    for s in RX.SEEDS:
        _run_da(scope, ids, lock_p, gpu, s)
    results = []
    # use up to two idle authorised GPUs with the same R2 cluster rule (clusters 0-5 → first, 6-11 → second)
    if len(ids) == 4:
        snap = {g["index"]: g for g in RX.gpu_snapshot()}
        avail = [i for i in RX.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
        gpus = avail[:2] if (gpu in avail and len(avail) >= 2) else [gpu]
        by_gpu = {g: [] for g in gpus}
        for sid in ids:
            c = RX.cycle_by_id(sid)["cluster"]
            by_gpu[gpus[0] if (len(gpus) == 1 or c < 6) else gpus[1]].append(sid)
        def _q(g, sids):
            out = []
            for sid in sids:
                keep = sid == ids[0]
                out.append(_run_cycle(scope, sid, lock_p, g, is_diag=True, keep_fields=keep))
                if not out[-1].get("ok"):
                    return out, False
            return out, True
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = [ex.submit(_q, g, by_gpu[g]) for g in gpus]
            for f in futs:
                rr, ok = f.result(); results.extend(rr)
                if not ok:
                    break
    else:
        for sid in ids:
            results.append(_run_cycle(scope, sid, lock_p, gpu, is_diag=True, keep_fields=False))
            if not results[-1].get("ok"):
                break
    if any(not r.get("ok") for r in results) or len(results) != len(ids):
        RX.atomic_json(RX.RUN_DIR / "diag/diag_failures.json", {"results": results})
        print("DIAG_FAILED", json.dumps([r for r in results if not r.get("ok")]), flush=True)
        return 1
    if set(ids) != set(RX.DIAG_IDS) or len(ids) != 4:
        RX.atomic_json(RX.RUN_DIR / "diag/diag_subset_summary.json", {"ids": ids, "results": results, "note": "debug/subset only; not the 4-cycle diagnostic gate"})
        print("DIAG_SUBSET_DONE", json.dumps({"ids": ids, "results": results}), flush=True)
        return 0
    # merge scoring
    sc_out = RX.RUN_DIR / "diag/score"
    rm = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_ext_score.py", "merge", "--scope", "diag", "--out", str(sc_out), "--lock", str(lock_p)],
                    stage="R2ext-diag-score-merge", scope=scope, gpu_index=gpu, timeout=3600)
    if rm["returncode"] != 0 or not (sc_out / "score_summary.json").is_file():
        RX.atomic_json(RX.RUN_DIR / "diag/diag_failures.json", {"results": results, "merge_rc": rm["returncode"], "log": rm["log"]})
        print("DIAG_MERGE_FAILED", json.dumps(rm), flush=True)
        return 1
    sc = RX.read_json(sc_out / "score_summary.json")
    selfchk = _selfcheck(lock_p, RX.RUN_DIR / "diag/selfcheck.json", scope, gpu=None)
    summary = _finish_diag(ids, lock_p, sc, selfchk, gpu)
    print("DIAG_DONE", json.dumps({"ok": summary["ok"], "gates": summary["gates"], "diag_gpu_seconds": summary["diag_gpu_seconds"], "projected_formal_s": summary["projected_formal_s"]}), flush=True)
    return 0 if summary["ok"] else 1


def _finish_diag(ids: list[str], lock_p: Path, sc: dict, selfchk: dict, gpu: int) -> dict:
    base = RX.RUN_DIR / "diag"
    ev = [e for e in RX.ledger_events() if e.get("scope") == "diag" and float(e.get("gpu_seconds", 0) or 0) > 0]
    used_diag = sum(float(e.get("gpu_seconds", 0)) for e in ev)
    # per-cycle measured wall from successful ledger events
    def last_wall(stage, sid):
        hits = [float(e["gpu_seconds"]) for e in ev if e.get("stage") == stage and e.get("sample_id") == sid and int(e.get("rc", -1)) == 0]
        return hits[-1] if hits else None
    traj_w = [last_wall("R2ext-diag-traj", s) for s in ids]
    rest_w = [last_wall("R2ext-diag-restart", s) for s in ids]
    score_w = [last_wall("R2ext-diag-score-cycle", s) for s in ids]
    if any(v is None for v in traj_w + rest_w + score_w):
        raise RuntimeError("missing successful diag timing evidence")
    # formal cycle = one rep × 7 arm trajectories + B(t)/save overhead + score (no rep2/zero/restart/equiv).  Estimate from measured
    # per-arm diagnostic trajectory times (conservative max) rather than the full 16-trajectory diagnostic wall.
    arm_secs = []; overheads = []
    for s in ids:
        tr = RX.read_json(base / "aifs" / f"cycle_{s}" / f"trajectory_record_{s}.json")
        for arm, ad in tr["arms"].items():
            for rk, td in ad["trajectories"].items():
                arm_secs.append(float(td["trajectory_seconds"]))
        tsum = sum(float(td["trajectory_seconds"]) for ad in tr["arms"].values() for td in ad["trajectories"].values())
        zsum = float(tr.get("zero_writeback_control", {}).get("trajectory_seconds", 0.0))
        overheads.append(max(5.0, float(tr["wall_seconds"]) - tsum - zsum))
    formal_traj_est = 7.0 * max(arm_secs) + max(overheads)
    per_cycle_est = float(formal_traj_est + max(score_w) + 10.0)
    proj = 48.0 * per_cycle_est + 200.0  # + DA / merge overhead
    proj_safe = proj * 1.15
    remaining = RX.BUDGET_GPU_SECONDS - RX.gpu_seconds_used()
    # trajectory / control invariants across diag cycles
    traj_ok = True; eq_ok = True; zero_ok = True; anchor_ok = True; ws_ok = True
    for sid in ids:
        tr = RX.read_json(base / "aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json")
        rr = RX.read_json(base / "aifs" / f"cycle_{sid}" / f"restart_{sid}.json")
        traj_ok = traj_ok and bool(tr.get("ok")) and bool(rr.get("ok")) and int(rr["trajectory"]["n_yields"]) == 12
        eq_ok = eq_ok and bool(tr.get("trajectory_equivalence", {}).get("ok"))
        zero_ok = zero_ok and bool(tr.get("zero_writeback_control", {}).get("state_zero_invariants", {}).get("all_bitwise_identical"))
        anchor_ok = anchor_ok and bool(RX.read_json(base / "score/cycles" / sid / "anchor_cycle.json").get("ok"))
    # diag record coverage
    recs = RX.read_jsonl(base / "score/records_diag.jsonl")
    lead0 = RX.read_jsonl(base / "score/lead0_records.jsonl")
    per_cycle_rec = {}
    for r in recs:
        per_cycle_rec.setdefault(r["sample_id"], []).append(r)
    cover_ok = True
    for sid in ids:
        rows = per_cycle_rec.get(sid, [])
        leads = {r["lead_h"] for r in rows}; arms = {(r["arm"], r["replicate"]) for r in rows}
        exp_arms = {(a, 1) for a in RX.ARMS} | {(a, 2) for a in RX.ARMS} | {(c, 1) for c in RX.CONTROL_ARMS}
        if leads != set(RX.LEADS_FORECAST) or arms != exp_arms or len(rows) != 16 * 12:
            cover_ok = False
    gates = {"all_4_diag_cycles": len(ids) == 4 and len(recs) == 768 and len(lead0) == 56,
             "trajectory_and_restart_ok": bool(traj_ok), "trajectory_equivalence_24h_vs_72h_ok": bool(eq_ok),
             "zero_writeback_invariants_ok": bool(zero_ok), "records_cover_all_arms_reps_controls_each_lead": bool(cover_ok),
             "score_ok": bool(sc.get("ok")), "anchor_cycles_ok": bool(anchor_ok), "anchor_s43_ok": bool(sc.get("anchor_s43_ok")),
             "ws10_two_paths_ok": bool(sc.get("ws10_crosscheck_ok")), "control_gate_e2_ok": bool(sc.get("control_gate_ok")),
             "selfcheck_ok": bool(selfchk.get("ok")), "budget_used_within_cap": bool(RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS),
             "projected_formal_within_remaining_with_reserve": bool(proj_safe + 300.0 <= remaining)}
    ok = all(gates.values())
    bench = {"schema": "research_v2_r2_ext.resource_bench/1", "scope": "diag", "ids": ids, "gpu": gpu,
             "diag_gpu_seconds_used": used_diag, "diag_gpu_hours": used_diag / 3600.0,
             "measurements": {"diag_traj_wall_s": traj_w, "restart_wall_s": rest_w, "score_cycle_wall_s": score_w,
                              "per_arm_trajectory_s_max": float(max(arm_secs)), "per_arm_trajectory_s_max_all": float(max(arm_secs)),
                              "overhead_est_s": float(max(overheads)), "formal_traj_est_s": float(formal_traj_est)},
             "conservative_per_formal_cycle_est_s": per_cycle_est, "projected_formal_gpu_seconds": proj, "projected_formal_with_1p15_margin_s": proj_safe,
             "remaining_gpu_seconds_after_diag": remaining, "budget_cap_s": RX.BUDGET_GPU_SECONDS, "reserve_s": 300.0,
             "projection_ok": bool(proj_safe + 300.0 <= remaining), "at": RX.timestamp()}
    RX.atomic_json(base / "resource_bench.json", bench)
    summary = {"schema": "research_v2_r2_ext.diagnostic_summary/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "scope": "diag", "ids": ids,
               "gates": gates, "ok": ok, "diag_gpu_seconds": used_diag, "projected_formal_s": proj_safe,
               "score_summary": {"path": str(base / "score/score_summary.json"), "sha256": _sha(base / "score/score_summary.json"), "ok": sc.get("ok")},
               "selfcheck": selfchk, "anchor_cycles_ok": bool(anchor_ok), "anchor_s43_ok": bool(sc.get("anchor_s43_ok")),
               "control_gate_ok": bool(sc.get("control_gate_ok")), "trajectory_equivalence_ok": bool(eq_ok),
               "budget_snapshot": RX.budget_snapshot(), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"],
               "lock_sha256": _sha(lock_p), "at": RX.timestamp()}
    RX.atomic_json(base / "diagnostic_summary.json", summary)
    RX.ledger_add("note", stage="R2ext-E1-diag-done", ok=ok, gates=gates, diag_gpu_seconds=used_diag, projected_formal_s=proj_safe)
    return summary


def cmd_ready(a) -> int:
    RX.require_run_id()
    diag_p = RX.RUN_DIR / "diag/diagnostic_summary.json"
    if not diag_p.is_file() or not RX.read_json(diag_p).get("ok"):
        raise SystemExit("diagnostic summary missing or not ok")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    ready = {"schema": "research_v2_r2_ext.ready/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "state": "R2EXT_READY_FOR_FORECAST",
             "at": RX.timestamp(), "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"],
             "code_fingerprint": rec["code_fingerprint"], "record_git_head": rec["git_head"], "current_git_head": RX.git_head(),
             "areas": rec.get("areas"), "gpu_evidence": rec.get("gpu_evidence"),
             "diagnostic_summary_sha256": _sha(diag_p), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"]}
    RX.atomic_json(RX.RUN_DIR / "diag/ready.json", ready)
    RX.set_state("R2EXT_READY_FOR_FORECAST", ready_sha256=_sha(RX.RUN_DIR / "diag/ready.json"), consistency_record=rec["_record_path"],
                 consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    RX.ledger_add("note", stage="R2ext-E1-ready", ok=True, consistency_record=rec["_record_path"], sha256=rec["_record_sha256"])
    print("READY", json.dumps({"state": "R2EXT_READY_FOR_FORECAST", "record": rec["_record_path"], "record_sha256": rec["_record_sha256"]}), flush=True)
    return 0


def cmd_formal(a) -> int:
    RX.require_run_id()
    st = RX.read_state().get("state")
    if st != "R2EXT_READY_FOR_FORECAST":
        raise SystemExit(f"formal requires R2EXT_READY_FOR_FORECAST, found {st!r}")
    if not (RX.RUN_DIR / "diag/ready.json").is_file():
        raise SystemExit("diag/ready.json missing")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    scope = "formal"; base = RX.RUN_DIR / scope
    if (base / "score/records.jsonl").exists() or (base / "run_manifest.json").exists() or (base / "aifs").exists():
        raise SystemExit("formal outputs already exist — refusing to overwrite (archive or new run id)")
    (base / "da").mkdir(parents=True, exist_ok=True); (base / "aifs").mkdir(parents=True, exist_ok=True); (base / "score").mkdir(parents=True, exist_ok=True); (base / "cycles").mkdir(parents=True, exist_ok=True)
    lock_p = RX.RUN_DIR / "prereg/input_lock.json"
    snap = {g["index"]: g for g in RX.gpu_snapshot()}
    avail = [i for i in RX.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
    if not avail:
        raise SystemExit(f"no idle authorised GPU 2/3: {snap}")
    gpus = avail[:2]
    bench = RX.read_json(RX.RUN_DIR / "diag/resource_bench.json")
    planned = float(bench["projected_formal_with_1p15_margin_s"])
    b = RX.check_budget(planned, reserve=300.0)
    per_cycle_est = float(bench["conservative_per_formal_cycle_est_s"])
    RX.ledger_add("note", stage="R2ext-E2-formal-start", gpus=gpus, planned_gpu_seconds=planned, budget_before=b,
                  consistency_record=rec["_record_path"], consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    # fixed cluster → GPU assignment (all 4 phases of a date cluster together; fixed for all arms)
    cluster_gpu = {c: (gpus[0] if (len(gpus) == 1 or c < 6) else gpus[1]) for c in range(12)}
    cycles_by_gpu = {g: [] for g in gpus}
    for cfg in RX.CYCLES:
        cycles_by_gpu[cluster_gpu[cfg["cluster"]]].append(cfg["sample_id"])
    RX.atomic_json(base / "cluster_gpu_assignment.json", {"cluster_gpu": {str(k): v for k, v in cluster_gpu.items()}, "cycles_by_gpu": cycles_by_gpu,
                                                          "rule": "date clusters 0–5 on first idle GPU, 6–11 on second idle GPU; all 7 arms on one GPU per cycle"})
    # DA both seeds for all 48 (parallel, one per GPU)
    da_results = {}
    def run_da(s, g):
        return _run_da(scope, list(RX.FIXED_IDS), lock_p, g, s, stage_prefix="R2ext")
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_da, s, gpus[i % len(gpus)]) for i, s in enumerate(RX.SEEDS)]
        for f in futs:
            res = f.result(); da_results[str(res["seed"])] = res
    for sid in RX.FIXED_IDS:
        _build_delta_manifest(scope, sid)
    # two independent single-GPU queues; per-cycle atomic marker
    failures = []; results = []
    keep_sample_sid = "20210105T00Z"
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
        RX.ledger_add("note", stage="R2ext-E2-formal-failed", failures=failures[:5])
        print("FORMAL_FAILED", json.dumps({"failures": failures[:3]}), flush=True)
        return 1
    # verify all 48 done markers
    for sid in RX.FIXED_IDS:
        dp = base / "cycles" / f"cycle_{sid}_DONE.json"
        if not dp.is_file() or not RX.read_json(dp).get("ok"):
            raise SystemExit(f"missing cycle done marker: {dp}")
    # merge scoring (CPU aggregation)
    rm = _run_stage([str(RX.REPO_PY), "scripts/research_v2_r2_ext_score.py", "merge", "--scope", "formal", "--out", str(base / "score"), "--lock", str(lock_p)],
                    stage="R2ext-formal-score-merge", scope=scope, gpu_index=None, timeout=7200)
    if rm["returncode"] != 0 or not (base / "score/score_summary.json").is_file():
        RX.ledger_add("note", stage="R2ext-E2-formal-merge-failed", rc=rm["returncode"], log=rm["log"])
        print("FORMAL_MERGE_FAILED", json.dumps(rm), flush=True)
        return 1
    sc = RX.read_json(base / "score/score_summary.json")
    if not sc.get("ok"):
        RX.ledger_add("note", stage="R2ext-E2-formal-score-gate-failed", summary={k: sc.get(k) for k in ("anchor_cycles_ok", "anchor_s43_ok", "ws10_crosscheck_ok", "ok")})
        print("FORMAL_SCORE_GATE_FAILED", json.dumps({k: sc.get(k) for k in ("anchor_cycles_ok", "anchor_s43_ok", "ws10_crosscheck_ok", "ok")}), flush=True)
        return 1
    ledger_now = RX.ledger_events(); gpu_used = RX.gpu_seconds_used()
    if gpu_used > RX.BUDGET_GPU_SECONDS + 1e-9:
        RX.mark_blocked("BLOCKED_BUDGET", f"formal GPU usage {gpu_used:.1f}s exceeds cap {RX.BUDGET_GPU_SECONDS}s", resource=True)
        return 1
    kept = {"sample_cycle_fields_kept": keep_sample_sid, "note": "per-cycle large trajectory fields were streamed to scoring then deleted except the audited sample cycle; all input/output SHA256 recorded in trajectory/cycle records"}
    RX.atomic_json(base / "kept_fields.json", kept)
    run_manifest = {"schema": "research_v2_r2_ext.forecast_run_manifest/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "stage": "R2EXT_FORECAST_COMPLETE",
                    "at": RX.timestamp(), "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"], "plan": RX.plan_checks(),
                    "input_lock_sha256": _sha(lock_p), "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
                    "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"], "code_fingerprint": rec["code_fingerprint"],
                    "gpus": gpus, "cluster_gpu": {str(k): v for k, v in cluster_gpu.items()}, "cycles_by_gpu": cycles_by_gpu,
                    "da_results": da_results, "cycle_results": sorted(results, key=lambda x: x["sample_id"]),
                    "n_formal_cycles": 48, "n_main_records": sc["n_records"], "n_lead0_records": sc["n_lead0_records"],
                    "score_summary": {"path": str(base / "score/score_summary.json"), "sha256": _sha(base / "score/score_summary.json"), "ok": sc["ok"]},
                    "score_records_sha256": sc["records_sha256"], "score_lead0_records_sha256": sc["lead0_records_sha256"],
                    "kept_fields": kept, "budget": RX.budget_snapshot(), "budget_cap_s": RX.BUDGET_GPU_SECONDS,
                    "ledger_events": len(ledger_now), "budget_within_cap": bool(gpu_used <= RX.BUDGET_GPU_SECONDS),
                    "stop_rule": "E3 analysis/decision CPU only; no training, no R3/FVL/DIO, no longer lead, no cycling, no 2022/2023 unsealing"}
    RX.atomic_json(base / "run_manifest.json", run_manifest)
    RX.atomic_json(base / "forecast_complete.json", {"state": "R2EXT_FORECAST_COMPLETE", "at": RX.timestamp(), "run_manifest_sha256": _sha(base / "run_manifest.json"),
                                                     "main_records": sc["n_records"], "lead0_records": sc["n_lead0_records"], "gpu_seconds_used": gpu_used})
    RX.set_state("R2EXT_FORECAST_COMPLETE", run_manifest_sha256=_sha(base / "run_manifest.json"), score_summary_sha256=_sha(base / "score/score_summary.json"))
    RX.ledger_add("note", stage="R2ext-E2-formal-complete", ok=True, cycles=48, gpu_seconds_used=gpu_used, budget_snapshot=RX.budget_snapshot())
    print("FORMAL_DONE", json.dumps({"cycles": 48, "main_records": sc["n_records"], "lead0_records": sc["n_lead0_records"], "gpu_seconds_used": gpu_used,
                                     "gpu_hours_used": gpu_used / 3600.0, "remaining_s": RX.budget_snapshot()["remaining_seconds"], "score_ok": sc["ok"]}), flush=True)
    return 0


def cmd_finalize(a) -> int:
    RX.require_run_id()
    dec_p = Path(a.decision); dec = RX.read_json(dec_p)
    allowed = ("R2EXT_COMPLETE", "R2EXT_BLOCKED", "R2EXT_BLOCKED_RESOURCE")
    if dec.get("schema") != "research_v2_r2_ext.decision/1" or dec.get("status") not in allowed:
        raise SystemExit(f"invalid decision file {dec_p}")
    status = dec["status"]
    ready = RX.read_json(RX.RUN_DIR / "formal/run_manifest.json") if (RX.RUN_DIR / "formal/run_manifest.json").is_file() else {}
    out = {"schema": "research_v2_r2_ext.final_state/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "at": RX.timestamp(),
           "decision_path": str(dec_p), "decision_sha256": _sha(dec_p), "status": status, "state": status, "git_head": RX.git_head(),
           "code_sha256": RX.code_sha256()["sha256"], "plan": RX.plan_checks(), "consistency_record": ready.get("consistency_record"),
           "consistency_record_sha256": ready.get("consistency_record_sha256"), "budget": RX.budget_snapshot()}
    RX.atomic_json(dec_p.parent / "final_state.json", out)
    RX.set_state(status, decision_sha256=_sha(dec_p), final_state_sha256=_sha(dec_p.parent / "final_state.json"))
    RX.ledger_add("note", stage="R2ext-E3-final", status=status, decision_sha256=_sha(dec_p))
    print("FINALIZE", json.dumps({"status": status, "decision_sha256": _sha(dec_p)}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag"); d.add_argument("--gpu", type=int, default=3); d.add_argument("--ids", nargs="*", default=None)
    r = sub.add_parser("ready"); r.add_argument("--record", default="auto")
    f = sub.add_parser("formal"); f.add_argument("--record", default="auto"); f.add_argument("--resume", action="store_true")
    fin = sub.add_parser("finalize"); fin.add_argument("--decision", required=True)
    a = ap.parse_args()
    if a.cmd == "diag":
        return cmd_diag(a)
    if a.cmd == "ready":
        return cmd_ready(a)
    if a.cmd == "formal":
        return cmd_formal(a)
    return cmd_finalize(a)


if __name__ == "__main__":
    sys.exit(main())
