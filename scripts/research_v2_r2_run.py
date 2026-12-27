#!/usr/bin/env python3
"""Research V2 · R2 orchestrator: diag (R2.1) → ready → formal (R2.2) → finalize (R2.3 state).

Every GPU process (DA / AIFS main / new-process restart / scoring / diagnostics) is launched as a subprocess pinned
to an idle physical GPU 2/3 and its whole-process wall is ledgered in the new R2 budget (≤14,400 GPU s).  AIFS and DA
communicate only through SHA-verified delta manifests; no target enters DA/AIFS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2.r2 import forecast as FC  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.consistency.guard import require_pass_record  # noqa: E402

_LEDGER_LOCK = threading.Lock()


def _sha(p) -> str:
    return R2.sha_file(p)


def _gpu_uuid(index: int) -> str | None:
    for g in R2.R.gpu_snapshot():
        if g["index"] == index:
            return g["uuid"]
    return None


def _run_stage(cmd: list[str], *, stage: str, scope: str, gpu_index: int | None = None, sample_id: str | None = None,
               env_extra: dict | None = None, timeout: int | None = None) -> dict:
    log_dir = R2.RUN_DIR / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{scope}_{stage}" + (f"_{sample_id}" if sample_id else "")
    log = log_dir / f"{tag}.log"
    env = dict(os.environ); env.update(env_extra or {})
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    t0 = time.time(); rc = None
    with log.open("a") as f:
        f.write(f"\n### {R2.timestamp()} stage={stage} gpu={gpu_index} sample={sample_id} cmd={' '.join(cmd)}\n"); f.flush()
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124; f.write(f"\nTIMEOUT after {timeout}s\n")
    wall = round(time.time() - t0, 2)
    ev = {"event": "inference" if gpu_index is not None else "note", "phase": "R2", "stage": stage, "scope": scope,
          "sample_id": sample_id, "gpu_index": gpu_index, "gpu_uuid": _gpu_uuid(gpu_index) if gpu_index is not None else None,
          "gpu_seconds": wall if gpu_index is not None else 0.0, "wall_s": wall, "rc": rc, "log": str(log),
          "cmd": " ".join(cmd)}
    with _LEDGER_LOCK:
        R2.ledger_add(**ev)
    print(f"STAGE {stage} {sample_id or ''} gpu={gpu_index} rc={rc} wall={wall}s", flush=True)
    return {**ev, "returncode": rc}


def _check_gpu_idle(gpu: int) -> dict:
    if gpu not in R2.DEVICE_INDICES:
        raise PermissionError(f"physical GPU {gpu} not allowed")
    snap = {g["index"]: g for g in R2.R.gpu_snapshot()}
    g = snap.get(gpu)
    if g is None or g["memory_used_MiB"] >= 1024 or g["utilization_pct"] >= 10:
        raise RuntimeError(f"GPU {gpu} is not idle: {g}")
    return g


def _build_delta_manifest(scope: str, sid: str) -> tuple[Path, str]:
    da = R2.RUN_DIR / scope / "da"; seeds = {}
    for s in R2.SEEDS:
        meta = R2.read_json(da / f"s{s}" / f"meta_{sid}_s{s}.json")
        rel = f"s{s}/delta_{sid}_s{s}.npz"
        fp = da / rel
        if not fp.is_file() or _sha(fp) != meta["delta_file"]["sha256"]:
            raise PermissionError(f"delta file SHA mismatch for {sid} seed {s}")
        if meta["sample_id"] != sid or meta["seed"] != s:
            raise PermissionError("delta meta cycle/seed mismatch")
        seeds[str(s)] = {"file": rel, "sha256": meta["delta_file"]["sha256"], "arms": {"NC": "NC", "META": "META", "REAL": "REAL"},
                         "obs_stats_sha256": meta["obs_stats"]["content_sha256"]}
    cfg = {c["sample_id"]: c for c in R2.CYCLES}[sid]
    man = {"schema": "research_v2_r2.delta_manifest/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "scope": scope, "cycle": sid,
           "valid_utc": cfg["valid_utc"], "valid_t_plus_6_utc": cfg["valid_t_plus_6_utc"], "seeds": seeds,
           "note": "DA→AIFS exchange manifest: delta arrays NC/META/REAL only; no observations, no target / ERA5"}
    path = da / f"cycle_{sid}_delta_manifest.json"; R2.atomic_json(path, man)
    return path, _sha(path)


def _probe_response(scope: str, ids: list[str]) -> dict:
    latw = MT.LAT_W[:, None].astype(np.float64)
    def load(p):
        a, _ = WB.load_state15(p); return a
    def wrms(a, b):
        d = a.astype(np.float64) - b.astype(np.float64)
        return np.sqrt(((d * d) * latw[None, :, :]).sum((1, 2)) / MT.DEN_UNIT)
    out = {}
    all_ok = True
    for sid in ids:
        d = R2.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
        bg1 = load(d / f"pred_lead6_{sid}_BG_r1.npz"); bg2 = load(d / f"pred_lead6_{sid}_BG_r2.npz")
        zero = load(d / f"pred_lead6_{sid}_BG_zero_r1.npz"); rest = load(d / f"pred_lead6_{sid}_BG_restart_r1.npz")
        noise = np.maximum.reduce([wrms(bg2, bg1), wrms(zero, bg1), wrms(rest, bg1)])
        recs = {}
        for pname, ch in (("surface_2t_plus0p5K", "2t"), ("upper_t500_plus0p5K", "t_500")):
            pr = load(d / f"probe_{pname}_{sid}.npz")
            resp = wrms(pr, bg1)
            i = MT.IDX[ch]
            ok = bool(resp[i] > noise[i] and resp[i] > 0)
            recs[pname] = {"channel": ch, "response_rms": float(resp[i]), "zero_path_noise_max_rms": float(noise[i]),
                           "ratio": (float(resp[i] / noise[i]) if noise[i] > 0 else None), "ok": ok,
                           "all82_response_rms": resp.tolist(), "max_other_channel_response": float(np.max(np.delete(resp, i)))}
            all_ok = all_ok and ok
        out[sid] = recs
    doc = {"schema": "research_v2_r2.probe_response/1", "scope": scope, "synthetic_only": True, "note": "synthetic +0.5 K single-channel probes on the fixed diagnostic subset only; never skill scores; response must exceed the max BG repeat/zero/restart zero-path noise in that channel",
           "ids": ids, "per_cycle": out, "all_ok": all_ok, "at": R2.timestamp()}
    path = R2.RUN_DIR / scope / "probe_response.json"; R2.atomic_json(path, doc)
    return {"path": str(path), "sha256": _sha(path), "all_ok": all_ok}



def _finish_diag(scope: str, gpu: int, ids: list[str], lock_p: Path) -> int:
    base = R2.RUN_DIR / scope
    score_sum = R2.read_json(base / "score/score_summary.json")
    pr = _probe_response(scope, ids)
    selfcheck = R2.read_json(base / "selfcheck.json") if (base / "selfcheck.json").is_file() else {"ok": False}
    # real measured cost + projection of the complete 48-cycle formal run (all diagnostic attempts count in the budget; projection uses last rc=0 measurements)
    all_ev = [e for e in R2.ledger_events() if e.get("scope") == scope and float(e.get("gpu_seconds", 0) or 0) > 0]
    used_diag = sum(float(e["gpu_seconds"]) for e in all_ev)
    good = [e for e in all_ev if int(e.get("rc", -1)) == 0]
    def last_by_sample(stage: str, samples: list[str]) -> list[float]:
        out = []
        for sid in samples:
            hits = [float(e["gpu_seconds"]) for e in good if e.get("stage") == stage and e.get("sample_id") == sid]
            if not hits:
                raise RuntimeError(f"no successful {stage} ledger event for {sid}")
            out.append(hits[-1])
        return out
    main_wall = last_by_sample("R2-diag-aifs-main", ids)
    rest_wall = last_by_sample("R2-diag-aifs-restart", ids)
    da_wall = last_by_sample("R2-diag-da", [f"s{s}" for s in R2.SEEDS])
    score_hits = [float(e["gpu_seconds"]) for e in good if e.get("stage") == "R2-diag-score"]
    if not score_hits:
        raise RuntimeError("no successful R2-diag-score ledger event")
    score_wall = score_hits[-1]
    probe_fwd = []
    for sid in ids:
        rec = R2.read_json(base / f"aifs/cycle_{sid}/cycle_record_{sid}.json")
        probe_fwd.append(sum(float(p["forward_seconds"]) for p in rec.get("probes", {}).values()))
    main_proj = [max(0.0, m - p) for m, p in zip(main_wall, probe_fwd)]
    proj = 48.0 * (sum(main_proj) / max(1, len(main_proj)) + sum(rest_wall) / max(1, len(rest_wall))) \
        + 2.0 * 48.0 * (sum(da_wall) / max(1, len(da_wall)) / float(len(ids))) + (score_wall / float(len(ids))) * 48.0
    proj_safe = proj * 1.25
    remaining = R2.BUDGET_GPU_SECONDS - R2.gpu_seconds_used()
    gates = {
        "all_4_diag_cycles": len(ids) == 4 and all((base / f"aifs/cycle_{sid}/cycle_record_{sid}.json").is_file() for sid in ids),
        "identities_ok": all(R2.read_json(base / f"aifs/cycle_{sid}/cycle_record_{sid}.json").get("identity_vs_archived_xb", {}).get("ok") for sid in ids),
        "writeback_and_zero_ok": all(R2.read_json(base / f"aifs/cycle_{sid}/cycle_record_{sid}.json").get("ok") for sid in ids),
        "restart_ok": all(R2.read_json(base / f"aifs/cycle_{sid}/restart_{sid}.json").get("ok") for sid in ids),
        "score_ok": bool(score_sum.get("ok")), "anchor_s43_ok": bool(score_sum.get("anchor_s43_ok")), "control_gate_ok": bool(score_sum.get("control_gate_ok")),
        "ws10_two_paths_ok": bool(score_sum.get("ws10_crosscheck_ok")), "probe_response_ok": bool(pr["all_ok"]), "selfcheck_ok": bool(selfcheck.get("ok")),
        "budget_used_within_cap": bool(R2.gpu_seconds_used() <= R2.BUDGET_GPU_SECONDS),
        "projected_formal_within_remaining_with_reserve": bool(proj_safe + 300.0 <= remaining),
    }
    ok = all(gates.values())
    bench = {"schema": "research_v2_r2.resource_bench/1", "scope": scope, "diag_ids": ids, "gpu": gpu,
             "diag_gpu_seconds_used": used_diag, "diag_gpu_hours": used_diag / 3600.0,
             "all_diagnostic_attempts_events": all_ev,
             "measured_per_diag_cycle_latest_ok": {"aifs_main_wall_s": main_wall, "aifs_restart_wall_s": rest_wall, "probe_forward_s": probe_fwd,
                                                    "da_process_wall_s": da_wall, "score_process_wall_s": score_wall},
             "projected_formal_gpu_seconds": proj, "projected_formal_with_1p25_margin_s": proj_safe,
             "remaining_gpu_seconds_after_diag": remaining, "budget_cap_s": R2.BUDGET_GPU_SECONDS, "reserve_s": 300.0,
             "projection_ok": bool(proj_safe + 300.0 <= remaining), "at": R2.timestamp()}
    R2.atomic_json(base / "resource_bench.json", bench)
    summary = {"schema": "research_v2_r2.diagnostic_summary/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "scope": scope, "ids": ids,
               "gates": gates, "ok": ok, "score_summary": {"path": str(base / "score/score_summary.json"), "sha256": _sha(base / "score/score_summary.json"), "ok": score_sum.get("ok")},
               "anchor_s43_lead0_bitwise": score_sum.get("anchor_s43_ok"), "control_gate_ok": score_sum.get("control_gate_ok"),
               "probe_response": pr, "selfcheck": {"path": str(base / "selfcheck.json"), "sha256": _sha(base / "selfcheck.json") if (base / "selfcheck.json").is_file() else None, "ok": selfcheck.get("ok")},
               "resource_bench": str(base / "resource_bench.json"), "gpu_seconds_diag": used_diag, "budget_snapshot": R2.budget_snapshot(),
               "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"], "lock_sha256": _sha(lock_p), "at": R2.timestamp()}
    R2.atomic_json(base / "diagnostic_summary.json", summary)
    R2.ledger_add("note", stage="R2.1-diag-done", ok=ok, gates=gates, gpu_seconds_diag=used_diag, projected_formal_s=proj_safe)
    print("DIAG_DONE", json.dumps({"ok": ok, "gates": gates, "diag_gpu_s": used_diag, "projected_formal_s": proj_safe, "remaining_s": remaining}), flush=True)
    return 0 if ok else 1


def cmd_diag(a) -> int:
    R2.require_run_id()
    st_now = R2.read_state().get("state")
    if st_now not in ("R2_PREREGISTERED", "R2_READY_FOR_FORECAST"):
        raise SystemExit(f"diag requires R2_PREREGISTERED or R2_READY_FOR_FORECAST (revalidation), found {st_now!r}")
    if st_now == "R2_READY_FOR_FORECAST":
        R2.ledger_add("note", stage="R2.1-diag-revalidation", reason="engineering seam-check fix before formal retry")
    lock_p = R2.RUN_DIR / "prereg/input_lock.json"
    if not lock_p.is_file():
        raise SystemExit("prereg input_lock missing")
    gpu = int(a.gpu); _check_gpu_idle(gpu)
    ids = list(R2.DIAG_IDS); scope = "diag"
    base = R2.RUN_DIR / scope; (base / "da").mkdir(parents=True, exist_ok=True); (base / "aifs").mkdir(parents=True, exist_ok=True); (base / "score").mkdir(parents=True, exist_ok=True)
    R2.ledger_add("note", stage="R2.1-diag-start", gpu=gpu, ids=ids, lock_sha256=_sha(lock_p))
    # 1) DA processes (both seeds, real model loader / views / GPU)
    for s in R2.SEEDS:
        cmd = [str(R2.REPO_PY), "scripts/research_v2_r2_da.py", "--seed", str(s), "--out", str(base / f"da/s{s}"), "--lock", str(lock_p),
               "--ids", *ids, "--scope", scope]
        r = _run_stage(cmd, stage="R2-diag-da", scope=scope, gpu_index=gpu, sample_id=f"s{s}", timeout=3600)
        if r["returncode"] != 0 or not (base / f"da/s{s}/manifest_s{s}.json").is_file():
            raise SystemExit(f"diagnostic DA failed seed {s} rc={r['returncode']} log={r['log']}")
    for sid in ids:
        _build_delta_manifest(scope, sid)
    # 2) AIFS main + new-process restart per diagnostic cycle (probes included for diagnostic only)
    for sid in ids:
        out = base / "aifs" / f"cycle_{sid}"
        man_p, man_sha = _build_delta_manifest(scope, sid)
        cmd = [str(R2.AIFS_VENV_PY), "scripts/research_v2_r2_aifs.py", "forecast", "--cycle", sid, "--out", str(out),
               "--delta-manifest", str(man_p), "--delta-manifest-sha", man_sha, "--scope", scope, "--probes", "--lock", str(lock_p)]
        r = _run_stage(cmd, stage="R2-diag-aifs-main", scope=scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=3600)
        recp = out / f"cycle_record_{sid}.json"
        if r["returncode"] != 0 or not recp.is_file() or not R2.read_json(recp).get("ok"):
            raise SystemExit(f"diagnostic AIFS main failed {sid} rc={r['returncode']} log={r['log']}")
        rec = R2.read_json(recp)
        if not (rec.get("identity_vs_archived_xb", {}).get("ok") and rec.get("n_main", 0) == 0):
            raise SystemExit(f"diagnostic D(B) identity failed {sid}")
        state_p = out / rec["base_state"]["file"]; state_sha = rec["base_state"]["sha256"]
        cmd2 = [str(R2.AIFS_VENV_PY), "scripts/research_v2_r2_aifs.py", "restart", "--cycle", sid, "--out", str(out),
                "--state", str(state_p), "--state-sha", state_sha, "--lock", str(lock_p)]
        r2 = _run_stage(cmd2, stage="R2-diag-aifs-restart", scope=scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=3600)
        rr = out / f"restart_{sid}.json"
        if r2["returncode"] != 0 or not rr.is_file() or not R2.read_json(rr).get("ok"):
            raise SystemExit(f"diagnostic restart failed {sid} rc={r2['returncode']} log={r2['log']}")
        if R2.read_json(rr).get("new_process_pid") == rec.get("env", {}).get("pid"):
            raise SystemExit("restart was not a new process")
        state_p.unlink(missing_ok=True)                                    # temporary native state cleaned after verified restart
    # 3) scoring chain + probe response + selfcheck
    cmd = [str(R2.REPO_PY), "scripts/research_v2_r2_score.py", "--scope", scope, "--out", str(base / "score"), "--ids", *ids, "--lock", str(lock_p)]
    rs = _run_stage(cmd, stage="R2-diag-score", scope=scope, gpu_index=gpu, timeout=7200)
    if rs["returncode"] != 0 or not (base / "score/score_summary.json").is_file():
        raise SystemExit(f"diagnostic scoring failed rc={rs['returncode']} log={rs['log']}")
    score_sum = R2.read_json(base / "score/score_summary.json")
    pr = _probe_response(scope, ids)
    sc_cmd = [str(R2.REPO_PY), "scripts/research_v2_r2_selfcheck.py", "--out", str(base / "selfcheck.json"), "--lock", str(lock_p)]
    sc = _run_stage(sc_cmd, stage="R2-diag-selfcheck", scope=scope, gpu_index=None, timeout=600)
    selfcheck = R2.read_json(base / "selfcheck.json") if (base / "selfcheck.json").is_file() else {"ok": False}
    return _finish_diag(scope, gpu, ids, lock_p)

def cmd_ready(a) -> int:
    R2.require_run_id()
    diag_sum_p = R2.RUN_DIR / "diag/diagnostic_summary.json"
    if not diag_sum_p.is_file() or not R2.read_json(diag_sum_p).get("ok"):
        raise SystemExit("diagnostic summary missing or not ok")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    ready = {"schema": "research_v2_r2.ready/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "state": "R2_READY_FOR_FORECAST", "at": R2.timestamp(),
             "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"], "code_fingerprint": rec["code_fingerprint"],
             "record_git_head": rec["git_head"], "current_git_head": R2.git_head(), "areas": rec.get("areas"), "gpu_evidence": rec.get("gpu_evidence"),
             "diagnostic_summary_sha256": _sha(diag_sum_p), "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"]}
    R2.atomic_json(R2.RUN_DIR / "diag/ready.json", ready)
    R2.set_state("R2_READY_FOR_FORECAST", ready_sha256=_sha(R2.RUN_DIR / "diag/ready.json"), consistency_record=rec["_record_path"],
                 consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    R2.ledger_add("note", stage="R2.1-ready", ok=True, consistency_record=rec["_record_path"], sha256=rec["_record_sha256"])
    print("READY", json.dumps({"state": "R2_READY_FOR_FORECAST", "record": rec["_record_path"], "record_sha256": rec["_record_sha256"]}), flush=True)
    return 0


def _forecast_one_cycle(sid: str, scope: str, gpu: int, lock_p: Path, log_scope: str, resume: bool = False) -> dict:
    out = R2.RUN_DIR / scope / "aifs" / f"cycle_{sid}"
    recp = out / f"cycle_record_{sid}.json"; rrp = out / f"restart_{sid}.json"
    if resume and recp.is_file() and rrp.is_file() and R2.read_json(recp).get("ok") and R2.read_json(rrp).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "skipped_verified": True}
    man_p, man_sha = _build_delta_manifest(scope, sid)
    cmd = [str(R2.AIFS_VENV_PY), "scripts/research_v2_r2_aifs.py", "forecast", "--cycle", sid, "--out", str(out),
           "--delta-manifest", str(man_p), "--delta-manifest-sha", man_sha, "--scope", scope, "--lock", str(lock_p)]
    r = _run_stage(cmd, stage="R2-formal-aifs-main", scope=log_scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=3600)
    if r["returncode"] != 0 or not recp.is_file() or not R2.read_json(recp).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "main", "rc": r["returncode"], "log": r["log"]}
    rec = R2.read_json(recp)
    state_p = out / rec["base_state"]["file"]; state_sha = rec["base_state"]["sha256"]
    cmd2 = [str(R2.AIFS_VENV_PY), "scripts/research_v2_r2_aifs.py", "restart", "--cycle", sid, "--out", str(out),
            "--state", str(state_p), "--state-sha", state_sha, "--lock", str(lock_p)]
    r2 = _run_stage(cmd2, stage="R2-formal-aifs-restart", scope=log_scope, gpu_index=gpu, sample_id=sid, env_extra={"ANEMOI_INFERENCE_NUM_CHUNKS": "32"}, timeout=1800)
    if r2["returncode"] != 0 or not rrp.is_file() or not R2.read_json(rrp).get("ok"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "rc": r2["returncode"], "log": r2["log"]}
    if R2.read_json(rrp).get("new_process_pid") == rec.get("env", {}).get("pid"):
        return {"sample_id": sid, "gpu": gpu, "ok": False, "stage": "restart", "reason": "same pid"}
    state_p.unlink(missing_ok=True)
    return {"sample_id": sid, "gpu": gpu, "ok": True, "main_wall": r["wall_s"], "restart_wall": r2["wall_s"]}


def cmd_formal(a) -> int:
    R2.require_run_id()
    st = R2.read_state()
    if st.get("state") != "R2_READY_FOR_FORECAST":
        raise SystemExit(f"formal requires R2_READY_FOR_FORECAST, found {st.get('state')!r}")
    if not (R2.RUN_DIR / "diag/ready.json").is_file():
        raise SystemExit("diag/ready.json missing")
    rec = require_pass_record(a.record if a.record != "auto" else None, repo_root=ROOT, quiet=False, require_gpu_evidence=True)
    scope = "formal"; base = R2.RUN_DIR / scope
    if (base / "score/records.jsonl").exists() or (base / "run_manifest.json").exists():
        raise SystemExit("formal outputs already exist — refusing to overwrite (use a new run id / recovery rule)")
    (base / "da").mkdir(parents=True, exist_ok=True); (base / "aifs").mkdir(parents=True, exist_ok=True); (base / "score").mkdir(parents=True, exist_ok=True)
    lock_p = R2.RUN_DIR / "prereg/input_lock.json"
    # GPUs available among 2/3
    snap = {g["index"]: g for g in R2.R.gpu_snapshot()}
    avail = [i for i in R2.DEVICE_INDICES if i in snap and snap[i]["memory_used_MiB"] < 1024 and snap[i]["utilization_pct"] < 10]
    if not avail:
        raise SystemExit(f"no idle authorised GPU 2/3: {snap}")
    gpus = avail[:2]
    # budget pre-check vs projected formal cost from diagnostic bench
    bench = R2.read_json(R2.RUN_DIR / "diag/resource_bench.json")
    planned = float(bench["projected_formal_with_1p25_margin_s"])
    b = R2.check_budget(planned, reserve=300.0)
    R2.ledger_add("note", stage="R2-formal-start", gpus=gpus, planned_gpu_seconds=planned, budget_before=b, consistency_record=rec["_record_path"],
                  consistency_record_sha256=rec["_record_sha256"], code_fingerprint=rec["code_fingerprint"])
    # fixed cluster → GPU assignment (all 4 phases of a date cluster stay together; fixed for all arms/reps/controls)
    cluster_gpu = {}
    for c in range(12):
        cluster_gpu[c] = gpus[0] if (len(gpus) == 1 or c < 6) else gpus[1]
    cycles_by_gpu = {g: [] for g in gpus}
    for cfg in R2.CYCLES:
        cycles_by_gpu[cluster_gpu[cfg["cluster"]]].append(cfg["sample_id"])
    R2.atomic_json(base / "cluster_gpu_assignment.json", {"cluster_gpu": {str(k): v for k, v in cluster_gpu.items()}, "cycles_by_gpu": cycles_by_gpu,
                                                          "rule": "date clusters 0–5 on first idle GPU, 6–11 on second idle GPU; a cycle's 7 arms, 2 replicates and both controls stay on the same GPU"})
    # 1) DA processes both seeds (parallel when two GPUs available)
    da_results = {}
    def run_da(s, g):
        cmd = [str(R2.REPO_PY), "scripts/research_v2_r2_da.py", "--seed", str(s), "--out", str(base / f"da/s{s}"), "--lock", str(lock_p),
               "--scope", scope]
        r = _run_stage(cmd, stage="R2-formal-da", scope=scope, gpu_index=g, sample_id=f"s{s}", timeout=7200)
        if r["returncode"] != 0 or not (base / f"da/s{s}/manifest_s{s}.json").is_file():
            raise RuntimeError(f"formal DA seed {s} failed rc={r['returncode']} log={r['log']}")
        m = R2.read_json(base / f"da/s{s}/manifest_s{s}.json")
        if m.get("n_cycles") != 48:
            raise RuntimeError(f"formal DA seed {s} incomplete n={m.get('n_cycles')}")
        return {"seed": s, "wall_s": r["wall_s"], "gpu": g, "manifest_sha256": _sha(base / f"da/s{s}/manifest_s{s}.json")}
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_da, s, gpus[i % len(gpus)]) for i, s in enumerate(R2.SEEDS)]
        for f in futs:
            res = f.result(); da_results[str(res["seed"])] = res
    for sid in R2.FIXED_IDS:
        _build_delta_manifest(scope, sid)
    # 2) formal AIFS forecasts: two independent single-GPU queues; fixed arm/replicate order per cycle
    failures = []; results = []
    def run_queue(g, ids_for_g):
        for sid in ids_for_g:
            if R2.stop_requested():
                failures.append({"sample_id": sid, "gpu": g, "reason": "STOP requested"}); return
            rem = R2.budget_snapshot()["remaining_seconds"]
            if rem < 300.0:
                failures.append({"sample_id": sid, "gpu": g, "reason": f"budget reserve hit: {rem:.1f}s"}); return
            try:
                rr = _forecast_one_cycle(sid, scope, g, lock_p, scope, resume=bool(a.resume))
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
        R2.atomic_json(base / "formal_failures.json", {"failures": failures, "results": results})
        R2.ledger_add("note", stage="R2-formal-forecast-failed", failures=failures[:5])
        print("FORMAL_FAILED", json.dumps({"failures": failures[:3]}), flush=True)
        return 1
    # verify all 48 cycles complete; then score
    for sid in R2.FIXED_IDS:
        if not (base / f"aifs/cycle_{sid}/cycle_record_{sid}.json").is_file() or not (base / f"aifs/cycle_{sid}/restart_{sid}.json").is_file():
            raise SystemExit(f"missing formal cycle artefacts for {sid}")
    score_gpu = gpus[-1]
    _check_gpu_idle(score_gpu)
    cmd = [str(R2.REPO_PY), "scripts/research_v2_r2_score.py", "--scope", scope, "--out", str(base / "score"), "--lock", str(lock_p)]
    rs = _run_stage(cmd, stage="R2-formal-score", scope=scope, gpu_index=score_gpu, timeout=10800)
    if rs["returncode"] != 0 or not (base / "score/score_summary.json").is_file():
        R2.ledger_add("note", stage="R2-formal-score-failed", rc=rs["returncode"], log=rs["log"])
        print("FORMAL_SCORE_FAILED", json.dumps(rs), flush=True); return 1
    score_sum = R2.read_json(base / "score/score_summary.json")
    if not score_sum.get("ok"):
        R2.ledger_add("note", stage="R2-formal-score-gate-failed", summary={k: score_sum.get(k) for k in ("control_gate_ok", "anchor_s43_ok", "ws10_crosscheck_ok")})
        print("FORMAL_SCORE_GATE_FAILED", json.dumps({k: score_sum.get(k) for k in ("control_gate_ok", "anchor_s43_ok", "ws10_crosscheck_ok")}), flush=True)
        return 1
    # 3) prune DA→AIFS delta arrays after scoring success (hashes preserved); record it
    pruned = []
    for sid in R2.FIXED_IDS:
        for s in R2.SEEDS:
            p = base / f"da/s{s}/delta_{sid}_s{s}.npz"
            if p.is_file():
                pruned.append({"path": str(p), "sha256": _sha(p), "bytes": p.stat().st_size})
                p.unlink()
    R2.atomic_json(base / "pruned_delta_files.json", {"note": "DA→AIFS delta exchange arrays removed after all 48 forecasts and scoring completed; full hashes remain in manifests/records",
                                                      "files": pruned, "at": R2.timestamp()})
    ledger_now = R2.ledger_events(); gpu_used = R2.gpu_seconds_used()
    if gpu_used > R2.BUDGET_GPU_SECONDS + 1e-9:
        R2.mark_blocked("BLOCKED_BUDGET", f"formal GPU usage {gpu_used:.1f}s exceeds cap {R2.BUDGET_GPU_SECONDS}s")
        return 1
    run_manifest = {"schema": "research_v2_r2.forecast_run_manifest/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "stage": "R2_FORECAST_COMPLETE",
                    "at": R2.timestamp(), "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"], "plan": R2.plan_checks(),
                    "input_lock_sha256": _sha(lock_p), "candidate_manifest_sha256": R2.CANDIDATE_MANIFEST_SHA256,
                    "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"], "code_fingerprint": rec["code_fingerprint"],
                    "gpus": gpus, "cluster_gpu": {str(k): v for k, v in cluster_gpu.items()}, "cycles_by_gpu": cycles_by_gpu,
                    "da_results": da_results, "forecast_results": sorted(results, key=lambda x: x["sample_id"]),
                    "n_formal_cycles": 48, "score_summary": {"path": str(base / "score/score_summary.json"), "sha256": _sha(base / "score/score_summary.json"), "ok": score_sum["ok"]},
                    "score_records_sha256": score_sum.get("records_sha256"), "pruned_delta_files_sha256": _sha(base / "pruned_delta_files.json"),
                    "budget": R2.budget_snapshot(), "budget_cap_s": R2.BUDGET_GPU_SECONDS, "ledger_events": len(ledger_now),
                    "ledger_events_final": ledger_now, "budget_within_cap": bool(gpu_used <= R2.BUDGET_GPU_SECONDS),
                    "stop_rule": "R2.3 analysis/decision CPU only; no R3/FVL, R4/DIO, long lead, cycling, retraining or 2022/2023 unsealing"}
    R2.atomic_json(base / "run_manifest.json", run_manifest)
    R2.atomic_json(base / "forecast_complete.json", {"state": "R2_FORECAST_COMPLETE", "at": R2.timestamp(), "run_manifest_sha256": _sha(base / "run_manifest.json"),
                                                     "score_records": 48 * 30, "gpu_seconds_used": gpu_used})
    R2.set_state("R2_FORECAST_COMPLETE", run_manifest_sha256=_sha(base / "run_manifest.json"), score_summary_sha256=_sha(base / "score/score_summary.json"))
    R2.ledger_add("note", stage="R2.2-formal-complete", ok=True, cycles=48, gpu_seconds_used=gpu_used, budget_snapshot=R2.budget_snapshot())
    print("FORMAL_DONE", json.dumps({"cycles": 48, "gpu_seconds_used": gpu_used, "gpu_hours_used": gpu_used / 3600.0,
                                     "remaining_s": R2.budget_snapshot()["remaining_seconds"], "score_ok": score_sum["ok"]}), flush=True)
    return 0


def cmd_finalize(a) -> int:
    R2.require_run_id()
    dec_p = Path(a.decision); dec = R2.read_json(dec_p)
    allowed = ("R2_PILOT_POSITIVE", "R2_PILOT_NEGATIVE", "R2_PILOT_INCONCLUSIVE", "R2_BLOCKED")
    if dec.get("schema") != "research_v2_r2.decision/1" or dec.get("verdict") not in allowed:
        raise SystemExit(f"invalid decision file {dec_p}")
    verdict = dec["verdict"]
    # R2_BLOCKED is a stop state too; allowed by plan
    ready = R2.read_json(R2.RUN_DIR / "formal/run_manifest.json") if (R2.RUN_DIR / "formal/run_manifest.json").is_file() else {}
    out = {"schema": "research_v2_r2.final_state/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "at": R2.timestamp(),
           "decision_path": str(dec_p), "decision_sha256": _sha(dec_p), "verdict": verdict, "subreason": dec.get("subreason"),
           "state": verdict, "git_head": R2.git_head(), "code_sha256": R2.code_sha256()["sha256"], "plan": R2.plan_checks(),
           "consistency_record": ready.get("consistency_record"), "consistency_record_sha256": ready.get("consistency_record_sha256"),
           "budget": R2.budget_snapshot()}
    R2.atomic_json(dec_p.parent / "final_state.json", out)
    R2.set_state(verdict, decision_sha256=_sha(dec_p), subreason=dec.get("subreason"), final_state_sha256=_sha(dec_p.parent / "final_state.json"))
    R2.ledger_add("note", stage="R2.3-final", verdict=verdict, subreason=dec.get("subreason"), decision_sha256=_sha(dec_p))
    print("FINALIZE", json.dumps({"verdict": verdict, "subreason": dec.get("subreason"), "decision_sha256": _sha(dec_p)}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag"); d.add_argument("--gpu", type=int, default=3)
    ds = sub.add_parser("diag-summary"); ds.add_argument("--gpu", type=int, default=3)
    r = sub.add_parser("ready"); r.add_argument("--record", default="auto")
    f = sub.add_parser("formal"); f.add_argument("--record", default="auto"); f.add_argument("--resume", action="store_true")
    fin = sub.add_parser("finalize"); fin.add_argument("--decision", required=True)
    a = ap.parse_args()
    if a.cmd == "diag-summary":
        R2.require_run_id()
        if R2.read_state().get("state") != "R2_PREREGISTERED":
            raise SystemExit(f"diag-summary requires R2_PREREGISTERED, found {R2.read_state().get('state')!r}")
        return _finish_diag("diag", int(a.gpu), list(R2.DIAG_IDS), R2.RUN_DIR / "prereg/input_lock.json")
    return {"diag": cmd_diag, "ready": cmd_ready, "formal": cmd_formal, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
