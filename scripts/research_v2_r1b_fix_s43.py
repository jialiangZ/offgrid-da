#!/usr/bin/env python3
"""Research V2 · R1b-fix · S43_CONFIRMATION — seed-43 paired confirmation + two-seed complete WB2 evaluation (plan
docs/RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md; P0 → P1 → P2 → P3).  Independent run root / authorisation / state; the historical run
20261225T072101Z (rev6) and the old R1b run 20261225T182136Z are read-only.  GPU code is debugged ONLY on an idle GPU 2/3 at the real entry
points (no CPU model forward / smoke); pure CPU phases are the device-independent statistics checks and the post-processing.

    export OFFGRID_DA_R1B_RUN_ID=<new UTC run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    .venv/bin/python scripts/research_v2_r1b_fix_s43.py prereg                          # P0: anchors, new authorisation (CPU)
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_s43.py stats-xc   # GPU: s43 A0 xc dump on the 288 stats cycles
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_s43.py stats-cpu # CPU: replay / independent operator check of obs_stats_s43
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_s43.py sens       # GPU: sensitivity / META invariance on s43
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_s43.py replay     # GPU: META_s43 reuse (bitwise full 2021 replay)
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_s43.py smoke      # GPU (diagnostic): training 8+4 steps + resume, score 3 cycles all arms + WS10
    .venv/bin/python scripts/research_v2_r1b_fix_s43.py close-p1                         # CPU: s43/p1/ready.json → S43_READY_FOR_TRAINING
    .venv/bin/python scripts/research_v2_r1b_fix_s43.py authorize --bind-record <PASS>   # bind the consistency PASS record (after the gate)
    tmux ... launch_guarded.py --id <id> --gpu 3 -- .venv/bin/python scripts/research_v2_r1b_fix_s43.py train [--resume|--final-only]
    tmux ... launch_guarded.py --id <id> --gpu 2 -- .venv/bin/python scripts/research_v2_r1b_fix_s43.py score --seed 42
    tmux ... launch_guarded.py --id <id> --gpu 2 -- .venv/bin/python scripts/research_v2_r1b_fix_s43.py score --seed 43
    .venv/bin/python scripts/research_v2_r1b_fix_s43.py decide                           # CPU (formal): joint bootstrap, seven metrics, verdict
    .venv/bin/python scripts/research_v2_r1b_fix_s43.py status
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

T_IMPORT0 = time.time()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2.r1b import s43 as S  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.dataset_v1.operator import bilinear  # noqa: E402
from offgrid_da.dataset_v1 import metar_view as V1M  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
import research_v2_r1b_fix_audit as A  # noqa: E402  (operator_float64, heldout_interpolate, HELDOUT map)
from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402
import torch  # noqa: E402

F = X.R1BFIX; OLD = S.OLD_R1B_RUN_DIR; OLDFIX = S.OLD_FIX_RUN_DIR; SEEDS = S.S43["seeds"]
ARMS = S.ARMS; PAIRS = S.PAIRS; HELDOUT_VARS = A.HELDOUT; HVARS = A.HVARS; N_CYCLES = S.S43["n_cycles"]; N_DAYS = S.S43["n_days"]
GPU_TOUCHED = False


# ---------------------------------------------------------------------------------------------- small helpers
def p1_dir(create: bool = True) -> Path:
    d = S.s43_dir() / "p1"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def p3_dir(create: bool = True) -> Path:
    d = S.s43_dir() / "p3"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def f2_dir(create: bool = True) -> Path:
    d = S.s43_dir() / "f2/REAL_s43_fix"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def smoke_dir(create: bool = True) -> Path:
    d = S.s43_dir() / "smoke"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def obs_stats_path(seed: int) -> Path:
    local = S.run_dir() / "b1" / f"obs_stats_s{seed}.json"
    if local.exists():
        return local                                                                                   # a byte-identical copy made at prereg (the content sha is verified by the anchors)
    return OLD / "b1" / f"obs_stats_s{seed}.json"                                                        # the locked statistics (read-only)


def sha_short(s): return (s[:12] + "…") if isinstance(s, str) else s


_N_EVENTS0 = None


def _ledger_baseline() -> None:
    global _N_EVENTS0
    if _N_EVENTS0 is None:
        _N_EVENTS0 = len(X.ledger_events())


def _ledger_tail(stage: str, **kw) -> float:
    """Ledger the rest of THIS process's GPU-occupied wall clock (whole-process wall minus the GPU seconds already ledgered by events this process added)."""
    _ledger_baseline()
    ev = X.ledger_events()[_N_EVENTS0:]; already = sum(float(e.get("gpu_seconds", 0) or 0) for e in ev)
    tail = round(max(0.0, (time.time() - T_IMPORT0) - already), 1)
    if tail > 0.0 or not ev:
        X.ledger_add("inference", stage=stage, gpu_seconds=tail, note="whole-process wall minus the GPU seconds already ledgered by this process", already_ledgered_s=round(already, 1), **kw)
    return tail


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def load_u(seed: int, path: Path, key: str, static: ST.StaticFields, obs_stats: dict, device) -> M.ObsIncrement:
    ck = torch.load(path, map_location="cpu", weights_only=False); sd_ = ck["ema"]["shadow"] if key == "ema" else ck["u"]
    st = ST.decade_stats(); u = M.ObsIncrement(static.raw, obs_stats, seed, st["mean"], st["std"]).to(device)
    u.load_state_dict({k: v.clone() for k, v in sd_.items()}, strict=True); u.eval(); return u


def ckpt_info(path: Path, key: str, recorded_sha: str | None = None) -> dict:
    sha = R.sha256_file(path)
    if recorded_sha is not None and sha != recorded_sha:
        raise SystemExit(f"checkpoint SHA mismatch {path}: {sha} != {recorded_sha}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return {"path": str(path), "sha256": sha, "key": key, "step": int(ck.get("step", 0)), "seed": int(ck.get("seed", -1)), "mode": ck.get("mode"),
            "best_step": int(ck["best_step"]) if key == "ema" and "best_step" in ck else None}


# ============================================================================================== P0: preregistration
def cmd_prereg(a) -> int:
    X.require_run_id()
    if not S.plan_checks()["ok"]:
        raise SystemExit(f"S43 plan check failed: {json.dumps(S.plan_checks())}")
    st_ = S.read_state() if S.state_path().exists() else {"state": "S43_PREREGISTERED"}
    no_formal_yet = (S.gpu_seconds_used("train") == 0.0 and S.gpu_seconds_used("score") == 0.0 and S.gpu_seconds_used("decide") == 0.0)
    if st_.get("state") not in ("S43_PREREGISTERED", "S43_BLOCKED") and not (st_.get("state") == "S43_READY_FOR_TRAINING" and no_formal_yet):
        raise SystemExit(f"prereg already registered and formal work has begun: state {st_.get('state')!r}")
    X.ledger_add("note", stage="S43-reprereg", from_state=st_.get("state"), note="authorisation rewritten for the current committed tree before any formal phase (engineering code change)")
    if st_.get("state") == "S43_BLOCKED":                                                               # re-register a pre-training engineering block: archive the marker (never delete) and rewrite the authorisation for the new tree
        hist_ = S.s43_dir() / "history"; hist_.mkdir(parents=True, exist_ok=True)
        for p_ in sorted(S.run_dir().glob("BLOCKED*")):
            import shutil as _sh
            _sh.move(str(p_), str(hist_ / (p_.name + ".archived"))); X.ledger_add("note", stage="S43-reprereg", archived_block=p_.name, note="pre-training engineering block archived; authorisation rewritten for the current committed tree")
    info = X.ensure_run_root()
    if X.RUN_ID in (S.S43["old_fix_run_id"], X.R1BFIX["old_r1b_run_id"]):
        raise SystemExit("the new run id must differ from the historical runs")
    if (S.run_dir() / "resume_authorization.json").exists():
        raise SystemExit("the new run root must not carry an old resume authorisation")
    gpu_before = R.gpu_snapshot(); load = R.shared_load_snapshot()
    import shutil
    for s_ in SEEDS:                                                                                     # self-contained run root: byte-identical copies of the two locked statistics files
        src_ = OLD / "b1" / f"obs_stats_s{s_}.json"; dst_ = S.run_dir() / "b1" / f"obs_stats_s{s_}.json"
        if not dst_.exists():
            shutil.copy2(src_, dst_)
        if R.sha256_file(dst_) != R.sha256_file(src_):
            raise SystemExit(f"obs_stats copy differs for seed {s_}")
    anc = {str(s): S.verify_anchors(s) for s in SEEDS}
    if not all(v["ok"] for v in anc.values()):
        bad = {f"seed{s}:{k}": {kk: v.get(kk) for kk in ("expected", "actual", "path")} for s, d in anc.items() for k, v in d.items() if k != "ok" and not v["ok"]}
        raise SystemExit(f"anchor verification failed: {json.dumps(bad, default=str)[:1200]}")
    # the historical entries must refuse this new run (fail-closed): no resume_authorization.json in the new root
    refusals = {}
    try:
        X.resume_authorization(); refusals["old_common_resume_authorization"] = "NOT_REFUSED"
    except PermissionError as e:
        refusals["old_common_resume_authorization"] = f"refused: {e}"
    try:
        import research_v2_r1b_fix_train as OT
        OT.precheck(); refusals["old_train_precheck"] = "NOT_REFUSED"
    except (PermissionError, SystemExit) as e:
        refusals["old_train_precheck"] = f"refused: {e}"
    try:
        import research_v2_r1b_fix_score as OS
        OS.f3_precheck(); refusals["old_score_f3_precheck"] = "NOT_REFUSED"
    except (PermissionError, SystemExit) as e:
        refusals["old_score_f3_precheck"] = f"refused: {e}"
    doc = {"experiment_id": S.EXP_ID, "substage": S.SUBSTAGE, "run_id": X.RUN_ID, "at": R.timestamp(), "git_head": R.git_head(), "plan": S.plan_checks(), "run_root": info,
           "anchors": anc, "init_sha_expected_s43": S.INIT_SHA[43], "nc_score_2021": {str(k): v for k, v in S.NC_SCORE_2021.items()}, "bg_score_2021": X.BG_SCORE_2021,
           "contract": {"innovation": F["innovation_contract"], "recipe": X.R1B, "thresholds": X.THRESHOLDS, "boot": S.S43["boot"], "states": list(S.S43["states"]), "phases": list(S.S43["phases"]),
                        "gpu_phases": list(S.S43["gpu_phases"]), "formal_phases": list(S.S43["formal_phases"]), "not_authorised": list(S.S43["not_authorised"])},
           "budget": {"gpu_seconds_total": S.S43["budget_gpu_seconds_total"], "historical_gpu_seconds": S.S43["historical_gpu_seconds"], "cumulative_cap_gpu_seconds": S.S43["cumulative_cap_gpu_seconds"],
                      "device": "GPU 2/3 only, one process pinned, <= 2 independent queues", "cpu_workers_per_task": 4, "hdd_peak_GiB": 5, "nvme_external_download": 0},
           "old_entry_refusals_on_new_run": refusals, "gpu_snapshot_before": gpu_before, "shared_load": load, "code_sha256": S.code_sha256()}
    R.atomic_json(S.s43_dir() / "prereg.json", doc)
    S.write_authorization(None)
    S.set_state("S43_PREREGISTERED", run_id=X.RUN_ID, plan_commit=S.S43["plan_commit"], code_sha256=S.code_sha256()["sha256"])
    print("PREREG", json.dumps({"run_id": X.RUN_ID, "ok": True, "refusals": refusals, "plan_sha_ok": doc["plan"]["content_sha256_ok"], "anchors_ok": {k: v["ok"] for k, v in anc.items()}, "gpu_snapshot": [(g["index"], g["memory_used_MiB"], g["utilization_pct"]) for g in gpu_before]}), flush=True)
    return 0


# ============================================================================================== P1: stats-xc (GPU)
def cmd_stats_xc(a) -> int:
    S.require_authorization("stats-xc", formal=False); dev_info = R.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    t0 = time.time(); ids = stats_cycle_ids(); assert len(ids) == 288
    stats_d = ST.decade_stats(); static = ST.StaticFields(); obs = D.load_obs_stats(Path(S.ANCHORS[43]["obs_stats_file"][0]), 43)
    base, base_info = B.load_a0_ema(43, device); g = static.tensor().to(device)
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]; std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids)
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if a.workers else {}
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
    out = p1_dir() / "xc_s43_stats288.npy"; arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(len(ids), 82, 121, 240)); lossless = True; per = []; gpu_s = 0.0
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            xb = batch["background_normalized"].to(device, non_blocking=True)
            torch.cuda.synchronize(); t1 = time.time()
            a0 = B.a0_forward(base, xb, g.expand(xb.shape[0], -1, -1, -1))
            torch.cuda.synchronize(); gpu_s += time.time() - t1
            xc64 = (a0["xc_norm"][0] * std_t[0] + mean_t[0]).cpu().numpy().astype(np.float64)
            x32 = xc64.astype(np.float32); lossless &= bool(np.array_equal(x32.astype(np.float64), xc64)); arr[i] = x32
            per.append({"sample_id": batch["sample_id"][0], "sha256_float32": R.sha256_array(x32)})
            if (i + 1) % 50 == 0:
                print(f"STATS-XC {i + 1}/288 t={time.time() - t0:.0f}s", flush=True)
    arr.flush(); del arr
    doc = {"ids": ids, "ids_sha256": X.ids_sha(ids), "n": len(ids), "path": str(out), "file_sha256": R.sha256_file(out), "lossless_float32": lossless, "per_cycle": per, "a0_sha256": base_info["sha256"],
           "a0_seed": 43, "state_stats_sha256": stats_d["state_stats_sha256"], "obs_stats_s43_sha256": obs["sha256"], "construction": "xc_n = A0_s43(background_normalized)['analysis']; xc64 = (xc_n * std + mean).astype(float64) (the fit_obs_stats / F1 construction)",
           "git_head": R.git_head(), "seconds": round(time.time() - t0, 1), "gpu_seconds_in_loop": round(gpu_s, 1), "device": dev_info}
    doc["ok"] = bool(lossless and doc["n"] == 288 and base_info["sha256"] == S.ANCHORS[43]["a0_best"][1])
    R.atomic_json(p1_dir() / "xc_dump_s43.json", doc)
    X.ledger_add("inference", stage="S43-stats-xc", gpu_seconds=round(time.time() - T_IMPORT0, 1), note="whole-process wall on the pinned GPU", ok=doc["ok"], device=os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("STATS-XC", json.dumps({"ok": doc["ok"], "seconds": doc["seconds"], "file_sha256": sha_short(doc["file_sha256"])}), flush=True); return 0 if doc["ok"] else 1


# ============================================================================================== P1: stats-cpu (CPU)
def cmd_stats_cpu(a) -> int:
    S.require_authorization("stats-cpu", formal=False)
    xc_doc = json.loads((p1_dir() / "xc_dump_s43.json").read_text())
    if not xc_doc["ok"] or not xc_doc["lossless_float32"] or R.sha256_file(Path(xc_doc["path"])) != xc_doc["file_sha256"]:
        raise SystemExit("s43 xc dump missing / not lossless / file changed")
    ids = stats_cycle_ids()
    if ids != xc_doc["ids"]:
        raise SystemExit("xc dump ids differ from the 288 statistics ids")
    arr = np.load(xc_doc["path"], mmap_mode="r"); ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids)
    kw = {"multiprocessing_context": "spawn", "worker_init_fn": D.worker_init_fn} if a.workers else {}
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=D.collate_r1b, **kw)
    obs = D.load_obs_stats(Path(S.ANCHORS[43]["obs_stats_file"][0]), 43); static = ST.StaticFields(); stats_d = ST.decade_stats()
    u = M.ObsIncrement(static.raw, obs, 43, stats_d["mean"], stats_d["std"])                                         # CPU: the operator only (no model forward)
    acc_np: dict = {}; acc_t64: dict = {k: D._Acc() for k in obs["keys"]}; acc_t32: dict = {k: D._Acc() for k in obs["keys"]}; acc_y: dict = {k: D._Acc() for k in obs["keys"]}; n = 0; n_tok = 0; h32_max = 0.0; t0 = time.time()

    def _acc(hp, hp32, src, toks):
        mx = 0.0
        if src == "metar":
            var = toks["variable"]
            for vid, var_ in OB.METAR_VARS.items():
                sel = var == vid
                if not sel.any():
                    continue
                vals = toks["slot_values"][sel]; acc_y[f"metar/{var_}"].add(vals[toks["slot_mask"][sel]])
                if not OB.SUPPORTED[(src, var_)]:
                    continue
                h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); m = toks["slot_mask"][sel] & ok[sel][:, None]
                h_s = h[sel][:, None]
                acc_t64[f"metar/{var_}"].add((vals - h_s)[m]); h3, _ = hp32[var_]; h3 = h3[0].numpy()[sel][:, None]; acc_t32[f"metar/{var_}"].add((vals - h3)[m])
                dif = np.abs(h3[:, 0] - h_s[:, 0]); mx = max(mx, float(dif[m.any(1)].max()) if m.any() else 0.0)
            return mx
        for var_ in (OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS):
            m = toks["masks"][var_]
            if not m.any():
                continue
            h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); vals = toks["values"][var_]
            acc_y[f"{src}/{var_}"].add(vals[m]); mm = m & ok; acc_t64[f"{src}/{var_}"].add((vals - h)[mm]); h3, _ = hp32[var_]; h3 = h3[0].numpy(); acc_t32[f"{src}/{var_}"].add((vals - h3)[mm])
            mx = max(mx, float(np.abs(h3 - h)[mm].max()) if mm.any() else 0.0)
        return mx
    for i, it in enumerate(loader):
        xc64 = np.asarray(arr[i], dtype=np.float64)
        for src in X.SOURCES:
            D._accumulate_source(acc_np, src, it["observations"][src], xc64)
        xc64_t = torch.as_tensor(xc64, dtype=torch.float64, device="cpu")[None]
        for src in X.SOURCES:
            toks = it["observations"][src]
            if not toks.get("n"):
                continue
            n_tok += int(toks["n"])
            with torch.no_grad():
                fake = M.PreparedSource(src, toks, "cpu", u.static_raw, u.q_unit, knn=False); hp = A.operator_float64(fake, src, xc64_t); hp32 = u._hxc_phys(xc64_t, fake)
            h32_max = max(h32_max, _acc(hp, hp32, src, toks))
        n += 1
    assert n == 288
    keys = {}
    for k in sorted(acc_np):
        a_ = acc_np[k]; keys[k] = {"y": a_["y"].out(), "d": a_["d"].out(), "supported": OB.SUPPORTED[tuple(k.split("/"))], "innovation_valid": bool(OB.SUPPORTED[tuple(k.split("/"))] and a_["d"].n > 0),
                                   "n_valid_records": a_["n_valid"], "age_h_mean": a_["age"].s / a_["age"].n if a_["age"].n else None, "latency_min_mean": a_["latency"].s / a_["latency"].n if a_["latency"].n else None,
                                   "n_negative_latency": a_["n_negative_latency"]}
    body = {k: obs[k] for k in obs if k not in ("sha256", "elapsed_s")}; rep = dict(body); rep["keys"] = keys; rep_sha = D.obs_stats_sha(rep)
    locked = obs["keys"]; np_match = {k: {"n_y": keys[k]["y"]["n"] == locked[k]["y"]["n"], "n_d": keys[k]["d"]["n"] == locked[k]["d"]["n"], "mean_y_bitwise": keys[k]["y"]["mean"] == locked[k]["y"]["mean"],
                                          "std_y_bitwise": keys[k]["y"]["std"] == locked[k]["y"]["std"], "mean_d_bitwise": keys[k]["d"]["mean"] == locked[k]["d"]["mean"], "std_d_bitwise": keys[k]["d"]["std"] == locked[k]["d"]["std"]} for k in keys}
    ind = {}

    def _close(x, r): return abs(x - r) <= 1e-6 + 1e-6 * abs(r)
    for k in sorted(acc_t64):
        a_ = acc_t64[k]; y = acc_y[k]; m_, s_ = (a_.s / a_.n, math.sqrt(max(a_.s2 / a_.n - (a_.s / a_.n) ** 2, 0.0))) if a_.n else (0.0, 1.0); my_, sy_ = (y.s / y.n, math.sqrt(max(y.s2 / y.n - (y.s / y.n) ** 2, 0.0))) if y.n else (0.0, 1.0)
        ind[k] = {"n_d": a_.n, "n_y": y.n, "mean_d": m_, "std_d": s_, "mean_y": my_, "std_y": sy_,
                  "abs_diff": {"mean_d": abs(m_ - locked[k]["d"]["mean"]), "std_d": abs(s_ - locked[k]["d"]["std"]), "mean_y": abs(my_ - locked[k]["y"]["mean"]), "std_y": abs(sy_ - locked[k]["y"]["std"])},
                  "bitwise_vs_locked": {"mean_d": m_ == locked[k]["d"]["mean"], "std_d": s_ == locked[k]["d"]["std"], "mean_y": my_ == locked[k]["y"]["mean"], "std_y": sy_ == locked[k]["y"]["std"]}}
        ind[k]["allclose"] = {"mean_d": _close(m_, locked[k]["d"]["mean"]), "std_d": _close(s_, locked[k]["d"]["std"]), "mean_y": _close(my_, locked[k]["y"]["mean"]), "std_y": _close(sy_, locked[k]["y"]["std"])}
        ind[k]["ok"] = bool(a_.n == locked[k]["d"]["n"] and y.n == locked[k]["y"]["n"] and all(ind[k]["allclose"].values()))
    out = {"seed": 43, "n_cycles": n, "ids_sha256": X.ids_sha(ids), "locked_content_sha256": obs["sha256"], "b1_numpy_path_content_sha256": rep_sha, "b1_path_reproduces_locked_sha": rep_sha == obs["sha256"],
           "b1_path_bitwise": np_match, "independent_float64_operator_path": ind, "n_tokens_independent_path": n_tok, "model_float32_operator_path_hxc_phys_diagnostic": {"max_abs_h_float32_minus_float64_per_cycle_max": h32_max},
           "xc_dump": {k: xc_doc[k] for k in ("ids_sha256", "file_sha256", "lossless_float32", "a0_sha256", "state_stats_sha256")}, "tolerance": {"b1_path": "bitwise + content sha", "independent_path": "rtol/atol 1e-6 per physical unit"},
           "seconds": round(time.time() - t0, 1), "git_head": R.git_head(), "cpu_only": True, "max_abs_diff": {k: max(v["abs_diff"].values()) for k, v in ind.items()}}
    out["ok"] = bool(out["b1_path_reproduces_locked_sha"] and all(all(vv for vv in v.values()) for v in np_match.values()) and all(v["ok"] for v in ind.values()))
    R.atomic_json(p1_dir() / "obs_stats_replay_s43.json", out)
    print("STATS-CPU", json.dumps({"ok": out["ok"], "b1_sha_match": out["b1_path_reproduces_locked_sha"], "ind_all_ok": all(v["ok"] for v in ind.values()), "max_abs_diff": {k: f"{v:.2e}" for k, v in out["max_abs_diff"].items()}}), flush=True)
    return 0 if out["ok"] else 1


# ============================================================================================== P1: sensitivity (GPU)
def cmd_sens(a) -> int:
    S.require_authorization("sens", formal=False); dev_info = R.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    t0 = time.time(); static = ST.StaticFields(); stats_d = ST.decade_stats(); obs = D.load_obs_stats(obs_stats_path(43), 43)
    ctx = type("Ctx", (), {})(); ctx.device = device; ctx.stats = stats_d; ctx.static = static; ctx.obs = obs; ctx.g = static.tensor().to(device); ctx.w = torch.as_tensor(stats_d["weights"], dtype=torch.float32, device=device)
    sysr = TR.System(43, "REAL", device, obs, static); sysm = TR.System(43, "META", device, obs, static)
    seed_bind = {"init_sha256": sysr.u_init_sha256, "init_matches_s43_init": sysr.u_init_sha256 == S.INIT_SHA[43], "obs_stats_sha_matches_s43": sysr.u.static_raw is not None and obs["sha256"] == S.ANCHORS[43]["obs_stats_content"][1],
                 "s42_stats_refused_for_s43": not S.seed_binding_refusal(43, checkpoint_seed=43, stats_sha=S.ANCHORS[42]["obs_stats_content"][1], order_sha=None, expected={"obs_stats_content": S.ANCHORS[43]["obs_stats_content"][1]})["ok"],
                 "s42_checkpoint_refused_for_s43": not S.seed_binding_refusal(43, checkpoint_seed=42, stats_sha=S.ANCHORS[43]["obs_stats_content"][1], order_sha=None, expected={"obs_stats_content": S.ANCHORS[43]["obs_stats_content"][1]})["ok"]}
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE)
    items = [fit[i] for i in range(len(fit))]; xs = [torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None] for it in items]; ys = [torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(device)[None] for it in items]
    u = sysr.u; opt = torch.optim.AdamW(u.parameters(), lr=3e-4)
    for step in range(3):
        for x, y, it in zip(xs, ys, items):
            opt.zero_grad(); TR.balanced_loss(sysr.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); opt.step()
    assert float(u.head_surface[-1].weight.abs().max()) > 0
    rec = {"seed": 43, "warmup_steps": 3, "head_moved": True, "per_cycle": [], "seed_binding": seed_bind}

    def a0_(x):
        return B.a0_forward(sysr.base, x, ctx.g)
    for x, y, it in zip(xs, ys, items):
        prep = M.prepare_batch(it["observations"], device, u.static_raw, u.q_unit)
        for s in X.SOURCES:
            if prep[s].n == 0:
                continue
            if s == "metar":
                prep[s].slot_values = prep[s].slot_values.clone().requires_grad_(True)
            else:
                for v in prep[s].values:
                    prep[s].values[v] = prep[s].values[v].clone().requires_grad_(True)
        with torch.no_grad():
            a0o = a0_(x); xc = a0o["xc_norm"]; xc_phys = xc * sysr.std_t + sysr.mean_t
        u.zero_grad(); out = u(a0o["features"], xc, xc_phys, prep, "REAL"); TR.balanced_loss(out["analysis"], y, ctx.w).backward()
        gy = {}
        for s in X.SOURCES:
            if prep[s].n == 0:
                continue
            if s == "metar":
                g_ = prep["metar"].slot_values.grad; m_ = prep["metar"].slot_mask; g = g_[m_].abs()
            else:
                g = torch.cat([prep[s].values[v].grad[prep[s].masks[v]].abs() for v in prep[s].values])
            gy[s] = {"n": int(g.numel()), "max": float(g.max()) if g.numel() else None, "frac_zero": float((g == 0).float().mean()) if g.numel() else None}
        enc_grads = {name: sum(float(p.grad.abs().sum()) for p in u.get_submodule(name).parameters() if p.grad is not None) for name in ("metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "query", "fuse", "head_surface", "head_upper")}
        with torch.no_grad():
            obs_p = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in it["observations"].items()}
            for s in obs_p:
                for k in ("values", "slot_values"):
                    if k in obs_p[s]:
                        if isinstance(obs_p[s][k], dict):
                            for v_ in obs_p[s][k]:
                                obs_p[s][k][v_] = np.where(obs_p[s][k][v_] != 0, obs_p[s][k][v_].astype(np.float64) + 1.0, obs_p[s][k][v_])
                        else:
                            a_ = obs_p[s][k]; obs_p[s][k] = np.where(a_ != 0, a_.astype(np.float64) + 1.0, a_)
            real0 = sysr.forward(x, it["observations"], want_diagnostics=True); meta0 = sysm.forward(x, it["observations"])
            real1 = sysr.forward(x, obs_p); meta1 = sysm.forward(x, obs_p)
            d_real = float((real1["analysis"] - real0["analysis"]).abs().max()); d_meta = float((meta1["analysis"] - meta0["analysis"]).abs().max()); d_real_rel = d_real / max(1e-12, float(real0["analysis"].abs().max()))
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); gm1 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, obs_p)["analysis"], y, ctx.w).backward(); gm2 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        meta_grads_bitwise = all(torch.equal(gm1[k], gm2[k]) for k in gm1) and gm1.keys() == gm2.keys()
        rec["per_cycle"].append({"sample_id": it["sample_id"], "dL_dy": gy, "encoder_grad_sums": enc_grads, "real_delta_max": d_real, "real_delta_rel": d_real_rel, "meta_delta_max": d_meta, "finite": bool(torch.isfinite(real1["analysis"]).all()),
                                 "meta_grads_bitwise_invariant": meta_grads_bitwise, "tokens": real0["diagnostics"]["n_tokens"], "inc_rms_norm": real0["diagnostics"]["increment_rms_norm"]})
    rec["base_untouched"] = bool(sysr.base_unchanged() and all(p.grad is None for p in sysr.base.parameters()))
    rec["all_real_respond"] = all(r["real_delta_max"] > 0 and r["finite"] for r in rec["per_cycle"]); rec["all_meta_invariant"] = all(r["meta_delta_max"] == 0.0 and r["meta_grads_bitwise_invariant"] for r in rec["per_cycle"])
    rec["all_dL_dy_nonzero"] = all(all(v["frac_zero"] is not None and v["frac_zero"] < 1.0 and v["max"] > 0 for v in r["dL_dy"].values()) for r in rec["per_cycle"])
    rec["all_encoder_grads_nonzero"] = all(all(v > 0 for v in r["encoder_grad_sums"].values()) for r in rec["per_cycle"])
    rec["ok"] = bool(rec["base_untouched"] and rec["all_real_respond"] and rec["all_meta_invariant"] and rec["all_dL_dy_nonzero"] and rec["all_encoder_grads_nonzero"]
                     and all(v is True for k, v in seed_bind.items() if k != "init_sha256"))
    rec["seconds"] = round(time.time() - t0, 1); rec["git_head"] = R.git_head(); rec["device"] = dev_info
    R.atomic_json(p1_dir() / "sensitivity_s43.json", rec)
    X.ledger_add("inference", stage="S43-sens", gpu_seconds=round(time.time() - T_IMPORT0, 1), note="whole-process wall on the pinned GPU", ok=rec["ok"], device=os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("SENS", json.dumps({k: rec[k] for k in ("ok", "base_untouched", "all_real_respond", "all_meta_invariant", "all_dL_dy_nonzero", "all_encoder_grads_nonzero", "seed_binding", "seconds")}), flush=True)
    return 0 if rec["ok"] else 1


# ============================================================================================== P1: META_s43 reuse replay (GPU)
def _heldout_accumulate6(acc: dict, var, val_, gids, local_idx, day, age, mv: dict, ok) -> None:
    """Held-out accumulation for all arms present in ``mv``, keyed by the frozen global gid (never the local index); per-day and age<=30 min subsets.
    ``mv[arm]`` are the full-length per-token bilinear values (A.heldout_interpolate); ``ok[sv]`` is the common validity mask."""
    for vid, (vname, ch) in HELDOUT_VARS.items():
        sv = var == vid
        if not sv.any():
            continue
        acc["per_var_counts"][vname] += int(sv.sum())
        for k_ in mv:
            se = (mv[k_][sv] - val_[sv]) ** 2
            good = ok[sv] & np.isfinite(se)
            for lab, gm in (("all", good), ("age_le_30", good & (age[sv] <= 0.5))):
                pd_ = acc[f"per_day_{lab}"][f"{day}:{vname}:{k_}"]; pd_[0] += float(se[gm].sum()); pd_[1] += int(gm.sum())
            for g_, e_ in zip(gids[sv][good], se[good]):
                sa = acc["station_acc"][(int(g_), vname, k_)]; sa[0] += float(e_); sa[1] += 1
            for li, e_ in zip(local_idx[sv][good], se[good]):
                la_ = acc["local_acc"][(int(li), vname, k_)]; la_[0] += float(e_); la_[1] += 1


def _empty_held_acc() -> dict:
    return {"station_acc": defaultdict(lambda: [0.0, 0]), "local_acc": defaultdict(lambda: [0.0, 0]), "per_day_all": defaultdict(lambda: [0.0, 0]), "per_day_age_le_30": defaultdict(lambda: [0.0, 0]), "per_var_counts": defaultdict(int)}


def _held_summary6(acc: dict, tbl: dict, arms) -> dict:
    station_acc = acc["station_acc"]; inv = {v: k for k, v in tbl["gid"].items()}

    def _se(vname, k_):
        items = [sa[0] / sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_ and sa[1] > 0]
        return float(math.sqrt(np.mean(items))) if items else None

    def _se_total(vname, k_):
        items = [sa for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_]
        num = sum(sa[0] for sa in items); den = sum(sa[1] for sa in items)
        return (float(math.sqrt(num / den)) if den else None, int(den))

    names_by_var = {v: sorted({inv[g_] for (g_, vv, k_) in station_acc if vv == v}) for v in HVARS}; all_names = set().union(*[set(v) for v in names_by_var.values()])
    out = {"station_equal": {f"{v}:{k_}": {"stations": sum(1 for (g_, vv, k2), sa in station_acc.items() if vv == v and k2 == k_ and sa[1] > 0), "rmse": _se(v, k_)} for v in HVARS for k_ in arms},
           "all": {}, "age_le_30": {}, "n_stations_with_reports": len({g_ for (g_, vv, k_) in station_acc}),
           "roster": {"n_unique_heldout_names_reporting_2021": len(all_names), "per_variable": {v: len(names_by_var[v]) for v in names_by_var}, "sha256_sorted_names": R.sha256_text("\n".join(sorted(all_names))),
                      "subset_of_frozen_1137": all(tbl["role"].get(nm) == "heldout" for nm in all_names)}}
    for lab, key in (("all", "per_day_all"), ("age_le_30", "per_day_age_le_30")):
        for v in HVARS:
            for k_ in arms:
                rm, n_ = _se_total(v, k_); out[lab][f"{v}:{k_}"] = {"n": n_, "rmse": rm}
    out["per_day"] = {k: {"se": v[0], "n": v[1]} for k, v in sorted(acc["per_day_all"].items())}
    out["per_day_age_le_30"] = {k: {"se": v[0], "n": v[1]} for k, v in sorted(acc["per_day_age_le_30"].items())}
    return out


def cmd_replay(a) -> int:
    """META_s43 reuse (plan P1): pinned-vs-fixed bitwise equivalence on the smoke ids with the s43 seed, then the FULL 2021 replay of the old
    META_s43 EMA best through the fixed code on A0_s43 + obs_stats_s43 reproducing the historical per-cycle SSE / den / strata bitwise, plus the
    held-out report-equal records vs the old s43 held-out counts (true gid), and the seed-43 init / order anchors."""
    S.require_authorization("replay", formal=False); dev_info = R.device_guard(); device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    t0 = time.time(); SEED = 43; outd = p1_dir(); static = ST.StaticFields(); stats_d = ST.decade_stats(); obs = D.load_obs_stats(obs_stats_path(SEED), SEED)
    strata = static.strata(); g = static.tensor().to(device); sysm = TR.System(SEED, "META", device, obs, static)
    best_p = Path(S.ANCHORS[43]["meta_best"][0]); last_p = Path(S.ANCHORS[43]["meta_last"][0]); ck_best = ckpt_info(best_p, "ema", S.ANCHORS[43]["meta_best"][1]); ck_last = ckpt_info(last_p, "u", S.ANCHORS[43]["meta_last"][1])
    ck = torch.load(best_p, map_location="cpu", weights_only=False); shadow = ck["ema"]["shadow"]
    old_res = json.loads(Path(S.ANCHORS[43]["meta_result"][0]).read_text()); old_epochs = read_jsonl(Path(S.ANCHORS[43]["meta_epochs"][0]))
    old_cfg = json.loads((best_p.parent / "config.json").read_text()); old_sig = old_cfg
    seed_contract = {"old_best_sha_ok": ck_best["sha256"] == S.ANCHORS[43]["meta_best"][1], "old_last_sha_ok": ck_last["sha256"] == S.ANCHORS[43]["meta_last"][1],
                     "old_best_recorded_matches": old_res.get("best_pt_sha256") == ck_best["sha256"], "old_last_recorded_matches": old_res.get("last_pt_sha256") == ck_last["sha256"],
                     "checkpoint_seed_43": ck_best["seed"] == SEED, "old_u_init_sha256": old_res.get("u_init_sha256"), "init_matches_s43_init": old_res.get("u_init_sha256") == S.INIT_SHA[43],
                     "fixed_init_matches": sysm.u_init_sha256 == S.INIT_SHA[43], "old_obs_stats_sha_matches": old_res.get("obs_stats_sha256") == S.ANCHORS[43]["obs_stats_content"][1] == obs["sha256"],
                     "order_sha256_per_epoch_matches_s43_sample_order": [e["order_sha256"] for e in old_epochs] == [TR.order_digest(TR.sample_order(SEED, e_)) for e_ in range(len(old_epochs))] and len(old_epochs) == 10,
                     "old_config_recipe_ok": bool(old_sig.get("optimizer", {}).get("lr") == X.R1B["lr"] and old_sig.get("optimizer", {}).get("wd") == X.R1B["weight_decay"] and old_sig.get("ema_decay") == X.R1B["ema_decay"]
                                                 and old_sig.get("max_steps") == X.R1B["max_updates"] and old_sig.get("validate_every") == X.R1B["validate_every"] and old_sig.get("precision") == "float32, TF32 off" and old_sig.get("batch_size") == 1
                                                 and old_sig.get("seed") == SEED and old_sig.get("mode") == "META" and old_sig.get("base", {}).get("sha256") == S.ANCHORS[43]["a0_best"][1]
                                                 and old_sig.get("parameters") == 385204 and old_sig.get("lr_floor") == X.R1B["lr_floor_fraction"] and old_sig.get("warmup") == X.R1B["warmup_steps"]
                                                 and old_sig.get("optimizer", {}).get("betas") == list(X.R1B["betas"]) and old_sig.get("optimizer", {}).get("eps") == X.R1B["eps"]
                                                 and old_sig.get("optimizer", {}).get("clip") == X.R1B["grad_clip"] and old_sig.get("u_init_sha256") == S.INIT_SHA[43]),
                     "old_config_note": "the old META_s43 config predates the unit-fix innovation_contract field (old run 2026-12-25): it is not required there; the fixed-vs-pinned bitwise equivalence + the bitwise full replay prove the reuse",
                     "seed_binding_s43_ok": S.seed_binding_refusal(43, checkpoint_seed=ck_best["seed"], stats_sha=obs["sha256"], order_sha=old_epochs[0]["order_sha256"], expected={"obs_stats_content": S.ANCHORS[43]["obs_stats_content"][1], "order_sha256": TR.order_digest(TR.sample_order(43, 0))})["ok"],
                     "seed_binding_s43_with_s42_stats_refused": not S.seed_binding_refusal(43, checkpoint_seed=43, stats_sha=S.ANCHORS[42]["obs_stats_content"][1], order_sha=old_epochs[0]["order_sha256"], expected={"obs_stats_content": S.ANCHORS[43]["obs_stats_content"][1], "order_sha256": TR.order_digest(TR.sample_order(43, 0))})["ok"],
                     "seed_binding_s43_with_s42_checkpoint_refused": not S.seed_binding_refusal(43, checkpoint_seed=42, stats_sha=obs["sha256"], order_sha=old_epochs[0]["order_sha256"], expected={"obs_stats_content": S.ANCHORS[43]["obs_stats_content"][1], "order_sha256": TR.order_digest(TR.sample_order(43, 0))})["ok"]}
    # (b) pinned-vs-fixed bitwise on the 16 smoke ids with the OLD META_s43 EMA weights
    old_mod = fixref.load_pinned_model_module(); u_pin = old_mod.ObsIncrement(static.raw, obs, SEED, stats_d["mean"], stats_d["std"]).to(device); u_fix = M.ObsIncrement(static.raw, obs, SEED, stats_d["mean"], stats_d["std"]).to(device)
    u_pin.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_fix.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_pin.eval(); u_fix.eval()
    ds_ctx = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE); ds_fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE)
    bitwise = {"forward": True, "h_norm_features": True, "n_samples": 0, "grads": None, "optimizer_trajectory_3_steps": None}
    with torch.inference_mode():
        for ds in (ds_ctx, ds_fit):
            for i in range(len(ds)):
                it = ds[i]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None]
                a0o = B.a0_forward(sysm.base, x, g); xc = a0o["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], device, u_fix.static_raw, u_fix.q_unit)
                o_n = u_fix(a0o["features"], xc, xc_phys, prep, "META"); o_o = u_pin(a0o["features"], xc, xc_phys, prep, "META")
                bitwise["forward"] &= bool(torch.equal(o_n["analysis"], o_o["analysis"]) and torch.equal(o_n["obs_increment"], o_o["obs_increment"]))
                for src in X.SOURCES:
                    if prep[src].n:
                        hn = u_fix._hxc(xc_phys, prep[src]); hn_o = u_pin._hxc(xc_phys, prep[src])
                        for var in hn:
                            if hn[var][0].numel():
                                bitwise["h_norm_features"] &= bool(torch.equal(hn[var][0], hn_o[var][0]) and torch.equal(hn[var][1], hn_o[var][1]))
                bitwise["n_samples"] += 1
    it = ds_ctx[0]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(device)[None]; y = torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(device)[None]
    u_pin_i = old_mod.ObsIncrement(static.raw, obs, SEED, stats_d["mean"], stats_d["std"]).to(device); u_fix_i = M.ObsIncrement(static.raw, obs, SEED, stats_d["mean"], stats_d["std"]).to(device)
    bitwise["init_sha_equal"] = TR.param_sha(u_pin_i) == TR.param_sha(u_fix_i) == S.INIT_SHA[43]
    with torch.no_grad():
        a0o = B.a0_forward(sysm.base, x, g); xc = a0o["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], device, u_fix_i.static_raw, u_fix_i.q_unit)
    w = torch.as_tensor(stats_d["weights"], dtype=torch.float32, device=device)
    u_fix_i.zero_grad(); u_pin_i.zero_grad(); TR.balanced_loss(u_fix_i(a0o["features"], xc, xc_phys, prep, "META")["analysis"], y, w).backward(); TR.balanced_loss(u_pin_i(a0o["features"], xc, xc_phys, prep, "META")["analysis"], y, w).backward()
    bitwise["grads"] = bool(all(torch.equal(pn.grad, po.grad) for (kn, pn), (ko, po) in zip(u_fix_i.named_parameters(), u_pin_i.named_parameters()) if pn.grad is not None) and any(p.grad is not None for p in u_fix_i.parameters()))
    of = torch.optim.AdamW(u_fix_i.parameters(), lr=3e-4); oo = torch.optim.AdamW(u_pin_i.parameters(), lr=3e-4)
    for _ in range(3):
        for o_, uu in ((of, u_fix_i), (oo, u_pin_i)):
            o_.zero_grad(); TR.balanced_loss(uu(a0o["features"], xc, xc_phys, prep, "META")["analysis"], y, w).backward(); o_.step()
    bitwise["optimizer_trajectory_3_steps"] = bool(TR.param_sha(u_fix_i) == TR.param_sha(u_pin_i))
    del u_pin, u_fix, u_pin_i, u_fix_i, of, oo
    print(f"REPLAY bitwise done ({bitwise['n_samples']} ids) t={time.time() - t0:.0f}s", flush=True)
    # (c) full 1,460-cycle replay with the OLD META_s43 EMA best + held-out accumulation; partial persistence
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"))
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if a.workers else {}
    vloader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
    latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]; std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    old_sel = {json.loads(l)["sample_id"]: json.loads(l) for l in Path(S.ANCHORS[43]["meta_selected"][0]).read_text().splitlines() if l.strip()}
    tbl = OB.load_station_table(); held_list = {n for n, r_ in tbl["role"].items() if r_ == "heldout"}; ctx_list = {n for n, r_ in tbl["role"].items() if r_ == "context"}
    pdir = outd / "replay_partial_s43"; pdir.mkdir(parents=True, exist_ok=True); pc_path = pdir / "per_cycle.jsonl"
    done = {}
    if pc_path.exists():
        for l in pc_path.read_text().splitlines():
            if l.strip():
                r_ = json.loads(l); done[r_["sample_id"]] = r_
    acc = _empty_held_acc(); sse_m = np.zeros(82); sse_nc = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; max_rel = 0.0; max_rel_nc = 0.0; strata_ok = True; n_resumed = 0
    time_mismatch = []; overlap = []; roles_bad = []; ctx_roles_bad = []; alias_hits = []; status_counts = defaultdict(int); id_rows = []; held_names_all = set(); ctx_names_all = set()
    def rebuild(r_):
        nonlocal sse_m, sse_nc, sse_bg, den, n, max_rel, max_rel_nc, strata_ok, held_names_all, ctx_names_all
        sse_m += np.asarray(r_["sse"]); sse_nc += np.asarray(r_["sse_nc"]); sse_bg += np.asarray(r_["sse_bg"]); den += float(r_["den"]); n += 1; max_rel = max(max_rel, float(r_["max_rel"])); max_rel_nc = max(max_rel_nc, float(r_["max_rel_nc"])); strata_ok &= bool(r_["strata_ok"])
        npz = pdir / f"{r_['sample_id']}.npz"
        if npz.exists():
            z = np.load(npz, allow_pickle=True)
            mv = {k: z[f"mv_{k}"] for k in ("bg", "nc", "META_ema")}
            _heldout_accumulate6(acc, z["var"], z["val"], z["gid"], z["local"], int(z["day"]), z["age"], mv, z["ok"])
        ir = r_["id_row"]; id_rows.append(ir); held_names_all |= set(ir["heldout_names"]); ctx_names_all |= set(ir["ctx_names"])
        if ir["roles_bad"]: roles_bad.append({"sample_id": r_["sample_id"], "n": len(ir["roles_bad"])})
        if ir["intersection"]: overlap.append({"sample_id": r_["sample_id"], "n": ir["intersection"]})
        if ir["alias_hits"]: alias_hits.append({"sample_id": r_["sample_id"], "names": ir["alias_hits"]})
        if ir["ctx_roles_bad"]: ctx_roles_bad.append({"sample_id": r_["sample_id"], "n": len(ir["ctx_roles_bad"])})
        status_counts[ir["status"]] += 1
    for sid in sorted(done):
        rebuild(done[sid]); n_resumed += 1
    u_eval = M.ObsIncrement(static.raw, obs, SEED, stats_d["mean"], stats_d["std"]).to(device); u_eval.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_eval.eval()
    t1 = time.time(); gpu_s = 0.0; n_gpu_cycles = 0
    def guard():
        S.check_budget(0.0, reserve=S.S43["reserve_seconds"]["validation_reserve"] + 400.0, running_unledgered=(time.time() - T_IMPORT0))
    with torch.inference_mode():
        for vi, batch in enumerate(vloader):
            sid = batch["sample_id"][0]
            if sid in done:
                continue
            if a.limit and n_gpu_cycles >= a.limit:
                break
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True)
            if device.type == "cuda": torch.cuda.synchronize()
            ta = time.time()
            a0o = B.a0_forward(sysm.base, x, g); xc = a0o["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(batch["observations"], device, u_eval.static_raw, u_eval.q_unit)
            o_ema = u_eval(a0o["features"], xc, xc_phys, prep, "META")
            if device.type == "cuda": torch.cuda.synchronize()
            gpu_s += time.time() - ta; n_gpu_cycles += 1
            phys = lambda t_: t_ * std_t + mean_t  # noqa: E731
            xp, yp, ap, cp = phys(x), phys(y), phys(o_ema["analysis"]), phys(xc)
            s_m = MT.sse_channels(ap, yp, latw).cpu().numpy(); s_c = MT.sse_channels(cp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
            ref = np.asarray(old_sel[sid]["sse"]); mx = float(np.max(np.abs(s_m - ref) / np.maximum(np.abs(ref), 1e-30))); ref_nc = np.asarray(old_sel[sid]["sse_nc"]); mx_nc = float(np.max(np.abs(s_c - ref_nc) / np.maximum(np.abs(ref_nc), 1e-30)))
            cyc_strata_ok = True
            for sk, m_ in strat_t.items():
                e = MT.sse_masked(ap, yp, m_, latw).cpu().numpy(); e_ref = np.asarray(old_sel[sid]["strata"][sk]["sse"]); cyc_strata_ok &= bool(np.array_equal(e, e_ref))
            d_b = float(MT.DEN_UNIT); h = held[vi]; ht = h["heldout"]
            if h["sample_id"] != sid or h["hour"] != int(batch["hour"][0]) or h["month"] != int(batch["month"][0]):
                time_mismatch.append(sid)
            ctx_names = set()
            if batch["observations"]["metar"]["n"]:
                with np.load(str(V1M.view_path(pd.Timestamp(f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}T{sid[9:11]}:00"))), allow_pickle=True) as zz:
                    z = {k: zz[k] for k in zz.files}
                ctx_names = {str(z["station_id"][int(k)]) for k in np.unique(batch["observations"]["metar"]["station_idx"])}
            held_names = set(ht["station_name"].tolist()) if ht["n"] else set()
            inter = ctx_names & held_names; bad = [nm for nm in held_names if tbl["role"].get(nm) != "heldout"]; cbad = [nm for nm in ctx_names if tbl["role"].get(nm) != "context"]; ali = sorted((ctx_names | held_names) & set(X.METAR_ALIAS_EXCLUDED))
            if ht["n"]:
                lat = ht["lat"].astype(np.float64); lon = ht["lon"].astype(np.float64); var = ht["variable"]; val_ = ht["value"]; age = ht["age_h"]; gids = ht["station_gid"]
                day = (_dt.date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - _dt.date(2021, 1, 1)).days
                fields = {"bg": xp, "nc": cp, "META_ema": ap}
                mv, okv = A.heldout_interpolate(fields, lat, lon, var)
                np.savez(pdir / f"{sid}.npz", var=var, val=val_, gid=gids, local=ht["station_idx"], day=day, age=age, mv_bg=mv["bg"], mv_nc=mv["nc"], mv_META_ema=mv["META_ema"], ok=okv)
            ir = {"sample_id": sid, "n_heldout_tokens": int(ht["n"]), "n_heldout_names": len(held_names), "n_context_names": len(ctx_names), "heldout_names": sorted(held_names), "ctx_names": sorted(ctx_names), "intersection": len(inter),
                  "roles_ok": not bad, "roles_bad": bad, "ctx_roles_bad": cbad, "alias_hits": ali, "status": h["source_status"]["metar_heldout"]}
            rec = {"sample_id": sid, "sse": s_m.tolist(), "sse_nc": s_c.tolist(), "sse_bg": s_b.tolist(), "den": d_b, "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "max_rel": mx, "max_rel_nc": mx_nc, "strata_ok": bool(cyc_strata_ok), "id_row": ir}
            with pc_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            done[sid] = rec; rebuild(rec)
            if n_gpu_cycles % 100 == 0:
                print(f"REPLAY progress {n_gpu_cycles} cycles (resumed {n_resumed}) t={time.time() - t0:.0f}s gpu={gpu_s:.0f}s", flush=True)
                guard()
    w_in, sd = stats_d["weights"], stats_d["std"]; full = not a.limit
    score_m = MT.score_from_sse(sse_m, den, w_in, sd); score_nc = MT.score_from_sse(sse_nc, den, w_in, sd); score_bg = MT.score_from_sse(sse_bg, den, w_in, sd)
    rep_ok = bool(n == N_CYCLES and full and max_rel == 0.0 and max_rel_nc == 0.0 and strata_ok and score_m == old_res["best_score"] and abs(score_nc - S.NC_SCORE_2021[43]) < 1e-12 and abs(score_bg - X.BG_SCORE_2021) < 1e-12)
    summ = _held_summary6(acc, tbl, ("bg", "nc", "META_ema")); old_held = json.loads(Path(S.ANCHORS[43]["old_heldout"][0]).read_text())
    new_counts = {k_: v["n"] for k_, v in summ["all"].items()}; old_counts = {k_: v["n"] for k_, v in old_held["all"].items() if k_.split(":")[1] in ("bg", "nc", "META_ema")}
    counts_match = all(new_counts.get(k_) == v for k_, v in old_counts.items()) and len(new_counts) == len(old_counts)
    rmse_match = all(abs(summ["all"][k_]["rmse"] - old_held["all"][k_]["rmse"]) <= 1e-9 * max(1.0, old_held["all"][k_]["rmse"]) for k_ in old_counts if k_ in summ["all"] and summ["all"][k_]["rmse"] is not None)
    out = {"seed": SEED, "old_best_pt_sha256": ck_best["sha256"], "old_last_pt_sha256": ck_last["sha256"], "old_best_step": ck_best["best_step"], "old_result_best_score": old_res["best_score"], "seed_contract": seed_contract,
           "bitwise_pinned_vs_fixed": bitwise, "full_replay_2021": {"cycles": n, "expected": N_CYCLES, "resumed_cycles_from_partial": n_resumed, "score_META_ema": score_m, "score_matches_old_best": score_m == old_res["best_score"], "score_nc": score_nc,
                                                                 "score_nc_matches_plan": abs(score_nc - S.NC_SCORE_2021[43]) < 1e-12, "score_bg": score_bg, "score_bg_matches": abs(score_bg - X.BG_SCORE_2021) < 1e-12,
                                                                 "per_cycle_sse_max_rel_diff_vs_old_selected": max_rel, "per_cycle_nc_max_rel_diff": max_rel_nc, "strata_bitwise_vs_old_selected": bool(strata_ok),
                                                                 "seconds": round(time.time() - t1, 1), "gpu_seconds": round(gpu_s, 1),
                                                                 "seconds_per_cycle": (round((time.time() - t1) / n_gpu_cycles, 4) if n_gpu_cycles else None), "gpu_cycles_run_this_pass": n_gpu_cycles},
           "heldout": {"new_counts": new_counts, "old_counts": old_counts, "counts_match": counts_match, "report_equal_rmse_match": rmse_match, "old_station_equal_historical_note": "the old station-equal numbers used the local index and are history only",
                       "roster": summ["roster"], "all_META_ema": {v: summ["all"][f"{v}:META_ema"] for v in HVARS}, "all_nc": {v: summ["all"][f"{v}:nc"] for v in HVARS}, "all_bg": {v: summ["all"][f"{v}:bg"] for v in HVARS},
                       "station_equal_META_ema": {v: summ["station_equal"][f"{v}:META_ema"] for v in HVARS}, "station_equal_nc": {v: summ["station_equal"][f"{v}:nc"] for v in HVARS}},
           "identity": {"time_mismatches": time_mismatch, "context_heldout_name_overlaps": overlap, "heldout_roles_not_in_frozen_list": roles_bad, "context_roles_not_in_frozen_list": ctx_roles_bad, "alias_excluded_names_observed": alias_hits,
                        "n_cycle_rows": len(id_rows), "n_heldout_tokens": int(sum(r_["n_heldout_tokens"] for r_ in id_rows)), "source_status_counts": dict(status_counts), "n_unique_context_names_observed_2021": len(ctx_names_all),
                        "context_subset_of_frozen_4748": ctx_names_all <= ctx_list, "subset_of_frozen_1137": summ["roster"]["subset_of_frozen_1137"], "gid_minus1_names": sorted({nm for nm in summ["roster"].get("gid_minus1_names", [])})},
           "seconds": round(time.time() - t0, 1), "git_head": R.git_head(), "smoke": False, "limit": a.limit}
    ident_ok = bool(not time_mismatch and not overlap and not roles_bad and not ctx_roles_bad and not alias_hits and summ["roster"]["subset_of_frozen_1137"] and ctx_names_all <= ctx_list and counts_match and rmse_match)
    out["ok"] = bool(rep_ok and all(v is True for k, v in seed_contract.items() if isinstance(v, bool)) and bitwise["forward"] and bitwise["h_norm_features"] and bitwise["grads"] and bitwise["optimizer_trajectory_3_steps"] and bitwise["init_sha_equal"]
                     and ident_ok and not a.limit)
    out["verdict"] = "META_REUSE_VERIFIED" if out["ok"] else ("META_REUSE_PARTIAL" if a.limit else "META_REUSE_FAILED")
    R.atomic_json(outd / "meta_reuse_s43.json", out)
    if full:
        R.atomic_json(outd / "replay_s43_per_day.json", {k: {"se": v[0], "n": v[1]} for k, v in acc["per_day_all"].items()})
        R.atomic_json(outd / "replay_s43_per_day_age_le_30.json", {k: {"se": v[0], "n": v[1]} for k, v in acc["per_day_age_le_30"].items()})
        R.atomic_json(outd / "meta_reuse_s43_heldout.json", summ)
    X.ledger_add("inference", stage="S43-replay", gpu_seconds=round(time.time() - T_IMPORT0, 1), note="whole-process wall on the pinned GPU", ok=out["ok"], verdict=out["verdict"], device=os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("REPLAY", json.dumps({"verdict": out["verdict"], "ok": out["ok"], "score_META_ema": score_m, "score_matches": score_m == old_res["best_score"], "max_rel": max_rel, "max_rel_nc": max_rel_nc, "strata_ok": bool(strata_ok), "heldout_counts_match": counts_match, "heldout_rmse_match": rmse_match, "bitwise": {k: bitwise[k] for k in ("forward", "h_norm_features", "grads", "optimizer_trajectory_3_steps", "init_sha_equal")}, "gpu_seconds": round(gpu_s, 1)}), flush=True)
    return 0 if out["ok"] else 1


# ============================================================================================== P2/P3 helpers shared with smoke
def train_watchdog(tr, reserve: float, phase: str = "train"):
    def wd(self, before_validation: bool = False):
        running = max(0.0, time.time() - self.t_run0) - self.val_ledgered_s
        live = S.S43["budget_gpu_seconds_total"] - S.gpu_seconds_used() - running
        if live < reserve:
            return f"BUDGET: live remaining {live:.1f} s < reserve {reserve:.0f} s at step {self.step}"
        if before_validation:
            v_est = (getattr(self, "_last_val_s", None) or 50.0) * 1.25
            if live < v_est + reserve:
                return f"BUDGET: validation (~{v_est:.0f} s) + reserve would exceed the allowance at step {self.step}"
        return None
    orig_validate = tr.validate
    def validate(*a_, **k_):
        rec = orig_validate(*a_, **k_); tr._last_val_s = float(rec["val_seconds"]); return rec
    tr.validate = validate
    return wd


def cmd_train(a) -> int:
    S.require_authorization("train", formal=True); _ledger_baseline(); st = S.read_state()
    out = f2_dir(); res_p = out / "result.json"
    if res_p.exists() and not a.final_only:
        print("already finished:", res_p); return 0
    if a.resume:
        if st.get("state") != "S43_TRAINING" or not (out / "last.pt").exists():
            raise SystemExit("--resume requires state S43_TRAINING and an existing last.pt (a budget stop is never auto-resumed)")
    elif a.final_only:
        if not (out / "last.pt").exists():
            raise SystemExit("--final-only requires last.pt (training must have reached 43,840 steps)")
    else:
        if st.get("state") != "S43_READY_FOR_TRAINING":
            raise SystemExit(f"a fresh training start requires S43_READY_FOR_TRAINING, found {st.get('state')!r}")
        # whole-run projection before reserving the card: historical s42 F2 measured 12,074.4 s for the same recipe; allow +15 %
        proj = 12074.4 * 1.15 + 1460 * 1.0; reserve = S.S43["reserve_seconds"]["train_safe_exit"]
        S.check_budget(proj, reserve=reserve)
        g = R.pick_idle_gpu(3)
        print("TRAIN idle gpu", g, flush=True)
    global GPU_TOUCHED
    GPU_TOUCHED = True; t_init = time.time()
    os_stats_p = obs_stats_path(43)
    tr = TR.Trainer("REAL", 43, out, workers=a.workers, io_rate_MiB_s=X.BUDGET["hdd_io_MiB_s_per_parallel_process"], obs_stats_path=os_stats_p, ledger_phase="S43-train")
    old_res = json.loads(Path(S.ANCHORS[43]["meta_result"][0]).read_text()); oldm = {"u_init_sha256": old_res["u_init_sha256"], "order_sha256_per_epoch": [e["order_sha256"] for e in read_jsonl(Path(S.ANCHORS[43]["meta_epochs"][0]))]}
    init_ok = tr.system.u_init_sha256 == oldm["u_init_sha256"] == S.INIT_SHA[43]
    if not init_ok:
        raise SystemExit("seed-43 initial values differ from the old arms — refusing to train (no warm start; same init required)")
    if tr.sig["model_config"].get("innovation_contract") != F["innovation_contract"]:
        raise SystemExit("trainer signature lacks the unit-correct innovation contract")
    if tr.obs_stats_sha256 != S.ANCHORS[43]["obs_stats_content"][1]:
        raise SystemExit("observation statistics sha differs from the locked s43 record")
    if tr.system.base_info["sha256"] != S.ANCHORS[43]["a0_best"][1]:
        raise SystemExit("A0 s43 sha differs")
    X.ledger_add("inference", stage="S43-train-startup", gpu_seconds=round(time.time() - T_IMPORT0, 1), note="imports, shard-ledger verification (stat-bound), trainer construction, signature / init / contract checks")
    if a.resume or a.final_only:
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False); ck_step = int(ck["step"])
        if a.final_only and ck_step != X.R1B["max_updates"]:
            raise SystemExit(f"--final-only: last.pt is at step {ck_step}, not {X.R1B['max_updates']}")
        if not a.final_only:
            proj = (X.R1B["max_updates"] - ck_step) * 0.32 + 1460 * 1.0 + 400.0; S.check_budget(proj, reserve=S.S43["reserve_seconds"]["train_safe_exit"])
    if not (a.resume or a.final_only):
        S.set_state("S43_TRAINING", init_sha256=tr.system.u_init_sha256, started=R.timestamp(), authorization_sha256=R.sha256_file(S.authorization_path()))
        X.ledger_add("note", stage="S43-start-REAL-s43-fix", init_sha256=tr.system.u_init_sha256, base_sha256=tr.system.base_info["sha256"], obs_stats_sha256=tr.obs_stats_sha256, code_sha256=tr.sig["research_code_sha256"]["sha256"],
                     cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), workers=a.workers, budget=S.budget_snapshot())
    tr.watchdog = train_watchdog(tr, S.S43["reserve_seconds"]["train_safe_exit"] + S.S43["reserve_seconds"]["validation_reserve"])
    t0 = time.time(); seg = {"status": "FINAL_ONLY"} if a.final_only else tr.run(resume=(out / "last.pt") if a.resume else None)
    if seg["status"] in ("STOPPED", "STOP_AFTER_STEPS", "STOP_WATCHDOG"):
        print(json.dumps(seg, default=str), flush=True)
        if seg["status"] == "STOP_WATCHDOG" or X.blocked():
            S.set_state("S43_TRAINING_BLOCKED", reason=seg.get("reason"), step=seg["step"]); X.mark_blocked("BLOCKED_RESOURCE", f"S43 training stopped by the budget watchdog at step {seg['step']}: {seg.get('reason')}")
        return 1
    if seg["step"] != X.R1B["max_updates"]:
        raise SystemExit(f"training ended at step {seg['step']} != {X.R1B['max_updates']} without a stop status")
    S.check_budget(1500.0, reserve=S.S43["reserve_seconds"]["train_safe_exit"] + 300.0)       # final checks (one full validation) + remaining P3 scoring must fit
    t_fc = time.time(); checks = tr.final_checks(out / "per_cycle_val_selected.jsonl"); X.ledger_add("inference", stage="S43-train-final-checks", gpu_seconds=round(time.time() - t_fc, 1))
    hist = read_jsonl(out / "validation.jsonl"); epochs = read_jsonl(out / "epochs.jsonl") if (out / "epochs.jsonl").exists() else []
    orders_equal = [e["order_sha256"] for e in epochs] == oldm["order_sha256_per_epoch"]
    b = S.budget_snapshot()
    result = {"mode": "REAL", "seed": 43, "substage": S.SUBSTAGE, "experiment_id": S.EXP_ID, "innovation_contract": F["innovation_contract"], "finished": R.timestamp(), "git_head": R.git_head(), "status": seg["status"], "steps": seg.get("step"),
              "best_step": tr.best_step, "best_score": tr.best, "best_is_final": tr.best_step == X.R1B["max_updates"], "final_score": hist[-1]["score"] if hist else None,
              "gpu_hours_total": seg.get("gpu_hours_total"), "train_seconds": seg.get("train_seconds"), "data_wait_seconds": seg.get("data_seconds"), "peak_MiB": seg.get("peak_MiB"),
              "parameters": tr.n_params, "signature": tr.sig, "device": tr.device_info, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "checks": checks,
              "validation_history": [{k: h[k] for k in ("step", "label", "score", "score_nc", "score_bg", "t2m_rmse", "t2m_rmse_nc", "lr", "val_seconds")} for h in hist],
              "order_sha256_per_epoch": [{"epoch": e["epoch"], "order_sha256": e["order_sha256"], "offset_start": e["offset_start"], "train_loss_mean": e["train_loss_mean"], "inc_rms_mean": e["inc_rms_mean"]} for e in epochs],
              "order_sha256_identical_to_old_META_s43": orders_equal, "init_sha256": tr.system.u_init_sha256, "init_identical_to_old_arms": init_ok,
              "base": {k: tr.system.base_info[k] for k in ("sha256", "base_state_sha256", "best_score_recorded")}, "obs_stats_sha256": tr.obs_stats_sha256,
              "best_pt_sha256": R.sha256_file(out / "best.pt") if (out / "best.pt").exists() else None, "last_pt_sha256": R.sha256_file(out / "last.pt") if (out / "last.pt").exists() else None,
              "wall_s_this_process": time.time() - t0, "resumed_from": getattr(tr, "resumed_from", None), "workers": a.workers, "authorization_sha256": R.sha256_file(S.authorization_path()), "budget_seconds": b}
    R.atomic_json(res_p, result)
    X.ledger_add("note", stage="S43-finished-REAL-s43-fix", status=result["status"], steps=result["steps"], best_score=result["best_score"], gpu_hours_total=result["gpu_hours_total"], budget_seconds=b)
    S.set_state("S43_TRAINED", result_sha256=R.sha256_file(res_p), best_step=tr.best_step, best_score=tr.best)
    print("COMPLETE", json.dumps({k: result[k] for k in ("status", "steps", "best_step", "best_score", "final_score", "gpu_hours_total", "order_sha256_identical_to_old_META_s43", "best_pt_sha256", "last_pt_sha256")}), flush=True)
    return 0 if checks["ok"] and orders_equal else 1


# ---------------------------------------------------------------------------------------------- score (GPU)
def resolved_arms(seed: int, smoke: bool = False, real_ckpt: str | None = None, real_key: str = "ema") -> dict:
    """{arm: (path, key, expected_sha_or_None)} for one seed."""
    if seed == 42:
        arms = {"META_ema": (Path(S.ANCHORS[42]["meta_best"][0]), "ema", S.ANCHORS[42]["meta_best"][1]), "META_raw": (Path(S.ANCHORS[42]["meta_last"][0]), "u", S.ANCHORS[42]["meta_last"][1]),
                "REAL_ema": (Path(S.ANCHORS[42]["real_best"][0]), "ema", S.ANCHORS[42]["real_best"][1]), "REAL_raw": (Path(S.ANCHORS[42]["real_last"][0]), "u", S.ANCHORS[42]["real_last"][1])}
    else:
        if smoke:
            rc = Path(real_ckpt) if real_ckpt else smoke_dir() / "train/last.pt"
            arms = {"META_ema": (Path(S.ANCHORS[43]["meta_best"][0]), "ema", S.ANCHORS[43]["meta_best"][1]), "META_raw": (Path(S.ANCHORS[43]["meta_last"][0]), "u", S.ANCHORS[43]["meta_last"][1]),
                    "REAL_ema": (rc, real_key, None), "REAL_raw": (rc, "u", None)}
        else:
            res = json.loads((f2_dir() / "result.json").read_text())
            arms = {"META_ema": (Path(S.ANCHORS[43]["meta_best"][0]), "ema", S.ANCHORS[43]["meta_best"][1]), "META_raw": (Path(S.ANCHORS[43]["meta_last"][0]), "u", S.ANCHORS[43]["meta_last"][1]),
                    "REAL_ema": (f2_dir() / "best.pt", "ema", res["best_pt_sha256"]), "REAL_raw": (f2_dir() / "last.pt", "u", res["last_pt_sha256"])}
    return arms


def selected_files(seed: int, smoke: bool = False) -> dict:
    """Per-arm selected per-cycle record for the bitwise reproduction check: {arm: (path, sse_key, arm_key_in_record)}"""
    if seed == 42:
        return {"META_ema": (Path(S.ANCHORS[42]["meta_selected"][0]), "sse"), "REAL_ema": (Path(S.ANCHORS[42]["real_selected"][0]), "sse")}
    if smoke:
        return {}
    return {"META_ema": (Path(S.ANCHORS[43]["meta_selected"][0]), "sse"), "REAL_ema": (f2_dir() / "per_cycle_val_selected.jsonl", "sse")}


def cmd_score(a) -> int:
    seed = int(a.seed); smoke = bool(a.smoke)
    if smoke:
        if seed != 43:
            raise SystemExit("the smoke score is defined for seed 43 only")
        S.require_authorization("smoke", formal=False)
    else:
        S.require_authorization("score", formal=True)
        st = S.read_state()
        if st.get("state") not in ("S43_TRAINED", "S43_SCORING", "S43_SCORED"):
            raise SystemExit(f"formal scoring requires S43_TRAINED (both seeds), found {st.get('state')!r}")
    dev_info = ({"note": "same-process diagnostic smoke on the already guarded GPU", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")} if (smoke and os.environ.get("OFFGRID_DA_S43_SMOKE_SAME_PROCESS") == "1") else R.device_guard())
    device = torch.device("cuda:0")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    _ledger_baseline()
    outd = (smoke_dir() / "score_s43") if smoke else (p3_dir() / f"s{seed}")
    if outd.exists() and not smoke and (outd / f"final_s{seed}.json").exists():
        raise SystemExit(f"refusing to overwrite an existing scoring output: {outd}")
    outd.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); SEED = seed; stats_d = ST.decade_stats(); static = ST.StaticFields(); strata = static.strata()
    obs = D.load_obs_stats(obs_stats_path(SEED), SEED); w_in, sd = stats_d["weights"], stats_d["std"]
    base, base_info = B.load_a0_ema(SEED, device); g = static.tensor().to(device)
    mean_t = torch.as_tensor(stats_d["mean"], dtype=torch.float32, device=device)[None, :, None, None]; std_t = torch.as_tensor(stats_d["std"], dtype=torch.float32, device=device)[None, :, None, None]
    latw = MT.lat_weights(device); wgrid = latw[0, 0, :, 0][:, None].expand(121, 240)[None, None]; latw_grid = latw[0, 0, :, 0][:, None].expand(121, 240)
    strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    arm_specs = resolved_arms(SEED, smoke=smoke, real_ckpt=a.real_ckpt, real_key=a.real_key)
    us, ck_info = {}, {}
    for tag, (path, key, exp_sha) in arm_specs.items():
        ck_info[tag] = ckpt_info(path, key, exp_sha); us[tag] = load_u(SEED, path, key, static, obs, device)
    if not smoke and seed == 43:
        if ck_info["META_ema"]["seed"] != 43 or ck_info["REAL_ema"]["seed"] != 43 or obs["sha256"] != S.ANCHORS[43]["obs_stats_content"][1]:
            raise SystemExit("seed-43 binding violated in the scoring inputs")
    u0 = us["META_ema"]
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"))
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if a.workers else {}
    vloader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=a.workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
    acc = {k: np.zeros(82) for k in ARMS}; s_acc = {sk: {k: np.zeros(82) for k in ARMS} for sk in strata}; s_den = {sk: 0.0 for sk in strata}; den = 0.0; n = 0; ws_acc = {k: 0.0 for k in ARMS}
    nbhd = {src: {(lab, k): {"cells_coslat": 0.0, "sse": np.zeros(82), "cells": 0} for lab in ("with", "without") for k in ARMS} for src in X.SOURCES}
    inc = {k: {"se": np.zeros(82), "bias": np.zeros(82), "n": 0} for k in ARMS[2:]}
    mech = {"rm": np.zeros(82), "rr": np.zeros(82), "mm": np.zeros(82), "n": 0}
    held_acc = _empty_held_acc(); n_held = 0; n_cycles_no_heldout = 0; status_count = defaultdict(int); id_rows = []; overlap = []; roles_bad = []; time_mismatch = []
    tbl = OB.load_station_table(); inv = {v: k for k, v in tbl["gid"].items()}
    sel = {}
    for arm_, (p_, key_) in selected_files(SEED, smoke=smoke).items():
        sel[arm_] = {json.loads(l)["sample_id"]: json.loads(l) for l in p_.read_text().splitlines() if l.strip()}
    repro = {k_: (None if smoke else True) for k_ in ("META_ema", "REAL_ema", "nc")}
    per = []; gpu_s = 0.0; cuda = device.type == "cuda"
    with torch.inference_mode():
        for vi, batch in enumerate(vloader):
            if a.limit and vi >= a.limit:
                break
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); sid = batch["sample_id"][0]
            if cuda: torch.cuda.synchronize()
            t1 = time.time()
            a0o = B.a0_forward(base, x, g); xc = a0o["xc_norm"]; xc_phys = xc * std_t + mean_t
            prep = M.prepare_batch(batch["observations"], device, u0.static_raw, u0.q_unit)
            outs = {k_: us[k_](a0o["features"], xc, xc_phys, prep, "META" if k_.startswith("META") else "REAL") for k_ in us}
            if cuda: torch.cuda.synchronize()
            gpu_s += time.time() - t1
            for k_, o in outs.items():
                if not torch.isfinite(o["analysis"]).all():
                    raise ValueError(f"non-finite analysis output of {k_} at {sid}")
            phys = lambda t_: t_ * std_t + mean_t  # noqa: E731
            fields = {"bg": phys(x), "nc": phys(xc), **{k_: phys(o["analysis"]) for k_, o in outs.items()}}; yp = phys(y)
            d_b = float(MT.DEN_UNIT); den += d_b; n += 1
            rec = {"sample_id": sid, "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": {}, "sse_extra": {"ws10": {}}, "strata": {}, "status": dict(batch["source_status"]),
                   "n_tokens": {s: int(prep[s].n) for s in X.SOURCES}, "coverage": {s: (float(prep[s].has_any.float().mean()) if prep[s].n else 0.0) for s in X.SOURCES}}
            for k_ in ("archive_missing", "partial_archive"):
                status_count[f"aircraft:{k_}"] += int(batch["source_status"]["aircraft"] == k_)
            for k_, f in fields.items():
                s_ = MT.sse_channels(f, yp, latw).cpu().numpy(); acc[k_] += s_; rec["sse"][k_] = s_.tolist()
                e_sp = torch.sqrt(f[:, 0].double() ** 2 + f[:, 1].double() ** 2) - torch.sqrt(yp[:, 0].double() ** 2 + yp[:, 1].double() ** 2)
                ws_ = float(((e_sp * e_sp) * latw_grid).sum()); ws_acc[k_] += ws_; rec["sse_extra"]["ws10"][k_] = ws_
                for sk, m_ in strat_t.items():
                    ss = MT.sse_masked(f, yp, m_, latw).cpu().numpy(); s_acc[sk][k_] += ss; rec["strata"].setdefault(sk, {})[k_] = ss.tolist()
            for sk in strata:
                s_den[sk] += MT.den_of_mask(strata[sk], MT.lat_weights())
            if not smoke:
                for arm_ in sel:
                    srec = sel[arm_][sid]
                    repro[arm_] &= bool(np.array_equal(np.asarray(rec["sse"][arm_]), np.asarray(srec["sse"])))
                    if "sse_nc" in srec:
                        repro["nc"] &= bool(np.array_equal(np.asarray(rec["sse"]["nc"]), np.asarray(srec["sse_nc"])))
                    for sk in strata:
                        if srec.get("strata") and sk in srec["strata"] and "sse" in srec["strata"][sk]:
                            repro[arm_] &= bool(np.array_equal(np.asarray(rec["strata"][sk][arm_]), np.asarray(srec["strata"][sk]["sse"])))
                            if "sse_nc" in srec["strata"][sk]:
                                repro["nc"] &= bool(np.array_equal(np.asarray(rec["strata"][sk]["nc"]), np.asarray(srec["strata"][sk]["sse_nc"])))
            for k_ in inc:
                d_phys = fields[k_] - fields["nc"]; inc[k_]["se"] += ((d_phys.double() ** 2) * wgrid).sum((2, 3))[0].cpu().numpy()
                inc[k_]["bias"] += (((fields[k_].double() - yp.double()) * wgrid).sum((2, 3))[0] - ((fields["nc"].double() - yp.double()) * wgrid).sum((2, 3))[0]).cpu().numpy(); inc[k_]["n"] += 1
            r_ = fields["REAL_ema"].double() - fields["nc"].double() if "REAL_ema" in fields else fields["REAL_raw"].double() - fields["nc"].double()
            m_ = fields["META_ema"].double() - fields["nc"].double()
            mech["rm"] += ((r_ * m_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["rr"] += ((r_ * r_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["mm"] += ((m_ * m_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["n"] += 1
            for src in X.SOURCES:
                ha = prep[src].has_any.view(61, 120) if prep[src].n else torch.zeros(61, 120, dtype=torch.bool, device=device)
                cells = ha[:, None, :, None].expand(61, 2, 120, 2).reshape(122, 240)[:121]
                for lab, cm in (("with", cells), ("without", ~cells)):
                    nbhd[src][(lab, "nc")]["cells_coslat"] += float(latw_grid[cm].sum()); nbhd[src][(lab, "nc")]["cells"] += int(cm.sum())
                    for k_ in ARMS:
                        nbhd[src][(lab, k_)]["sse"] += MT.sse_masked(fields[k_], yp, cm, latw).cpu().numpy()
            h = held[vi]; ht = h["heldout"]
            if h["sample_id"] != sid:
                raise ValueError(f"held-out / context sample mismatch at index {vi}: {h['sample_id']} vs {sid}")
            ctx_names = set()
            if batch["observations"]["metar"]["n"]:
                with np.load(str(V1M.view_path(_dt.datetime(int(sid[:4]), int(sid[4:6]), int(sid[6:8]), int(sid[9:11])))), allow_pickle=True) as zz:
                    z = {k: zz[k] for k in zz.files}
                ctx_names = {str(z["station_id"][int(k)]) for k in np.unique(batch["observations"]["metar"]["station_idx"])}
            held_names = set(ht["station_name"].tolist()) if ht["n"] else set()
            if ctx_names & held_names:
                overlap.append({"sample_id": sid, "n": len(ctx_names & held_names)})
            bad = [nm for nm in held_names if tbl["role"].get(nm) != "heldout"]
            if bad:
                roles_bad.append({"sample_id": sid, "n": len(bad)})
            id_rows.append({"sample_id": sid, "n_heldout_tokens": int(ht["n"]), "n_heldout_names": len(held_names), "n_context_names": len(ctx_names), "intersection": len(ctx_names & held_names), "roles_ok": not bad})
            if ht["n"] == 0:
                n_cycles_no_heldout += 1
            else:
                lat = ht["lat"].astype(np.float64); lon = ht["lon"].astype(np.float64); var = ht["variable"]; val_ = ht["value"]; age = ht["age_h"]; gids = ht["station_gid"]
                day = (_dt.date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - _dt.date(2021, 1, 1)).days
                mv, ok = A.heldout_interpolate(fields, lat, lon, var)
                _heldout_accumulate6(held_acc, var, val_, gids, ht["station_idx"], day, age, mv, ok)
                n_held += int(ht["n"])
            per.append(rec)
            if (vi + 1) % 100 == 0:
                print(f"SCORE s{SEED} {vi + 1} cycles t={time.time() - t0:.0f}s gpu={gpu_s:.0f}s", flush=True)
    rmse = {k: {c: float(np.sqrt(acc[k][i] / den)) for i, c in enumerate(MT.IDX)} for k in ARMS}
    ws_rmse = {k: float(math.sqrt(ws_acc[k] / den)) for k in ARMS}
    with (outd / f"final_s{SEED}{'_smoke' if smoke else ''}.jsonl").open("w") as f:
        for r_ in per:
            f.write(json.dumps(r_) + "\n")
    held_summary = _held_summary6(held_acc, tbl, ARMS)
    held_summary["n_records"] = n_held; held_summary["n_cycles_without_heldout"] = n_cycles_no_heldout
    held_summary["identity"] = {"time_mismatches": time_mismatch, "context_heldout_name_overlaps": overlap, "heldout_roles_not_in_frozen_list": roles_bad, "per_cycle_rows": id_rows}
    R.atomic_json(outd / (f"heldout_s{SEED}{'_smoke' if smoke else ''}.json"), held_summary)
    R.atomic_json(outd / (f"heldout_per_day_s{SEED}{'_smoke' if smoke else ''}.json"), {k: {"se": v[0], "n": v[1]} for k, v in held_acc["per_day_all"].items()})
    R.atomic_json(outd / (f"heldout_per_station_gid_s{SEED}{'_smoke' if smoke else ''}.json"), {f"{g_}:{v}:{k_}": {"se": v2[0], "n": v2[1]} for (g_, v, k_), v2 in held_acc["station_acc"].items()})
    nbhd_out = {src: {f"{lab}:{k}": {"cells": v["cells"], "cos_lat_den": nbhd[src][(lab, "nc")]["cells_coslat"], "sse": v["sse"].tolist()} for (lab, k), v in nbhd[src].items()} for src in X.SOURCES}
    cos = np.where(mech["rr"] > 0, mech["rm"] / np.sqrt(np.maximum(mech["rr"], 1e-30) * np.maximum(mech["mm"], 1e-30)), np.nan); cos = np.where(mech["mm"] > 0, cos, np.nan)
    out = {"seed": SEED, "cycles": n, "den": den, "score": {k: MT.score_from_sse(acc[k], den, w_in, sd) for k in ARMS}, "t2m_rmse": {k: rmse[k]["2t"] for k in ARMS}, "physical_rmse_by_channel": rmse,
           "physical_rmse_extra": {"ws10": ws_rmse, "ws10_sse": ws_acc, "note": "WS10 = per-point speed modulus sqrt(10u²+10v²) error, cos-lat pooled SSE then sqrt (wb2.speed_sse)"},
           "strata_score": {sk: {k: MT.score_from_sse(s_acc[sk][k], s_den[sk], w_in, sd) for k in ARMS} for sk in strata}, "strata_sse": {sk: {k: s_acc[sk][k].tolist() for k in ARMS} for sk in strata}, "strata_den": s_den,
           "neighbourhood": nbhd_out, "increment": {k: {"rms": np.sqrt(inc[k]["se"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "bias_change_vs_nc": (inc[k]["bias"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "n": inc[k]["n"]} for k in inc},
           "mechanism": {"cosine_similarity_REAL_vs_META_increment_per_channel": {c: (None if not np.isfinite(cos[i]) else float(cos[i])) for i, c in enumerate(MT.IDX)},
                         "rms_ratio_REAL_over_META_per_channel": {c: (None if mech["mm"][i] <= 0 else float(math.sqrt(mech["rr"][i] / mech["mm"][i]))) for i, c in enumerate(MT.IDX)}, "n": mech["n"]},
           "selected_records_reproduced_bitwise": repro, "checkpoints": ck_info, "base": {k: base_info[k] for k in ("seed", "path", "sha256", "base_state_sha256", "params", "step", "best_score_recorded")},
           "obs_stats_sha256": obs["sha256"], "status_counts_2021": dict(status_count), "gpu_seconds": round(gpu_s, 1), "seconds": round(time.time() - t0, 1), "limit": a.limit, "smoke": smoke, "stand_in": smoke,
           "real_ckpt": str(arm_specs["REAL_ema"][0]), "git_head": R.git_head(), "device": dev_info}
    R.atomic_json(outd / (f"final_s{SEED}{'_smoke' if smoke else ''}.json"), out)
    # tables
    pd.DataFrame([{"arm": k, "channel": ch, "group": MT.GROUP_NAME[next(gr for gr, ix in MT.GROUPS if i in ix)], "rmse_physical": rmse[k][ch], "unit": C.CHANNEL_UNITS[ch]} for k in ARMS for i, ch in enumerate(MT.IDX)]).to_csv(outd / f"metrics_by_channel_s{SEED}.csv", index=False)
    rows_s = [{"seed": SEED, "stratum": sk, "arm": k, "score": v[k], "t2m_rmse": float(np.sqrt(np.asarray(out["strata_sse"][sk][k])[MT.IDX["2t"]] / out["strata_den"][sk]))} for sk, v in out["strata_score"].items() for k in ARMS]
    hours = np.asarray([r_["hour"] for r_ in sorted(per, key=lambda r_: r_["sample_id"])]); months = np.asarray([r_["month"] for r_ in sorted(per, key=lambda r_: r_["sample_id"])])
    per_sorted = sorted(per, key=lambda r_: r_["sample_id"])
    groups_by = {"season": [MT.season_of(int(m)) for m in months], "phase": [f"{int(h_):02d}Z" for h_ in hours], "acars_status": [r_["status"].get("aircraft", "?") for r_ in per_sorted], "metar_cov_quartile": [("none" if r_["n_tokens"]["metar"] == 0 else ("q1" if r_["coverage"]["metar"] <= 1 / 3 else "q2" if r_["coverage"]["metar"] <= 2 / 3 else "q3")) for r_ in per_sorted]}
    for lab, labels in groups_by.items():
        grp = defaultdict(list)
        for i, l_ in enumerate(labels):
            grp[l_].append(i)
        for gl, idx in sorted(grp.items()):
            den_ = len(idx) * float(MT.DEN_UNIT)
            for k in ARMS:
                s_ = np.asarray([per_sorted[i]["sse"][k] for i in idx]).sum(0); rows_s.append({"seed": SEED, "stratum": f"{lab}:{gl}", "arm": k, "score": MT.score_from_sse(s_, den_, w_in, sd), "t2m_rmse": float(np.sqrt(s_[2] / den_)), "cycles": len(idx)})
    pd.DataFrame(rows_s).to_csv(outd / f"strata_s{SEED}.csv", index=False)
    nb_rows = []
    for src in X.SOURCES:
        for lab in ("with", "without"):
            dn_ = nbhd_out[src][f"{lab}:nc"]["cos_lat_den"]
            for k in ARMS:
                se = np.asarray(nbhd_out[src][f"{lab}:{k}"]["sse"]); nb_rows.append({"seed": SEED, "source": src, "patches": lab, "arm": k, "cells": nbhd_out[src][f"{lab}:{k}"]["cells"], "t2m_rmse": math.sqrt(se[2] / dn_) if dn_ else None, "mslp_rmse": math.sqrt(se[3] / dn_) if dn_ else None,
                                                                                                                                           "u_100_300_rmse": math.sqrt(se[[MT.IDX[f"u_{p}"] for p in (100, 150, 200, 250, 300)]].sum() / (5 * dn_)) if dn_ else None})
    pd.DataFrame(nb_rows).to_csv(outd / f"neighbourhood_s{SEED}.csv", index=False)
    held_rows = [{"weighting": "station", "variable": k_.split(":")[0], "arm": k_.split(":")[1], "n": v_["stations"], "rmse": v_["rmse"], "unit": C.CHANNEL_UNITS[{"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k_.split(":")[0]]]} for k_, v_ in held_summary["station_equal"].items()]
    held_rows += [{"weighting": "report", "subset": lab, "variable": k_.split(":")[0], "arm": k_.split(":")[1], "n": v_["n"], "rmse": v_["rmse"], "unit": C.CHANNEL_UNITS[{"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k_.split(":")[0]]]} for lab in ("all", "age_le_30") for k_, v_ in held_summary[lab].items()]
    pd.DataFrame(held_rows).to_csv(outd / f"heldout_metrics_s{SEED}.csv", index=False)
    # ---- formal checks: seed-42 old anchors / seed-43 old NC+META anchors
    anchor = {"ok": None}
    if not smoke:
        if SEED == 42:
            old_fin = json.loads((OLDFIX / "f3/final_s42.json").read_text()); old_per = {json.loads(l)["sample_id"]: json.loads(l) for l in (OLDFIX / "f3/final_s42.jsonl").read_text().splitlines() if l.strip()}
            six = ["z_500", "t_850", "2t", "msl", "q_700", "u_850", "v_850", "10u", "10v"]
            cfg_ok = all(abs(rmse[k][c] - old_fin["physical_rmse_by_channel"][k][c]) <= 1e-12 * max(1e-30, abs(old_fin["physical_rmse_by_channel"][k][c])) for k in ARMS for c in six)
            j_ok = all(abs(out["score"][k] - old_fin["score"][k]) <= 1e-12 * max(1e-30, abs(old_fin["score"][k])) for k in ARMS)
            per_arm_eq = {k: sum(1 for r_ in per_sorted if np.array_equal(np.asarray(r_["sse"][k]), np.asarray(old_per[r_["sample_id"]]["sse"][k]))) for k in ARMS}
            per_arm_maxrel = {k: max(float(np.max(np.abs(np.asarray(r_["sse"][k]) - np.asarray(old_per[r_["sample_id"]]["sse"][k])) / np.maximum(np.abs(np.asarray(old_per[r_["sample_id"]]["sse"][k])), 1e-30))) for r_ in per_sorted) for k in ARMS}
            strata_eq = all(np.array_equal(np.asarray(r_["strata"][sk][k]), np.asarray(old_per[r_["sample_id"]]["strata"][sk][k])) for r_ in per_sorted[::37] for sk in strata for k in ARMS)
            wbs = json.loads((S.WB2_TABLES / "wb2_summary.json").read_text())
            wb_old = {m: {k: wbs["headline"][m]["rmse"][k] for k in ARMS} for m in wbs["headline"] if wbs["headline"][m]["rmse"]}
            wb_ok = all(abs(rmse[k][c] - wb_old[m][k]) <= 1e-12 * abs(wb_old[m][k]) for m, chs in {"Z500": ["z_500"], "T850": ["t_850"], "T2M": ["2t"], "MSLP": ["msl"], "Q700": ["q_700"]}.items() for c in chs for k in ARMS)
            wv_ok = all(abs(math.sqrt(sum(rmse[k][c] ** 2 for c in ("u_850", "v_850"))) - wb_old["WV850"][k]) <= 1e-12 * wb_old["WV850"][k] for k in ARMS)
            held_old = json.loads((OLDFIX / "f3/heldout_s42.json").read_text()); held_ok = all(held_summary["all"][k_]["n"] == v_["n"] and abs(held_summary["all"][k_]["rmse"] - v_["rmse"]) <= 1e-9 * max(1.0, abs(v_["rmse"])) for k_, v_ in held_old["all"].items() if k_ in held_summary["all"])
            anchor = {"ok": bool(cfg_ok and j_ok and all(v_ == n for v_ in per_arm_eq.values()) and strata_eq and wb_ok and wv_ok and held_ok), "six_channel_rmse_matches_old_f3": cfg_ok, "J_matches_old_f3": j_ok, "per_cycle_sse_bitwise_equal_counts_of": per_arm_eq,
                      "per_cycle_sse_max_rel_diff_of": per_arm_maxrel, "per_cycle_sse_bitwise_all_6_arms": all(v_ == n for v_ in per_arm_eq.values()), "strata_sampled_bitwise": strata_eq, "wb2_six_metrics_match_saved_table": wb_ok, "wb2_wv850_matches_saved_table": wv_ok,
                      "heldout_counts_rmse_match_old": held_ok, "ws10_status_now": "COMPUTED", "note": "the new s42 pass includes the real WS10; the six old metrics and all per-cycle SSE reproduce bitwise"}
        else:
            old_fin = json.loads((OLD / "b4/final_s43.json").read_text()); old_per = {json.loads(l)["sample_id"]: json.loads(l) for l in Path(S.ANCHORS[43]["old_final_jsonl"][0]).read_text().splitlines() if l.strip()}
            old_nc, old_meta = old_fin["score"]["nc"], old_fin["score"]["META_ema"]
            per_arm_eq = {k: sum(1 for r_ in per_sorted if np.array_equal(np.asarray(r_["sse"][k]), np.asarray(old_per[r_["sample_id"]]["sse"][k]))) for k in ("bg", "nc", "META_ema", "META_raw")}
            per_arm_maxrel = {k: max(float(np.max(np.abs(np.asarray(r_["sse"][k]) - np.asarray(old_per[r_["sample_id"]]["sse"][k])) / np.maximum(np.abs(np.asarray(old_per[r_["sample_id"]]["sse"][k])), 1e-30))) for r_ in per_sorted) for k in ("bg", "nc", "META_ema", "META_raw")}
            j_ok = abs(out["score"]["nc"] - old_nc) <= 1e-12 * old_nc and abs(out["score"]["META_ema"] - old_meta) <= 1e-12 * old_meta and abs(out["score"]["bg"] - old_fin["score"]["bg"]) <= 1e-12 * old_fin["score"]["bg"]
            old_sel_nc = {json.loads(l)["sample_id"]: json.loads(l)["sse_nc"] for l in Path(S.ANCHORS[43]["meta_selected"][0]).read_text().splitlines() if l.strip()}
            nc_sel_ok = sum(1 for r_ in per_sorted if np.array_equal(np.asarray(r_["sse"]["nc"]), np.asarray(old_sel_nc[r_["sample_id"]]))) == n
            held_old = json.loads(Path(S.ANCHORS[43]["old_heldout"][0]).read_text()); held_ok = all(held_summary["all"][k_]["n"] == v_["n"] and abs(held_summary["all"][k_]["rmse"] - v_["rmse"]) <= 1e-9 * max(1.0, abs(v_["rmse"])) for k_, v_ in held_old["all"].items() if k_.split(":")[1] in ("bg", "nc", "META_ema", "META_raw") and k_ in held_summary["all"])
            anchor = {"ok": bool(j_ok and all(v_ == n for v_ in per_arm_eq.values()) and nc_sel_ok and held_ok), "J_nc_meta_bg_match_old_b4": j_ok, "per_cycle_sse_bitwise_equal_counts_of": per_arm_eq, "per_cycle_sse_max_rel_diff_of": per_arm_maxrel,
                      "nc_matches_selected_record_sse_nc": nc_sel_ok, "heldout_counts_rmse_match_old_nonREAL": held_ok, "old_REAL_rows_ignored": "the old buggy REAL_s43 rows are INVALIDATED_BY_UNIT_BUG and never compared", "ws10_status_now": "COMPUTED"}
    out["anchor_checks"] = anchor
    if smoke:
        # exercise the two-path headline + WS10 consumption end-to-end on the small sample
        h_t = W.headline_from_records(out, per, ARMS, n, float(MT.DEN_UNIT), 2021)
        out["smoke_headline_status"] = {m: h_t["table"][m]["status"] for m in h_t["table"]}
        out["smoke_ws10_rmse"] = h_t["table"]["WS10"]["rmse"]
        R.atomic_json(outd / "final_s43_smoke.json", out)
    R.atomic_json(outd / f"anchor_checks_s{SEED}.json", anchor)
    if not smoke:
        X.ledger_add("inference", stage="S43-score", gpu_seconds=round(time.time() - T_IMPORT0, 1), note=f"whole-process wall on the pinned GPU (seed {SEED}, 6 arms, WS10)", seed=SEED, ok=anchor["ok"], device=os.environ.get("CUDA_VISIBLE_DEVICES"))
        if not anchor["ok"]:
            S.mark_blocked("BLOCKED_SCORE", f"seed {SEED} scoring anchor mismatch: {json.dumps(anchor)}")
        st = S.read_state()
        if seed == 42 and st.get("state") in ("S43_TRAINED", "S43_SCORING"):
            S.set_state("S43_SCORING", scored=[42])
        if seed == 43 and anchor["ok"]:
            S.set_state("S43_SCORED", scored=[42], result_sha256=R.sha256_file(outd / "final_s43.json"))
    print("SCORE", json.dumps({"seed": SEED, "smoke": smoke, "cycles": n, "limit": a.limit, "score": {k: round(v, 6) for k, v in out["score"].items()}, "ws10": {k: round(v, 5) for k, v in ws_rmse.items()}, "anchor_ok": anchor.get("ok"),
                               "repro": repro, "gpu_seconds": round(gpu_s, 1), "seconds": out["seconds"]}), flush=True)
    return 0 if (smoke or (anchor["ok"] and all(v_ is True for v_ in repro.values()))) else 1


# ============================================================================================== P1: smoke (diagnostic, GPU)
def cmd_smoke(a) -> int:
    S.require_authorization("smoke", formal=False); _ledger_baseline(); os.environ["OFFGRID_DA_S43_SMOKE_SAME_PROCESS"] = "1"; R.device_guard(); g = R.pick_idle_gpu(3)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("2", "3"):
        raise SystemExit("smoke must run on the pinned GPU 2/3")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    t0 = time.time(); outd = smoke_dir() / "train"; rec = {"phase": "S43-smoke", "gpu": g, "workers": a.workers}
    S.check_budget(300.0, reserve=6000.0)
    kw = dict(workers=a.workers, io_rate_MiB_s=25.0, trial=True, train_ids=TRAIN_SMOKE, val_ids=EVAL_SMOKE, obs_stats_path=obs_stats_path(43), ledger_phase="S43-smoke")
    tr1 = TR.Trainer("REAL", 43, outd / "run_a", **kw)
    rec["init_sha_matches_s43"] = tr1.system.u_init_sha256 == S.INIT_SHA[43]
    if not rec["init_sha_matches_s43"]:
        raise SystemExit("smoke trainer init sha differs from the s43 init")
    seg = tr1.run(stop_after_steps=8); rec["seg1"] = {k: seg[k] for k in ("status", "step", "train_seconds", "peak_MiB")}
    rec["seg1_sha_u"] = TR.param_sha(tr1.system.u); rec["seg1_sha_ema"] = shadow_dict_sha(tr1.ema)
    rk = torch.load(outd / "run_a/last.pt", map_location="cpu", weights_only=False); rec["last_step"] = int(rk["step"]); del tr1, rk
    tr2 = TR.Trainer("REAL", 43, outd / "run_a", guard=False, **kw); seg2 = tr2.run(resume=outd / "run_a/last.pt", stop_after_steps=4)
    rec["seg2"] = {k: seg2[k] for k in ("status", "step", "train_seconds")}; rec["resume_step"] = int(seg2["step"]); rec["resumed_from"] = getattr(tr2, "resumed_from", None)
    sha_u_2 = TR.param_sha(tr2.system.u); sha_ema_2 = shadow_dict_sha(tr2.ema); del tr2
    tr3 = TR.Trainer("REAL", 43, outd / "run_b", guard=False, **kw); seg3 = tr3.run(stop_after_steps=12)
    rec["uninterrupted_step"] = int(seg3["step"]); rec["resume_matches_uninterrupted_u_bitwise"] = sha_u_2 == TR.param_sha(tr3.system.u)
    rec["resume_matches_uninterrupted_ema_bitwise"] = sha_ema_2 == shadow_dict_sha(tr3.ema)
    rec["best_pt_exists"] = (outd / "run_a/best.pt").exists() and (outd / "run_a/last.pt").exists(); del tr3
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    # scoring smoke: 3 cycles, all arms, heldout gid, strata, WS10, headline two-path consumption (stand-in weights = the 12-step smoke weights)
    class _A: pass
    aa = _A(); aa.seed = 43; aa.workers = a.workers; aa.limit = 3; aa.smoke = True; aa.real_ckpt = str(outd / "run_a/last.pt"); aa.real_key = "ema"
    rc = cmd_score(aa)
    sj = json.loads((smoke_dir() / "score_s43/final_s43_smoke.json").read_text()) if (smoke_dir() / "score_s43/final_s43_smoke.json").exists() else {}
    rec["score_smoke"] = {"rc": rc, "cycles": sj.get("cycles"), "ws10_status": sj.get("smoke_headline_status"), "has_heldout": bool((smoke_dir() / "score_s43/heldout_s43_smoke.json").exists()),
                          "has_strata": bool(sj.get("strata_sse")), "ws10_rmse": sj.get("smoke_ws10_rmse")}
    rec["ok"] = bool(rec["init_sha_matches_s43"] and rec["last_step"] == 8 and rec["resume_step"] == 12 and rec["resume_matches_uninterrupted_u_bitwise"] and rec["resume_matches_uninterrupted_ema_bitwise"]
                     and rec["best_pt_exists"] and rc == 0 and sj.get("cycles") == 3 and all(v == "COMPUTED" for v in (sj.get("smoke_headline_status") or {}).values()))
    rec["seconds"] = round(time.time() - t0, 1); rec["git_head"] = R.git_head(); rec["note"] = "diagnostic only (trial=True, stand-in smoke weights); never a formal result"
    R.atomic_json(smoke_dir() / "smoke.json", rec)
    _ledger_tail("S43-smoke", ok=rec["ok"], device=os.environ.get("CUDA_VISIBLE_DEVICES"))
    print("SMOKE", json.dumps({"ok": rec["ok"], "seg1": rec["seg1"], "seg2": rec["seg2"], "resume_eq_u": rec["resume_matches_uninterrupted_u_bitwise"], "resume_eq_ema": rec["resume_matches_uninterrupted_ema_bitwise"], "score_smoke": rec["score_smoke"]}), flush=True)
    return 0 if rec["ok"] else 1


def shadow_dict_sha(ema) -> str:
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(ema.shadow.items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def hashlib_sha(x) -> str:
    import hashlib
    return hashlib.sha256(str(x).encode()).hexdigest()


# ============================================================================================== close P1 (CPU)
def cmd_close_p1(a) -> int:
    if X.RUN_ID is None:
        raise SystemExit("run id not set")
    if not S.authorization_path().exists():
        raise SystemExit("no authorisation — run prereg first")
    p1 = p1_dir(); anc = {str(s): S.verify_anchors(s) for s in SEEDS}
    stats_rep = json.loads((p1 / "obs_stats_replay_s43.json").read_text()) if (p1 / "obs_stats_replay_s43.json").exists() else {}
    sens = json.loads((p1 / "sensitivity_s43.json").read_text()) if (p1 / "sensitivity_s43.json").exists() else {}
    reuse = json.loads((p1 / "meta_reuse_s43.json").read_text()) if (p1 / "meta_reuse_s43.json").exists() else {}
    smoke = json.loads((smoke_dir() / "smoke.json").read_text()) if (smoke_dir() / "smoke.json").exists() else {}
    xc = json.loads((p1 / "xc_dump_s43.json").read_text()) if (p1 / "xc_dump_s43.json").exists() else {}
    b = S.budget_snapshot()
    # training / scoring projection from measured evidence: replay per-cycle (single arm, incl. heldout) as the validation-cost proxy; historical s42 F2 12,074.4 s
    rpc_raw = (reuse.get("full_replay_2021") or {}).get("seconds_per_cycle")
    rpc = float(rpc_raw) if isinstance(rpc_raw, (int, float)) and 0.0 < float(rpc_raw) < 1.0 else 0.15           # a resumed-from-partial pass records null; historical whole pass = 0.1508 s/cycle (resume_02 fresh replay)
    train_est = 12074.4 * 1.15; score_est = 2 * (rpc * N_CYCLES * 1.6 + 60.0)
    remaining = S.S43["budget_gpu_seconds_total"] - S.gpu_seconds_used()
    checks = {"plan_ok": S.plan_checks()["ok"], "anchors_42_intact": anc["42"]["ok"], "anchors_43_intact": anc["43"]["ok"],
              "xc_dump_s43_ok": bool(xc.get("ok") and xc.get("a0_sha256") == S.ANCHORS[43]["a0_best"][1]), "obs_stats_replay_s43_ok": bool(stats_rep.get("ok")), "sensitivity_s43_ok": bool(sens.get("ok")),
              "meta_reuse_s43_verified": bool(reuse.get("verdict") == "META_REUSE_VERIFIED" and reuse.get("ok")), "smoke_ok": bool(smoke.get("ok")), "anchor_42_intact": anc["42"]["ok"], "anchor_43_intact": anc["43"]["ok"],
              "budget_fits": bool(remaining >= train_est + score_est + 600.0), "code_committed_at_close": not S.code_dirty()}
    ready = {"ok": all(checks.values()), "checks": checks, "at": R.timestamp(), "git_head": R.git_head(), "code_sha256": S.code_sha256(), "anchors_ok": {k: v["ok"] for k, v in anc.items()},
             "meta_reuse_verdict": reuse.get("verdict"), "sensitivity_ok": sens.get("ok"), "obs_stats_replay_ok": stats_rep.get("ok"), "smoke_ok": smoke.get("ok"),
             "summary": {"resource": {"replay_seconds_per_cycle": rpc, "train_estimate_s": round(train_est, 1), "score_estimate_s": round(score_est, 1), "budget": b, "remaining_after_projection": round(remaining - train_est - score_est, 1)}},
             "authorization_sha256": R.sha256_file(S.authorization_path())}
    R.atomic_json(p1 / "ready.json", ready)
    if ready["ok"]:
        S.set_state("S43_READY_FOR_TRAINING", ready_sha256=R.sha256_file(p1 / "ready.json"), meta_reuse="META_REUSE_VERIFIED")
    else:
        S.mark_blocked("BLOCKED_P1", f"P1 checks failed: {[k for k, v in checks.items() if not v]}")
    print("CLOSE-P1", json.dumps({"ok": ready["ok"], "checks": checks, "projection": ready["summary"]["resource"]}), flush=True)
    return 0 if ready["ok"] else 1


def cmd_authorize(a) -> int:
    """Bind the PASS consistency record (path, sha256, git head, status) of the committed tree into the S43 authorisation."""
    p = ROOT / a.bind_record
    rec = json.loads(p.read_text())
    if rec.get("status") != "PASS":
        raise SystemExit(f"record is not PASS: {rec.get('status')}")
    from offgrid_da.consistency import guard as G
    chk = G.require_pass_record(p, repo_root=ROOT, quiet=True, require_gpu_evidence=bool(rec.get("gpu_code_touched")))
    doc = {"record": str(p.relative_to(ROOT)), "sha256": R.sha256_file(p), "git_head": rec.get("git_head"), "status": rec.get("status"), "code_fingerprint": rec.get("code_fingerprint"), "gpu_evidence": rec.get("gpu_evidence")}
    if a.rebind_code:
        a_ = json.loads(S.authorization_path().read_text()); hist = a_.setdefault("history", []); hist.append({"at": R.timestamp(), "event": "rebind_code_and_record", "previous_code": a_.get("code"), "previous_consistency": a_.get("consistency"), "reason": a.reason or "post-formal engineering fix: re-gated tree + record rebound (unchanged scope / budget / anchors)"})
        a_["code"] = {"git_head": R.git_head(), "code_sha256": S.code_sha256(), "committed": not S.code_dirty()}; a_["consistency"] = None; R.atomic_json(S.authorization_path(), a_)
    S.bind_consistency(doc)
    print("AUTHORIZE", json.dumps({"bound": doc["record"], "sha256": doc["sha256"], "git_head": doc["git_head"], "gpu_evidence_n": len(doc["gpu_evidence"] or [])}), flush=True); return 0


def cmd_status(a) -> int:
    st = S.read_state(); print(json.dumps({"run_id": X.RUN_ID, "run_dir": str(S.run_dir()), "state": st.get("state"), "verdict": st.get("verdict"), "history": [h["state"] for h in st.get("history", [])],
                                           "budget": S.budget_snapshot(), "blocked": X.blocked(), "s43_files": sorted(p.name for p in S.s43_dir().iterdir())}, default=str, indent=1)); return 0


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=list(S.S43["phases"]) + ["authorize"])
    ap.add_argument("--seed", type=int, choices=(42, 43)); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--real-ckpt", default=None); ap.add_argument("--real-key", default="ema", choices=("ema", "u"))
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--resume", action="store_true"); ap.add_argument("--final-only", action="store_true"); ap.add_argument("--bind-record", default=None); ap.add_argument("--rebind-code", action="store_true"); ap.add_argument("--reason", default=None)
    a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root(create=False)
    fn = {"prereg": cmd_prereg, "stats-xc": cmd_stats_xc, "stats-cpu": cmd_stats_cpu, "sens": cmd_sens, "replay": cmd_replay, "smoke": cmd_smoke, "close-p1": cmd_close_p1, "train": cmd_train, "score": cmd_score, "decide": cmd_decide, "status": cmd_status}
    try:
        if a.phase == "authorize":
            if not a.bind_record:
                raise SystemExit("--bind-record PATH required")
            return cmd_authorize(a)
        if a.phase == "score" and a.seed is None:
            raise SystemExit("--seed 42|43 required")
        rc = fn[a.phase](a)
        return rc
    finally:
        if a.phase == "train" and GPU_TOUCHED:
            try:
                _ledger_tail("S43-train-tail", note="process tail after result writing")
            except Exception:  # noqa: BLE001
                pass


def cmd_decide(a) -> int:
    S.require_authorization("decide", formal=True); st = S.read_state()
    if st.get("state") not in ("S43_SCORED", "S43_DECIDED"):
        raise SystemExit(f"decide requires S43_SCORED (both seeds scored), found {st.get('state')!r}")
    p3 = p3_dir(); fin, per, held = {}, {}, {}
    for s in SEEDS:
        d_ = p3 / f"s{s}"; fj = json.loads((d_ / f"final_s{s}.json").read_text()); hp = json.loads((d_ / f"heldout_s{s}.json").read_text())
        assert fj["smoke"] is False and fj["stand_in"] is False and fj["limit"] is None and fj["cycles"] == N_CYCLES and fj["seed"] == s, f"seed {s}: not the formal full scoring"
        anc = json.loads((d_ / f"anchor_checks_s{s}.json").read_text())
        if not anc.get("ok"):
            raise SystemExit(f"seed {s} anchor check not ok: {json.dumps(anc)[:600]}")
        if not all(v_ is True for v_ in fj["selected_records_reproduced_bitwise"].values()):
            raise SystemExit(f"seed {s}: selected records not reproduced bitwise: {fj['selected_records_reproduced_bitwise']}")
        pd_path = d_ / f"heldout_per_day_s{s}.json"
        if pd_path.exists():
            hp["per_day"] = json.loads(pd_path.read_text())                                              # the per-day pooled SSE/N written by the scoring pass (the correct map; heldout_s*.json per_day had a summary-key typo, fixed for future passes)
        fin[s] = fj; per[s] = read_jsonl(d_ / f"final_s{s}.jsonl"); held[s] = hp
    train_val, train_epochs = {}, {}
    for s, d_ in ((42, OLDFIX / "f2/REAL_s42_fix"), (43, f2_dir())):
        train_val[s] = read_jsonl(d_ / "validation.jsonl"); train_epochs[s] = read_jsonl(d_ / "epochs.jsonl")
    stats_d = ST.decade_stats(); boot = dict(S.S43["boot"]); boot["sensitivity_blocks"] = tuple(boot["sensitivity_blocks"])
    s42_old_dec = json.loads(Path(S.ANCHORS[42]["decision"][0]).read_text()); s42_old_bs = json.loads((OLDFIX / "f3/bootstrap_summary.json").read_text())
    reuse = json.loads((p1_dir() / "meta_reuse_s43.json").read_text()); ready = json.loads((p1_dir() / "ready.json").read_text())
    smoke = json.loads((smoke_dir() / "smoke.json").read_text())
    anc42 = S.verify_anchors(42)["ok"]; anc43 = S.verify_anchors(43)["ok"]
    engineering_ok = bool(anc42 and anc43 and ready.get("ok") and smoke.get("ok") and S.budget_snapshot()["within_budget"] and all(json.loads((p3 / f"s{s}/anchor_checks_s{s}.json").read_text())["ok"] for s in SEEDS))
    res = S.decide_core(fin=fin, per=per, held=held, train_val=train_val, train_epochs=train_epochs, weights=stats_d["weights"], std=stats_d["std"], thresholds=X.THRESHOLDS, boot=boot,
                        meta_reuse_ok=bool(reuse.get("verdict") == "META_REUSE_VERIFIED"), ws10_complete=True, engineering_ok=engineering_ok, s42_expected={"J": s42_old_dec["J"], "bootstrap": s42_old_bs["bootstrap"]},
                        s42_old_verdict=s42_old_dec.get("verdict"), main_gain_min_pct=F["main_gain_min_pct"])
    rep = res["s42_anchor_reproduction"]
    if not (rep and rep["ok"]):
        S.mark_blocked("BLOCKED_DECIDE", f"seed-42 anchor reproduction failed: {json.dumps(rep)[:500]}"); raise SystemExit("BLOCKED: seed-42 bootstrap / J reproduction failed")
    # ---- tables
    rows_r = []
    for s in SEEDS:
        tbl = res["headline"][s]; du_df = {m: W.DISPLAY[m] for m in W.SEVEN}
        for m in W.SEVEN:
            row = tbl[m]
            for arm in ARMS:
                v = row["rmse"][arm] if row.get("rmse") else None
                rows_r.append({"seed": s, "metric": m, "arm": arm, "rmse_native": v, "unit_native": row["unit"], "display_value": None if v is None else v * du_df[m][1], "display_unit": du_df[m][0],
                               "status": row["status"], "channels": "+".join(row["channels"]), "max_rel_diff_two_paths": row.get("max_rel_diff_paths")})
    pd.DataFrame(rows_r).to_csv(p3 / "headline_rmse_by_arm.csv", index=False)
    pd.DataFrame(res["headline_rows"]).to_csv(p3 / "headline_gains.csv", index=False)
    for name in ("strata", "metrics_by_channel", "neighbourhood", "heldout_metrics"):
        parts = [pd.read_csv(p3 / f"s{s}/{name}_s{s}.csv") for s in SEEDS]
        parts = [pt if "seed" in pt.columns else pt.assign(seed=s) for pt, s in zip(parts, SEEDS)]
        pd.concat(parts, ignore_index=True).to_csv(p3 / f"{name}.csv", index=False)
    R.atomic_json(p3 / "bootstrap_summary.json", {"bootstrap": res["bootstrap"], "bonferroni_97p5": res["bonferroni_97p5"], "holm_p": res["holm_p"], "gains_pct": res["gains_pct"], "joint_gains_pct": res["joint_gains_pct"], "J": res["J"],
                                                   "s42_anchor_reproduction": rep})
    R.atomic_json(p3 / "per_seed_scores.json", {"J": res["J"], "gains_pct": res["gains_pct"], "joint_gains_pct": res["joint_gains_pct"], "single_seed_s42_recomputed": res["single_seed_s42_recomputed"], "single_seed_s43": res["single_seed_s43"],
                                                 "dual": res["dual"], "protections": res["protections"], "stability": res["stability"], "heldout_direction": {str(s): res["heldout"][s]["direction"] for s in SEEDS}})
    verdict = res["dual"]["verdict"]
    cand = None
    if verdict == "R1BFIX_DUAL_DEV_PASS":
        cand = {"research_candidate": "R1b-fix dual-seed paired confirmation (REAL_s42_fix, REAL_s43_fix on frozen A0_s42 / A0_s43; matched META_s42 / META_s43; NC = A0_s42 / A0_s43)",
                "created": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": S.S43["plan_commit"], "decision_sha256": None, "substage": S.SUBSTAGE,
                "REAL": {f"REAL_s{s}": {"best_pt_sha256": fin[s]["checkpoints"]["REAL_ema"]["sha256"], "best_step": fin[s]["checkpoints"]["REAL_ema"]["best_step"], "score_J": res["J"][s]["REAL_ema"], "a0_best_pt_sha256": S.ANCHORS[s]["a0_best"][1],
                                         "obs_stats_sha256": S.ANCHORS[s]["obs_stats_content"][1]} for s in SEEDS},
                "matched_META": {f"META_s{s}": {"best_pt_sha256": S.ANCHORS[s]["meta_best"][1], "score_J": res["J"][s]["META_ema"]} for s in SEEDS},
                "NC": {f"A0_s{s}": {"best_pt_sha256": S.ANCHORS[s]["a0_best"][1], "score_J": res["J"][s]["nc"]} for s in SEEDS},
                "metric": "J = sqrt(Σ_c w_c SSE_c / (D σ_c²)) + the seven WB2 headline RMSEs (Z500, T850, T2M, WS10, MSLP, Q700, WV850) with per-seed and joint paired 95 % CI; 1,460 cycles 2021 (development validation)",
                "per_cycle_sse": {str(s): str(p3 / f"s{s}/final_s{s}.jsonl") for s in SEEDS}, "heldout": {str(s): str(p3 / f"s{s}/heldout_s{s}.json") for s in SEEDS},
                "code_sha256": S.code_sha256(), "note": "research candidate only — the default production NC is unchanged; R2 / any AIFS forecast needs separate authorisation"}
    # ---- decision document
    dec = {"experiment_id": S.EXP_ID, "substage": S.SUBSTAGE, "stage": "P3", "verdict": verdict, "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": S.S43["plan_commit"],
           "dual_verdict": res["dual"], "single_seed_s43": res["single_seed_s43"], "single_seed_s42_old": {"verdict": s42_old_dec.get("verdict"), "J": s42_old_dec["J"]}, "single_seed_s42_recomputed": res["single_seed_s42_recomputed"],
           "gains_pct_J": res["gains_pct"], "joint_gains_pct_J": res["joint_gains_pct"], "bootstrap_main": res["bootstrap_main"], "bonferroni_97p5": res["bonferroni_97p5"], "holm_p": res["holm_p"], "J": res["J"],
           "headline_gains_joint": {m: {p: {"gain_pct": v["gain_pct"], "ci95": v["ci95"], "per_seed": v["per_seed"]} for p, v in g["joint"].items()} for m, g in res["headline_gains"].items()}, "protections_real_vs_nc": {k: v for k, v in res["protections"].items() if k.startswith("REAL")},
           "protections_meta_vs_nc": {k: v for k, v in res["protections"].items() if k.startswith("META")}, "stability": res["stability"],
           "heldout": {"direction": {str(s): res["heldout"][s]["direction"] for s in SEEDS}, "bootstrap": {str(s): res["heldout"][s]["bootstrap"] for s in SEEDS}, "joint_bootstrap": res["heldout_joint"],
                       "support": {str(s): {"n_T2M_records": res["heldout"][s]["n_T2M_records"], "n_stations_T2M": res["heldout"][s]["n_stations_T2M"], "n_stations_with_reports": res["heldout"][s]["n_stations_with_reports"]} for s in SEEDS}},
           "fidelity": {"selected_records_reproduced_bitwise": {str(s): fin[s]["selected_records_reproduced_bitwise"] for s in SEEDS}, "anchors_42": anc42, "anchors_43": anc43, "s42_anchor_reproduction": rep,
                        "s43_anchor_checks": json.loads((p3 / "s43/anchor_checks_s43.json").read_text()), "s42_anchor_checks": json.loads((p3 / "s42/anchor_checks_s42.json").read_text())},
           "meta_reuse_s43": {"verdict": reuse.get("verdict"), "ok": reuse.get("ok")}, "smoke_ok": smoke.get("ok"), "p1_ready_ok": ready.get("ok"), "budget": S.budget_snapshot(), "code_sha256": S.code_sha256(),
           "candidate_manifest": str(p3 / "candidate_manifest.json") if cand else None,
           "tables": {k: str(p3 / f"{k}.csv") for k in ("headline_rmse_by_arm", "headline_gains", "strata", "metrics_by_channel", "neighbourhood", "heldout_metrics")},
           "note": "post-hoc reporting of the seven WB2 metrics is pre-registered for this round (plan §4 P3.2); the primary verdict remains the original J H1 / §5.1 gates unchanged; both seeds share the 2021 development year and the bootstrap only reflects weather-time uncertainty"}
    R.atomic_json(p3 / "decision.json", dec)
    if cand:
        cand["decision_sha256"] = R.sha256_file(p3 / "decision.json"); R.atomic_json(p3 / "candidate_manifest.json", cand)
    S.set_state("S43_DECIDED", verdict=verdict, decision_sha256=R.sha256_file(p3 / "decision.json"))
    if verdict == "R1BFIX_DUAL_BLOCKED":
        S.mark_blocked("BLOCKED_DECIDE", "dual verdict R1BFIX_DUAL_BLOCKED — see p3/decision.json")
    print("DECISION", json.dumps({"verdict": verdict, "s43_single": res["single_seed_s43"]["verdict"], "single_s42_recomputed": res["single_seed_s42_recomputed"]["verdict"], "J": res["J"], "joint_gains_pct": res["joint_gains_pct"],
                                  "joint_ci95": {p: {"lo": res["bootstrap_main"][p]["joint"]["lo"], "hi": res["bootstrap_main"][p]["joint"]["hi"]} for p in ("REAL_vs_META", "REAL_vs_NC")},
                                  "s43_ci95": {p: {"lo": res["bootstrap_main"][p]["per_seed"][43]["lo"], "hi": res["bootstrap_main"][p]["per_seed"][43]["hi"]} for p in ("REAL_vs_META", "REAL_vs_NC")},
                                  "criteria": res["dual"]["detail"], "headline_joint": {m: {p: [round(v["joint"][p]["gain_pct"], 4), round(v["joint"][p]["ci95"]["lo"], 4), round(v["joint"][p]["ci95"]["hi"], 4)] for p in ("REAL_vs_META", "REAL_vs_NC")} for m, v in res["headline_gains"].items()},
                                  "hedout_T2M": {str(s): {k: res["heldout"][s]["direction"][k] for k in ("T2M_report_REAL_vs_META_pct", "T2M_report_REAL_vs_NC_pct", "T2M_station_REAL_vs_META_pct", "T2M_station_REAL_vs_NC_pct")} for s in SEEDS}}), flush=True)
    return 0 if verdict != "R1BFIX_DUAL_BLOCKED" else 1


if __name__ == "__main__":
    sys.exit(main())
