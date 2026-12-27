#!/usr/bin/env python3
"""Research V2 · R2.0 — lock inputs / candidates and pre-register the 48-cycle AIFS +6 h pilot.

Metadata / SHA hashing only: streams SHA256 over the authorised input files (60 unique ARCO frame shards, 48 V1
backgrounds, 144 V1 context views, constants, checkpoint, frozen statistics/static/candidates/S43 records) without
decoding arrays or opening ERA5 / target / observation values.  Writes protocol.json, input_lock.json, table48.csv,
era5_inherited_shas.json and preregistration.json; sets R2_PREREGISTERED.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

NUMERIC = (".npz", ".nc", ".npy", ".zst", ".parquet", ".bufr_d.nr")


class _Guard:
    def __init__(self): self.calls = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC DECODER OPENED during prereg: {path}")


@contextlib.contextmanager
def no_decode_guard():
    import xarray as xr
    g = _Guard(); real_load, real_open = np.load, xr.open_dataset
    np.load = g; xr.open_dataset = g
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open


def _hash_paced(path: Path, chunk: int = 8 << 20, rate_mib_s: float = 48.0) -> str:
    import hashlib
    h = hashlib.sha256(); t0 = time.time(); n = 0
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b); n += len(b)
            ahead = n / 2 ** 20 / rate_mib_s - (time.time() - t0)
            if ahead > 0.05:
                time.sleep(min(ahead, 0.5))
    return h.hexdigest()


def _aifs_weight_matrix_shas() -> dict:
    code = ("import json,sys,numpy as np; sys.path.insert(0,'src');"
            "from earthkit.regrid.db import find as fm;"
            "from offgrid_da.research_v2.r2.forecast import sparse_sha;"
            "zi,_=fm({'grid':(0.25,0.25)},{'grid':'N320'},'linear'); zo,_=fm({'grid':'N320'},{'grid':(0.25,0.25)},'linear');"
            "print(json.dumps({'in_0p25_to_n320_linear':sparse_sha(zi),'out_n320_to_0p25_linear':sparse_sha(zo)}))")
    try:
        out = subprocess.check_output([str(R2.AIFS_VENV_PY), "-c", code], cwd=str(ROOT), text=True, stderr=subprocess.PIPE, timeout=300)
        return json.loads(out)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    R2.require_run_id(); t0 = time.time()
    out = Path(a.out) if a.out else (R2.RUN_DIR / "prereg"); out.mkdir(parents=True, exist_ok=True)
    root = R2.ensure_run_root()
    # ---- checks (all metadata / hashes; no decoder)
    plan = R2.plan_checks(); cand = R2.candidate_manifest_check(); fref = R2.frozen_ref_checks(include_hashes=True)
    if not plan["ok"]:
        R2.mark_blocked("BLOCKED_PREREG", f"plan checks failed: {plan}"); raise SystemExit(1)
    if not cand["ok"]:
        R2.mark_blocked("BLOCKED_PREREG", f"candidate manifest/anchors failed: {cand}"); raise SystemExit(1)
    if not fref["all_ok"]:
        R2.mark_blocked("BLOCKED_PREREG", f"frozen reference checks failed: {[k for k,v in fref.items() if k!='all_ok' and not v['ok']]}"); raise SystemExit(1)
    env = R2.env_snapshot()
    wm = _aifs_weight_matrix_shas()
    with no_decode_guard() as g:
        # ---- frames (unique 60 near 2021-01-05 etc)
        frame_stamps = sorted({r[off] for r in R2.CYCLES for off in ("t_minus_12", "t_minus_6")})
        frames = {}; tframe = time.time()
        for i, st in enumerate(frame_stamps):
            p = R2.AIFS_INPUTS_2021 / f"{st}.npy.zst"
            if not p.is_file():
                R2.mark_blocked("BLOCKED_PREREG", f"missing authorised frame {p}"); raise SystemExit(1)
            frames[st] = {"path": str(p.resolve()), "sha256": _hash_paced(p), "bytes": p.stat().st_size}
            if (i + 1) % 10 == 0:
                print(f"frames hashed {i+1}/{len(frame_stamps)} t={time.time()-tframe:.0f}s", flush=True)
        # ---- backgrounds + views with published manifest SHA verification and actual content SHA lock
        v1 = R2.read_json(R2.FROZEN_REF["v1_backgrounds_manifest"]["path"])
        v1_by = {pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ"): s for s in v1["samples"]}
        backgrounds = {}
        for sid in R2.FIXED_IDS:
            e = v1_by.get(sid)
            if e is None:
                R2.mark_blocked("BLOCKED_PREREG", f"background {sid} missing in V1 manifest"); raise SystemExit(1)
            p = R2.ROOT / "outputs/single_da_12_aifs_background/backgrounds" / e["file"]
            actual = R2.sha_file(p)
            if actual != e["sha256"]:
                R2.mark_blocked("BLOCKED_PREREG", f"background {sid} sha mismatch"); raise SystemExit(1)
            backgrounds[sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "manifest_sha256": e["sha256"]}
        views = {"metar": {}, "aircraft": {}, "drifter": {}}
        freeze = R2.read_json(R2.FROZEN_REF["v1_freeze"]["path"]); sig = freeze["signatures"]
        mv = R2.read_json(R2.FROZEN_REF["v1_metar_manifest"]["path"])
        if mv.get("signature") != sig["metar_view"] or mv.get("schema") != "dataset_v1.metar_cycle/1":
            R2.mark_blocked("BLOCKED_PREREG", "METAR manifest signature mismatch"); raise SystemExit(1)
        mv_by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for r in mv["cycles_detail"]}
        for sid in R2.FIXED_IDS:
            r = mv_by.get(sid)
            if r is None:
                R2.mark_blocked("BLOCKED_PREREG", f"METAR view {sid} missing in manifest"); raise SystemExit(1)
            p = R2.ROOT / "outputs/dataset_v1/cycles/metar/2021" / f"{sid[:8]}T{sid[9:11]}.npz"
            actual = R2.sha_file(p)
            if r.get("sha256") and actual != r["sha256"]:
                R2.mark_blocked("BLOCKED_PREREG", f"METAR view {sid} sha mismatch"); raise SystemExit(1)
            views["metar"][sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "status": r.get("status", "ok")}
        for src in ("aircraft", "drifter"):
            man = R2.read_json(R2.ROOT / f"outputs/dataset_v1/cycles/{src}/manifest.json")
            if man.get("signature") != sig[f"{src}_view"] or man.get("schema") != "dataset_v1.cycle_view/2":
                R2.mark_blocked("BLOCKED_PREREG", f"{src} view manifest signature mismatch"); raise SystemExit(1)
            df = pd.read_csv(R2.ROOT / f"outputs/dataset_v1/cycles/{src}/funnel.csv")
            by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for _, r in df.iterrows()}
            for sid in R2.FIXED_IDS:
                r = by.get(sid)
                if r is None:
                    R2.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} missing in manifest"); raise SystemExit(1)
                p = R2.ROOT / f"outputs/dataset_v1/cycles/{src}/2021" / f"{sid[:8]}T{sid[9:11]}.npz"
                if not p.is_file():
                    R2.mark_blocked("BLOCKED_PREREG", f"{src} view file missing {p}"); raise SystemExit(1)
                actual = R2.sha_file(p)
                if r.get("sha256") and actual != r["sha256"]:
                    R2.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} sha mismatch"); raise SystemExit(1)
                views[src][sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "status": r.get("status", "ok")}
        # ---- frozen files (actual sha lock, expected checks already done)
        frozen = {}
        for kind in ("a0_42", "a0_43", "meta_42", "meta_43", "real_42", "real_43", "obs_stats_42", "obs_stats_43",
                     "static_npz", "static_manifest", "static_standardization", "state_stats", "loss_weights", "v1_freeze",
                     "v1_backgrounds_manifest", "v1_metar_manifest", "v1_metar_stations", "thresholds_e2", "aifs_contract",
                     "s43_jsonl_42", "s43_jsonl_43", "s43_json_42", "s43_json_43"):
            spec = B2.FROZEN_KINDS[kind]; p = Path(spec["path"])
            actual = R2.sha_file(p)
            expected = spec.get("sha256")
            if expected is not None and actual != expected:
                R2.mark_blocked("BLOCKED_PREREG", f"frozen {kind} sha mismatch"); raise SystemExit(1)
            if kind.startswith("obs_stats_"):
                seed = int(kind.split("_")[-1])
                if actual != R2.CANDIDATE_OBS_STATS_FILE_SHA[str(p)]:
                    R2.mark_blocked("BLOCKED_PREREG", f"obs stats file sha mismatch seed {seed}"); raise SystemExit(1)
                from offgrid_da.research_v2.r1b import data as _D
                st = _D.load_obs_stats(p, seed)
                if st["sha256"] != R2.CANDIDATES[seed]["obs_stats"]["content_sha256"]:
                    R2.mark_blocked("BLOCKED_PREREG", f"obs stats content sha mismatch seed {seed}"); raise SystemExit(1)
            frozen[kind] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size}
        # ---- own files (constants/checkpoint)
        constants = {"path": str(R2.AIFS_CONSTANTS.resolve()), "sha256": R2.sha_file(R2.AIFS_CONSTANTS), "bytes": R2.AIFS_CONSTANTS.stat().st_size}
        ckpt = {"path": str(R2.AIFS_CKPT.resolve()), "sha256": R2.sha_file(R2.AIFS_CKPT), "bytes": R2.AIFS_CKPT.stat().st_size}
        if ckpt["sha256"] != C.CKPT_SHA:
            R2.mark_blocked("BLOCKED_PREREG", "AIFS checkpoint sha mismatch"); raise SystemExit(1)
        # ---- inherited ERA5 2021 shard SHAs (read-only old ledger; stat bound)
        old_ledger_p = R2.ERA5_INHERITED_LEDGER
        old_ledger = R2.read_json(old_ledger_p)
        era5 = {}
        for path_s, e in old_ledger.items():
            if "era5_240_2021_" in path_s:
                p = Path(path_s)
                if not p.is_file():
                    R2.mark_blocked("BLOCKED_PREREG", f"2021 ERA5 shard missing {p}"); raise SystemExit(1)
                stt = p.stat()
                if int(e.get("bytes")) != stt.st_size or int(e.get("mtime_ns")) != stt.st_mtime_ns:
                    R2.mark_blocked("BLOCKED_PREREG", f"2021 ERA5 shard stat changed since inherited hash {p}"); raise SystemExit(1)
                era5[path_s] = {"sha256": e["sha256"], "bytes": stt.st_size, "mtime_ns": stt.st_mtime_ns,
                                "inherited_from": str(old_ledger_p), "inherited_from_sha256": R2.sha_file(old_ledger_p), "how": "read-only inherited R1b-fix ledger; full content SHA not recomputed at R2.0; stat-bound"}
        if len(era5) != 4:
            R2.mark_blocked("BLOCKED_PREREG", f"expected 4 inherited 2021 ERA5 shard SHAs, got {len(era5)}"); raise SystemExit(1)
        calls = len(g.calls)
    if calls:
        R2.mark_blocked("BLOCKED_PREREG", f"numeric decoder called during prereg: {calls}"); raise SystemExit(1)
    lock = {"schema": "research_v2_r2.input_lock/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "generated": R2.timestamp(), "git_head": R2.git_head(),
            "plan_content_sha256": R2.PLAN_CONTENT_SHA256, "candidate_manifest_sha256": R2.CANDIDATE_MANIFEST_SHA256,
            "frames": frames, "backgrounds": backgrounds, "views": views, "constants": constants, "aifs_checkpoint": ckpt,
            "era5": era5, "frozen": frozen,
            "provenance_note": "2021 AIFS input meta has no per-frame SHA; the 60 unique frame shards were SHA256-locked here by streaming file bytes (no array decode) and are verified against this lock in the AIFS worker; D(B) is checked against archived xb under E-v2 instead of claiming bitwise historical input reproduction. V1 background/view SHAs match their published manifests/freeze."}
    lock_path = out / "input_lock.json"; R2.atomic_json(lock_path, lock)
    # ---- 48-row fixed calendar table
    rows = []
    for c in R2.CYCLES:
        sid = c["sample_id"]
        t_shard = str((R2.ERA5_DIR / f"era5_240_{c['valid_utc'][:4]}_{c['hour']}h.nc"))
        t6_hour = (c["hour"] + 6) % 24; t6_date = pd.Timestamp(c["valid_utc"].replace("Z", "")) + pd.Timedelta(hours=6)
        t6_shard = str(R2.ERA5_DIR / f"era5_240_{t6_date.year}_{t6_date.hour}h.nc")
        rows.append({
            **{k: c[k] for k in ("sample_id", "valid_utc", "init_utc", "t_minus_12", "t_minus_6", "valid_t_plus_6_utc", "target_stamp_t", "target_stamp_t6", "month", "hour", "phase_index", "season", "cluster", "cluster_date", "role", "year")},
            "frame_dependency_path": frames[c["t_minus_12"]]["path"], "frame_dependency_sha256": frames[c["t_minus_12"]]["sha256"],
            "frame_path": frames[c["t_minus_6"]]["path"], "frame_sha256": frames[c["t_minus_6"]]["sha256"],
            "background_path": backgrounds[sid]["path"], "background_sha256": backgrounds[sid]["sha256"],
            "metar_view_path": views["metar"][sid]["path"], "metar_view_sha256": views["metar"][sid]["sha256"],
            "aircraft_view_path": views["aircraft"][sid]["path"], "aircraft_view_sha256": views["aircraft"][sid]["sha256"], "aircraft_status": views["aircraft"][sid]["status"],
            "drifter_view_path": views["drifter"][sid]["path"], "drifter_view_sha256": views["drifter"][sid]["sha256"], "drifter_status": views["drifter"][sid]["status"],
            "era5_t_path": t_shard, "era5_t_sha256": era5[t_shard]["sha256"], "era5_t6_path": t6_shard, "era5_t6_sha256": era5[t6_shard]["sha256"],
            "candidates": {"42": {k: R2.CANDIDATES[42][k]["sha256"] for k in ("A0", "META", "REAL")}, "43": {k: R2.CANDIDATES[43][k]["sha256"] for k in ("A0", "META", "REAL")}},
        })
    pd.DataFrame(rows).to_csv(out / "table48.csv", index=False)
    R2.atomic_json(out / "candidates.json", {"candidate_manifest": R2.CANDIDATE_MANIFEST, "candidate_manifest_sha256": R2.CANDIDATE_MANIFEST_SHA256,
                                             "commit": R2.CANDIDATE_COMMIT, "decision_sha256": R2.DECISION_SHA256, "candidates": {str(s): {k: {kk: (str(vv) if isinstance(vv, Path) else vv) for kk, vv in v.items()} for k, v in R2.CANDIDATES[s].items()} for s in R2.SEEDS},
                                             "frozen_refs": fref})
    R2.atomic_json(out / "aifs_lock.json", {"contract": str(R2.AIFS_CONTRACT), "contract_sha256": frozen["aifs_contract"]["sha256"],
                                            "checkpoint": ckpt, "constants": constants, "weight_matrices": wm, "env": env,
                                            "data_source": "AIFS-single-1.1 official checkpoint (sha 6acedcd2…), N320 native, bf16 autocast, chunks=32, frozen 1.5° V1 backgrounds"})
    protocol = {
        "schema": "research_v2_r2.protocol/1", "experiment_id": R2.EXP_ID, "stage": "R2_PREREGISTERED", "registered_at": R2.timestamp(), "run_id": R2.RUN_ID,
        "run_root": root, "git_head": R2.git_head(), "code_sha256": R2.code_sha256(),
        "plan": plan, "candidate_manifest": {"path": R2.CANDIDATE_MANIFEST, "sha256": R2.CANDIDATE_MANIFEST_SHA256, "commit": R2.CANDIDATE_COMMIT, "decision_sha256": R2.DECISION_SHA256},
        "cohort": {"ids": list(R2.FIXED_IDS), "n": 48, "dates": [f"2021-{m:02d}-05" for m in range(1, 13)], "phases": [0, 6, 12, 18], "date_clusters": 12,
                   "rule": "2021 monthly day-5 four phases; 12 date clusters × 4 phases; each sample input t−12h/t−6h, native background valid t, target ERA5(t+6h); all times in 2021"},
        "diagnostic_subset": list(R2.DIAG_IDS), "arms": {"order": list(R2.ARMS), "info": R2.ARM_INFO,
                                                         "writeback": "state_cur_arm = B(t) + U(x_arm − xb), U explicit periodic longitude 1.5°→0.25°→N320; state_prev = ARCO(t−6) native; BG = B(t) unmodified",
                                                         "candidates": {str(s): {k: {"sha256": R2.CANDIDATES[s][k]["sha256"], "path": str(R2.CANDIDATES[s][k]["path"])} for k in ("A0", "META", "REAL")} for s in R2.SEEDS},
                                                         "obs_stats": {str(s): {"content_sha256": R2.CANDIDATES[s]["obs_stats"]["content_sha256"], "path": str(R2.CANDIDATES[s]["obs_stats"]["path"]), "file_sha256": frozen[f"obs_stats_{s}"]["sha256"]} for s in R2.SEEDS}},
        "access_policy": {"purposes": {k: {"kinds": list(v["kinds"]), "frozen": list(v["frozen"]), "roles": list(v["roles"]), "years": sorted(v["years"])} for k, v in B2.PURPOSES.items()},
                          "sealed_years_refused_before_io": sorted(B2.SEALED_YEARS), "first_unauthorised_year": B2.FIRST_UNAUTHORISED_YEAR,
                          "target_isolation": "ERA5(t)/ERA5(t+6) only in r2_eval_target (scoring process); DA/AIFS purposes carry no ERA5 kind; no heldout names in context tokens; 2022/2023 numerics refused from id alone"},
        "aifs": {"checkpoint": ckpt, "contract_sha256": frozen["aifs_contract"]["sha256"], "constants": constants, "weight_matrices": wm,
                 "contract": R2.read_json(R2.AIFS_CONTRACT), "runtime_env": env},
        "frozen_references": fref, "thresholds_e2": {"path": str(R2.FROZEN_REF["thresholds_e2"]["path"]), "file_sha256": R2.FROZEN_REF["thresholds_e2"]["sha256"],
                                                      "content_sha256": R2.FROZEN_REF["thresholds_e2"]["content_sha256"]},
        "resource_budget": {"gpu_seconds_total_new": R2.BUDGET_GPU_SECONDS, "gpu_hours_total_new": 4.0, "gpu_indices_allowed": list(R2.DEVICE_INDICES),
                            "max_independent_gpu_queues": 2, "cpu_workers_per_task": R2.CPU_WORKERS, "memory_high_GiB": R2.MEMORY_HIGH_GIB,
                            "hdd_new_peak_GiB": R2.HDD_PEAK_GIB, "nvme_new_GiB": 0, "external_download": 0,
                            "accounting": "new independent R2 ledger; every GPU process wall is ledgered (diagnostic + formal + failures + controls); stop if >14,400 s"},
        "evaluation": {"primary_metric": "T2M +6h", "primary_comparisons": list(R2.PRIMARY_PAIRS), "screen_min_pct": R2.SCREEN_MIN_PCT,
                       "seven": list(RS_SEVEN()), "bootstrap": {**R2.BOOT, "rule": "per season (DJF/MAM/JJA/SON) sample 3 of its 3 date clusters with replacement; keep all 4 phases; pool each seed's float64 SSE then sqrt; joint gain = equal-weight mean of the two seed gains"},
                       "noise": "η = max_{r,s∈{1,2}}|G(ref^r,new^s)−G(1,1)|; BG zero-writeback/new-process restart perturbation vs BG repeat1; η* = max of both",
                       "protections": "vs same-seed NC at +6h: surface T2M/U10/V10/MSLP >0.5%; ocean 06/18Z U/V10 >1%; any of seven metrics or 10 groups >1%; >=3 adjacent pressure levels >1%; w1000 anomaly; unexplained native distortion",
                       "verdicts": ["R2_PILOT_POSITIVE", "R2_PILOT_NEGATIVE", "R2_PILOT_INCONCLUSIVE", "R2_BLOCKED"]},
        "deliverable_paths": {"protocol": str(out / "protocol.json"), "input_lock": str(lock_path), "table48": str(out / "table48.csv"),
                              "preregistration": str(out / "preregistration.json")}, "activation_calls": calls,
    }
    R2.atomic_json(out / "protocol.json", protocol)
    prereg = {"schema": "research_v2_r2.preregistration/1", "experiment_id": R2.EXP_ID, "run_id": R2.RUN_ID, "registered_at": R2.timestamp(),
              "plan": plan, "candidate": {"ok": cand["ok"], "manifest_sha256": cand["content_sha256"]},
              "input_lock_sha256": R2.sha_file(lock_path), "table48_sha256": R2.sha_file(out / "table48.csv"),
              "protocol_sha256": R2.sha_file(out / "protocol.json"), "frozen_refs_all_ok": fref["all_ok"],
              "numeric_decoder_calls": calls, "numeric_decodes": 0, "era5_opened": 0, "observation_values_decoded": 0,
              "er5_sha_provenance": "4 2021 ERA5 shards inherited read-only from R1b-fix ledger, stat-bound; not opened at R2.0",
              "n_frames_hashed": len(frames), "n_backgrounds_hashed": len(backgrounds), "n_views_hashed": sum(len(v) for v in views.values()),
              "rule": "committed before any forecast numeric / target open; 48 IDs and arm bindings fixed here", "wall_seconds": round(time.time() - t0, 1)}
    R2.atomic_json(out / "preregistration.json", prereg)
    R2.set_state("R2_PREREGISTERED", preregistration_sha256=R2.sha_file(out / "preregistration.json"), input_lock_sha256=R2.sha_file(lock_path),
                 protocol_sha256=prereg["protocol_sha256"], run_id=R2.RUN_ID)
    R2.ledger_add("note", stage="R2.0-prereg", ok=True, input_lock_sha256=prereg["input_lock_sha256"], protocol_sha256=prereg["protocol_sha256"],
                  n_frames=len(frames), n_backgrounds=len(backgrounds), n_views=sum(len(v) for v in views.values()), numeric_decodes=0, wall_s=prereg["wall_seconds"])
    print("PREREG_DONE", json.dumps({"run_id": R2.RUN_ID, "input_lock_sha256": prereg["input_lock_sha256"], "protocol_sha256": prereg["protocol_sha256"],
                                     "frames": len(frames), "wall_s": prereg["wall_seconds"], "weight_matrices": wm}), flush=True)
    return 0


def RS_SEVEN():
    return ("Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850")


if __name__ == "__main__":
    sys.exit(main())
