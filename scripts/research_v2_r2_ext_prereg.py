#!/usr/bin/env python3
"""Research V2 · R2-ext E0 — lock inputs / 0–72 h targets / anchor refs and pre-register the frozen-model 48-cycle native
AIFS 0–72 h decay probe (plan docs/RESEARCH_V2_R2_EXT_72H_DECAY_PLAN.md).

Streams SHA256 over the authorised original files (60 frames, 48 backgrounds, 144 views, constants, AIFS checkpoint,
frozen candidates/statistics/S43 refs, R2 reference records); metadata-verifies the 4 inherited 2021 ERA5 shards and
their target coordinate coverage only AFTER writing the protocol / lock (no target values decoded).  Sets R2EXT_PREREGISTERED.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_ext import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

NUMERIC = (".npz", ".nc", ".npy", ".zst", ".parquet", ".bufr_d.nr")


class _Guard:
    def __init__(self): self.calls = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC DECODER OPENED during prereg hashing: {path}")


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
        out = subprocess.check_output([str(RX.AIFS_VENV_PY), "-c", code], cwd=str(ROOT), text=True, stderr=subprocess.PIPE, timeout=300)
        return json.loads(out)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def _build_r2_anchor_refs() -> dict:
    """Read-only metadata/hash index of old R2 records, archived lead0 fields, native lead0/+6 fields and S43 refs."""
    old = RX.R2_RUN_DIR
    if not old.is_dir():
        raise SystemExit(f"old R2 run root missing: {old}")
    for p, expected, label in ((RX.R2_SCORE_RECORDS, RX.R2_SCORE_RECORDS_SHA256, "records"), (RX.R2_SCORE_SUMMARY, RX.R2_SCORE_SUMMARY_SHA256, "summary"),
                               (RX.R2_RUN_MANIFEST, RX.R2_RUN_MANIFEST_SHA256, "run_manifest"), (RX.R2_DECISION, RX.R2_DECISION_SHA256, "decision")):
        if not p.is_file() or RX.sha_file(p) != expected:
            raise SystemExit(f"old R2 {label} missing or SHA mismatch: {p}")
    s43 = {}
    for seed in RX.SEEDS:
        for kind in ("jsonl", "json"):
            p = RX.S43_RECORDS[seed][kind]
            if not p.is_file():
                raise SystemExit(f"S43 reference missing: {p}")
            s43[f"{kind}_{seed}"] = {"path": str(p.resolve()), "sha256": RX.sha_file(p), "bytes": p.stat().st_size}
    archived = {}; cycle_records = {}
    for sid in RX.FIXED_IDS:
        archived[sid] = {}
        for s in RX.SEEDS:
            mp = old / f"formal/da/s{s}/meta_{sid}_s{s}.json"
            if not mp.is_file():
                raise SystemExit(f"old R2 DA meta missing: {mp}")
            meta = RX.read_json(mp)
            af = meta["archived_lead0_file"]; fp = Path(af["path"])
            if not fp.is_file():
                raise SystemExit(f"old R2 archived lead0 missing: {fp}")
            archived[sid][str(s)] = {"path": str(fp.resolve()), "sha256": af["sha256"], "meta_path": str(mp.resolve()), "meta_sha256": RX.sha_file(mp)}
        cp = old / f"formal/aifs/cycle_{sid}/cycle_record_{sid}.json"
        if not cp.is_file():
            raise SystemExit(f"old R2 cycle record missing: {cp}")
        crec = RX.read_json(cp); fields = {}
        for arm in RX.ARMS:
            a = crec["arms"][arm]
            l0 = Path(old / f"formal/aifs/cycle_{sid}" / a["lead0_native"]["file"])
            l6 = Path(old / f"formal/aifs/cycle_{sid}" / a["lead6"]["r1"]["file"])
            if not l0.is_file() or not l6.is_file():
                raise SystemExit(f"old R2 anchor field missing: {l0} / {l6}")
            fields[arm] = {"lead0_native": {"path": str(l0.resolve()), "sha256": a["lead0_native"]["sha256"]},
                           "lead6_r1": {"path": str(l6.resolve()), "sha256": a["lead6"]["r1"]["sha256"]}}
        cycle_records[sid] = {"path": str(cp.resolve()), "sha256": RX.sha_file(cp), "fields": fields}
    return {"schema": "research_v2_r2_ext.r2_anchor_refs/1", "old_run_id": RX.R2_RUN_ID, "old_run_dir": str(old.resolve()),
            "score_records": {"path": str(RX.R2_SCORE_RECORDS.resolve()), "sha256": RX.R2_SCORE_RECORDS_SHA256},
            "score_summary": {"path": str(RX.R2_SCORE_SUMMARY.resolve()), "sha256": RX.R2_SCORE_SUMMARY_SHA256},
            "run_manifest": {"path": str(RX.R2_RUN_MANIFEST.resolve()), "sha256": RX.R2_RUN_MANIFEST_SHA256},
            "decision": {"path": str(RX.R2_DECISION.resolve()), "sha256": RX.R2_DECISION_SHA256},
            "s43": s43, "archived_lead0": archived, "cycle_records": cycle_records,
            "anchor_contract": {"archived_lead0": "new archived lead0 arrays bitwise equal old R2 archived arrays and SSE/WS10 bitwise equal old R2/S43 records",
                                "native_lead0_and_plus6": "new vs old R2 fields: E-v2 main exceedances <= 8 per arm-cycle AND deterministic Cauchy SSE bound from observed field difference per channel/WS10; same cycle/channel/representation",
                                "cauchy_abs_rel_tol": RX.ANCHOR_CAUCHY_ABS_REL, "max_main": RX.ANCHOR_E2_MAIN_MAX,
                                "tolerance_basis": "E2 absolute per-channel thresholds plus the exact Cauchy bound |ΔSSE| <= 2 sqrt(SSE_old ||δfield||_w²) + ||δfield||_w² with δfield measured on the same cycle/arm/channel (avoids near-zero q_100 baseline amplification)"}}


def _data_flow_trace() -> dict:
    return {
        "schema": "research_v2_r2_ext.data_flow_trace/1",
        "note": "quantity | unit/domain | shape/dim order | identity namespace | mask/denominator; role boundary enforced by R2ExtBinding",
        "boundaries": [
            {"quantity": "ARCO input frames t−12/t−6", "unit": "native model normalisation", "shape": "90×721×1440→[2,N320] per variable", "identity": "frame stamp/sha locked in input_lock; 2021 only", "mask_den": "none; t−6 current, t−12 previous", "role": "r2ext_forecast_context only"},
            {"quantity": "V1 archived xb(t)", "unit": "physical (82 channels native units)", "shape": "82×121×240 float32", "identity": "1.5° grid lat 90→−90 lon 0..358.5; V1 sha", "mask_den": "none", "role": "DA context and eval background"},
            {"quantity": "B(t) native AIFS current frame", "unit": "native model normalisation", "shape": "[90 vars + 4 constants]×[2,542080] (2 frames)", "identity": "same frozen AIFS checkpoint; valid UTC t", "mask_den": "D(B) vs archived xb via E-v2 strict identity + main thresholds", "role": "forecast process"},
            {"quantity": "DA analysis x_arm, delta=x_arm−xb", "unit": "physical 1.5°", "shape": "82×121×240 float32", "identity": "frozen A0/META/REAL seeds 42/43; delta manifest SHA", "mask_den": "no target read; DA context only", "role": "r2ext_da_context only"},
            {"quantity": "native state_cur_arm = B(t)+U(x_arm−xb)", "unit": "native model state", "shape": "90×2×542080 + 4 constants", "identity": "only 82 projection channels in current frame; U explicit periodic longitude 1.5→0.25→N320", "mask_den": "frame0/constants/8 non-project inputs bitwise unchanged; zero path bitwise identity; post 2-ULP", "role": "forecast process"},
            {"quantity": "native trajectory yields", "unit": "native model output 90 vars, 6 h step", "shape": "each yield 90 vars (542080,) → D→82×121×240 float32", "identity": "valid UTC = t+6…t+72 verified per yield; all from one runner.run(72h) call", "mask_den": "finite/shape/domain checked; seam/pole check; q negatives recorded not clipped, gross fail", "role": "forecast process; future targets never read"},
            {"quantity": "ERA5 target(t+lead)", "unit": "physical ERA5 1.5°", "shape": "82×121×240 float32", "identity": "target UTC exact t+lead in 2021 shard coordinate; shard SHA stat-bound", "mask_den": "full grid D=48×240×Σcosφ; strata masks land/ocean/high/low", "role": "r2ext_eval_target only (scoring process)"},
            {"quantity": "frozen evaluation target tensor", "unit": "decade-normalised float32→torch float32 denorm", "shape": "1×82×121×240", "identity": "same S43/R2 evaluation representation; roundtrip max recorded", "mask_den": "float64 coslat SSE per channel", "role": "scoring"},
            {"quantity": "SSE/WS10/strata/mechanism", "unit": "native physical units squared (WS10 m/s speed modulus; WV850 vector sum no 0.5)", "shape": "82 channels; J scalar; mechanism per component/region", "identity": "common public den=48×DEN_UNIT=880012.907264; strata den recorded; lead/cycle/arm/seed keys", "mask_den": "pooled float64 SSE then sqrt; replicate/zero/restart noise diagnostic only 4 diag cycles", "role": "scoring + CPU analysis"},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    RX.require_run_id(); t0 = time.time()
    out = Path(a.out) if a.out else (RX.RUN_DIR / "prereg"); out.mkdir(parents=True, exist_ok=True)
    root = RX.ensure_run_root()
    # E0 device / task precheck
    snap = RX.gpu_snapshot()
    gpu23 = {g["index"]: {k: g.get(k) for k in ("memory_used_MiB", "utilization_pct", "uuid")} for g in snap if g.get("index") in RX.DEVICE_INDICES}
    idle = all(v.get("memory_used_MiB", 99999) < 1024 and v.get("utilization_pct", 999) < 10 for v in gpu23.values()) and len(gpu23) == 2
    RX.atomic_json(out / "device_precheck.json", {"at": RX.timestamp(), "gpus": gpu23, "idle_2_3": idle, "tmux_note": "checked before prereg: no R2-ext tmux session"})
    plan = RX.plan_checks(); cand = RX.candidate_manifest_check(); fref = RX.frozen_ref_checks(include_hashes=True)
    if not plan["ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"plan checks failed: {plan}"); raise SystemExit(1)
    if not cand["ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"candidate manifest/anchors failed: {cand}"); raise SystemExit(1)
    if not fref["all_ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"frozen reference checks failed: {[k for k,v in fref.items() if k!='all_ok' and not v['ok']]}"); raise SystemExit(1)
    if not idle:
        RX.mark_blocked("BLOCKED_PREREG", f"GPU 2/3 not both idle: {gpu23}"); raise SystemExit(1)
    env = RX.env_snapshot(); wm = _aifs_weight_matrix_shas()
    r2_lock = RX.read_json(RX.R2_PREREG_LOCK) if hasattr(RX, "R2_PREREG_LOCK") else RX.read_json(RX.R2_RUN_DIR / "prereg/input_lock.json")
    refs = _build_r2_anchor_refs()
    with no_decode_guard() as g:
        # frames (verify actual streamed SHA against the inherited R2 lock)
        frames = {}; tframe = time.time()
        frame_stamps = sorted({r[off] for r in RX.CYCLES for off in ("t_minus_12", "t_minus_6")})
        for i, st in enumerate(frame_stamps):
            p = RX.AIFS_INPUTS_2021 / f"{st}.npy.zst"
            exp = (r2_lock.get("frames") or {}).get(st, {}).get("sha256")
            if not p.is_file() or not exp:
                RX.mark_blocked("BLOCKED_PREREG", f"missing frame / R2 lock SHA {p}"); raise SystemExit(1)
            actual = _hash_paced(p)
            if actual != exp:
                RX.mark_blocked("BLOCKED_PREREG", f"frame {st} SHA differs from R2 lock"); raise SystemExit(1)
            frames[st] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size}
            if (i + 1) % 10 == 0:
                print(f"frames hashed {i+1}/{len(frame_stamps)} t={time.time()-tframe:.0f}s", flush=True)
        v1 = RX.read_json(RX.FROZEN_REF["v1_backgrounds_manifest"]["path"])
        v1_by = {pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ"): s for s in v1["samples"]}
        backgrounds = {}
        for sid in RX.FIXED_IDS:
            e = v1_by.get(sid); p = ROOT / "outputs/single_da_12_aifs_background/backgrounds" / e["file"] if e else None
            if e is None or not p.is_file():
                RX.mark_blocked("BLOCKED_PREREG", f"background {sid} missing in V1 manifest"); raise SystemExit(1)
            actual = RX.sha_file(p)
            if actual != e["sha256"]:
                RX.mark_blocked("BLOCKED_PREREG", f"background {sid} sha mismatch"); raise SystemExit(1)
            backgrounds[sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "manifest_sha256": e["sha256"]}
        views = {"metar": {}, "aircraft": {}, "drifter": {}}
        freeze = RX.read_json(RX.FROZEN_REF["v1_freeze"]["path"]); sig = freeze["signatures"]
        mv = RX.read_json(RX.FROZEN_REF["v1_metar_manifest"]["path"])
        if mv.get("signature") != sig["metar_view"] or mv.get("schema") != "dataset_v1.metar_cycle/1":
            RX.mark_blocked("BLOCKED_PREREG", "METAR manifest signature mismatch"); raise SystemExit(1)
        mv_by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for r in mv["cycles_detail"]}
        for sid in RX.FIXED_IDS:
            r = mv_by.get(sid)
            if r is None:
                RX.mark_blocked("BLOCKED_PREREG", f"METAR view {sid} missing"); raise SystemExit(1)
            p = ROOT / "outputs/dataset_v1/cycles/metar/2021" / f"{sid[:8]}T{sid[9:11]}.npz"
            actual = RX.sha_file(p)
            if r.get("sha256") and actual != r["sha256"]:
                RX.mark_blocked("BLOCKED_PREREG", f"METAR view {sid} sha mismatch"); raise SystemExit(1)
            views["metar"][sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "status": r.get("status", "ok")}
        for src in ("aircraft", "drifter"):
            man = RX.read_json(ROOT / f"outputs/dataset_v1/cycles/{src}/manifest.json")
            if man.get("signature") != sig[f"{src}_view"] or man.get("schema") != "dataset_v1.cycle_view/2":
                RX.mark_blocked("BLOCKED_PREREG", f"{src} view manifest signature mismatch"); raise SystemExit(1)
            df = pd.read_csv(ROOT / f"outputs/dataset_v1/cycles/{src}/funnel.csv")
            by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%HZ"): r for _, r in df.iterrows()}
            for sid in RX.FIXED_IDS:
                r = by.get(sid)
                if r is None:
                    RX.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} missing"); raise SystemExit(1)
                p = ROOT / f"outputs/dataset_v1/cycles/{src}/2021" / f"{sid[:8]}T{sid[9:11]}.npz"
                actual = RX.sha_file(p)
                if r.get("sha256") and actual != r["sha256"]:
                    RX.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} sha mismatch"); raise SystemExit(1)
                views[src][sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "status": r.get("status", "ok")}
        # frozen files (actual hash + expected checks where fixed)
        frozen = {}
        for kind in ("a0_42", "a0_43", "meta_42", "meta_43", "real_42", "real_43", "obs_stats_42", "obs_stats_43",
                     "static_npz", "static_manifest", "static_standardization", "state_stats", "loss_weights", "v1_freeze",
                     "v1_backgrounds_manifest", "v1_metar_manifest", "v1_metar_stations", "thresholds_e2", "aifs_contract",
                     "s43_jsonl_42", "s43_jsonl_43", "s43_json_42", "s43_json_43",
                     "r2_score_records", "r2_score_summary", "r2_run_manifest"):
            spec = BX.FROZEN_KINDS[kind]; p = Path(spec["path"])
            if not p.is_file():
                RX.mark_blocked("BLOCKED_PREREG", f"frozen file missing {kind}: {p}"); raise SystemExit(1)
            actual = RX.sha_file(p); expected = spec.get("sha256")
            if expected is not None and actual != expected:
                RX.mark_blocked("BLOCKED_PREREG", f"frozen {kind} sha mismatch"); raise SystemExit(1)
            if kind.startswith("obs_stats_"):
                seed = int(kind.split("_")[-1])
                if actual != RX.CANDIDATE_OBS_STATS_FILE_SHA[str(p)]:
                    RX.mark_blocked("BLOCKED_PREREG", f"obs stats file sha mismatch seed {seed}"); raise SystemExit(1)
                from offgrid_da.research_v2.r1b import data as _D
                st = _D.load_obs_stats(p, seed)
                if st["sha256"] != RX.CANDIDATES[seed]["obs_stats"]["content_sha256"]:
                    RX.mark_blocked("BLOCKED_PREREG", f"obs stats content sha mismatch seed {seed}"); raise SystemExit(1)
            frozen[kind] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size}
        constants = {"path": str(RX.AIFS_CONSTANTS.resolve()), "sha256": RX.sha_file(RX.AIFS_CONSTANTS), "bytes": RX.AIFS_CONSTANTS.stat().st_size}
        ckpt = {"path": str(RX.AIFS_CKPT.resolve()), "sha256": RX.sha_file(RX.AIFS_CKPT), "bytes": RX.AIFS_CKPT.stat().st_size}
        if ckpt["sha256"] != C.CKPT_SHA:
            RX.mark_blocked("BLOCKED_PREREG", "AIFS checkpoint sha mismatch"); raise SystemExit(1)
        # inherited 2021 ERA5 4 shards (stat-bound, no full hash at prereg)
        old_ledger_p = RX.ERA5_INHERITED_LEDGER
        old_ledger = RX.read_json(old_ledger_p)
        era5 = {}
        for path_s, e in old_ledger.items():
            if "era5_240_2021_" in path_s:
                p = Path(path_s)
                if not p.is_file():
                    RX.mark_blocked("BLOCKED_PREREG", f"2021 ERA5 shard missing {p}"); raise SystemExit(1)
                stt = p.stat()
                if int(e.get("bytes")) != stt.st_size or int(e.get("mtime_ns")) != stt.st_mtime_ns:
                    RX.mark_blocked("BLOCKED_PREREG", f"2021 ERA5 shard stat changed since inherited hash {p}"); raise SystemExit(1)
                era5[path_s] = {"sha256": e["sha256"], "bytes": stt.st_size, "mtime_ns": stt.st_mtime_ns,
                                "inherited_from": str(old_ledger_p), "inherited_from_sha256": RX.sha_file(old_ledger_p), "how": "read-only inherited R1b-fix ledger; full content SHA not recomputed; stat-bound"}
        if len(era5) != 4:
            RX.mark_blocked("BLOCKED_PREREG", f"expected 4 inherited 2021 ERA5 shard SHAs, got {len(era5)}"); raise SystemExit(1)
        calls = len(g.calls)
    if calls:
        RX.mark_blocked("BLOCKED_PREREG", f"numeric decoder called during prereg hashing: {calls}"); raise SystemExit(1)
    # targets table (624 rows = 48 cycles × 13 target times l=0,6,...,72)
    trows = []
    for c in RX.CYCLES:
        sid = c["sample_id"]
        for lead in RX.LEADS_TARGET:
            tm = RX.lead_target_meta(sid, lead)
            shard_p = str(RX.ERA5_DIR / tm["era5_shard"])
            if shard_p not in era5:
                RX.mark_blocked("BLOCKED_PREREG", f"target shard missing from inherited lock: {shard_p}"); raise SystemExit(1)
            trows.append({"sample_id": sid, "init_utc": c["valid_utc"], "lead_h": lead, "target_utc": tm["target_utc"], "target_stamp": tm["target_stamp"],
                          "era5_hour": tm["era5_hour"], "shard_path": shard_p, "shard_sha256": era5[shard_p]["sha256"], "role": "validation", "year": 2021,
                          "is_main_forecast_lead": bool(lead in RX.LEADS_FORECAST)})
    targets_p = out / "targets_624.csv"; pd.DataFrame(trows).to_csv(targets_p, index=False)
    refs_p = out / "r2_anchor_refs.json"; RX.atomic_json(refs_p, refs)
    trace = _data_flow_trace(); trace_p = out / "data_flow_trace.json"; RX.atomic_json(trace_p, trace)
    (out / "DATA_FLOW_TRACE.md").write_text(
        "# R2-ext data flow trace (E0 lock)\n\n- quantity | unit/domain | shape + dim order | identity namespace | mask/denominator\n\n"
        + "\n".join(f"- **{b['quantity']}** | {b['unit']} | {b['shape']} | {b['identity']} | {b['mask_den']} | role: {b['role']}" for b in trace["boundaries"]) + "\n")
    # input lock written before any target metadata open
    lock = {"schema": "research_v2_r2_ext.input_lock/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "generated": RX.timestamp(), "git_head": RX.git_head(),
            "plan_content_sha256": RX.PLAN_CONTENT_SHA256, "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
            "frames": frames, "backgrounds": backgrounds, "views": views, "constants": constants, "aifs_checkpoint": ckpt, "era5": era5,
            "frozen": frozen,
            "targets_file": {"path": str(targets_p), "sha256": RX.sha_file(targets_p), "n_rows": len(trows)},
            "r2_anchor_refs": {"path": str(refs_p), "sha256": RX.sha_file(refs_p)},
            "data_flow_trace": {"path": str(trace_p), "sha256": RX.sha_file(trace_p)},
            "provenance_note": "60 2021 AIFS input frame shards streamed-SHA verified against R2 lock; 48 V1 backgrounds / 144 V1.0.1 context views / candidates / checkpoint / static / statistics locked; 4 2021 ERA5 shards stat-bound inherited from R1b-fix ledger; all 624 target times (l=0..72 step6) map to shards and are coordinate-checked after protocol lock; 2022/2023 refused by id before IO."}
    lock_path = out / "input_lock.json"; RX.atomic_json(lock_path, lock)
    # 48-cycle table
    rows = []
    for c in RX.CYCLES:
        sid = c["sample_id"]
        rows.append({**{k: c[k] for k in ("sample_id", "valid_utc", "init_utc", "t_minus_12", "t_minus_6", "valid_t_plus_6_utc", "month", "hour", "phase_index", "season", "cluster", "cluster_date", "role", "year")},
                     "frame_dependency_path": frames[c["t_minus_12"]]["path"], "frame_dependency_sha256": frames[c["t_minus_12"]]["sha256"],
                     "frame_path": frames[c["t_minus_6"]]["path"], "frame_sha256": frames[c["t_minus_6"]]["sha256"],
                     "background_path": backgrounds[sid]["path"], "background_sha256": backgrounds[sid]["sha256"],
                     "metar_view_path": views["metar"][sid]["path"], "metar_view_sha256": views["metar"][sid]["sha256"],
                     "aircraft_view_path": views["aircraft"][sid]["path"], "aircraft_view_sha256": views["aircraft"][sid]["sha256"],
                     "drifter_view_path": views["drifter"][sid]["path"], "drifter_view_sha256": views["drifter"][sid]["sha256"],
                     "target_latest_utc": RX.lead_valid_utc(sid, 72).strftime("%Y-%m-%dT%H:%M:%SZ")})
    table48_p = out / "table48.csv"; pd.DataFrame(rows).to_csv(table48_p, index=False)
    RX.atomic_json(out / "candidates.json", {"candidate_manifest": RX.CANDIDATE_MANIFEST, "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
                                             "commit": RX.CANDIDATE_COMMIT, "decision_sha256": RX.DECISION_SHA256,
                                             "candidates": {str(s): {k: {kk: (str(vv) if isinstance(vv, Path) else vv) for kk, vv in v.items()} for k, v in RX.CANDIDATES[s].items()} for s in RX.SEEDS},
                                             "frozen_refs": fref})
    RX.atomic_json(out / "aifs_lock.json", {"contract": str(RX.AIFS_CONTRACT), "contract_sha256": frozen["aifs_contract"]["sha256"], "checkpoint": ckpt,
                                            "constants": constants, "weight_matrices": wm, "env": env,
                                            "runtime": "frozen AIFS-single-1.1 ckpt sha 6acedcd2…, N320 native, BF16 autocast, ANEMOI_INFERENCE_NUM_CHUNKS=32, SimpleRunner one-call lead_time=72h yields 12 native steps (verified exact dates in E1)"})
    rs7 = ("Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850")
    protocol = {
        "schema": "research_v2_r2_ext.protocol/1", "experiment_id": RX.EXP_ID, "stage": "R2EXT_PREREGISTERED", "registered_at": RX.timestamp(), "run_id": RX.RUN_ID,
        "run_root": root, "git_head": RX.git_head(), "code_sha256": RX.code_sha256(),
        "plan": plan, "candidate_manifest": {"path": RX.CANDIDATE_MANIFEST, "sha256": RX.CANDIDATE_MANIFEST_SHA256, "commit": RX.CANDIDATE_COMMIT, "decision_sha256": RX.DECISION_SHA256},
        "cohort": {"ids": list(RX.FIXED_IDS), "n": 48, "budget_gpu_seconds": RX.BUDGET_GPU_SECONDS, "budget_gpu_hours": 6.0,
                   "rule": "fixed 48 R2 2021 cycles (monthly day-5 00/06/12/18Z; 12 date clusters ×4 phases); all times in 2021; latest target t+72h = 2021-12-08T18:00:00Z"},
        "leads_h": {"targets": list(RX.LEADS_TARGET), "main_forecast": list(RX.LEADS_FORECAST), "n_forecast": RX.N_FORECAST_LEADS,
                    "n_main_rows_expected": 48 * 7 * RX.N_FORECAST_LEADS, "lead0_representations": ["0_archived", "0_native"]},
        "diagnostic_subset": list(RX.DIAG_IDS), "arms": {"order": list(RX.ARMS), "info": RX.ARM_INFO,
                                                         "writeback": "state_cur_arm = B(t) + U(x_arm − xb), U explicit periodic longitude 1.5°→0.25°→N320; state_prev = ARCO(t−6) native; BG = B(t) unmodified",
                                                         "candidates": {str(s): {k: {"sha256": RX.CANDIDATES[s][k]["sha256"], "path": str(RX.CANDIDATES[s][k]["path"])} for k in ("A0", "META", "REAL")} for s in RX.SEEDS},
                                                         "obs_stats": {str(s): {"content_sha256": RX.CANDIDATES[s]["obs_stats"]["content_sha256"], "path": str(RX.CANDIDATES[s]["obs_stats"]["path"]), "file_sha256": frozen[f"obs_stats_{s}"]["sha256"]} for s in RX.SEEDS}},
        "access_policy": {"purposes": {k: {"kinds": list(v["kinds"]), "frozen": list(v["frozen"]), "roles": list(v["roles"]), "years": sorted(v["years"])} for k, v in BX.PURPOSES.items()},
                          "sealed_years_refused_before_io": sorted(BX.SEALED_YEARS), "first_unauthorised_year": BX.FIRST_UNAUTHORISED_YEAR,
                          "target_isolation": "ERA5 targets only under r2ext_eval_target (scoring process); DA/AIFS purposes carry no ERA5 kind; targets never in prediction manifests; 2022/2023/2024+ and non-48 / wrong lead refused before path or IO"},
        "aifs": {"checkpoint": ckpt, "contract_sha256": frozen["aifs_contract"]["sha256"], "constants": constants, "weight_matrices": wm,
                 "contract": RX.read_json(RX.AIFS_CONTRACT), "runtime_env": env},
        "frozen_references": fref, "thresholds_e2": {"path": str(RX.THRESHOLDS_E2["path"]), "file_sha256": RX.THRESHOLDS_E2["sha256"], "content_sha256": RX.THRESHOLDS_E2["content_sha256"]},
        "resource_budget": {"gpu_seconds_total_new": RX.BUDGET_GPU_SECONDS, "gpu_hours_total_new": 6.0, "gpu_indices_allowed": list(RX.DEVICE_INDICES),
                            "max_independent_gpu_queues": 2, "cpu_workers_per_task": RX.CPU_WORKERS, "memory_high_GiB": RX.MEMORY_HIGH_GIB,
                            "hdd_new_peak_GiB": RX.HDD_PEAK_GIB, "nvme_new_GiB": 0, "external_download": 0,
                            "accounting": "new independent R2-ext ledger; every GPU process wall is ledgered (debug + diag + formal + failures + controls + scoring); stop if used + projected + reserve > 21,600 s; no budget extension"},
        "evaluation": {"metrics": list(rs7) + ["J"], "seven": list(rs7), "metric_scope": "seven WB2-style physical RMSEs from float64 cos-lat pooled SSE, common denominator 48×DEN_UNIT=880012.907264, J auxiliary; WS10 per-point speed modulus two paths; WV850 sqrt((SSE_u+SSE_v)/D) without 0.5",
                       "reporting": "for every lead 6..72 step6: all arms absolute RMSE, REAL vs META/NC point gain 100*(ref-new)/ref, META vs NC, REAL vs BG; seed-pooled then equal-weight two-seed mean; lead0 archived/native separate; report RMSE differences and SSE differences",
                       "bootstrap": {**RX.BOOT, "rule": "12 R2 date clusters grouped by season (3 per season); per season sample 3 of 3 with replacement (keep all 4 phases); 5,000 draws RNG 20261223; same cluster draw indices shared across all arms/seeds/leads/metrics; per draw per seed pool SSE then sqrt and pool each seed's own outcome, then equal-weight mean two seeds (never concatenate seeds); pointwise 95% CI + per-seed + season/phase + leave-one-cluster; not simultaneous band"},
                       "noise_diagnostics": "E1 fixed 4-cycle diagnostic: every arm ×2 same-state repeats + BG zero-writeback + new-process BG restart, full 12 steps, per-lead score noise and E-v2 field noise; not applied as full-48 upper bound; R2 full-48 +6h repeated evidence remains the +6h reference",
                       "protections": "same R2 per-lead vs same-seed NC diagnostics: surface T2M/U10/V10/MSLP >0.5%; ocean 06/18Z U/V10 >1%; any seven metric or 10 groups >1%; >=3 adjacent pressure levels >1%; w1000 anomaly; unexplained native distortion; risk is reported and not automatic scientific failure",
                       "mechanism": "per lead/cycle/component/region e=REF−ERA5, d=REAL−REF; SSE_REF−SSE_REAL = −2<e,d>_w−||d||²_w; verify independent SSE difference; components T2M/Z500/MSLP/WV850(pair u,v)/T850/Q700; global/land/ocean; REF=META and NC; descriptive not causal",
                       "conclusion_suggestions": "not an automatic pass/fail algorithm; evidence table guides research side: continue FVL / prioritize DIO / pause review; data/engineering/budget/gate failure -> R2EXT_BLOCKED"},
        "anchor_contract": refs["anchor_contract"],
        "deliverable_paths": {"protocol": str(out / "protocol.json"), "input_lock": str(lock_path), "table48": str(table48_p), "targets": str(targets_p),
                              "r2_anchor_refs": str(refs_p), "data_flow_trace": str(trace_p), "preregistration": str(out / "preregistration.json")},
        "activation_calls": calls,
    }
    protocol_p = out / "protocol.json"; RX.atomic_json(protocol_p, protocol)
    # coordinate coverage check AFTER lock+protocol written (metadata only; no target values read)
    shard_times = {}
    for path_s in sorted(era5):
        import xarray as xr
        ds = xr.open_dataset(path_s, decode_times=True)
        try:
            tc = pd.to_datetime(pd.Index(ds["time"].values))
            if getattr(tc, "tz", None) is not None:
                tc = tc.tz_localize(None)
            shard_times[path_s] = set(tc)
        finally:
            ds.close()
    missing = []
    for r in trows:
        tgt = pd.Timestamp(r["target_utc"].replace("Z", ""))
        if tgt not in shard_times[r["shard_path"]]:
            missing.append({"sample_id": r["sample_id"], "lead_h": r["lead_h"], "target_utc": r["target_utc"], "shard": r["shard_path"]})
    cov_p = out / "target_coverage.json"
    RX.atomic_json(cov_p, {"schema": "research_v2_r2_ext.target_coverage/1", "at": RX.timestamp(), "n_targets": len(trows), "n_unique_target_times": len({(r["shard_path"], r["target_utc"]) for r in trows}),
                           "shards_checked": sorted(shard_times), "missing": missing, "ok": len(missing) == 0, "era5_metadata_open": 4, "target_values_decoded": 0})
    if missing:
        RX.mark_blocked("BLOCKED_PREREG", f"target coordinate missing in ERA5 shards: {missing[:5]} (n={len(missing)})"); raise SystemExit(1)
    prereg = {"schema": "research_v2_r2_ext.preregistration/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "registered_at": RX.timestamp(),
              "plan": plan, "candidate": {"ok": cand["ok"], "manifest_sha256": cand["content_sha256"]},
              "input_lock_sha256": RX.sha_file(lock_path), "table48_sha256": RX.sha_file(table48_p), "targets_sha256": RX.sha_file(targets_p),
              "r2_anchor_refs_sha256": RX.sha_file(refs_p), "protocol_sha256": RX.sha_file(protocol_p), "frozen_refs_all_ok": fref["all_ok"],
              "target_coverage_sha256": RX.sha_file(cov_p), "numeric_decoder_calls_during_hash": calls, "era5_metadata_opens": 4, "target_values_decoded": 0,
              "observation_values_decoded": 0, "n_frames_hashed": len(frames), "n_backgrounds_hashed": len(backgrounds), "n_views_hashed": sum(len(v) for v in views.values()),
              "n_targets": len(trows), "rule": "committed before any forecast / target numeric read; 48 IDs × 13 target times and arm bindings fixed here",
              "wall_seconds": round(time.time() - t0, 1)}
    prereg_p = out / "preregistration.json"; RX.atomic_json(prereg_p, prereg)
    RX.set_state("R2EXT_PREREGISTERED", preregistration_sha256=RX.sha_file(prereg_p), input_lock_sha256=prereg["input_lock_sha256"],
                 protocol_sha256=prereg["protocol_sha256"], run_id=RX.RUN_ID)
    RX.ledger_add("note", stage="R2ext-E0-prereg", ok=True, input_lock_sha256=prereg["input_lock_sha256"], protocol_sha256=prereg["protocol_sha256"],
                  n_targets=len(trows), wall_s=prereg["wall_seconds"])
    print("PREREG_DONE", json.dumps({"run_id": RX.RUN_ID, "input_lock_sha256": prereg["input_lock_sha256"], "protocol_sha256": prereg["protocol_sha256"],
                                     "targets": len(trows), "wall_s": prereg["wall_seconds"], "weight_matrices": wm}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
