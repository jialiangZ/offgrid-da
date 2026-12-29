#!/usr/bin/env python3
"""Research V2 · R2.5 E0/B0 — lock inputs (t-12/t-6 frames, t background/obs, targets t+[0,6,12,18,24])
and pre-register the frozen AIFS 48-cycle increment-action decision experiment.

New independent root and lock (never inherits the old run token).  Streams SHA256 over authorised files with no
numeric decoder call; ERA5 shards are stat-bound from the inherited ledger and coordinate-checked only after lock.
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
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_5 import actions as AC  # noqa: E402
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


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
    old = RX.R2_RUN_DIR
    # read old R2-ext prereg input lock to obtain the R2 anchor ref SHAs without inheriting the token
    old_lock = RX.R2EXT_RUN_DIR / "prereg/input_lock.json"
    if not old_lock.is_file():
        raise SystemExit(f"old R2-ext input lock missing: {old_lock}")
    ol = json.loads(old_lock.read_text())
    old_refs = ol.get("r2_anchor_refs") or {}
    if not old_refs.get("path") or RX.sha_file(old_refs["path"]) != old_refs["sha256"]:
        raise SystemExit("old R2 anchor refs missing or SHA mismatch")
    refs_doc = json.loads(Path(old_refs["path"]).read_text())
    # verify old R2 archived/cycle metadata again (read-only)
    for sid in RX.FIXED_IDS:
        for s in RX.SEEDS:
            mp = old / f"formal/da/s{s}/meta_{sid}_s{s}.json"
            af = refs_doc["archived_lead0"][sid][str(s)]
            if not mp.is_file() or RX.sha_file(mp) != af["meta_sha256"]:
                raise SystemExit(f"old R2 DA meta changed: {mp}")
            if not Path(af["path"]).is_file() or RX.sha_file(af["path"]) != af["sha256"]:
                raise SystemExit(f"old R2 archived lead0 changed: {af['path']}")
        cp = refs_doc["cycle_records"][sid]
        if not Path(cp["path"]).is_file() or RX.sha_file(cp["path"]) != cp["sha256"]:
            raise SystemExit(f"old R2 cycle record changed: {sid}")
        for arm, f in cp["fields"].items():
            for k in ("lead0_native", "lead6_r1"):
                if not Path(f[k]["path"]).is_file() or RX.sha_file(f[k]["path"]) != f[k]["sha256"]:
                    raise SystemExit(f"old R2 field changed: {sid}/{arm}/{k}")
    return refs_doc


def _build_r2ext_da_refs(out_p: Path) -> dict:
    """Index old R2-ext DA metadata/archived/delta fields for diag old-arm replay equivalence checks (no full rehash)."""
    old = RX.R2EXT_RUN_DIR
    refs = {"schema": "research_v2_r2_5.r2ext_da_refs/1", "old_run_id": RX.R2EXT_RUN_ID, "formal": {}, "diag": {}, "aifs_formal_lead0": {}}
    for scope in ("formal", "diag"):
        ids = RX.FIXED_IDS if scope == "formal" else RX.DIAG_IDS
        for s in RX.SEEDS:
            for sid in ids:
                mp = old / f"{scope}/da/s{s}/meta_{sid}_s{s}.json"
                if not mp.is_file():
                    if scope == "diag":
                        continue
                    raise SystemExit(f"old R2-ext DA meta missing: {mp}")
                m = RX.read_json(mp)
                ent = {"meta_path": str(mp), "meta_sha256": RX.sha_file(mp),
                       "delta_file": m["delta_file"], "archived_lead0_file": m["archived_lead0_file"],
                       "delta_additivity": m.get("delta_additivity", {})}
                refs[scope][f"{sid}|s{s}"] = ent
    RX.atomic_json(out_p, refs)
    return refs


def _data_flow_trace() -> dict:
    return {
        "schema": "research_v2_r2_5.data_flow_trace/1",
        "note": "quantity | unit/domain | shape/dim order | identity namespace | mask/denominator; role enforced by R25Binding",
        "boundaries": [
            {"quantity": "ARCO input frames t−12/t−6", "unit": "native model normalisation", "shape": "90×721×1440→[2,N320] per variable", "identity": "frame stamp/sha locked in new R2.5 input_lock; 2021 only", "mask_den": "none; t−6 current, t−12 previous", "role": "r25_forecast_context only"},
            {"quantity": "V1 archived xb(t)", "unit": "physical (82 channels native units)", "shape": "82×121×240 float32", "identity": "1.5° grid lat 90→−90 lon 0..358.5; V1 sha", "mask_den": "none", "role": "DA context, forecast B(t) identity, score background"},
            {"quantity": "B(t) native AIFS current frame", "unit": "native model normalisation", "shape": "[90 vars + 4 constants]×[2,542080]", "identity": "frozen AIFS checkpoint sha; valid UTC t", "mask_den": "D(B) vs archived xb via E-v2 strict identity + main thresholds", "role": "forecast process"},
            {"quantity": "DA analysis x_arm (NC/META/REAL) and xb", "unit": "physical 1.5°", "shape": "82×121×240 float32", "identity": "frozen A0/META/REAL seeds 42/43; candidate manifest sha; no target read", "mask_den": "no target; observations t−6<obs≤t, receipt≤t+30min", "role": "r25_da_context only"},
            {"quantity": "c = NC − xb; d = REAL − NC; u1/u2/u3", "unit": "physical 1.5° analysis increment (native channel units)", "shape": "82×121×240 float64 components, delta stored float32", "identity": "u1=4 surface (10u,10v,2t,msl); u2=p>=850 hPa (850,925,1000)×6; u3=remaining 10 levels×6; mutually exclusive complete; sum u1+u2+u3=d exactly", "mask_den": "all 82 channels, no mask; c added exactly once", "role": "DA→forecast candidate manifest"},
            {"quantity": "candidate delta_a = c + Σ α_j u_j", "unit": "physical 1.5° increment", "shape": "82×121×240 float32", "identity": "actions E1/E2/E4/E5/E6/E7/E8/E9/P3; E1=NC zero action, E2=full REAL; endpoints independently checked; alpha table frozen", "mask_den": "no mask", "role": "r25_forecast_context candidate writeback only"},
            {"quantity": "native state_cur_arm = B(t) + U(c + Σα_j u_j)", "unit": "native model state", "shape": "90×2×542080 + 4 constants", "identity": "U explicit periodic longitude 1.5→0.25→N320; state_prev = ARCO(t−6); only 82 project channels current frame; 8 non-project +4 constants + frame0 bitwise unchanged", "mask_den": "zero-increment bitwise identity; post <=2 ULP", "role": "r25_forecast_context"},
            {"quantity": "native trajectory yields", "unit": "native model output 90 vars, 6 h step", "shape": "each yield 90 vars (542080,) → D→82×121×240 float32", "identity": "valid UTC t+6..t+24 exactly 4 yields; all finite; physical range audit (q negatives recorded not clipped; gross fails)", "mask_den": "none", "role": "forecast process; future targets never read"},
            {"quantity": "ERA5 target(t+lead)", "unit": "physical ERA5 1.5°", "shape": "82×121×240 float32", "identity": "leads 0/6/12/18/24 only; target UTC exact in 2021 shard; 240 locked target keys incl duplicate valid times", "mask_den": "full grid D=48×240×Σcosφ; strata masks land/ocean/high/low", "role": "r25_eval_target only (scoring process)"},
            {"quantity": "SSE / WS10 / strata / mechanism", "unit": "native physical units squared (WS10 speed modulus; WV850 vector sum no 0.5; J effective weighted normalised SSE)", "shape": "82 channels scalar metrics + per-stratum", "identity": "common public den=48×DEN_UNIT=880012.907264; strata den frozen; key=cycle×lead×action×seed", "mask_den": "float64 coslat pooled SSE then sqrt; never average per-cycle RMSE", "role": "scoring + CPU analysis"},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    RX.require_run_id(); t0 = time.time()
    out = Path(a.out) if a.out else (RX.RUN_DIR / "prereg"); out.mkdir(parents=True, exist_ok=True)
    root = RX.ensure_run_root()
    snap = RX.gpu_snapshot()
    gpu23 = {g["index"]: {k: g.get(k) for k in ("memory_used_MiB", "utilization_pct", "uuid")} for g in snap if g.get("index") in RX.DEVICE_INDICES}
    idle = all(v.get("memory_used_MiB", 99999) < 1024 and v.get("utilization_pct", 999) < 10 for v in gpu23.values()) and len(gpu23) == 2
    RX.atomic_json(out / "device_precheck.json", {"at": RX.timestamp(), "gpus": gpu23, "idle_2_3": idle, "tmux_note": "no R2.5 tmux session before prereg"})
    plan = RX.plan_checks(); cand = RX.candidate_manifest_check(); fref = RX.frozen_ref_checks(include_hashes=True)
    if not plan["ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"plan checks failed: {plan}"); raise SystemExit(1)
    if not cand["ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"candidate checks failed: {cand}"); raise SystemExit(1)
    if not fref["all_ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"frozen ref checks failed: {[k for k,v in fref.items() if k!='all_ok' and not v['ok']]}"); raise SystemExit(1)
    if not idle:
        RX.mark_blocked("BLOCKED_PREREG", f"GPU 2/3 not both idle: {gpu23}"); raise SystemExit(1)
    env = RX.env_snapshot(); wm = _aifs_weight_matrix_shas()
    refs = _build_r2_anchor_refs()
    da_refs_p = out / "r2ext_da_refs.json"; _build_r2ext_da_refs(da_refs_p)
    with no_decode_guard() as g:
        frames = {}; tframe = time.time()
        frame_stamps = sorted({r[off] for r in RX.CYCLES for off in ("t_minus_12", "t_minus_6")})
        old_lock_doc = json.loads((RX.R2EXT_RUN_DIR / "prereg/input_lock.json").read_text())
        for i, st in enumerate(frame_stamps):
            p = RX.AIFS_INPUTS_2021 / f"{st}.npy.zst"
            exp = (old_lock_doc.get("frames") or {}).get(st, {}).get("sha256")
            if not p.is_file() or not exp:
                RX.mark_blocked("BLOCKED_PREREG", f"missing frame / inherited SHA {p}"); raise SystemExit(1)
            actual = _hash_paced(p)
            if actual != exp:
                RX.mark_blocked("BLOCKED_PREREG", f"frame {st} SHA differs from locked R2-ext input"); raise SystemExit(1)
            frames[st] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size}
            if (i + 1) % 10 == 0:
                print(f"frames hashed {i+1}/{len(frame_stamps)} t={time.time()-tframe:.0f}s", flush=True)
        v1 = RX.read_json(RX.FROZEN_REF["v1_backgrounds_manifest"]["path"])
        v1_by = {pd.Timestamp(s["valid_utc"]).strftime("%Y%m%dT%HZ"): s for s in v1["samples"]}
        backgrounds = {}
        for sid in RX.FIXED_IDS:
            e = v1_by.get(sid); p = ROOT / "outputs/single_da_12_aifs_background/backgrounds" / e["file"] if e else None
            if e is None or not p.is_file():
                RX.mark_blocked("BLOCKED_PREREG", f"background {sid} missing"); raise SystemExit(1)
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
            by = {pd.Timestamp(r["valid"]).strftime("%Y%m%dT%H%Z"): r for _, r in df.iterrows()}
            for sid in RX.FIXED_IDS:
                r = by.get(sid)
                if r is None:
                    RX.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} missing"); raise SystemExit(1)
                p = ROOT / f"outputs/dataset_v1/cycles/{src}/2021" / f"{sid[:8]}T{sid[9:11]}.npz"
                actual = RX.sha_file(p)
                if r.get("sha256") and actual != r["sha256"]:
                    RX.mark_blocked("BLOCKED_PREREG", f"{src} view {sid} sha mismatch"); raise SystemExit(1)
                views[src][sid] = {"path": str(p.resolve()), "sha256": actual, "bytes": p.stat().st_size, "status": r.get("status", "ok")}
        frozen = {}
        for kind in ("a0_42", "a0_43", "meta_42", "meta_43", "real_42", "real_43", "obs_stats_42", "obs_stats_43",
                     "static_npz", "static_manifest", "static_standardization", "state_stats", "loss_weights", "v1_freeze",
                     "v1_backgrounds_manifest", "v1_metar_manifest", "v1_metar_stations", "thresholds_e2", "aifs_contract",
                     "s43_jsonl_42", "s43_jsonl_43", "s43_json_42", "s43_json_43",
                     "r2_score_records", "r2_score_summary", "r2_run_manifest",
                     "r2ext_score_records", "r2ext_score_summary", "r2ext_lead0_records", "r2ext_run_manifest",
                     "r2ext_diag_records", "r2ext_diag_summary", "r2ext_da_refs"):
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
                    RX.mark_blocked("BLOCKED_PREREG", f"2021 ERA5 shard stat changed {p}"); raise SystemExit(1)
                era5[path_s] = {"sha256": e["sha256"], "bytes": stt.st_size, "mtime_ns": stt.st_mtime_ns,
                                "inherited_from": str(old_ledger_p), "inherited_from_sha256": RX.sha_file(old_ledger_p),
                                "how": "read-only inherited ledger; full content SHA not recomputed; stat-bound"}
        if len(era5) != 4:
            RX.mark_blocked("BLOCKED_PREREG", f"expected 4 ERA5 2021 shards, got {len(era5)}"); raise SystemExit(1)
        calls = len(g.calls)
    if calls:
        RX.mark_blocked("BLOCKED_PREREG", f"numeric decoder called during prereg hashing: {calls}"); raise SystemExit(1)
    # 240 targets = 48 cycles × 5 leads (0,6,12,18,24), duplicate valid times kept as distinct cycle/lead keys
    trows = []
    for c in RX.CYCLES:
        sid = c["sample_id"]
        for lead in RX.LEADS_TARGET:
            tm = RX.lead_target_meta(sid, lead)
            shard_p = str(RX.ERA5_DIR / tm["era5_shard"])
            if shard_p not in era5:
                RX.mark_blocked("BLOCKED_PREREG", f"target shard missing {shard_p}"); raise SystemExit(1)
            trows.append({"sample_id": sid, "init_utc": c["valid_utc"], "lead_h": lead, "target_utc": tm["target_utc"], "target_stamp": tm["target_stamp"],
                          "era5_hour": tm["era5_hour"], "shard_path": shard_p, "shard_sha256": era5[shard_p]["sha256"], "role": "validation", "year": 2021,
                          "is_main_forecast_lead": bool(lead in RX.LEADS_FORECAST), "target_key": f"{sid}|{lead}"})
    targets_p = out / "targets_240.csv"; pd.DataFrame(trows).to_csv(targets_p, index=False)
    refs_p = out / "r2_anchor_refs.json"; RX.atomic_json(refs_p, refs)
    trace = _data_flow_trace(); trace_p = out / "data_flow_trace.json"; RX.atomic_json(trace_p, trace)
    (out / "DATA_FLOW_TRACE.md").write_text(
        "# R2.5 data flow trace (B0 lock)\n\n- quantity | unit/domain | shape + dim order | identity namespace | mask/denominator\n\n"
        + "\n".join(f"- **{b['quantity']}** | {b['unit']} | {b['shape']} | {b['identity']} | {b['mask_den']} | role: {b['role']}" for b in trace["boundaries"]) + "\n")
    lock = {"schema": "research_v2_r2_5.input_lock/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "generated": RX.timestamp(), "git_head": RX.git_head(),
            "plan_content_sha256": RX.PLAN_CONTENT_SHA256, "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
            "frames": frames, "backgrounds": backgrounds, "views": views, "constants": constants, "aifs_checkpoint": ckpt, "era5": era5,
            "frozen": frozen,
            "targets_file": {"path": str(targets_p), "sha256": RX.sha_file(targets_p), "n_rows": len(trows)},
            "r2_anchor_refs": {"path": str(refs_p), "sha256": RX.sha_file(refs_p)},
            "r2ext_da_refs": {"path": str(da_refs_p), "sha256": RX.sha_file(da_refs_p)},
            "data_flow_trace": {"path": str(trace_p), "sha256": RX.sha_file(trace_p)},
            "provenance_note": "New R2.5 independent lock: 60 2021 AIFS frames rehashed and checked against locked SHA; 48 V1 backgrounds / 144 V1.0.1 views / frozen candidates / static / statistics / checkpoint locked; 4 2021 ERA5 shards stat-bound; 240 target keys (48 cycles × 0/6/12/18/24 h) coordinate-checked after lock; 2022/2023/sealed refused before IO; old R2/R2-ext score references read-only locked."}
    lock_path = out / "input_lock.json"; RX.atomic_json(lock_path, lock)
    rows = []
    for c in RX.CYCLES:
        sid = c["sample_id"]
        rows.append({**{k: c[k] for k in ("sample_id", "valid_utc", "init_utc", "t_minus_12", "t_minus_6", "month", "hour", "phase_index", "season", "cluster", "cluster_date", "role", "year")},
                     "frame_dependency_path": frames[c["t_minus_12"]]["path"], "frame_dependency_sha256": frames[c["t_minus_12"]]["sha256"],
                     "frame_path": frames[c["t_minus_6"]]["path"], "frame_sha256": frames[c["t_minus_6"]]["sha256"],
                     "background_path": backgrounds[sid]["path"], "background_sha256": backgrounds[sid]["sha256"],
                     "metar_view_path": views["metar"][sid]["path"], "metar_view_sha256": views["metar"][sid]["sha256"],
                     "aircraft_view_path": views["aircraft"][sid]["path"], "aircraft_view_sha256": views["aircraft"][sid]["sha256"],
                     "drifter_view_path": views["drifter"][sid]["path"], "drifter_view_sha256": views["drifter"][sid]["sha256"],
                     "target_latest_utc": RX.lead_valid_utc(sid, 24).strftime("%Y-%m-%dT%H:%M:%SZ")})
    table48_p = out / "table48.csv"; pd.DataFrame(rows).to_csv(table48_p, index=False)
    # action/mask table
    arows = []
    for a_ in RX.ACTION_ORDER:
        alpha = RX.ACTION_ALPHA[a_]
        for grp, names in (("u1", AC.GROUP_U1), ("u2", AC.GROUP_U2), ("u3", AC.GROUP_U3)):
            pass
        arows.append({"action": a_, "alpha_u1_surface": alpha[0], "alpha_u2_p_ge_850": alpha[1], "alpha_u3_upper": alpha[2],
                      "role": RX.ACTION_ROLE[a_], "is_new": a_ in RX.NEW_ACTIONS, "in_v2_8": a_ in RX.V2_ACTIONS,
                      "formula": "delta = c + a1*u1 + a2*u2 + a3*u3; x_arch = xb + delta; state_cur = B(t) + U(delta)"})
    actions_p = out / "actions_table.csv"; pd.DataFrame(arows).to_csv(actions_p, index=False)
    masks_p = out / "channel_groups.csv"
    pd.DataFrame([{"group": "u1", "n": len(AC.GROUP_U1), "rule": "4 surface channels", "channels": ",".join(AC.GROUP_U1)}] +
                 [{"group": "u2", "n": len(AC.GROUP_U2), "rule": "pressure >= 850 hPa", "channels": ",".join(AC.GROUP_U2)}] +
                 [{"group": "u3", "n": len(AC.GROUP_U3), "rule": "remaining pressure levels < 850 hPa", "channels": ",".join(AC.GROUP_U3)}]).to_csv(masks_p, index=False)
    folds_p = out / "folds.csv"
    pd.DataFrame([{"fold_month_cluster": c["cluster"], "month": c["month"], "cluster_date": c["cluster_date"],
                   "heldout_ids": ",".join(x["sample_id"] for x in RX.CYCLES if x["cluster"] == c["cluster"]),
                   "n_train_clusters": 11, "n_test_cycles": 4} for c in RX.CYCLES if c["hour"] == 0]).to_csv(folds_p, index=False)
    RX.atomic_json(out / "candidates.json", {"candidate_manifest": RX.CANDIDATE_MANIFEST, "candidate_manifest_sha256": RX.CANDIDATE_MANIFEST_SHA256,
                                             "commit": RX.CANDIDATE_COMMIT, "decision_sha256": RX.DECISION_SHA256,
                                             "candidates": {str(s): {k: {kk: (str(vv) if isinstance(vv, Path) else vv) for kk, vv in v.items()} for k, v in RX.CANDIDATES[s].items()} for s in RX.SEEDS},
                                             "frozen_refs": fref})
    RX.atomic_json(out / "aifs_lock.json", {"contract": str(RX.AIFS_CONTRACT), "contract_sha256": frozen["aifs_contract"]["sha256"], "checkpoint": ckpt,
                                            "constants": constants, "weight_matrices": wm, "env": env,
                                            "runtime": "frozen AIFS-single-1.1 ckpt sha 6acedcd2…, N320 native, BF16 autocast, ANEMOI_INFERENCE_NUM_CHUNKS=32, SimpleRunner one-call lead_time=24h yields 4 native steps t+6..t+24"})
    # permission self-tests against the new binding (before any target value decode)
    from offgrid_da.research_v2.r2_5 import binding as BXr
    b_meta = BXr.R25Binding("r25_metadata", lock=lock, run_dir=RX.RUN_DIR)
    def _refused(sid, kind, lead=None):
        try:
            b_meta.bind(sid, kind, lead=lead); return False
        except PermissionError:
            return True
    permission = {
        "refuse_sealed_2023": _refused("20230105T00Z", "background"),
        "refuse_sealed_2022": _refused("20220105T00Z", "background"),
        "refuse_noncohort_2021": _refused("20210106T00Z", "background"),
        "refuse_target_in_metadata": _refused("20210105T00Z", "era5_target", 6),
        "refuse_lead30_outside_window": _refused("20210105T00Z", "era5_target", 30),
        "forecast_purpose_has_no_era5": "era5_target" not in BXr.PURPOSES["r25_forecast_context"]["kinds"],
        "da_purpose_has_no_era5": "era5_target" not in BXr.PURPOSES["r25_da_context"]["kinds"],
        "eval_purpose_has_no_frame_or_obs": not ({"frame", "frame_dependency", "metar_view", "aircraft_view", "drifter_view"} & set(BXr.PURPOSES["r25_eval_target"]["kinds"])),
        "sealed_years": sorted(BXr.SEALED_YEARS),
    }
    permission["ok"] = all(v for k, v in permission.items() if isinstance(v, bool)) and permission["sealed_years"] == [2022, 2023]
    if not permission["ok"]:
        RX.mark_blocked("BLOCKED_PREREG", f"permission negative test failed: {permission}"); raise SystemExit(1)
    RX.atomic_json(out / "permission_checks.json", permission)
    # protocol
    protocol = {
        "schema": "research_v2_r2_5.protocol/1", "experiment_id": RX.EXP_ID, "stage": "R25_PREREGISTERED", "registered_at": RX.timestamp(), "run_id": RX.RUN_ID,
        "run_root": root, "git_head": RX.git_head(), "code_sha256": RX.code_sha256(), "plan": plan,
        "implementation_version": {"code_sha256": RX.code_sha256()["sha256"], "files": RX.code_sha256()["files"], "git_head": RX.git_head(), "dirty": RX.code_dirty()},
        "candidate_manifest": {"path": RX.CANDIDATE_MANIFEST, "sha256": RX.CANDIDATE_MANIFEST_SHA256, "commit": RX.CANDIDATE_COMMIT, "decision_sha256": RX.DECISION_SHA256},
        "cohort": {"ids": list(RX.FIXED_IDS), "n": 48, "budget_gpu_seconds": RX.BUDGET_GPU_SECONDS, "budget_gpu_hours": 6.0,
                   "rule": "fixed 48 R2 2021 cycles (monthly day-5 00/06/12/18Z; 12 date clusters ×4 phases); only 2021; max target t+24h = 2021-12-06T18:00:00Z; 2008-2017/2022/2023 refused"},
        "leads_h": {"targets": list(RX.LEADS_TARGET), "main_forecast": list(RX.LEADS_FORECAST), "n_forecast": RX.N_FORECAST_LEADS,
                    "n_target_keys": 240, "lead0_representations": ["0_archived", "0_native"], "main_endpoint": "+6h global T2M MSE (K^2) / RMSE (K)",
                    "secondary": "+12/+18/+24h; lead0 archived/native listed separately; seed independent then equal-weight mean"},
        "diagnostic_subset": list(RX.DIAG_IDS),
        "actions": {"order": list(RX.ACTION_ORDER), "alpha": RX.ACTION_ALPHA, "role": RX.ACTION_ROLE, "new_actions": list(RX.NEW_ACTIONS),
                    "v2_8_sensitivity": list(RX.V2_ACTIONS), "groups": {"u1": list(AC.GROUP_U1), "u2": list(AC.GROUP_U2), "u3": list(AC.GROUP_U3)},
                    "group_counts": {"u1": len(AC.GROUP_U1), "u2": len(AC.GROUP_U2), "u3": len(AC.GROUP_U3)},
                    "c_vec": "c = NC − xb on 1.5° physical grid", "d_vec": "d = REAL − NC; u1/u2/u3 partition of d; includes metadata-related effect",
                    "writeback": "delta_a = c + Σ alpha_j u_j; native state_cur = B(t) + U(delta_a); state_prev = ARCO(t−6); BG/META only controls, not selection; E3,P1/P2,HoldMix not run"},
        "old_arm_reuse_contract": {
            "enabled_only_after": "B2 diagnostic verification passes",
            "reused": ["BG", "NC42", "NC43", "META42", "META43", "REAL42", "REAL43"] + ["old R2-ext formal score records for 0_archived,0_native,6,12,18,24"],
            "verification": {"diag_cycles": list(RX.DIAG_IDS), "old_replay_vs_old_formal_max_rel_rmse_pct": RX.OLD_REPLAY_MAX_REL_RMSE_PCT,
                             "lead6_anchor": RX.REPLAY_LEAD6_ANCHOR, "lead0_native_anchor": "v3 Cauchy against old R2-ext formal lead0_native field with E2 main <=8",
                             "archived_lead0": "new DA archived NC/META/REAL bitwise equal old R2-ext archived fields for diag cycles; old records already S43 bitwise anchored",
                             "ws10": "two-path cross-check <=1e-9 max(1,DEN_UNIT)", "physical": "finite/shape/domain and frozen gross physical anomaly checks",
                             "failure": "BLOCKED, do not reuse old arms, do not silently trim/expand"},
        },
        "access_policy": {"purposes": {k: {"kinds": list(v["kinds"]), "frozen": list(v["frozen"]), "roles": list(v["roles"]), "years": sorted(v["years"])} for k, v in BXr.PURPOSES.items()},
                          "sealed_years_refused_before_io": sorted(BXr.SEALED_YEARS), "first_unauthorised_year": BXr.FIRST_UNAUTHORISED_YEAR,
                          "target_isolation": "ERA5 targets only under r25_eval_target (scoring process); DA/forecast purposes carry no ERA5; targets never in prediction/candidate manifests; wrong lead (including 30..72) refused before path/IO; new independent token, no old run token inherited"},
        "aifs": {"checkpoint": ckpt, "contract_sha256": frozen["aifs_contract"]["sha256"], "constants": constants, "weight_matrices": wm,
                 "contract": RX.read_json(RX.AIFS_CONTRACT), "runtime_env": env},
        "frozen_references": fref, "thresholds_e2": {"path": str(RX.THRESHOLDS_E2["path"]), "file_sha256": RX.THRESHOLDS_E2["sha256"], "content_sha256": RX.THRESHOLDS_E2["content_sha256"]},
        "resource_budget": {"gpu_seconds_total_new": RX.BUDGET_GPU_SECONDS, "gpu_hours_total_new": 6.0, "gpu_indices_allowed": list(RX.DEVICE_INDICES),
                            "max_independent_gpu_queues": 2, "cpu_workers_per_task": RX.CPU_WORKERS, "memory_high_GiB": RX.MEMORY_HIGH_GIB,
                            "hdd_new_peak_GiB": RX.HDD_PEAK_GIB, "nvme_new_GiB": 0, "external_download": 0,
                            "accounting": "new independent R2.5 ledger; every GPU process wall ledgered (debug + DA + diag + controls + formal + scoring + failures); stop if used + projected + reserve(20% margin) > 21,600 s; no budget extension, no sample shrinking"},
        "evaluation": {"metrics": list(RX.ALL_METRICS), "seven": list(RX.SEVEN), "main_metric": RX.MAIN_METRIC,
                       "definition": "L_i(a,h)=SSE_i(a,h)/D (MSE); V_i(a,h)=L_i(E1,h)-L_i(a,h); positive=improvement vs NC; pooled SSE and D then sqrt; relative gain=100*(1-RMSE_new/RMSE_ref); seed independently then equal-weight mean",
                       "regions": ["global", "land", "ocean"], "strata_masks": "frozen V1 static masks",
                       "bootstrap": {**RX.BOOT, "rule": "12 date clusters grouped by season (3/season), sample 3/3 with replacement 5000 draws RNG 20261223, keep all 4 phases; same cluster draws shared across arms/seeds/leads/metrics; each draw re-selects fixed action and recomputes gap; pointwise 95% CI; leave-one-cluster sensitivity; not simultaneous band"},
                       "oracle_gap": "per seed: fixed-best action = argmin_a pooled L(a,h) over 48 cycles; oracle = mean_i min_a L_i(a,h); main oracle gap = fixed MSE - oracle MSE; relative gain=100*(1-sqrt(oracle/fixed)); ties by action order E1,E2,E4,E5,E6,E7,E8,E9,P3; report win rate, best-second gap, near-noise tie rate",
                       "lomo_cv": "per seed leave-one-month-cluster-out 12 folds (hold out 4 cycles of month m); train 11 clusters (44 cycles): an-fixed = argmin_a pooled lead0_native global T2M loss, fc-fixed = argmin_a pooled target-h global T2M loss; lock action then score held-out month; aggregate OOF 48 cycles; report an-fixed − fc-fixed, fc-fixed − oracle, fc-fixed vs E1/E2, selection/rank reversal rate; estimation error listed separately; one day per month not annual extrapolation",
                       "interaction": "I1=V(E2)-V(E6)-V(E7); I2=V(P3)-V(E6)-V(E8); I3=V(E7)-V(E8)-V(E9), same reference E1; includes squared-loss cross terms, descriptive not proof of dynamic nonlinearity; ocean T2M and Z500/MSLP/WV850 listed separately; META−NC and REAL−META same-denominator MSE-difference decompositions with original direction labels, no inner-product inference where paired field is unavailable",
                       "protections": "same R2 same-seed NC diagnostics per action/lead: surface >0.5%, seven/10 groups/>=3 adjacent layers >1%, ocean 06/18 wind >1%, w1000, native distortion; risks reported, no post-hoc removing unfavourable actions"},
        "decision_thresholds_preregistered": {
            "delta_rule": "delta = max(0.05 RMSE-gain percentage points, 2 * eta); eta = max over 4 diagnostic dates, 2 seeds, all 9 actions, +6h global T2M same-state repeat absolute relative RMSE difference (%)",
            "eta_sources": "old R2-ext diag rep1/rep2 records for old arms E1/E2 (and controls separately) + new diag new-action rep1/rep2; saved separately; threshold frozen before formal scoring; never retuned from formal results",
            "near_noise_tie_rule": "per-cycle at +6h global T2M: >=2 actions within eta% relative RMSE of per-cycle best",
            "r3_criteria": "main +6h global T2M oracle gap relative RMSE gain >= delta; 95% CI lower >0; both seeds same sign; leave-one-cluster positive; OOF fc-fixed still has room (oracle vs fc-fixed relative RMSE gain >= delta); no unresolved protection risk; if only +6h meets, label short-term opportunity",
            "fixed_first_criteria": "one fixed candidate stable across folds and remaining oracle-gap upper CI < delta -> freeze as baseline; no practical space -> pause FVL/DIO for current action set",
            "otherwise": "INCONCLUSIVE/REVIEW when CI crosses delta, unstable, noise dominated, protection risk or single-cluster dominated; engineering failure -> BLOCKED; STOP after A+B for research review; never train/deploy/claim R3 from oracle"},
        "negative_controls": {"E1_E2_endpoints": "candidate E1 delta bitwise = NC−xb; E2 delta bitwise = REAL−xb (else reported tolerance <=float32 rounding)",
                              "component_identities": "u1+u2+u3=d float64; E6+E7-c=d; E8+E9 = E7 d-components; c never double-counted",
                              "cross_arm": "each arm independent state copy; BG bitwise unchanged; no arm contamination",
                              "time_leakage": "no target/ERA5 kind in DA/forecast; no target in manifests; wrong lead refused before IO",
                              "seed": "arm_action/seed binding checked; no cross-seed state or record mix",
                              "units": "P/pressure group rule hPa; 1.5° physical field; no normalised increment mixed into physical delta"},
        "permission_checks": permission,
        "anchor_contract": refs["anchor_contract"],
        "deliverable_paths": {"protocol": str(out / "protocol.json"), "input_lock": str(lock_path), "table48": str(table48_p),
                              "targets": str(targets_p), "actions_table": str(actions_p), "channel_groups": str(masks_p), "folds": str(folds_p),
                              "r2_anchor_refs": str(refs_p), "r2ext_da_refs": str(da_refs_p), "data_flow_trace": str(trace_p)},
        "activation_calls": calls,
    }
    protocol_p = out / "protocol.json"; RX.atomic_json(protocol_p, protocol)
    # ERA5 coordinate coverage check AFTER lock+protocol written (metadata only; no target values)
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
    RX.atomic_json(cov_p, {"schema": "research_v2_r2_5.target_coverage/1", "at": RX.timestamp(), "n_targets": len(trows),
                           "n_unique_target_times": len({(r["shard_path"], r["target_utc"]) for r in trows}),
                           "shards_checked": sorted(shard_times), "missing": missing, "ok": len(missing) == 0,
                           "era5_metadata_open": 4, "target_values_decoded": 0})
    if missing:
        RX.mark_blocked("BLOCKED_PREREG", f"target coordinate missing: {missing[:5]}"); raise SystemExit(1)
    prereg = {"schema": "research_v2_r2_5.preregistration/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "registered_at": RX.timestamp(),
              "plan": plan, "candidate": {"ok": cand["ok"], "manifest_sha256": cand["content_sha256"]},
              "input_lock_sha256": RX.sha_file(lock_path), "table48_sha256": RX.sha_file(table48_p), "targets_sha256": RX.sha_file(targets_p),
              "actions_table_sha256": RX.sha_file(actions_p), "channel_groups_sha256": RX.sha_file(masks_p), "folds_sha256": RX.sha_file(folds_p),
              "r2_anchor_refs_sha256": RX.sha_file(refs_p), "r2ext_da_refs_sha256": RX.sha_file(da_refs_p),
              "protocol_sha256": RX.sha_file(protocol_p), "frozen_refs_all_ok": fref["all_ok"], "permission_checks_ok": permission["ok"],
              "target_coverage_sha256": RX.sha_file(cov_p), "numeric_decoder_calls_during_hash": calls, "era5_metadata_opens": 4, "target_values_decoded": 0,
              "observation_values_decoded": 0, "n_frames_hashed": len(frames), "n_backgrounds_hashed": len(backgrounds), "n_views_hashed": sum(len(v) for v in views.values()),
              "n_targets": len(trows), "n_target_keys": len(trows), "rule": "committed before any forecast / target numeric read; 48 cycles ×5 target keys and 9 action bindings fixed here",
              "wall_seconds": round(time.time() - t0, 1)}
    prereg_p = out / "preregistration.json"; RX.atomic_json(prereg_p, prereg)
    RX.set_state("R25_PREREGISTERED", preregistration_sha256=RX.sha_file(prereg_p), input_lock_sha256=prereg["input_lock_sha256"],
                 protocol_sha256=prereg["protocol_sha256"], run_id=RX.RUN_ID)
    RX.ledger_add("note", stage="R25-B0-prereg", ok=True, input_lock_sha256=prereg["input_lock_sha256"], protocol_sha256=prereg["protocol_sha256"],
                  n_targets=len(trows), wall_s=prereg["wall_seconds"])
    print("PREREG_DONE", json.dumps({"run_id": RX.RUN_ID, "input_lock_sha256": prereg["input_lock_sha256"], "protocol_sha256": prereg["protocol_sha256"],
                                     "targets": len(trows), "wall_s": prereg["wall_seconds"], "weight_matrices": wm}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
