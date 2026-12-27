#!/usr/bin/env python3
"""Research V2 · R2-ext CPU contract self-check (metadata / files / records; no GPU, no model, no target decode)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_ext import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_ext import mechanism as ME  # noqa: E402
from offgrid_da.research_v2.r2_ext import anchor as AN  # noqa: E402
from offgrid_da.research_v2.r2_ext import binding as BX  # noqa: E402

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--lock", default=None)
    ap.add_argument("--scope", default="diag", choices=("diag", "formal")); a = ap.parse_args()
    RX.require_run_id(); checks = {}
    lock_p = Path(a.lock) if a.lock else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_p)
    checks["lock_schema"] = lock.get("schema") == "research_v2_r2_ext.input_lock/1"
    checks["lock_run_id"] = lock.get("run_id") == RX.RUN_ID
    checks["plan_sha"] = lock.get("plan_content_sha256") == RX.PLAN_CONTENT_SHA256 and RX.plan_checks()["ok"]
    checks["candidate_manifest_sha"] = lock.get("candidate_manifest_sha256") == RX.CANDIDATE_MANIFEST_SHA256
    checks["n_frames_60"] = len(lock.get("frames", {})) == 60
    checks["n_backgrounds_48"] = len(lock.get("backgrounds", {})) == 48
    checks["n_views_144"] = all(len(lock.get("views", {}).get(s, {})) == 48 for s in ("metar", "aircraft", "drifter"))
    checks["n_era5_4"] = len(lock.get("era5", {})) == 4
    tf = lock.get("targets_file", {}); tp = Path(tf.get("path", ""))
    checks["targets_624"] = bool(tp.is_file() and RX.sha_file(tp) == tf.get("sha256") and int(tf.get("n_rows", 0)) == 624)
    refs = lock.get("r2_anchor_refs", {}); rp = Path(refs.get("path", ""))
    checks["anchor_refs_sha"] = bool(rp.is_file() and RX.sha_file(rp) == refs.get("sha256"))
    cov_p = RX.RUN_DIR / "prereg/target_coverage.json"
    cov = RX.read_json(cov_p) if cov_p.is_file() else {}
    checks["target_coverage_ok"] = bool(cov.get("ok") and cov.get("n_targets") == 624 and cov.get("target_values_decoded") == 0)
    prot = RX.read_json(RX.RUN_DIR / "prereg/protocol.json") if (RX.RUN_DIR / "prereg/protocol.json").is_file() else {}
    checks["protocol_leads"] = prot.get("leads_h", {}).get("targets") == list(RX.LEADS_TARGET) and prot.get("leads_h", {}).get("main_forecast") == list(RX.LEADS_FORECAST)
    checks["protocol_budget_21600"] = prot.get("resource_budget", {}).get("gpu_seconds_total_new") == RX.BUDGET_GPU_SECONDS == 21600.0
    checks["protocol_n_main_4032"] = prot.get("leads_h", {}).get("n_main_rows_expected") == 4032
    checks["target_isolation_policy"] = ("era5_target" in BX.PURPOSES["r2ext_eval_target"]["kinds"]
                                        and "era5_target" not in BX.PURPOSES["r2ext_da_context"]["kinds"]
                                        and "era5_target" not in BX.PURPOSES["r2ext_forecast_context"]["kinds"]
                                        and "frame" not in BX.PURPOSES["r2ext_eval_target"]["kinds"])
    # binding refuse checks (before reader; metadata purpose missing kinds -> RoleError)
    b_meta = BX.R2ExtBinding("r2ext_metadata", lock=lock, run_dir=RX.RUN_DIR)
    def _refused(sid, kind, lead=None):
        try:
            b_meta.bind(sid, kind, lead=lead); return False
        except PermissionError:
            return True
    checks["refuse_sealed_2023"] = _refused("20230105T00Z", "background")
    checks["refuse_noncohort"] = _refused("20210106T00Z", "background")
    checks["refuse_target_in_metadata"] = _refused("20210105T00Z", "era5_target", 6)
    # time semantics pure contract
    cfg = RX.cycle_by_id("20211205T18Z")
    checks["latest_target"] = RX.lead_valid_utc("20211205T18Z", 72).strftime("%Y-%m-%dT%H:%M:%SZ") == RX.MAX_TARGET_UTC
    rec_ok = {"lead": "72", "lead_h": 72, "valid_utc": "2021-12-08T18:00:00Z", "target_valid_utc": "2021-12-08T18:00:00Z", "replicate": 1, "seed": 42, "arm": "REAL42"}
    checks["record_semantics_72h_ok"] = RX.record_time_semantics_ok(rec_ok, cfg)
    bad = {**rec_ok, "target_valid_utc": "2021-12-05T18:00:00Z"}
    checks["record_semantics_wrong_target_refused"] = not RX.record_time_semantics_ok(bad, cfg)
    _kw = dict(field_rmse=[1e-4], ws_new=2.0, ws_old=2.0, ws_field_rmse_u=1e-4, ws_field_rmse_v=1e-4)
    checks["anchor_contract_helpers"] = bool(AN.anchor_archived_bitwise(np.array([1.0]), np.array([1.0]), 2.0, 2.0)["ok"]
                                             and not AN.anchor_archived_bitwise(np.array([1.0]), np.array([1.0001]))["ok"]
                                             and AN.anchor_native_contract(np.array([1.0]), np.array([1.0]), 0, **_kw)["ok"]
                                             and not AN.anchor_native_contract(np.array([1.0]), np.array([1.0]), RX.ANCHOR_E2_MAIN_MAX + 1, **_kw)["ok"]
                                             and not AN.anchor_native_contract(np.array([2.0]), np.array([1.0]), 0, **_kw)["ok"])
    # mechanism self-test analytic identity on tiny synthetic field
    rng = np.random.default_rng(7)
    target = rng.normal(size=(82, 121, 240)).astype(np.float32)
    ref = target + rng.normal(scale=0.1, size=(82, 121, 240)).astype(np.float32)
    real = ref + rng.normal(scale=0.05, size=(82, 121, 240)).astype(np.float32)
    w = np.broadcast_to(np.ones((121, 1)), (121, 240)).astype(np.float64)
    masks = {"global": np.ones((121, 240), bool), "land": np.zeros((121, 240), bool), "ocean": np.ones((121, 240), bool)}
    masks["land"][:60] = True
    dens = {k: float((w * m).sum()) for k, m in masks.items()}
    rows = ME.mechanism_components(ref, real, target, w, masks, dens)
    checks["mechanism_identity_all_rows"] = bool(all(r["identity_ok"] for r in rows) and len(rows) == len(ME.COMPONENTS) * len(ME.REGIONS))
    # scope artifacts
    if a.scope == "diag":
        ids = list(RX.DIAG_IDS)
        sp = RX.RUN_DIR / "diag/score/score_summary.json"
        if sp.is_file():
            sc = RX.read_json(sp)
            checks["diag_score_records_768"] = sc.get("n_records") == 768 and sc.get("n_lead0_records") == 56
            checks["diag_score_ok"] = bool(sc.get("ok") and sc.get("anchor_s43_ok") and sc.get("ws10_crosscheck_ok") and sc.get("control_gate_ok"))
        else:
            checks["diag_score_present"] = False
        ok_tr = True
        for sid in ids:
            p = RX.RUN_DIR / "diag/aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json"
            if not p.is_file() or not RX.read_json(p).get("ok"):
                ok_tr = False; continue
            tr = RX.read_json(p)
            ok_tr = ok_tr and len(tr.get("arms", {})) == 7 and all(len(v["trajectories"]) == 2 for v in tr["arms"].values())
            ok_tr = ok_tr and bool(tr.get("trajectory_equivalence", {}).get("ok")) and tr["n_leads"] == 12
        checks["diag_trajectories_ok"] = ok_tr
    else:
        sp = RX.RUN_DIR / "formal/score/score_summary.json"
        if sp.is_file():
            sc = RX.read_json(sp)
            checks["formal_records_4032"] = sc.get("n_records") == 4032 and sc.get("n_lead0_records") == 672
            checks["formal_score_ok"] = bool(sc.get("ok") and sc.get("anchor_s43_ok") and sc.get("ws10_crosscheck_ok") and sc.get("anchor_cycles_ok"))
        else:
            checks["formal_score_present"] = False
        done = [RX.RUN_DIR / "formal/cycles" / f"cycle_{s}_DONE.json" for s in RX.FIXED_IDS]
        checks["formal_48_done_markers"] = all(p.is_file() and RX.read_json(p).get("ok") for p in done)
    checks["budget_within_cap"] = RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS + 1e-9
    checks["no_blocked_marker"] = RX.blocked_marker() is None
    doc = {"schema": "research_v2_r2_ext.selfcheck/1", "scope": a.scope, "checks": checks, "ok": all(checks.values()),
           "n_checks": len(checks), "budget": RX.budget_snapshot(), "at": RX.timestamp(), "code_sha256": RX.code_sha256()["sha256"], "lock_sha256": RX.sha_file(lock_p)}
    RX.atomic_json(a.out, doc)
    print("SELFCHECK", json.dumps({"ok": doc["ok"], "n_checks": len(checks), "failed": [k for k, v in checks.items() if not v]}), flush=True)
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
