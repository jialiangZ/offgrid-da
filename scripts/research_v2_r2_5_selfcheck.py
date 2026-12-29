#!/usr/bin/env python3
"""Research V2 · R2.5 CPU contract self-check (metadata/files/records; no GPU, no model, no target decode)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_5 import actions as AC  # noqa: E402
from offgrid_da.research_v2.r2_5 import analysis as AN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--lock", default=None)
    ap.add_argument("--scope", default="diag", choices=("diag", "formal")); a = ap.parse_args()
    RX.require_run_id(); checks = {}
    lock_p = Path(a.lock) if a.lock else (RX.RUN_DIR / "prereg/input_lock.json")
    lock = RX.read_json(lock_p)
    checks["lock_schema"] = lock.get("schema") == "research_v2_r2_5.input_lock/1"
    checks["lock_run_id"] = lock.get("run_id") == RX.RUN_ID
    checks["plan_sha"] = lock.get("plan_content_sha256") == RX.PLAN_CONTENT_SHA256 and RX.plan_checks()["ok"]
    checks["candidate_manifest_sha"] = lock.get("candidate_manifest_sha256") == RX.CANDIDATE_MANIFEST_SHA256
    checks["n_frames_60"] = len(lock.get("frames", {})) == 60
    checks["n_backgrounds_48"] = len(lock.get("backgrounds", {})) == 48
    checks["n_views_144"] = all(len(lock.get("views", {}).get(s, {})) == 48 for s in ("metar", "aircraft", "drifter"))
    checks["n_era5_4"] = len(lock.get("era5", {})) == 4
    tf = lock.get("targets_file", {}); tp = Path(tf.get("path", ""))
    checks["targets_240"] = bool(tp.is_file() and RX.sha_file(tp) == tf.get("sha256") and int(tf.get("n_rows", 0)) == 240)
    cov_p = RX.RUN_DIR / "prereg/target_coverage.json"; cov = RX.read_json(cov_p) if cov_p.is_file() else {}
    checks["target_coverage_ok"] = bool(cov.get("ok") and cov.get("n_targets") == 240 and cov.get("target_values_decoded") == 0)
    prot = RX.read_json(RX.RUN_DIR / "prereg/protocol.json") if (RX.RUN_DIR / "prereg/protocol.json").is_file() else {}
    checks["protocol_leads_24"] = prot.get("leads_h", {}).get("targets") == [0, 6, 12, 18, 24] and prot.get("leads_h", {}).get("main_forecast") == [6, 12, 18, 24]
    checks["protocol_budget_21600"] = prot.get("resource_budget", {}).get("gpu_seconds_total_new") == RX.BUDGET_GPU_SECONDS == 21600.0
    checks["protocol_actions_9"] = prot.get("actions", {}).get("order") == list(RX.ACTION_ORDER) and prot.get("actions", {}).get("v2_8_sensitivity") == list(RX.V2_ACTIONS)
    checks["target_isolation_policy"] = ("era5_target" in BX.PURPOSES["r25_eval_target"]["kinds"]
                                        and "era5_target" not in BX.PURPOSES["r25_da_context"]["kinds"]
                                        and "era5_target" not in BX.PURPOSES["r25_forecast_context"]["kinds"]
                                        and "frame" not in BX.PURPOSES["r25_eval_target"]["kinds"]
                                        and "metar_view" not in BX.PURPOSES["r25_forecast_context"]["kinds"])
    perm_p = RX.RUN_DIR / "prereg/permission_checks.json"
    checks["permission_checks_ok"] = bool(perm_p.is_file() and RX.read_json(perm_p).get("ok"))
    # action group masks checks
    checks["channel_groups_disjoint_complete"] = (len(AC.GROUP_U1) == 4 and len(AC.GROUP_U2) == 18 and len(AC.GROUP_U3) == 60
                                                  and set(AC.GROUP_U1) | set(AC.GROUP_U2) | set(AC.GROUP_U3) == set(__import__("offgrid_da.research_v2.r2.writeback", fromlist=["x"]).OUT_NAMES))
    checks["u2_all_pressure_ge_850"] = all(int(n.rsplit("_", 1)[1]) >= 850 for n in AC.GROUP_U2) and all(int(n.rsplit("_", 1)[1]) < 850 for n in AC.GROUP_U3)
    # binding refusal checks
    b_meta = BX.R25Binding("r25_metadata", lock=lock, run_dir=RX.RUN_DIR)
    def _refused(sid, kind, lead=None):
        try:
            b_meta.bind(sid, kind, lead=lead); return False
        except PermissionError:
            return True
    checks["refuse_sealed_2023"] = _refused("20230105T00Z", "background")
    checks["refuse_sealed_2022"] = _refused("20220105T00Z", "background")
    checks["refuse_noncohort"] = _refused("20210106T00Z", "background")
    checks["refuse_target_in_metadata"] = _refused("20210105T00Z", "era5_target", 6)
    checks["refuse_lead30"] = _refused("20210105T00Z", "era5_target", 30)
    # time semantics
    cfg = RX.cycle_by_id("20211205T18Z")
    checks["latest_target_24h"] = RX.lead_valid_utc("20211205T18Z", 24).strftime("%Y-%m-%dT%H:%M:%SZ") == RX.MAX_TARGET_UTC
    rec_ok = {"lead": "24", "lead_h": 24, "valid_utc": "2021-12-06T18:00:00Z", "target_valid_utc": "2021-12-06T18:00:00Z", "replicate": 1}
    checks["record_semantics_24h_ok"] = RX.record_time_semantics_ok(rec_ok, cfg)
    checks["record_semantics_wrong_lead_refused"] = not RX.record_time_semantics_ok({**rec_ok, "lead": "72", "lead_h": 72}, RX.cycle_by_id("20211205T18Z"))
    # action pure checks
    rng = np.random.default_rng(9)
    xb = rng.normal(size=(82, 121, 240)).astype(np.float32); nc = xb + rng.normal(scale=0.1, size=xb.shape).astype(np.float32); real = nc + rng.normal(scale=0.05, size=xb.shape).astype(np.float32)
    cand = AC.build_candidate_deltas(xb, nc, real)
    checks["action_endpoints_and_components_ok"] = bool(cand["checks"]["endpoint_tol_ok"] and cand["checks"]["d_component_identity_float64"])
    L1 = {"E1": 4.0, "E2": 1.0, "E6": 1.5, "E7": 1.2, "E8": 1.3, "E9": 1.4, "P3": 1.1}
    I = AN.interactions(L1)
    checks["interaction_algebra_ok"] = (abs(float(I["I1_E2_E6_E7"]) - ((4.0 - 1.0) - (4.0 - 1.5) - (4.0 - 1.2))) < 1e-12
                                       and abs(float(I["I2_P3_E6_E8"]) - ((4.0 - 1.1) - (4.0 - 1.5) - (4.0 - 1.3))) < 1e-12
                                       and abs(float(I["I3_E7_E8_E9"]) - ((4.0 - 1.2) - (4.0 - 1.3) - (4.0 - 1.4))) < 1e-12)
    # scope artifacts
    if a.scope == "diag":
        sp = RX.RUN_DIR / "diag/score/score_summary.json"
        if sp.is_file():
            sc = RX.read_json(sp)
            checks["diag_records_592"] = sc.get("n_records") == 592 and sc.get("n_main_records") == 336 and sc.get("n_extra_records") == 256
            checks["diag_lead0_168"] = sc.get("n_lead0_records") == 168
            checks["diag_score_ok"] = bool(sc.get("ok") and sc.get("ws10_crosscheck_ok") and sc.get("control_gate_ok") and sc.get("anchor_cycles_ok"))
            checks["diag_old_reuse_ok"] = bool(sc.get("old_reuse", {}).get("old_replay_reconciliation_ok"))
        else:
            checks["diag_score_present"] = False
        ok_tr = True
        for sid in RX.DIAG_IDS:
            p = RX.RUN_DIR / "diag/aifs" / f"cycle_{sid}" / f"trajectory_record_{sid}.json"
            if not p.is_file() or not RX.read_json(p).get("ok"):
                ok_tr = False; continue
            tr = RX.read_json(p)
            ok_tr = ok_tr and len(tr.get("arms", {})) == 21 and tr.get("n_leads") == 4
            ok_tr = ok_tr and all(arm in tr["arms"] for arm in RX.OLD_ARMS)
            ok_tr = ok_tr and all(len(tr["arms"][RX.action_arm(act, s)]["trajectories"]) == 2 for act in RX.NEW_ACTIONS for s in RX.SEEDS)
            ok_tr = ok_tr and bool(tr.get("zero_writeback_control", {}).get("state_zero_invariants", {}).get("all_bitwise_identical"))
        checks["diag_trajectories_ok"] = ok_tr
        thp = RX.RUN_DIR / "prereg/decision_thresholds.json"
        checks["thresholds_frozen"] = bool(thp.is_file() and RX.read_json(thp).get("delta_pct") == max(0.05, 2 * RX.read_json(thp).get("eta_pct", 0)))
    else:
        sp = RX.RUN_DIR / "formal/score/score_summary.json"
        if sp.is_file():
            sc = RX.read_json(sp)
            checks["formal_records_4032_lead0_2016"] = sc.get("n_records") == 4032 and sc.get("n_main_records") == 4032 and sc.get("n_lead0_records") == 2016 and sc.get("n_old_reused_main_records") == 1344 and sc.get("n_new_main_records") == 2688
            checks["formal_score_ok"] = bool(sc.get("ok") and sc.get("ws10_crosscheck_ok"))
            checks["formal_old_reuse_ok"] = bool(sc.get("old_reuse", {}).get("old_formal_summary_ok") and sc.get("old_reuse", {}).get("old_main_records_reused") == 1344)
        else:
            checks["formal_score_present"] = False
        done = [RX.RUN_DIR / "formal/cycles" / f"cycle_{s}_DONE.json" for s in RX.FIXED_IDS]
        checks["formal_48_done_markers"] = all(p.is_file() and RX.read_json(p).get("ok") for p in done)
        checks["thresholds_frozen"] = bool((RX.RUN_DIR / "prereg/decision_thresholds.json").is_file())
    checks["budget_within_cap"] = RX.gpu_seconds_used() <= RX.BUDGET_GPU_SECONDS + 1e-9
    checks["no_blocked_marker"] = RX.blocked_marker() is None
    doc = {"schema": "research_v2_r2_5.selfcheck/1", "scope": a.scope, "checks": checks, "ok": all(checks.values()),
           "n_checks": len(checks), "budget": RX.budget_snapshot(), "at": RX.timestamp(), "code_sha256": RX.code_sha256()["sha256"],
           "lock_sha256": RX.sha_file(lock_p)}
    RX.atomic_json(a.out, doc)
    print("SELFCHECK", json.dumps({"ok": doc["ok"], "n_checks": len(checks), "failed": [k for k, v in checks.items() if not v]}), flush=True)
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
