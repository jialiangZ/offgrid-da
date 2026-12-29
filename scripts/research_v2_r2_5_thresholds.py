#!/usr/bin/env python3
"""R2.5: compute eta and freeze delta = max(0.05, 2*eta) BEFORE formal scoring.

eta = max over four diagnostic dates, two seeds, all 9 actions, +6h global T2M same-state
repeat absolute relative RMSE difference (%).  Old arms E1/E2 use frozen R2-ext diag rep1/rep2
records; new actions use the new R2.5 diag rep1/rep2.  Saves per action/lead repeat changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2.r2_5 import common as RX  # noqa: E402
from offgrid_da.research_v2.r2_5 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r2_5 import analysis as A  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); a = ap.parse_args()
    RX.require_run_id()
    lock_path = RX.RUN_DIR / "prereg/input_lock.json"; lock = RX.read_json(lock_path)
    out = Path(a.out) if a.out else (RX.RUN_DIR / "prereg")
    diag_sum_p = RX.RUN_DIR / "diag/score/score_summary.json"
    if not diag_sum_p.is_file() or not RX.read_json(diag_sum_p).get("ok"):
        raise SystemExit("diag score summary missing or not ok; cannot freeze thresholds")
    dsum = RX.read_json(diag_sum_p)
    # old replay reconciliation gate
    recon_p = RX.RUN_DIR / "diag/score/old_replay_reconciliation.json"
    if not recon_p.is_file() or not RX.read_json(recon_p).get("ok"):
        raise SystemExit("diag old replay reconciliation missing or failed; old arms not reusable")
    binding = BX.R25Binding("r25_eval_target", lock=lock, run_dir=RX.RUN_DIR)
    old_bytes = binding.frozen_bytes("r2ext_diag_records")
    old_recs = [json.loads(l) for l in old_bytes.decode().splitlines() if l.strip()]
    old_recs = [r for r in old_recs if r["sample_id"] in set(RX.DIAG_IDS) and int(r.get("replicate", 1)) in (1, 2) and "lead_h" in r]
    new_recs = RX.read_jsonl(RX.RUN_DIR / "diag/score/records_diag.jsonl")
    new_recs = [r for r in new_recs if r["sample_id"] in set(RX.DIAG_IDS) and int(r.get("replicate", 1)) in (1, 2) and "lead_h" in r and r["role"] in ("main", "diag_rep2")]
    stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]
    den = 4 * float(MT.DEN_UNIT)
    ids = list(RX.DIAG_IDS)

    def metric_value(recs, sid, arm, rep, lead, metric):
        rows = [r for r in recs if r["sample_id"] == sid and r["arm"] == arm and int(r["replicate"]) == rep and int(r["lead_h"]) == int(lead)]
        if len(rows) != 1:
            return None
        r = rows[0]
        sse = np.asarray(r["sse"], dtype=np.float64); ws = float(r["sse_extra"]["ws10"])
        return A.metric_rmse(metric, sse, ws, den, weights, std)

    def pooled_metric(recs, arm, rep, lead, metric):
        vals_sse = []; vals_ws = []
        for sid in ids:
            rows = [r for r in recs if r["sample_id"] == sid and r["arm"] == arm and int(r["replicate"]) == rep and int(r["lead_h"]) == int(lead)]
            if len(rows) != 1:
                return None
            vals_sse.append(np.asarray(rows[0]["sse"], dtype=np.float64)); vals_ws.append(float(rows[0]["sse_extra"]["ws10"]))
        return A.metric_rmse(metric, np.sum(vals_sse, axis=0), float(np.sum(vals_ws)), den, weights, std)

    rows = []; eta_pairs = []
    # action -> arm and record source
    for action in RX.ACTION_ORDER:
        for seed in RX.SEEDS:
            arm = RX.action_arm(action, seed)
            old = action in ("E1", "E2")
            src_recs = old_recs if old else new_recs
            old_arm = ("NC" if action == "E1" else "REAL") + str(seed)
            arm_key = old_arm if old else arm
            for lead in RX.LEADS_FORECAST:
                for metric in RX.ALL_METRICS:
                    v1 = pooled_metric(src_recs, arm_key, 1, lead, metric)
                    v2 = pooled_metric(src_recs, arm_key, 2, lead, metric)
                    if v1 is None or v2 is None:
                        raise SystemExit(f"repeat record missing action={action} seed={seed} lead={lead} metric={metric}")
                    rd = abs(100.0 * (v2 - v1) / v1)
                    rows.append({"action": action, "seed": seed, "arm_source": arm_key, "source": "old_r2ext_diag" if old else "r25_new_diag",
                                 "lead_h": int(lead), "metric": metric, "rep1_rmse": v1, "rep2_rmse": v2,
                                 "abs_rel_diff_pct": rd})
                    if lead == 6 and metric == "T2M":
                        eta_pairs.append({"action": action, "seed": seed, "source": "old_r2ext_diag" if old else "r25_new_diag",
                                          "rep1_rmse": v1, "rep2_rmse": v2, "abs_rel_diff_pct": rd})
    df = pd.DataFrame(rows)
    df.to_csv(out / "diag_repeat_noise_by_action_lead.csv", index=False)
    eta = float(max(p["abs_rel_diff_pct"] for p in eta_pairs))
    th = A.delta_threshold(eta)
    th.update({"schema": "research_v2_r2_5.decision_thresholds/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID,
               "frozen_at": RX.timestamp(), "frozen_before_formal_scoring": True,
               "eta_definition": "max over 4 diagnostic dates, 2 seeds, all 9 actions, +6h global T2M same-state repeat abs relative RMSE diff (%)",
               "eta_pairs": eta_pairs, "delta_rule": "delta = max(0.05 percentage points, 2*eta)",
               "near_noise_tie_rule": "per-cycle +6h global T2M: >=2 actions within eta% relative RMSE of per-cycle best",
               "sources": {"old_actions_E1_E2": "frozen R2-ext diag rep1/rep2 records", "new_actions_E4_E5_E6_E7_E8_E9_P3": "new R2.5 diag rep1/rep2 records"},
               "diag_score_summary_sha256": RX.sha_file(diag_sum_p), "old_replay_reconciliation_sha256": RX.sha_file(recon_p),
               "diag_repeat_noise_csv_sha256": RX.sha_file(out / "diag_repeat_noise_by_action_lead.csv"),
               "git_head": RX.git_head(), "code_sha256": RX.code_sha256()["sha256"]})
    RX.atomic_json(out / "decision_thresholds.json", th)
    RX.set_state("R25_DIAG_PASSED", diag_score_summary_sha256=RX.sha_file(diag_sum_p), thresholds_sha256=RX.sha_file(out / "decision_thresholds.json"),
                 eta_pct=eta, delta_pct=th["delta_pct"])
    RX.ledger_add("note", stage="R25-B1-thresholds-frozen", eta_pct=eta, delta_pct=th["delta_pct"],
                  thresholds_sha256=RX.sha_file(out / "decision_thresholds.json"))
    print("THRESHOLDS_FROZEN", json.dumps({"eta_pct": eta, "delta_pct": th["delta_pct"], "max_pair": max(eta_pairs, key=lambda p: p["abs_rel_diff_pct"])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
