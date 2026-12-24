#!/usr/bin/env python3
"""Research V2 · R1a.4 · D4 — the unchanged R1a §7 gates, two-seed paired bootstrap, verdict and candidate manifest (plan §5).

    .venv/bin/python scripts/research_v2_r1a4_decide.py --recipe A0-CAL
    .venv/bin/python scripts/research_v2_r1a4_decide.py --recipe A0-HEAD

Per recipe: single-seed decisions (from d2_decision_s*.json / d3_decision_s*.json; NOT_RUN seeds are explicit), the two-seed
7-day circular paired bootstrap (5,000, seed 20261223, days keep four phases, shared indices, per-seed score recomputation then the
mean relative gain vs old-A; 3/14-day sensitivity; vs BG and vs A0 diagnostic), the verdict
R1A4_CANDIDATE_PASS | R1A4_MANUAL_REVIEW | R1A4_FAIL | R1A4_INCONCLUSIVE | R1A4_BLOCKED, and on PASS / MANUAL_REVIEW an immutable
candidate manifest with read-only weight copies (base A0 EMA SHA + α / head weights SHA).  Default NC, historical reports and the
old weights are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import r1a4 as X  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402


def load_recipe(recipe: str) -> dict:
    out = X.out_dir(); seeds = {}
    for s in (42, 43):
        if recipe == "A0-CAL":
            dp = out / f"d2_decision_s{s}.json"; rows_p = out / f"d2_cycle_sse_s{s}.jsonl"
        else:
            dp = out / f"d3_decision_s{s}.json"; rows_p = out / f"A0_HEAD_s{s}/d3_cycle_sse_selected.jsonl"
        if not dp.exists():
            seeds[s] = {"status": "NOT_RUN"}; continue
        dec = json.loads(dp.read_text()); seeds[s] = {"status": "RUN", "decision": dec, "rows": EV.read_jsonl(rows_p)}
    return {"recipe": recipe, "seeds": seeds}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--recipe", required=True, choices=("A0-CAL", "A0-HEAD")); a = ap.parse_args()
    R.ensure_run_root(); out = X.out_dir(); st = ST.decade_stats(); w, sd = st["weights"], st["std"]
    rp = load_recipe(a.recipe); s42, s43 = rp["seeds"][42], rp["seeds"][43]
    d42 = s42.get("decision"); v42 = d42["verdict"] if d42 else "NOT_RUN"
    boot = None; boot_a0 = None; verdict = None; reasons = []
    both_run = s42["status"] == "RUN" and s43["status"] == "RUN"
    if both_run:
        old = EV.old_a_reference(); new_rows = {42: s42["rows"], 43: s43["rows"]}; old_rows = {s: old[s]["per_cycle"] for s in (42, 43)}
        boot = EV.bootstrap_two_seed(new_rows, old_rows, w, sd)
        a0_rows = {s: [{**r, "sse": r["sse_a0"]} for r in new_rows[s]] for s in (42, 43)}
        boot_a0 = EV.bootstrap_two_seed(new_rows, a0_rows, w, sd)
        # per-seed physical RMSE tables, strata and paired differences (candidate vs old-A, vs A0, vs BG)
        table = {}
        for s in (42, 43):
            rows = new_rows[s]; s_c, n = EV.pooled(rows); s_a0, _ = EV.pooled(rows, key="sse_a0"); s_bg, _ = EV.pooled(rows, key="sse_bg"); den = EV.pooled_den(rows)
            s_o, _ = EV.pooled(old_rows[s], key="sse_physical"); mse_c, mse_a0, mse_o, mse_bg = s_c / den / sd ** 2, s_a0 / den / sd ** 2, s_o / den / sd ** 2, s_bg / den / sd ** 2
            tab = {"score": MT.score_from_sse(s_c, den, w, sd), "score_a0": MT.score_from_sse(s_a0, den, w, sd), "score_old_a": MT.score_from_sse(s_o, den, w, sd), "score_bg": MT.score_from_sse(s_bg, den, w, sd), "cycles": n, "den": den}
            tab["channels"] = {c: {"cand_rmse": float(np.sqrt(mse_c[i]) * sd[i]), "a0_rmse": float(np.sqrt(mse_a0[i]) * sd[i]), "old_a_rmse": float(np.sqrt(mse_o[i]) * sd[i]), "bg_rmse": float(np.sqrt(mse_bg[i]) * sd[i]),
                                   "unit": C.CHANNEL_UNITS[c], "diff_vs_old_a_pct": 100 * (np.sqrt(mse_c[i]) - np.sqrt(mse_o[i])) / np.sqrt(mse_o[i]), "diff_vs_a0_pct": 100 * (np.sqrt(mse_c[i]) - np.sqrt(mse_a0[i])) / np.sqrt(mse_a0[i]),
                                   "diff_vs_bg_pct": 100 * (np.sqrt(mse_c[i]) - np.sqrt(mse_bg[i])) / np.sqrt(mse_bg[i])} for i, c in enumerate(C.CHANNELS_SHORT)}
            strata = {}
            for k in ("land", "ocean", "high_terrain", "low_terrain"):
                s_k, n_k = EV.pooled(rows, stratum=k); s_k0, _ = EV.pooled(rows, key="sse_a0", stratum=k); s_ko, _ = EV.pooled(old_rows[s], key="sse_physical", stratum=k); d_k = EV.pooled_den(rows, stratum=k)
                m_k, m_k0, m_ko = s_k / d_k / sd ** 2, s_k0 / d_k / sd ** 2, s_ko / d_k / sd ** 2
                i2 = X.IDX["2t"]
                strata[k] = {"score": MT.score_from_sse(s_k, d_k, w, sd), "score_a0": MT.score_from_sse(s_k0, d_k, w, sd), "score_old_a": MT.score_from_sse(s_ko, d_k, w, sd),
                             "t2m_cand_rmse_K": float(np.sqrt(m_k[i2]) * sd[i2]), "t2m_a0_rmse_K": float(np.sqrt(m_k0[i2]) * sd[i2]), "t2m_old_a_rmse_K": float(np.sqrt(m_ko[i2]) * sd[i2])}
            for h in (0, 6, 12, 18):
                s_h, n_h = EV.pooled(rows, hours=(h,)); d_h = EV.pooled_den(rows, hours=(h,)); strata[f"phase_{h:02d}Z"] = {"score": MT.score_from_sse(s_h, d_h, w, sd), "n": n_h}
            for season, months in {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}.items():
                sub = [r for r in rows if r["month"] in months]; s_s, n_s = EV.pooled(sub); d_s = EV.pooled_den(sub); strata[season] = {"score": MT.score_from_sse(s_s, d_s, w, sd), "n": n_s}
            sub = [r for r in rows if r["hour"] in (6, 18)]; s_u, n_u = EV.pooled(sub, stratum="ocean"); s_u0, _ = EV.pooled(sub, key="sse_a0", stratum="ocean"); s_uo, _ = EV.pooled(old_rows[s], key="sse_physical", stratum="ocean", hours=(6, 18)); d_u = EV.pooled_den(rows, stratum="ocean", hours=(6, 18))
            m_u, m_u0, m_uo = s_u / d_u / sd ** 2, s_u0 / d_u / sd ** 2, s_uo / d_u / sd ** 2
            strata["ocean_x_06_18Z"] = {"n": n_u, **{f"{c}_rmse_{lab}": float(np.sqrt(m[i]) * sd[i]) for c, i in (("u10", 0), ("v10", 1)) for lab, m in (("cand", m_u), ("a0", m_u0), ("old_a", m_uo))}}
            ds = rp["seeds"][s]["decision"]
            table[str(s)] = {"summary": tab, "strata": strata, "decision": {k: ds.get(k) for k in ("verdict", "hard_failures", "manual_review_flags", "t2m", "identity_76_ok", "identity_ok")}}
        # verdict (plan §5.2)
        v43 = s43["decision"]["verdict"]
        identity_ok = bool(d42.get("identity_ok", d42.get("identity_76_ok")) and s43["decision"].get("identity_ok", s43["decision"].get("identity_76_ok")))
        stability = {str(s): (rp["seeds"][s]["decision"].get("r1a_gate", {}).get("stability") if a.recipe == "A0-HEAD" else "N/A (not iteratively trained)") for s in (42, 43)}
        if v42 == "PASS" and v43 == "PASS" and boot["pass"] and identity_ok:
            verdict = "R1A4_CANDIDATE_PASS"
        elif v42 in ("PASS", "MANUAL_REVIEW") and v43 in ("PASS", "MANUAL_REVIEW") and boot["pass"] and identity_ok:
            verdict = "R1A4_MANUAL_REVIEW"; reasons.append("pending group / adjacent-level review flags on a non-target channel (research side decides)")
        elif "INCONCLUSIVE" in (v42, v43) or (v42 == "PASS" and v43 == "PASS" and not boot["pass"]):
            verdict = "R1A4_INCONCLUSIVE"; reasons.append("stability / resampling interval inconclusive")
        else:
            verdict = "R1A4_FAIL"; reasons.append(f"single-seed gates: s42 {v42}, s43 {v43}")
        if a.recipe == "A0-CAL" and verdict == "R1A4_FAIL":
            reasons.append("D2 failed → D3 (A0-HEAD) authorised")
        decision = {"experiment_id": R.EXP_ID, "stage": "R1a.4 D4", "recipe": a.recipe, "decided_at": R.timestamp(), "git_head": R.git_head(), "single_seed": {str(s): {k: rp["seeds"][s]["decision"][k] for k in ("verdict", "score", "score_a0", "score_old_a", "score_bg", "hard_failures", "manual_review_flags", "t2m")} for s in (42, 43) if rp["seeds"][s]["status"] == "RUN"},
                    "not_run": [str(s) for s in (42, 43) if rp["seeds"][s]["status"] != "RUN"], "bootstrap_vs_old_a": boot, "bootstrap_vs_a0_diagnostic": {k: boot_a0[k] for k in ("r_point_vs_old_a", "ci95_vs_old_a", "ci95_per_seed_vs_old_a", "sensitivity_by_block_days")} if boot_a0 else None,
                    "identity_76_both_seeds": identity_ok, "stability": stability, "verdict": verdict, "reasons": reasons, "tables": table, "thresholds": R.THRESHOLDS, "t2m_hard_cap": X.T2M_HARD_CAP,
                    "limits": ["2021 is a reused development validation; intervals are temporal-sampling uncertainty only, not corrected for recipe / seed selection", "old-A is a 2018–2020 historical anchor, not a same-partition causal control", "relative-to-A0 intervals are diagnostic only (no new significance gate)"]}
    else:
        v43 = "NOT_RUN" if s43["status"] != "RUN" else s43["decision"]["verdict"]
        verdict = "R1A4_FAIL" if (s42["status"] == "RUN" and s42["decision"]["verdict"] in ("FAIL", "INCONCLUSIVE")) else "R1A4_BLOCKED"
        reasons.append(f"s42 {v42}; s43 {v43} (s43 only runs after s42 passes)")
        if s42["status"] == "RUN" and s42["decision"]["verdict"] == "INCONCLUSIVE":
            verdict = "R1A4_INCONCLUSIVE"
        decision = {"experiment_id": R.EXP_ID, "stage": "R1a.4 D4", "recipe": a.recipe, "decided_at": R.timestamp(), "git_head": R.git_head(), "single_seed": {str(s): {k: rp["seeds"][s]["decision"][k] for k in ("verdict", "score", "score_a0", "score_old_a", "score_bg", "hard_failures", "manual_review_flags", "t2m")} for s in (42, 43) if rp["seeds"][s]["status"] == "RUN"},
                    "not_run": [str(s) for s in (42, 43) if rp["seeds"][s]["status"] != "RUN"], "bootstrap_vs_old_a": None, "verdict": verdict, "reasons": reasons, "limits": ["two-seed bootstrap not computed: the s42 single-seed gate did not pass"]}
    # ---- candidate manifest (PASS / MANUAL_REVIEW only): immutable read-only copies
    cand_dir = out / "candidates"; cand_dir.mkdir(exist_ok=True)
    if verdict in ("R1A4_CANDIDATE_PASS", "R1A4_MANUAL_REVIEW"):
        entries = {}
        for s in (42, 43):
            d = rp["seeds"][s]["decision"]
            if a.recipe == "A0-CAL":
                src = out / f"scale_s{s}.json"; dst = cand_dir / f"A0-CAL_s{s}_scale.json"
            else:
                src = out / f"A0_HEAD_s{s}/best.pt"; dst = cand_dir / f"A0-HEAD_s{s}_ema_best_head.pt"
            shutil.copy2(src, dst); os.chmod(dst, 0o444); sha = R.sha256_file(dst)
            entries[str(s)] = {"file": str(dst), "sha256": sha, "bytes": dst.stat().st_size, "base_a0_ema_sha256": X.A0_BEST[s]["sha256"], "wrapper": a.recipe,
                               "alphas" if a.recipe == "A0-CAL" else "head_sha256": d.get("alphas") if a.recipe == "A0-CAL" else d.get("head_sha256_best"),
                               "best_step": d.get("best_step"), "score": d["score"], "t2m_rmse": d["t2m"]["rmse"], "verdict": d["verdict"], "identity_76_ok": d.get("identity_ok", d.get("identity_76_ok")),
                               "reload_ok": d.get("identity_tests", {}).get("reload_bitwise_all82") if a.recipe == "A0-CAL" else d.get("reload_reproduces_best")}
        manifest = {"experiment_id": R.EXP_ID, "frozen_at": R.timestamp(), "git_head": R.git_head(), "verdict": verdict, "recipe": a.recipe, "wrapper": a.recipe, "candidates": entries,
                    "normalisation": {"state_stats_sha256": st["state_stats_sha256"], "loss_weights_sha256": st["loss_weights_sha256"], "static_npz_sha256": R.FROZEN["static_npz_sha256"], "static_standardized_sha256": json.loads((C.ROOT / R.FROZEN["phase1a_static_standardization"]).read_text())["standardized_sha256"]},
                    "model": "ArchesStyleNC d=96/192 heads 4/8 3/3/3 mlp 4 (4,209,880 params; frozen A0 EMA base) + " + ("three residual scales (A0-CAL)" if a.recipe == "A0-CAL" else "six Linear(96,4) patch heads (2,328 params, A0-HEAD)"),
                    "training_data": "nc_train 2008–2017 (14,612) via signed ResearchBinding research_nc_fit; calibration IDs sha " + str(X.ids_sha(X.calibration_ids())) if a.recipe == "A0-CAL" else "nc_train 2008–2017 one pass; order sha in head_config.json",
                    "targets": X.TARGETS, "non_targets_bitwise_copy": X.NON_TARGETS, "decision": {k: decision[k] for k in ("single_seed", "bootstrap_vs_old_a", "identity_76_both_seeds", "reasons")}, "code_sha256": R.research_code_sha256()["sha256"],
                    "status": "CANDIDATE (not the default production NC; no downstream config changed; DA / R1b not started; research-side independent review pending)"}
        mp = cand_dir / f"candidate_manifest_{a.recipe}.json"; R.atomic_json(mp, manifest); os.chmod(mp, 0o444); decision["candidate_manifest"] = str(mp)
    R.atomic_json(out / f"d4_decision_{a.recipe}.json", decision)
    R.set_state({"R1A4_CANDIDATE_PASS": "R1A4_CANDIDATE_PASS", "R1A4_MANUAL_REVIEW": "R1A4_MANUAL_REVIEW", "R1A4_FAIL": "R1A4_FAIL", "R1A4_INCONCLUSIVE": "R1A4_INCONCLUSIVE", "R1A4_BLOCKED": "R1A4_BLOCKED"}[verdict] if not (a.recipe == "A0-CAL" and verdict == "R1A4_FAIL") else "R1A4_D2_DONE",
                 d4_recipe=a.recipe, verdict=verdict, reasons=reasons)
    print(json.dumps({"recipe": a.recipe, "verdict": verdict, "reasons": reasons, "single_seed": decision["single_seed"], "bootstrap_vs_old_a": {k: boot[k] for k in ("r_point_vs_old_a", "ci95_vs_old_a", "r_point_vs_bg", "ci95_vs_bg", "pass", "sensitivity_by_block_days")} if boot else None,
                      "bootstrap_vs_a0": {k: boot_a0[k] for k in ("r_point_vs_old_a", "ci95_vs_old_a")} if boot_a0 else None, "candidate_manifest": decision.get("candidate_manifest")}, indent=1, default=str))
    return 0 if verdict in ("R1A4_CANDIDATE_PASS", "R1A4_MANUAL_REVIEW") else 1


if __name__ == "__main__":
    sys.exit(main())
