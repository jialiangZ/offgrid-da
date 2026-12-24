#!/usr/bin/env python3
"""Research V2 · R1a.3 — pre-registered decisions (plan §7).  Pure post-processing of the per-cycle SSE records (no training, no scoring of 2022/2023).

    .venv/bin/python scripts/research_v2_r1a_decide.py gate --recipe A0 --seed 42     # single-seed gate after a finished run (drives the A0 → A1 → s43 order)
    .venv/bin/python scripts/research_v2_r1a_decide.py final --recipe A0              # two-seed confirmation (s42 + s43) + 7-day bootstrap + candidate freeze on PASS
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import evaluate as EV  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402


def _gate(recipe: str, seed: int) -> dict:
    stats = ST.decade_stats(); old = EV.old_a_reference(); new = EV.load_result(recipe, seed)
    g = EV.single_seed_gate(new, old[seed]["per_cycle"], stats, recipe, seed)
    g["best_pt_sha256"] = new["best_sha"]; g["old_a_reference_record"] = old["record"]["seeds"][str(seed)]
    g["fit_gap"] = {"fit192_score_at_best": None, "val_score": g["score"]}
    best = min((h for h in new["validation"] if h["step"] > 0), key=lambda h: (h["score"], h["step"]), default=None)
    if best:
        g["fit_gap"] = {"fit192_score_at_best": best["fit192_score"], "fit192_score_raw": best["fit192_score_raw"], "val_score": best["score"], "val_score_raw": best["score_raw"],
                        "gap_sqrt_fit_minus_val": float(np.sqrt(best["fit192_score"] ** 2) - best["score"]), "note": "train-fit side on the fixed 192 training cycles under the same EMA weights; a gap may also reflect decade climate differences, not proven over-fitting"}
    return g


def cmd_gate(a) -> int:
    R.ensure_run_root(); g = _gate(a.recipe, a.seed)
    p = R.RUN_DIR / "r1a" / f"decision_{a.recipe}_s{a.seed}.json"; R.atomic_json(p, g)
    nxt = {"A0": ("PASS → A* s43 with recipe A0", "FAIL → A1 s42 allowed (scientific failure only; engineering failures are repaired first)"), "A1": ("PASS → A* s43 with recipe A1", "FAIL → stop (no s43, no further seeds)")}
    if g["verdict"] == "PASS":
        R.set_state("A0_s42" if a.recipe == "A0" else "optional_A1_s42", gate=f"{a.recipe}_s{a.seed}=PASS", next=f"A*_s43 recipe {a.recipe}")
    elif g["verdict"] == "FAIL":
        R.set_state("A0_s42" if a.recipe == "A0" else "optional_A1_s42", gate=f"{a.recipe}_s{a.seed}=FAIL", next="A1_s42" if a.recipe == "A0" else "STOP")
    else:
        R.set_state("MANUAL_REVIEW" if g["verdict"] == "MANUAL_REVIEW" else "INCONCLUSIVE", gate=f"{a.recipe}_s{a.seed}={g['verdict']}", next="stop and report")
    print(json.dumps({"recipe": a.recipe, "seed": a.seed, "verdict": g["verdict"], "score": g["score"], "score_old_a": g["score_old_a"], "score_bg": g["score_bg"], "hard_failures": g["hard_failures"],
                      "manual_review_flags": g["manual_review_flags"], "vs_bg_pct": g["checks"]["vs_bg"], "vs_old_a_pct": g["checks"]["vs_old_a"], "wind": {k: {kk: v[kk] for kk in ("degradation_vs_old_a_pct", "degradation_vs_bg_pct", "ok")} for k, v in g["checks"]["wind_and_surface"].items()},
                      "ocean_06_18": {k: {kk: v[kk] for kk in ("degradation_vs_old_a_pct", "degradation_vs_bg_pct", "ok")} for k, v in g["checks"]["ocean_06_18_wind"].items()}, "stability": g["checks"]["stability"], "reload_ok": g["checks"]["reload"]["ok"]}, indent=1, default=str))
    return 0 if g["verdict"] == "PASS" else 1


def cmd_final(a) -> int:
    R.ensure_run_root(); stats = ST.decade_stats(); old = EV.old_a_reference()
    gates = {s: _gate(a.recipe, s) for s in (42, 43)}
    new_rows = {s: EV.load_result(a.recipe, s)["per_cycle"] for s in (42, 43)}; old_rows = {s: old[s]["per_cycle"] for s in (42, 43)}
    boot = EV.bootstrap_two_seed(new_rows, old_rows, stats["weights"], stats["std"])
    both = all(gates[s]["verdict"] == "PASS" for s in (42, 43))
    if not both:
        verdict = "MANUAL_REVIEW" if any(gates[s]["verdict"] == "MANUAL_REVIEW" for s in (42, 43)) else ("INCONCLUSIVE" if any(gates[s]["verdict"] == "INCONCLUSIVE" for s in (42, 43)) else "R1A_FAIL")   # scientific FAIL of the s42 gate → stop and report (plan §6.2 / §7)
    else:
        verdict = "R1A_CANDIDATE_PASS" if boot["pass"] else "INCONCLUSIVE"
    # strata / guard tables for the report (per seed + mean), and physical RMSE per channel
    tables = {}
    for s in (42, 43):
        rows = new_rows[s]; w, std = stats["weights"], stats["std"]; sse, n = EV.pooled(rows); den = EV.pooled_den(rows)
        mse_n = sse / den / std ** 2; tables[str(s)] = {"score": MT.score_from_sse(sse, den, w, std), "physical_rmse_by_channel": {c: float(np.sqrt(mse_n[i]) * std[i]) for i, c in enumerate(MT.C.CHANNELS_SHORT)},
                                                         "group_rmse_normalized": MT.group_table(mse_n, w), "score2_shares": {g: float((mse_n[ix] * w[ix]).sum()) for g, ix in MT.GROUPS}}
        by_phase = {}
        for h in (0, 6, 12, 18):
            s_, n_ = EV.pooled(rows, hours=(h,)); d_ = EV.pooled_den(rows, hours=(h,)); by_phase[str(h)] = {"score": MT.score_from_sse(s_, d_, w, std), "n": n_}
        by_season = {}
        for season in ("DJF", "MAM", "JJA", "SON"):
            months = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}[season]
            sub = [r for r in rows if r["month"] in months]; s_, n_ = EV.pooled(sub); d_ = EV.pooled_den(sub); by_season[season] = {"score": MT.score_from_sse(s_, d_, w, std), "n": n_}
        strata = {}
        for k in ("land", "ocean", "high_terrain", "low_terrain"):
            s_, n_ = EV.pooled(rows, stratum=k); d_ = EV.pooled_den(rows, stratum=k); mse_ = s_ / d_ / std ** 2
            strata[k] = {"score": MT.score_from_sse(s_, d_, w, std), "n": n_, **{f"{c}_rmse": float(np.sqrt(mse_[i]) * std[i]) for i, c in enumerate(("10u", "10v", "2t", "msl"))}}
        tables[str(s)].update({"by_phase": by_phase, "by_season": by_season, "by_stratum": strata})
    decision = {"experiment_id": R.EXP_ID, "decided_at": R.timestamp(), "git_head": R.git_head(), "recipe": a.recipe, "single_seed_gates": {str(s): {k: gates[s][k] for k in ("verdict", "score", "score_old_a", "score_bg", "hard_failures", "manual_review_flags", "best_pt_sha256")} for s in (42, 43)},
                "bootstrap": boot, "verdict": verdict, "tables": tables, "thresholds": R.THRESHOLDS,
                "limits": ["2021 is a reused development validation (model selection in Phase 1A); intervals are temporal-sampling uncertainty only — not corrected for model / recipe / seed selection", "old A was trained on 2018–2020 (different partition): a practical historical anchor, not a same-partition causal control",
                           "decade training vs the old period is not an equal training condition; no causal exclusion claimed for all variables", "no 2022 / 2023 used; S not retrained"]}
    R.atomic_json(R.RUN_DIR / "r1a/r1a_decision.json", decision)
    if verdict == "R1A_CANDIDATE_PASS":
        manifest = EV.candidate_freeze(a.recipe, decision, boot, stats, gates); decision["candidate_manifest"] = str(R.RUN_DIR / "r1a/candidates/candidate_manifest.json")
        R.atomic_json(R.RUN_DIR / "r1a/r1a_decision.json", decision); R.set_state("R1A_CANDIDATE_PASS", recipe=a.recipe)
    else:
        decision["weights_retained"] = {f"{r_.name}": R.sha256_file(r_ / "best.pt") for r_ in sorted((R.RUN_DIR / "r1a").glob("*_s4[23]")) if "attempt" not in r_.name and (r_ / "best.pt").exists()}
        decision["next_steps"] = "STOP: both recipes failed the s42 single-seed gate (A0: T2M +0.855 % vs old-A; A1: +0.027 % vs old-A < 0.1 % and T2M +0.995 %); s43 runs not used; no further seeds; candidate not frozen; old and new weights retained; report to the research side"
        R.atomic_json(R.RUN_DIR / "r1a/r1a_decision.json", decision); R.set_state(verdict, recipe=a.recipe, reason="see r1a/r1a_decision.json")
    print(json.dumps({"verdict": verdict, "gates": {str(s): gates[s]["verdict"] for s in (42, 43)}, "r_point_vs_old_a": boot["r_point_vs_old_a"], "ci95_vs_old_a": boot["ci95_vs_old_a"], "r_point_vs_bg": boot["r_point_vs_bg"],
                      "ci95_vs_bg": boot["ci95_vs_bg"], "sensitivity": boot["sensitivity_by_block_days"]}, indent=1))
    return 0 if verdict == "R1A_CANDIDATE_PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate"); g.add_argument("--recipe", required=True, choices=("A0", "A1")); g.add_argument("--seed", type=int, required=True)
    f = sub.add_parser("final"); f.add_argument("--recipe", required=True, choices=("A0", "A1")); a = ap.parse_args()
    return {"gate": cmd_gate, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
