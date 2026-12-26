#!/usr/bin/env python3
"""Research V2 · R1b-fix · WB2-style seven-metric supplement (docs/AI4DA_EVALUATION_METRICS.md §4) — a READ-ONLY CPU post-processing of the
saved F3 full scoring (f3/final_s42.json + f3/final_s42.jsonl; 1,460 cycles × 6 arms, seed 42, data year 2021).  Zero GPU, no model forward,
no raw weather / observation value, no write inside the run root, no historical artefact changed (the preregistered decide() is not re-run).

    .venv/bin/python scripts/research_v2_r1b_fix_wb2.py --out outputs/research_v2_r1b_fix_wb2_metrics/<UTC>          # CPU only

Steps: verify the input SHA256 against the ledger's ``F3-decide-start`` record and the committed rev6 small copies → align the per-cycle
records (the decide() contract: 1,460 sorted unique IDs of 2021, 365 days × 4 phases, one denominator per cycle) → Z500 / T850 / T2M / MSLP /
Q700 / WV850 physical RMSE per arm from two independent paths that must agree → WS10 status (NOT_COMPUTABLE_FROM_SAVED_SSE unless the evaluation
pass saved a per-point speed-modulus SSE) → the J bootstrap of bootstrap_summary.json reproduced with the SAME day blocks (seed 20261223,
5,000 draws, 7-day circular blocks; 3 / 14-day and Bonferroni 97.5 % sensitivity) → per-metric REAL vs META / REAL vs NC / META vs NC / vs BG
gains with paired 95 % CI on those blocks → CSV / JSON + MANIFEST in a NEW directory.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

T0 = time.time()
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2.r1b import common as X  # noqa: E402

ARMS = ("bg", "nc", "META_ema", "META_raw", "REAL_ema", "REAL_raw")
PAIRS = {"REAL_vs_META": ("REAL_ema", "META_ema"), "REAL_vs_NC": ("REAL_ema", "nc"), "META_vs_NC": ("META_ema", "nc"), "REAL_vs_BG": ("REAL_ema", "bg"), "NC_vs_BG": ("nc", "bg")}
J_PAIRS = ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC", "REAL_vs_BG")                       # exactly the four decide() pairs
N_CYCLES, YEAR, N_DAYS = 1460, 2021, 365
REV6 = ROOT / "docs/experiment_logs/research_v2_r1b_fix_tables/rev6"
COMPONENT_DIAG = {"U10": "10u", "V10": "10v"}                                                 # component diagnostics kept alongside WS10 (never reported as WS10)


def ledger_inputs(run_root: Path) -> dict:
    """The input SHA256 the preregistered decide() recorded at its start (ledger event ``F3-decide-start``) — an independent SHA source."""
    ev = [json.loads(l) for l in (run_root / "ledger" / "events.jsonl").read_text().splitlines() if l.strip()]
    starts = [e for e in ev if e.get("stage") == "F3-decide-start"]
    if not starts:
        raise SystemExit("no F3-decide-start ledger event: the decide() inputs cannot be verified")
    return starts[-1]["inputs"]


def ws10_evidence(fin: dict, per: list[dict], run_root: Path) -> dict:
    """What the saved artefacts contain that could serve WS10: nothing but the 10u / 10v component SSE (summary, per-cycle, strata, neighbourhood,
    held-out station values); no per-point speed-modulus SSE and no paired U / V grid.  The F1 replay dumps hold station-level bilinear values only."""
    txt = json.dumps(fin)
    held = run_root / "f3" / "heldout_s42.json"
    held_keys = sorted(json.loads(held.read_text())["all"].keys()) if held.exists() else []
    rec = per[0]
    npz = sorted((run_root / "f1" / "replay_partial").glob("*.npz")) if (run_root / "f1" / "replay_partial").exists() else []
    npz_keys = sorted(np.load(npz[0]).files) if npz else []
    return {"summary_keys": sorted(fin.keys()), "per_cycle_record_keys": sorted(rec.keys()), "per_cycle_arms": sorted(rec["sse"].keys()),
            "per_cycle_sse_length": len(rec["sse"]["nc"]), "neighbourhood_labels": sorted(fin["neighbourhood"]["metar"].keys()),
            "heldout_variables_arms": held_keys,
            "speed_modulus_mentions_in_summary": len(re.findall(r"ws10|wind_speed|speed_sse|\bspeed\b", txt, flags=re.I)),
            "f1_replay_npz": {"n_files": len(npz), "keys_of_first": npz_keys, "grid_fields_present": any(k in npz_keys for k in ("u10", "v10", "10u", "10v", "fields", "grid"))},
            "saved_wind_speed_sse": False, "saved_paired_uv_grids": False}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", default=str(ROOT / "outputs/research_v2_r1b_fix/20261225T072101Z"))
    ap.add_argument("--out", required=True, help="NEW output directory outside the run root (an existing non-empty directory is refused)")
    a = ap.parse_args()
    run_root, out = Path(a.run_root).resolve(), Path(a.out).resolve()
    if out == run_root or run_root in out.parents:
        raise SystemExit("refusing to write inside the run root")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite a non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    # ------------------------------------------------------------------ inputs and their SHA256 (three independent sources)
    rels = ("f3/final_s42.json", "f3/final_s42.jsonl", "f3/bootstrap_summary.json", "f3/decision.json", "f3/metrics_by_channel.csv", "f3/heldout_s42.json")
    sha = {r: R.sha256_file(run_root / r) for r in rels}; size = {r: (run_root / r).stat().st_size for r in rels}
    ledger = ledger_inputs(run_root); man = json.loads((REV6 / "MANIFEST.json").read_text())
    small = {n: R.sha256_file(REV6 / n) for n in ("bootstrap_summary.json", "decision.json", "metrics_by_channel.csv")}
    checks = {"ledger_F3_decide_start_sha256": {r: sha[r] == ledger.get(r) for r in ("f3/final_s42.json", "f3/final_s42.jsonl", "f3/heldout_s42.json")},
              "rev6_manifest_hdd_only_sha256": {r: sha[r] == man["hdd_only"][r]["sha256"] for r in ("f3/final_s42.jsonl",)},
              "rev6_small_copies_byte_identical": {n: small[n] == sha[f"f3/{n}"] for n in small},
              "rev6_manifest_small_copies_sha256": {n: man["small_copies"][n] == small[n] for n in ("bootstrap_summary.json", "decision.json", "metrics_by_channel.csv")},
              "decision_json_sha256_matches_rev6_manifest": {"f3/decision.json": sha["f3/decision.json"] == man["small_copies"]["decision.json"]}}
    bad = [f"{g}:{k}" for g, d in checks.items() for k, v in d.items() if v is not True]
    if bad:
        raise SystemExit(f"input SHA256 verification failed: {bad}")
    fin = json.loads((run_root / "f3/final_s42.json").read_text()); per = [json.loads(l) for l in (run_root / "f3/final_s42.jsonl").read_text().splitlines() if l.strip()]
    boot_sum = json.loads((run_root / "f3/bootstrap_summary.json").read_text()); dec = json.loads((run_root / "f3/decision.json").read_text())
    if not (fin["seed"] == 42 and fin["cycles"] == N_CYCLES and fin["limit"] is None and fin["stand_in"] is False and dec["verdict"] == "R1BFIX_PASS_S42"):
        raise SystemExit("not the formal full F3 scoring of the R1BFIX_PASS_S42 decision")
    # ------------------------------------------------------------------ alignment + the seven table (two paths per metric)
    H = W.headline_from_records(fin, per, ARMS, N_CYCLES, MT.DEN_UNIT, YEAR)
    ids, days, sse, table = H["ids"], H["days"], H["sse"], H["table"]
    per_day = np.bincount(days, minlength=N_DAYS)
    if not (len(per_day) == N_DAYS and (per_day == 4).all() and int(days.max()) + 1 == N_DAYS):
        raise SystemExit("the 2021 calendar is not 365 days × 4 phases")
    hours = np.asarray([r["hour"] for r in sorted(per, key=lambda r: r["sample_id"])], dtype=np.int64)
    phases_ok = bool(sorted(set(hours.tolist())) == [0, 6, 12, 18] and all(len(set(hours[days == d].tolist())) == 4 for d in range(N_DAYS)))
    # ------------------------------------------------------------------ the SAME day blocks as decide()
    boot = dict(X.R1BFIX["boot"]); boot["sensitivity_blocks"] = tuple(boot["sensitivity_blocks"])
    if boot != {"n": 5000, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)}:
        raise SystemExit(f"the frozen bootstrap parameters changed: {boot!r}")
    res = {L: W.circular_block_resamples(N_DAYS, L, np.random.default_rng(boot["seed"]), boot["n"]) for L in (boot["block_days"], *boot["sensitivity_blocks"])}
    idxs = {L: W.index_sets(days, N_DAYS, res[L]) for L in res}
    stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]
    J = {k: MT.score_from_sse(sse[k].sum(0), N_CYCLES * MT.DEN_UNIT, w, sd) for k in ARMS}
    j_point = {"max_abs_diff_vs_decision_J": max(abs(J[k] - dec["J"][k]) for k in ARMS)}
    j_repro = {}
    for key, L, pairs, (lo, hi) in (("block_7d", 7, J_PAIRS, (2.5, 97.5)), ("block_3d", 3, J_PAIRS, (2.5, 97.5)), ("block_14d", 14, J_PAIRS, (2.5, 97.5)), ("bonferroni_97p5", 7, ("REAL_vs_META", "REAL_vs_NC"), (1.25, 98.75))):
        for p in pairs:
            na, rf = PAIRS[p]; mine = W.summarize(W.j_gain_series(sse[na], sse[rf], idxs[L], MT.DEN_UNIT, w, sd), lo, hi); ref = boot_sum["bootstrap"][key][p]
            j_repro[f"{key}:{p}"] = {"recomputed": mine, "bootstrap_summary": {f: ref[f] for f in ("mean", "lo", "hi", "frac_le_0", "n")}, "abs_diff": {f: abs(mine[f] - ref[f]) for f in ("mean", "lo", "hi", "frac_le_0")}}
    j_max = max(v for d in j_repro.values() for v in d["abs_diff"].values())
    if j_max > 1e-9 or j_point["max_abs_diff_vs_decision_J"] > 1e-12:
        raise SystemExit(f"the day blocks / J path do not reproduce decide(): max diff {j_max!r}, point {j_point!r}")
    # ------------------------------------------------------------------ per-metric paired gains on those blocks
    gains, rows_g = {}, []
    for m, row in table.items():
        if row["status"] != "COMPUTED":
            continue
        chs = row["channels"]; g = {"unit": row["unit"]}
        g["point_pct"] = {p: W.gain_pct(row["rmse"][na], row["rmse"][rf]) for p, (na, rf) in PAIRS.items()}
        for L in (boot["block_days"], *boot["sensitivity_blocks"]):
            g[f"block_{L}d"] = {p: W.summarize(W.metric_gain_series(sse[na], sse[rf], idxs[L], MT.DEN_UNIT, chs)) for p, (na, rf) in PAIRS.items()}
        g["bonferroni_97p5"] = {p: W.summarize(W.metric_gain_series(sse[na], sse[rf], idxs[boot["block_days"]], MT.DEN_UNIT, chs), 1.25, 98.75) for p in ("REAL_vs_META", "REAL_vs_NC")}
        gains[m] = g
        for p in PAIRS:
            b7, b3, b14 = g["block_7d"][p], g["block_3d"][p], g["block_14d"][p]
            rows_g.append({"metric": m, "unit": row["unit"], "comparison": p, "rmse_new": row["rmse"][PAIRS[p][0]], "rmse_ref": row["rmse"][PAIRS[p][1]], "gain_pct": g["point_pct"][p],
                           "ci95_lo": b7["lo"], "ci95_hi": b7["hi"], "boot_mean": b7["mean"], "frac_le_0": b7["frac_le_0"], "n_boot": b7["n"], "block_days": boot["block_days"],
                           "ci95_lo_3d": b3["lo"], "ci95_hi_3d": b3["hi"], "ci95_lo_14d": b14["lo"], "ci95_hi_14d": b14["hi"],
                           "ci97p5_lo_bonferroni2": g["bonferroni_97p5"][p]["lo"] if p in g["bonferroni_97p5"] else None, "ci97p5_hi_bonferroni2": g["bonferroni_97p5"][p]["hi"] if p in g["bonferroni_97p5"] else None})
    rows_r = []
    for m, row in table.items():
        du, df = W.DISPLAY[m]
        for k in ARMS:
            v = row["rmse"][k] if row["rmse"] else None
            rows_r.append({"metric": m, "arm": k, "rmse_native": v, "unit_native": row["unit"], "display_value": None if v is None else v * df, "display_unit": du, "status": row["status"], "channels": "+".join(row["channels"]), "max_rel_diff_two_paths": row.get("max_rel_diff_paths")})
    for name, ch in COMPONENT_DIAG.items():
        for k in ARMS:
            v = float(fin["physical_rmse_by_channel"][k][ch]); pb = W.scalar_rmse(sse[k][:, MT.IDX[ch]], N_CYCLES * MT.DEN_UNIT)
            assert abs(v - pb) <= 1e-12 * pb
            rows_r.append({"metric": name, "arm": k, "rmse_native": v, "unit_native": "m/s", "display_value": v, "display_unit": "m/s", "status": "COMPONENT_DIAGNOSTIC_NOT_WS10", "channels": ch, "max_rel_diff_two_paths": abs(v - pb) / pb})
    pd.DataFrame(rows_r).to_csv(out / "headline_rmse_by_arm.csv", index=False)
    pd.DataFrame(rows_g).to_csv(out / "headline_gains.csv", index=False)
    # ------------------------------------------------------------------ summary + manifest
    summary = {"experiment_id": X.R1BFIX["exp_id"], "stage": "F3-WB2-supplement (read-only post-processing of the saved F3 scoring)", "at": R.timestamp(), "git_head": R.git_head(), "git_dirty_at_run": R.git_dirty(),
               "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": R.sha256_file(__file__)}, "library": {"path": "src/offgrid_da/research_v2/wb2.py", "sha256": R.sha256_file(ROOT / "src/offgrid_da/research_v2/wb2.py")},
               "spec": "docs/AI4DA_EVALUATION_METRICS.md §1–§2, §4", "run_root": str(run_root), "out_dir": str(out),
               "inputs": {r: {"sha256": sha[r], "bytes": size[r]} for r in rels}, "sha_checks": checks, "all_sha_checks_ok": True,
               "data": {"year": YEAR, "n_cycles": len(ids), "cycles_per_day": sorted(set(per_day.tolist())), "n_days": N_DAYS, "phases_utc": [0, 6, 12, 18], "phases_ok": phases_ok, "first": ids[0], "last": ids[-1],
                        "denominator": "Σ cosφ · n_lon · n_cycles, pooled float64 SSE then one sqrt", "den_per_cycle": MT.DEN_UNIT, "den_total": N_CYCLES * MT.DEN_UNIT,
                        "background": "AIFS-single-1.1 +6h, N320 → 0.25° → 7×7 box → 1.5° (121×240, 82 ch); ERA5 analysis of the same cycle as truth; retrospective, single-cycle analysis (lead 0)",
                        "arms": {k: ("REAL_fix EMA best (step 43,840)" if k == "REAL_ema" else "REAL_fix RAW last" if k == "REAL_raw" else "old s42 META EMA best (read-only reuse)" if k == "META_ema" else "old s42 META RAW last" if k == "META_raw" else "NC = frozen A0 s42" if k == "nc" else "BG = the common AIFS background") for k in ARMS}},
               "headline": table, "component_wind10_diagnostics": COMPONENT_DIAG, "gains": gains,
               "bootstrap": {**boot, "sampler": "research_v2.wb2.circular_block_resamples == research_v2_r1b_fix_score._resamples (verified below)", "n_resample_days": int(res[7].shape[1]), "pairs": PAIRS,
                             "note": "post-hoc seven-metric intervals on the SAME day blocks as the preregistered J test; they are not a preregistered hypothesis, no multiplicity correction is preregistered for them (Bonferroni-97.5 % over the two REAL comparisons given as sensitivity only)"},
               "J_reproduction_of_decide": {"J": J, "point": j_point, "bootstrap": j_repro, "max_abs_diff": j_max, "ok": True},
               "WS10": {"status": table["WS10"]["status"], "evidence": ws10_evidence(fin, per, run_root),
                        "statement": "WS10 = sqrt of the cos-lat pooled squared error of the per-point speed modulus sqrt(10u²+10v²); only the 10u / 10v component SSE were saved, so it is NOT_COMPUTABLE_FROM_SAVED_SSE — no component-based surrogate is reported; the U10 / V10 component RMSE stay as diagnostics"},
               "resources": {"gpu_seconds": 0.0, "model_forward": False, "raw_weather_or_observation_values_read": False, "sealed_years_read": 0, "writes_inside_run_root": False, "cpu_seconds": round(time.time() - T0, 1)},
               "status_terms": "evaluation completed (post-processing of an existing evaluation); no new run, no re-scoring, decide() not re-run; historical results untouched"}
    R.atomic_json(out / "wb2_summary.json", summary)
    R.atomic_json(out / "MANIFEST.json", {"note": "WB2 seven-metric supplement of the saved R1b-fix F3 scoring; inputs are the HDD run-root originals (sha256 above), outputs are this directory", "git_head": R.git_head(), "created": R.timestamp(),
                                          "inputs": summary["inputs"], "outputs": {p.name: {"sha256": R.sha256_file(p), "bytes": p.stat().st_size} for p in sorted(out.iterdir()) if p.name != "MANIFEST.json"}})
    print("WB2", json.dumps({"WS10": table["WS10"]["status"], "J_repro_max_abs_diff": j_max, "headline": {m: {k: round(table[m]["rmse"][k], 6) for k in ("bg", "nc", "META_ema", "REAL_ema")} for m in table if table[m]["rmse"]},
                             "REAL_vs_META": {m: [round(gains[m]["point_pct"]["REAL_vs_META"], 4), round(gains[m]["block_7d"]["REAL_vs_META"]["lo"], 4), round(gains[m]["block_7d"]["REAL_vs_META"]["hi"], 4)] for m in gains},
                             "REAL_vs_NC": {m: [round(gains[m]["point_pct"]["REAL_vs_NC"], 4), round(gains[m]["block_7d"]["REAL_vs_NC"]["lo"], 4), round(gains[m]["block_7d"]["REAL_vs_NC"]["hi"], 4)] for m in gains}, "seconds": round(time.time() - T0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
