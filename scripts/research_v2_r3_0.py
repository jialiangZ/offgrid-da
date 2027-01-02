#!/usr/bin/env python3
"""Research V2 · R3.0 — offline forecast-value predictability pilot (plan docs/RESEARCH_V2_R3_0_FORECAST_VALUE_PREDICTABILITY_PLAN.md §1–6).

Stages (each behind ``require_pass_record``; old R2.5 run read-only; zero GPU):
  prereg     lock inputs / roles / actions / folds / features / models / statistics / protections / verdict before any value is decoded
  features   feature role: SHA-verify the 96 candidate delta npz, component identities, T/D features (never reads scores)
  labels     label role: SHA-verify formal/score/records.jsonl, structure / denominator / strata checks, L_i(a,h)
  reconcile  S0.6: recompute +6h E6 / fixed-best / oracle gaps / per-fold E6 and match the published R2.5 tables
  fit        LOMO fit per (fold, seed, strategy) on training +6h global T2M labels only
  predict    out-of-fold decisions from fitted models + held-out features (hash frozen)
  score      paired gains, capture, refit + fixed bootstrap, LOCO refits, seven metrics, protections, verdict
  run        prereg → … → score in one guarded process (tmux)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r3_0 import common as RX  # noqa: E402
from offgrid_da.research_v2.r3_0 import binding as BX  # noqa: E402
from offgrid_da.research_v2.r3_0 import features as FT  # noqa: E402
from offgrid_da.research_v2.r3_0 import labels as LB  # noqa: E402
from offgrid_da.research_v2.r3_0 import models as MD  # noqa: E402
from offgrid_da.research_v2.r3_0 import scoring as SC  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2.r2_5 import common as R25  # noqa: E402
from offgrid_da.consistency.guard import require_pass_record  # noqa: E402

DOCS_TABLES = ROOT / "docs/experiment_logs/research_v2_r3_0_tables"
LEADS = RX.LEADS_FORECAST
R25_PUBLISHED_SHA = {"protocol": RX.R25_PROTOCOL_SHA256, "input_lock": RX.R25_INPUT_LOCK_SHA256, "thresholds": RX.R25_THRESHOLDS_SHA256,
                     "run_manifest": RX.R25_RUN_MANIFEST_SHA256, "score_summary": RX.R25_SCORE_SUMMARY_SHA256, "decision": RX.R25_DECISION_SHA256,
                     "records": RX.R25_RECORDS_SHA256, "lead0_records": RX.R25_LEAD0_SHA256}
PUB = {"folds": RX.R25_PUBLISHED["folds"], "channel_groups": RX.R25_PUBLISHED["channel_groups"], "thresholds": RX.R25_PUBLISHED["thresholds"],
       "per_cycle_labels_folds": RX.R25_PUBLISHED["per_cycle_labels_folds"], "lomo_cv_by_lead": RX.R25_PUBLISHED["lomo_cv_by_lead"],
       "oracle_gap_by_lead": RX.R25_PUBLISHED["oracle_gap_by_lead"], "comparisons_by_lead": RX.R25_PUBLISHED["comparisons_by_lead"],
       "protections_by_lead": RX.R25_PUBLISHED["protections_by_lead"]}


def _guard(a) -> dict:
    return require_pass_record(None if getattr(a, "record", "auto") == "auto" else a.record, repo_root=ROOT, quiet=False, require_gpu_evidence=False)


def _lock(run: Path) -> dict:
    return json.loads((run / "prereg/input_lock.json").read_text())


def _publish(tables: dict[str, str], run: Path) -> dict:
    """Copy small tables into the repository tables directory and write a MANIFEST with SHA256s."""
    DOCS_TABLES.mkdir(parents=True, exist_ok=True)
    man = {}
    for name, rel in tables.items():
        src = run / rel
        if not src.is_file():
            continue
        dst = DOCS_TABLES / name; dst.write_bytes(src.read_bytes()); man[name] = RX.sha_file(dst)
    man_p = DOCS_TABLES / "MANIFEST.json"
    man_p.write_text(json.dumps({"schema": "research_v2_r3_0.tables_manifest/1", "run_id": RX.RUN_ID, "at": RX.timestamp(), "files": man}, indent=1) + "\n")
    return {"n": len(man), "manifest_sha256": RX.sha_file(man_p)}


def _cpu(t0: float) -> dict:
    return {"seconds": round(time.time() - t0, 1), "cpu_seconds": round(time.time() - t0, 1)}


# ================================================================================================== prereg
def stage_prereg(run: Path, a) -> int:
    t0 = time.time(); rec = _guard(a); RX.ensure_run_root()
    if (run / "prereg/input_lock.json").exists():
        raise SystemExit("input lock already exists — refusing to overwrite (new run id)")
    pc = RX.plan_checks()
    if not pc["ok"]:
        raise SystemExit(f"plan checks failed: {pc}")
    code = RX.code_sha256()
    lock = BX.R30Binding("r30_lock", lock={}, run_dir=run)
    out = {"schema": "research_v2_r3_0.input_lock/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "generated": RX.timestamp(), "git_head": RX.git_head(),
           "code_sha256": code, "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"], "plan": pc, "r25_run_dir": str(RX.R25_RUN_DIR),
           "note": "lock stage hashed bytes only; no candidate array or record value was decoded"}
    # ---- predecessor files: full SHA (bytes only), compared with the published values
    r25 = {}
    for name in ("protocol", "input_lock", "thresholds", "run_manifest", "score_summary", "decision", "state", "records", "lead0_records", "fidelity", "r2ext_fidelity"):
        p = lock.locate(f"r25_{name}"); sha = BX._file_sha(p)
        if name in R25_PUBLISHED_SHA and sha != R25_PUBLISHED_SHA[name]:
            raise SystemExit(f"R2.5 {name}: sha {sha} != published {R25_PUBLISHED_SHA[name]}")
        r25[name] = {"path": str(p), "sha256": sha, "bytes": p.stat().st_size, "matches_published": name in R25_PUBLISHED_SHA}
    out["r25_files"] = r25
    thr = json.loads(Path(r25["thresholds"]["path"]).read_text())
    eta = float(thr["eta_pct"])
    if abs(eta - 0.006421723294452804) > 1e-15 or abs(float(thr["delta_pct"]) - max(0.05, 2 * eta)) > 1e-12:
        raise SystemExit(f"frozen R2.5 thresholds differ: {thr}")
    out["eta_pct"] = eta; out["r25_delta_pct"] = float(thr["delta_pct"])
    # ---- candidate manifests (metadata only) → per-seed file + sha; cross-check with the DA meta json and seed manifests; hash the 96 npz
    mans, metas, seed_mans, cands = {}, {}, {}, {}
    for sid in RX.FIXED_IDS:
        p = lock.locate("candidate_manifest", sample_id=sid); doc = json.loads(p.read_text()); cyc = RX.cycle_by_id(sid)
        if doc.get("schema") != "research_v2_r2_5.candidate_manifest/1" or doc.get("scope") != "formal" or doc.get("run_id") != RX.R25_RUN_ID \
                or doc.get("cycle") != sid or doc.get("valid_utc") != cyc["valid_utc"] or doc.get("leads_forecast_h") != [6, 12, 18, 24]:
            raise SystemExit(f"candidate manifest {sid} malformed")
        if sorted(doc["seeds"].keys()) != ["42", "43"] or any(sorted(doc["seeds"][s]["keys"]) != sorted(RX.NPZ_KEYS) for s in ("42", "43")):
            raise SystemExit(f"candidate manifest {sid}: seeds/keys differ")
        mans[sid] = {"sha256": BX._file_sha(p), "path": str(p)}
        for s in RX.SEEDS:
            e = doc["seeds"][str(s)]
            pm = lock.locate("da_meta", sample_id=sid, seed=s); meta = json.loads(pm.read_text())
            if meta.get("sample_id") != sid or int(meta.get("seed")) != s or meta.get("valid_utc") != cyc["valid_utc"] or meta.get("scope") != "formal":
                raise SystemExit(f"DA meta {sid}/s{s} identity mismatch")
            cdf = meta.get("candidate_delta_file", {})
            if cdf.get("sha256") != e["sha256"] or Path(cdf.get("path", "")).name != Path(e["file"]).name:
                raise SystemExit(f"DA meta {sid}/s{s}: candidate delta sha/file differs from the manifest")
            if not all(meta.get("candidate_checks", {}).get(k) for k in ("E1_equals_NC_delta_bitwise", "E2_equals_REAL_delta_bitwise", "d_component_identity_float64", "endpoint_tol_ok")):
                raise SystemExit(f"DA meta {sid}/s{s}: R2.5 candidate checks were not ok")
            metas.setdefault(sid, {})[str(s)] = {"sha256": BX._file_sha(pm), "path": str(pm), "candidate_delta_sha256": cdf["sha256"]}
            pn = lock.r25_da_dir / e["file"]; actual = BX._file_sha(pn)
            if actual != e["sha256"]:
                raise SystemExit(f"candidate npz {e['file']}: sha {actual} != manifest {e['sha256']}")
            cands.setdefault(sid, {})[str(s)] = {"file": e["file"], "sha256": e["sha256"], "seed": int(s), "bytes": pn.stat().st_size, "obs_stats_sha256": e.get("obs_stats_sha256")}
    for s in RX.SEEDS:
        p = lock.locate("da_seed_manifest", seed=s); doc = json.loads(p.read_text())
        if doc.get("n_cycles") != 48 or doc["ids"] != list(RX.FIXED_IDS) or int(doc.get("seed")) != s or doc.get("scope") != "formal":
            raise SystemExit(f"DA seed manifest s{s} malformed")
        seed_mans[str(s)] = {"sha256": BX._file_sha(p), "path": str(p)}
    out["candidate_manifests"] = mans; out["da_meta"] = metas; out["da_seed_manifests"] = seed_mans; out["candidates"] = cands
    # ---- published repository tables: configuration / fold reference (3) + reconciliation-comparison & published-risk references (5);
    #      git-tracked files hashed into the lock so every later role binds them by SHA — never a substitute for candidate scores
    pub = {}
    for name in PUB:
        path = Path(RX.R25_PUBLISHED[name])
        if not path.is_file():
            raise SystemExit(f"published table {name} missing: {path}")
        pub[name] = {"path": str(path), "sha256": BX._file_sha(path),
                     "role": "fold / config reference" if name in ("folds", "channel_groups", "thresholds") else "reconciliation comparison / published-risk reference only"}
        if name == "thresholds" and pub[name]["sha256"] != r25["thresholds"]["sha256"]:
            raise SystemExit("published thresholds differ from the server copy")
    out["published"] = pub
    folds_pub = list(csv.DictReader(Path(pub["folds"]["path"]).read_text().splitlines()))
    folds_check = LB.verify_published_folds(folds_pub)
    # ---- frozen statistics / static (metadata + 82 constants; no weather values)
    st = lock.frozen_stats(); sfi = lock.frozen_static()
    if st["channel_names"] != list(RX.C.CHANNELS_SHORT) or st["fit_years"] != list(range(2008, 2018)):
        raise SystemExit("decade statistics channel order / fit years differ")
    out["frozen"] = {"state_stats": {"path": str(RX.C.RUN_DIR / "stats/state_stats.json"), "sha256": st["state_stats_sha256"]},
                     "loss_weights": {"path": str(RX.C.RUN_DIR / "stats/loss_weights.json"), "sha256": st["loss_weights_sha256"]},
                     "static_npz": {"path": str(RX.C.STATIC_NPZ), "sha256": sfi["npz_sha256"]},
                     "std": st["std"].tolist(), "weights": st["weights"].tolist(), "mean_sha256": RX.sha_array(st["mean"]),
                     "den_unit": float(MT.DEN_UNIT), "strata_cells": {k: int(v.sum()) for k, v in sfi["strata"].items()},
                     "strata_den": {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in sfi["strata"].items()},
                     "channel_units": st["channel_units"], "groups": {g: [int(i) for i in FT.GROUP_IDX[g]] for g in FT.GROUP_IDX}}
    # ---- negative permission tests with an opener spy (must be refused before any open)
    perm = _permission_checks(run)
    # ---- protocol (everything frozen before any value is decoded)
    protocol = {
        "schema": "research_v2_r3_0.protocol/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "registered_at": RX.timestamp(), "run_root": str(run),
        "git_head": RX.git_head(), "code_sha256": code["sha256"], "plan": pc, "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"],
        "predecessor": {"run_id": RX.R25_RUN_ID, "run_dir": str(RX.R25_RUN_DIR), "records_sha256": RX.R25_RECORDS_SHA256, "state": json.loads(Path(r25["state"]["path"]).read_text()).get("state")},
        "cohort": {"ids": list(RX.FIXED_IDS), "n_cycles": 48, "clusters": 12, "seeds": list(RX.SEEDS), "year": 2021, "leads_h": list(LEADS), "primary_lead_h": 6,
                   "calendar": [{k: c[k] for k in ("sample_id", "valid_utc", "month", "hour", "cluster", "season")} for c in RX.CYCLES]},
        "actions": {"order": list(RX.ACTION_ORDER), "alpha": RX.ACTION_ALPHA, "npz_key": RX.KEY_OF_ACTION, "primary_reference": "E6", "controls_only": ["BG", "META"],
                    "tie_rule": "exact ties → frozen order E1,E2,E4,E5,E6,E7,E8,E9,P3 (first index)", "selection": "one global action per seed per cycle; no re-selection by grid/variable/region/lead"},
        "pairing": {"background": "AIFS-single-1.1 N320, single write-back, ARCO history frames, native 6h autoregression, ERA5 common scoring grid (R2.5 frozen)",
                    "observations": "V1.0.1 METAR/ACARS/Drifter context t−6h<obs≤t, receipt≤t+30min; NC reads no current obs; META metadata-only control; REAL and derived actions full update",
                    "caveat": "REAL−NC is not a pure numerical-observation contribution; historical availability limits retained"},
        "folds": RX.fold_table(), "folds_published_check": folds_check,
        "features": {"time": {"names": list(RX.TIME_NAMES), "angles": "2π(month−1)/12, 2π·hour/24"},
                     "diff": {"fields": {"d": "REAL−NC", "m": "META−NC", "r": "REAL−META"}, "groups": {g: [int(i) for i in FT.GROUP_IDX[g]] for g in FT.GROUP_IDX},
                              "scalar": "per channel cos-lat RMS sqrt(Σcosφ·f²/DEN_UNIT) ÷ frozen decade σ_c, equal-weight mean inside group", "order": [f"{f}_{g}" for f in RX.DIFF_FIELDS for g, _ in RX.GROUPS]},
                     "sets": {k: list(v) for k, v in RX.FEATURE_SETS.items()}, "meta_inference_dependency": FT.META_INFERENCE_DEPENDENCY,
                     "forbidden": ["sample id", "fold index", "seed", "any score", "future lead", "run logs"]},
        "models": {"lambda": RX.RIDGE_LAMBDA, "objective": "training mean squared error + 0.1·||w||², intercept unpenalised, closed form",
                   "standardisation": "fold-internal mean and population std on training cycles only; zero-variance columns → 0; no cross-fold selection / imputation / tuning",
                   "strategies": {"E1/E2/E6": "fixed", "fc-fixed": "argmin pooled +6h MSE on the 11 training dates", "Calendar": "T only, same ridge",
                                  "FVL-Ridge": "T+D (13), one ridge per non-E1 action on V=L(E1)−L(a); E1 value ≡ 0; argmax",
                                  "FVL-Ridge-Td": "ablation T + d-group energies (7), META-free", "Pairwise": "T+D, 36 pairs, target 1/0/0.5, clipped [0,1], complement for the reversed pair, most expected wins",
                                  "Oracle": "scoring role only: per-lead post-hoc argmin (upper bound); Oracle+6h = +6h argmin persisted to all leads"},
                   "labels": "L_i(a,h)=SSE_i(a,h)/D_i (K²); trainer reads only its fold's training dates at +6h global T2M; predictor reads fitted models + held-out features"},
        "statistics": {"primary": "+6h global T2M RMSE gain G=100(1−RMSE_strategy/RMSE_E6), seed-pooled SSE/D then sqrt, joint = equal-weight mean of seed gains",
                       "secondary": "same decision applied to +12/18/24h; never per-lead post-hoc stitching", "capture": "(L_E6−L_s)/(L_E6−L_oracle) per seed; NA if denominator ≤0 or its relative-RMSE scale ≤ η; negative allowed, >1+1e-6 = scoring error stop",
                       "bootstrap": {**RX.BOOT, "shared_draws": "r2.stats.season_cluster_draws (3 clusters per season with replacement, 4 phases kept, RNG 20261223) shared across strategies/seeds/leads/metrics",
                                     "main_interval": "each draw redoes the leave-month fit and fold standardisation on the drawn training months weighted by multiplicity; every copy of the held-out month excluded; only drawn held-out months evaluated",
                                     "sensitivity": "fixed out-of-fold predictions resampled by the same cluster multiplicities", "loco": "12 leave-one-cluster-out refits (11-fold LOMO on the remaining 44 cycles)"},
                       "noise": {"eta_pct": eta, "source": "R2.5 frozen decision_thresholds.json (full precision)", "practical_gain_pct": RX.VERDICT["practical_gain_pct"]},
                       "denominators": {"global": float(MT.DEN_UNIT), **out["frozen"]["strata_den"]}},
        "protections": {"rule": "R2.5 same-seed NC physical protections inherited (thresholds frozen); strategy selection pooled per seed; flags are reported risks, never post-hoc deletions",
                        "thresholds": RX.PROTECT, "e5_note": "E5 lead0_native ocean 06/18 wind +1.09% (seed 43) is a known R2.5 risk; reported whenever E5 is chosen"},
        "verdict": RX.VERDICT, "verdict_threshold_pct": max(RX.VERDICT["practical_gain_pct"], 2 * eta),
        "roles": {p: {"kinds": sorted(v["kinds"]), "published": list(v.get("published", ())), "stage": list(v.get("stage", ()))} for p, v in BX.PURPOSES.items()},
        "resource": {**RX.RESOURCE, "gpu": "0 — no AIFS rerun, no DA training, no CPU emulation of GPU paths", "tmux": "required for the run (AGENTS.md)"},
        "forbidden": ["R2.5-C", "R3.1", "R4/DIO", "B8", "cycling DA", "year expansion", "unsealing 2022/2023", "AIFS rerun", "DA training", "raw field / observation reads", "inherited old tokens"],
        "stop_rule": "STOP after score or on any BLOCKED; research review required; no automatic follow-up",
    }
    protocol_sha = RX.atomic_json(run / "prereg/protocol.json", protocol)
    out["protocol_sha256"] = protocol_sha
    lock_sha = RX.atomic_json(run / "prereg/input_lock.json", out)
    perm_sha = RX.atomic_json(run / "prereg/permission_checks.json", perm)
    with (run / "prereg/folds.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["fold", "month", "cluster_date", "heldout_ids", "n_train_cycles", "n_test_cycles", "train_ids_sha256", "heldout_ids_sha256"])
        for fr in RX.fold_table():
            w.writerow([fr["fold"], fr["month"], fr["cluster_date"], " ".join(fr["heldout_ids"]), fr["n_train_cycles"], fr["n_test_cycles"],
                        RX.sha_ids(fr["train_ids"]), RX.sha_ids(fr["heldout_ids"])])
    with (run / "prereg/actions_table.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["order", "action", "alpha_u1", "alpha_u2", "alpha_u3", "npz_key", "role"])
        for i, act in enumerate(RX.ACTION_ORDER):
            w.writerow([i, act, *RX.ACTION_ALPHA[act], RX.KEY_OF_ACTION[act], R25.ACTION_ROLE[act]])
    RX.atomic_json(run / "prereg/preregistration.json", {"schema": "research_v2_r3_0.preregistration/1", "at": RX.timestamp(), "git_head": RX.git_head(), "code_sha256": code["sha256"],
                                                         "protocol_sha256": protocol_sha, "input_lock_sha256": lock_sha, "permission_checks_sha256": perm_sha,
                                                         "plan_content_sha256": pc["content_sha256"], "consistency_record": rec["_record_path"], "consistency_record_sha256": rec["_record_sha256"],
                                                         "n_candidates_locked": sum(len(v) for v in cands.values()), "folds_published_check_ok": folds_check["ok"], "budget": RX.budget_snapshot()})
    RX.set_state("R30_PREREGISTERED", protocol_sha256=protocol_sha, input_lock_sha256=lock_sha, consistency_record=rec["_record_path"], consistency_record_sha256=rec["_record_sha256"])
    RX.ledger_add("note", stage="prereg", ok=True, protocol_sha256=protocol_sha, input_lock_sha256=lock_sha, **_cpu(t0))
    print("PREREG", json.dumps({"run_dir": str(run), "protocol": protocol_sha, "lock": lock_sha, "candidates": sum(len(v) for v in cands.values()), **_cpu(t0)}), flush=True)
    return 0


def _permission_checks(run: Path) -> dict:
    """Negative tests: every refusal must happen before any opener call."""
    checks = []
    base_lock = {"candidates": {"20210105T00Z": {"42": {"file": "s42/candidates_20210105T00Z_s42.npz", "sha256": "x" * 64, "seed": 42}}},
                 "candidate_manifests": {"20210105T00Z": {"sha256": "x" * 64}}, "published": {"folds": {"sha256": "x" * 64}}, "r25_files": {"records": {"sha256": "x" * 64}}}

    def expect(name, purpose, lock, kind, ident, exc, read=False):
        n = {"n": 0}
        def spy(p, m):
            n["n"] += 1; raise AssertionError("opener must not be called")
        try:
            b = BX.R30Binding(purpose, lock=lock, run_dir=run, opener=spy).bind(kind, **ident)
            if read:
                BX.R30Binding(purpose, lock=lock, run_dir=run).read_bytes(b)   # content check happens at read time (after the opener)
            ok = False; got = "no error"
        except exc:
            ok = True; got = exc.__name__
        except Exception as e:  # noqa: BLE001
            ok = False; got = repr(e)
        checks.append({"name": name, "refused": ok, "exception": got, "opener_calls_before_refusal": n["n"], "ok": bool(ok and (n["n"] == 0 or read))})
    expect("features_cannot_read_records", "r30_features", base_lock, "r25_records", {}, BX.RoleError)
    expect("features_cannot_read_published_scores", "r30_features", base_lock, "published", {"name": "lomo_cv_by_lead"}, BX.RoleError)
    expect("labels_cannot_read_candidates", "r30_labels", base_lock, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)
    expect("labels_cannot_read_summary_tables", "r30_labels", base_lock, "published", {"name": "oracle_gap_by_lead"}, BX.RoleError)
    expect("fit_cannot_read_old_records", "r30_fit", base_lock, "r25_records", {}, BX.RoleError)
    expect("predict_cannot_read_labels", "r30_predict", base_lock, "stage", {"name": "labels"}, BX.RoleError)
    expect("score_cannot_read_candidates", "r30_score", base_lock, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)
    expect("sealed_2022_refused", "r30_features", base_lock, "candidate_npz", {"sample_id": "20220105T00Z", "seed": 42}, BX.SealedYearError)
    expect("sealed_2023_refused", "r30_features", base_lock, "candidate_npz", {"sample_id": "20230105T00Z", "seed": 42}, BX.SealedYearError)
    expect("non_cohort_refused", "r30_features", base_lock, "candidate_npz", {"sample_id": "20210106T00Z", "seed": 42}, BX.RoleError)
    expect("wrong_seed_refused", "r30_features", base_lock, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 44}, BX.RoleError)
    expect("lead_not_applicable", "r30_features", base_lock, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42, "lead": 30}, BX.RoleError)
    expect("lock_cannot_decode_npz", "r30_lock", base_lock, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)
    expect("unknown_purpose", "r30_other", base_lock, "r25_records", {}, BX.RoleError)
    expect("records_sha_mismatch_refused", "r30_labels", {"r25_files": {"records": {"sha256": "0" * 64}}}, "r25_records", {}, BX.ContentError, read=True)
    bad = {"candidates": {"20210105T00Z": {"42": {"file": "s43/candidates_20210105T00Z_s43.npz", "sha256": "x" * 64, "seed": 42}}}}
    expect("seed_file_mismatch_refused", "r30_features", bad, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.PathError)
    bad2 = {"candidates": {"20210105T00Z": {"42": {"file": "s42/candidates_20210105T00Z_s42.npz", "sha256": "x" * 64, "seed": 43}}}}
    expect("lock_seed_differs_from_requested", "r30_features", bad2, "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.PathError)
    return {"checks": checks, "ok": all(c["ok"] for c in checks), "n": len(checks)}


# ================================================================================================== features
def stage_features(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    if RX.read_state().get("state") not in ("R30_PREREGISTERED", "R30_FEATURES_DONE"):
        raise SystemExit(f"features requires R30_PREREGISTERED, state is {RX.read_state().get('state')}")
    if (run / "features/manifest.json").exists():
        raise SystemExit("features already done — refusing to overwrite")
    lock = _lock(run)
    bd = BX.R30Binding("r30_features", lock=lock, run_dir=run)
    std = np.asarray(bd.frozen_stats()["std"], dtype=np.float64)
    bd.frozen_static()
    XT, tinfo = FT.time_features(RX.MONTHS, RX.HOURS)
    D = np.zeros((len(RX.SEEDS), RX.N_CYCLES, 9)); RMS = np.zeros((len(RX.SEEDS), RX.N_CYCLES, 3, RX.N_CH))
    checks = {}; n_ok = 0; worst = {"max_ratio_to_f32_tol": 0.0, "d_eq_m_plus_r_max_abs": 0.0}
    for si, s in enumerate(RX.SEEDS):
        for ci, sid in enumerate(RX.FIXED_IDS):
            bman = bd.bind("candidate_manifest", sample_id=sid); man_sha = json.loads(bd.read_bytes(bman))["seeds"][str(s)]["sha256"]
            if man_sha != lock["candidates"][sid][str(s)]["sha256"]:
                raise SystemExit(f"candidate manifest sha for {sid}/s{s} differs from the input lock")
            b = bd.bind("candidate_npz", sample_id=sid, seed=s)
            arrays = bd.read_npz(b, RX.NPZ_KEYS)
            dvec, rms, chk = FT.diff_features(arrays, std)
            D[si, ci] = dvec; RMS[si, ci] = rms
            checks[f"{sid}|s{s}"] = {"file": b.path.name, "sha256": b.sha256, "D": dvec.tolist(), **chk}
            worst["max_ratio_to_f32_tol"] = max(worst["max_ratio_to_f32_tol"], float(chk["E4_max_ratio_to_f32_tol"]), float(chk["E5_max_ratio_to_f32_tol"]))
            worst["d_eq_m_plus_r_max_abs"] = max(worst["d_eq_m_plus_r_max_abs"], float(chk["d_eq_m_plus_r_max_abs"]))
            n_ok += 1
    if n_ok != 96:
        RX.mark_blocked("BLOCKED_FEATURES", f"only {n_ok}/96 candidate files verified"); raise SystemExit("BLOCKED_FEATURES")
    X = {fs: np.stack([FT.assemble(XT, D[si])[fs] for si in range(len(RX.SEEDS))]) for fs in RX.FEATURE_SETS}
    for fs in X:
        if X[fs].shape != (2, 48, len(RX.FEATURE_SETS[fs])) or not np.isfinite(X[fs]).all():
            raise SystemExit(f"feature set {fs} malformed {X[fs].shape}")
    names = {fs: np.array(RX.FEATURE_SETS[fs]) for fs in RX.FEATURE_SETS}
    feat_sha = RX.atomic_npz(run / "features/features.npz", X_T=X["T"], X_Td=X["Td"], X_TD=X["TD"], D=D, channel_rms=RMS, names_T=names["T"], names_Td=names["Td"], names_TD=names["TD"],
                             ids=np.array(RX.FIXED_IDS), seeds=np.array(RX.SEEDS), months=RX.MONTHS, hours=RX.HOURS, clusters=RX.CLUSTERS)
    chk_sha = RX.atomic_json(run / "features/features_checks.json", {"schema": "research_v2_r3_0.features_checks/1", "n_files": n_ok, "worst": worst, "time": tinfo,
                                                                     "meta_inference_dependency": FT.META_INFERENCE_DEPENDENCY, "files": checks, "ok": True})
    dnames = [f"{f}_{g}" for f in RX.DIFF_FIELDS for g, _ in RX.GROUPS]
    pd.DataFrame({"seed": np.repeat(RX.SEEDS, 48), "sample_id": np.tile(RX.FIXED_IDS, 2), "month": np.tile(RX.MONTHS, 2), "hour": np.tile(RX.HOURS, 2),
                  **{n: X["TD"][:, :, i].ravel() for i, n in enumerate(RX.FEATURE_SETS["TD"])}}).to_csv(run / "features/features_TD.csv", index=False)
    pd.DataFrame({"seed": np.repeat(RX.SEEDS, 48), "sample_id": np.tile(RX.FIXED_IDS, 2), **{n: D[:, :, i].ravel() for i, n in enumerate(dnames)}}).to_csv(run / "features/features_D.csv", index=False)
    RX.atomic_json(run / "features/manifest.json", {"schema": "research_v2_r3_0.stage_manifest/1", "stage": "features", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), **_cpu(t0),
           "artefacts": {"features.npz": {"sha256": feat_sha}, "features_checks.json": {"sha256": chk_sha}, "features_TD.csv": {"sha256": RX.sha_file(run / "features/features_TD.csv")},
                         "features_D.csv": {"sha256": RX.sha_file(run / "features/features_D.csv")}}, "n_files": n_ok})
    RX.ledger_add("features", stage="features", ok=True, sha256=feat_sha, n_files=n_ok, **_cpu(t0))
    RX.set_state("R30_FEATURES_DONE", features_sha256=feat_sha, features_checks_sha256=chk_sha)
    print("FEATURES", json.dumps({"n": n_ok, "sha256": feat_sha, "worst": worst, **_cpu(t0)}), flush=True)
    return 0


# ================================================================================================== labels
def stage_labels(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    st = RX.read_state().get("state")
    if st not in ("R30_PREREGISTERED", "R30_FEATURES_DONE", "R30_LABELS_DONE"):
        raise SystemExit(f"labels requires prereg (state {st})")
    if (run / "labels/manifest.json").exists():
        raise SystemExit("labels already done — refusing to overwrite")
    lock = _lock(run)
    bd = BX.R30Binding("r30_labels", lock=lock, run_dir=run)
    b = bd.bind("r25_records")
    if b.sha256 != RX.R25_RECORDS_SHA256:
        raise SystemExit("records.jsonl locked sha differs from the published 4d0ad39f…")
    lines = bd.read_bytes(b).decode().splitlines()
    records = [json.loads(l) for l in lines if l.strip()]
    try:
        summary = LB.verify_records(records)
    except ValueError as e:
        RX.mark_blocked("BLOCKED_LABELS", f"records.jsonl verification failed: {e}"); raise SystemExit(f"BLOCKED_LABELS: {e}")
    tensors = LB.build_label_tensors(records)
    folds_pub = list(csv.DictReader(bd.read_bytes(bd.bind("published", name="folds")).decode().splitlines()))
    pcf = list(csv.DictReader(bd.read_bytes(bd.bind("published", name="per_cycle_labels_folds")).decode().splitlines()))
    folds_check = LB.verify_published_folds(folds_pub, pcf)
    thr = json.loads(bd.read_bytes(bd.bind("r25_thresholds")))
    if float(thr["eta_pct"]) != lock["eta_pct"]:
        raise SystemExit("threshold eta differs from lock")
    labels_sha = RX.atomic_npz(run / "labels/labels.npz", **{k: v for k, v in tensors.items() if k != "summary"})
    ver = {"schema": "research_v2_r3_0.label_verification/1", "records": summary, "folds_published_check": folds_check, "eta_pct": float(thr["eta_pct"]),
           "L_shape": list(tensors["L_t2m_mse"].shape), "L_unit": "K² (SSE_2t / DEN_UNIT per cycle)", "per_lead_candidate_keys": summary["candidate_keys_per_lead"],
           "t2m_mse_by_seed_action_plus6": {str(s): {act: float(tensors["L_t2m_mse"][si, :, aj, 0].mean()) for aj, act in enumerate(RX.ACTION_ORDER)} for si, s in enumerate(RX.SEEDS)},
           "ok": True}
    ver_sha = RX.atomic_json(run / "labels/label_verification.json", ver)
    pd.DataFrame({"sample_id": RX.FIXED_IDS, "month": RX.MONTHS, "hour": RX.HOURS, "cluster": RX.CLUSTERS,
                  **{f"s{s}_{act}_plus6": tensors["L_t2m_mse"][si, :, aj, 0] for si, s in enumerate(RX.SEEDS) for aj, act in enumerate(RX.ACTION_ORDER)}}).to_csv(run / "labels/per_cycle_labels_plus6.csv", index=False)
    RX.atomic_json(run / "labels/manifest.json", {"schema": "research_v2_r3_0.stage_manifest/1", "stage": "labels", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), **_cpu(t0),
                                                   "artefacts": {"labels.npz": {"sha256": labels_sha}, "label_verification.json": {"sha256": ver_sha},
                                                                   "per_cycle_labels_plus6.csv": {"sha256": RX.sha_file(run / "labels/per_cycle_labels_plus6.csv")}}})
    RX.ledger_add("labels", stage="labels", ok=True, sha256=labels_sha, n_records=len(records), **_cpu(t0))
    RX.set_state("R30_LABELS_DONE", labels_sha256=labels_sha, label_verification_sha256=ver_sha)
    print("LABELS", json.dumps({"n": len(records), "sha256": labels_sha, "summary": summary, **_cpu(t0)}), flush=True)
    return 0


# ================================================================================================== reconcile (S0.6)
def _pub_tol(s: str) -> tuple[float, int]:
    s = str(s).strip()
    mant = s.lower().split("e")[0]
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (-decimals), decimals


def _cmp(ours, pub_row, col, results, key, rel: float = 1e-12):
    s = str(pub_row[col]); tol, dec = _pub_tol(s); pub = float(s)
    t = max(tol, rel * abs(pub)); diff = float(ours) - pub
    results.append({"key": key, "column": col, "ours": float(ours), "published": pub, "published_decimals": dec, "abs_diff": diff, "tol": t, "ok": bool(abs(diff) <= t)})


def stage_reconcile(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    if RX.read_state().get("state") not in ("R30_LABELS_DONE", "R30_RECONCILED"):
        raise SystemExit("reconcile requires R30_LABELS_DONE")
    if (run / "labels/reconciliation.json").exists():
        raise SystemExit("reconciliation already done")
    lock = _lock(run)
    bd = BX.R30Binding("r30_reconcile", lock=lock, run_dir=run)
    lab = bd.stage_file("labels", "labels.npz")
    with np.load(lab.path, allow_pickle=False) as z:
        L = np.array(z["L_t2m_mse"])                               # [2,48,9,4]
    if lab.sha256 != json.loads((run / "labels/manifest.json").read_text())["artefacts"]["labels.npz"]["sha256"]:
        raise SystemExit("labels sha chain broken")
    res = []
    comp = pd.read_csv(io.BytesIO(bd.read_bytes(bd.bind("published", name="comparisons_by_lead"))), dtype=str)
    ora = pd.read_csv(io.BytesIO(bd.read_bytes(bd.bind("published", name="oracle_gap_by_lead"))), dtype=str)
    lomo = pd.read_csv(io.BytesIO(bd.read_bytes(bd.bind("published", name="lomo_cv_by_lead"))), dtype=str)
    rmse = np.sqrt(L[:, :, :, 0].mean(axis=1))                     # [2, 9] per seed per action (+6h)
    jm = lambda x: float(np.mean(x))  # noqa: E731
    def g(new, ref):
        return 100.0 * (1.0 - new / ref)
    e6, e1, e2 = RX.ACTION_ORDER.index("E6"), 0, 1
    joint_defs = {"per_seed_gain_mean": "100·mean_s(1−RMSE_s/RMSE_ref,s) — equal-weight mean of per-seed gains (R3.0 plan; R2.5 LOMO joint rows)",
                  "mean_rmse_gain": "100·(1−mean_s RMSE_s / mean_s RMSE_ref,s) — gain of the equal-weight mean RMSE (R2.5 comparisons_by_lead joint rows)"}
    for col, ref_idx in (("vs_NC", e1), ("vs_REAL", e2)):
        rows = comp[(comp.condition == "6") & (comp.region == "global") & (comp.metric == "T2M") & (comp.action == "E6") & (comp.comparison == col)]
        for grp, si in (("42", 0), ("43", 1), ("joint", None)):
            r = rows[rows.group == grp].iloc[0]
            if si is not None:
                ours = g(rmse[si, e6], rmse[si, ref_idx])
            else:                                                                                 # the published comparisons joint = gain of the mean RMSE
                ours = g(float(rmse[:, e6].mean()), float(rmse[:, ref_idx].mean()))
            _cmp(ours, r, "point_gain_pct", res, f"E6 {col} +6h {grp}")
    joint_both = {col: {"mean_rmse_gain": g(float(rmse[:, e6].mean()), float(rmse[:, ref].mean())), "per_seed_gain_mean": float(np.mean([g(rmse[k, e6], rmse[k, ref]) for k in range(2)]))}
                  for col, ref in (("vs_NC", e1), ("vs_REAL", e2))}
    rows = ora[(ora.condition == "6") & (ora.action_set == "all9")]
    summary = {}
    for si, s in enumerate(RX.SEEDS):
        Li = L[si, :, :, 0]; pooled = Li.mean(axis=0); fixed = int(np.argmin(pooled)); or_m = float(Li.min(axis=1).mean())
        summary[str(s)] = {"fixed_action": RX.ACTION_ORDER[fixed], "fixed_mse": float(pooled[fixed]), "oracle_mse": or_m, "gap": float(pooled[fixed] - or_m), "rel_gain_pct": g(math.sqrt(or_m), math.sqrt(pooled[fixed]))}
        r = rows[rows.group == str(s)].iloc[0]
        _cmp(summary[str(s)]["fixed_mse"], r, "fixed_mse", res, f"oracle all9 s{s} fixed_mse"); _cmp(summary[str(s)]["oracle_mse"], r, "oracle_mse", res, f"oracle all9 s{s} oracle_mse")
        _cmp(summary[str(s)]["rel_gain_pct"], r, "oracle_gap_rel_rmse_gain_pct", res, f"oracle all9 s{s} rel_gain")
        res.append({"key": f"oracle all9 s{s} fixed_action", "column": "fixed_action", "ours": summary[str(s)]["fixed_action"], "published": r["fixed_action"], "abs_diff": 0.0, "tol": 0.0,
                    "ok": bool(r["fixed_action"] == summary[str(s)]["fixed_action"])})
    r = rows[rows.group == "joint"].iloc[0]
    jv = {k: jm([summary[str(s)][k] for s in RX.SEEDS]) for k in ("fixed_mse", "oracle_mse", "gap", "rel_gain_pct")}
    summary["joint"] = {"fixed_action": {str(s): summary[str(s)]["fixed_action"] for s in RX.SEEDS}, **jv}
    _cmp(jv["fixed_mse"], r, "fixed_mse", res, "oracle all9 joint fixed_mse"); _cmp(jv["oracle_mse"], r, "oracle_mse", res, "oracle all9 joint oracle_mse"); _cmp(jv["rel_gain_pct"], r, "oracle_gap_rel_rmse_gain_pct", res, "oracle all9 joint rel_gain")
    lrows = lomo[lomo.lead_h == "6"]
    lomo_out = {}
    for si, s in enumerate(RX.SEEDS):
        Li = L[si, :, :, 0]; oof_fc = np.zeros(48); oof_or = np.zeros(48); folds = []
        for m in range(12):
            te = RX.CLUSTERS == m; tr = ~te
            sel = int(np.argmin(Li[tr].mean(axis=0))); oof_fc[te] = Li[te, sel]; oof_or[te] = Li[te].min(axis=1); folds.append({"fold": m, "fc_action": RX.ACTION_ORDER[sel]})
        fc_m, or_m = float(oof_fc.mean()), float(oof_or.mean())
        lomo_out[str(s)] = {"oof_fc_fixed_mse": fc_m, "oof_oracle_mse": or_m, "oracle_vs_fc_rel_rmse_gain_pct": g(math.sqrt(or_m), math.sqrt(fc_m)), "folds": folds, "fc_action_all_folds": sorted({f["fc_action"] for f in folds})}
        r = lrows[lrows.group == str(s)].iloc[0]
        _cmp(fc_m, r, "oof_fc_fixed_mse", res, f"LOMO s{s} fc_mse"); _cmp(or_m, r, "oof_oracle_mse", res, f"LOMO s{s} oracle_mse"); _cmp(lomo_out[str(s)]["oracle_vs_fc_rel_rmse_gain_pct"], r, "oracle_vs_fc_rel_rmse_gain_pct", res, f"LOMO s{s} oracle_vs_fc")
        pub_fc = sorted({f["fc_action"] for f in json.loads(r["folds_json"])})
        res.append({"key": f"LOMO s{s} fc_action folds", "column": "folds_json", "ours": lomo_out[str(s)]["fc_action_all_folds"], "published": pub_fc, "abs_diff": 0.0, "tol": 0.0, "ok": pub_fc == lomo_out[str(s)]["fc_action_all_folds"]})
    r = lrows[lrows.group == "joint"].iloc[0]
    for k in ("oof_fc_fixed_mse", "oof_oracle_mse", "oracle_vs_fc_rel_rmse_gain_pct"):
        _cmp(jm([lomo_out[str(s)][k] for s in RX.SEEDS]), r, k, res, f"LOMO joint {k}")
    lomo_out["joint"] = {k: jm([lomo_out[str(s)][k] for s in RX.SEEDS]) for k in ("oof_fc_fixed_mse", "oof_oracle_mse", "oracle_vs_fc_rel_rmse_gain_pct")}
    pcf = pd.read_csv(io.BytesIO(bd.read_bytes(bd.bind("published", name="per_cycle_labels_folds"))), dtype=str)
    for s in RX.SEEDS:
        pub = sorted(set(pcf[f"lomo_seed{s}_fc_fixed_plus6"]))
        res.append({"key": f"per_cycle fc-fixed s{s}", "column": f"lomo_seed{s}_fc_fixed_plus6", "ours": lomo_out[str(s)]["fc_action_all_folds"], "published": pub, "abs_diff": 0.0, "tol": 0.0, "ok": pub == lomo_out[str(s)]["fc_action_all_folds"]})
    failed = [x for x in res if not x["ok"]]
    worst = max((x for x in res if x.get("tol")), key=lambda x: abs(x["abs_diff"]) / x["tol"], default=res[0])
    out = {"schema": "research_v2_r3_0.reconciliation/1", "at": RX.timestamp(), "labels_sha256": lab.sha256, "n_compared": len(res), "n_failed": len(failed), "failed": failed,
           "worst_key": worst["key"], "worst": worst, "per_seed_oracle_gap": summary, "lomo": lomo_out, "joint_definitions": {**joint_defs, "values_E6": joint_both},
           "rmse_plus6_K": {str(s): {act: float(rmse[si, aj]) for aj, act in enumerate(RX.ACTION_ORDER)} for si, s in enumerate(RX.SEEDS)}, "comparisons": res, "ok": not failed}
    sha = RX.atomic_json(run / "labels/reconciliation.json", out)
    RX.ledger_add("reconcile", stage="reconcile", ok=not failed, sha256=sha, n_failed=len(failed), **_cpu(t0))
    if failed:
        RX.mark_blocked("BLOCKED_RECONCILIATION", f"{len(failed)} reconciliation items differ from the published R2.5 tables (worst {worst['key']})")
        print("RECONCILE FAILED", json.dumps(failed[:5]), flush=True); return 3
    RX.set_state("R30_RECONCILED", reconciliation_sha256=sha)
    print("RECONCILE", json.dumps({"n": len(res), "failed": 0, "worst": worst["key"], "abs_diff": worst.get("abs_diff"), "tol": worst.get("tol"), **_cpu(t0)}), flush=True)
    return 0


# ================================================================================================== fit / predict
def _load_features(bd, run: Path) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    b = bd.stage_file("features", "features.npz")
    with np.load(b.path, allow_pickle=False) as z:
        X = {"T": np.array(z["X_T"]), "Td": np.array(z["X_Td"]), "TD": np.array(z["X_TD"])}; cl = np.array(z["clusters"])
    for fs, cols in RX.FEATURE_SETS.items():
        if X[fs].shape != (2, 48, len(cols)) or not np.isfinite(X[fs]).all():
            raise SystemExit(f"features {fs} shape {X[fs].shape}")
    return X, cl, b.sha256


def _load_labels(bd, run: Path) -> tuple[dict[str, np.ndarray], str]:
    b = bd.stage_file("labels", "labels.npz")
    with np.load(b.path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in ("L_t2m_mse", "sse", "ws10", "strata_sse", "strata_ws10", "arms", "ids", "seeds", "clusters")}, b.sha256


def stage_fit(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    if RX.read_state().get("state") != "R30_RECONCILED":
        raise SystemExit("fit requires R30_RECONCILED")
    if (run / "models/manifest.json").exists():
        raise SystemExit("fit already done")
    lock = _lock(run)
    bd = BX.R30Binding("r30_fit", lock=lock, run_dir=run)
    X, cl, fsha = _load_features(bd, run); lab, lsha = _load_labels(bd, run)
    L6 = lab["L_t2m_mse"][:, :, :, RX.PRIMARY_LEAD_INDEX]        # +6h labels only; lomo_fit indexes training rows per fold, held-out rows never touched
    models = MD.lomo_fit(X, L6, cl, RX.fold_table(), RX.RIDGE_LAMBDA)
    models.update({"schema": "research_v2_r3_0.models/1", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), "features_sha256": fsha, "labels_sha256": lsha,
                   "labels_visible_to_fit": "+6h global T2M MSE of the training cycles of each fold only (held-out rows never indexed by the fitting code)", "train_value_domain": "V = L(E1) − L(a), K²"})
    sha = RX.atomic_json(run / "models/models.json", models)
    RX.atomic_json(run / "models/manifest.json", {"schema": "research_v2_r3_0.stage_manifest/1", "stage": "models", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), **_cpu(t0), "artefacts": {"models.json": {"sha256": sha}}})
    RX.ledger_add("fit", stage="fit", ok=True, sha256=sha, **_cpu(t0))
    print("FIT", json.dumps({"sha256": sha, "fc_fixed": {s: [f["seeds"][s]["fc_fixed_action"] for f in models["folds"]] for s in ("42", "43")}, **_cpu(t0)}), flush=True)
    return 0


def stage_predict(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    if RX.read_state().get("state") != "R30_RECONCILED":
        raise SystemExit("predict requires R30_RECONCILED (after fit)")
    if (run / "predictions/manifest.json").exists():
        raise SystemExit("predictions already frozen — refusing to overwrite")
    lock = _lock(run)
    bd = BX.R30Binding("r30_predict", lock=lock, run_dir=run)
    X, cl, _ = _load_features(bd, run)
    bm = bd.stage_file("models", "models.json"); models = json.loads(bm.path.read_text())
    out = MD.lomo_predict(models, X, cl)
    arrays = {f"dec_{st}": np.stack([out["decisions"][st][str(s)] for s in RX.SEEDS]) for st in out["decisions"]}
    arrays.update({f"detail_{st}": np.stack([out["detail"][st][str(s)] for s in RX.SEEDS]) for st in RX.LEARNED})
    arrays.update({"ids": np.array(RX.FIXED_IDS), "seeds": np.array(RX.SEEDS), "clusters": cl, "actions": np.array(RX.ACTION_ORDER)})
    sha = RX.atomic_npz(run / "predictions/predictions.npz", **arrays)
    rows = [{"strategy": st, "seed": s, "sample_id": sid, "month": int(RX.MONTHS[ci]), "hour": int(RX.HOURS[ci]), "fold": int(cl[ci]), "action": RX.ACTION_ORDER[out["decisions"][st][str(s)][ci]]}
            for st in out["decisions"] for si, s in enumerate(RX.SEEDS) for ci, sid in enumerate(RX.FIXED_IDS)]
    pd.DataFrame(rows).to_csv(run / "predictions/oof_decisions.csv", index=False)
    RX.atomic_json(run / "predictions/manifest.json", {"schema": "research_v2_r3_0.stage_manifest/1", "stage": "predictions", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), **_cpu(t0),
                                                       "artefacts": {"predictions.npz": {"sha256": sha}, "oof_decisions.csv": {"sha256": RX.sha_file(run / "predictions/oof_decisions.csv")}}, "models_sha256": bm.sha256, "frozen_before_scoring": True})
    RX.ledger_add("predict", stage="predict", ok=True, sha256=sha, **_cpu(t0))
    RX.set_state("R30_PREDICTED", predictions_sha256=sha, models_sha256=bm.sha256)
    print("PREDICT", json.dumps({"sha256": sha, **_cpu(t0)}), flush=True)
    return 0


# ================================================================================================== score
def stage_score(run: Path, a) -> int:
    t0 = time.time(); _guard(a); RX.check_budget()
    st0 = RX.read_state().get("state")
    recoverable = st0 == "R30_BLOCKED" and RX.blocked_marker() == "BLOCKED_ENGINEERING" and (run / "predictions/manifest.json").exists()
    if st0 != "R30_PREDICTED" and not recoverable:
        raise SystemExit(f"score requires R30_PREDICTED (state {st0}, marker {RX.blocked_marker()})")
    if (run / "score/decision.json").exists():
        raise SystemExit("score already done")
    lock = _lock(run)
    bd = BX.R30Binding("r30_score", lock=lock, run_dir=run)
    bp = bd.stage_file("predictions", "predictions.npz")
    with np.load(bp.path, allow_pickle=False) as z:
        pred = {k: np.array(z[k]) for k in z.files}
    X, cl, fsha = _load_features(bd, run); lab, lsha = _load_labels(bd, run)
    L = lab["L_t2m_mse"]; L6 = L[:, :, :, RX.PRIMARY_LEAD_INDEX]
    stats = bd.frozen_stats(); weights = np.asarray(stats["weights"]); std = np.asarray(stats["std"])
    bd.frozen_static()
    eta = float(lock["eta_pct"])
    draws = RS.season_cluster_draws({c: R25.season_of(c + 1) for c in range(12)}, n_boot=RX.BOOT["n"], seed=RX.BOOT["seed"])
    if draws.shape != (RX.BOOT["n"], 12):
        raise SystemExit("bootstrap draws malformed")
    # ---------------------------------------------------------------- decisions per strategy (seed × cycle), one decision for all leads
    dec = SC.fixed_decisions()
    for st in ("fc-fixed",) + RX.LEARNED:
        dec[st] = {str(s): pred[f"dec_{st}"][si] for si, s in enumerate(RX.SEEDS)}
    oracle_pl = SC.oracle_decisions_per_lead(L)
    dec["Oracle+6h"] = SC.oracle_plus6_persisted(L)["Oracle+6h"]
    Lsel = {st: SC.cycle_losses(dec[st], L) for st in dec}
    Lsel["Oracle"] = SC.cycle_losses_per_lead(oracle_pl, L)
    strategies = list(SC.STRAT)
    mse = {st: SC.pooled_mse(Lsel[st]) for st in strategies}             # [2, 4]
    rmse = {st: SC.rmse_from_mse(mse[st]) for st in strategies}
    # ---------------------------------------------------------------- oracle exceedance stop (scoring error)
    exceed = [{"strategy": st, "seed": RX.SEEDS[si], "lead": LEADS[hi], "mse": float(mse[st][si, hi]), "oracle": float(mse["Oracle"][si, hi])}
              for st in strategies if st != "Oracle" for hi in range(4) for si in range(2) if mse[st][si, hi] < mse["Oracle"][si, hi] * (1.0 - RX.TOL["oracle_capture_tol"])]
    if exceed:
        RX.mark_blocked("BLOCKED_SCORING_ERROR", f"strategy pooled MSE below the per-cycle oracle: {exceed[:3]}"); raise SystemExit(f"scoring error: {exceed[:3]}")
    # ---------------------------------------------------------------- gains vs references (point, per seed + joint)
    refs = {"vs_E6": "E6", "vs_Calendar": "Calendar", "vs_fc-fixed": "fc-fixed", "vs_NC": "E1", "vs_REAL": "E2"}
    gain_rows = []
    for st in strategies:
        for rn, ref in refs.items():
            for hi, h in enumerate(LEADS):
                gs = SC.gain_pct(rmse[st][:, hi], rmse[ref][:, hi])
                gain_rows.append({"strategy": st, "comparison": rn, "lead_h": h, "gain_s42_pct": float(gs[0]), "gain_s43_pct": float(gs[1]), "gain_joint_pct": float(gs.mean()),
                                  "rmse_strategy_s42_K": float(rmse[st][0, hi]), "rmse_strategy_s43_K": float(rmse[st][1, hi]), "rmse_ref_s42_K": float(rmse[ref][0, hi]), "rmse_ref_s43_K": float(rmse[ref][1, hi]),
                                  "abs_diff_s42_K": float(rmse[st][0, hi] - rmse[ref][0, hi]), "abs_diff_s43_K": float(rmse[st][1, hi] - rmse[ref][1, hi]),
                                  "mse_strategy_s42": float(mse[st][0, hi]), "mse_strategy_s43": float(mse[st][1, hi]), "mse_ref_s42": float(mse[ref][0, hi]), "mse_ref_s43": float(mse[ref][1, hi]),
                                  "den": "per seed 48×DEN_UNIT = 880012.907264 (global)", "n_cycles": 48})
    gains = pd.DataFrame(gain_rows); gains.to_csv(run / "score/gains_by_lead.csv", index=False)
    # ---------------------------------------------------------------- capture (per seed, joint; NA rule; > 1 = stop)
    cap_rows = []
    for st in strategies:
        if st.startswith("Oracle"):
            continue
        for hi, h in enumerate(LEADS):
            c = SC.capture(mse[st][:, hi], mse["E6"][:, hi], mse["Oracle"][:, hi], eta)
            for e in c["per_seed"]:
                cap_rows.append({"strategy": st, "lead_h": h, "group": f"s{e['seed']}", "capture": e["capture"], "den_mse": e["den_mse"], "den_rel_rmse_pct": e["den_rel_rmse_pct"], "na_reason": e["na_reason"]})
            cap_rows.append({"strategy": st, "lead_h": h, "group": "joint", "capture": c["joint"], "den_mse": None, "den_rel_rmse_pct": None, "na_reason": None if c["joint"] is not None else "some seed NA"})
            if c["joint"] is not None and c["joint"] > 1.0 + RX.TOL["oracle_capture_tol"]:
                RX.mark_blocked("BLOCKED_SCORING_ERROR", f"capture > 1 for {st} +{h}h"); raise SystemExit("capture exceeds oracle")
    pd.DataFrame(cap_rows).to_csv(run / "score/capture_by_lead.csv", index=False)
    # ---------------------------------------------------------------- bootstrap: refit per draw (main interval) + fixed-OOF sensitivity
    dec_b, mult = {}, {}
    for si, s in enumerate(RX.SEEDS):
        t1 = time.time(); res = SC.bootstrap_refit_decisions(X, L6, draws, cl, si, RX.RIDGE_LAMBDA)
        dec_b[str(s)] = res["dec"]; mult[str(s)] = res["mult"]
        RX.ledger_add("bootstrap_refit", stage="score", seed=s, **_cpu(t1))
    w_cycle = {s: mult[s][:, cl] for s in mult}                                            # [5000, 48] multiplicity weights per cycle
    boot_rmse = {"refit": {}, "fixed": {}}
    for mode in ("refit", "fixed"):
        for st in strategies:
            per_seed = []
            for si, s in enumerate(RX.SEEDS):
                if st == "Oracle":
                    Lb = np.broadcast_to(Lsel[st][si], (RX.BOOT["n"], 48, 4))
                elif mode == "fixed" or st in SC.FIXED_DEC or st == "Oracle+6h":
                    Lb = np.broadcast_to(Lsel[st][si], (RX.BOOT["n"], 48, 4))
                else:
                    Lb = L[si][np.arange(48)[None, :], dec_b[str(s)][st], :]
                per_seed.append(SC.weighted_pooled_rmse(Lb, mult[str(s)], cl))            # [5000, 4]
            boot_rmse[mode][st] = np.stack(per_seed)                                        # [2, 5000, 4]
    boot_gain_rows = []
    for mode in ("refit", "fixed"):
        for st in strategies:
            for rn, ref in refs.items():
                for hi, h in enumerate(LEADS):
                    gs = SC.gain_pct(boot_rmse[mode][st][:, :, hi], boot_rmse[mode][ref][:, :, hi])
                    gj = gs.mean(axis=0); sm = SC.summ(gj)
                    boot_gain_rows.append({"mode": mode, "strategy": st, "comparison": rn, "lead_h": h, "joint_mean_pct": sm["mean"], "joint_lo95_pct": sm["lo"], "joint_hi95_pct": sm["hi"], "joint_frac_le_0": sm["frac_le_0"],
                                           "s42_lo95_pct": SC.summ(gs[0])["lo"], "s42_hi95_pct": SC.summ(gs[0])["hi"], "s43_lo95_pct": SC.summ(gs[1])["lo"], "s43_hi95_pct": SC.summ(gs[1])["hi"], "n_boot": RX.BOOT["n"]})
    boot_gains = pd.DataFrame(boot_gain_rows); boot_gains.to_csv(run / "score/bootstrap_gains_by_lead.csv", index=False)
    capb_rows = []
    for st in ("fc-fixed", "Calendar", "FVL-Ridge", "FVL-Ridge-Td", "Pairwise"):
        for hi, h in enumerate(LEADS):
            per_seed = []; n_na = 0
            for si in range(2):
                e6_ = boot_rmse["refit"]["E6"][si, :, hi] ** 2; s_ = boot_rmse["refit"][st][si, :, hi] ** 2; o_ = boot_rmse["refit"]["Oracle"][si, :, hi] ** 2
                den_ = e6_ - o_; rel = 100.0 * (1.0 - np.sqrt(o_ / e6_)); ok = (den_ > 0) & (rel > eta)
                per_seed.append(np.where(ok, (e6_ - s_) / np.where(ok, den_, 1.0), np.nan)); n_na += int((~ok).sum())
            cj = np.nanmean(np.stack(per_seed), axis=0); sm = SC.summ(cj[np.isfinite(cj)])
            capb_rows.append({"strategy": st, "lead_h": h, "joint_mean": sm["mean"], "joint_lo95": sm["lo"], "joint_hi95": sm["hi"], "n_draws_used": int(np.isfinite(cj).sum()), "n_na_seed_draws": n_na})
    pd.DataFrame(capb_rows).to_csv(run / "score/bootstrap_capture_by_lead.csv", index=False)
    # ---------------------------------------------------------------- leave-one-cluster-out refits (12)
    loco_rows = []
    loco_dec = {str(s): SC.loco_refit_decisions(X, L6, cl, si, RX.RIDGE_LAMBDA) for si, s in enumerate(RX.SEEDS)}
    for c in range(12):
        keep = cl != c; entry = {"dropped_cluster": c, "dropped_month": c + 1, "n_cycles": int(keep.sum())}
        for st in ("fc-fixed",) + RX.LEARNED:
            gs = []
            for si, s in enumerate(RX.SEEDS):
                d = loco_dec[str(s)][c][st]; idx = np.flatnonzero(keep)
                gs.append(float(SC.gain_pct(math.sqrt(L[si][idx, d[idx], 0].mean()), math.sqrt(L[si][idx, SC.FIXED_DEC["E6"], 0].mean()))))
            entry[f"{st}_vs_E6_s42_pct"] = gs[0]; entry[f"{st}_vs_E6_s43_pct"] = gs[1]; entry[f"{st}_vs_E6_joint_pct"] = float(np.mean(gs))
        ors = [float(SC.gain_pct(math.sqrt(L[si][keep].min(axis=1)[:, 0].mean()), math.sqrt(L[si][keep, SC.FIXED_DEC["E6"], 0].mean()))) for si in range(2)]
        entry["Oracle_vs_E6_joint_pct"] = float(np.mean(ors)); loco_rows.append(entry)
    loco = pd.DataFrame(loco_rows); loco.to_csv(run / "score/loco_refits.csv", index=False)
    # ---------------------------------------------------------------- seven metrics / regions (point + refit bootstrap)
    nums = SC.region_numerators(lab["sse"], lab["ws10"], lab["strata_sse"], lab["strata_ws10"], weights, std)
    den_unit = nums["den_unit"]; num = nums["num"]
    pooled = {}; boot_pooled = {}
    arm_lut = {s: np.array([RX.ARMS.index(R25.action_arm(act, s)) for act in RX.ACTION_ORDER]) for s in RX.SEEDS}       # action idx → arm idx
    for st in strategies:
        for hi, h in enumerate(LEADS):
            for si, s in enumerate(RX.SEEDS):
                d = oracle_pl[h][str(s)] if st == "Oracle" else dec[st][str(s)]
                aidx = arm_lut[s][d]
                db = dec_b[str(s)][st] if (st not in SC.FIXED_DEC and st != "Oracle" and st != "Oracle+6h") else None
                aidx_b = arm_lut[s][db] if db is not None else None
                for reg in RX.REGIONS:
                    ns = num[reg][hi][aidx, np.arange(48), :]                                               # [48, metric]
                    pooled[(st, h, s, reg)] = SC.metric_rmse_from_num(ns, den_unit[reg])
                    nsb = num[reg][hi][aidx_b, np.arange(48)[None, :], :] if aidx_b is not None else np.broadcast_to(ns, (RX.BOOT["n"], 48, len(RX.ALL_METRICS)))
                    boot_pooled[(st, h, s, reg)] = SC.metric_rmse_from_num(nsb, den_unit[reg], w_cycle[str(s)])
    abs_rows = []
    units = {"Z500": "m2/s2", "T850": "K", "T2M": "K", "WS10": "m/s", "MSLP": "Pa", "Q700": "kg/kg", "WV850": "m/s", "J": "dimensionless"}
    for (st, h, s, reg), p in pooled.items():
        for mi, m in enumerate(RX.ALL_METRICS):
            abs_rows.append({"strategy": st, "lead_h": h, "seed": s, "region": reg, "metric": m, "rmse": float(p[mi]), "unit": units[m], "den": den_unit[reg] * 48, "n_cycles": 48})
    abs_df = pd.DataFrame(abs_rows)
    joint = abs_df.groupby(["strategy", "lead_h", "region", "metric"], as_index=False).agg(rmse_joint=("rmse", "mean"), rmse_s42=("rmse", lambda x: float(x.iloc[0])), rmse_s43=("rmse", lambda x: float(x.iloc[1])),
                                                                                             unit=("unit", "first"), den=("den", "first"), n_cycles=("n_cycles", "first"))
    joint.to_csv(run / "score/metrics_by_lead_strategy.csv", index=False)
    cmp_rows = []
    for st in strategies:
        for h in LEADS:
            for reg in RX.REGIONS:
                for rn, ref in (("vs_E6", "E6"), ("vs_NC", "E1")):
                    for mi, m in enumerate(RX.ALL_METRICS):
                        ps = np.stack([pooled[(st, h, s, reg)][mi] for s in RX.SEEDS]); pr = np.stack([pooled[(ref, h, s, reg)][mi] for s in RX.SEEDS])
                        bs = np.stack([boot_pooled[(st, h, s, reg)][:, mi] for s in RX.SEEDS]); br = np.stack([boot_pooled[(ref, h, s, reg)][:, mi] for s in RX.SEEDS])
                        g_ = SC.gain_pct(ps, pr); gb = SC.gain_pct(bs, br); gj = gb.mean(axis=0); sm = SC.summ(gj)
                        cmp_rows.append({"strategy": st, "lead_h": h, "region": reg, "metric": m, "comparison": rn, "gain_s42_pct": float(g_[0]), "gain_s43_pct": float(g_[1]), "gain_joint_pct": float(g_.mean()),
                                         "ci95_lo_pct": sm["lo"], "ci95_hi_pct": sm["hi"], "frac_le_0": sm["frac_le_0"], "boot_mode": "refit", "n_boot": RX.BOOT["n"]})
    cmp_df = pd.DataFrame(cmp_rows); cmp_df.to_csv(run / "score/metric_comparisons_by_lead.csv", index=False)
    risk_metrics = ["T2M", "MSLP", "Z500", "WV850", "WS10"]
    cmp_df[(cmp_df.comparison == "vs_E6") & cmp_df.metric.isin(risk_metrics)].to_csv(run / "score/risk_vs_E6.csv", index=False)
    cmp_df[(cmp_df.strategy == "E6") & (cmp_df.comparison == "vs_NC") & cmp_df.metric.isin(risk_metrics)].to_csv(run / "score/inherited_risk_E6_vs_NC.csv", index=False)
    # ---------------------------------------------------------------- protections per strategy / lead / seed vs same-seed NC
    fid_rows = list(csv.DictReader(io.StringIO(bd.read_bytes(bd.bind("r25_fidelity")).decode())))
    fid_rows += list(csv.DictReader(io.StringIO(bd.read_bytes(bd.bind("r25_r2ext_fidelity")).decode())))       # old arms' native fidelity (R2.5 merged both)
    prot_pub = pd.read_csv(io.BytesIO(bd.read_bytes(bd.bind("published", name="protections_by_lead"))))
    strata_masks = ST.StaticFields().strata(); strata_den = {k: float(MT.den_of_mask(v, MT.lat_weights())) for k, v in strata_masks.items()}
    den_point = 48.0 * float(MT.DEN_UNIT); cyc_ar = np.arange(48)
    prot_rows = []; prot_detail = {}
    for st in strategies:
        if st == "Oracle+6h":
            continue
        for hi, h in enumerate(LEADS):
            for si, s in enumerate(RX.SEEDS):
                d = oracle_pl[h][str(s)] if st == "Oracle" else dec[st][str(s)]
                aidx = arm_lut[s][d]; nidx = arm_lut[s][np.zeros(48, dtype=np.int64)]
                chosen = {(RX.FIXED_IDS[c], RX.ARMS[ai]) for c, ai in enumerate(aidx)}
                fid_sel = SC.fidelity_summary([r for r in fid_rows if (r["cycle"], r["arm"]) in chosen], [RX.ARMS[i] for i in aidx])
                fl = SC.protection_flags(lab["sse"][hi, aidx, cyc_ar].sum(0), float(lab["ws10"][hi, aidx, cyc_ar].sum()), {r: lab["strata_sse"][hi, k, aidx, cyc_ar] for k, r in enumerate(RX.STRATA)},
                                         {r: lab["strata_ws10"][hi, k, aidx, cyc_ar] for k, r in enumerate(RX.STRATA)},
                                         lab["sse"][hi, nidx, cyc_ar].sum(0), float(lab["ws10"][hi, nidx, cyc_ar].sum()), {r: lab["strata_sse"][hi, k, nidx, cyc_ar] for k, r in enumerate(RX.STRATA)},
                                         {r: lab["strata_ws10"][hi, k, nidx, cyc_ar] for k, r in enumerate(RX.STRATA)}, weights, std, den_point, strata_den, RX.HOURS, h, fid_sel)
                prot_detail[f"{st}|{h}|s{s}"] = fl
                prot_rows.append({"strategy": st, "lead_h": h, "seed": s, "vs": f"NC{s}", **{f"flag_{k}": v for k, v in fl["flags"].items()}, "any_flag": fl["any_flag"],
                                  "surface_max_pct": fl["surface_max_pct"], "seven_max_pct": fl["seven_max_pct"], "groups_max_pct": fl["groups_max_pct"], "ocean_06_18_max_pct": fl["ocean_06_18_max_pct"], "w1000_pct": fl["w1000_pct"],
                                  "fidelity": fid_sel})
    prot = pd.DataFrame(prot_rows); prot.to_csv(run / "score/protections_by_strategy.csv", index=False)
    RX.atomic_json(run / "score/protections_by_strategy.json", {"rows": prot_detail, "rule": "R2.5 same-seed NC protections inherited; flags are reported risks, never post-hoc deletions"})
    flag_cols = [c for c in prot.columns if c.startswith("flag_")]
    new_flags = []
    for _, r in prot.iterrows():
        if r.strategy in ("E1", "E2", "E6"):
            continue
        e6row = prot[(prot.strategy == "E6") & (prot.lead_h == r.lead_h) & (prot.seed == r.seed)].iloc[0]
        for c in flag_cols:
            if bool(r[c]) and not bool(e6row[c]):
                new_flags.append({"strategy": r.strategy, "lead_h": int(r.lead_h), "seed": int(r.seed), "flag": c, "e6_same_flag": False})
    pd.DataFrame(new_flags, columns=["strategy", "lead_h", "seed", "flag", "e6_same_flag"]).to_csv(run / "score/new_protection_flags_vs_E6.csv", index=False)
    e5_known = prot_pub[(prot_pub.action == "E5") & (prot_pub.any_flag.astype(str).isin([True, "True"]))] if "action" in prot_pub.columns else prot_pub.iloc[0:0]
    # ---------------------------------------------------------------- switch diagnostics, frequency, rank hit, per-month (primary +6h)
    sw_rows = []; freq_rows = []; month_rows = []
    for st in strategies:
        if st in SC.FIXED_DEC or st.startswith("Oracle"):
            continue
        for si, s in enumerate(RX.SEEDS):
            d = dec[st][str(s)]; e6i = SC.FIXED_DEC["E6"]; or6 = oracle_pl[6][str(s)]
            sw = d != e6i; dL = L[si, cyc_ar, d, 0] - L[si, cyc_ar, e6i, 0]
            sw_rows.append({"strategy": st, "seed": s, "n_switch": int(sw.sum()), "switch_rate": float(sw.mean()), "n_switch_gain": int((sw & (dL < 0)).sum()), "n_switch_loss": int((sw & (dL > 0)).sum()),
                            "n_switch_tie": int((sw & (dL == 0)).sum()), "mse_diff_total_vs_E6": float(dL.mean()), "mse_contrib_switched": float(dL[sw].sum() / 48),
                            "mse_contrib_per_switch": float(dL[sw].mean()) if sw.any() else 0.0, "rank_hit_rate_vs_oracle_plus6": float((d == or6).mean()),
                            "n_E5_chosen": int((d == RX.ACTION_ORDER.index("E5")).sum())})
            for aj, act in enumerate(RX.ACTION_ORDER):
                freq_rows.append({"strategy": st, "seed": s, "action": act, "count": int((d == aj).sum()), "fraction": float((d == aj).mean()),
                                  "mean_dL_vs_E6_when_chosen": float(dL[d == aj].mean()) if (d == aj).any() else None, "oracle_freq": float((or6 == aj).mean())})
            for m in range(12):
                sel = cl == m
                month_rows.append({"strategy": st, "seed": s, "month": m + 1, "mse_strategy": float(L[si][sel, d[sel], 0].mean()), "mse_E6": float(L[si][sel, e6i, 0].mean()),
                                   "mse_diff_E6_minus_strategy": float(L[si][sel, e6i, 0].mean() - L[si][sel, d[sel], 0].mean())})
    pd.DataFrame(sw_rows).to_csv(run / "score/switch_diagnostics.csv", index=False)
    pd.DataFrame(freq_rows).to_csv(run / "score/action_frequency.csv", index=False)
    pd.DataFrame(month_rows).to_csv(run / "score/monthly_contribution.csv", index=False)
    # ---------------------------------------------------------------- verdict (locked rules)
    thr = max(RX.VERDICT["practical_gain_pct"], 2 * eta)
    def bg(mode, st, rn, h):
        return boot_gains[(boot_gains["mode"] == mode) & (boot_gains.strategy == st) & (boot_gains.comparison == rn) & (boot_gains.lead_h == h)].iloc[0]
    pg = gains[(gains.strategy == "FVL-Ridge") & (gains.lead_h == 6)].set_index("comparison")
    main_b = bg("refit", "FVL-Ridge", "vs_E6", 6)
    loco_fvl = loco["FVL-Ridge_vs_E6_joint_pct"].values
    ocean_t2m = cmp_df[(cmp_df.strategy == "FVL-Ridge") & (cmp_df.comparison == "vs_E6") & (cmp_df.lead_h == 6) & (cmp_df.region == "ocean") & (cmp_df.metric == "T2M")].iloc[0]
    new_flags_6h = [f for f in new_flags if f["lead_h"] == 6 and f["strategy"] == "FVL-Ridge"]
    crit = {"joint_gain_vs_E6_ge_threshold": bool(float(pg.loc["vs_E6", "gain_joint_pct"]) >= thr),
            "ci95_lo_vs_E6_gt_0": bool(float(main_b.joint_lo95_pct) > 0),
            "both_seeds_positive_vs_E6": bool(float(pg.loc["vs_E6", "gain_s42_pct"]) > 0 and float(pg.loc["vs_E6", "gain_s43_pct"]) > 0),
            "all_12_loco_joint_positive_vs_E6": bool((loco_fvl > 0).all()),
            "joint_positive_vs_Calendar": bool(float(pg.loc["vs_Calendar", "gain_joint_pct"]) > 0),
            "joint_positive_vs_fc_fixed": bool(float(pg.loc["vs_fc-fixed", "gain_joint_pct"]) > 0),
            "no_new_protection_trigger_at_6h": len(new_flags_6h) == 0,
            "ocean_t2m_vs_E6_ci_not_entirely_negative": bool(float(ocean_t2m.ci95_hi_pct) >= 0),
            "threshold_pct": thr}
    reasons = [k for k, v in crit.items() if v is False]
    cal = float(pg.loc["vs_Calendar", "gain_joint_pct"])
    if all(v for k, v in crit.items() if k != "threshold_pct"):
        verdict = "R31_REVIEW"
    elif crit["no_new_protection_trigger_at_6h"] and float(main_b.joint_hi95_pct) < thr:
        verdict = "FIXED_BASELINE"
    else:
        verdict = "REVIEW_INCONCLUSIVE"
    cal_note = "FVL-Ridge point estimate above Calendar at +6h" if cal > 0 else "Calendar rule comparable or better at +6h (simple-rule result reported; independent state-feature contribution not confirmed)"
    # ---------------------------------------------------------------- decision file + tables
    tables = {Path(p).name: p for p in ["score/gains_by_lead.csv", "score/bootstrap_gains_by_lead.csv", "score/capture_by_lead.csv", "score/bootstrap_capture_by_lead.csv", "score/loco_refits.csv",
                                        "score/metrics_by_lead_strategy.csv", "score/metric_comparisons_by_lead.csv", "score/risk_vs_E6.csv", "score/inherited_risk_E6_vs_NC.csv",
                                        "score/protections_by_strategy.csv", "score/protections_by_strategy.json", "score/new_protection_flags_vs_E6.csv", "score/switch_diagnostics.csv",
                                        "score/action_frequency.csv", "score/monthly_contribution.csv"]}
    main6 = {st: {"rmse_joint_K": float(rmse[st][:, 0].mean()), "gain_vs_E6_joint_pct": float(gains[(gains.strategy == st) & (gains.lead_h == 6) & (gains.comparison == "vs_E6")].gain_joint_pct.iloc[0]),
                  "gain_vs_E6_s42_pct": float(gains[(gains.strategy == st) & (gains.lead_h == 6) & (gains.comparison == "vs_E6")].gain_s42_pct.iloc[0]),
                  "gain_vs_E6_s43_pct": float(gains[(gains.strategy == st) & (gains.lead_h == 6) & (gains.comparison == "vs_E6")].gain_s43_pct.iloc[0]),
                  "ci95_refit_vs_E6": [float(bg("refit", st, "vs_E6", 6).joint_lo95_pct), float(bg("refit", st, "vs_E6", 6).joint_hi95_pct)],
                  "ci95_fixed_vs_E6": [float(bg("fixed", st, "vs_E6", 6).joint_lo95_pct), float(bg("fixed", st, "vs_E6", 6).joint_hi95_pct)]} for st in strategies}
    decision = {"schema": "research_v2_r3_0.decision/1", "experiment_id": RX.EXP_ID, "run_id": RX.RUN_ID, "stage": "score", "at": RX.timestamp(), "git_head": RX.git_head(),
                "status": "R30_COMPLETE", "verdict": verdict, "verdict_rules": RX.VERDICT["rules"], "verdict_criteria": crit, "unmet": reasons, "calendar_note": cal_note,
                "predictions_sha256": bp.sha256, "labels_sha256": lsha, "features_sha256": fsha, "models_sha256": bd.stage_file("models", "models.json").sha256,
                "reconciliation_sha256": RX.sha_file(run / "labels/reconciliation.json"), "eta_pct": eta, "practical_threshold_pct": thr,
                "primary": "+6h global T2M, FVL-Ridge vs E6, joint = equal-weight mean of two seed gains", "main_plus6": main6, "oracle_exceedance": exceed,
                "new_protection_flags_vs_E6": new_flags,
                "e5_known_lead0_risk": {"published_rows": e5_known[["condition", "action", "seed", "any_flag"]].astype(str).to_dict("records") if len(e5_known) else [],
                                        "note": "known R2.5 risk; reported where E5 is chosen, never deleted post hoc"},
                "e5_chosen_counts": {f"{r['strategy']}|s{r['seed']}": int(r["n_E5_chosen"]) for r in sw_rows if r["n_E5_chosen"] > 0},
                "meta_inference_dependency": FT.META_INFERENCE_DEPENDENCY, "bootstrap": {**RX.BOOT, "draws_sha256": RX.sha_array(draws)},
                "secondary_leads_note": "same +6h-trained decision applied to +12/18/24h; capture at a secondary lead is 'realisation beyond best fixed' only where E6 is still the fixed-best action",
                "budget": RX.budget_snapshot(), "resource": RX.RESOURCE, "stop_rule": "STOP after score; research review; no R2.5-C / R3.1 / R4-DIO / year expansion / unsealing"}
    dec_sha = RX.atomic_json(run / "score/decision.json", decision)
    RX.atomic_json(run / "score/manifest.json", {"schema": "research_v2_r3_0.stage_manifest/1", "stage": "score", "run_id": RX.RUN_ID, "at": RX.timestamp(), "git_head": RX.git_head(), **_cpu(t0),
                                                 "artefacts": {n: {"sha256": RX.sha_file(run / p)} for n, p in tables.items()} | {"decision.json": {"sha256": dec_sha}}})
    pub = _publish(tables | {"decision.json": "score/decision.json"} | {"label_verification.json": "labels/label_verification.json", "reconciliation.json": "labels/reconciliation.json",
                    "features_checks.json": "features/features_checks.json", "oof_decisions.csv": "predictions/oof_decisions.csv", "per_cycle_labels_plus6.csv": "labels/per_cycle_labels_plus6.csv",
                    "features_TD.csv": "features/features_TD.csv", "folds.csv": "prereg/folds.csv", "actions_table.csv": "prereg/actions_table.csv",
                    "permission_checks.json": "prereg/permission_checks.json", "protocol.json": "prereg/protocol.json", "preregistration.json": "prereg/preregistration.json"}, run)
    RX.ledger_add("score", stage="score", ok=True, sha256=dec_sha, verdict=verdict, published=pub, recovered_from=st0 if recoverable else None, **_cpu(t0))
    if recoverable:
        (run / "BLOCKED_ENGINEERING").rename(run / f"RESOLVED_BLOCKED_ENGINEERING_{RX.utc_stamp()}")
    RX.set_state("R30_COMPLETE", decision_sha256=dec_sha, verdict=verdict)
    print("SCORE", json.dumps({"verdict": verdict, "unmet": reasons, "FVL_vs_E6": main6["FVL-Ridge"], "Calendar_vs_E6": main6["Calendar"], "fc_fixed_vs_E6": main6["fc-fixed"],
                                "Oracle_vs_E6": main6["Oracle"], "Oracle+6h_vs_E6": main6["Oracle+6h"], "decision_sha256": dec_sha, **_cpu(t0)}), flush=True)
    return 0


# ================================================================================================== run
def cmd_run(run: Path, a) -> int:
    t0 = time.time()
    for fn in (stage_prereg, stage_features, stage_labels, stage_reconcile, stage_fit, stage_predict, stage_score):
        RX.check_budget(time.time() - t0)
        rc = fn(run, a)
        if rc:
            return rc
    RX.ledger_add("run", stage="run", ok=True, **_cpu(t0))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prereg", "features", "labels", "reconcile", "fit", "predict", "score", "run"])
    ap.add_argument("--record", default="auto", help="consistency record path or auto (default: newest valid PASS)")
    a = ap.parse_args()
    RX.require_run_id()
    run = Path(RX.ensure_run_root()["run_dir"])
    stages = {"prereg": stage_prereg, "features": stage_features, "labels": stage_labels, "reconcile": stage_reconcile, "fit": stage_fit, "predict": stage_predict, "score": stage_score, "run": cmd_run}
    try:
        return stages[a.stage](run, a)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.format_exc(); RX.ledger_add("error", stage=a.stage, error=repr(e), traceback=tb[-3000:])
        if RX.RUN_DIR and RX.RUN_DIR.exists() and RX.read_state().get("state") not in ("R30_COMPLETE", "R30_BLOCKED"):
            RX.mark_blocked("BLOCKED_ENGINEERING", f"{a.stage}: {e!r}")
        print(tb, file=sys.stderr, flush=True)
        return 4


if __name__ == "__main__":
    sys.exit(main())
