"""R3.0 contract tests (ledger area substage.r3_0_forecast_value_predictability): plan/budget/cohort, role gate refusals before any
opener (wrong seed / time / channel / sealed year / purpose), feature units & masks with analytic answers and counterexamples,
record verification (summary posing as per-cycle data, duplicates, missing keys, unequal denominators, wrong time/seed), constant
columns, exact action ties, all-E6 predictions, analytic oracle / capture, duplicate-month leakage in the bootstrap refit, held-out
label permutation invariance, closed-form ridge against an independent augmented least-squares path and paired two-seed pooling.
Device-independent CPU tests on synthetic data only.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from offgrid_da.research_v2.r3_0 import common as RX
from offgrid_da.research_v2.r3_0 import binding as BX
from offgrid_da.research_v2.r3_0 import features as FT
from offgrid_da.research_v2.r3_0 import labels as LB
from offgrid_da.research_v2.r3_0 import models as MD
from offgrid_da.research_v2.r3_0 import scoring as SC
from offgrid_da.research_v2 import metrics as MT
from offgrid_da.research_v2.r2_5 import common as R25


# ---------------------------------------------------------------------------------------------- helpers
def _synthetic_records(seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed); recs = []
    lat = np.asarray(MT.LAT_W)
    land = np.zeros((121, 240), dtype=bool); land[:60] = True
    for sid in RX.FIXED_IDS:
        cyc = RX.cycle_by_id(sid)
        for arm in RX.ARMS:
            action, s, _ = R25.action_of_arm(arm)
            for h in RX.LEADS_FORECAST:
                sse = rng.random(82) * 10.0
                # make land + ocean close on the global SSE: split by the cos-lat denominator share
                share = float(lat[:60].sum() * 240 / MT.DEN_UNIT)
                st = {}
                for reg in ("land", "ocean", "high_terrain", "low_terrain"):
                    f = share if reg == "land" else (1 - share if reg == "ocean" else 0.3)
                    st[reg] = {"sse": (sse * f).tolist(), "ws10_sse": float(rng.random())}
                init = cyc["valid_utc"]
                from datetime import datetime, timedelta
                t0 = datetime.strptime(init, "%Y-%m-%dT%H:%M:%SZ"); vt = (t0 + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")
                recs.append({"schema": "research_v2_r2_5.score_record/1", "cycle": sid, "sample_id": sid, "init_utc": init, "valid_utc": vt, "target_valid_utc": vt, "seed": int(s),
                             "arm": arm, "replicate": 1, "lead": str(h), "lead_h": h, "role": "main", "den": float(MT.DEN_UNIT), "sse": sse.tolist(),
                             "sse_extra": {"ws10": float(rng.random())}, "strata": st, "month": cyc["month"], "cluster": cyc["cluster"], "season": cyc["season"]})
    return recs


def _candidates(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Synthetic R2.5-style candidate *deltas* (analysis − background) built exactly like r2_5.actions.build_candidate_deltas."""
    xb = (rng.normal(size=(82, 121, 240)) * 100.0).astype(np.float32)
    nc = (xb.astype(np.float64) + rng.normal(size=(82, 121, 240)) * 0.1).astype(np.float32)
    real = (nc.astype(np.float64) + rng.normal(size=(82, 121, 240)) * 0.05).astype(np.float32)
    meta = (nc.astype(np.float64) + rng.normal(size=(82, 121, 240)) * 0.02).astype(np.float32)
    from offgrid_da.research_v2.r2_5 import actions as AC
    c = nc.astype(np.float64) - xb.astype(np.float64); d = real.astype(np.float64) - nc.astype(np.float64); u = AC.split_d(c, d)
    out = {"NC": c.astype(np.float32), "REAL": (real.astype(np.float64) - xb.astype(np.float64)).astype(np.float32), "META": (meta.astype(np.float64) - xb.astype(np.float64)).astype(np.float32)}
    for act in RX.ACTION_ORDER:
        if act in ("E1", "E2"):
            continue
        a1, a2, a3 = RX.ACTION_ALPHA[act]
        out[act] = (c + a1 * u["u1"] + a2 * u["u2"] + a3 * u["u3"]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------------------------- plan / cohort / folds
def test_r30_plan_budget_cohort_actions_folds_and_verdict_config():
    pc = RX.plan_checks()
    assert pc["ok"] and pc["plan_commit_is_ancestor"] and pc["baseline_is_ancestor"]
    assert RX.RESOURCE == {"cpu_threads": 4, "wall_seconds": 7200.0, "disk_gib": 5.0, "gpu_seconds": 0.0}
    assert len(RX.FIXED_IDS) == 48 and RX.FIXED_IDS == R25.FIXED_IDS and RX.ACTION_ORDER == ("E1", "E2", "E4", "E5", "E6", "E7", "E8", "E9", "P3")
    assert RX.PRIMARY_LEAD == 6 and RX.PRIMARY_LEAD_INDEX == 0 and RX.PRIMARY_ACTION == "E6" and RX.SEEDS == (42, 43)
    assert RX.FEATURE_SETS["T"] == RX.TIME_NAMES and len(RX.FEATURE_SETS["Td"]) == 7 and len(RX.FEATURE_SETS["TD"]) == 13
    assert RX.FEATURE_SETS["Td"][4:] == ("d_u1", "d_u2", "d_u3") and RX.FEATURE_SETS["TD"][4:7] == ("d_u1", "d_u2", "d_u3") and RX.FEATURE_SETS["TD"][7:10] == ("m_u1", "m_u2", "m_u3")
    assert RX.RIDGE_LAMBDA == 0.1 and RX.BOOT["n"] == 5000 and RX.BOOT["seed"] == 20261223 and RX.BOOT["per_season"] == 3
    assert RX.VERDICT["practical_gain_pct"] == 0.02 and RX.R25_RECORDS_SHA256.startswith("4d0ad39f")
    # the transcribed R2.5 SHAs must equal the published repository copies (MANIFEST.json) — guards against transcription slips
    man = json.loads((RX.R25_TABLES / "MANIFEST.json").read_text())["files"]
    for key, rel in (("protocol", "prereg/protocol.json"), ("input_lock", "prereg/input_lock.json"), ("thresholds", "prereg/decision_thresholds.json"),
                     ("run_manifest", "formal/run_manifest.json"), ("score_summary", "formal/score_summary.json"), ("decision", "formal/decision.json")):
        assert getattr(RX, f"R25_{key.upper()}_SHA256") == man[rel]["sha256"], key
    plan_text = (RX.ROOT / RX.PLAN_PATH).read_text()
    assert "4d0ad39f" in plan_text and RX.R25_RECORDS_SHA256.startswith("4d0ad39f") and RX.R25_RECORDS_SHA256.startswith(plan_text.split("前缀 ")[1].split("）")[0].strip())
    folds = RX.fold_table(); assert len(folds) == 12
    for m, fr in enumerate(folds):
        assert fr["fold"] == m and fr["month"] == m + 1 and fr["n_train_cycles"] == 44 and fr["n_test_cycles"] == 4
        assert all(RX.cycle_by_id(s)["cluster"] == m for s in fr["heldout_ids"]) and all(RX.cycle_by_id(s)["cluster"] != m for s in fr["train_ids"])
    assert sorted(s for fr in folds for s in fr["heldout_ids"]) == sorted(RX.FIXED_IDS)
    assert MD.PAIRS == tuple((i, j) for i in range(9) for j in range(i + 1, 9)) and len(MD.PAIRS) == 36


# ---------------------------------------------------------------------------------------------- role gate
def test_r30_role_gate_refuses_wrong_seed_time_channel_purpose_and_sealed_before_opener(tmp_path):
    da = tmp_path / "da"; (da / "s42").mkdir(parents=True); (da / "s43").mkdir(parents=True)
    arr = np.zeros((82, 121, 240), dtype=np.float32)
    np.savez(da / "s42" / "candidates_20210105T00Z_s42.npz", **{k: arr for k in RX.NPZ_KEYS})
    sha = BX._file_sha(da / "s42" / "candidates_20210105T00Z_s42.npz")
    lock = {"candidates": {"20210105T00Z": {"42": {"file": "s42/candidates_20210105T00Z_s42.npz", "sha256": sha, "seed": 42}}},
            "r25_files": {"records": {"sha256": "0" * 64}}, "published": {"folds": {"sha256": "0" * 64}}}
    opened = []
    def spy(p, m):
        opened.append(str(p)); return open(p, m)
    def refused(purpose, kind, ident, exc):
        opened.clear()
        with pytest.raises(exc):
            b = BX.R30Binding(purpose, lock=lock, run_dir=tmp_path, r25_da_dir=da, opener=spy)
            b.bind(kind, **ident)
        assert opened == [], f"{kind} {ident}: opener called before refusal"
    refused("r30_features", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 43}, BX.StaleCacheError)  # seed 43 not locked for this cycle
    refused("r30_features", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 44}, BX.RoleError)          # unknown seed
    refused("r30_features", "candidate_npz", {"sample_id": "20210105T06Z", "seed": 42}, BX.StaleCacheError)    # wrong cycle: not locked
    refused("r30_features", "candidate_npz", {"sample_id": "20220105T00Z", "seed": 42}, BX.SealedYearError)
    refused("r30_features", "candidate_npz", {"sample_id": "20230105T00Z", "seed": 42}, BX.SealedYearError)
    refused("r30_features", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42, "lead": 12}, BX.RoleError)  # lead not applicable
    refused("r30_features", "r25_records", {}, BX.RoleError)                                                    # feature role cannot read scores
    refused("r30_labels", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)            # label role cannot read candidates
    refused("r30_fit", "r25_records", {}, BX.RoleError)
    refused("r30_predict", "stage", {"name": "labels"}, BX.RoleError)
    refused("r30_score", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)
    refused("r30_lock", "candidate_npz", {"sample_id": "20210105T00Z", "seed": 42}, BX.RoleError)               # lock stage hashes only
    refused("r30_labels", "published", {"name": "oracle_gap_by_lead"}, BX.RoleError)                           # summary table not permitted for labels
    refused("r30_other", "r25_records", {}, BX.RoleError)
    # valid read: wrong key set / wrong channel shape → ContentError after the opener (content, not role)
    b = BX.R30Binding("r30_features", lock=lock, run_dir=tmp_path, r25_da_dir=da)
    bound = b.bind("candidate_npz", sample_id="20210105T00Z", seed=42)
    with pytest.raises(BX.ContentError):
        b.read_npz(bound, ("NC", "META"))                                       # keys missing → refused
    arr_bad = dict(zip(RX.NPZ_KEYS, [arr] * 10)); arr_bad["E6"] = np.zeros((81, 121, 240), dtype=np.float32)
    np.savez(da / "s42" / "candidates_20210105T00Z_s42.npz", **arr_bad)
    b2 = BX.R30Binding("r30_features", lock=lock, run_dir=tmp_path, r25_da_dir=da)
    with pytest.raises(BX.ContentError):
        b2.read_npz(b2.bind("candidate_npz", sample_id="20210105T00Z", seed=42), RX.NPZ_KEYS)
    # content sha mismatch refused
    lock_bad = {"candidates": {"20210105T00Z": {"42": {"file": "s42/candidates_20210105T00Z_s42.npz", "sha256": "1" * 64, "seed": 42}}}}
    with pytest.raises(BX.ContentError):
        BX.R30Binding("r30_features", lock=lock_bad, run_dir=tmp_path, r25_da_dir=da).read_npz(BX.R30Binding("r30_features", lock=lock_bad, run_dir=tmp_path, r25_da_dir=da).bind("candidate_npz", sample_id="20210105T00Z", seed=42), RX.NPZ_KEYS)
    # a lock entry whose file name carries another seed than requested → PathError before any open
    bad_seed_file = {"candidates": {"20210105T00Z": {"42": {"file": "s43/candidates_20210105T00Z_s43.npz", "sha256": sha, "seed": 42}}}}
    opened.clear()
    with pytest.raises(BX.PathError):
        BX.R30Binding("r30_features", lock=bad_seed_file, run_dir=tmp_path, r25_da_dir=da, opener=spy).bind("candidate_npz", sample_id="20210105T00Z", seed=42)
    assert opened == []


# ---------------------------------------------------------------------------------------------- features: units, masks, analytic answers, counterexamples
def test_r30_features_time_angles_coslat_rms_units_and_group_masks_with_counterexamples():
    XT, info = FT.time_features(np.array([1, 4, 12]), np.array([0, 6, 18]))
    assert XT.shape == (3, 4) and info["names"] == list(RX.TIME_NAMES)
    assert abs(XT[0, 0]) < 1e-15 and abs(XT[0, 1] - 1) < 1e-15           # January: sin 0, cos 1
    assert abs(XT[1, 2] - 1) < 1e-15 and abs(XT[1, 3]) < 1e-15           # 06Z: sin(π/2)=1, cos=0
    assert abs(XT[2, 2] + 1) < 1e-15 and abs(XT[2, 3]) < 1e-15           # 18Z: 3π/2 → sin = −1, cos = 0
    with pytest.raises(ValueError):
        FT.time_features(np.array([13]), np.array([0]))
    # analytic: a constant channel has cos-lat RMS exactly |v|; σ division gives |v|/σ; group mean is the equal-weight mean
    f = np.zeros((82, 121, 240)); f[2] = 2.0; f[3] = -4.0
    rms = FT.channel_rms(f)
    assert abs(rms[2] - 2.0) < 1e-12 and abs(rms[3] - 4.0) < 1e-12 and rms[0] == 0.0
    assert abs(FT.DEN_UNIT - float(MT.LAT_W.sum() * 240)) < 1e-9
    std = np.ones(82); std[2] = 4.0; std[3] = 2.0; std[4:] = 8.0
    assert abs(FT.group_scalar(rms, std, FT.IDX_U1) - (0 + 0 + 0.5 + 2.0) / 4) < 1e-12
    assert FT.group_scalar(rms, std, FT.IDX_U2) == 0.0 and FT.group_scalar(rms, std, FT.IDX_U3) == 0.0     # masks: surface-only field → zero elsewhere
    # counterexample: cos-lat weighting matters — a field proportional to cos(lat) has RMS sqrt(Σcos³/Σcos)·… ≠ plain RMS
    g = np.zeros((82, 121, 240)); g[5] = np.broadcast_to(np.asarray(MT.LAT_W)[:, None], (121, 240))
    r_cos = FT.channel_rms(g)[5]; r_plain = math.sqrt(float((g[5] ** 2).mean()))
    assert abs(r_cos - math.sqrt(float((np.asarray(MT.LAT_W) ** 3).sum() / np.asarray(MT.LAT_W).sum()))) < 1e-12 and abs(r_cos - r_plain) > 1e-3
    # counterexample: omitting the σ division is a different number (unit mixing)
    assert FT.group_scalar(rms, np.ones(82), FT.IDX_U1) != pytest.approx(FT.group_scalar(rms, std, FT.IDX_U1))
    with pytest.raises(ValueError):
        FT.channel_rms(np.zeros((82, 120, 240)))
    with pytest.raises(ValueError):
        FT.group_scalar(rms, np.zeros(82), FT.IDX_U1)


def test_r30_candidate_identities_bitwise_support_float32_tolerance_and_d_eq_m_plus_r():
    rng = np.random.default_rng(1); c = _candidates(rng)
    chk = FT.check_candidate_identities(c)
    assert chk["ok"] and all(chk[k] for k in chk if k.endswith("bitwise")) and chk["E4_within_f32_rounding"] and chk["E5_within_f32_rounding"] and chk["d_eq_m_plus_r_within_f64"]
    assert chk["surface_channels_in_u1"] and chk["850_in_u2_700_in_u3"] and chk["groups_partition_82"]
    assert chk["E4_max_ratio_to_f32_tol"] <= 1.0 and chk["E5_max_ratio_to_f32_tol"] <= 1.0
    # counterexample: E6 leaking into a pressure level (wrong group / wrong channel) breaks the off-support bitwise identity
    bad = {k: v.copy() for k, v in c.items()}; bad["E6"][10, 0, 0] += 1.0
    assert not FT.check_candidate_identities(bad)["ok"]
    bad2 = {k: v.copy() for k, v in c.items()}; bad2["E4"] = (bad2["NC"].astype(np.float64) + 1.0 * (bad2["REAL"].astype(np.float64) - bad2["NC"].astype(np.float64))).astype(np.float32)
    assert not FT.check_candidate_identities(bad2)["ok"]                    # wrong amplitude fails the f32 tolerance
    std = np.ones(82)
    D, rms, checks = FT.diff_features(c, std)
    assert D.shape == (9,) and rms.shape == (3, 82)
    # d features are non-negative RMS/σ and the three fields satisfy d = m + r only in the fields, not in the RMS scalars
    assert (D >= 0).all() and abs(D[0] - FT.group_scalar(FT.channel_rms(c["REAL"].astype(np.float64) - c["NC"].astype(np.float64)), std, FT.IDX_U1)) < 1e-12
    XT, _ = FT.time_features(RX.MONTHS, RX.HOURS)
    X = FT.assemble(XT, np.tile(D, (48, 1)))
    assert X["T"].shape == (48, 4) and X["Td"].shape == (48, 7) and X["TD"].shape == (48, 13)
    assert np.array_equal(X["Td"][:, 4:7], np.tile(D[:3], (48, 1))) and np.array_equal(X["TD"][:, 4:13], np.tile(D, (48, 1)))
    assert FT.META_INFERENCE_DEPENDENCY["TD"] == ["META"] and FT.META_INFERENCE_DEPENDENCY["Td"] == []


# ---------------------------------------------------------------------------------------------- labels: structure, denominators, summary impostor, time, seed
def test_r30_record_verification_refuses_summary_duplicates_missing_unequal_denominators_wrong_time_and_seed():
    recs = _synthetic_records()
    summ = LB.verify_records(recs)
    assert summ["ok"] and summ["n_records"] == 4032 and summ["candidate_keys_per_lead"] == 864 and summ["candidate_keys_total"] == 3456
    assert summ["den_rel_dev_max"] == 0.0
    with pytest.raises(ValueError, match="48 cycles × 21 arms"):
        LB.verify_records(recs[:1])                                           # a summary / subset cannot stand in for per-cycle data
    with pytest.raises(ValueError, match="duplicate"):
        LB.verify_records(recs[:-1] + [recs[0]])
    with pytest.raises(ValueError, match="cannot stand in"):
        LB.verify_records(recs[:-1])                                          # missing record → count mismatch refused (a same-count duplicate is caught above)
    bad = copy.deepcopy(recs); bad[5]["den"] = float(MT.DEN_UNIT) * 1.01
    with pytest.raises(ValueError, match="denominator"):
        LB.verify_records(bad)                                                # unequal denominators refused
    bad = copy.deepcopy(recs); bad[7]["valid_utc"] = "2021-01-05T18:00:00Z"
    with pytest.raises(ValueError, match="time semantics"):
        LB.verify_records(bad)                                                # wrong lead time
    bad = copy.deepcopy(recs); bad[9]["seed"] = 99
    with pytest.raises(ValueError, match="expects seed"):
        LB.verify_records(bad)                                                # wrong seed
    bad = copy.deepcopy(recs); bad[11]["lead_h"] = 30; bad[11]["lead"] = "30"
    with pytest.raises(ValueError, match="lead"):
        LB.verify_records(bad)
    bad = copy.deepcopy(recs); r = bad[13]; r["strata"]["ocean"]["sse"] = [x * 0.5 for x in r["strata"]["ocean"]["sse"]]
    with pytest.raises(ValueError, match="close"):
        LB.verify_records(bad)                                                # strata must partition the global SSE
    bad = copy.deepcopy(recs); bad[13]["sse_extra"]["ws10"] = float("nan")
    with pytest.raises(ValueError, match="WS10"):
        LB.verify_records(bad)
    bad = copy.deepcopy(recs); bad[13]["sse"][2] = -1.0
    with pytest.raises(ValueError, match="sse malformed"):
        LB.verify_records(bad)
    T = LB.build_label_tensors(recs)
    L = T["L_t2m_mse"]; assert L.shape == (2, 48, 9, 4) and T["sse"].shape == (4, 21, 48, 82)
    ai = {a: i for i, a in enumerate(RX.ARMS)}
    for si, s in enumerate(RX.SEEDS):
        for aj, act in enumerate(RX.ACTION_ORDER):
            expect = np.stack([np.asarray([r["sse"][2] for r in recs if r["arm"] == R25.action_arm(act, s) and r["lead_h"] == h]) / MT.DEN_UNIT for h in RX.LEADS_FORECAST], axis=1)
            assert np.allclose(L[si, :, aj, :], expect)
    # metric numerators: T2M = channel 2 only; WV850 = u_850 + v_850; WS10 from the saved speed SSE
    sse = T["sse"][0, 0, 0]; ws = T["ws10"][0, 0, 0]
    assert LB.metric_numerator(sse, ws, "T2M") == sse[MT.IDX["2t"]] and LB.metric_numerator(sse, ws, "WV850") == sse[MT.IDX["u_850"]] + sse[MT.IDX["v_850"]]
    assert LB.metric_numerator(sse, ws, "WS10") == ws
    with pytest.raises(ValueError):
        LB.metric_numerator(sse, None, "WS10")


def test_r30_published_fold_table_check_is_fold_only():
    ours = RX.fold_table()
    pub = [{"fold_month_cluster": fr["fold"], "heldout_ids": ",".join(fr["heldout_ids"]), "n_train_clusters": 11} for fr in ours]
    assert LB.verify_published_folds(pub)["ok"]
    bad = [dict(p) for p in pub]; bad[3]["heldout_ids"] = ",".join(ours[4]["heldout_ids"])
    with pytest.raises(ValueError):
        LB.verify_published_folds(bad)
    pcf = [{"sample_id": sid, "lomo_fold_holds_cluster": int(RX.CLUSTERS[i]), "month": int(RX.MONTHS[i]), "hour": int(RX.HOURS[i]), "lomo_seed42_fc_fixed_plus6": "E6", "lomo_seed43_fc_fixed_plus6": "E6"} for i, sid in enumerate(RX.FIXED_IDS)]
    out = LB.verify_published_folds(pub, pcf); assert out["ok"] and out["published_fc_fixed_plus6_by_seed"] == {42: ["E6"], 43: ["E6"]}
    pcf[0]["lomo_fold_holds_cluster"] = 5
    with pytest.raises(ValueError):
        LB.verify_published_folds(pub, pcf)


# ---------------------------------------------------------------------------------------------- models: constant columns, ties, ridge, pairwise, pooling
def test_r30_ridge_closed_form_matches_augmented_least_squares_and_objective_gradient():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(12, 4)); X[:, 3] = 7.0                                   # constant column
    Y = rng.normal(size=(12, 3)); lam = RX.RIDGE_LAMBDA
    st = MD.standardize_fit(X)
    assert st["const"][3] and not st["const"][:3].any() and st["sigma"][3] == 1.0
    Z = (X - st["mu"]) / st["sigma"]; Z[:, st["const"]] = 0.0
    W = MD.ridge_fit(Z, Y - Y.mean(0), lam)
    # independent path: augmented least squares  min ||[Z; sqrt(λn) I] w − [Yc; 0]||²
    A = np.vstack([Z, math.sqrt(lam * X.shape[0]) * np.eye(Z.shape[1])]); b = np.vstack([Y - Y.mean(0), np.zeros((Z.shape[1], Y.shape[1]))])
    W2 = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(W, W2, atol=1e-10)
    # objective: mean squared error + λ||W||² is minimised (gradient zero at the solution)
    obj = MD.ridge_objective(Z, Y, W, Y.mean(0), lam)
    for pert in (1e-3, -1e-3):
        Wp = W.copy(); Wp[0, 0] += pert
        assert MD.ridge_objective(Z, Y, Wp, Y.mean(0), lam) > obj - 1e-12
    # constant column: changing its (constant) value cannot change predictions; population std (ddof=0)
    m = MD.fit_value_model(X, Y, lam); p1 = MD.predict_value_model(m, X[:2])
    X2 = X.copy(); X2[:, 3] = -3.5; m2 = MD.fit_value_model(X2, Y, lam); p2 = MD.predict_value_model(m2, X2[:2])
    assert np.allclose(p1, p2, atol=1e-12) and np.allclose(m["mu_y"], Y.mean(0)) and np.allclose(MD.predict_value_model(m, X).mean(0), Y.mean(0), atol=1e-12)
    # intercept not penalised: a constant target is reproduced exactly
    Yc = np.full((12, 2), 2.5); mc = MD.fit_value_model(X, Yc, lam)
    assert np.allclose(mc["W"], 0.0, atol=1e-12) and np.allclose(MD.predict_value_model(mc, X), 2.5)
    assert abs(MD.standardize_fit(np.array([[1.0], [3.0]]))["sigma"][0] - 1.0) < 1e-12          # population std of {1,3} is 1


def test_r30_exact_ties_resolve_in_frozen_order_and_all_E6_predictions_reproduce_E6():
    Yhat = np.zeros((5, 8)); assert np.array_equal(MD.decide_from_values(Yhat), np.zeros(5, dtype=int))          # all ties → E1 (first)
    Yhat2 = np.zeros((3, 8)); Yhat2[:, 3] = 0.5; Yhat2[:, 1] = 0.5                                              # E6 (idx 3 among non-E1) ties E4 (idx 1) → E4 (earlier)
    assert np.all(MD.decide_from_values(Yhat2) == RX.ACTION_ORDER.index("E4"))
    L = np.ones((6, 9)); assert MD.fc_fixed_select(L) == 0 and MD.fc_fixed_select(L * 0 + np.arange(9)) == 0
    assert MD.fc_fixed_select(np.array([[1.0, 0.5, 0.5, 2, 2, 2, 2, 2, 2]])) == 1                                    # tie between E2/E4 → E2
    P = np.full((4, 36), 0.5); d, S = MD.pairwise_decide(P); assert np.all(d == 0) and np.allclose(S, 4.0)        # all ties: each action in 8 pairs × 0.5 → E1
    P2 = np.full((1, 36), 0.5)
    for j in range(1, 9):                                                        # E1 (index 0) beats every other action with probability 1
        P2[0, MD.PAIRS.index((0, j))] = 1.0
    d2, S2 = MD.pairwise_decide(P2)
    assert d2[0] == 0 and abs(S2[0, 0] - 8.0) < 1e-12 and np.allclose(S2[0, 1:], 3.5)   # others: 7 pairs among the 8 non-E1 actions × 0.5
    P3 = P2.copy()
    for i in range(0, 4):
        P3[0, MD.PAIRS.index((i, 4))] = 0.0                                       # every earlier action loses to E6 (index 4)
    for j in range(5, 9):
        P3[0, MD.PAIRS.index((4, j))] = 1.0                                       # E6 beats every later action
    d3, S3 = MD.pairwise_decide(P3); assert d3[0] == 4 and abs(S3[0, 4] - 8.0) < 1e-12 and abs(S3[0, 0] - 7.0) < 1e-12
    # pairwise targets: 1 / 0 / 0.5 by V(a) > V(b) / < / =
    V = np.zeros((3, 9)); V[0, 2] = 1.0; V[1, 0] = 1.0
    T = MD.pairwise_targets(V)
    assert T[0, MD.PAIRS.index((2, 3))] == 1.0 and T[0, MD.PAIRS.index((1, 2))] == 0.0 and T[1, MD.PAIRS.index((0, 5))] == 1.0 and (T[2] == 0.5).all()
    assert MD.values_from_losses(np.array([[3.0, 2.0, 2.0]])).tolist() == [[0.0, 1.0, 1.0]]
    # all-E6 strategy reproduces E6's losses exactly and has gain exactly 0 vs E6
    rng = np.random.default_rng(5); Lfull = rng.random((2, 48, 9, 4))
    dec = {k: {str(s): np.full(48, v, dtype=np.int64) for s in RX.SEEDS} for k, v in SC.FIXED_DEC.items()}
    dec["allE6"] = {str(s): np.full(48, SC.FIXED_DEC["E6"], dtype=np.int64) for s in RX.SEEDS}
    Ls = SC.cycle_losses(dec["allE6"], Lfull)
    assert np.array_equal(Ls, Lfull[:, :, SC.FIXED_DEC["E6"], :]) and np.array_equal(SC.cycle_losses(dec["E6"], Lfull), Ls)
    r = SC.rmse_from_mse(SC.pooled_mse(Ls)); assert np.all(SC.gain_pct(r, r) == 0.0)


def test_r30_analytic_oracle_capture_and_paired_two_seed_pooling():
    L = np.array([[[3.0, 1.0, 2.0, 5.0], [4.0, 4.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [9.0, 0.5, 0.5, 7.0]]])   # [seed0, 4 cycles, 4 actions]
    d = MD.oracle_actions(L[0])
    assert d.tolist() == [1, 2, 0, 1]                                                                              # ties → first (cycle 1: idx 2 vs idx 3 tie → 2; cycle 2 all tie → E1)
    L4 = np.full((1, 4, 9, 4), 100.0); L4[0, :, :4, 0] = L[0]
    dec = {"s": {"42": np.array([0, 0, 0, 0]), "43": np.array([3, 3, 3, 3])}}
    Lsel = SC.cycle_losses(dec["s"], np.concatenate([L4, L4], axis=0))
    assert Lsel.shape == (2, 4, 4) and np.allclose(SC.pooled_mse(Lsel)[0, 0], (3 + 4 + 2 + 9) / 4)
    or_pl = SC.oracle_decisions_per_lead(np.concatenate([L4, L4], axis=0)); assert or_pl[6]["42"].tolist() == [1, 2, 0, 1]
    # capture: E6 = action idx 4 (absent → 0 here) so build a dedicated example
    mse_s = np.array([1.9, 2.0]); mse_e6 = np.array([2.0, 2.0]); mse_or = np.array([1.0, 1.0])
    c = SC.capture(mse_s, mse_e6, mse_or, eta_pct=0.006421723294452804)
    assert c["per_seed"][0]["capture"] == pytest.approx(0.1) and c["per_seed"][1]["capture"] == pytest.approx(0.0)
    c2 = SC.capture(mse_s, mse_e6, mse_e6.copy(), 0.0064)                       # denominator 0 → NA
    assert c2["joint"] is None and all(e["capture"] is None for e in c2["per_seed"])
    c3 = SC.capture(mse_s, mse_e6, mse_e6 * (1 - 1e-9), 0.0064)                 # below η noise scale → NA
    assert c3["joint"] is None
    c4 = SC.capture(np.array([2.5, 2.0]), mse_e6, mse_or, 0.0064)               # negative allowed, not clipped
    assert c4["per_seed"][0]["capture"] == pytest.approx(-0.5)
    # paired pooling: joint gain = mean of per-seed gains, never the gain of the concatenated pool
    rm_new = np.array([0.9, 2.7]); rm_ref = np.array([1.0, 3.0])
    g = SC.gain_pct(rm_new, rm_ref); assert np.allclose(g, 10.0) and SC.joint_mean(g) == pytest.approx(10.0)
    rm_new2 = np.array([0.9, 3.0]); g2 = SC.gain_pct(rm_new2, rm_ref)
    assert SC.joint_mean(g2) == pytest.approx(5.0)                                              # 10 % and 0 % → joint 5 %
    cat = SC.gain_pct(math.sqrt(np.mean(rm_new2 ** 2)), math.sqrt(np.mean(rm_ref ** 2)))
    assert abs(cat - 5.0) > 0.1 and abs(cat - 100.0 * (1.0 - math.sqrt((0.9 ** 2 + 3.0 ** 2) / (1.0 ** 2 + 3.0 ** 2)))) < 1e-9   # concatenated ≈ 0.95 %, a different number
    with pytest.raises(ValueError):
        SC.gain_pct(np.array([1.0]), np.array([0.0]))


# ---------------------------------------------------------------------------------------------- LOMO / bootstrap leakage invariants
def _synthetic_problem(seed: int = 11):
    rng = np.random.default_rng(seed)
    X = {fs: rng.normal(size=(2, 48, len(RX.FEATURE_SETS[fs]))) for fs in RX.FEATURE_SETS}
    L6 = 0.2 + 0.001 * rng.random((2, 48, 9)); L6[:, :, 4] -= 0.0002           # E6 slightly better on average
    return X, L6


def test_r30_lomo_fit_predict_heldout_label_permutation_does_not_change_that_fold_predictions():
    """Permuting the held-out month's labels of fold m must leave fold m's model and its predictions on that month unchanged
    (the same cycles are training rows of the other folds, so only the per-fold invariance is the right oracle)."""
    X, L6 = _synthetic_problem(); folds = RX.fold_table()
    models = MD.lomo_fit(X, L6, RX.CLUSTERS, folds); out1 = MD.lomo_predict(models, X, RX.CLUSTERS)
    for fr in folds:
        m = fr["fold"]; te = np.flatnonzero(RX.CLUSTERS == m)
        L6b = L6.copy()
        for si in range(2):
            L6b[si][te] = L6b[si][te][np.random.default_rng(100 + m + si).permutation(len(te))] * 3.0 + 0.5
        models_b = MD.lomo_fit(X, L6b, RX.CLUSTERS, folds); out_b = MD.lomo_predict(models_b, X, RX.CLUSTERS)
        fa, fb = models["folds"][m], models_b["folds"][m]
        for s in ("42", "43"):
            for k in ("value_T", "value_Td", "value_TD", "pairwise"):
                assert np.array_equal(np.asarray(fa["seeds"][s][k]["W"]), np.asarray(fb["seeds"][s][k]["W"]))
            assert fa["seeds"][s]["fc_fixed_action"] == fb["seeds"][s]["fc_fixed_action"]
        for st in out1["decisions"]:
            for s in out1["decisions"][st]:
                assert np.array_equal(out1["decisions"][st][s][te], out_b["decisions"][st][s][te]), f"fold {m} {st} s{s} changed with permuted held-out labels"
        assert fa["train_ids_sha256"] == RX.sha_ids(RX.FIXED_IDS[i] for i in np.flatnonzero(RX.CLUSTERS != m)) and fa["heldout_ids_sha256"] == RX.sha_ids(RX.FIXED_IDS[i] for i in te)
    for st in out1["decisions"]:
        for s in out1["decisions"][st]:
            assert out1["decisions"][st][s].min() >= 0 and out1["decisions"][st][s].max() <= 8
    # the fitted statistics are training-only: standardisation mean equals the training mean of the fold
    f0 = models["folds"][0]
    tr = RX.CLUSTERS != 0
    assert np.allclose(f0["seeds"]["42"]["value_TD"]["mu"], X["TD"][0][tr].mean(axis=0)) and np.allclose(f0["seeds"]["42"]["value_TD"]["sigma"], X["TD"][0][tr].std(axis=0))


def rng_perm(n: int) -> np.ndarray:
    return np.random.default_rng(n).permutation(n)


def test_r30_bootstrap_refit_excludes_every_copy_of_the_heldout_month_and_weights_by_multiplicity():
    X, L6 = _synthetic_problem(7)
    draws = np.array([[0, 0, 1, 2, 3, 3, 3, 6, 7, 8, 9, 10],                   # month 0 twice, month 3 three times
                      [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11]])
    W, mult = SC.cluster_multiset_weights(draws, RX.CLUSTERS, np.array([0, 5]))
    assert mult[0].tolist() == [2, 1, 1, 3, 0, 0, 1, 1, 1, 1, 1, 0] and mult[1, 11] == 2
    assert (W[0, RX.CLUSTERS == 0] == 0).all() and (W[0, RX.CLUSTERS == 3] == 3).all()          # held-out month 0 excluded, month 3 weighted by 3
    assert (W[1, RX.CLUSTERS == 5] == 0).all() and (W[1, RX.CLUSTERS == 3] == 1).all()
    res = SC.bootstrap_refit_decisions(X, L6, draws, RX.CLUSTERS, 0, RX.RIDGE_LAMBDA)
    L6b = L6.copy(); L6b[0][RX.CLUSTERS == 0] = L6b[0][RX.CLUSTERS == 0][rng_perm(4)] * 5.0     # scramble month 0 labels
    res2 = SC.bootstrap_refit_decisions(X, L6b, draws, RX.CLUSTERS, 0, RX.RIDGE_LAMBDA)
    for st in res["dec"]:
        assert np.array_equal(res["dec"][st][:, RX.CLUSTERS == 0], res2["dec"][st][:, RX.CLUSTERS == 0])   # month-0 decisions leak nothing
        assert res["dec"][st].min() >= 0 and res["dec"][st].max() <= 8
    # the batched path reduces to the single-fit path for unit weights
    W1 = np.zeros((1, 48)); W1[0, RX.CLUSTERS != 0] = 1.0
    Yhat_b, st_b = MD.batched_fit_predict(X["TD"][0], MD.values_from_losses(L6[0])[:, 1:], W1, np.stack([np.flatnonzero(RX.CLUSTERS == 0)]), RX.RIDGE_LAMBDA)
    m = MD.fit_value_model(X["TD"][0][RX.CLUSTERS != 0], MD.values_from_losses(L6[0])[RX.CLUSTERS != 0][:, 1:], RX.RIDGE_LAMBDA)
    assert np.allclose(Yhat_b[0], MD.predict_value_model(m, X["TD"][0][RX.CLUSTERS == 0]), atol=1e-10)
    assert np.allclose(st_b["W"][0], m["W"], atol=1e-10) and np.array_equal(st_b["const"][0], m["const"])
    # weighted pooled RMSE with multiplicities equals the explicit per-slot mean
    Lsel = L6[0][:, 0]
    w48 = mult[:, RX.CLUSTERS][0]; explicit = (w48 * Lsel).sum() / 48.0
    assert abs(float(SC.weighted_pooled_rmse(Lsel[None, :, None].repeat(4, 2), mult, RX.CLUSTERS)[0, 0]) - math.sqrt(explicit)) < 1e-12
    # LOCO: decisions cover exactly the 44 kept cycles per dropped cluster and ignore the dropped month
    loco = SC.loco_refit_decisions(X, L6, RX.CLUSTERS, 0, RX.RIDGE_LAMBDA)
    L6c = L6.copy(); L6c[0][RX.CLUSTERS == 2] = 0.0
    loco2 = SC.loco_refit_decisions(X, L6c, RX.CLUSTERS, 0, RX.RIDGE_LAMBDA)
    keep = RX.CLUSTERS != 2
    for st in loco[2]:
        assert np.array_equal(loco[2][st][keep], loco2[2][st][keep])


def test_r30_shared_cluster_draws_reproduce_the_frozen_r2_structure():
    from offgrid_da.research_v2.r2 import stats as RS
    draws = RS.season_cluster_draws({c: R25.season_of(c + 1) for c in range(12)}, n_boot=5000, seed=20261223)
    assert draws.shape == (5000, 12)
    seasons = {s: sorted(c for c in range(12) if R25.season_of(c + 1) == s) for s in ("DJF", "MAM", "JJA", "SON")}
    for b in range(5000):
        assert set(draws[b, 0:3].tolist()) <= set(seasons["DJF"]) and set(draws[b, 3:6].tolist()) <= set(seasons["MAM"])
        assert set(draws[b, 6:9].tolist()) <= set(seasons["JJA"]) and set(draws[b, 9:12].tolist()) <= set(seasons["SON"])
    draws2 = RS.season_cluster_draws({c: R25.season_of(c + 1) for c in range(12)}, n_boot=5000, seed=20261223)
    assert np.array_equal(draws, draws2)
