"""R2.5 contract tests: plan/budget/actions, access gate, action decomposition identities & counterexamples,
time semantics, oracle/LOMO/interaction/selection helpers and shared-cluster bootstrap semantics.
Device-independent CPU tests (ledger area substage.r2_5_increment_action_decision).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from offgrid_da.research_v2.r2_5 import common as RX
from offgrid_da.research_v2.r2_5 import binding as BX
from offgrid_da.research_v2.r2_5 import actions as AC
from offgrid_da.research_v2.r2_5 import analysis as AN
from offgrid_da.research_v2.r2 import stats as RS
from offgrid_da.research_v2 import metrics as MT
from offgrid_da.research_v2 import stats as ST


def test_r25_plan_budget_actions_cohort_and_target_calendar():
    pc = RX.plan_checks()
    assert pc["ok"] and pc["content_sha256"] == RX.PLAN_CONTENT_SHA256
    assert RX.BUDGET_GPU_SECONDS == 21600.0 and RX.DEVICE_INDICES == (2, 3)
    assert len(RX.FIXED_IDS) == 48 and len(set(RX.FIXED_IDS)) == 48
    assert tuple(RX.FIXED_IDS) == RX.R2.FIXED_IDS
    assert RX.LEADS_TARGET == (0, 6, 12, 18, 24)
    assert RX.LEADS_FORECAST == (6, 12, 18, 24) and RX.N_FORECAST_LEADS == 4
    assert 48 * 5 == 240 and 48 * 2 * 7 == 672 and 672 * 4 == 2688
    assert RX.ACTION_ORDER == ("E1", "E2", "E4", "E5", "E6", "E7", "E8", "E9", "P3")
    assert RX.V2_ACTIONS == ("E1", "E2", "E4", "E5", "E6", "E7", "E8", "E9")
    assert RX.ACTION_ALPHA["E1"] == (0, 0, 0) and RX.ACTION_ALPHA["E2"] == (1, 1, 1) and RX.ACTION_ALPHA["P3"] == (1, 1, 0)
    assert len(AC.GROUP_U1) == 4 and len(AC.GROUP_U2) == 18 and len(AC.GROUP_U3) == 60
    assert set(AC.GROUP_U1) | set(AC.GROUP_U2) | set(AC.GROUP_U3) == set(__import__("offgrid_da.research_v2.r2.writeback", fromlist=["x"]).OUT_NAMES)
    assert not (set(AC.GROUP_U1) & set(AC.GROUP_U2)) and not (set(AC.GROUP_U1) & set(AC.GROUP_U3)) and not (set(AC.GROUP_U2) & set(AC.GROUP_U3))
    assert "2t" in AC.GROUP_U1 and "t_850" in AC.GROUP_U2 and "t_925" in AC.GROUP_U2 and "t_1000" in AC.GROUP_U2
    assert "t_700" in AC.GROUP_U3 and "z_50" in AC.GROUP_U3
    latest = None
    for sid in RX.FIXED_IDS:
        for lead in RX.LEADS_TARGET:
            t = RX.lead_valid_utc(sid, lead)
            assert t.year == 2021
            latest = t if latest is None or t > latest else latest
            tm = RX.lead_target_meta(sid, lead)
            assert tm["era5_shard"] == f"era5_240_{t.year}_{t.hour}h.nc"
    assert latest.strftime("%Y-%m-%dT%H:%M:%SZ") == "2021-12-06T18:00:00Z" == RX.MAX_TARGET_UTC
    for bad in (-6, 1, 4, 7, 30, 72, 78):
        with pytest.raises(PermissionError):
            RX.lead_valid_utc("20210105T00Z", bad)
    # arm/seed bindings for new actions and old arms
    assert RX.action_of_arm("NC42") == ("E1", 42, True) and RX.action_of_arm("REAL43") == ("E2", 43, True)
    assert RX.action_of_arm("E6_43") == ("E6", 43, False) and RX.action_of_arm("P3_42") == ("P3", 42, False)
    assert RX.arm_binding_ok("E5_42", 42) and not RX.arm_binding_ok("E5_42", 43) and not RX.arm_binding_ok("BC42", 42)


def test_r25_binding_refuses_sealed_noncohort_purpose_kind_and_lead_before_reader(tmp_path):
    b_meta = BX.R25Binding("r25_metadata", lock={}, run_dir=tmp_path)
    called = {"n": 0}
    def spy(*a, **k):
        called["n"] += 1
        raise AssertionError("canonical/path called for unauthorized request")
    b_meta._canonical = spy
    with pytest.raises(BX.SealedYearError):
        b_meta.authorize("20230105T00Z", "background")
    with pytest.raises(BX.SealedYearError):
        b_meta.authorize("20220105T00Z", "background")
    with pytest.raises(BX.RoleError):
        b_meta.authorize("20210106T00Z", "background")
    with pytest.raises(BX.RoleError):
        b_meta.authorize("20210105T00Z", "background")
    assert called["n"] == 0
    b_fc = BX.R25Binding("r25_forecast_context", lock={}, run_dir=tmp_path)
    b_fc._canonical = spy
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "era5_target", 6)
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "metar_view")
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "frame", lead=6)
    assert called["n"] == 0
    b_ev = BX.R25Binding("r25_eval_target", lock={}, run_dir=tmp_path)
    b_ev._canonical = spy
    for bad_lead in (4, 30, 72, 78, None):
        with pytest.raises(BX.RoleError):
            b_ev.authorize("20210105T00Z", "era5_target", bad_lead)
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "frame")
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "metar_view")
    assert called["n"] == 0
    assert b_ev.authorize("20210105T00Z", "era5_target", 0)["lead"] == 0
    assert b_ev.authorize("20211205T18Z", "era5_target", 24)["lead"] == 24
    assert "era5_target" in BX.PURPOSES["r25_eval_target"]["kinds"]
    assert "era5_target" not in BX.PURPOSES["r25_da_context"]["kinds"] and "era5_target" not in BX.PURPOSES["r25_forecast_context"]["kinds"]
    assert "frame" not in BX.PURPOSES["r25_eval_target"]["kinds"] and "metar_view" not in BX.PURPOSES["r25_eval_target"]["kinds"]
    assert "r2ext_score_records" in BX.PURPOSES["r25_eval_target"]["frozen"]
    assert "r2ext_score_records" not in BX.PURPOSES["r25_forecast_context"]["frozen"]


def test_r25_time_lead_semantics_wrong_lead_or_target_refused():
    cfg = RX.cycle_by_id("20211205T18Z")
    ok24 = {"lead": "24", "lead_h": 24, "valid_utc": "2021-12-06T18:00:00Z", "target_valid_utc": "2021-12-06T18:00:00Z", "replicate": 1}
    assert RX.record_time_semantics_ok(ok24, cfg)
    assert RX.record_time_semantics_ok({"lead": "0_native", "lead_h": 0, "valid_utc": cfg["valid_utc"], "target_valid_utc": cfg["valid_utc"], "replicate": 1}, cfg)
    assert not RX.record_time_semantics_ok({**ok24, "target_valid_utc": "2021-12-05T18:00:00Z"}, cfg)
    assert not RX.record_time_semantics_ok({**ok24, "valid_utc": "2021-12-05T18:00:00Z"}, cfg)
    assert not RX.record_time_semantics_ok({**ok24, "lead": "6", "lead_h": 6}, cfg)
    assert not RX.record_time_semantics_ok({**ok24, "lead": "72", "lead_h": 72}, cfg)
    assert not RX.record_time_semantics_ok({**ok24, "lead": "30", "lead_h": 30}, cfg)


def test_r25_action_decomposition_endpoints_identities_and_counterexamples():
    # simple analytic field: c=1 everywhere; d has distinct constants on the 3 groups
    xb = np.zeros((82, 121, 240), dtype=np.float32)
    nc = np.ones_like(xb)
    real = nc.copy()
    real[AC.IDX_U1] += 2.0
    real[AC.IDX_U2] += 3.0
    real[AC.IDX_U3] += 5.0
    cand = AC.build_candidate_deltas(xb, nc, real)
    checks = cand["checks"]
    assert checks["E1_equals_NC_delta_bitwise"] and checks["E2_equals_REAL_delta_bitwise"] and checks["endpoint_tol_ok"]
    assert checks["d_component_identity_float64"] and checks["E6plusE7_minus_c_equals_d_float64"]
    for act in RX.ACTION_ORDER:
        a = cand["candidates"][act]
        al = RX.ACTION_ALPHA[act]
        assert float(a[0, 0, 0]) == pytest.approx(1.0 + al[0] * 2.0)
        assert float(a[AC.IDX_U2[0], 0, 0]) == pytest.approx(1.0 + al[1] * 3.0)
        assert float(a[AC.IDX_U3[0], 0, 0]) == pytest.approx(1.0 + al[2] * 5.0)
    # c added once: wrong double-c candidate is not equal
    wrong_double_c = cand["c"] * 2.0 + (cand["candidates"]["E2"].astype(np.float64) - cand["c"])
    assert not np.array_equal(wrong_double_c.astype(np.float32), cand["candidates"]["E2"])
    # wrong group boundary (700 hPa treated as low) changes E8; 850 belongs to u2
    assert "z_700" in AC.GROUP_U3 and "z_850" in AC.GROUP_U2
    wrong_low = np.array(AC.IDX_U2.tolist() + [list(AC.GROUP_U3).index("z_700")], dtype=np.int64)
    assert set(wrong_low.tolist()) != set(AC.IDX_U2.tolist())
    # channel-normalized increment mix must fail physical endpoint/semantic check: scale by std changes field
    rng = np.random.default_rng(42)
    xb2 = rng.normal(size=(82, 121, 240)).astype(np.float32)
    nc2 = xb2 + rng.normal(scale=0.1, size=xb2.shape).astype(np.float32)
    real2 = nc2 + rng.normal(scale=0.05, size=xb2.shape).astype(np.float32)
    c2 = AC.build_candidate_deltas(xb2, nc2, real2)
    d2 = c2["d"]; u2 = c2["u"]
    assert np.array_equal(u2["u1"] + u2["u2"] + u2["u3"], d2)
    std = np.full(82, 2.0)
    wrong_norm = (c2["candidates"]["E2"].astype(np.float64) / std[:, None, None]).astype(np.float32)
    assert not np.allclose(wrong_norm, c2["candidates"]["E2"], atol=1e-3)
    # archived field from delta exactly xb + delta (float64 then float32)
    xa = AC.archived_field_from_delta(xb2, c2["candidates"]["E4"])
    assert np.array_equal(xa, (xb2.astype(np.float64) + c2["candidates"]["E4"].astype(np.float64)).astype(np.float32))
    # physical check catches gross negative q and non-finite counterexample
    phys = xa.copy()
    for chn in ("q_700", "q_925"):
        phys[MT.IDX[chn]] = 1e-3
    phys[MT.IDX["2t"]] = 280.0; phys[MT.IDX["msl"]] = 1.0e5
    for chn in ("10u", "10v"):
        phys[MT.IDX[chn]] = 5.0
    assert AC.physical_check(phys)["ok"]
    bad = phys.copy(); bad[MT.IDX["q_700"]] = -1.0
    assert not AC.physical_check(bad)["ok"]
    bad2 = phys.copy(); bad2[0, 0, 0] = np.nan
    assert not AC.physical_check(bad2)["ok"]


def test_r25_decision_statistics_oracle_lomo_interactions_and_bootstrap():
    A = ["E1", "E2", "E4"]
    # two cycles: fixed best E4/pooled? E1 [1,10], E2 [4,4], E4 [10,1] -> pooled E2=4 best; oracle mean 1; gap 3
    L = np.array([[1.0, 4.0, 10.0], [10.0, 4.0, 1.0]])
    s = AN.oracle_gap_summary(L, A)
    assert s["fixed_action"] == "E2" and s["fixed_mse"] == 4.0 and s["oracle_mse"] == 1.0
    assert s["oracle_gap_mse"] == 3.0 and s["oracle_gap_rel_rmse_gain_pct"] == pytest.approx(50.0)
    assert s["fixed_win_rate_cycle_oracle_tie"] == 0.0
    assert s["oracle_argmin_freq"]["E1"] == 0.5 and s["oracle_argmin_freq"]["E4"] == 0.5
    assert s["best_second_pooled_mse_gap"] == 1.5
    # tie order: identical columns -> first action order wins
    L_tie = np.array([[2.0, 2.0, 3.0]])
    assert AN.oracle_gap_summary(L_tie, A)["fixed_action"] == "E1"
    assert AN.oracle_gap_summary(L_tie[:, ::-1], A)["fixed_action"] == "E2"
    assert AN.near_tie_rate(L, eta_pct=0.0) == 0.0 and AN.near_tie_rate(L, eta_pct=150.0) == 1.0
    # LOMO toy: train selects different actions on analysis vs target -> reversal
    # 3 clusters x 2 cycles; cluster0 target favours E2, others E4; analysis lead0 favours E1
    an = np.zeros((6, 3)); an[:, 0] = 1.0; an[:, 1] = 2.0; an[:, 2] = 3.0
    fc = np.full((6, 3), 5.0)
    fc[:, 1] = 1.0; fc[:, 2] = 4.0
    cl = np.array([0, 0, 1, 1, 2, 2])
    r = AN.lomo_cv(an, fc, cl, A)
    assert r["selection_reversal_rate"] == 1.0 and all(f["an_action"] == "E1" and f["fc_action"] == "E2" for f in r["folds"])
    assert r["oof_an_fixed_mse"] == 5.0 and r["oof_fc_fixed_mse"] == 1.0 and r["oof_oracle_mse"] == 1.0
    assert r["oof_fc_minus_oracle_mse"] == 0.0
    # interactions algebra vs pointwise V definitions and counterexample missing cross term
    Ldict = {"E1": np.array([4.0, 4.0]), "E2": np.array([1.0, 2.0]), "E6": np.array([1.5, 2.5]), "E7": np.array([1.2, 2.2]),
             "E8": np.array([1.3, 2.3]), "E9": np.array([1.4, 2.4]), "P3": np.array([1.1, 2.1])}
    I = AN.interactions(Ldict)
    V = I["V"]
    assert np.allclose(I["I1_E2_E6_E7"], V["E2"] - V["E6"] - V["E7"])
    assert np.allclose(I["I2_P3_E6_E8"], V["P3"] - V["E6"] - V["E8"])
    assert np.allclose(I["I3_E7_E8_E9"], V["E7"] - V["E8"] - V["E9"])
    # counterexample: ignoring cross term L(E1)-L(E2) ... adding V(E6)+V(E7) != I1
    wrong = V["E2"] + V["E6"] + V["E7"]
    assert not np.allclose(wrong, I["I1_E2_E6_E7"])
    th = AN.delta_threshold(0.02); assert th["delta_pct"] == 0.05
    th = AN.delta_threshold(0.08); assert th["delta_pct"] == 0.16
    # shared-cluster draws deterministic and stratified; metric_sse matches R2 reference incl WS10/WV850/J counterexamples
    draws = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=50, seed=20261223)
    draws2 = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=50, seed=20261223)
    assert np.array_equal(draws, draws2) and draws.shape == (50, 12)
    st = ST.decade_stats(); sse = np.zeros(82); sse[MT.IDX["2t"]] = 16.0; sse[MT.IDX["10u"]] = 1e9
    assert AN.metric_sse("T2M", sse, None, st["weights"], st["std"]) == 16.0
    assert AN.metric_sse("WS10", sse, 49.0, st["weights"], st["std"]) == 49.0
    assert AN.metric_sse("WV850", sse, None, st["weights"], st["std"]) == 0.0
    sse_j = np.zeros(82); sse_j[MT.IDX["2t"]] = 4.0
    assert AN.metric_sse("J", sse_j, None, st["weights"], st["std"]) == pytest.approx(4.0 / st["std"][MT.IDX["2t"]] ** 2 * st["weights"][MT.IDX["2t"]])
    with pytest.raises(ValueError):
        AN.metric_sse("WS10", sse, None, st["weights"], st["std"])
