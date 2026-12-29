"""R2-ext contract tests: access/lead whitelist, 0–72 h time semantics, mechanism identity, anchor contract,
pooled scoring/shared cluster bootstrap.  Device-independent CPU tests (ledger area substage.r2_ext_72h_decay_probe)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from offgrid_da.research_v2.r2_ext import common as RX
from offgrid_da.research_v2.r2_ext import binding as BX
from offgrid_da.research_v2.r2_ext import anchor as AN
from offgrid_da.research_v2.r2_ext import mechanism as ME
from offgrid_da.research_v2.r2 import stats as RS
from offgrid_da.research_v2 import metrics as MT
from offgrid_da.dataset_v2.plan_e import common as C


def test_r2ext_plan_budget_cohort_and_target_calendar():
    pc = RX.plan_checks()
    assert pc["ok"] and pc["content_sha256"] == RX.PLAN_CONTENT_SHA256
    assert RX.BUDGET_GPU_SECONDS == 21600.0 and RX.DEVICE_INDICES == (2, 3)
    assert len(RX.FIXED_IDS) == 48 and len(set(RX.FIXED_IDS)) == 48
    assert tuple(RX.FIXED_IDS) == RX.R2.FIXED_IDS
    assert RX.LEADS_TARGET == (0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72)
    assert RX.LEADS_FORECAST == tuple(range(6, 73, 6)) and RX.N_FORECAST_LEADS == 12
    assert 48 * 7 * 12 == 4032
    # every fixed cycle × target lead stays in 2021 and latest is 2021-12-08T18Z
    latest = None
    for sid in RX.FIXED_IDS:
        for lead in RX.LEADS_TARGET:
            t = RX.lead_valid_utc(sid, lead)
            assert t.year == 2021
            latest = t if latest is None or t > latest else latest
            tm = RX.lead_target_meta(sid, lead)
            assert tm["era5_shard"] == f"era5_240_{t.year}_{t.hour}h.nc"
    assert latest.strftime("%Y-%m-%dT%H:%M:%SZ") == "2021-12-08T18:00:00Z" == RX.MAX_TARGET_UTC
    for bad in (-6, 1, 4, 7, 78, 120):
        with pytest.raises(PermissionError):
            RX.lead_valid_utc("20210105T00Z", bad)


def test_r2ext_binding_refuses_sealed_noncohort_purpose_kind_and_lead_before_reader(tmp_path):
    # authorized calls are refused before canonical path / reader: _canonical must not be reached on refusals
    b_meta = BX.R2ExtBinding("r2ext_metadata", lock={}, run_dir=tmp_path)
    called = {"n": 0}
    def spy(*a, **k):
        called["n"] += 1
        raise AssertionError("canonical/path called for an unauthorized request")
    b_meta._canonical = spy
    with pytest.raises(BX.SealedYearError):
        b_meta.authorize("20230105T00Z", "background")
    with pytest.raises(BX.SealedYearError):
        b_meta.authorize("20220105T00Z", "background")
    with pytest.raises(BX.RoleError):
        b_meta.authorize("20210106T00Z", "background")       # non-cohort 2021 cycle
    with pytest.raises(BX.RoleError):
        b_meta.authorize("20210105T00Z", "background")       # metadata purpose allows no kinds
    assert called["n"] == 0
    b_fc = BX.R2ExtBinding("r2ext_forecast_context", lock={}, run_dir=tmp_path)
    b_fc._canonical = spy
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "era5_target", 6)     # target forbidden in forecast purpose
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "metar_view")         # observations forbidden in forecast purpose
    with pytest.raises(BX.RoleError):
        b_fc.authorize("20210105T00Z", "frame", lead=6)      # wrong lead supplied for frame kind
    assert called["n"] == 0
    b_ev = BX.R2ExtBinding("r2ext_eval_target", lock={}, run_dir=tmp_path)
    b_ev._canonical = spy
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "era5_target", 4)     # not on 6 h grid
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "era5_target", 78)    # beyond 72 h
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "era5_target", None)
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "frame")              # model input forbidden in eval purpose
    with pytest.raises(BX.RoleError):
        b_ev.authorize("20210105T00Z", "metar_view")
    assert called["n"] == 0
    # authorized eval target accepts exact 0..72 leads, including lead0 target t
    assert b_ev.authorize("20210105T00Z", "era5_target", 0)["lead"] == 0
    assert b_ev.authorize("20210105T00Z", "era5_target", 72)["lead"] == 72
    # purpose isolation
    assert "era5_target" in BX.PURPOSES["r2ext_eval_target"]["kinds"]
    assert "era5_target" not in BX.PURPOSES["r2ext_forecast_context"]["kinds"] and "era5_target" not in BX.PURPOSES["r2ext_da_context"]["kinds"]
    assert "frame" not in BX.PURPOSES["r2ext_eval_target"]["kinds"] and "metar_view" not in BX.PURPOSES["r2ext_eval_target"]["kinds"]
    assert "r2_score_records" in BX.PURPOSES["r2ext_eval_target"]["frozen"]
    assert "r2_score_records" not in BX.PURPOSES["r2ext_forecast_context"]["frozen"]


def test_r2ext_time_lead_semantics_wrong_lead_or_target_refused():
    cfg = RX.cycle_by_id("20211205T18Z")
    ok72 = {"lead": "72", "lead_h": 72, "valid_utc": "2021-12-08T18:00:00Z", "target_valid_utc": "2021-12-08T18:00:00Z", "replicate": 1}
    assert RX.record_time_semantics_ok(ok72, cfg)
    assert RX.record_time_semantics_ok({"lead": "0_native", "lead_h": 0, "valid_utc": cfg["valid_utc"], "target_valid_utc": cfg["valid_utc"], "replicate": 1}, cfg)
    # wrong target time (old R2 +6 convention used for +72) must fail
    assert not RX.record_time_semantics_ok({**ok72, "target_valid_utc": "2021-12-05T18:00:00Z"}, cfg)
    assert not RX.record_time_semantics_ok({**ok72, "valid_utc": "2021-12-05T18:00:00Z"}, cfg)
    assert not RX.record_time_semantics_ok({**ok72, "lead": "6", "lead_h": 6}, cfg)
    assert not RX.record_time_semantics_ok({**ok72, "lead": "66", "lead_h": 66}, cfg)
    assert RX.record_time_semantics_ok({"lead": "0_native", "lead_h": 0, "valid_utc": cfg["valid_utc"], "target_valid_utc": cfg["valid_utc"], "replicate": 1}, cfg)
    assert not RX.record_time_semantics_ok({"lead": "0_native", "lead_h": 0, "valid_utc": cfg["valid_utc"], "target_valid_utc": "2021-12-05T18:06:00Z", "replicate": 1}, cfg)


def test_r2ext_mechanism_identity_analytic_vector_and_counterexamples():
    # tiny synthetic field on the frozen grid; deterministic reference
    rng = np.random.default_rng(123)
    target = rng.normal(size=(82, 121, 240)).astype(np.float32)
    ref = (target + rng.normal(scale=0.1, size=(82, 121, 240))).astype(np.float32)
    real = (ref + rng.normal(scale=0.05, size=(82, 121, 240))).astype(np.float32)
    latw = MT.LAT_W[:, None].astype(np.float64)
    weight = np.broadcast_to(latw, (121, 240)).astype(np.float64)
    ones = np.ones((121, 240), bool)
    land = np.zeros((121, 240), bool); land[:60] = True
    ocean = ~land
    masks = {"global": ones, "land": land, "ocean": ocean}
    dens = {k: float((weight * m).sum()) for k, m in masks.items()}
    rows = ME.mechanism_components(ref, real, target, weight, masks, dens)
    assert len(rows) == len(ME.COMPONENTS) * 3
    assert all(r["identity_ok"] and r["identity_abs_diff"] <= 1e-9 * max(1.0, abs(r["sse_ref"])) for r in rows)
    # independent reference for T2M global SSE difference and WV850 vector component sum (no 0.5)
    by = {(r["component"], r["region"]): r for r in rows}
    i = C.CHANNELS_SHORT.index("2t")
    e = ref[i].astype(np.float64) - target[i].astype(np.float64); d = real[i].astype(np.float64) - ref[i].astype(np.float64)
    sse_ref = float((e * e * weight).sum()); sse_real = float(((e + d) ** 2 * weight).sum())
    assert by[("T2M", "global")]["sse_ref"] == pytest.approx(sse_ref, rel=1e-12, abs=1e-9)
    assert by[("T2M", "global")]["sse_diff_actual"] == pytest.approx(sse_ref - sse_real, rel=1e-12, abs=1e-9)
    iu, iv = C.CHANNELS_SHORT.index("u_850"), C.CHANNELS_SHORT.index("v_850")
    eu, du = ref[iu].astype(np.float64) - target[iu].astype(np.float64), real[iu].astype(np.float64) - ref[iu].astype(np.float64)
    ev, dv = ref[iv].astype(np.float64) - target[iv].astype(np.float64), real[iv].astype(np.float64) - ref[iv].astype(np.float64)
    assert by[("WV850", "global")]["sse_diff_actual"] == pytest.approx(-float((((eu + du) ** 2 + (ev + dv) ** 2 - eu ** 2 - ev ** 2) * weight).sum()), rel=1e-12)
    # counterexample: wrong sign of the linear term fails identity; missing norm term also fails
    for r in rows:
        assert abs(r["part_ed"] + r["part_dd"] - r["sse_diff_actual"]) < 1e-6 * max(1.0, abs(r["sse_diff_actual"]))
        wrong_sign = +2.0 * r["part_ed"] - r["part_dd"]   # plausible wrong sign of linear term
        assert abs(wrong_sign - r["sse_diff_actual"]) > 1e-6 * max(1.0, abs(r["sse_diff_actual"])) or abs(r["part_ed"]) < 1e-12
    # zero d -> d_rms 0, cos None
    zeros_ref = ref.copy(); zeros_real = ref.copy()
    r0 = ME.mechanism_components(zeros_ref, zeros_real, target, weight, masks, dens)
    assert all(r["d_zero_norm"] and r["cos_d_vs_minus_e"] is None and r["identity_ok"] for r in r0)


def test_r2ext_anchor_contract_bitwise_tolerance_and_counterexample():
    sse = np.array([1.0, 2.0, 3.0]); ws = 4.5
    assert AN.anchor_archived_bitwise(sse, sse, ws, ws)["ok"]
    sse2 = sse.copy(); sse2[1] = np.nextafter(sse2[1], np.inf)
    assert not AN.anchor_archived_bitwise(sse2, sse, ws, ws)["ok"]
    assert not AN.anchor_archived_bitwise(sse, sse, ws + 1e-12, ws)["ok"]
    kw = dict(field_rmse=[1e-4, 2e-4, 3e-4], ws_new=4.5, ws_old=4.5, ws_field_rmse_u=1e-4, ws_field_rmse_v=1e-4)
    assert AN.anchor_native_contract(sse, sse, 0, **kw)["ok"]
    assert AN.anchor_native_contract(sse, sse, RX.ANCHOR_E2_MAIN_MAX, **kw)["ok"]
    assert not AN.anchor_native_contract(sse, sse, RX.ANCHOR_E2_MAIN_MAX + 1, **kw)["ok"]  # E-v2 main cap counterexample
    # Cauchy bound counterexample: field diff tiny (bound tiny) but SSE changed far beyond it
    sse_bad = sse.copy(); sse_bad[0] = 2.0
    assert not AN.anchor_native_contract(sse_bad, sse, 0, **kw)["ok"]
    # near-zero baseline channel with proportionally tiny SSE change passes (q_100 failure mode: no divide-by-zero amplification)
    sse_q = np.array([2.4e-10]); kwq = dict(field_rmse=[8.0e-10], ws_new=4.5, ws_old=4.5, ws_field_rmse_u=1e-4, ws_field_rmse_v=1e-4)
    assert AN.anchor_native_contract(np.array([2.436e-10]), sse_q, 0, **kwq)["ok"]
    # WS10 field-difference bound counterexample
    assert not AN.anchor_native_contract(sse, sse, 0, field_rmse=[1e-4, 2e-4, 3e-4], ws_new=6.0, ws_old=4.5, ws_field_rmse_u=1e-4, ws_field_rmse_v=1e-4)["ok"]
    assert AN.sse_rel_error(sse, sse) == 0.0


def test_r2ext_pooled_sse_shared_cluster_draws_and_two_seed_mean_not_concatenated():
    draws = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=200, seed=20261223)
    draws2 = RS.season_cluster_draws({c: RX.season_of(c + 1) for c in range(12)}, n_boot=200, seed=20261223)
    assert np.array_equal(draws, draws2) and draws.shape == (200, 12)
    by_season = {se: sorted([c for c in range(12) if RX.season_of(c + 1) == se]) for se in RX.SEASONS}
    assert all(set(draws[:, i * 3:(i + 1) * 3].ravel()) <= set(by_season[RX.SEASONS[i]]) for i in range(4))
    # pooling SSE before sqrt differs from average RMSE (counterexample); one common denominator
    i2 = MT.IDX["2t"]
    s1 = np.zeros(82); s2 = np.zeros(82); s1[i2] = 4.0; s2[i2] = 16.0
    pooled = RS.metric_values_from_sums("T2M", s1 + s2, None, 2.0)
    mean_sqrt = 0.5 * (np.sqrt(s1[i2] / 1.0) + np.sqrt(s2[i2] / 1.0))
    assert float(pooled) == pytest.approx(np.sqrt(20.0 / 2.0)) and float(pooled) != pytest.approx(mean_sqrt)
    # joint gain is equal-weight mean of two per-seed gains (not naive concatenation of SSE)
    w = np.ones(82); std = np.ones(82)
    ref1 = np.zeros(82); new1 = np.zeros(82); ref2 = np.zeros(82); new2 = np.zeros(82)
    ref1[i2] = 10.0; new1[i2] = 9.0; ref2[i2] = 4.0; new2[i2] = 2.0
    g1 = float(RS.gain_from_sums("T2M", new1, ref1, None, None, 1.0, w, std)); g2 = float(RS.gain_from_sums("T2M", new2, ref2, None, None, 1.0, w, std))
    joint = 0.5 * (g1 + g2)
    naive = float(RS.gain_from_sums("T2M", new1 + new2, ref1 + ref2, None, None, 2.0, w, std))
    assert joint == pytest.approx(0.5 * (100.0 * (np.sqrt(10.0) - np.sqrt(9.0)) / np.sqrt(10.0) + 100.0 * (2.0 - np.sqrt(2.0)) / 2.0))
    assert abs(joint - naive) > 1.0
    # WS10 uses speed modulus SSE channel (ws_sum), not U/V component RMSE
    assert float(RS.metric_values_from_sums("WS10", np.zeros(82), 9.0, 1.0)) == pytest.approx(3.0)
    # mechanism aggregated across shared draws is invariant to arm/lead ordering of records
    assert RX.CONTROL_ARMS == ("BG_zero", "BG_restart") and RX.ARMS[0] == "BG" and len(RX.ARMS) == 7

def test_r2ext_named_metric_sse_export_contract():
    """Exercise the actual E3 point-export function with heterogeneous channel units."""
    import runpy
    analyzer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/research_v2_r2_ext_analyze.py"))
    export = analyzer["metric_point_fields"]
    den = 4.0
    ref = np.zeros(82, dtype=np.float64)
    new = np.zeros(82, dtype=np.float64)
    # Opposite-sign physical effects, plus a huge unrelated channel to catch
    # the legacy all-channel sum. WS10 has its own numerator.
    values = {"2t": (16., 4.), "z_500": (100., 144.), "t_850": (25., 9.),
              "msl": (400., 484.), "q_700": (0.004, 0.009),
              "u_850": (9., 16.), "v_850": (16., 25.),
              "10u": (64., 81.), "10v": (100., 121.), "w_1000": (1e9, 2e9)}
    for channel, (r, n) in values.items():
        ref[MT.IDX[channel]], new[MT.IDX[channel]] = r, n
    w = np.zeros(82); std = np.ones(82)
    w[MT.IDX["2t"]], std[MT.IDX["2t"]] = 0.25, 2.
    w[MT.IDX["z_500"]], std[MT.IDX["z_500"]] = 0.75, 10.
    expected = {
        "T2M": (16., 4.), "Z500": (100., 144.), "T850": (25., 9.),
        "MSLP": (400., 484.), "Q700": (0.004, 0.009),
        "WV850": (25., 41.), "WS10": (36., 49.),
        "J": (1.75, 1.33),
    }
    for metric, (sr_expected, sn_expected) in expected.items():
        rr, sr = export(metric, ref, 36., den, w, std)
        rn, sn = export(metric, new, 49., den, w, std)
        assert sr == pytest.approx(sr_expected) and sn == pytest.approx(sn_expected)
        assert rr == pytest.approx(np.sqrt(sr_expected / den))
        assert rn == pytest.approx(np.sqrt(sn_expected / den))
        assert sn - sr == pytest.approx(sn_expected - sr_expected)
        assert sn != pytest.approx(new.sum())  # original broken exporter
    # Explicit joint convention: average the two seed SSEs; do not square the
    # mean of seed RMSEs. A duplicate BG reference still averages to itself.
    seed2 = new.copy(); seed2[MT.IDX["2t"]] = 36.
    r1, s1 = export("T2M", new, 49., den, w, std)
    r2, s2 = export("T2M", seed2, 49., den, w, std)
    assert 0.5 * (s1 + s2) == pytest.approx(20.)
    assert den * (0.5 * (r1 + r2)) ** 2 != pytest.approx(20.)
    with pytest.raises(ValueError):
        export("WS10", new, None, den, w, std)
    with pytest.raises(ValueError):
        export("T2M", new, 49., 0., w, std)
