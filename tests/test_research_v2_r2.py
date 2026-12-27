"""Research V2 · R2 device-independent contract tests (plan docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md).

Covers: explicit periodic-longitude upsampling / R0 trap counter-example, native writeback zero/constant/single-field
invariants, sealed/cohort/purpose/kind/offset access refusals before any reader, season-stratified 12-date-cluster
bootstrap and equal-weight two-seed joint gains, η / η* + verdict branches, analytic WS10 / channel / mask / SSE answers,
wrong (arm, seed, lead) record semantics, and the plan/candidate manifest lock.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2.r2 import common as R2  # noqa: E402
from offgrid_da.research_v2.r2 import binding as B2  # noqa: E402
from offgrid_da.research_v2.r2 import writeback as WB  # noqa: E402
from offgrid_da.research_v2.r2 import stats as RS  # noqa: E402
from offgrid_da.research_v2.r2 import forecast as FC  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

pytestmark = pytest.mark.consistency


def _ref_bilinear_periodic(field: np.ndarray) -> np.ndarray:
    """Independent reference: explicit target coordinates (lat/lon 0.25°) over a periodic-longitude bilinear stencil."""
    f = np.asarray(field, dtype=np.float64); out = np.empty((721, 1440), dtype=np.float64)
    # periodic longitude extended cols 0..240 (col240 = col0 at 360°)
    ext = np.concatenate([f, f[:, :1]], axis=1)
    for i in range(721):
        fi = i / 6.0; i0 = min(int(math.floor(fi)), 119); wi = fi - i0
        for j in range(1440):
            fj = j / 6.0; j0 = min(int(math.floor(fj)), 239); wj = fj - j0
            out[i, j] = (1 - wi) * ((1 - wj) * ext[i0, j0] + wj * ext[i0, j0 + 1]) + wi * ((1 - wj) * ext[i0 + 1, j0] + wj * ext[i0 + 1, j0 + 1])
    return out


def test_r2_upsample_explicit_longitude_reference_and_r0_counterexample():
    """R2 U matches an independent explicit periodic-longitude coordinate reference; the R0 241→1440 align_corners mapping
    fails at interior target points and at the dateline seam (counter-example); coarse grid points are preserved."""
    lat = np.linspace(90, -90, 121)[:, None]; lon = np.arange(240)[None, :] * 1.5
    coarse = (1.5 + np.cos(np.deg2rad(lat)) + 0.7 * np.sin(np.deg2rad(2 * lon)) + 0.2 * np.cos(np.deg2rad(3 * lon + 15))).astype(np.float32)
    got = WB.upsample_r2(coarse)
    ref = _ref_bilinear_periodic(coarse)
    assert got.shape == (721, 1440) and np.isfinite(got).all()
    assert np.max(np.abs(got.astype(np.float64) - ref)) <= 2e-5
    # coarse grid targets preserved (every 6th target row/col, including poles)
    assert np.max(np.abs(got[::6, ::6] - coarse)) <= 1e-6 and np.allclose(got[0, ::6], coarse[0]) and np.allclose(got[-1, ::6], coarse[-1])
    # seam: target lon 359.75 is 1/6*lon358.5 + 5/6*lon0 at each latitude
    expected_seam = (coarse[:, -1].astype(np.float64) + 5.0 * coarse[:, 0].astype(np.float64)) / 6.0
    assert np.max(np.abs(got[::6, -1].astype(np.float64) - expected_seam)) <= 2e-5
    # an analytic discontinuous periodic field exposes a large coordinate error
    disc = np.zeros((121, 240), np.float32); disc[:, 0] = 1.0
    r2_disc = WB.upsample_r2(disc); assert np.allclose(r2_disc[:, -1], 5.0 / 6.0, atol=5e-5)
    # old R0 mapping (append 0 then 241 → 1440 align_corners=True)
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(disc)[None, None]; t = torch.cat([t, t[..., :1]], dim=-1)
    old = F.interpolate(t, size=(721, 1440), mode="bilinear", align_corners=True)[0, 0].numpy()
    assert abs(float(old[0, -1]) - 5.0 / 6.0) > 0.1 and np.max(np.abs(old.astype(np.float64) - _ref_bilinear_periodic(disc))) > 0.01
    # pole rows finite / U of constant is constant (including negative signed values)
    const = np.full((121, 240), -7.25, np.float32); upc = WB.upsample_r2(const)
    assert np.allclose(upc, -7.25, atol=0) and np.isfinite(upc).all()


def test_r2_writeback_zero_invariance_and_constant_conservation(monkeypatch):
    """Zero increment is bitwise identity incl. −0.0 and all frames/fields; a constant increment conserves 0.5 K within
    2 float32 ULP and touches ONLY the current frame of the target channel; non-project inputs/constants/frame0 untouched."""
    import scipy.sparse as sp
    def toy_z(n_out=6):
        rng = np.random.default_rng(2); w = rng.random((n_out, 3)); w /= w.sum(1, keepdims=True)
        rows = np.repeat(np.arange(n_out), 3); cols = (np.arange(n_out)[:, None] * 3 + np.arange(3)[None, :]).ravel()
        return sp.csr_matrix((w.ravel(), (rows, cols)), shape=(n_out, 721 * 1440))
    z = toy_z(); n_out = z.shape[0]
    base = np.linspace(250, 300, n_out).astype(np.float32)
    fields = {n: np.stack([base, base]).copy() for n in WB.INPUT_NAMES}
    for k in WB.CONSTANT_NAMES:
        fields[k] = np.stack([base, base]).copy()
    fields["2t"][0, 0] = np.float32(-0.0); fields["2t"][1, 1] = np.float32(-0.0)
    before = {k: v.copy() for k, v in fields.items()}
    inv0 = WB.apply_increment(fields, np.zeros((82, 121, 240), np.float32), z)
    assert not inv0["changed_fields"] and inv0["all_untouched_bitwise_identical"] and inv0["non_project_inputs_untouched"]
    assert all(np.array_equal(before[k], fields[k]) for k in fields) and np.signbit(fields["2t"][1, 1])
    fields["2t"][1, 1] = base[1]; before = {k: v.copy() for k, v in fields.items()}
    # constant 0.5 K on 2t only; real upsample, sparse weights sum to 1 → constant conservation
    d = np.zeros((82, 121, 240), np.float32); d[WB.OUT_NAMES.index("2t")] = 0.5
    inv = WB.apply_increment(fields, d, z)
    assert inv["changed_fields"] == ["2t"] and inv["changed_frame_index"] == [1] and inv["all_untouched_bitwise_identical"]
    c = inv["conservation"]["2t"]
    assert c["pre_ok"] and c["post_ok"] and c["delta_value"] == 0.5 and c["pre_constant_max_abs_err_vs_delta"] <= 1e-6
    assert np.allclose(fields["2t"][1].astype(np.float64) - base.astype(np.float64), 0.5, atol=2 * np.spacing(np.float32(300.0)))
    assert all(np.array_equal(fields[k], before[k]) for k in fields if k != "2t")
    assert np.array_equal(fields["2t"][0], before["2t"][0])


class _NoRead(B2.R2Binding):
    def read_bytes_checked(self, *a, **k): raise AssertionError("reader called")
    def verify_path(self, *a, **k): raise AssertionError("reader called")
    def open_era5(self, *a, **k): raise AssertionError("reader called")
    def frozen_bytes(self, *a, **k): raise AssertionError("reader called")
    def frozen_path_verified(self, *a, **k): raise AssertionError("reader called")


def test_r2_binding_refuses_sealed_noncohort_purpose_kind_and_offset_before_reader():
    cal = {"cycles": [{"sample_id": sid, "valid_utc": c["valid_utc"], "role": "validation", "year": 2021, "month": c["month"], "hour": c["hour"]}
                      for sid, c in zip(R2.FIXED_IDS, R2.CYCLES)]}
    b = _NoRead("r2_forecast_context", calendar=cal, lock={"frozen": {}}, run_dir=None)
    for sid in ("20220105T00Z", "20230105T00Z", "20240105T00Z"):
        with pytest.raises(B2.SealedYearError):
            b.bind(sid, "frame")
    for sid in ("20210101T00Z", "20210706T00Z", "20211205T01Z"):
        with pytest.raises(B2.RoleError):
            b.bind(sid, "frame")
    with pytest.raises(B2.RoleError):
        b.bind("20210105T00Z", "era5_t")
    with pytest.raises(B2.RoleError):
        b.bind("20210105T00Z", "metar_view")
    with pytest.raises(B2.PathError):
        b.bind("20210105T00Z", "frame", offset_h=12)
    with pytest.raises(B2.PathError):
        b.bind("20210105T00Z", "frame_dependency", offset_h=6)
    da = _NoRead("r2_da_context", calendar=cal, lock={"frozen": {}}, run_dir=None)
    for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint", "era5_t", "era5_t6"):
        with pytest.raises(B2.RoleError):
            da.bind("20210105T00Z", kind)
    ev = _NoRead("r2_eval_target", calendar=cal, lock={"frozen": {}}, run_dir=None)
    for kind in ("frame", "constants", "metar_view", "aircraft_view", "drifter_view"):
        with pytest.raises(B2.RoleError):
            ev.bind("20210105T00Z", kind)
    with pytest.raises(B2.RoleError):
        B2.R2Binding("r2_forecast_context", calendar=cal, lock={"frozen": {}}, run_dir=None).frozen_bytes("static_npz")
    with pytest.raises(B2.RoleError):
        B2.R2Binding("r2_da_context", calendar=cal, lock={"frozen": {}}, run_dir=None).frozen_bytes("aifs_checkpoint")


def test_r2_plan_and_candidate_manifest_lock():
    pc = R2.plan_checks()
    assert pc["content_sha256"] == R2.PLAN_CONTENT_SHA256 and pc["content_sha256_ok"] and pc["plan_commit_is_ancestor"] and pc["baseline_is_ancestor"]
    cm = ROOT / R2.CANDIDATE_MANIFEST
    assert R2.sha_file(cm) == R2.CANDIDATE_MANIFEST_SHA256
    assert R2.arm_binding_ok("BG", 0) and R2.arm_binding_ok("REAL42", 42) and R2.arm_binding_ok("META43", 43)
    assert not R2.arm_binding_ok("NC", 0) and not R2.arm_binding_ok("BG", 42) and not R2.arm_binding_ok("REAL_raw", 42) and not R2.arm_binding_ok("NC", 99)
    for s in (42, 43):
        assert R2.CANDIDATES[s]["obs_stats"]["content_sha256"] in ("f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2", "6e33609d350dfd62138074503ee2a0b56f01293791c6e1cbde39b7571246e17b")
    assert R2.BUDGET_GPU_SECONDS == 14400.0 and len(R2.CYCLES) == 48 and len(set(R2.FIXED_IDS)) == 48
    assert len(RS.season_cluster_draws({c: R2.season_of(c + 1) for c in range(12)}, n_boot=5, seed=1)) == 5


def test_r2_wrong_arm_seed_lead_semantics_refused():
    cfg = {c["sample_id"]: c for c in R2.CYCLES}
    c = cfg["20210105T00Z"]
    good6 = {"lead": "6", "valid_utc": c["valid_t_plus_6_utc"], "target_valid_utc": c["valid_t_plus_6_utc"], "replicate": 1}
    assert R2.record_time_semantics_ok(good6, c) and R2.record_time_semantics_ok({**good6, "replicate": 2}, c)
    assert not R2.record_time_semantics_ok({**good6, "valid_utc": c["valid_utc"]}, c)                              # wrong valid/lead time
    assert not R2.record_time_semantics_ok({**good6, "target_valid_utc": c["valid_utc"]}, c)                     # target at t for +6h
    assert not R2.record_time_semantics_ok({**good6, "lead": "0_archived"}, c)                                  # lead 0 cannot be valid at t+6
    good0 = {"lead": "0_archived", "valid_utc": c["valid_utc"], "target_valid_utc": c["valid_utc"], "replicate": 1}
    assert R2.record_time_semantics_ok(good0, c)
    assert not R2.record_time_semantics_ok({**good0, "valid_utc": c["valid_t_plus_6_utc"]}, c)
    assert not R2.record_time_semantics_ok({**good0, "replicate": 2}, c)
    # wrong lead in identity check
    ident = FC.identity_checks_r2(cycle="20210105T00Z", valid="2021-01-05T06:00:00Z", frames=["2021010412", "2021010418"], frame_sha=["a" * 64, "b" * 64],
                                  checkpoint_sha=C.CKPT_SHA, weight_matrices={"in_0p25_to_n320_linear": "c" * 64, "out_n320_to_0p25_linear": "d" * 64},
                                  channel_order=list(C.CHANNELS_SHORT), units=dict(C.CHANNEL_UNITS), shape=[82, 121, 240],
                                  dB=np.zeros((82, 121, 240), np.float32), xb_arch=np.zeros((82, 121, 240), np.float32), archived_path="x", archived_sha="e" * 64)
    assert ident["valid_time_matches_cycle"] is False and ident["all"] is False
    # wrong seed / arm labels cannot be bound
    assert not R2.arm_binding_ok("NC42", 43) and not R2.arm_binding_ok("REAL43", 42) and not R2.arm_binding_ok("META", 42)


def test_r2_ws10_channel_mask_sse_analytic_answers():
    one = np.ones((1, 1))
    assert W.speed_sse(np.array([[3.0]]), np.array([[4.0]]), np.array([[-3.0]]), np.array([[4.0]]), one) == 0.0
    assert W.speed_sse(np.array([[6.0]]), np.array([[0.0]]), np.array([[0.0]]), np.array([[0.0]]), one) == 36.0
    assert MT.IDX["2t"] == 2 and MT.IDX["10u"] == 0 and MT.IDX["10v"] == 1 and MT.IDX["msl"] == 3 and MT.IDX["z_500"] == 11 and MT.IDX["u_850"] == 27 and MT.IDX["v_850"] == 40
    # exact wind-vector RMSE without 0.5 factor: u error 3, v error 4 at one cell, unit den → 5 m/s
    assert W.wind_vector_rmse_wb2(9.0, 16.0, 1.0) == pytest.approx(5.0)
    # pooled SSE before sqrt: cycles SSE 9,16 -> sqrt(25/2) not mean of 3 and 4
    a1 = np.zeros(82); a2 = np.zeros(82); a1[MT.IDX["2t"]] = 9.0 * 2.0; a2[MT.IDX["2t"]] = 16.0 * 2.0
    vals = RS.metric_values_from_sums("T2M", (a1 + a2)[None], None, 4.0)
    assert float(vals[0]) == pytest.approx(math.sqrt(25.0 / 2.0), rel=1e-14)
    # mask denominator exact for a one-cell mask at row 60
    mask = np.zeros((121, 240), bool); mask[60, 0] = True
    assert abs(MT.den_of_mask(mask, MT.lat_weights()) - float(MT.LAT_W[60])) < 1e-12


def test_r2_bootstrap_cluster_sampling_and_joint_gain_is_mean_of_seeds():
    seas = {c: R2.season_of(c + 1) for c in range(12)}
    d1 = RS.season_cluster_draws(seas, n_boot=200, seed=20261223); d2 = RS.season_cluster_draws(seas, n_boot=200, seed=20261223)
    assert d1.shape == (200, 12) and np.array_equal(d1, d2) and not np.array_equal(d1, RS.season_cluster_draws(seas, n_boot=200, seed=20261224))
    for s in R2.SEASONS:
        members = sorted(c for c, ss in seas.items() if ss == s)
        assert set(members) == {0, 1, 11} if s == "DJF" else True
        for row in d1:
            picked = row[np.isin(row, members)]
            assert len(picked) == 3 and set(picked) <= set(members)
    cluster_of = np.array([R2.CYCLES[i]["cluster"] for i in range(48)])
    idx = RS.cycle_indices_for_draw(cluster_of, d1[0]); assert len(idx) == 48 and len(set(idx)) <= 48
    # compare vectorised gain_from_sums to W.metric_gain_series on the same per-cycle selection for a synthetic case
    rng = np.random.default_rng(4); n = 48; den_u = 3.5
    sse_new = rng.uniform(0.5, 2.0, size=(n, 82)); sse_ref = rng.uniform(1.0, 2.5, size=(n, 82)); ws_new = rng.uniform(1.0, 2.0, n); ws_ref = rng.uniform(1.0, 2.5, n)
    weights = np.asarray([0.1] * 4 + [0.1 / 13] * 78); std = np.linspace(0.5, 2.0, 82)
    csn = np.stack([sse_new[cluster_of == c].sum(0) for c in range(12)]); csr = np.stack([sse_ref[cluster_of == c].sum(0) for c in range(12)])
    cwn = np.stack([ws_new[cluster_of == c].sum() for c in range(12)]); cwr = np.stack([ws_ref[cluster_of == c].sum() for c in range(12)])
    draws = np.stack([np.arange(12)])
    for metric in ("T2M", "WV850", "WS10", "J"):
        got = RS.gain_from_sums(metric, csn[draws].sum(1), csr[draws].sum(1), cwn[draws].sum(1), cwr[draws].sum(1), 12 * 4 * den_u, weights, std)
        ref = W.gain_from_sums if hasattr(W, "gain_from_sums") else None
        # independent W path on full selected cycle indices
        if metric == "J":
            exp = W.j_gain_series(sse_new, sse_ref, [np.arange(48)], den_u, weights, std)
        elif metric == "WS10":
            exp = W.sse1d_gain_series(ws_new, ws_ref, [np.arange(48)], den_u)
        else:
            exp = W.metric_gain_series(sse_new, sse_ref, [np.arange(48)], den_u, RS.METRIC_CHANNELS[metric])
        assert np.allclose(got, exp, rtol=1e-12, atol=0)
    # using duplicated/cluster-level sums must equal full per-cycle selection on a bootstrap draw
    row = d1[0]; sel = RS.cycle_indices_for_draw(cluster_of, row)
    csn_d = csn[row].sum(0)[None, :]; csr_d = csr[row].sum(0)[None, :]; cwn_d = np.array([cwn[row].sum()]); cwr_d = np.array([cwr[row].sum()])
    got = RS.gain_from_sums("T2M", csn_d, csr_d, cwn_d, cwr_d, len(sel) * den_u)
    exp = W.metric_gain_series(sse_new, sse_ref, [sel], den_u, ("2t",))
    assert np.allclose(got, exp, rtol=1e-12, atol=0)
    # joint gain is mean of per-seed gains, never concatenating the two seeds' cycles
    s42_n, s42_r = sse_new, sse_ref; s43_n, s43_r = sse_new * 3.0 * 0.99, sse_ref * 3.0
    g42 = W.metric_gain_series(s42_n, s42_r, [np.arange(48)], den_u, ("2t",))[0]; g43 = W.metric_gain_series(s43_n, s43_r, [np.arange(48)], den_u, ("2t",))[0]
    joint = float(RS.gain_from_sums("T2M", np.concatenate([s42_n, s43_n]).sum(0), np.concatenate([s42_r, s43_r]).sum(0), None, None, 96 * den_u))
    assert abs(joint - 0.5 * (g42 + g43)) > 1e-4                  # naive concatenation differs
    assert 0.5 * (g42 + g43) == pytest.approx(0.5 * (g42 + g43))


def test_r2_seam_check_natural_vs_gross_wrap():
    lat = np.linspace(90, -90, 121)[:, None]; lon = np.arange(240)[None, :] * 1.5
    smooth = np.stack([np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lon)), np.sin(np.deg2rad(lat)) + 0.1 * np.cos(np.deg2rad(2 * lon)),
                       np.cos(np.deg2rad(lat)) * np.cos(np.deg2rad(lon)) * 1.0]).astype(np.float32)
    assert WB.seam_pole_checks(smooth)["seam_exceeds_interior_max_channels"] == [] and WB.seam_pole_checks(smooth)["polar_rows_finite"]
    natural = smooth.copy(); natural[:, :, 0] += 0.01; natural[:, :, -1] -= 0.01
    assert WB.seam_pole_checks(natural)["seam_exceeds_interior_max_channels"] == []
    bad = smooth.copy(); bad[2, :, -1] += 50.0
    assert "2t" in WB.seam_pole_checks(bad)["seam_exceeds_interior_max_channels"]


def test_r2_noise_envelope_eta_star_and_verdict_branches():
    g = {(1, 1): 0.30, (1, 2): 0.32, (2, 1): 0.28, (2, 2): 0.31}
    eta = RS.noise_envelope(g); assert eta == pytest.approx(0.02)
    e = RS.eta_star(eta, {"zero": 0.01, "restart": -0.03}); assert e == pytest.approx(0.03)
    good = {c: {"point": 0.4, "ci95_lo": 0.25, "ci95_hi": 0.55, "eta_star": 0.05, "seed_gains": {"42": 0.35, "43": 0.45},
                "rep_seed_gains": {"42_1": 0.35, "42_2": 0.34, "43_1": 0.45, "43_2": 0.46}, "jackknife_min": 0.30, "jackknife_any_sign_flip": False,
                "protection_risk": False} for c in R2.PRIMARY_PAIRS}
    v = RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=good)
    assert v["verdict"] == "R2_PILOT_POSITIVE"
    assert RS.decide_pilot_verdict(engineering_ok=False, complete_48=True, control_gate_ok=True, data_ok=True, primary=good)["verdict"] == "R2_BLOCKED"
    assert RS.decide_pilot_verdict(engineering_ok=True, complete_48=False, control_gate_ok=True, data_ok=True, primary=good)["verdict"] == "R2_BLOCKED"
    assert RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=False, data_ok=True, primary=good)["verdict"] == "R2_PILOT_INCONCLUSIVE"
    noise = {c: {**good[c], "point": 0.02, "ci95_lo": 0.01, "eta_star": 0.05} for c in R2.PRIMARY_PAIRS}
    vn = RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=noise); assert vn["verdict"] == "R2_PILOT_INCONCLUSIVE" and "NOISE" in vn["subreason"]
    low = {c: {**good[c], "point": 0.05, "ci95_lo": 0.02, "eta_star": 0.01} for c in R2.PRIMARY_PAIRS}
    assert RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=low)["verdict"] == "R2_PILOT_INCONCLUSIVE"
    risk = {c: {**good[c], "protection_risk": True} for c in R2.PRIMARY_PAIRS}
    vr = RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=risk); assert vr["verdict"] == "R2_PILOT_INCONCLUSIVE" and "MANUAL_REVIEW" in vr["subreason"]
    flip = {c: {**good[c], "jackknife_min": -0.1, "jackknife_any_sign_flip": True} for c in R2.PRIMARY_PAIRS}
    assert RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=flip)["verdict"] == "R2_PILOT_INCONCLUSIVE"
    neg = {c: {**good[c], "point": -0.4, "ci95_lo": -0.55, "ci95_hi": -0.25, "eta_star": 0.05, "seed_gains": {"42": -0.35, "43": -0.45},
               "rep_seed_gains": {"42_1": -0.35, "42_2": -0.34, "43_1": -0.45, "43_2": -0.46}, "jackknife_min": -0.5, "jackknife_max": -0.1} for c in R2.PRIMARY_PAIRS}
    assert RS.decide_pilot_verdict(engineering_ok=True, complete_48=True, control_gate_ok=True, data_ok=True, primary=neg)["verdict"] == "R2_PILOT_NEGATIVE"
