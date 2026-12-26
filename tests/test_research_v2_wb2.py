"""WB2-style seven headline metrics (docs/AI4DA_EVALUATION_METRICS.md §1–§2; library ``offgrid_da.research_v2.wb2``): channel identity and units,
WV850 without the 0.5 factor, WS10 as a per-point speed modulus that the component SSE cannot determine, pooled-SSE-before-sqrt, the preregistered
day-block sampler, direction fixed by name, the alignment contract and the two-path headline table.  Device-independent and synthetic."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

pytestmark = pytest.mark.consistency

ARMS = ("bg", "nc", "META_ema", "REAL_ema")
DEN = 7.5


def _mini_calendar(n_days: int = 8, seed: int = 0, arms=ARMS):
    """Synthetic per-cycle records of 2021 (4 phases per day, channel 2..5 carry the signal) and the matching summary — the reference RMSE is built
    independently from the per-cycle SSE."""
    rng = np.random.default_rng(seed); per = []; acc = {k: np.zeros(82) for k in arms}
    for d in range(n_days):
        for h in (0, 6, 12, 18):
            sse = {k: np.zeros(82) for k in arms}
            for i, k in enumerate(arms):
                sse[k][:] = rng.uniform(0.5, 4.0, size=82) * (1.0 + 0.1 * i) ** 2            # every channel carries signal (arm-dependent scale)
                acc[k] += sse[k]
            per.append({"sample_id": f"2021{1 + d // 28:02d}{1 + d % 28:02d}T{h:02d}Z", "hour": h, "month": 1 + d // 28, "den": DEN, "sse": {k: sse[k].tolist() for k in arms}})
    n = len(per)
    fin = {"physical_rmse_by_channel": {k: {c: math.sqrt(acc[k][i] / (n * DEN)) for i, c in enumerate(C.CHANNELS_SHORT)} for k in arms}}
    return per, fin


def test_seven_channel_identity_units_and_display_factors():
    """Channel identity comes from the frozen CHANNELS_SHORT / MT.IDX (never hand-set indices); native units from CHANNEL_UNITS; the display
    conversions are the same factor for every arm.  Counter-example: the METAR variable id 0 is T2M, but channel 0 is 10u."""
    expected = {"Z500": (["z_500"], 11), "T850": (["t_850"], 53), "T2M": (["2t"], 2), "WS10": (["10u", "10v"], None), "MSLP": (["msl"], 3), "Q700": (["q_700"], 65), "WV850": (["u_850", "v_850"], None)}
    assert list(W.SEVEN) == ["Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850"]
    for m, (chs, first) in expected.items():
        assert list(W.SEVEN[m][0]) == chs and all(MT.IDX[c] == C.CHANNELS_SHORT.index(c) for c in chs)
        assert all(C.CHANNEL_UNITS[c] == W.SEVEN[m][1] for c in chs)
        if first is not None:
            assert MT.IDX[chs[0]] == first
    assert MT.IDX["10u"] == 0 and MT.IDX["2t"] == 2 and MT.IDX["u_850"] == 27 and MT.IDX["v_850"] == 40
    assert W.DISPLAY["Z500"] == ("gpm", 1.0 / 9.80665) and W.DISPLAY["MSLP"] == ("hPa", 1e-2) and W.DISPLAY["Q700"] == ("g/kg", 1e3) and W.DISPLAY["T2M"][1] == 1.0


def test_wv850_is_the_wind_vector_rmse_without_the_half_factor():
    """WB2 WV850 = sqrt((SSE_u + SSE_v)/D): errors 3 and 4 m/s give 5 m/s.  Counter-examples: the historical metrics.wind_vector_rmse (factor 0.5) and
    the /sqrt(2) variant give 3.54; the sqrt(RMSE_u² + RMSE_v²) shortcut only holds under the SAME denominator."""
    den = 7.0
    assert W.wind_vector_rmse_wb2(9.0 * den, 16.0 * den, den) == pytest.approx(5.0)
    assert math.sqrt(3.0 ** 2 + 4.0 ** 2) == pytest.approx(5.0)                                                   # the shortcut under the common denominator
    assert MT.wind_vector_rmse(9.0, 16.0) == pytest.approx(math.sqrt(12.5)) and abs(MT.wind_vector_rmse(9.0, 16.0) - 5.0) > 1.0
    assert math.sqrt((9.0 + 16.0) / 2.0) == pytest.approx(3.5355339) and abs(3.5355339 - 5.0) > 1.0                 # /sqrt(2) is not WV850
    u_separate, v_separate = math.sqrt(36.0 / 4.0), math.sqrt(144.0 / 9.0)                                        # 3 and 4 under DIFFERENT denominators …
    common = W.wind_vector_rmse_wb2(36.0, 144.0, 13.0)
    assert math.sqrt(u_separate ** 2 + v_separate ** 2) == pytest.approx(5.0) and abs(common - 5.0) > 0.1            # … the shortcut no longer holds
    with pytest.raises(ValueError):
        W.wind_vector_rmse_wb2(1.0, 1.0, 0.0)


def test_ws10_same_speed_opposite_direction_and_component_sse_ambiguity():
    """WS10 takes the modulus per point BEFORE subtracting: pred (3, 4) vs target (−3, 4) → speed error 0, component / vector error 6 m/s.
    Two fields with IDENTICAL component SSE have speed errors 0 and 6 m/s, so the component SSE cannot determine WS10 (→ NOT_COMPUTABLE).
    speed_sse equals a naive loop (reference) and is invariant to swapping prediction and target."""
    one = np.ones((1, 1))                                                                                             # one cell, unit cos-lat weight
    assert W.speed_sse(np.array([[3.0]]), np.array([[4.0]]), np.array([[-3.0]]), np.array([[4.0]]), one) == 0.0
    assert math.sqrt(6.0 ** 2 + 0.0 ** 2) == 6.0                                                                   # what a component-based surrogate would report
    a = W.speed_sse(np.array([[3.0]]), np.array([[4.0]]), np.array([[-3.0]]), np.array([[4.0]]), one); b = W.speed_sse(np.array([[6.0]]), np.array([[0.0]]), np.array([[0.0]]), np.array([[0.0]]), one)
    comp_a, comp_b = ((3.0 + 3.0) ** 2, 0.0), (6.0 ** 2, 0.0)
    assert comp_a == comp_b and a == 0.0 and b == 36.0                                                             # same components, different WS10
    rng = np.random.default_rng(1); up, vp, ut, vt = (rng.normal(size=(2, 5, 7)) for _ in range(4)); latw = np.cos(np.deg2rad(np.linspace(90, -90, 5)))[None, :, None]
    ref = np.zeros(2)
    for c in range(2):
        for i in range(5):
            for j in range(7):                                                                                      # an exact naive loop is the independent reference
                e = math.hypot(up[c, i, j], vp[c, i, j]) - math.hypot(ut[c, i, j], vt[c, i, j]); ref[c] += e * e * latw[0, i, 0]
    got = W.speed_sse(up, vp, ut, vt, latw)
    assert got.shape == (2,) and np.allclose(got, ref, rtol=1e-12) and np.array_equal(W.speed_sse(ut, vt, up, vp, latw), got)
    big = W.speed_sse(np.zeros((121, 240)), np.zeros((121, 240)), np.ones((121, 240)), np.zeros((121, 240)), MT.LAT_W[:, None])
    assert big.shape == () and float(big) == pytest.approx(MT.DEN_UNIT)                                            # the production grid / lat weights: a constant 1 m/s speed error → the unit denominator
    assert W.WS10_MISSING == "NOT_COMPUTABLE_FROM_SAVED_SSE"


def test_scalar_rmse_pools_before_sqrt_and_refuses_bad_denominator():
    """Two cycles with SSE 1 and 9 over 2 cells each: pooled sqrt(10/4) ≠ the mean of per-cycle RMSEs (counter-example)."""
    assert W.scalar_rmse([1.0, 9.0], 4.0) == pytest.approx(math.sqrt(2.5)) and abs((math.sqrt(0.5) + math.sqrt(4.5)) / 2 - math.sqrt(2.5)) > 0.1
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            W.scalar_rmse([1.0], bad)


def test_resamples_reproduce_the_preregistered_decide_sampler():
    """The day blocks are those of research_v2_r1b_fix_score._resamples (seed 20261223, 5,000 draws): identical element-wise; a different seed differs."""
    import research_v2_r1b_fix_score as S
    for L, n_blocks in ((7, 53), (3, 122), (14, 27)):
        mine = W.circular_block_resamples(365, L, np.random.default_rng(20261223), 5000); ref = S._resamples(365, L, np.random.default_rng(20261223), 5000)
        assert mine.shape == (5000, n_blocks * L) and all(np.array_equal(mine[i], ref[i]) for i in range(5000)) and mine.min() >= 0 and mine.max() < 365
        assert all(np.all((mine[i, b * L + 1:(b + 1) * L] == (mine[i, b * L:(b + 1) * L - 1] + 1) % 365)) for i in (0, 4999) for b in range(n_blocks))   # consecutive days mod 365
    other = W.circular_block_resamples(365, 7, np.random.default_rng(20261224), 5000)
    assert not np.array_equal(other, W.circular_block_resamples(365, 7, np.random.default_rng(20261223), 5000))


def test_gain_direction_fixed_by_name_and_summary_quantiles():
    assert W.gain_pct(0.9, 1.0) == pytest.approx(10.0) and W.gain_pct(1.1, 1.0) == pytest.approx(-10.0) and W.gain_pct(1.0, 1.0) == 0.0
    with pytest.raises(ValueError):
        W.gain_pct(1.0, 0.0)
    s = W.summarize([0.0, 1.0, 2.0, 3.0], 25.0, 75.0)
    assert s == {"mean": 1.5, "lo": 0.75, "hi": 2.25, "frac_le_0": 0.25, "n": 4}


def test_align_records_refuses_duplicates_years_denominators_and_shapes():
    per, fin = _mini_calendar(); ids, sse, days = W.align_records(per, ARMS, len(per), DEN)
    assert ids == sorted(ids) and ids[0] == "20210101T00Z" and len(set(days.tolist())) == 8 and all(np.bincount(days) == 4) and sse["nc"].shape == (32, 82)
    dup = [dict(r) for r in per]; dup.append(dict(per[0]))
    with pytest.raises(ValueError, match="duplicate"):
        W.align_records(dup, ARMS, 33, DEN)
    with pytest.raises(ValueError, match="expected"):
        W.align_records(per, ARMS, 31, DEN)
    y22 = [dict(r) for r in per]; y22[5]["sample_id"] = "20220102T06Z"
    with pytest.raises(ValueError, match="outside 2021"):
        W.align_records(y22, ARMS, 32, DEN)
    den = [dict(r) for r in per]; den[3]["den"] = DEN * 1.5
    with pytest.raises(ValueError, match="denominator"):
        W.align_records(den, ARMS, 32, DEN)
    short = json.loads(json.dumps(per)); short[2]["sse"]["nc"] = short[2]["sse"]["nc"][:-1]
    with pytest.raises(ValueError, match="SSE must be finite"):
        W.align_records(short, ARMS, 32, DEN)
    nan = json.loads(json.dumps(per)); nan[1]["sse"]["REAL_ema"][3] = float("nan")
    with pytest.raises(ValueError, match="SSE must be finite"):
        W.align_records(nan, ARMS, 32, DEN)
    neg = json.loads(json.dumps(per)); neg[4]["sse"]["META_ema"][4] = -1.0
    with pytest.raises(ValueError, match="SSE must be finite"):
        W.align_records(neg, ARMS, 32, DEN)
    with pytest.raises(KeyError):
        W.align_records(per, (*ARMS, "missing"), 32, DEN)


def test_headline_two_paths_agree_and_ws10_status():
    """Six metrics from the summary (path a) and from the pooled per-cycle SSE (path b) agree; WV850 = sqrt(RMSE_u²+RMSE_v²) only through the common
    denominator; a tampered summary value is refused; WS10 is NOT_COMPUTABLE without a saved speed SSE, COMPUTED when both speed-SSE keys are present
    and equal to the analytic value, and an inconsistent single-sided speed SSE is refused."""
    per, fin = _mini_calendar(seed=3)
    H = W.headline_from_records(fin, per, ARMS, 32, DEN); T = H["table"]
    assert all(T[m]["status"] == "COMPUTED" and T[m]["max_rel_diff_paths"] < 1e-12 for m in ("Z500", "T850", "T2M", "MSLP", "Q700", "WV850")) and T["WS10"]["status"] == W.WS10_MISSING and T["WS10"]["rmse"] is None
    den = 32 * DEN; ids = H["ids"]; sse = H["sse"]
    for k in ARMS:
        assert T["T2M"]["rmse"][k] == pytest.approx(math.sqrt(sum(r["sse"][k][2] for r in per) / den))
        assert T["WV850"]["rmse"][k] == pytest.approx(math.sqrt((sse[k][:, 27].sum() + sse[k][:, 40].sum()) / den)) and T["WV850"]["rmse"][k] >= T["WV850"]["path_a"][k] * (1 - 1e-12)
    bad = json.loads(json.dumps(fin)); bad["physical_rmse_by_channel"]["REAL_ema"]["t_850"] *= 1.000001
    with pytest.raises(ValueError, match="disagree"):
        W.headline_from_records(bad, per, ARMS, 32, DEN)
    # WS10 computed from a saved per-point speed SSE: constant speed error e on every cell of every cycle → RMSE = e (analytic), and NOT the component surrogate
    e = {k: 3.0 + 0.5 * i for i, k in enumerate(ARMS)}                                                          # far from the component surrogate (~0.8–1 m/s here)
    per_ws = json.loads(json.dumps(per))
    for r in per_ws:
        r["sse_extra"] = {"ws10": {k: (e[k] ** 2) * DEN for k in ARMS}}
    fin_ws = json.loads(json.dumps(fin)); fin_ws["physical_rmse_extra"] = {"ws10": {k: e[k] for k in ARMS}}
    T2 = W.headline_from_records(fin_ws, per_ws, ARMS, 32, DEN)["table"]
    assert T2["WS10"]["status"] == "COMPUTED" and all(T2["WS10"]["rmse"][k] == pytest.approx(e[k], rel=1e-12) for k in ARMS)
    assert all(abs(math.sqrt(fin["physical_rmse_by_channel"][k]["10u"] ** 2 + fin["physical_rmse_by_channel"][k]["10v"] ** 2) - T2["WS10"]["rmse"][k]) > 1.0 for k in ARMS)   # the component surrogate is NOT WS10
    fin_only = json.loads(json.dumps(fin)); fin_only["physical_rmse_extra"] = {"ws10": {k: e[k] for k in ARMS}}
    assert W.headline_rmse(fin_only, sse, den, ARMS)["WS10"]["status"] == "SUMMARY_ONLY_NEEDS_PER_CYCLE_SPEED_SSE"
    with pytest.raises(ValueError, match="both be present"):
        W.headline_from_records(fin_only, per, ARMS, 32, DEN)
    with pytest.raises(ValueError, match="both be present"):
        W.headline_from_records(fin, per_ws, ARMS, 32, DEN)
    fin_t = json.loads(json.dumps(fin_ws)); fin_t["physical_rmse_extra"]["ws10"]["nc"] *= 1.001
    with pytest.raises(ValueError, match="WS10/nc"):
        W.headline_from_records(fin_t, per_ws, ARMS, 32, DEN)


def test_gain_series_share_the_blocks_and_match_direct_and_j_paths():
    """metric_gain_series: both arms pooled over the SAME selected cycles with the SAME denominator; equals a direct recomputation; the full-sample
    resample reproduces the point gain.  j_gain_series reproduces the decide() formula written out independently."""
    per, fin = _mini_calendar(seed=5, n_days=8); H = W.headline_from_records(fin, per, ARMS, 32, DEN); sse, days = H["sse"], H["days"]
    res = W.circular_block_resamples(8, 3, np.random.default_rng(0), 50); idxs = W.index_sets(days, 8, res)
    assert len(idxs) == 50 and all(len(i) == 3 * 3 * 4 for i in idxs) and set(np.concatenate(idxs).tolist()) <= set(range(32))   # ceil(8/3)=3 blocks × 3 days × 4 cycles
    s = W.metric_gain_series(sse["REAL_ema"], sse["META_ema"], idxs, DEN, ("t_850",)); direct = []
    for idx in idxs:
        rn = math.sqrt(sse["REAL_ema"][idx][:, 53].sum() / (len(idx) * DEN)); rr = math.sqrt(sse["META_ema"][idx][:, 53].sum() / (len(idx) * DEN)); direct.append(100.0 * (rr - rn) / rr)
    assert np.allclose(s, direct, rtol=1e-14, atol=0)
    full = W.index_sets(days, 8, np.arange(8)[None, :]); point = W.gain_pct(H["table"]["T850"]["rmse"]["REAL_ema"], H["table"]["T850"]["rmse"]["META_ema"])
    assert W.metric_gain_series(sse["REAL_ema"], sse["META_ema"], full, DEN, ("t_850",))[0] == pytest.approx(point, rel=1e-14)
    w, sd = np.ones(82), np.ones(82); j = W.j_gain_series(sse["REAL_ema"], sse["META_ema"], idxs, DEN, w, sd); ref = []
    for idx in idxs:
        d_ = len(idx) * DEN; jn = MT.score_from_sse(sse["REAL_ema"][idx].sum(0), d_, w, sd); jr = MT.score_from_sse(sse["META_ema"][idx].sum(0), d_, w, sd); ref.append(100.0 * (jr - jn) / jr)
    assert np.allclose(j, ref, rtol=1e-14, atol=0) and np.all(np.diff(s) != 0)                                               # the series is not a constant (the blocks carry information)


def test_headline_gains_bind_each_comparison_to_its_own_arms():
    """headline_gains: with the identity resample (every day once) every interval collapses to that comparison's OWN point gain — including the
    Bonferroni sensitivity of REAL vs META and REAL vs NC (counter-example: an assembly that reused the last decide() pair's arms gave both the
    REAL vs NC interval).  With random blocks the Bonferroni interval of a comparison is the 1.25 / 98.75 % summary of ITS series and the two
    primary comparisons differ."""
    per, fin = _mini_calendar(seed=7); H = W.headline_from_records(fin, per, ARMS, 32, DEN); sse, table, days = H["sse"], H["table"], H["days"]
    pairs = {"REAL_vs_META": ("REAL_ema", "META_ema"), "REAL_vs_NC": ("REAL_ema", "nc"), "META_vs_NC": ("META_ema", "nc"), "REAL_vs_BG": ("REAL_ema", "bg")}
    ident = W.index_sets(days, 8, np.arange(8)[None, :])
    G, rows = W.headline_gains(table, sse, {7: ident, 3: ident, 14: ident}, pairs, DEN)
    for m, g in G.items():
        for p in pairs:
            assert g["point_pct"][p] == pytest.approx(g["block_7d"][p]["lo"]) and g["point_pct"][p] == pytest.approx(g["block_3d"][p]["hi"]) and g["point_pct"][p] == pytest.approx(g["block_14d"][p]["mean"])
        for p in ("REAL_vs_META", "REAL_vs_NC"):
            assert g["bonferroni"]["pairs"][p]["lo"] == pytest.approx(g["point_pct"][p]) and g["bonferroni"]["pairs"][p]["hi"] == pytest.approx(g["point_pct"][p])
        assert g["point_pct"]["REAL_vs_META"] != pytest.approx(g["point_pct"]["REAL_vs_NC"]) and g["point_pct"]["META_vs_NC"] == pytest.approx(100 * (1 - (1 - g["point_pct"]["REAL_vs_NC"] / 100) / (1 - g["point_pct"]["REAL_vs_META"] / 100)), rel=1e-12)   # gains compose multiplicatively
    row = {(r["metric"], r["comparison"]): r for r in rows}
    assert row[("T2M", "REAL_vs_META")]["ci_bonferroni_lo"] == pytest.approx(row[("T2M", "REAL_vs_META")]["gain_pct"]) and "ci_bonferroni_lo" not in row[("T2M", "META_vs_NC")]
    rnd = {7: W.index_sets(days, 8, W.circular_block_resamples(8, 3, np.random.default_rng(3), 200))}
    G2, rows2 = W.headline_gains(table, sse, rnd, pairs, DEN)
    s_meta = W.metric_gain_series(sse["REAL_ema"], sse["META_ema"], rnd[7], DEN, ("t_850",)); s_nc = W.metric_gain_series(sse["REAL_ema"], sse["nc"], rnd[7], DEN, ("t_850",))
    b = G2["T850"]["bonferroni"]["pairs"]
    assert b["REAL_vs_META"]["lo"] == pytest.approx(W.summarize(s_meta, 1.25, 98.75)["lo"]) and b["REAL_vs_NC"]["lo"] == pytest.approx(W.summarize(s_nc, 1.25, 98.75)["lo"])
    assert abs(b["REAL_vs_META"]["lo"] - b["REAL_vs_NC"]["lo"]) > 1e-3 and b["REAL_vs_META"]["lo"] < G2["T850"]["block_7d"]["REAL_vs_META"]["lo"]    # a wider interval, on its own comparison
    r2 = {(r["metric"], r["comparison"]): r for r in rows2}
    assert r2[("T850", "REAL_vs_META")]["ci_bonferroni_hi"] == pytest.approx(b["REAL_vs_META"]["hi"]) and r2[("T850", "META_vs_NC")].get("ci_bonferroni_hi") is None
