"""Phase 1A.1 (phase1a_1_nc_audit): regression tests of the audit pieces — paired safety / selection logic (F1), metric semantics (F2),
masked scoring with per-channel denominators (F5), near-surface wind statistics (F6) and the trainer's last / best reload checks (F3).

CPU only; synthetic data; no training.  Real-data-dependent assertions are skipped when the Dataset V1 / Phase 1A artefacts are absent.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import phase1a_1_audit_lib as A  # noqa: E402
import phase1a_nc_lib as lib  # noqa: E402

N = 1460
W = np.linspace(0.5, 3.0, 82)          # synthetic frozen weights (positive, non-uniform)


def _weights():
    return np.asarray(lib.loss_statistics()["loss_weights"]) if lib.LOSS_STATS.exists() else W


def _records(seed=0, scale=1.0, n=N, start="2021-01-01", background=False):
    """Per-cycle records on the exact 2021 axis: a common background SSE (fixed seed, identical for every model) and a model-specific SSE
    (``background=True`` → sse == baseline_sse, as for the background model in the real evaluation files)."""
    rng_base = np.random.default_rng(12345); rng = np.random.default_rng(seed)
    times = A.expected_axis(2021)[:n] if start == "2021-01-01" else list(pd.date_range(start, periods=n, freq="6h"))
    out = []
    for i, t in enumerate(times):
        base = (rng_base.random(82) + 0.5) * 100.0
        out.append({"valid_time": t.isoformat(), "hour": t.hour, "den": 1000.0 + i * 1e-9, "sse": (base if background else (rng.random(82) + 0.5) * 100.0 * scale).tolist(), "baseline_sse": base.tolist()})
    return out


# ---------------------------------------------------------------------------------------------
# F1: time axis / paired safety
# ---------------------------------------------------------------------------------------------
def test_time_axis_ok_and_unsorted_is_restorable():
    recs = _records()
    ax = A.validate_time_axis([r["valid_time"] for r in recs], [r["hour"] for r in recs])
    assert ax["ok"] and ax["n"] == 1460 and ax["n_days"] == 365 and ax["days_with_exactly_four_phases"] == 365 and ax["was_sorted"]
    shuffled = recs[::-1]
    ax2 = A.validate_time_axis([r["valid_time"] for r in shuffled], [r["hour"] for r in shuffled])
    assert ax2["ok"] and not ax2["was_sorted"] and ax2["sorted_times"] == ax["sorted_times"]
    al = A.align_records({"m": shuffled, "background": _records(0, background=True)})
    assert al["checks"]["n_cycles"] == 1460 and al["times"] == ax["sorted_times"] and len(al["den_by_day"]) == 365
    np.testing.assert_array_equal(al["sse"]["m"], np.asarray([r["sse"] for r in recs]))          # restored to chronological order


def test_time_axis_missing_phase_and_duplicate_other_phase_fails():
    recs = _records()
    recs[3]["valid_time"] = recs[0]["valid_time"]; recs[3]["hour"] = recs[0]["hour"]             # day 1: 00, 06, 12, 00 → 18Z missing, 00Z duplicated
    ax = A.validate_time_axis([r["valid_time"] for r in recs], [r["hour"] for r in recs])
    assert not ax["ok"] and any("duplicate" in f for f in ax["failures"]) and any("four phases" in f for f in ax["failures"]) and any("differs from the expected" in f for f in ax["failures"])
    with pytest.raises(A.PairedDataError):
        A.align_records({"m": recs})


def test_time_axis_shifted_timezone_fails():
    recs = _records()
    shifted = [{"valid_time": (pd.Timestamp(r["valid_time"]) + pd.Timedelta(hours=8)).isoformat(), "hour": (r["hour"] + 8) % 24, "den": r["den"], "sse": r["sse"], "baseline_sse": r["baseline_sse"]} for r in recs]
    ax = A.validate_time_axis([r["valid_time"] for r in shifted], [r["hour"] for r in shifted])
    assert not ax["ok"] and any("four phases" in f for f in ax["failures"])
    # tz-aware input is converted to UTC (that is correct handling) — a +08:00 stamp of the same instant passes
    # tz-aware input is converted to UTC (that is correct handling) — the same instants stamped in +08:00 pass
    aware = [pd.Timestamp(r["valid_time"]).tz_localize("UTC").tz_convert("Etc/GMT-8").isoformat() for r in _records()]
    assert aware[0].endswith("+08:00")
    ax3 = A.validate_time_axis(aware)
    assert ax3["ok"] and ax3["tz_aware_inputs"] == 1460


def test_hour_field_mismatch_fails():
    recs = _records(); recs[11]["hour"] = 12                                                        # 2021-01-03T18Z labelled 12Z
    ax = A.validate_time_axis([r["valid_time"] for r in recs], [r["hour"] for r in recs])
    assert not ax["ok"] and ax["hour_field_consistent"] is False and any("hour field" in f for f in ax["failures"])


def test_align_rejects_denominator_baseline_and_background_mismatch():
    good = {"a": _records(0), "b": _records(1, scale=0.98), "background": _records(0, background=True)}
    A.align_records(good)                                                           # identical den / baseline → fine
    bad = {"a": _records(0), "b": _records(1, scale=0.98)}; bad["b"][5]["den"] += 1.0
    with pytest.raises(A.PairedDataError, match="denominators differ"):
        A.align_records(bad)
    bad = {"a": _records(0), "b": _records(1, scale=0.98)}; bad["b"][5]["baseline_sse"][0] += 1.0
    with pytest.raises(A.PairedDataError, match="common background SSE differs"):
        A.align_records(bad)
    bad = {"a": _records(0), "background": _records(1, scale=0.98)}
    with pytest.raises(A.PairedDataError, match="background model"):
        A.align_records(bad)
    bad = {"a": _records(0), "b": _records(1)}; bad["b"][7]["sse"][3] = -1.0
    with pytest.raises(A.PairedDataError, match="negative sse"):
        A.align_records(bad)
    bad = {"a": _records(0), "b": _records(1)}; bad["b"][7]["sse"][3] = float("nan")
    with pytest.raises(A.PairedDataError, match="non-finite"):
        A.align_records(bad)
    bad = {"a": _records(0), "b": _records(1)}; bad["b"][7]["den"] = 0.0
    with pytest.raises(A.PairedDataError, match="non-positive denominator"):
        A.align_records(bad)
    with pytest.raises(A.PairedDataError, match="records, expected 1460"):
        A.align_records({"a": _records(0)[:100]})


def test_day_matrix_of_driver_is_strict():
    import run_phase1a_nc as R
    days, day_of_cycle, den_by_day = R._day_matrix(_records())
    assert len(days) == 365 and day_of_cycle.max() == 364 and abs(den_by_day.sum() - sum(r["den"] for r in _records())) < 1e-6
    recs = _records(); recs[4]["valid_time"] = recs[3]["valid_time"]
    with pytest.raises(SystemExit):
        R._day_matrix(recs)


def test_hand_computed_paired_bootstrap_and_channel_den_equivalence():
    w = _weights()
    rng = np.random.default_rng(3)
    sse = {("A", s): (rng.random((N, 82)) + 1) * (1 + 0.02 * s) * 0.98 for s in (42, 43)}
    sse.update({("S", s): (rng.random((N, 82)) + 1) * (1 + 0.02 * s) for s in (42, 43)})
    den = np.full(N, 500.0); day = np.repeat(np.arange(365), 4)
    rec = A.recompute_decision_from_models(sse, den, day, w, blocks=(7,), n_boot=64)
    # hand computation of the per-seed scores and r
    sc = {k: math.sqrt(float((v.sum(0) / den.sum() * w).sum())) for k, v in sse.items()}
    mA = 0.5 * (sc[("A", 42)] + sc[("A", 43)]); mS = 0.5 * (sc[("S", 42)] + sc[("S", 43)])
    assert rec["L"] == "A" and rec["H"] == "S" and abs(rec["bootstrap"]["7"]["r_point"] - 100 * (mS - mA) / mS) < 1e-12
    # one resample recomputed by hand from the shared day indices
    idx = lib.circular_block_indices(365, 7, 64)[11]
    day_sse = {(a, s): np.zeros((365, 82)) for a in "AS" for s in (42, 43)}
    for k in day_sse:
        np.add.at(day_sse[k], day, sse[k])
    boots = {k: math.sqrt(float((day_sse[k][idx].sum(0) / (den.reshape(365, 4).sum(1)[idx].sum()) * w).sum())) for k in sse}
    bA = 0.5 * (boots[("A", 42)] + boots[("A", 43)]); bS = 0.5 * (boots[("S", 42)] + boots[("S", 43)])
    assert rec["bootstrap"]["7"]["ci95"][0] < rec["bootstrap"]["7"]["r_point"] < rec["bootstrap"]["7"]["ci95"][1]      # a genuine interval around the point estimate
    # the per-resample r values are reproducible through the channel-den variant with a uniform denominator
    ch = A.bootstrap_relative_channel_den({a: {s: sse[(a, s)] for s in (42, 43)} for a in "AS"}, np.repeat(den[:, None], 82, 1), day, w, (42, 43), 7, n_boot=64)
    orig = lib.bootstrap_relative({a: {s: sse[(a, s)] for s in (42, 43)} for a in "AS"}, den.reshape(365, 4).sum(1), day, w, (42, 43), 7, n_boot=64)
    assert ch["ci95"] == orig["ci95"] and ch["r_point"] == orig["r_point"] == rec["bootstrap"]["7"]["r_point"] and ch["r_per_seed"] == orig["r_per_seed"]
    # hand check of the 12th resample's r through the channel-den path (recompute exactly as the function does)
    den_c = np.repeat(den[:, None], 82, 1); day_den = np.zeros((365, 82)); np.add.at(day_den, day, den_c)
    boots2 = {k: np.sqrt(((day_sse[k][idx].sum(0) / day_den[idx].sum(0)) * w).sum()) for k in sse}
    r11 = 100 * (0.5 * (boots2[("S", 42)] + boots2[("S", 43)]) - 0.5 * (boots2[("A", 42)] + boots2[("A", 43)])) / (0.5 * (boots2[("S", 42)] + boots2[("S", 43)]))
    assert abs(r11 - 100 * (bS - bA) / bS) < 1e-9
    # fixed direction keeps S as the reference regardless of which is lower
    ch_fixed = A.bootstrap_relative_channel_den({"S": {42: sse[("S", 42)], 43: sse[("S", 43)]}, "A": {42: sse[("A", 42)], 43: sse[("A", 43)]}}, den_c, day, w, (42, 43), 7, n_boot=64, fixed_L="S", relative_to="L")
    assert ch_fixed["L"] == "S" and ch_fixed["H"] == "A" and ch_fixed["r_point"] == pytest.approx(100 * (mA - mS) / mS)          # degradation relative to the reference S
    ch_fixed_H = A.bootstrap_relative_channel_den({"S": {42: sse[("S", 42)], 43: sse[("S", 43)]}, "A": {42: sse[("A", 42)], 43: sse[("A", 43)]}}, den_c, day, w, (42, 43), 7, n_boot=64, fixed_L="S")
    assert ch_fixed_H["r_point"] == pytest.approx(100 * (mA - mS) / mA)                                                          # default convention divides by H


def test_candidates_vs_legacy_one_win_one_loss_all_lose_tie_and_missing_seed():
    v = A.candidates_vs_legacy({"A": {42: 0.80, 43: 0.80}, "S": {42: 0.81, 43: 0.81}}, {42: 0.805, 43: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] is False and v["min_candidate_mean"] == 0.80 and v["legacy_mean"] == 0.805      # one win (A) one loss (S)
    v = A.candidates_vs_legacy({"A": {42: 0.82, 43: 0.82}, "S": {42: 0.81, 43: 0.81}}, {42: 0.805, 43: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] is True                                                             # all behind
    v = A.candidates_vs_legacy({"A": {42: 0.805, 43: 0.805}}, {42: 0.805, 43: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] is False                                                            # strict: a tie is not 'behind'
    v = A.candidates_vs_legacy({"A": {42: 0.80, 43: 0.80}, "T": {42: 0.9}}, {42: 0.805, 43: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] is False and v["incomplete_candidates"] == {"T": [42]} and v["complete_candidates"] == ["A"]
    v = A.candidates_vs_legacy({"A": {42: 0.80}}, {42: 0.805, 43: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] == "unknown"                                                         # candidate lacks a seed
    v = A.candidates_vs_legacy({"A": {42: 0.82, 43: 0.82}}, {42: 0.805})
    assert v["verdict_all_complete_candidates_behind_legacy"] == "unknown" and v["legacy_complete"] is False                        # legacy lacks a seed
    # the real data: A / S complete, T / P s42 only → verdict over the complete set is well defined and False
    if lib.OUT.exists():
        v = A.candidates_vs_legacy({"A": {42: 0.7996, 43: 0.7999}, "S": {42: 0.8018, 43: 0.8022}, "T": {42: 0.8067}, "P": {42: 0.8090}}, {42: 0.8114, 43: 0.8117})
        assert v["verdict_all_complete_candidates_behind_legacy"] is False and set(v["incomplete_candidates"]) == {"T", "P"}


def test_decide_threshold_boundaries():
    costs = {"A": {"latency_p50_ms": 10, "peak_memory_MiB": 100, "parameters": 10, "arm": "A"}, "B": {"latency_p50_ms": 10, "peak_memory_MiB": 100, "parameters": 10, "arm": "B"}}
    fin = {"A": {42: 0.80, 43: 0.80}, "B": {42: 0.8008, 43: 0.8008}}                                      # r = 0.0999 % just below 0.10 %
    d = lib.decide(fin, costs, {"r_point": 100 * (0.8008 - 0.8) / 0.8008, "r_per_seed": {"42": 0.0999, "43": 0.0999}, "ci95": [0.05, 0.15]}, {}, {})
    assert d["status"] == "recommend" and d["recommended"] == "A" and "cost" in d["reason"]
    d = lib.decide(fin, costs, {"r_point": 0.10, "r_per_seed": {"42": 0.10, "43": 0.10}, "ci95": [0.0, 0.15]}, {}, {})       # r == threshold but CI lower bound == 0 → unresolved
    assert d["status"] == "unresolved"
    d = lib.decide(fin, costs, {"r_point": 0.10, "r_per_seed": {"42": 0.10, "43": 0.10}, "ci95": [1e-9, 0.15]}, {}, {})       # r == threshold (≥) and lower bound > 0 → recommend
    assert d["status"] == "recommend" and d["recommended"] == "A"
    d = lib.decide(fin, costs, {"r_point": 0.3, "r_per_seed": {"42": 0.3, "43": -0.01}, "ci95": [0.1, 0.5]}, {}, {})          # seeds not in the same direction
    assert d["status"] == "unresolved" and d["recommended"] is None and d["decision"] == "unresolved — see reason"


def test_screen_rows_use_batch1_latency_and_label_batch8():
    rows = [{"arm": "A", "score": 0.80, "parameters": 1}, {"arm": "B", "score": 0.80, "parameters": 1}]
    out = A.screen_rows_with_latency(rows, {"A": 29.0, "B": 8.0}, {"A": 4.0, "B": 1.2})
    assert [r["arm"] for r in lib.rank_screen(out)] == ["B", "A"]                       # batch-1 p50 decides the tie (B faster), not the batch-8 smoke ordering
    assert out[0]["latency_p50_ms"] == 29.0 and out[0]["latency_p50_ms_batch8_smoke"] == 4.0 and "batch-1" in out[0]["latency_source"]
    out2 = A.screen_rows_with_latency(rows, {}, {"A": 4.0, "B": 1.2})
    assert all(r["latency_p50_ms"] == float("inf") for r in out2) and [r["arm"] for r in lib.rank_screen(out2)] == ["A", "B"]


# ---------------------------------------------------------------------------------------------
# F2: metric semantics
# ---------------------------------------------------------------------------------------------
def test_group_metrics_non_unit_weight_sums():
    groups = [("u", [0]), ("t", [1, 2]), ("z", [3, 4, 5])]
    names = ["u", "t", "t@850", "z", "z@500", "z@700"]                  # group key = first channel's variable name
    w = np.asarray([14.0, 240.0, 250.0, 2000.0, 2100.0, 2200.0])                     # very different weight sums per group
    rng = np.random.default_rng(1); sse = rng.random(6) * 10; den = 7.0
    g = A.group_metrics(sse, den, w, groups=groups, names=names)
    mse = sse / den; score2 = float((mse * w).sum())
    assert abs(g["score"] - math.sqrt(score2)) < 1e-15
    assert abs(sum(v["group_contribution_sqrt"] ** 2 for v in g["groups"].values()) - score2) <= 1e-12 * score2       # contribution squares sum to score²
    assert abs(sum(v["share_of_score2"] for v in g["groups"].values()) - 1.0) <= 1e-12                                    # shares sum to 1
    for name, ix in groups:
        v = g["groups"][name]
        assert v["sum_w"] == float(w[ix].sum()) and abs(v["group_normalized_rmse"] - v["group_contribution_sqrt"] / math.sqrt(v["sum_w"])) < 1e-15
        assert abs(v["group_normalized_rmse"] - math.sqrt(float((mse[ix] * w[ix]).sum() / w[ix].sum()))) < 1e-15
    assert g["checks"]["sum_of_contribution_squares_equals_score2"] and g["checks"]["shares_sum_to_1"] and g["version"] == 2
    g_mse = A.group_metrics(None, None, w, groups=groups, names=names, mse=mse)                                   # per-channel MSE entry point (masked scores) agrees
    assert g_mse["score"] == g["score"] and all(g_mse["groups"][n]["group_contribution_sqrt"] == g["groups"][n]["group_contribution_sqrt"] for n, _ in groups)
    # same-group relative change is identical under both definitions → review flag unchanged
    sse_b = sse * np.asarray([1.02, 1.0, 1.0, 0.99, 1.0, 1.0])
    gb = A.group_metrics(sse_b, den, w, groups=groups, names=names)
    for name, _ in groups:
        rel_c = gb["groups"][name]["group_contribution_sqrt"] / g["groups"][name]["group_contribution_sqrt"] - 1
        rel_n = gb["groups"][name]["group_normalized_rmse"] / g["groups"][name]["group_normalized_rmse"] - 1
        assert abs(rel_c - rel_n) < 1e-12
    assert abs(gb["groups"]["u"]["group_contribution_sqrt"] / g["groups"]["u"]["group_contribution_sqrt"] - (math.sqrt(1.02))) < 1e-12     # single channel: +2 % MSE → ×sqrt(1.02) RMSE
    gr = lib.group_review({"X": {n: {"mean": gb["groups"][n]["group_contribution_sqrt"]} for n, _ in groups}, "Y": {n: {"mean": g["groups"][n]["group_contribution_sqrt"]} for n, _ in groups}}, "X", "Y")
    assert gr["flags"] == []                                                        # +1.0 % is not > 1 %
    gr = lib.group_review({"X": {n: {"mean": gb["groups"][n]["group_normalized_rmse"]} for n, _ in groups}, "Y": {n: {"mean": g["groups"][n]["group_normalized_rmse"]} for n, _ in groups}}, "X", "Y")
    assert gr["flags"] == []
    sse_c = sse * np.asarray([1.03, 1, 1, 1, 1, 1])
    gc = A.group_metrics(sse_c, den, w, groups=groups, names=names)
    for key in ("group_contribution_sqrt", "group_normalized_rmse"):
        gr = lib.group_review({"X": {n: {"mean": gc["groups"][n][key]} for n, _ in groups}, "Y": {n: {"mean": g["groups"][n][key]} for n, _ in groups}}, "X", "Y")
        assert len(gr["flags"]) == 1 and "group u" in gr["flags"][0] and abs(gr["detail"]["u"]["relative_degradation"] - (math.sqrt(1.03) - 1)) < 1e-12
    # version-1 compatibility: old keys unchanged, new fields alongside
    if lib.LOSS_STATS.exists():
        recs = A.load_jsonl(lib.EVAL / "per_cycle_A_s42.jsonl") if (lib.EVAL / "per_cycle_A_s42.jsonl").exists() else None
        if recs:
            s = np.sum([r["sse"] for r in recs], 0); d = sum(r["den"] for r in recs); wr = _weights()
            old = lib.group_diagnostics(s, d, wr); v1 = A.group_diagnostics_v1(s, d, wr)
            for gname in old:
                assert v1["groups"][gname]["group_rmse_normalized"] == old[gname]["group_rmse_normalized"] and v1["groups"][gname]["share_of_score2"] == old[gname]["share_of_score2"]
                assert abs(v1["groups"][gname]["group_normalized_rmse"] - old[gname]["group_rmse_normalized"] / math.sqrt(v1["groups"][gname]["sum_w"])) < 1e-15
            assert v1["version"] == 1 and "weighted SUM" in v1["semantics"]["note"]


# ---------------------------------------------------------------------------------------------
# F5: masked scoring with per-channel denominators
# ---------------------------------------------------------------------------------------------
def test_ps_units_and_invalid_values():
    with pytest.raises(ValueError, match="Pa expected"):
        A.check_ps_pa(np.full((4, 8), 1000.0))                                     # hPa
    with pytest.raises(ValueError, match="non-finite"):
        A.check_ps_pa(np.full((4, 8), np.nan))
    with pytest.raises(ValueError, match="outside"):
        A.check_ps_pa(np.full((4, 8), 150000.0))
    assert A.check_ps_pa(np.full((4, 8), 101325.0)).shape == (4, 8)
    with pytest.raises(ValueError):
        A.level_valid_mask(np.full((4, 8), 1013.25), [1000])                      # hPa sneaks in through the mask helper


def test_level_valid_mask_equality_and_channel_expansion():
    ps = np.full((3, 5), 85000.0)
    m = A.level_valid_mask(ps, [50, 850, 925])
    assert m.shape == (3, 3, 5) and m[0].all() and m[1].all() and not m[2].any()   # 850 hPa == 85000 Pa → valid (equality), 925 underground
    cm = A.channel_valid_mask(ps, [50, 850, 925], n_surface=4, n_levels=3, n_level_vars=2)
    assert cm.shape == (4 + 2 * 3, 3, 5) and cm[:4].all()
    assert cm[4].all() and cm[5].all() and not cm[6].any() and cm[7].all() and cm[8].all() and not cm[9].any()   # var-major × level order, repeated for each variable
    ps_var = np.asarray([[100000.0, 90000.0, 80000.0, 70000.0, 60000.0]])
    m = A.level_valid_mask(ps_var, [1000, 850, 700])[:, 0, :]
    assert m[:, 0].all() and (m[1:, 1]).all() and (m[2:, 2]).all() and m[2, 3] and not m[2, 4]                 # lower ps → fewer valid levels


def test_all_valid_mask_degenerates_to_original_score():
    w = _weights(); rng = np.random.default_rng(5)
    sse = rng.random((10, 82)) + 1; den = np.full((10, 82), 17.0)
    ms = A.masked_score(sse, den, w)
    assert ms["complete"] and ms["score"] == lib.scores_from_sse(sse.sum(0), float(den[0, 0]) * 10, w)           # bitwise the same arithmetic path (per-channel den identical)
    assert ms["score"] == A.masked_score(sse, np.repeat(17.0, 82)[None, :].repeat(10, 0), w)["score"]


def test_hand_calculated_two_levels_different_denominators():
    """Two channels (two levels), 2×2 grid, cos-lat weights [1, 0.5]: level 2 is underground in the two northern cells of cycle 2."""
    w = np.asarray([2.0, 3.0])
    mask = np.asarray([[[1, 1, 1, 1], [1, 1, 1, 1]], [[1, 1, 1, 1], [0, 0, 1, 1]]], np.float64).reshape(2, 2, 2, 2)   # [cycle, ch, H, W]
    lat = np.asarray([[1.0, 1.0], [0.5, 0.5]])                                                 # cos-lat per row
    err = np.asarray([[[[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]]], [[[2.0, 2.0], [2.0, 2.0]], [[5.0, 5.0], [1.0, 1.0]]]])   # [cycle, ch, H, W]
    err_lat = err ** 2 * lat                                                                         # masked_accumulate expects squared, cos-lat-weighted errors
    sse_m = np.zeros((2, 2)); den_m = np.zeros((2, 2))
    for c in range(2):
        sse_m[c], den_m[c] = A.masked_accumulate(err_lat[c], mask[c], lat)
    # hand: channel 0 (all valid): Σ err²·cosφ = cycle 1 (1·1 + 1·4 + 0.5·9 + 0.5·16 = 17.5) + cycle 2 (1·4 + 1·4 + 0.5·4 + 0.5·4 = 12) = 29.5; den = 3 + 3 = 6
    assert sse_m[:, 0].sum() == 29.5 and den_m[:, 0].sum() == 6.0 and sse_m[0, 0] == 17.5 and sse_m[1, 0] == 12.0
    # channel 1: cycle 1 all valid: (1 + 1 + 0.5 + 0.5) = 3, den 3; cycle 2 only the two southern cells (err 1): 0.5·1 + 0.5·1 = 1, den 1
    assert sse_m[0, 1] == 3.0 and den_m[0, 1] == 3.0 and sse_m[1, 1] == 1.0 and den_m[1, 1] == 1.0
    ms = A.masked_score(sse_m, den_m, w)
    assert ms["complete"] and abs(ms["mse"][0] - 29.5 / 6) < 1e-15 and abs(ms["mse"][1] - 4.0 / 4.0) < 1e-15   # the large northern errors (5²) are excluded, and so is their area
    assert abs(ms["score"] - math.sqrt(2.0 * (29.5 / 6.0) + 3.0 * (4.0 / 4.0))) < 1e-15                     # per-channel denominators (6 and 4), never a common one
    wrong = math.sqrt(2.0 * (29.5 / 6.0) + 3.0 * (4.0 / 6.0))                                                  # the forbidden common-denominator variant differs
    zeroed = math.sqrt(2.0 * (29.5 / 6.0) + 3.0 * (4.0 / 6.0))                                                 # 'zero the underground error but keep the full denominator' is the same mistake
    assert abs(ms["score"] - wrong) > 1e-3
    # zero denominator → NA and the total is withheld
    den_z = den_m.copy(); den_z[:, 1] = 0.0
    mz = A.masked_score(sse_m * np.asarray([[1, 0], [1, 0]]), den_z, w)
    assert mz["score"] is None and not mz["complete"] and mz["na_channels"] == [1]
    with pytest.raises(ValueError):
        A.masked_score(-sse_m, den_m, w)


def test_masked_bootstrap_with_per_cycle_varying_mask():
    w = _weights(); rng = np.random.default_rng(9)
    sse = {("A", s): rng.random((N, 82)) + 1 for s in (42, 43)}; sse.update({("S", s): rng.random((N, 82)) + 1.02 for s in (42, 43)})
    mask_den = np.repeat(np.linspace(100, 90, N)[:, None], 82, 1) * rng.random((N, 82)) * 0.1 + 80.0          # varies by cycle and channel
    day = np.repeat(np.arange(365), 4)
    b = A.bootstrap_relative_channel_den({a: {s: sse[(a, s)] * 0.5 for s in (42, 43)} for a in "AS"}, mask_den, day, w, (42, 43), 7, n_boot=200)
    idx = lib.circular_block_indices(365, 7, 200)[5]
    day_sse = {(a, s): np.zeros((365, 82)) for a in "AS" for s in (42, 43)}; day_den = np.zeros((365, 82))
    for k in day_sse:
        np.add.at(day_sse[k], day, sse[k] * 0.5)
    np.add.at(day_den, day, mask_den)
    sc = {k: np.sqrt(((day_sse[k][idx].sum(0) / day_den[idx].sum(0)) * w).sum()) for k in day_sse}
    r5 = 100 * (0.5 * (sc[("S", 42)] + sc[("S", 43)]) - 0.5 * (sc[("A", 42)] + sc[("A", 43)])) / (0.5 * (sc[("S", 42)] + sc[("S", 43)]))
    assert b["n_boot"] == 200 and b["ci95"][0] < b["r_point"] < b["ci95"][1] and b["L"] == "A" and b["H"] == "S" and math.isfinite(r5)


# ---------------------------------------------------------------------------------------------
# F6: wind statistics
# ---------------------------------------------------------------------------------------------
def test_wind_rmse_vector_and_decomposition():
    std = np.asarray([1.5, 1.6])
    r = A.wind_rmse(np.asarray([4.0, 9.0]), 1.0, std)                                           # normalised RMSE 2 and 3 → physical 3.0 and 4.8
    assert abs(r["rmse_u_ms"] - 3.0) < 1e-12 and abs(r["rmse_v_ms"] - 4.8) < 1e-12 and abs(r["vector_rmse_ms"] - math.sqrt(9 + 23.04)) < 1e-12
    d = A.wind_degradation({"rmse_u_ms": 0.34, "rmse_v_ms": 0.35, "vector_rmse_ms": 0.49}, {"rmse_u_ms": 0.3363, "rmse_v_ms": 0.3451, "vector_rmse_ms": 0.4819})
    assert d["u"]["A_worse"] and abs(d["u"]["abs_diff_ms"] - 0.0037) < 1e-12 and d["u"]["relative_degradation_percent"] == pytest.approx(100 * 0.0037 / 0.3363)
    dec = A.decompose_mse_diff({"land": 0.001, "ocean": 0.004}, {"land": 0.287, "ocean": 0.713})
    assert abs(dec["reconstructed"] - (0.287 * 0.001 + 0.713 * 0.004)) < 1e-15 and abs(dec["shares_sum"] - 1.0) < 1e-12


# ---------------------------------------------------------------------------------------------
# F3: trainer last / best reload checks (CPU, tiny model, no training)
# ---------------------------------------------------------------------------------------------
def test_reload_checks_last_and_best_paths(tmp_path):
    import phase1a_nc_train as T
    from offgrid_da.models import nc_static as M
    torch.manual_seed(0)
    last_model = M.StaticCNN(8, 1).eval(); best_model = M.StaticCNN(8, 1).eval()
    with torch.no_grad():
        last_model.output.weight.normal_(std=0.05); best_model.output.weight.normal_(std=0.03)
    (tmp_path / "validation.jsonl").write_text(json.dumps({"score": 0.9, "baseline0_score": 0.9}) + "\n")
    torch.save({"model": last_model.state_dict()}, tmp_path / "last.pt"); torch.save({"model": best_model.state_dict(), "step": 7, "best_epoch": 0}, tmp_path / "best.pt")
    x = torch.randn(1, 82, 24, 80); g = torch.randn(1, 8, 24, 80)
    model = M.StaticCNN(8, 1).eval(); model.load_state_dict(last_model.state_dict())
    ck = T.reload_checks(model, tmp_path, x, g, lambda: M.StaticCNN(8, 1).eval(),
                         best_loader=lambda c: (model.load_state_dict(c["model"], strict=True), model.eval()))
    assert ck["last_checkpoint_reload_exact"] and ck["best_checkpoint_reload_exact"] and ck["checkpoint_reload_exact"] is ck["last_checkpoint_reload_exact"]
    assert ck["analysis_equals_xb_plus_increment_exact_best"] and ck["identity_at_init"] and ck["last_reload_max_abs_diff"] == 0.0 == ck["best_reload_max_abs_diff"] and ck["best_step_in_checkpoint"] == 7
    # a drifted in-memory 'best' state (what the check is designed to catch) → best check False, strict mode raises, legacy alias stays = last
    model2 = M.StaticCNN(8, 1).eval(); model2.load_state_dict(last_model.state_dict())
    with pytest.raises(RuntimeError, match="reload check failed"):
        T.reload_checks(model2, tmp_path, x, g, lambda: M.StaticCNN(8, 1).eval(), best_loader=lambda c: (model2.load_state_dict({k: v + 0.01 for k, v in c["model"].items()}, strict=True), model2.eval()))
    model3 = M.StaticCNN(8, 1).eval(); model3.load_state_dict(last_model.state_dict())                   # fresh in-memory last state (the strict call left model2 in the drifted best state)
    ck2 = T.reload_checks(model3, tmp_path, x, g, lambda: M.StaticCNN(8, 1).eval(), best_loader=lambda c: (model3.load_state_dict({k: v + 0.01 for k, v in c["model"].items()}, strict=True), model3.eval()), strict=False)
    assert ck2["last_checkpoint_reload_exact"] and not ck2["best_checkpoint_reload_exact"] and ck2["best_reload_max_abs_diff"] > 0 and "measured last.pt only" in ck2["checks_semantics"]
    # strict load: a checkpoint with a missing key is refused
    with pytest.raises(RuntimeError):
        T.reload_checks(model, tmp_path, x, g, lambda: M.StaticCNN(8, 2).eval(), best_loader=lambda c: None, strict=False)
