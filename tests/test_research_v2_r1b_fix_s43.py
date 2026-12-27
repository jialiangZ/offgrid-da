"""R1b-fix S43_CONFIRMATION (plan docs/RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md): device-independent contracts of the seed-aware substage —
anchor / seed binding refusals, the WS10 per-cycle speed-modulus SSE path (never the components), the shared-block joint two-seed gain series
(mean of the per-seed gains, never a concatenation of the seeds' cycles), the two-seed alignment refusals and the full decide_core chain
(analytic two-seed fixture: J, seven headline metrics, strata/protections, stability, held-out direction, bootstrap, single-seed §5.1 and the
dual verdict branches)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import wb2 as W  # noqa: E402
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import s43 as S  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

pytestmark = pytest.mark.consistency

ARMS = S.ARMS
DEN_UNIT = MT.DEN_UNIT
HVARS = ("T2M", "U10", "V10", "MSLP")


def test_s43_plan_is_pinned_and_checks_pass():
    """The plan file at the committed path has the pinned content SHA and its commit / index commit / baseline are ancestors of HEAD."""
    assert S.plan_checks()["content_sha256"] == S.S43["plan_content_sha256"] and S.plan_checks()["ok"] is True
    assert S.S43["budget_gpu_seconds_total"] == 21600.0 and abs(S.S43["historical_gpu_seconds"] + S.S43["budget_gpu_seconds_total"] - S.S43["cumulative_cap_gpu_seconds"]) < 1e-9
    assert S.S43["budget_gpu_seconds_total"] <= 6 * 3600 and set(S.S43["verify_anchors" if False else "seeds"]) == {42, 43}


def test_seed_binding_refuses_other_seed_checkpoint_statistics_and_order():
    """Plan P1: an s42 checkpoint, s42 observation statistics or the s42 epoch order used for s43 must be refused (and vice versa)."""
    exp43 = {"obs_stats_content": "s43stats", "order_sha256": "order43"}; exp42 = {"obs_stats_content": "s42stats", "order_sha256": "order42"}
    assert S.seed_binding_refusal(43, 43, "s43stats", "order43", exp43)["ok"] is True
    assert S.seed_binding_refusal(43, 42, "s43stats", "order43", exp43)["ok"] is False                 # s42 A0 checkpoint
    assert S.seed_binding_refusal(43, 43, "s42stats", "order43", exp43)["ok"] is False                 # s42 statistics
    assert S.seed_binding_refusal(43, 43, "s43stats", "order42", exp43)["ok"] is False                 # s42 order
    assert S.seed_binding_refusal(42, 43, "s42stats", "order42", exp42)["ok"] is False
    assert S.seed_binding_refusal(43, None, "s43stats", "order43", exp43)["ok"] is False                # missing seed
    assert S.INIT_SHA[43] == "0dcc6b9dc975af36f7479e15b21e0d824b3220665c9797c20e61432a63cba01b" and S.ANCHORS[43]["a0_best"][1].startswith("5aa38cd5") and S.ANCHORS[43]["meta_best"][1].startswith("d0ee72ad")


def test_ws10_gain_uses_the_per_cycle_speed_sse_not_the_components():
    """WS10's gain series is the 1-D speed-modulus SSE path: two arms with identical U / V component SSE but different speed SSE give different WS10
    gains; the WS10 headline gain computed by headline_gains equals the direct sse1d_gain_series (the counter-example — computing it from the component
    channels — gives a different number and is not used)."""
    n = 4; den_u = 1.0
    new_s = np.array([0.9, 0.9, 0.9, 0.9]); ref_s = np.ones(n)
    idx = [np.arange(n)]
    g = W.sse1d_gain_series(new_s, ref_s, idx, den_u)
    assert g[0] == pytest.approx(100 * (1 - math.sqrt(0.9)), rel=1e-14)
    sse = {"REAL_ema": np.ones((n, 82)) * 2.0, "META_ema": np.ones((n, 82)) * 2.0, "nc": np.ones((n, 82)) * 2.0, "bg": np.ones((n, 82)) * 2.0, "META_raw": np.ones((n, 82)) * 2.0, "REAL_raw": np.ones((n, 82)) * 2.0}
    table = {"WS10": {"unit": "m/s", "channels": ["10u", "10v"], "status": "COMPUTED", "rmse": {k: 1.0 for k in ARMS}}, "T2M": {"unit": "K", "channels": ["2t"], "status": "COMPUTED", "rmse": {k: math.sqrt(2.0) for k in ARMS}}}
    table["WS10"]["rmse"]["REAL_ema"] = math.sqrt(0.9); ws = {k: np.asarray(v) for k, v in sse.items()}
    G, rows = W.headline_gains(table, sse, {7: idx}, {"REAL_vs_META": ("REAL_ema", "META_ema")}, den_u, primary=("REAL_vs_META",), extra_sse={"ws10": {"REAL_ema": new_s, "META_ema": ref_s, "nc": ref_s, "bg": ref_s, "META_raw": ref_s, "REAL_raw": ref_s}})
    assert G["WS10"]["point_pct"]["REAL_vs_META"] == pytest.approx(g[0]) and G["WS10"]["block_7d"]["REAL_vs_META"]["lo"] == pytest.approx(g[0])
    assert G["T2M"]["point_pct"]["REAL_vs_META"] == pytest.approx(0.0)                              # same component SSE → zero component gain
    assert abs(G["WS10"]["point_pct"]["REAL_vs_META"] - G["T2M"]["point_pct"]["REAL_vs_META"]) > 1.0      # the WC speed error is not in the components
    with pytest.raises(ValueError, match="speed-modulus"):
        W.headline_gains(table, sse, {7: idx}, {"REAL_vs_META": ("REAL_ema", "META_ema")}, den_u, primary=("REAL_vs_META",))


def test_joint_gain_is_the_mean_of_per_seed_gains_never_a_concatenation():
    """The joint two-seed series pools each seed's OWN SSE on the same blocks and averages the two gains; a single pooled concatenation of both
    seeds' cycles would weight the seeds by their SSE magnitude (analytic counter-example: same SSE magnitude here → equality, unequal magnitude →
    concatenation differs from the protocol's mean)."""
    rng = np.random.default_rng(0); n = 8
    sse42 = {"REAL_ema": rng.uniform(0.5, 1.5, size=(n, 82)), "META_ema": rng.uniform(0.8, 2.0, size=(n, 82))}
    sse43 = {k: v * 3.0 for k, v in sse42.items()}                                               # same relative structure, different magnitude
    sse43["REAL_ema"] = sse42["REAL_ema"] * 3.0 * 0.99; sse43["META_ema"] = sse42["META_ema"] * 3.0
    idx = [rng.integers(0, n, size=n) for _ in range(20)]
    per42 = W.metric_gain_series(sse42["REAL_ema"], sse42["META_ema"], idx, DEN_UNIT, ("2t",)); per43 = W.metric_gain_series(sse43["REAL_ema"], sse43["META_ema"], idx, DEN_UNIT, ("2t",))
    ser, joint = S.joint_gain_series({42: (sse42["REAL_ema"], sse42["META_ema"]), 43: (sse43["REAL_ema"], sse43["META_ema"])}, idx, DEN_UNIT, chs=("2t",))
    assert np.allclose(ser[42], per42) and np.allclose(ser[43], per43) and np.allclose(joint, 0.5 * (per42 + per43))
    conc = np.concatenate([np.ones((n, 1)), np.ones((n, 1))])  # placeholder shape check
    conc_g = []
    for ids in idx:
        s_new = np.concatenate([sse42["REAL_ema"][ids][:, 2], sse43["REAL_ema"][ids][:, 2]]); s_ref = np.concatenate([sse42["META_ema"][ids][:, 2], sse43["META_ema"][ids][:, 2]])
        conc_g.append(100 * (math.sqrt(s_ref.sum() / (2 * len(ids) * DEN_UNIT)) - math.sqrt(s_new.sum() / (2 * len(ids) * DEN_UNIT))) / math.sqrt(s_ref.sum() / (2 * len(ids) * DEN_UNIT)))
    assert not np.allclose(np.asarray(conc_g), joint) and np.allclose(0.5 * (per42 + per43), joint)
    with pytest.raises(ValueError):
        W.metric_gain_series(sse42["REAL_ema"], sse42["META_ema"], idx, 0.0, ("2t",))


def test_two_seed_alignment_refuses_mismatched_cycles_denominators_and_missing_ws10():
    rng = np.random.default_rng(1)
    def mk(ids, seed=0, ws=True, den=DEN_UNIT):
        rr = np.random.default_rng(seed); recs = []
        for i, s in enumerate(ids):
            d = {k: rr.uniform(0.1, 2.0, size=82).tolist() for k in ARMS}
            rec = {"sample_id": s, "hour": int(s[9:11]), "month": int(s[4:6]), "den": den, "sse": d}
            if ws:
                rec["sse_extra"] = {"ws10": {k: float(rr.uniform(0.1, 1.0)) for k in ARMS}}
            recs.append(rec)
        return recs
    ids = [f"202101{d:02d}T{h:02d}Z" for d in range(1, 4) for h in (0, 6, 12, 18)]
    r42 = mk(ids, 0); r43 = mk(ids, 1)
    A = S.align_two_seeds({42: r42, 43: r43}, ARMS, len(ids), DEN_UNIT, 2021)
    assert A["ids"] == ids and A["by_seed"][43]["ws10"]["REAL_ema"].shape == (len(ids),) and A["by_seed"][42]["sse"]["nc"].shape == (len(ids), 82)
    bad_ids = mk(ids[:-1] + ["20210104T00Z"], 1)
    with pytest.raises(ValueError, match="differ"):
        S.align_two_seeds({42: r42, 43: bad_ids}, ARMS, len(ids), DEN_UNIT, 2021)
    no_ws = mk(ids, 1, ws=False)
    with pytest.raises(ValueError, match="speed-modulus"):
        S.align_two_seeds({42: r42, 43: no_ws}, ARMS, len(ids), DEN_UNIT, 2021)
    bad_den = mk(ids, 1, den=DEN_UNIT * 1.5)
    with pytest.raises(ValueError, match="denominator"):
        S.align_two_seeds({42: r42, 43: bad_den}, ARMS, len(ids), DEN_UNIT, 2021)
    other_year = mk([s.replace("2021", "2022") for s in ids], 1)
    with pytest.raises(ValueError, match="outside 2021"):
        S.align_two_seeds({42: r42, 43: other_year}, ARMS, len(ids), DEN_UNIT, 2021)


# ---------------------------------------------------------------------------------------------- analytic two-seed fixture for decide_core
def _fixture(g_real_42=0.0045, g_real_43=0.0045, g_meta=0.002, n_days=8, ws_new=0.90, degrade_channel=None, degrade_ocean=None, degrade_group=None, held_t2m_bad=False, unstab=False, ws_component=None):
    """Two-seed synthetic data (n_days × 4 phases): arms' per-cycle SSE = base_c × scale[arm][c] with scale_meta = (1−g_meta)² and scale_real = (1−g_real)²
    for EVERY channel (so the J gains are exactly g_meta / g_real on any resample); WS10 speed SSE scale ws_new for REAL; physical RMSE / fin / held-out
    follow analytically.  ``degrade_channel=(ch, pct)`` raises the REAL scale on channel ch; ``degrade_group=('t', pct)`` raises all 13 t levels."""
    n = n_days * 4; base = np.linspace(1.0, 2.0, 82); den = n * DEN_UNIT
    ids = [f"202101{d + 1:02d}T{h:02d}Z" for d in range(n_days) for h in (0, 6, 12, 18)]
    out = {"fin": {}, "per": {}, "held": {}, "train_val": {}, "train_epochs": {}}
    rng = np.random.default_rng(7)
    for seed, g_real in ((42, g_real_42), (43, g_real_43)):
        sc = {k: np.ones(82) for k in ARMS}
        sc["bg"] = np.full(82, 1.10); sc["META_ema"] = np.full(82, (1 - g_meta) ** 2); sc["META_raw"] = sc["META_ema"].copy(); sc["REAL_ema"] = np.full(82, (1 - g_real) ** 2); sc["REAL_raw"] = sc["REAL_ema"].copy()
        if degrade_channel:
            sc["REAL_ema"][MT.IDX[degrade_channel[0]]] = (1 + degrade_channel[1] / 100.0) ** 2       # relative to NC on that channel
        if degrade_group:
            for p_ in C.PRESSURES:
                sc["REAL_ema"][MT.IDX[f"{degrade_group[0]}_{p_}"]] = (1 + degrade_group[1] / 100.0) ** 2
        per = []; ws_acc = {k: 0.0 for k in ARMS}; sse_acc = {k: np.zeros(82) for k in ARMS}
        for i, sid in enumerate(ids):
            rec = {"sample_id": sid, "hour": int(sid[9:11]), "month": 1, "den": DEN_UNIT, "sse": {}, "sse_extra": {"ws10": {}}, "strata": {"land": {}, "ocean": {}, "high_terrain": {}, "low_terrain": {}}}
            for k in ARMS:
                s_ = base * sc[k]; rec["sse"][k] = s_.tolist(); sse_acc[k] += s_
                for sk in rec["strata"]:
                    v_ = s_.copy()
                    if sk == "ocean" and degrade_ocean and k == "REAL_ema":
                        v_ = v_ * (1 + degrade_ocean / 100.0) ** 2
                    rec["strata"][sk][k] = v_.tolist()
                w_ = 1.0 * (ws_new if k in ("REAL_ema", "REAL_raw") else (1.0 if k not in ("bg",) else 1.25))
                if k in ("META_ema", "META_raw"):
                    w_ = 1.0
                rec["sse_extra"]["ws10"][k] = float(w_); ws_acc[k] += float(w_)
            per.append(rec)
        fin = {"seed": seed, "cycles": n, "den": den, "smoke": False, "stand_in": False, "limit": None,
               "score": {k: MT.score_from_sse(sse_acc[k], den, np.ones(82), np.ones(82)) for k in ARMS},
               "physical_rmse_by_channel": {k: {c: float(math.sqrt(sse_acc[k][i] / den)) for i, c in enumerate(C.CHANNELS_SHORT)} for k in ARMS},
               "physical_rmse_extra": {"ws10": {k: float(math.sqrt(ws_acc[k] / den)) for k in ARMS}},
               "checkpoints": {"REAL_ema": {"step": 43840, "best_step": 43840, "sha256": f"real{seed}"}, "META_ema": {"step": 43840, "best_step": 43840, "sha256": f"meta{seed}"}, "REAL_raw": {"step": 43840, "best_step": None}},
               "selected_records_reproduced_bitwise": {"META_ema": True, "REAL_ema": True, "nc": True}}
        out["fin"][seed] = fin; out["per"][seed] = per
        # held-out: report-equal / station-equal RMSE analytic; REAL better than META unless held_t2m_bad
        hv = {}
        held = {"all": {}, "age_le_30": {}, "station_equal": {}, "per_day": {}, "per_day_age_le_30": {}, "n_stations_with_reports": 1083, "roster": {"subset_of_frozen_1137": True, "n_unique_heldout_names_reporting_2021": 1084}}
        for v in HVARS:
            for k in ARMS:
                rm = 1.0 if k == "nc" else 0.98 if k in ("META_ema", "META_raw") else 0.96
                if v == "T2M" and held_t2m_bad and k in ("REAL_ema", "REAL_raw"):
                    rm = 1.05
                n_ = n * 200
                held["all"][f"{v}:{k}"] = {"n": n_, "rmse": rm}; held["age_le_30"][f"{v}:{k}"] = {"n": n_ // 2, "rmse": rm}
                held["station_equal"][f"{v}:{k}"] = {"stations": 1083, "rmse": rm * 1.01}
                for d in range(n_days):
                    held["per_day"][f"{d}:{v}:{k}"] = {"se": rm ** 2 * 50, "n": 50}; held["per_day_age_le_30"][f"{d}:{v}:{k}"] = {"se": rm ** 2 * 25, "n": 25}
        out["held"][seed] = held
        hist = [{"step": 0, "label": "step0", "score": 0.914, "score_nc": 0.914}] + [{"step": (e + 1) * 4384, "label": f"step{(e + 1) * 4384}", "score": 0.913 - 0.0001 * (e + 1), "score_nc": 0.914} for e in range(10)]
        if unstab:
            hist[-1]["score"] = hist[3]["score"] * 1.006                                               # last vs best +0.6 % > 0.3 %
        out["train_val"][seed] = hist; out["train_epochs"][seed] = [{"train_loss_mean": 0.83 - 0.0005 * e} for e in range(10)]
    return out


def _decide(fx, **kw):
    args = dict(weights=np.ones(82), std=np.ones(82), thresholds=X.THRESHOLDS, boot={"n": 60, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)}, ocean_den_unit=1.0, s42_old_verdict="R1BFIX_PASS_S42", main_gain_min_pct=0.01, n_cycles=32, n_days=8)
    args.update(kw)
    return S.decide_core(fin=fx["fin"], per=fx["per"], held=fx["held"], train_val=fx["train_val"], train_epochs=fx["train_epochs"], **args)


def test_decide_core_full_chain_analytic_two_seed_and_all_verdict_branches():
    """The full decide_core chain on the analytic fixture: J gains exact on every resample (degenerate CI = point), the seven headline metrics
    (incl. WS10 from the speed SSE) reproduce the same gains, protections / stability / held-out defaults pass, and the dual verdict follows the
    pre-registered table: DEV_PASS, INCONCLUSIVE (a seed not positive / unstable), FAIL (clearly negative / hard protection), MANUAL_REVIEW (group-layer
    or held-out direction risk), BLOCKED (reuse not verified)."""
    fx = _fixture(g_real_42=0.0045, g_real_43=0.0045, g_meta=0.002)
    r = _decide(fx)
    assert r["dual"]["verdict"] == "R1BFIX_DUAL_DEV_PASS", r["dual"]["detail"]
    assert r["single_seed_s43"]["verdict"] == "R1BFIX_PASS" and r["single_seed_s42_recomputed"]["verdict"] == "R1BFIX_PASS"
    assert r["gains_pct"][42]["REAL_vs_META"] == pytest.approx(100 * (1 - (1 - 0.0045) / (1 - 0.002)), rel=1e-12) and r["gains_pct"][43]["REAL_vs_META"] == pytest.approx(r["gains_pct"][42]["REAL_vs_META"], rel=1e-12)
    assert r["joint_gains_pct"]["REAL_vs_META"] == pytest.approx(r["gains_pct"][42]["REAL_vs_META"], rel=1e-12) and r["joint_gains_pct"]["REAL_vs_NC"] == pytest.approx(100 * (1 - (1 - 0.0045)), rel=1e-10)
    m7 = r["bootstrap_main"]
    for p in ("REAL_vs_META", "REAL_vs_NC"):
        assert m7[p]["joint"]["lo"] == pytest.approx(m7[p]["joint"]["hi"], rel=1e-12) and m7[p]["joint"]["lo"] > 0 and m7[p]["joint"]["frac_le_0"] == 0.0
        assert m7[p]["per_seed"][43]["lo"] == pytest.approx(m7[p]["per_seed"][43]["hi"], rel=1e-12) and m7[p]["per_seed"][43]["lo"] > 0
        assert m7[p]["joint"]["mean"] == pytest.approx(r["joint_gains_pct"][p], rel=1e-12)
    for L in ("block_3d", "block_14d"):
        assert r["bootstrap"][L]["REAL_vs_META"]["joint"]["lo"] == pytest.approx(r["joint_gains_pct"]["REAL_vs_META"], rel=1e-12)
    assert r["bonferroni_97p5"]["REAL_vs_META"]["joint"]["lo"] == pytest.approx(r["joint_gains_pct"]["REAL_vs_META"], rel=1e-12) and set(r["holm_p"]) == {"REAL_vs_META", "REAL_vs_NC"}
    # headline: WS10 uses the per-cycle speed SSE (new = 0.9 of the reference for REAL); every scalar metric has the full SSE-scaled gain
    hg = r["headline_gains"]
    assert set(hg) == set(W.SEVEN)
    assert hg["T2M"]["joint"]["REAL_vs_META"]["gain_pct"] == pytest.approx(100 * (1 - (1 - 0.0045) / (1 - 0.002)), rel=1e-12)
    assert hg["WS10"]["joint"]["REAL_vs_META"]["gain_pct"] == pytest.approx(100 * (1 - math.sqrt(0.9)), rel=1e-12)
    assert hg["WV850"]["joint"]["REAL_vs_NC"]["gain_pct"] == pytest.approx(100 * (1 - (1 - 0.0045)) * 1.0, rel=1e-10)
    assert r["headline"][43]["WS10"]["status"] == "COMPUTED" and len(r["headline"][43]["WS10"]["rmse"]) == 6
    assert {"joint_gain_pct", "joint_ci95_lo", "joint_ci95_hi", "s42_gain_pct", "s43_gain_pct", "joint_ci_bonferroni_lo"} <= set(r["headline_rows"][0])
    # protections / stability / held-out defaults
    pr = r["protections"]["REAL_s43"]
    assert pr["hard_ok"] and pr["review_flags"] == [] and pr["surface_cap_ok"] and pr["ocean_wind_cap_ok"] and pr["w_1000_degradation_pct"] < 0 and pr["channels_over_1pct"] == []
    assert r["heldout"][43]["direction"]["T2M_report_REAL_vs_NC_pct"] == pytest.approx(100 * (1 - 0.96) / 1.0, rel=1e-12) and r["heldout"][43]["n_T2M_records"] == fx["held"][43]["all"]["T2M:REAL_ema"]["n"]
    assert r["stability"]["REAL_s43"]["best_is_final"] and not r["stability"]["REAL_s43"]["unstable_flag"] and r["stability"]["REAL_s43"]["last_interval_improvement_pct"] < 0.1
    # ---- s42 anchor reproduction against a matching / tampered expectation
    exp = {"J": r["J"][42], "bootstrap": {"block_7d": {p: {f: m7[p]["per_seed"][42][f] for f in ("mean", "lo", "hi", "frac_le_0")} for p in ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC", "REAL_vs_BG")}}}
    assert _decide(fx, s42_expected=exp)["s42_anchor_reproduction"]["ok"] is True
    bad = json.loads(json.dumps(exp)); bad["bootstrap"]["block_7d"]["REAL_vs_META"]["lo"] += 0.01
    assert _decide(fx, s42_expected=bad)["s42_anchor_reproduction"]["ok"] is False
    # ---- verdict branches
    r_inc = _decide(_fixture(g_real_43=0.0018))                                                     # seed 43 slightly below META → not all positive; joint mean still > 0
    assert r_inc["dual"]["verdict"] == "R1BFIX_DUAL_INCONCLUSIVE" and r_inc["dual"]["detail"]["main_comparisons"]["REAL_vs_META"]["per_seed_all_positive"] is False
    r_inc2 = _decide(_fixture(unstab=True)); assert r_inc2["dual"]["verdict"] == "R1BFIX_DUAL_INCONCLUSIVE" and r_inc2["stability"]["REAL_s43"]["unstable_flag"] is True
    r_fail = _decide(_fixture(g_real_43=-0.02)); assert r_fail["dual"]["verdict"] == "R1BFIX_DUAL_FAIL" and r_fail["dual"]["detail"]["any_clearly_negative_seed"] is True
    r_fail2 = _decide(_fixture(degrade_channel=("2t", 0.8)))                                         # T2M +0.8 % > 0.5 % surface cap → hard protection fails
    assert r_fail2["protections"]["REAL_s43"]["hard_ok"] is False and r_fail2["dual"]["verdict"] == "R1BFIX_DUAL_FAIL" and r_fail2["protections"]["REAL_s43"]["surface_degradation_pct"]["2t"] == pytest.approx(0.8, rel=1e-9)
    r_fail3 = _decide(_fixture(degrade_ocean=1.5))                                                   # ocean 06/18 wind +1.5 % > 1 % → hard protection fails
    assert r_fail3["protections"]["REAL_s43"]["ocean_wind_cap_ok"] is False and r_fail3["dual"]["verdict"] == "R1BFIX_DUAL_FAIL"
    r_fail4 = _decide(_fixture(g_real_42=0.0, g_real_43=0.0)); assert r_fail4["dual"]["verdict"] == "R1BFIX_DUAL_FAIL"   # both seeds clearly worse than META (mean ≤ 0)
    assert r_fail4["dual"]["detail"]["main_comparisons"]["REAL_vs_META"]["joint_mean_pct"] < 0
    r_rev = _decide(_fixture(g_real_42=0.02, g_real_43=0.02, degrade_group=("t", 1.2)))                                              # all 13 t levels > +1 % → group flag → MANUAL_REVIEW
    assert r_rev["protections"]["REAL_s43"]["groups_over_1pct"] and r_rev["dual"]["verdict"] == "R1BFIX_DUAL_MANUAL_REVIEW" and r_rev["protections"]["REAL_s43"]["hard_ok"] is True
    r_rev2 = _decide(_fixture(held_t2m_bad=True)); assert r_rev2["dual"]["verdict"] == "R1BFIX_DUAL_MANUAL_REVIEW" and r_rev2["heldout"][43]["direction"]["T2M_report_REAL_vs_META_pct"] < 0
    r_blk = _decide(fx, meta_reuse_ok=False); assert r_blk["dual"]["verdict"] == "R1BFIX_DUAL_BLOCKED"
    r_blk2 = _decide(fx, ws10_complete=False); assert r_blk2["dual"]["verdict"] == "R1BFIX_DUAL_BLOCKED"
    r_blk3 = _decide(fx, engineering_ok=False); assert r_blk3["dual"]["verdict"] == "R1BFIX_DUAL_BLOCKED"


def test_decide_core_refuses_ws10_missing_from_records_and_j_direction_fixed_by_name():
    fx = _fixture()
    for r_ in fx["per"][43]:
        r_["sse_extra"] = {}
    with pytest.raises(ValueError, match="speed-modulus"):
        _decide(fx)
    fx2 = _fixture()
    r_a = _decide(fx2); r_b = _decide(fx2, boot={"n": 60, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)})  # same run deterministic
    assert r_a["gains_pct"] == r_b["gains_pct"] and r_a["joint_gains_pct"]["REAL_vs_META"] > 0
    # single-seed §5.1 gate: negative CI / gain < 0.01 % / hard protection → not PASS
    v, d = S.single_seed_verdict(eng_ok=True, real_vs_meta_gain=0.005, real_vs_meta_ci_lo=0.001, real_vs_nc_gain=0.2, real_vs_nc_ci_lo=0.01, clearly_negative=False, hard_ok=True, heldout_ok=True, heldout_no_clear_reverse=True, stability_ok=True, review_flags=[], main_gain_min_pct=0.01)
    assert v == "R1BFIX_INCONCLUSIVE" and d["REAL_vs_META_gain_ge_min"] is False
    assert S.single_seed_verdict(eng_ok=False, real_vs_meta_gain=0.1, real_vs_meta_ci_lo=0.1, real_vs_nc_gain=0.1, real_vs_nc_ci_lo=0.1, clearly_negative=False, hard_ok=True, heldout_ok=True, heldout_no_clear_reverse=True, stability_ok=True, review_flags=[], main_gain_min_pct=0.01)[0] == "R1BFIX_BLOCKED"
    assert S.single_seed_verdict(eng_ok=True, real_vs_meta_gain=0.1, real_vs_meta_ci_lo=-0.01, real_vs_nc_gain=0.1, real_vs_nc_ci_lo=0.1, clearly_negative=False, hard_ok=True, heldout_ok=True, heldout_no_clear_reverse=True, stability_ok=True, review_flags=[], main_gain_min_pct=0.01)[0] == "R1BFIX_INCONCLUSIVE"
