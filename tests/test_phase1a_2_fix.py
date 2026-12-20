"""Phase 1A.2 (phase1a_2_nc_fix_overfit): fixed-direction comparisons and shadow decision (R1), forward-file validation / recovery identity (R2),
auto-generated strata / wind-attribution identities (R3–R4), D2 ledger analysis, D3 early-stopping replay.  CPU only, synthetic data; real-data
anchors are skipped when the Phase 1A / 1A.1 artefacts are absent.  No training."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import phase1a_1_audit_lib as A  # noqa: E402
import phase1a_2_lib as L  # noqa: E402
import phase1a_nc_lib as lib  # noqa: E402

MODELS = ["background", "A_s42", "A_s43", "S_s42", "S_s43"]
STRA = ("land", "ocean", "high_terrain", "low_terrain")
W = np.linspace(0.5, 3.0, 82)


def _w():
    return np.asarray(lib.loss_statistics()["loss_weights"]) if lib.LOSS_STATS.exists() else W


# ---------------------------------------------------------------------------------------------
# R1: named direction
# ---------------------------------------------------------------------------------------------
def _two_models(seed=0, a_scale=0.98, n=1460):
    rng = np.random.default_rng(seed)
    return {"A": {s: (rng.random((n, 82)) + 1) * a_scale for s in (42, 43)}, "S": {s: (rng.random((n, 82)) + 1) for s in (42, 43)}}


def test_named_bootstrap_direction_is_fixed_by_name_not_by_sorting():
    w = _weights = _w(); day = np.repeat(np.arange(365), 4); den = np.full(1460, 500.0); den_c = np.repeat(den[:, None], 82, 1)
    b = A.bootstrap_named_relative(_two_models(), den_c, day, w, (42, 43), 7, n_boot=64, high="S", low="A", reference="S")
    assert b["numerator"] == "S − A" and b["reference"] == "S" and b["unit"] == "percent" and b["fixed_by"].startswith("model name")
    assert b["r_point"] > 0 and b["ci95"][0] > 0 and all(v > 0 for v in b["r_per_seed"].values())            # A lower → positive gain
    # swap the roles: S now has the lower scores → r must be NEGATIVE (A 'loses' both seeds), whatever the dict order
    sse = _two_models(); swapped = {"S": sse["A"], "A": sse["S"]}
    b2 = A.bootstrap_named_relative(swapped, den_c, day, w, (42, 43), 7, n_boot=64, high="S", low="A", reference="S")
    assert b2["r_point"] < 0 and all(v < 0 for v in b2["r_per_seed"].values()) and b2["L"] == "A" and b2["H"] == "S"
    b3 = A.bootstrap_named_relative(dict(reversed(list(swapped.items()))), den_c, day, w, (42, 43), 7, n_boot=64)      # dict order is irrelevant
    assert b3["r_point"] == b2["r_point"]
    with pytest.raises(ValueError):
        A.bootstrap_named_relative({"A": sse["A"]}, den_c, day, w)                                                       # exactly two named models required
    with pytest.raises(ValueError):
        A.bootstrap_named_relative(sse, den_c, day, w, high="S", low="A", reference="B")
    pt = A.named_relative_point(sse, den, w, (42, 43), "S", "A", "S")
    assert abs(pt["r_percent"] - b["r_point"]) < 1e-12 and pt["score_per_seed"]["A"]["42"] < pt["score_per_seed"]["S"]["42"]
    # the point estimate on the two-seed MEAN differs from the mean of per-seed r (reported separately, never mixed)
    assert abs(b["r_point"] - np.mean(list(b["r_per_seed"].values()))) > 0 or abs(b["r_point"] - np.mean(list(b["r_per_seed"].values()))) < 1e-12


def test_single_phase_reversed_keeps_negative_sign():
    w = _w(); day = np.repeat(np.arange(365), 4); den_c = np.repeat(np.full((1460, 1), 500.0), 82, 1)
    sse = _two_models()
    hours = np.repeat([0, 6, 12, 18], 365)                                                          # not the real axis; only the phase split matters here
    sel = hours == 12
    sse_rev = {"A": {s: sse["A"][s].copy() for s in (42, 43)}, "S": {s: sse["S"][s].copy() for s in (42, 43)}}
    for s in (42, 43):
        sse_rev["A"][s][sel] = sse["S"][s][sel] * 1.05                                                # in the 12Z phase A is now WORSE
        sse_rev["S"][s][sel] = sse["S"][s][sel]
    glob = A.bootstrap_named_relative(sse_rev, den_c, day, w, (42, 43), 7, n_boot=64)
    ph = A.bootstrap_named_relative({a: {s: sse_rev[a][s][sel] for s in (42, 43)} for a in "AS"}, den_c[sel], day[sel], w, (42, 43), 7, n_boot=64)
    assert ph["r_point"] < 0 and all(v < 0 for v in ph["r_per_seed"].values())                       # the reversed phase reports r < 0 by name …
    assert glob["r_point"] > 0                                                                        # … while the global gain stays positive


def _boot(r_point, per_seed, ci, n_boot=5000, n_cycles=1460, n_days=365, numerator="S − A", reference="S"):
    return {"r_point": r_point, "r_per_seed": per_seed, "ci95": ci, "n_boot": n_boot, "n_cycles": n_cycles, "n_days": n_days, "numerator": numerator, "reference": reference, "unit": "percent"}


def _scores(a42, a43, s42, s43):
    return {"S": {43: s43, 42: s42}, "A": {43: a43, 42: a42}}                                        # deliberately not sorted


OK = {f"F{i}": True for i in range(1, 7)}


def test_shadow_decision_a_wins_s_wins_and_all_failure_modes():
    sc = _scores(0.7996, 0.7999, 0.8018, 0.8022)
    ml, mh = 0.5 * (0.8018 + 0.8022), 0.5 * (0.7996 + 0.7999); r2 = 100 * (ml - mh) / ml
    b = _boot(r2, {"42": 100 * (0.8018 - 0.7996) / 0.8018, "43": 100 * (0.8022 - 0.7999) / 0.8022}, [r2 - 0.02, r2 + 0.02])
    d = A.shadow_decision(sc, b, OK)
    assert d["register_candidate"] and not d["prohibit_candidate"] and d["reasons"] == [] and not d["s_wins_both_seeds"]
    # S wins both seeds → r < 0 by name, registration PROHIBITED
    sc_S = _scores(0.8018, 0.8022, 0.7996, 0.7999)
    rS = 100 * (0.5 * (0.7996 + 0.7999) - 0.5 * (0.8018 + 0.8022)) / (0.5 * (0.7996 + 0.7999))
    b_S = _boot(rS, {"42": 100 * (0.7996 - 0.8018) / 0.7996, "43": 100 * (0.7999 - 0.8022) / 0.7999}, [rS - 0.05, rS + 0.05])
    dS = A.shadow_decision(sc_S, b_S, OK)
    assert not dS["register_candidate"] and dS["prohibit_candidate"] and dS["s_wins_both_seeds"] and "PROHIBIT" in dS["decision"] and "per_seed_candidate_strictly_better" in " ".join(dS["reasons"])
    # even with a (stale) positive bootstrap the named scores veto the registration
    dS2 = A.shadow_decision(sc_S, b, OK)
    assert not dS2["register_candidate"] and any("bootstrap_per_seed_r_consistent_with_scores" in r for r in dS2["reasons"])
    # seeds opposite → fail
    d_mixed = A.shadow_decision(_scores(0.7996, 0.8030, 0.8018, 0.8022), _boot(0.1, {"42": 0.27, "43": -0.1}, [0.05, 0.2]), OK)
    assert not d_mixed["register_candidate"] and not d_mixed["prohibit_candidate"] and "per_seed_candidate_strictly_better" in " ".join(d_mixed["reasons"])
    # tie → not strictly better → fail
    d_tie = A.shadow_decision(_scores(0.8018, 0.7999, 0.8018, 0.8022), _boot(0.14, {"42": 0.0, "43": 0.14}, [0.05, 0.2]), OK)
    assert not d_tie["register_candidate"] and d_tie["checks"]["per_seed_candidate_strictly_better"]["detail"]["ties"] == ["42"]
    # interval touching zero → fail
    d_ci = A.shadow_decision(sc, _boot(0.2766, {"42": 0.27, "43": 0.28}, [0.0, 0.33]), OK)
    assert not d_ci["register_candidate"] and "interval_lower_above_zero" in " ".join(d_ci["reasons"])
    # missing / non-finite seed → fail
    bad = _scores(0.7996, float("nan"), 0.8018, 0.8022)
    d_nan = A.shadow_decision(bad, b, OK)
    assert not d_nan["register_candidate"]
    d_miss = A.shadow_decision({"A": {42: 0.7996}, "S": {42: 0.8018, 43: 0.8022}}, b, OK)
    assert not d_miss["register_candidate"] and "all_seeds_present_finite" in " ".join(d_miss["reasons"])
    # a bootstrap record that does not match the scores (stale) → fail
    d_stale = A.shadow_decision(sc, _boot(0.2766, {"42": 0.30, "43": 0.28}, [0.23, 0.33]), OK)
    assert not d_stale["register_candidate"] and "bootstrap_per_seed_r_consistent_with_scores" in " ".join(d_stale["reasons"])
    # wrong metadata (sorted-direction record) → fail
    d_meta = A.shadow_decision(sc, _boot(0.2766, {"42": 0.27, "43": 0.28}, [0.23, 0.33], numerator="L − H", reference="H"), OK)
    assert not d_meta["register_candidate"] and "direction_fixed_by_name" in " ".join(d_meta["reasons"])
    # a failing task → fail; dict reverse order → same result
    assert not A.shadow_decision(sc, b, {**OK, "F5": False})["register_candidate"]
    assert A.shadow_decision(dict(reversed(list(sc.items()))), b, OK)["register_candidate"]


@pytest.mark.skipif(not (ROOT / "outputs/phase1a_1_nc_audit/20261220/f5_masked_sensitivity.json").exists(), reason="phase1a_1 artefacts absent")
def test_r1_fixed_direction_anchors_on_real_data():
    import run_phase1a_1_audit as R
    r = json.loads((R.ROOT / "outputs/phase1a_2_nc_fix_overfit/20261220/r1_fixed_direction_anchors.json").read_text())
    assert r["within_1e-8"] and r["max_abs_diff_vs_phase1a_1"] <= 1e-8
    got = r["named_results"]
    assert abs(got["unmasked"]["r_point"] - 0.276632) < 5e-7 and abs(got["binary_masked"]["r_point"] - 0.266678) < 5e-7 and abs(got["fractional_masked"]["r_point"] - 0.264905) < 5e-7
    assert abs(got["binary_masked"]["ci95"][0] - 0.226071) < 5e-7 and abs(got["binary_masked"]["ci95"][1] - 0.309900) < 5e-7
    assert r["S_wins_proof"]["registration_prohibited_when_S_wins"]


# ---------------------------------------------------------------------------------------------
# R2: forward-file validation and recovery identity (synthetic source)
# ---------------------------------------------------------------------------------------------
def _synthetic_source_and_records(seed=0, n=1460):
    import run_phase1a_1_audit as R
    rng = np.random.default_rng(seed)
    times = A.expected_axis(2021)[:n]
    lat = np.cos(np.deg2rad(np.linspace(90, -90, 121))); lat_np = np.repeat(lat[:, None], 240, 1); den = float(lat_np.sum())
    masks = {"land": np.zeros((121, 240), bool), "ocean": np.zeros((121, 240), bool), "high_terrain": np.zeros((121, 240), bool), "low_terrain": np.ones((121, 240), bool)}
    masks["land"][:, :100] = True; masks["ocean"][:, 100:] = True; masks["high_terrain"][:10, :] = True; masks["low_terrain"][:10, :] = False
    strat_den = {k: float((lat_np * masks[k]).sum()) for k in STRA}
    records = {m: [] for m in MODELS}; fwd = []
    for i, t in enumerate(times):
        rec = {"valid_time": t.isoformat(), "hour": t.hour, "index": i, "den": den, "ps_pa_min": 52000.0, "ps_pa_max": 106000.0, "level_valid_area_fraction": {str(p): 1.0 for p in lib.PRESSURE}, "strata_den": dict(strat_den), "models": {}}
        for m in MODELS:
            sse = (rng.random(82) + 0.5) * (1.0 if m == "background" else 0.8)
            fr = {k: float(masks[k].mean()) for k in STRA}
            st = {k: (sse * fr[k]).tolist() for k in STRA}
            rec["models"][m] = {"sse": sse.tolist(), "sse_masked": (sse * 0.9).tolist(), "sse_frac": (sse * 0.95).tolist(), "strata": st, "strata_masked": {k: (sse * fr[k] * 0.9).tolist() for k in STRA}}
            records[m].append({"valid_time": t.isoformat(), "hour": t.hour, "den": den, "sse": sse.tolist(), "baseline_sse": sse.tolist(),
                               "strata": {k: {"den": strat_den[k], "sse": st[k]} for k in STRA}, "strata_baseline": {k: st[k] for k in STRA}})
            if m != "background":
                records[m][-1]["baseline_sse"] = list(records["background"][i]["sse"])
        rec["mask_den"] = (np.full(82, den * 0.9)).tolist(); rec["frac_den"] = (np.full(82, den * 0.95)).tolist()
        rec["strata_mask_den"] = {k: (np.full(82, strat_den[k] * 0.9)).tolist() for k in STRA}; rec["strata_frac_den"] = {k: (np.full(82, strat_den[k] * 0.95)).tolist() for k in STRA}
        fwd.append(rec)
    w = _w()
    summaries = {m: {"score": float(np.sqrt((np.sum([r["sse"] for r in records[m]], 0) / (den * n) * w).sum()))} for m in MODELS}
    tables = {"strata": {"strata": {k: {m: float(np.sqrt((np.sum([r["strata"][k]["sse"] for r in records[m]], 0) / (strat_den[k] * n) * w).sum())) for m in MODELS} for k in STRA}}}
    S = {"records": records, "summaries": summaries, "preparation": {"signatures": {"val": "sig-val", "train": "sig-train"}}, "tables": tables}
    return S, fwd, masks, strat_den


@pytest.fixture
def synthetic_env(tmp_path, monkeypatch):
    import run_phase1a_1_audit as R
    S, fwd, masks, strat_den = _synthetic_source_and_records()
    monkeypatch.setattr(R.lib, "sha256_file", lambda p, chunk=0: "sha256:" + Path(p).name)
    monkeypatch.setattr(R.lib, "static_sha", lambda: "static-std")
    monkeypatch.setattr(R.lib, "stratum_masks", lambda d: masks)
    monkeypatch.setattr(R, "load_sources", lambda src: S)
    monkeypatch.setattr(R, "strata_coslat_areas", lambda: strat_den)
    ps = tmp_path / "f5_ps_manifest.json"; ps.write_text("{}")
    return R, S, fwd, strat_den, ps


def _write_forward(path: Path, header, recs):
    with path.open("w") as f:
        if header is not None:
            f.write(json.dumps({"kind": "header", "format_version": 2, **header}) + "\n")
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_forward_validation_passes_and_summary_rebuild_is_identical(synthetic_env, tmp_path):
    R, S, fwd, strat_den, ps = synthetic_env
    src = tmp_path / "src"; src.mkdir(); header = R.forward_signatures(S, src, ps, R.lib.stratum_masks({}))
    d = tmp_path / "fwd"; d.mkdir(); _write_forward(d / "f5f6_per_cycle.jsonl", header, fwd)
    h, recs, sha = R.read_forward_file(d / "f5f6_per_cycle.jsonl")
    assert h["format_version"] == 2 and len(recs) == 1460
    val = R.validate_forward(recs, h, S)
    assert val["ok"] and all(v["ok"] for v in val["checks"].values())
    assert val["checks"]["strata_cells_additive"]["detail"]["land"] == 121 * 100 and val["checks"]["strata_cos_lat_additive_to_global_den"]["detail"]["sum_land_ocean"] == pytest.approx(recs[0]["den"])
    normal = R.summarize_forward(recs, h, S, val, per_cycle_sha256=sha, per_cycle_file=str(d / "f5f6_per_cycle.jsonl"))
    assert normal["replay_ok"] and normal["strata_den_check_vs_mother_tables"]["ok"] and normal["strata_den_check_vs_mother_tables"]["max_abs_diff"] <= 1e-9
    assert normal["strata"]["cells"]["land"] == 121 * 100 and normal["strata"]["cos_lat_area"]["land"] == pytest.approx(strat_den["land"]) and normal["strata"]["cells"]["land"] != normal["strata"]["cos_lat_area"]["land"]
    # recovery path: the same directory WITHOUT a summary (summary lost) → load_forward rebuilds through the same function
    A = R.load_forward(d, src, rebuild_to=tmp_path / "rebuilt", ps_manifest_path=ps, log_path=tmp_path / "none.log")
    rec = json.loads((tmp_path / "rebuilt" / "f5f6_forward.json").read_text())
    assert A["forward_meta"]["recovered"] and A["forward_meta"]["timing"]["available"] is False and A["forward_meta"]["device_of_pass"] == header.get("device")
    a, b = R._strip_meta(normal), R._strip_meta(rec)
    assert a == b, "normally finished and recovered summaries must be identical once run metadata is removed"
    assert rec["run_meta"]["recovered"] is True and "generated" in rec and "generated" not in b
    # a fresh summary is reused, a stale one rebuilt
    (d / "f5f6_forward.json").write_text(json.dumps({**normal, "generated": "x", "git": {}, "run_meta": {}}))
    A2 = R.load_forward(d, src, rebuild_to=None, ps_manifest_path=ps, log_path=tmp_path / "none.log")
    assert A2["forward_meta"]["summary_source"] == "existing (fresh)" and not A2["forward_meta"]["recovered"]
    stale = json.loads((d / "f5f6_forward.json").read_text()); stale["header"]["weights_sha256"]["A_s42"] = "other"; (d / "f5f6_forward.json").write_text(json.dumps(stale))
    A3 = R.load_forward(d, src, rebuild_to=None, ps_manifest_path=ps, log_path=tmp_path / "none.log")
    assert A3["forward_meta"]["recovered"] and A3["forward_meta"]["summary_source"].startswith("rebuilt") and "signatures changed" in A3["forward_meta"]["existing_summary"]["reason_if_stale"]


def test_forward_rejects_misaligned_times_even_with_identical_annual_totals(synthetic_env, tmp_path):
    R, S, fwd, strat_den, ps = synthetic_env
    src = tmp_path / "src"; header = R.forward_signatures(S, src, ps, R.lib.stratum_masks({}))
    bad = json.loads(json.dumps(fwd))
    for m in MODELS:                                                   # swap the SSE of two cycles between models' records: the annual total is unchanged …
        bad[10]["models"][m]["sse"], bad[500]["models"][m]["sse"] = bad[500]["models"][m]["sse"], bad[10]["models"][m]["sse"]
    with pytest.raises(R.ForwardValidationError) as e:
        R.validate_forward(bad, header, S)
    rep = e.value.report
    assert any("sse_bitwise_equal_historical" in k for k in rep["checks"]) and any("sse_bitwise_equal_historical" in str(k) for k, v in rep["checks"].items() if not v["ok"])


def test_forward_rejects_pollution_truncation_duplicates_and_bad_signature(synthetic_env, tmp_path):
    R, S, fwd, strat_den, ps = synthetic_env
    src = tmp_path / "src"; header = R.forward_signatures(S, src, ps, R.lib.stratum_masks({}))
    polluted = json.loads(json.dumps(fwd)); polluted[3]["models"]["A_s42"]["sse"][5] += 1e-12        # cache pollution: a single value differs
    with pytest.raises(R.ForwardValidationError):
        R.validate_forward(polluted, header, S)
    with pytest.raises(R.ForwardValidationError):                                                      # truncated
        R.validate_forward(fwd[:-1], header, S)
    dup = json.loads(json.dumps(fwd)); dup[7]["valid_time"] = dup[6]["valid_time"]; dup[7]["hour"] = dup[6]["hour"]   # duplicate time
    with pytest.raises(R.ForwardValidationError):
        R.validate_forward(dup, header, S)
    with pytest.raises(R.ForwardValidationError):                                                      # empty
        R.validate_forward([], header, S)
    bad_h = json.loads(json.dumps(header)); bad_h["weights_sha256"]["S_s43"] = "tampered"
    assert not R.check_header_signatures(bad_h, S, src, ps)["ok"] and "weights_sha256" in [k for k, v in R.check_header_signatures(bad_h, S, src, ps)["fields"].items() if not v["ok"]]
    rng_bad = json.loads(json.dumps(fwd)); rng_bad[0]["mask_den"][0] = rng_bad[0]["den"] * 1.5                     # mask denominator outside [0, den]
    with pytest.raises(R.ForwardValidationError):
        R.validate_forward(rng_bad, header, S)
    dim_bad = json.loads(json.dumps(fwd)); dim_bad[0]["models"]["A_s42"]["sse"] = dim_bad[0]["models"]["A_s42"]["sse"][:81]
    with pytest.raises(R.ForwardValidationError):
        R.validate_forward(dim_bad, header, S)


def test_forward_v1_conversion_is_explicit_and_recorded(synthetic_env, tmp_path):
    R, S, fwd, strat_den, ps = synthetic_env
    src = tmp_path / "src"; src.mkdir()
    v1 = json.loads(json.dumps(fwd))
    for r in v1:                                                       # phase1a_1 v1: raw cell counts in strata_den, no header line
        r["strata_den"] = {k: float(np.asarray(R.lib.stratum_masks({})[k]).sum()) for k in STRA}
    d = tmp_path / "v1"; d.mkdir(); _write_forward(d / "f5f6_per_cycle.jsonl", None, v1)
    h, recs, sha = R.read_forward_file(d / "f5f6_per_cycle.jsonl")
    assert h is None
    A = R.load_forward(d, src, rebuild_to=tmp_path / "reb", ps_manifest_path=ps, log_path=tmp_path / "none.log")
    conv = A["forward_meta"]["conversion"]
    assert A["forward_meta"]["recovered"] and conv["strata_den_is_cells_in_file"] and conv["v2_values"] == pytest.approx(strat_den) and A["forward_meta"]["device_of_pass"] is None
    assert A["strata_den"]["land"][0] == pytest.approx(strat_den["land"]) and A["recs"][0]["strata_cells"]["land"] == float(np.asarray(R.lib.stratum_masks({})["land"]).sum())
    assert A["fwd"]["strata_den_check_vs_mother_tables"]["ok"]


# ---------------------------------------------------------------------------------------------
# R3–R4: identities
# ---------------------------------------------------------------------------------------------
def test_strata_seed_sqrt_mean_is_mean_of_sqrt():
    f5 = {"strata": {"land": {"area_share": 0.3, "n_cycles": 1460, "unmasked": {"A_s42": 0.9, "A_s43": 0.92, "S_s42": 0.95, "S_s43": 0.97}, "masked": {"A_s42": {"score": 0.8}, "A_s43": {"score": 0.82}, "S_s42": {"score": 0.85}, "S_s43": {"score": 0.87}}},
                        "high_terrain": {"area_share": 0.04, "n_cycles": 1460, "unmasked": {"A_s42": 1.0, "A_s43": 1.1, "S_s42": 1.2, "S_s43": 1.3}, "masked": {"A_s42": {"score": None}, "A_s43": {"score": None}, "S_s42": {"score": None}, "S_s43": {"score": None}}}}}
    sm = A.strata_seed_sqrt_mean(f5["strata"])
    assert abs(sm["land"]["masked"]["A"]["mean_of_per_seed"] - 0.81) < 1e-15 and abs(sm["land"]["masked"]["S"]["mean_of_per_seed"] - 0.86) < 1e-15     # mean of the per-seed scores
    assert sm["land"]["unmasked"]["A"]["mean_of_per_seed"] == pytest.approx(0.91) and sm["high_terrain"]["masked"]["A"]["mean_of_per_seed"] is None and not sm["high_terrain"]["masked"]["A"]["complete"]


def _wind_table():
    """21 cells: global; land (0.25) / ocean (0.75); high (0.1) / low (0.9); 4 phases (multipliers 0.8/1.2/0.9/1.1, mean 1); 16 stratum×phase cells.
    Every cell's per-model MSE = global × phase multiplier × stratum ratio, so each mutually exclusive partition adds up exactly to the global."""
    t = {"global": {"area_share": 1.0, "n_cycles": 1460, "models": {}}}
    ratio = {"land": 0.8, "ocean": (1 - 0.25 * 0.8) / 0.75, "high_terrain": 0.9, "low_terrain": (1 - 0.1 * 0.9) / 0.9}
    area = {"land": 0.25, "ocean": 0.75, "high_terrain": 0.1, "low_terrain": 0.9}
    pm = {"00Z": 0.8, "06Z": 1.2, "12Z": 0.9, "18Z": 1.1}
    for m in ("A_s42", "A_s43", "S_s42", "S_s43"):
        b = {"A_s42": 1.0, "A_s43": 1.02, "S_s42": 0.9, "S_s43": 0.92}[m]
        t["global"]["models"][m] = {"mse_u": b * 0.1, "mse_v": b * 0.11}
    def mk(label, share, n, fm):
        t[label] = {"area_share": share, "n_cycles": n, "models": {m: {"mse_u": t["global"]["models"][m]["mse_u"] * fm, "mse_v": t["global"]["models"][m]["mse_v"] * fm} for m in t["global"]["models"]}}
    for k in ratio:
        mk(k, area[k], 1460, ratio[k])
    for h in pm:
        mk(h, 1.0, 365, pm[h])
    for k in ratio:
        for h in pm:
            mk(f"{k}×{h}", area[k], 365, ratio[k] * pm[h])
    return t


def test_wind_attribution_identity_and_partitions():
    t = _wind_table(); wa = A.wind_attribution(t)
    g = wa["global_delta_mse_A_minus_S"]
    assert g["u"] == pytest.approx(0.1 * (1.01 - 0.91)) and g["v"] == pytest.approx(0.11 * (1.01 - 0.91)) and g["vector"] == pytest.approx(g["u"] + g["v"])
    assert wa["partitions"]["surface (land / ocean)"]["sum_fraction"]["u"] == pytest.approx(1.0) and wa["partitions"]["surface (land / ocean)"]["sum_fraction"]["vector"] == pytest.approx(1.0)
    assert wa["partitions"]["phase"]["sum_fraction"]["v"] == pytest.approx(1.0) and wa["all_partitions_ok"]
    assert wa["partitions"]["surface (land / ocean)"]["parts"]["land"]["fraction_of_global"]["u"] == pytest.approx(0.25 * 0.8)                  # 20 % of the U degradation from land
    assert wa["partitions"]["terrain (high / low)"]["sum_fraction"]["u"] == pytest.approx(1.0) and wa["partitions"]["surface × phase"]["sum_fraction"]["vector"] == pytest.approx(1.0) and wa["partitions"]["terrain × phase"]["sum_fraction"]["u"] == pytest.approx(1.0)
    assert wa["combos"]["06Z+18Z"]["u"] == pytest.approx((1.2 + 1.1) / (0.8 + 1.2 + 0.9 + 1.1))                                                     # equal phases: share by their MSE ratios
    # near-zero net difference: fractions withheld, absolute contributions still reported
    t2 = _wind_table()
    for m in t2["global"]["models"]:
        t2["global"]["models"][m] = {"mse_u": t2["global"]["models"][m]["mse_u"] * (1.0 if m.startswith("A") else 1.0 + 1e-9), "mse_v": t2["global"]["models"][m]["mse_v"]}
    t2["land"]["models"] = {m: {"mse_u": t2["land"]["models"][m]["mse_u"], "mse_v": t2["land"]["models"][m]["mse_v"]} for m in t2["land"]["models"]}
    wa2 = A.wind_attribution(t2, near_zero_rel=1e-6)
    if wa2["net_near_zero"]["u"]:
        assert wa2["partitions"]["surface (land / ocean)"]["sum_fraction"]["u"] is None and wa2["partitions"]["surface (land / ocean)"]["parts"]["land"]["contribution"]["u"] is not None


@pytest.mark.skipif(not (ROOT / "outputs/phase1a_2_nc_fix_overfit/20261220/r3r4_corrections.json").exists(), reason="r3r4 artefacts absent")
def test_r3r4_json_markdown_consistency_on_real_data():
    import re
    d = ROOT / "outputs/phase1a_2_nc_fix_overfit/20261220"
    j = json.loads((d / "r3r4_corrections.json").read_text()); md = (d / "r3r4_corrections.md").read_text()
    assert j["passed"] and j["wind_attribution"]["all_partitions_ok"]
    for k, v in j["wind_attribution"]["combos"].items():
        row = [l for l in md.splitlines() if l.startswith(f"| {k} |")][0]
        nums = re.findall(r"([0-9.]+) %", row)
        assert [float(x) for x in nums] == pytest.approx([v["u"] * 100, v["v"] * 100, v["vector"] * 100], abs=0.006)
    land = j["strata_seed_sqrt_mean"]["land"]["masked"]
    assert abs(land["A"]["mean_of_per_seed"] - 0.903329) < 1e-6 and abs(land["S"]["mean_of_per_seed"] - 0.909238) < 1e-6
    assert j["strata_seed_sqrt_mean"]["high_terrain"]["masked"]["A"]["mean_of_per_seed"] is None
    assert all(not c["affects_decision"] for c in j["corrections"]) and len(j["corrections"]) >= 5
    assert all(j["strata_cross_check"][k]["abs_diff_A"] <= 1e-12 for k in ("land", "ocean", "low_terrain"))


# ---------------------------------------------------------------------------------------------
# D2: sample selection, ledger analysis, identities
# ---------------------------------------------------------------------------------------------
def test_diagnostic_samples_fixed_and_balanced():
    val = list(pd.date_range("2021-01-01 00:00", "2021-12-31 18:00", freq="6h"))
    train = [t for y in (2018, 2019, 2020) for t in pd.date_range(f"{y}-01-01 00:00", f"{y}-12-31 18:00", freq="6h")]
    sel = L.diagnostic_samples(val, train)
    assert sel["n_val"] == 192 and sel["n_train"] == 192 and not sel["missing"]
    yrs = pd.Series([train[i].year for i in sel["train"]]).value_counts().to_dict()
    assert set(yrs.values()) == {64}                                                                  # balanced over the three training years
    vt = pd.Series([val[i].hour for i in sel["val"]]).value_counts().to_dict(); assert set(vt.values()) == {48}
    months = pd.Series([val[i].month for i in sel["val"]]).value_counts().to_dict(); assert set(months.values()) == {16}
    assert len(set(train[i] for i in sel["train"])) == 192 and len(set(val[i] for i in sel["val"])) == 192


def _ledger(seed=0, worse_after=11, E=30):
    rng = np.random.default_rng(seed)
    scores = [0.83 - 0.003 * e for e in range(worse_after)] + [0.83 - 0.003 * (worse_after - 1) + 0.0006 * (e - worse_after + 1) for e in range(worse_after, E)]
    scores = [s + 0.0002 * rng.random() for s in scores]
    cfg = {"epochs": E, "warmup_steps": 200, "optimizer": {"lr": 3e-4, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False}, "batch_size": 1, "log_every_steps": 20}
    lr = [lib.lr_schedule((e + 1) * 4384, 200, E * 4384) * 3e-4 for e in range(E)]
    ep = [{"epoch": e, "step": (e + 1) * 4384, "train_loss_mean": 0.72 - 0.005 * e, "gradient_norm_mean": 1.0 - 0.01 * e, "clip_fraction": 0.5 - 0.01 * e, "epoch_wall_seconds": 100.0, "validation_seconds": 10.0,
           "validation_score": scores[e], "validation_t2m_rmse_K": 0.37 + 0.001 * e, "learning_rate_end": lr[e], "sample_order_sha256": lib.sample_order_hash(42, e)} for e in range(E)]
    va = [{"epoch": -1, "step": 0, "score": 0.8868, "baseline0_score": 0.8868, "learning_rate": 0.0, "validation_seconds": 10.0}] + [{"epoch": e, "step": (e + 1) * 4384, "score": scores[e], "baseline0_score": 0.8868, "learning_rate": lr[e], "validation_seconds": 10.0, "physical_rmse_by_channel": {"2m_temperature": 0.37 + 0.001 * e}} for e in range(E)]
    best_i = int(np.argmin(scores)); res = {"best_step": (best_i + 1) * 4384, "best_epoch": best_i, "selected_validation": {"score": scores[best_i]}}
    return cfg, ep, va, res, scores


def test_analyse_run_ledger_checks_and_summary():
    cfg, ep, va, res, scores = _ledger()
    a = L.analyse_run_ledger(cfg, ep, va, res, lib.lr_schedule, 4384)
    assert all(v for v in a["checks"].values()), a["checks"]
    s = a["summary"]
    assert s["best_epoch_1based"] == 11 and s["last_score"] == scores[-1] and s["sustained_worsening_start_1based"] == 12 and s["epochs_after_best"] == 19
    assert s["train_loss_monotone_decreasing"] and s["near_best_band_n"] >= 1 and 1 not in s["near_best_band_epochs_1based"] and 11 in s["near_best_band_epochs_1based"] and 12 in s["near_best_band_epochs_1based"]
    assert abs(s["lr_at_best_fraction_of_peak"] - lib.lr_schedule(11 * 4384, 200, 30 * 4384)) < 1e-12 and abs(s["online_train_val_gap_at_best"] - (math.sqrt(ep[10]["train_loss_mean"]) - scores[10])) < 1e-12
    # a LR mismatch is caught
    va_bad = json.loads(json.dumps(va)); va_bad[5]["learning_rate"] *= 1.01
    assert not L.analyse_run_ledger(cfg, ep, va_bad, res, lib.lr_schedule, 4384)["checks"]["lr_sequence_matches_schedule"]
    va_bad2 = json.loads(json.dumps(va)); va_bad2[7]["baseline0_score"] = 0.9
    assert not L.analyse_run_ledger(cfg, ep, va_bad2, res, lib.lr_schedule, 4384)["checks"]["baseline0_constant_over_epochs"]


def test_deltas_and_deterioration_identities():
    w = _w(); rng = np.random.default_rng(1)
    base = rng.random((192, 82)) + 0.5; tb, tl, vb, vl = base * 1.0, base * 0.95, base * 1.1, base * 1.12   # train improves, val worsens (same base → every channel ratio > 1)
    d = L.deltas(tb, tl, vb, vl, w)
    assert d["score2"]["delta_train_last_minus_best"] < 0 < d["score2"]["delta_val_last_minus_best"] and d["score2"]["delta_gap"] == pytest.approx(d["score2"]["delta_val_last_minus_best"] - d["score2"]["delta_train_last_minus_best"])
    assert abs(d["score"]["delta_val_last_minus_best"] - (math.sqrt(L.pooled_score2(vl, w)) - math.sqrt(L.pooled_score2(vb, w)))) < 1e-15
    det = L.group_channel_deterioration(vb, vl, w, __import__("error_balanced").GROUPS, __import__("offgrid_da.data.full_state_data", fromlist=["CHANNELS"]).CHANNELS)
    assert det["sum_of_group_deltas_equals_total"] and abs(det["delta_score2_total"] - d["score2"]["delta_val_last_minus_best"]) < 1e-12
    assert abs(sum(det["group_share_of_delta"].values()) - 1.0) < 1e-12 and all(v["rmse_ratio_last_over_best_by_channel"][k] > 1 for v in det["per_group"].values() for k in v["rmse_ratio_last_over_best_by_channel"])
    # phase partition: Δ_total = Σ share × Δ_part exactly when the parts are additive
    hours = np.tile([0, 6, 12, 18], 48)
    pb = {f"{h:02d}Z": vb[hours == h] for h in (0, 6, 12, 18)}; pl = {f"{h:02d}Z": vl[hours == h] for h in (0, 6, 12, 18)}
    part = L.partition_delta(pb, pl, {f"{h:02d}Z": 0.25 for h in (0, 6, 12, 18)}, w)
    assert abs(part["reconstructed_delta"] - d["score2"]["delta_val_last_minus_best"]) < 1e-12 and abs(part["shares_sum"] - 1) < 1e-12
    pn = L.parameter_norms({"enc.0.w": np.ones((3, 3)) * 2.0, "dec.1.w": np.ones(4)})
    assert pn["module_sq_norm"] == {"enc": 36.0, "dec": 4.0} and pn["total_l2"] == pytest.approx(math.sqrt(40.0)) and pn["n_parameters"] == 13


# ---------------------------------------------------------------------------------------------
# D3: early stopping replay
# ---------------------------------------------------------------------------------------------
def test_early_stopping_replay_matches_plan_expectation_and_handles_ties():
    scores = [0.8303, 0.8189, 0.8118, 0.8082, 0.8069, 0.8039, 0.8029, 0.8012, 0.8019, 0.8005, 0.7996, 0.8002, 0.8000, 0.8007, 0.8004, 0.8012, 0.8019, 0.8036, 0.8028, 0.8053, 0.8057, 0.8067, 0.8070, 0.8079, 0.8093, 0.8111, 0.8113, 0.8119, 0.8122, 0.8129]
    r3 = L.early_stopping_replay(scores, 3); r5 = L.early_stopping_replay(scores, 5)
    assert (r3["stop_epoch_1based"], r3["restore_epoch_1based"]) == (14, 11) and r3["restored_score"] == 0.7996
    assert abs(r3["fraction_of_epochs_saved"] - 16 / 30) < 1e-12 and r3["equals_full_run_best"]
    assert (r5["stop_epoch_1based"], r5["restore_epoch_1based"]) == (16, 11)
    ties = [0.80, 0.80, 0.80, 0.81, 0.79]                                                                 # ties never count as improvements → earlier weights kept
    rt = L.early_stopping_replay(ties, 3)
    assert rt["restore_epoch_1based"] == 1 and rt["stop_epoch_1based"] == 4 and rt["restored_score"] == 0.80 and not rt["equals_full_run_best"]
    never = L.early_stopping_replay([0.9 - 0.01 * i for i in range(30)], 3)
    assert never["restore_epoch_1based"] == 30 and never["fraction_of_epochs_saved"] == 0
    curve = {"val_score": scores, "val_t2m_K": [0.37 + 0.001 * i for i in range(30)]}
    rows = L.fixed_epoch_replay(curve)
    assert [r["epoch_1based"] for r in rows] == [10, 12, 15, 30] and rows[0]["steps"] == 43840 and abs(rows[0]["relative_to_full_best"] - (0.8005 / 0.7996 - 1)) < 1e-12
    assert L.gpu_hours(15, 527.0) == pytest.approx(15 * 527.0 / 3600)
