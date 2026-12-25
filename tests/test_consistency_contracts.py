"""Scientific-consistency contracts (project skill ``scientific-consistency-check``; ledger ``configs/consistency_ledger.yaml``).

CPU-only, synthetic, no artefacts: every test here either (a) cross-checks a constant / mapping that several modules declare
(static single-source checks), (b) states an analytic identity with a counter-example that the plausible wrong implementation
violates, or (c) validates the gate tooling itself (ledger integrity, impact mapping, JUnit parsing).  Tests that duplicate existing
regression tests are NOT repeated here — the ledger references them by node id.

Historical incidents these contracts generalise (see .opencode/skills/scientific-consistency-check/references/incident-patterns.md):
physical observation minus NORMALISED background (R1b), per-cycle LOCAL station index used as a global identity (R1b), evaluation
restoring structure from hard-coded hyperparameters instead of the checkpoint config (step5), masked / invalid records entering
arithmetic, a reference operator whose default differs from the production rule, config paths resolving through a symlink and
changing every historical signature (v1.0.1).
"""
from __future__ import annotations

import inspect
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.consistency import static_checks as SC  # noqa: E402
from offgrid_da.consistency import CORE_AREA, load_ledger, map_changes, select_tests, validate_ledger_paths, validate_ledger_tests  # noqa: E402
from offgrid_da.consistency import ledger as LEDGER  # noqa: E402
from offgrid_da.dataset_v1 import operator as O  # noqa: E402
from offgrid_da.models import nc_static as N  # noqa: E402
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
import consistency_check as GATE  # noqa: E402  (scripts/consistency_check.py)

pytestmark = pytest.mark.consistency
torch.set_num_threads(2)

# synthetic but physically scaled observation statistics (K / m/s / Pa); the innovation statistics are those of the R1b plan
STATS_KEYS = [("metar", v) for v in OB.METAR_VARS.values()] + [("aircraft", v) for v in OB.ACARS_VARS] + [("drifter", v) for v in OB.DRIFTER_VARS]
STATS = {f"{s}/{v}": {"y": {"n": 1000, "mean": 290.0 if "T" in v else 0.0 if v in ("U10", "V10", "U", "V") else 101325.0, "std": 12.0 if "T" in v else 4.0 if v in ("U10", "V10", "U", "V") else 800.0},
                      "d": {"n": 1000 if OB.SUPPORTED[(s, v)] else 0, "mean": 0.179 if "T" in v else 0.0, "std": 3.454 if "T" in v else 3.9 if v in ("U10", "V10", "U", "V") else 211.0 if OB.SUPPORTED[(s, v)] else 1.0},
                      "supported": OB.SUPPORTED[(s, v)], "innovation_valid": OB.SUPPORTED[(s, v)]} for s, v in STATS_KEYS}
STATS_DOC = {"keys": STATS, "sha256": "synthetic", "schema": "research_v2_r1b.obs_stats/1", "seed": 42}


def _state(seed=0):
    """Analytic physical state on the 1.5° grid (smooth in lat, lon, log-p; float32 grid values are what both interpolators see)."""
    rng = np.random.default_rng(seed); lat = np.linspace(90, -90, 121)[:, None]; lon = np.arange(240)[None, :] * 1.5
    la = np.deg2rad(lat); lo = np.deg2rad(lon); cols = []
    for i in range(82):
        a, b, c, d = rng.normal(0, 1, 4)
        if i < 4:
            f = [290.0, 5.0, -3.0, 101325.0][i] + a + b * la + c * np.cos(la) * np.sin(lo)
        else:
            lvl = (i - 4) % 13; p = math.log(N.PRESSURE[lvl] / 1000.0)
            f = [250.0, 8.0, -6.0, 230.0, 0.002, 0.05][(i - 4) // 13] + a + b * p + c * la + d * np.cos(la) * np.cos(lo)
        cols.append(f.astype(np.float32) * np.ones((121, 240), np.float32))
    return np.stack(cols)[None]


def _points(n=40, seed=1):
    rng = np.random.default_rng(seed)
    lat = np.concatenate([rng.uniform(-88, 88, n - 4), [89.9, -89.9, 0.0, 45.0]]); lon = np.concatenate([rng.uniform(0, 360, n - 4), [0.0, 359.999, 180.0, 0.01]])
    p = np.concatenate([rng.uniform(60, 1040, n - 4), [500.0, 1020.0, 1000.0, 40.0]])
    return lat, lon % 360.0, p


def _tokens(src, lat, lon, p, value_of, rng):
    n = len(lat); age = rng.uniform(0.05, 5.9, n).astype(np.float32); lat_min = rng.uniform(0, 60, n).astype(np.float32)
    base = {"source": src, "n": n, "status": "ok", "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "age_h": age, "latency_min": lat_min, "funnel_summary": {}}
    if src == "metar":
        var = np.tile(np.arange(5, dtype=np.int8), n // 5 + 1)[:n]; mask = rng.uniform(size=(n, 6)) > 0.3; mask[:, 5] = True
        return {**base, "variable": var, "elev_m": rng.uniform(0, 2000, n).astype(np.float32), "slot_mask": mask, "slot_age_h": rng.uniform(0.05, 5.9, (n, 6)).astype(np.float32) * mask,
                "slot_latency_min": rng.uniform(0, 60, (n, 6)).astype(np.float32), "slot_values": np.where(mask, value_of(n, 6), 0.0), "value": np.zeros(n), "latest_slot": np.full(n, 5, np.int8)}
    masks = {v: rng.uniform(size=n) > 0.1 for v in (("T", "U", "V") if src == "aircraft" else ("T2M", "MSLP"))}
    values = {v: np.where(masks[v], value_of(n, 1)[:, 0] * np.ones(n), 0.0).astype(np.float32) for v in masks}
    extra = {"p_hpa": p.astype(np.float32), "p_source_code": rng.integers(0, 5, n).astype(np.int8), "p_gt_1000": p > 1000.0, "ialt_m": rng.uniform(1000, 12000, n).astype(np.float32)} if src == "aircraft" else {"elev_m": np.zeros(n, np.float32)}
    return {**base, **extra, "masks": masks, "values": values}


def _model(seed=42, stats_doc=STATS_DOC, mean=None, std=None):
    st = np.random.default_rng(3).uniform(0, 1, (8, 121, 240)).astype(np.float32)
    mean = np.linspace(-5, 5, 82).astype(np.float32) if mean is None else mean; std = np.linspace(0.5, 40.0, 82).astype(np.float32) if std is None else std
    return M.ObsIncrement(st, stats_doc, seed, mean, std)


# ---------------------------------------------------------------------------------------------- 1. static single-source checks
def test_static_single_source_checks_pass():
    """Every cross-module constant agrees today, AND a mutated mapping is detected (the check is not vacuous)."""
    checks = SC.run_static_checks()
    assert SC.all_pass(checks), [c.as_dict() for c in checks if not c.ok]
    assert {c.id for c in checks} >= {"channel_layout", "variable_identity", "grid", "window_receipt_clamp", "units"}
    # counter-example: a drifted surface-channel mapping in the model must make the channel check FAIL
    from offgrid_da.research_v2.r1b import model as RM
    saved = dict(RM.SURF_CH)
    try:
        RM.SURF_CH = {**saved, "T2M": 0}
        c = SC.check_channel_layout(); assert not c.ok and "surface index: operator vs model" in c.detail
    finally:
        RM.SURF_CH = saved
    assert SC.check_channel_layout().ok
    # counter-example: a unit change (hPa instead of Pa) must make the units check FAIL
    from offgrid_da.data import metar_multivar as MM
    saved_u = MM.SPECS[4]["unit"]
    try:
        MM.SPECS[4]["unit"] = "hPa"; c = SC.check_units(); assert not c.ok and "unit of METAR var 4 (MSLP)" in c.detail
    finally:
        MM.SPECS[4]["unit"] = saved_u
    assert SC.check_units().ok


# ---------------------------------------------------------------------------------------------- 2. window / receipt guards of the token builder
def _metar_view(valid, rows, stations):
    df = pd.DataFrame(rows).sort_values(["station_idx", "variable", "bin"], kind="stable").reset_index(drop=True)
    return {"schema_version": np.array("dataset_v1.metar_cycle/1"), "valid_time": np.array(pd.Timestamp(valid).isoformat()), "station_id": np.array(stations, dtype=object),
            "station_idx": df.station_idx.to_numpy(np.int32), "variable": df.variable.to_numpy(np.int8), "bin": df.bin.to_numpy(np.int8), "value": df.value.to_numpy(np.float64),
            "lat": df.lat.to_numpy(np.float32), "lon": df.lon.to_numpy(np.float32), "elev": df.elev.to_numpy(np.float32), "obs_s": df.obs_s.to_numpy(np.int64), "recv_s": df.recv_s.to_numpy(np.int64),
            "age_min": df.age_min.to_numpy(np.float32), "latency_min": df.latency_min.to_numpy(np.float32), "quality": df.quality.to_numpy(np.int8), "role": df.role.to_numpy(np.int8),
            "alias_excluded": df.alias_excluded.to_numpy(np.int8), "funnel": np.array(json.dumps({"status": "ok"})), "window_h": np.array(6), "latency_cutoff_min": np.array(30)}


def _row(t0, si, obs_off_s, recv_off_s, role=0, var=0, bin_=1, value=280.0):
    return {"station_idx": si, "variable": var, "bin": bin_, "value": value, "lat": 10.0 + si, "lon": 20.0 + si, "elev": 100.0, "obs_s": int(t0 + obs_off_s), "recv_s": int(t0 + recv_off_s),
            "age_min": -obs_off_s / 60.0, "latency_min": (recv_off_s - obs_off_s) / 60.0, "quality": 2, "role": role, "alias_excluded": 0}


def test_token_builder_enforces_window_and_receipt_boundaries():
    """The loader refuses (never clips) a record after t, older than 6 h, or received after t+30 min; t itself is inside (closed upper
    bound).  The OPEN lower bound (exactly t−6h excluded) is the view builder's rule — tested in test_obs_time_pilot / test_dataset_v1."""
    valid = "2021-01-05T00:00"; t0 = (pd.Timestamp(valid) - pd.Timestamp("2018-01-01T00:00:00")).total_seconds()
    def toks(rows):
        return OB.metar_tokens(_metar_view(valid, rows, ["S0", "S1"]), valid)
    ok = toks([_row(t0, 0, -600, -300, bin_=1), _row(t0, 1, 0, 60, bin_=1)])                 # 10 min old; exactly at t (receipt 1 min after t)
    assert ok["n"] == 2 and np.all(ok["age_h"] >= 0) and np.all(ok["age_h"] <= 6)
    with pytest.raises(ValueError, match=r"outside \(t−6h, t\]"):                               # 1 s after t → future record
        toks([_row(t0, 0, 1, 60, bin_=1)])
    with pytest.raises(ValueError, match=r"outside \(t−6h, t\]"):                               # 6 h + 1 s old
        toks([_row(t0, 0, -6 * 3600 - 1, -6 * 3600 + 60, bin_=1)])
    exact_receipt = toks([_row(t0, 0, -600, 30 * 60, bin_=1)]); assert exact_receipt["n"] == 1   # receipt exactly at t+30 min: allowed
    with pytest.raises(ValueError, match="received after t\\+30 min"):
        toks([_row(t0, 0, -600, 30 * 60 + 1, bin_=1)])
    # the slot bins are 1..6 by construction; a held-out record never enters the context tokens and vice versa
    ctx = toks([_row(t0, 0, -600, -300, role=0), _row(t0, 1, -600, -300, role=1)]); assert ctx["n"] == 1 and "station_name" not in ctx
    held = OB.metar_tokens(_metar_view(valid, [_row(t0, 0, -600, -300, role=0), _row(t0, 1, -600, -300, role=1)], ["S0", "S1"]), valid, heldout=True)
    assert held["n"] == 1 and held["station_name"].tolist() == ["S1"]


# ---------------------------------------------------------------------------------------------- 3. reference operator: the clamp is explicit
def test_reference_operator_clamp_is_explicit():
    """`state_equiv` (reference) has NO surface clamp by default while the model's `Points` clamps (1000, 1050] hPa to 1000 hPa: a
    comparison that forgets `surface_clamp_hpa=1050` disagrees on near-surface reports (counter-example below)."""
    xc = _state()[0].astype(np.float64); lat = np.array([10.0, 45.0]); lon = np.array([123.4, 0.75]); p = np.array([1020.0, 500.0])
    ref_default = O.state_equiv(xc, "aircraft", lat, lon, p)["T"]; ref_clamped = O.state_equiv(xc, "aircraft", lat, lon, p, surface_clamp_hpa=1050.0)["T"]
    assert ref_default["valid"].tolist() == [False, True] and ref_clamped["valid"].tolist() == [True, True] and ref_clamped["clamped"].tolist() == [True, False]
    pts = M.Points(lat, lon, p); v, ok, clamped = pts.level(torch.from_numpy(xc[None]), M.LEVEL_CH["t"])
    assert ok[0].tolist() == [True, True] and clamped[0].tolist() == [True, False]
    np.testing.assert_allclose(v[0].double().numpy()[0], ref_clamped["value"][0], rtol=2e-6, atol=1e-5)
    assert np.isnan(ref_default["value"][0]), "without the explicit clamp the reference declares the 1020 hPa report invalid"
    # the clamped value is exactly the 1000 hPa level (no extrapolation below the surface)
    ref_1000 = O.state_equiv(xc, "aircraft", lat[:1], lon[:1], np.array([1000.0]))["T"]["value"][0]
    assert abs(ref_clamped["value"][0] - ref_1000) < 1e-9


# ---------------------------------------------------------------------------------------------- 4. innovation invariance (the R1b unit bug, generalised)
def test_innovation_is_invariant_to_the_state_normalisation():
    """d_phys = y_phys − H(x_phys) does not depend on HOW the state is normalised.  Two models that differ only in their decade
    mean/std must produce bitwise-identical d_norm for the same physical state and observation, while their h_norm feature differs.
    The original R1b formula (y_phys − h_norm) violates this (counter-example)."""
    xc = torch.from_numpy(_state()); lat, lon, p = _points(30, seed=5); rng = np.random.default_rng(5)
    ref = O.state_equiv(xc[0].numpy().astype(np.float64), "aircraft", lat, lon, p, surface_clamp_hpa=1050.0)
    y = {v: np.where(np.isfinite(ref[v]["value"]), ref[v]["value"], 250.0) + 1.0 for v in OB.ACARS_VARS}        # unit innovation of +1 (K, m/s, m/s)
    toks = _tokens("aircraft", lat, lon, p, lambda n, k: np.full((n, k), 250.0), rng)
    for v in OB.ACARS_VARS:
        toks["values"][v] = np.where(toks["masks"][v], y[v], 0.0).astype(np.float32)
    mean_a = np.linspace(-5, 5, 82).astype(np.float32); std_a = np.linspace(0.5, 40.0, 82).astype(np.float32)
    a = _model(42, mean=mean_a, std=std_a); b = _model(42, mean=mean_a * 3.0 + 7.0, std=std_a * 2.0)
    pa = M.PreparedSource("aircraft", toks, "cpu", a.static_raw, a.q_unit)
    xa = a._report_inputs(pa, a._hxc(xc, pa), True, OB.ACARS_VARS, [pa.p_ratio[:, None], pa.p_source, pa.p_gt_1000, pa.below_orog, pa.ialt_orog, pa.ialt_ok], a._hxc_phys(xc, pa))
    xb = b._report_inputs(pa, b._hxc(xc, pa), True, OB.ACARS_VARS, [pa.p_ratio[:, None], pa.p_source, pa.p_gt_1000, pa.below_orog, pa.ialt_orog, pa.ialt_ok], b._hxc_phys(xc, pa))
    assert xa.shape == xb.shape == (len(lat), M.ObsIncrement.ACARS_IN)
    for j, var in enumerate(OB.ACARS_VARS):
        d_a, d_b = xa[:, 4 * j + 1], xb[:, 4 * j + 1]
        assert torch.equal(d_a, d_b), f"{var}: the physical innovation must not depend on the state normalisation"
        md, sd = STATS[f"aircraft/{var}"]["d"]["mean"], STATS[f"aircraft/{var}"]["d"]["std"]; m = toks["masks"][var] & ref[var]["valid"]
        expected = ((y[var] - ref[var]["value"] - md) / sd) * m                                           # analytic: y − H = 1 → (1 − μ_d)/σ_d where valid
        np.testing.assert_allclose(d_a.numpy()[m], expected[m], rtol=1e-5, atol=2e-3)
        assert not torch.equal(xa[:, 4 * j + 2], xb[:, 4 * j + 2]), f"{var}: h_norm is the background-condition feature and DOES depend on the normalisation"
        old_a = ((toks["values"][var] - a._hxc(xc, pa)[var][0][0].double().numpy() - md) / sd) * m                    # counter-example: y_phys − h_norm
        old_b = ((toks["values"][var] - b._hxc(xc, pa)[var][0][0].double().numpy() - md) / sd) * m
        assert np.abs(old_a - old_b)[m].max() > 1e-3, f"{var}: the old formula DEPENDS on the state normalisation (unit mixing)"
        assert np.abs(old_a[m] - d_a.numpy()[m]).max() > 1e-3 and np.abs(expected[m]).max() < 1.0                        # ... and is not the physical innovation
    # the temperature case is the plan's worked example in magnitude: the normalised background (~9) subtracted from ~230 K
    old_T = ((toks["values"]["T"] - a._hxc(xc, pa)["T"][0][0].double().numpy() - STATS["aircraft/T"]["d"]["mean"]) / STATS["aircraft/T"]["d"]["std"])
    assert np.abs(old_T).max() > 10.0
    # METAR slots: the same invariance holds per slot; an invalid slot is exactly zero
    latm, lonm, _ = _points(20, seed=6); rngm = np.random.default_rng(6); toks_m = _tokens("metar", latm, lonm, None, lambda n, k: 290.0 + np.random.default_rng(6).normal(0, 3, (n, k)), rngm)
    refm = O.state_equiv(xc[0].numpy().astype(np.float64), "metar", latm, lonm)
    for vid, var in OB.METAR_VARS.items():
        if var != "Td":
            sel = toks_m["variable"] == vid; toks_m["slot_values"][sel] = np.where(toks_m["slot_mask"][sel], (np.nan_to_num(refm[var]["value"], nan=290.0)[sel] + 1.0)[:, None], 0.0)
    pm = M.PreparedSource("metar", toks_m, "cpu", a.static_raw, a.q_unit)
    xm_a = a._metar_inputs(pm, a._hxc(xc, pm), True, a._hxc_phys(xc, pm)); xm_b = b._metar_inputs(pm, b._hxc(xc, pm), True, b._hxc_phys(xc, pm))
    assert torch.equal(xm_a[:, :, 1], xm_b[:, :, 1]) and not torch.equal(xm_a[:, :, 11], xm_b[:, :, 11])
    assert (xm_a[~pm.slot_mask, 1] == 0).all()


# ---------------------------------------------------------------------------------------------- 5. identity keys vs per-cycle ordering (the local-index bug, generalised)
def test_identity_keys_are_invariant_to_per_cycle_ordering():
    """Reordering the stations of a cycle changes the per-cycle LOCAL index but not the stable identity: the (gid, variable, value)
    content of the held-out tokens is permutation invariant, while a local-index key is not (counter-example)."""
    saved = OB._STATION_TABLE
    OB._STATION_TABLE = {"gid": {"H0": 0, "H1": 1, "H2": 2}, "role": {"H0": "heldout", "H1": "heldout", "H2": "heldout"}, "sha256": "synthetic", "path": "synthetic", "n": 3, "n_heldout": 3, "n_context": 0}
    try:
        valid = "2021-01-05T00:00"; t0 = (pd.Timestamp(valid) - pd.Timestamp("2018-01-01T00:00:00")).total_seconds()
        def cycle(order):                                                   # same three held-out stations, different per-cycle positions
            rows = [{**_row(t0, si, -600, -300, role=1, var=v, value=275.0 + 5 * int(name[1]) + v)} for si, (_g, name) in enumerate(order) for v in (0, 2)]
            return OB.metar_tokens(_metar_view(valid, rows, [n for _, n in order]), valid, heldout=True)
        A = cycle([(0, "H0"), (1, "H1"), (2, "H2")]); B = cycle([(0, "H2"), (1, "H0"), (2, "H1")])
        content = lambda t: sorted(zip(t["station_gid"].tolist(), t["variable"].tolist(), np.round(t["value"], 6).tolist()))  # noqa: E731
        assert content(A) == content(B) and A["n"] == B["n"] == 6                                            # stable identity: same content, any ordering
        local_A = {(int(g), int(s)) for g, s in zip(A["station_gid"], A["station_idx"])}; local_B = {(int(g), int(s)) for g, s in zip(B["station_gid"], B["station_idx"])}
        assert local_A != local_B and (0, 0) in local_A and (2, 0) in local_B                                  # local index 0 is H0 in A but H2 in B
        # counter-example — the original scorer's key (local index, no cycle label): local 0 is H0 in cycle A but H2 in cycle B, so two
        # different stations are MERGED under one key (and H1, at A-local 1 and B-local 2, is SPLIT) although the key count equals 3
        by_local = {int(s) for t in (A, B) for s in t["station_idx"]}; by_gid = {int(g) for t in (A, B) for g in t["station_gid"]}
        assert len(by_local) == len(by_gid) == 3
        under_local_0 = {name for t in (A, B) for name, s in zip(t["station_name"], t["station_idx"]) if s == 0}
        assert under_local_0 == {"H0", "H2"}, "two real stations share one local-index key"
        assert {name for t in (A, B) for name, g in zip(t["station_name"], t["station_gid"]) if g == 0} == {"H0"}   # the stable key keeps them apart
        assert OB.station_gid(["H0", "ZZZ"]).tolist() == [0, -1]                                               # an unknown name is flagged (−1), never silently mapped
    finally:
        OB._STATION_TABLE = saved


# ---------------------------------------------------------------------------------------------- 6. signature covers every behavioural argument (the step5 accident, generalised)
def test_signature_changes_with_every_behavioural_argument():
    """Non-parameter determinants of behaviour (seed, neighbour counts, radius, clamp, statistics identity, the innovation contract)
    are part of the model's config — hence of the training signature — and a checkpoint without one of them is distinguishable."""
    u = _model(42)
    for k in X.R1B["model"]:
        assert k in u.config, k
    assert {"seed", "inputs", "obs_stats_sha256", "innovation_contract", "surface_clamp_hpa"} <= set(u.config)
    assert u.config["innovation_contract"] == X.R1BFIX["innovation_contract"] and json.dumps(u.config, sort_keys=True)      # serialisable → can enter a signature
    assert _model(43).config != u.config and _model(42).config == u.config                                                   # seed is a behavioural argument
    other = {**STATS_DOC, "sha256": "another"}; assert _model(42, stats_doc=other).config != u.config                        # statistics identity is a behavioural argument
    stripped = {k: v for k, v in u.config.items() if k != "innovation_contract"}; assert stripped != u.config                  # counter-example: the original R1b signature
    # the trainer's signature carries the non-parameter determinants that live outside the model config
    from offgrid_da.research_v2.r1b import train as TR
    src = inspect.getsource(TR.Trainer.signature)
    for key in ("model_config", "obs_stats_sha256", "research_code_sha256", "u_init_sha256", "base", "train", "val", "static_sha256", "optimizer", "warmup", "lr_floor", "deterministic", "max_steps"):
        assert key in src, key


# ---------------------------------------------------------------------------------------------- 7. masks before arithmetic
def test_masked_token_contributes_exactly_zero():
    """An invalid record with an extreme value contributes exactly 0 to y_norm / d_norm (the mask multiplies BEFORE the
    encoder); its h_norm background feature and validity flag are still reported (0 / False)."""
    xc = torch.from_numpy(_state()); lat, lon, p = _points(12, seed=8); rng = np.random.default_rng(8)
    toks = _tokens("aircraft", lat, lon, p, lambda n, k: np.full((n, k), 250.0), rng); u = _model(42)
    for v in OB.ACARS_VARS:
        toks["masks"][v][:] = True; toks["masks"][v][3] = False; toks["values"][v][:] = 250.0; toks["values"][v][3] = 1.0e6
    ps = M.PreparedSource("aircraft", toks, "cpu", u.static_raw, u.q_unit); x = u._report_inputs(ps, u._hxc(xc, ps), True, OB.ACARS_VARS, [], u._hxc_phys(xc, ps))
    for j, var in enumerate(OB.ACARS_VARS):
        assert float(x[3, 4 * j]) == 0.0 and float(x[3, 4 * j + 1]) == 0.0 and float(x[3, 4 * j + 3]) == 0.0, var   # y_norm, d_norm, valid of the masked record
        assert np.isfinite(x[3, 4 * j + 2]) and torch.isfinite(x).all()
        assert float(x[0, 4 * j + 3]) == 1.0 and float(x[0, 4 * j + 1]) != 0.0                                         # a valid record keeps its innovation
    # a point outside the supported pressure range has NO innovation even if the record is valid (support mask)
    toks2 = _tokens("aircraft", lat, lon, p, lambda n, k: np.full((n, k), 250.0), rng); toks2["p_hpa"][-1] = 40.0
    ps2 = M.PreparedSource("aircraft", toks2, "cpu", u.static_raw, u.q_unit); x2 = u._report_inputs(ps2, u._hxc(xc, ps2), True, OB.ACARS_VARS, [], u._hxc_phys(xc, ps2))
    assert float(x2[-1, 1]) == 0.0 and float(x2[-1, 5]) == 0.0 and float(x2[-1, 9]) == 0.0


# ---------------------------------------------------------------------------------------------- 8. config paths and seeds
def test_config_paths_are_cwd_stable_and_seeds_reproducible():
    from offgrid_da.utils import config as UC, reproducibility as UR
    cfg = UC.load_config(); raw_cache = __import__("yaml").safe_load(UC.DEFAULT_CONFIG.read_text())["data"]["cache_dir"]
    expected = str((UC.PROJECT_ROOT / raw_cache).parent.resolve() / Path(raw_cache).name)              # parents resolved, final component kept as written
    assert cfg["data"]["cache_dir"] == expected and Path(cfg["data"]["cache_dir"]).name == Path(raw_cache).name
    cwd = os.getcwd()
    try:
        os.chdir("/"); assert UC.load_config()["data"]["cache_dir"] == expected                       # independent of the cwd
    finally:
        os.chdir(cwd)
    base = {"a": {"b": 1}}; UC.deep_update(base, {"a": {"c": 2}}); assert base == {"a": {"b": 1}}                    # overrides never mutate the base
    UR.seed_everything(123); r1 = (random.random(), float(np.random.rand())); UR.seed_everything(123); r2 = (random.random(), float(np.random.rand()))
    assert r1 == r2 and os.environ["PYTHONHASHSEED"] == "123"


# ---------------------------------------------------------------------------------------------- 9–11. the gate tooling itself
def test_ledger_is_valid_and_every_referenced_test_exists():
    ledger = load_ledger()
    assert ledger.area(CORE_AREA) is not None and len(ledger.areas) >= 10
    findings = validate_ledger_tests(ledger)
    assert all(f.startswith("WARNING") for f in findings), findings                                          # no missing / GPU test (warnings are allowed)
    assert validate_ledger_paths(ledger) == []
    for a in ledger.areas:
        assert a.invariants and a.tests, a.id
        for inv in a.invariants:
            assert {"reference", "analytic"} & set(inv.evidence) and {"counter_example", "invariance"} & set(inv.evidence), inv.id
    assert LEDGER.test_names_in_file(Path(__file__)) >= {"test_static_single_source_checks_pass", "test_ledger_is_valid_and_every_referenced_test_exists"}
    # a malformed ledger is refused, not silently accepted
    with pytest.raises(Exception):
        LEDGER.parse_ledger({"schema": "consistency_ledger/1", "areas": [{"id": "x", "title": "t", "paths": ["src/**"], "invariants": [{"id": "i", "statement": "s", "tests": ["tests/test_consistency_contracts.py::test_static_single_source_checks_pass"], "evidence": ["reference"]}]}]}, Path("x.yaml"))


def test_impact_mapping_selects_areas_tests_and_flags_unmapped_src():
    ledger = load_ledger()
    imp = map_changes(ledger, ["src/offgrid_da/research_v2/r1b/model.py"])
    assert {a.id for a in imp.areas} >= {CORE_AREA, "normalization.innovation_and_units", "data.observation_operator", "model.control_arm_invariance"} and not imp.unmapped_src
    ids = select_tests(ledger, imp)
    assert "tests/test_consistency_contracts.py::test_innovation_is_invariant_to_the_state_normalisation" in ids
    assert "tests/test_consistency_contracts.py::test_static_single_source_checks_pass" in ids                  # core always
    imp2 = map_changes(ledger, ["src/offgrid_da/data/qc.py", "tests/test_observation_window.py", "docs/x.md"])
    assert [a.id for a in imp2.areas if a.id != CORE_AREA] == ["data.window_and_receipt"] and imp2.touched_test_files == ("tests/test_observation_window.py",)
    assert "tests/test_observation_window.py" in select_tests(ledger, imp2)                                     # a changed test file runs as a whole
    imp3 = map_changes(ledger, ["src/offgrid_da/new_module.py", "scripts/new_script.py", "src/offgrid_da/pkg/__init__.py"])
    assert imp3.unmapped_src == ("src/offgrid_da/new_module.py",) and imp3.unmapped_other == ("scripts/new_script.py",)   # __init__ ignored
    assert [a.id for a in map_changes(ledger, ["docs/only_docs.md"]).areas] == [CORE_AREA]


def test_gate_evaluate_writes_a_record_and_parses_junit(tmp_path):
    ledger = load_ledger()
    rec = GATE.evaluate(ledger, ["src/offgrid_da/research_v2/r1b/model.py"], run_tests=False, diff_ref="unit")
    assert rec["status"] == "STATIC_PASS" and rec["findings"] == [] and rec["tests"]["ran"] is False
    assert {"schema", "git_head", "diff_ref", "changed_files", "areas", "static_checks", "tests", "findings", "status", "ledger_sha256"} <= set(rec)
    assert all(c["ok"] for c in rec["static_checks"]) and rec["status"] != "PASS"                                     # static-only is never a PASS
    rec2 = GATE.evaluate(ledger, ["src/offgrid_da/__not_mapped__.py"], run_tests=False, extra_areas=("no_such_area",))
    assert rec2["status"] == "FAIL" and any("unmapped library file" in f for f in rec2["findings"]) and any("unknown area" in f for f in rec2["findings"])
    out = tmp_path / "rec.json"; sha = GATE.write_record(rec, out)
    assert len(sha) == 64 and json.loads(out.read_text())["status"] == rec["status"]
    # JUnit parsing: a passing, a failing and a skipping test are counted and reported with their reason (skipped ≠ passed)
    demo = tmp_path / "test_gate_demo.py"
    demo.write_text("import pytest\n\ndef test_ok():\n    assert True\n\ndef test_bad():\n    assert 1 == 2\n\n@pytest.mark.skip(reason='no artefact')\ndef test_skipped():\n    pass\n")
    res = GATE.run_pytest([str(demo)], 60, tmp_path)
    assert (res["passed"], res["failed"], res["skipped"], res["errors"]) == (1, 1, 1, 0)
    assert res["failures"][0]["node"].endswith("test_gate_demo.py::test_bad") and res["skips"][0]["reason"] == "no artefact" and res["returncode"] != 0


def test_touched_test_file_with_a_gpu_regression_test_selects_its_cpu_tests_by_node_id():
    """A changed test file that carries a GPU regression test (CUDA-conditional skip) must not make the CPU gate FAIL on that skip: the
    file is expanded into its CPU test node ids and the GPU test is reported as outside the gate (AGENTS.md 2-GPU rule)."""
    ledger = load_ledger()
    gpu = LEDGER.gpu_regression_tests(Path(__file__).with_name("test_research_v2_r1b_fix.py"))
    assert gpu == ("test_trainer_signature_carries_contract_and_refuses_old_payload",), gpu
    imp = map_changes(ledger, ["tests/test_research_v2_r1b_fix.py"])
    ids = select_tests(ledger, imp)
    assert "tests/test_research_v2_r1b_fix.py" not in ids                                                    # not whole-file any more
    assert "tests/test_research_v2_r1b_fix.py::test_worked_example_of_the_plan" in ids                        # every CPU test of the file is selected by node id
    assert not any(i.endswith(gpu[0]) for i in ids)                                                          # the GPU regression test is outside the CPU gate

