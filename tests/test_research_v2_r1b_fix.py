"""Research V2 · R1b-fix · F0.3 — hard tests of the two repairs (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md §2).

1. Physical operator + the ACTUAL encoder inputs against the independent V1 ``state_equiv`` on synthetic analytic fields (seam, poles,
   exact levels, log-p, 1050 hPa clamp, invalid mask; every source / variable incl. Td); the unit-mismatched original formula must fail
   the same tolerance; the plan's worked example (0.238 vs 83.8).
2. META bitwise reuse against the PINNED original implementation (zero head, after identical optimizer steps, gradients) and REAL
   sensitivity (∂L/∂y_phys ≠ 0 per source, response to finite perturbations incl. extreme values; NaN/Inf still refused).
3. Identity / contract / signature: empty-cycle bitwise NC, no-neighbour patches zero, A0 unchanged, parameter count / key order /
   init SHA unchanged, the new trainer signature carries the innovation contract and refuses a checkpoint without it.
4. Held-out station identity: the per-cycle LOCAL index of the V1 view merges / splits real stations across cycles (reproduces the
   5,150 error) while the name-derived gid is correct; context ∩ held-out names = ∅; held-out names ⊆ the frozen 1,137 list.
Real numeric artefacts are never opened here (synthetic inputs; the real-root refusals are covered by tests/test_research_v2_r1b.py).
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.dataset_v1.operator import state_equiv  # noqa: E402
from offgrid_da.models import nc_static as models  # noqa: E402

torch.set_num_threads(4)
STATS_KEYS = {("metar", v) for v in OB.METAR_VARS.values()} | {("aircraft", v) for v in OB.ACARS_VARS} | {("drifter", v) for v in OB.DRIFTER_VARS}
STATS = {  # synthetic but physically scaled observation statistics (frozen for the test)
    f"{s}/{v}": {"y": {"n": 1000, "mean": (290.0 if "T" in v else 0.0 if v in ("U10", "V10", "U", "V") else 101325.0), "std": (12.0 if "T" in v else 4.0 if v in ("U10", "V10", "U", "V") else 800.0)},
                 "d": {"n": 1000 if OB.SUPPORTED[(s, v)] else 0, "mean": 0.179 if "T" in v else 0.0, "std": (3.454 if "T" in v else 3.9 if v in ("U10", "V10", "U", "V") else 211.0 if OB.SUPPORTED[(s, v)] else 1.0)},
                 "supported": OB.SUPPORTED[(s, v)], "innovation_valid": OB.SUPPORTED[(s, v)]} for s, v in sorted(STATS_KEYS)}
STATS_DOC = {"keys": STATS, "sha256": "synthetic", "schema": "research_v2_r1b.obs_stats/1", "seed": 42}


def _state(seed=0):
    """Analytic physical state on the 1.5° grid: every channel a smooth function of lat, lon and log-p (so the float32 grid values are
    what both interpolators see)."""
    rng = np.random.default_rng(seed); lat = np.linspace(90, -90, 121)[:, None]; lon = np.arange(240)[None, :] * 1.5
    la = np.deg2rad(lat); lo = np.deg2rad(lon); cols = []
    for i in range(82):
        a, b, c, d = rng.normal(0, 1, 4)
        if i < 4:
            base = [290.0, 5.0, -3.0, 101325.0][i]
            f = base + a + b * la + c * np.cos(la) * np.sin(lo)
        else:
            lvl = (i - 4) % 13; p = math.log(models.PRESSURE[lvl] / 1000.0)
            base = [250.0, 8.0, -6.0, 230.0, 0.002, 0.05][(i - 4) // 13]
            f = base + a + b * p + c * la + d * np.cos(la) * np.cos(lo)
        cols.append(f.astype(np.float32) * np.ones((121, 240), np.float32))
    return np.stack(cols)[None]


def _points(n=60, seed=1):
    rng = np.random.default_rng(seed)
    lat = np.concatenate([rng.uniform(-88, 88, n - 12), [89.9, -89.9, 45.0, 45.0, 0.0, 0.0, -89.99, 89.25, 10.0, 10.0, -45.0, -45.0]])
    lon = np.concatenate([rng.uniform(0, 360, n - 12), [0.0, 359.999, 359.99, 0.01, 123.4, 180.0, 0.75, 0.75, 359.9999, 0.0, 123.45, 236.7]])
    p = np.concatenate([rng.uniform(60, 1040, n - 12), [500.0, 850.0, 500.0, 1020.0, 1000.0, 1100.0, 40.0, 700.0, 925.0, 1050.0, 1000.0, 300.0]])
    return lat, lon % 360.0, p


def _tokens(src, lat, lon, p, y_of, rng):
    n = len(lat); age = rng.uniform(0.05, 5.9, n).astype(np.float32); lat_min = rng.uniform(0, 60, n).astype(np.float32)
    base = {"source": src, "n": n, "status": "ok", "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "age_h": age, "latency_min": lat_min, "funnel_summary": {}}
    if src == "metar":
        var = np.tile(np.arange(5, dtype=np.int8), n // 5 + 1)[:n]; mask = rng.uniform(size=(n, 6)) > 0.3; mask[:, 5] = True
        return {**base, "variable": var, "elev_m": rng.uniform(0, 2000, n).astype(np.float32), "slot_mask": mask, "slot_age_h": rng.uniform(0.05, 5.9, (n, 6)).astype(np.float32) * mask,
                "slot_latency_min": rng.uniform(-5, 60, (n, 6)).astype(np.float32), "slot_values": np.where(mask, y_of(n, 6), 0.0), "age_h": age, "value": np.zeros(n), "latest_slot": np.full(n, 5, np.int8)}
    if src == "aircraft":
        masks = {v: rng.uniform(size=n) > 0.1 for v in ("T", "U", "V")}; values = {v: np.where(masks[v], y_of(n, 1)[:, 0] * np.ones(n), 0.0).astype(np.float32) for v in ("T", "U", "V")}
        return {**base, "p_hpa": p.astype(np.float32), "p_source_code": rng.integers(0, 5, n).astype(np.int8), "p_gt_1000": p > 1000.0, "ialt_m": rng.uniform(1000, 12000, n).astype(np.float32), "masks": masks, "values": values}
    masks = {v: rng.uniform(size=n) > 0.1 for v in ("T2M", "MSLP")}; values = {v: np.where(masks[v], y_of(n, 1)[:, 0] * np.ones(n), 0.0).astype(np.float32) for v in ("T2M", "MSLP")}
    return {**base, "elev_m": np.zeros(n, np.float32), "masks": masks, "values": values}


def _model(seed=42, static=None):
    st = np.asarray(static if static is not None else np.random.default_rng(3).uniform(0, 1, (8, 121, 240)).astype(np.float32), np.float32)
    mean = np.linspace(-5, 5, 82).astype(np.float32); std = np.linspace(0.5, 40.0, 82).astype(np.float32)
    return M.ObsIncrement(st, STATS_DOC, seed, mean, std)


@pytest.mark.parametrize("src", ["metar", "aircraft", "drifter"])
def test_physical_equivalents_and_encoder_inputs_against_v1_operator(src):
    xc = _state(); u = _model(); xc_t = torch.from_numpy(xc); xc_phys = xc_t
    lat, lon, p = _points(); rng = np.random.default_rng(7)
    ref = state_equiv(xc[0].astype(np.float64), src, lat, lon, p if src == "aircraft" else None, mode="logp", surface_clamp_hpa=1050.0)
    def y_of(n, k):                                                                                                 # observation = physical background + a known innovation (1 unit), where supported
        out = np.zeros((n, k))
        for var, e in ref.items():
            if e["supported"]:
                pass
        return out
    toks = _tokens(src, lat, lon, p, lambda n, k: np.full((n, k), 290.0), rng)
    # set every measurement to h_phys + 1 (per variable) so d_norm is analytically known where valid
    if src == "metar":
        for vid, var in OB.METAR_VARS.items():
            if ref[var]["supported"]:
                sel = toks["variable"] == vid; toks["slot_values"][sel] = np.where(toks["slot_mask"][sel], (np.nan_to_num(ref[var]["value"][sel], nan=0.0) + 1.0)[:, None], 0.0)
    else:
        for var in toks["masks"]:
            toks["values"][var] = np.where(toks["masks"][var], np.nan_to_num(ref[var]["value"], nan=0.0) + 1.0, 0.0).astype(np.float32)
    ps = M.PreparedSource(src, toks, "cpu", u.static_raw, u.q_unit)
    h_norm = u._hxc(xc_phys, ps); h_phys = u._hxc_phys(xc_phys, ps)
    for var in (OB.METAR_VARS.values() if src == "metar" else OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS):
        if var == "Td":
            assert not h_phys[var][1].any() and (h_phys[var][0] == 0).all(); continue
        v, ok = h_phys[var]; r = ref[var]
        np.testing.assert_allclose(v[0].double().numpy()[r["valid"]], r["value"][r["valid"]], rtol=2e-6, atol=1e-5, err_msg=f"{src}/{var} h_phys vs V1 float64")
        assert np.array_equal(ok[0].numpy(), r["valid"])                                                   # invalid (1100 / 40 hPa, outside) masked exactly as V1
        # h_norm is the normalised interpolation of the normalised field — bitwise the original formula
        xcn = (xc[0].astype(np.float64) - u.state_mean.numpy()[:, None, None]) / u.state_std.numpy()[:, None, None]
        rn = state_equiv(xcn, src, lat, lon, p if src == "aircraft" else None, mode="logp", surface_clamp_hpa=1050.0)[var]
        np.testing.assert_allclose(h_norm[var][0][0].double().numpy()[rn["valid"]], rn["value"][rn["valid"]], rtol=2e-5, atol=1e-5)
    # ---- the ACTUAL encoder inputs
    x = u._metar_inputs(ps, h_norm, True, h_phys) if src == "metar" else u._report_inputs(ps, h_norm, True, (OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS), [], h_phys)
    worst = {"d_abs": 0.0, "d_rel": 0.0}
    if src == "metar":
        for vid, var in OB.METAR_VARS.items():
            sel = toks["variable"] == vid
            if var == "Td":
                assert (x[sel, :, 0] == 0).all() and (x[sel, :, 1] == 0).all() and (x[sel, :, 11] == 0).all(); continue   # Td: y_norm, d_norm, h_norm all 0
            my, sy = STATS[f"metar/{var}"]["y"]["mean"], STATS[f"metar/{var}"]["y"]["std"]; md, sd = STATS[f"metar/{var}"]["d"]["mean"], STATS[f"metar/{var}"]["d"]["std"]
            hp = np.nan_to_num(ref[var]["value"], nan=0.0)
            hp_s = hp[sel]; hn_s = np.nan_to_num(h_norm[var][0][0].double().numpy(), nan=0.0)[sel]
            y_ref = (toks["slot_values"][sel] - my) / sy; d_ref = ((toks["slot_values"][sel] - hp_s[:, None] - md) / sd) * toks["slot_mask"][sel]
            np.testing.assert_allclose(x[sel, :, 0].numpy(), y_ref, rtol=1e-5, atol=2e-3); np.testing.assert_allclose(x[sel, :, 1].numpy(), d_ref, rtol=1e-5, atol=2e-3)
            old = ((toks["slot_values"][sel] - hn_s[:, None] - md) / sd) * toks["slot_mask"][sel]
            assert np.abs(x[sel, :, 1].numpy() - old).max() > 1.0, "the unit-mismatched original formula must NOT pass the tolerance"
            worst["d_abs"] = max(worst["d_abs"], float(np.abs(x[sel, :, 1].numpy() - d_ref).max()))
        assert (x[~toks["slot_mask"], 1] == 0).all()                                                         # invalid slot → d_norm 0
    else:
        for j, var in enumerate((OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS)):
            my, sy = STATS[f"{src}/{var}"]["y"]["mean"], STATS[f"{src}/{var}"]["y"]["std"]; md, sd = STATS[f"{src}/{var}"]["d"]["mean"], STATS[f"{src}/{var}"]["d"]["std"]
            hp = np.nan_to_num(ref[var]["value"], nan=0.0); m = toks["masks"][var]; okm = m & ref[var]["valid"]
            np.testing.assert_allclose(x[:, 4 * j].numpy(), (toks["values"][var] - my) / sy * m, rtol=1e-5, atol=2e-3)
            np.testing.assert_allclose(x[:, 4 * j + 1].numpy(), ((toks["values"][var] - hp - md) / sd) * okm, rtol=1e-5, atol=2e-3)
            assert (x[~okm, 4 * j + 1] == 0).all()                                                           # unsupported / invalid point → d_norm exactly 0
            old = ((toks["values"][var] - h_norm[var][0].double().numpy() - md) / sd) * okm
            assert np.abs(x[:, 4 * j + 1].numpy() - old).max() > 1.0
    assert u.config["innovation_contract"] == "unit_correct_v1"


def test_worked_example_of_the_plan():
    y, h_phys, h_norm, md, sd = 290.0, 289.0, 0.3, 0.179, 3.454
    assert abs((y - h_phys - md) / sd - 0.2376) < 1e-3 and abs((y - h_norm - md) / sd - 83.8) < 0.1


# ---------------------------------------------------------------------------------------------- META bitwise reuse / REAL sensitivity
def _prep(u, seed=2):
    return M.prepare_batch({"metar": _tokens("metar", *_points(300, seed), lambda n, k: np.full((n, k), 290.0) + np.random.default_rng(seed).normal(0, 3, (n, k)), np.random.default_rng(seed)),
                            "aircraft": _tokens("aircraft", *_points(500, seed + 1), lambda n, k: np.full((n, k), 250.0) + np.random.default_rng(seed + 1).normal(0, 10, (n, k)), np.random.default_rng(seed + 1)),
                            "drifter": _tokens("drifter", *_points(120, seed + 2), lambda n, k: np.full((n, k), 101500.0) + np.random.default_rng(seed + 2).normal(0, 800, (n, k)), np.random.default_rng(seed + 2))}, "cpu", u.static_raw, u.q_unit)


def test_meta_bitwise_reuse_against_pinned_implementation_and_real_sensitivity():
    old = fixref.load_pinned_model_module(); assert old.__pinned_commit__ == X.R1BFIX["pinned_old_model_commit"] and fixref.pinned_model_sha() == old.__pinned_source_sha256__
    u_new = _model(42); u_old = old.ObsIncrement(u_new.static_raw.numpy(), STATS_DOC, 42, u_new.state_mean.numpy(), u_new.state_std.numpy())
    assert list(u_new.state_dict().keys()) == list(u_old.state_dict().keys()) and sum(p.numel() for p in u_new.parameters()) == 385204 == sum(p.numel() for p in u_old.parameters())
    h = lambda m: __import__("hashlib").sha256(b"".join(m.state_dict()[k].numpy().tobytes() for k in m.state_dict())).hexdigest()  # noqa: E731
    assert h(u_new) == h(u_old), "same seed → bitwise identical initial values"
    assert u_new.config["innovation_contract"] == "unit_correct_v1" and "innovation_contract" not in u_old.config
    xc = torch.from_numpy(_state()); xc_phys = xc * 1.3 + 2.0; feats = torch.randn(1, 14, 61, 120, 96, generator=torch.Generator().manual_seed(5))
    prep = _prep(u_new)                                                                                          # duck-typed: the pinned module consumes the same prepared objects
    with torch.no_grad():
        o_new_m = u_new(feats, xc, xc_phys, prep, "META"); o_old_m = u_old(feats, xc, xc_phys, prep, "META"); o_new_r = u_new(feats, xc, xc_phys, prep, "REAL"); o_old_r = u_old(feats, xc, xc_phys, prep, "REAL")
    assert torch.equal(o_new_m["analysis"], o_old_m["analysis"]) and torch.equal(o_new_m["obs_increment"], o_old_m["obs_increment"])   # zero head: both = NC
    assert torch.equal(o_new_r["analysis"], xc) and torch.equal(o_old_r["analysis"], xc)
    pa = prep["aircraft"]; hn = u_new._hxc(xc_phys, pa); hp_n = u_new._hxc_phys(xc_phys, pa)
    xa_new = u_new._report_inputs(pa, hn, True, OB.ACARS_VARS, [pa.p_ratio[:, None], pa.p_source, pa.p_gt_1000, pa.below_orog, pa.ialt_orog, pa.ialt_ok], hp_n)
    assert xa_new.shape[1] == 30 and xa_new.shape[0] == prep["aircraft"].n                                      # input dimension unchanged (30)
    # the pinned implementation's d column = y − h_norm (unit mismatch): reconstruct it explicitly and show the fixed d column differs
    d_old_formula = torch.cat([(((prep["aircraft"].values[v] - hn[v][0][0] - STATS[f"aircraft/{v}"]["d"]["mean"]) / STATS[f"aircraft/{v}"]["d"]["std"]) * (prep["aircraft"].masks[v] & hn[v][0][0].bool()))[:, None] for v in OB.ACARS_VARS], 1)
    d_new = torch.cat([xa_new[:, 4 * j + 1][:, None] for j in range(3)], 1)
    assert (d_new - d_old_formula).abs().max() > 1.0 and torch.isfinite(d_new).all()
    # identical warm-up (3 AdamW steps, META mode) on both implementations → bitwise equal weights / EMA
    opt_n = torch.optim.AdamW(u_new.parameters(), lr=3e-4); opt_o = torch.optim.AdamW(u_old.parameters(), lr=3e-4)
    tgt = torch.randn_like(xc, generator=torch.Generator().manual_seed(9)); w = torch.ones(82)
    from offgrid_da.research_v2.r1b.train import balanced_loss
    for _ in range(3):
        opt_n.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep, "META")["analysis"], tgt, w).backward(); opt_n.step()
        opt_o.zero_grad(); balanced_loss(u_old(feats, xc, xc_phys, prep, "META")["analysis"], tgt, w).backward(); opt_o.step()
    assert h(u_new) == h(u_old), "META: identical optimizer trajectory on the pinned and the fixed implementation"
    assert float(u_new.head_surface[-1].weight.abs().max()) > 0                                                   # heads moved (non-zero)
    with torch.no_grad():
        o_new_m = u_new(feats, xc, xc_phys, prep, "META"); o_old_m = u_old(feats, xc, xc_phys, prep, "META"); o_new_r = u_new(feats, xc, xc_phys, prep, "REAL"); o_old_r = u_old(feats, xc, xc_phys, prep, "REAL")
    assert torch.equal(o_new_m["analysis"], o_old_m["analysis"]), "META forward bitwise reusable with trained heads"
    assert not torch.equal(o_new_r["analysis"], o_new_m["analysis"]) and not torch.equal(o_old_r["analysis"], o_new_r["analysis"])  # the fix changes REAL only
    # gradients through META: bitwise equal; through REAL: nonzero in every encoder, A0 untouched (A0 is not part of U)
    g = torch.randn_like(xc, generator=torch.Generator().manual_seed(11))
    u_new.zero_grad(); u_old.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep, "META")["analysis"], g, w).backward(); balanced_loss(u_old(feats, xc, xc_phys, prep, "META")["analysis"], g, w).backward()
    assert all(torch.equal(pn.grad, po.grad) for (kn, pn), (ko, po) in zip(u_new.named_parameters(), u_old.named_parameters()) if pn.grad is not None)
    u_new.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep, "REAL")["analysis"], g, w).backward()
    for name in ("metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "head_surface", "head_upper"):
        assert sum(float(p.grad.abs().sum()) for p in u_new.get_submodule(name).parameters() if p.grad is not None) > 0, name
    # ∂L/∂y_phys per source (REAL): make the prepared measurement tensors leaf variables
    prep2 = _prep(u_new, seed=2)
    for s in X.SOURCES:
        if s == "metar":
            prep2[s].slot_values = prep2[s].slot_values.clone().requires_grad_(True)
        else:
            for v in prep2[s].values:
                prep2[s].values[v] = prep2[s].values[v].clone().requires_grad_(True)
    u_new.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep2, "REAL")["analysis"], g, w).backward()
    gy = {"metar": float(prep2["metar"].slot_values.grad.abs().sum()), "aircraft": sum(float(v.grad.abs().sum()) for v in prep2["aircraft"].values.values()), "drifter": sum(float(v.grad.abs().sum()) for v in prep2["drifter"].values.values())}
    assert all(v > 0 for v in gy.values()), gy
    # META: any finite change of the measurement values (incl. extreme) leaves outputs AND gradients bitwise unchanged; REAL responds
    obs2 = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in _raw_obs().items()}
    rng = np.random.default_rng(123)
    for s in obs2:
        for k in ("values", "slot_values"):
            if k in obs2[s]:
                if isinstance(obs2[s][k], dict):
                    for v_ in obs2[s][k]:
                        obs2[s][k][v_] = obs2[s][k][v_] * 7.0 + 123.0
                else:
                    a = obs2[s][k]; m_ = (a != 0); obs2[s][k] = np.where(m_, a * 7.0 + 123.0, a)
    prep_b = M.prepare_batch(obs2, "cpu", u_new.static_raw, u_new.q_unit)
    with torch.no_grad():
        m_b = u_new(feats, xc, xc_phys, prep_b, "META")["analysis"]; r_b = u_new(feats, xc, xc_phys, prep_b, "REAL")["analysis"]
    assert torch.equal(m_b, o_new_m["analysis"]) and not torch.equal(r_b, o_new_r["analysis"])
    u_new.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep_b, "META")["analysis"], g, w).backward()
    g2 = {k: p.grad.clone() for k, p in u_new.named_parameters() if p.grad is not None}
    u_new.zero_grad(); balanced_loss(u_new(feats, xc, xc_phys, prep, "META")["analysis"], g, w).backward()
    assert all(torch.equal(g2[k], p.grad) for k, p in u_new.named_parameters() if p.grad is not None)
    # extreme but finite measurement values pass the finite gate and still leave META bitwise unchanged
    obs3 = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in _raw_obs().items()}
    for s in obs3:
        for k in ("values", "slot_values"):
            if k in obs3[s]:
                if isinstance(obs3[s][k], dict):
                    for v_ in obs3[s][k]: obs3[s][k][v_] = np.full_like(obs3[s][k][v_], 1e4)
                else:
                    a = obs3[s][k]; obs3[s][k] = np.where(a != 0, 1e4, a)
    with torch.no_grad():
        assert torch.equal(u_new(feats, xc, xc_phys, M.prepare_batch(obs3, "cpu", u_new.static_raw, u_new.q_unit), "META")["analysis"], o_new_m["analysis"])
    # NaN / Inf still refused before the encoder (data STOP)
    for bad in (np.nan, np.inf):
        obs4 = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in _raw_obs().items()}; obs4["drifter"]["values"]["T2M"] = obs4["drifter"]["values"]["T2M"].astype(np.float32).copy(); obs4["drifter"]["values"]["T2M"][3] = bad
        with pytest.raises(ValueError, match="non-finite"):
            M.prepare_batch(obs4, "cpu", u_new.static_raw, u_new.q_unit)


_RAW = None


def _raw_obs():
    global _RAW
    if _RAW is None:
        _RAW = {"metar": _tokens("metar", *_points(300, 2), lambda n, k: np.full((n, k), 290.0) + np.random.default_rng(2).normal(0, 3, (n, k)), np.random.default_rng(2)),
                "aircraft": _tokens("aircraft", *_points(500, 3), lambda n, k: np.full((n, k), 250.0) + np.random.default_rng(3).normal(0, 10, (n, k)), np.random.default_rng(3)),
                "drifter": _tokens("drifter", *_points(120, 4), lambda n, k: np.full((n, k), 101500.0) + np.random.default_rng(4).normal(0, 800, (n, k)), np.random.default_rng(4))}
    return _RAW


# ---------------------------------------------------------------------------------------------- identity / contract / signature
def test_identity_contract_and_signature_guards():
    u = _model(42); old = fixref.load_pinned_model_module()
    xc = torch.from_numpy(_state()); feats = torch.randn(1, 14, 61, 120, 96, generator=torch.Generator().manual_seed(5)); prep = M.prepare_batch({}, "cpu", u.static_raw, u.q_unit)
    for mode in ("REAL", "META"):
        o = u(feats, xc, xc * 1.3 + 2.0, prep, mode); assert torch.equal(o["analysis"], xc) and torch.equal(o["obs_increment"], torch.zeros_like(xc)) and not o["any_observation"]
    from offgrid_da.research_v2.r1b import train as TR
    assert u.config["innovation_contract"] == X.R1BFIX["innovation_contract"]                                   # enters Trainer.signature() through model_config
    # the original (buggy) signature has no contract → a resume payload carrying it must be refused by the trainer's signature check
    ck = {"signature": {"model_config": {k: v for k, v in u.config.items() if k != "innovation_contract"}}}
    assert ck["signature"] != {"model_config": u.config}
    # base A0 contract unchanged
    assert X.A0_BEST[42]["sha256"] == "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3" and X.R1BFIX["old_meta_s42_best_sha256"].startswith("d10edc7b")
    assert old.ObsIncrement(torch.zeros(8, 121, 240, dtype=torch.float32), STATS_DOC, 42, np.zeros(82, np.float32), np.ones(82, np.float32)).METAR_IN == u.METAR_IN == 25 and u.ACARS_IN == 30 and u.DRIFTER_IN == 18


@pytest.mark.skipif(not torch.cuda.is_available(), reason="trainer signature / exact-resume test needs a pinned GPU (runs in the GPU regression)")
def test_trainer_signature_carries_contract_and_refuses_old_payload():
    import os
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("2", "3"):
        pytest.skip("pin GPU 2 or 3 to run the trainer-level test")
    from offgrid_da.research_v2.r1b import train as TR, data as D, binding as XB
    from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE
    import shutil as _sh
    if not (X.RUN_DIR / "b1/era5_shard_shas.json").exists() and (X.OLD_R1B_RUN_DIR / "b1/era5_shard_shas.json").exists():
        (X.RUN_DIR / "b1").mkdir(exist_ok=True); _sh.copy(X.OLD_R1B_RUN_DIR / "b1/era5_shard_shas.json", X.RUN_DIR / "b1/era5_shard_shas.json")   # stat-bound shard verification (bytes identical; mtime-checked)
    R = X.R; TR.enable_deterministic(); R.device_guard()
    out = Path("/tmp/opencode") / "r1b_fix_sig_test"; import shutil; shutil.rmtree(out, ignore_errors=True)
    OLD_STATS = X.OLD_R1B_RUN_DIR / "b1/obs_stats_s42.json"                                                                  # the locked s42 statistics live in the read-only original R1b run root
    if not OLD_STATS.exists():
        pytest.skip("the original R1b run root (locked observation statistics) is not available on this machine")
    tr = TR.Trainer("REAL", 42, out, guard=False, workers=0, trial=True, train_ids=TRAIN_SMOKE * 2, val_ids=EVAL_SMOKE[:1], verify_shards=False, obs_stats_path=OLD_STATS)
    assert tr.sig["model_config"]["innovation_contract"] == "unit_correct_v1" and tr.system.u_init_sha256
    tr.run(stop_after_steps=3); tr.save("probe.pt")
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False); assert ck["signature"]["model_config"]["innovation_contract"] == "unit_correct_v1"
    ck["signature"]["model_config"].pop("innovation_contract"); torch.save(ck, out / "old_style.pt")
    with pytest.raises(PermissionError):
        TR.Trainer("REAL", 42, out, guard=False, workers=0, trial=True, train_ids=TRAIN_SMOKE * 2, val_ids=EVAL_SMOKE[:1], verify_shards=False, obs_stats_path=OLD_STATS).resume(out / "old_style.pt")
    shutil.rmtree(out, ignore_errors=True)


# ---------------------------------------------------------------------------------------------- held-out station identity
def _metar_view_for_ids(valid, rows, stations):
    """A V1-style METAR view: ``station_id`` lists ONLY the stations of this cycle and ``station_idx`` is LOCAL to that list."""
    df = pd.DataFrame(rows).sort_values(["station_idx", "variable", "bin"], kind="stable").reset_index(drop=True); n = len(df)
    return {"schema_version": np.array("dataset_v1.metar_cycle/1"), "valid_time": np.array(pd.Timestamp(valid).isoformat()), "station_id": np.array(stations, dtype=object),
            "station_idx": df.station_idx.to_numpy(np.int32), "variable": df.variable.to_numpy(np.int8), "bin": df.bin.to_numpy(np.int8), "value": df.value.to_numpy(np.float64),
            "lat": df.lat.to_numpy(np.float32), "lon": df.lon.to_numpy(np.float32), "elev": df.elev.to_numpy(np.float32), "obs_s": df.obs_s.to_numpy(np.int64), "recv_s": df.recv_s.to_numpy(np.int64),
            "age_min": df.age_min.to_numpy(np.float32), "latency_min": df.latency_min.to_numpy(np.float32), "quality": df.quality.to_numpy(np.int8), "role": df.role.to_numpy(np.int8),
            "alias_excluded": df.alias_excluded.to_numpy(np.int8), "funnel": np.array(json.dumps({"status": "ok"})), "window_h": np.array(6), "latency_cutoff_min": np.array(30)}


def test_heldout_station_identity_local_index_bug_and_fix():
    tbl = OB.load_station_table(); assert tbl["n_heldout"] == X.R1BFIX["n_heldout_list"] and tbl["n_context"] == X.R1BFIX["n_context_list"] and tbl["sha256"] == X.R1BFIX["stations_csv_sha256"]
    held_names = sorted(n for n, r in tbl["role"].items() if r == "heldout"); ctx_names = sorted(n for n, r in tbl["role"].items() if r == "context")
    # cycle A: held-out stations [H0, H1] (local 0,1) + context [C0]; cycle B: held-out [H1] only (local 0 = H1 ≠ cycle A's local 0 = H0) + context [C1]
    def rows_for(valid, names_h, names_c):
        t0 = (pd.Timestamp(valid) - pd.Timestamp("2018-01-01T00:00:00")).total_seconds(); out = []; st = names_h + names_c
        for si, stn in enumerate(st):
            for var in (0, 2):
                out.append({"station_idx": si, "variable": var, "bin": 1, "value": 280.0 + var, "lat": 10.0 + si, "lon": 20.0 + si, "elev": 100.0, "obs_s": int(t0 - 600), "recv_s": int(t0 - 300),
                            "age_min": 10.0, "latency_min": 10.0, "quality": 2, "role": 1 if si < len(names_h) else 0, "alias_excluded": 0})
        return out, st
    vA, vB = "2021-01-05T00:00", "2021-01-06T00:00"
    rA, stA = rows_for(vA, held_names[:2], ctx_names[:1]); rB, stB = rows_for(vB, held_names[1:2], ctx_names[1:2])
    tA = OB.metar_tokens(_metar_view_for_ids(vA, rA, stA), vA, heldout=True); tB = OB.metar_tokens(_metar_view_for_ids(vB, rB, stB), vB, heldout=True)
    assert tA["n"] == 4 and tB["n"] == 2 and "station_name" in tA and "station_gid" in tA
    # ORIGINAL aggregation (per-cycle LOCAL station_idx): cycle A local 0 (H0) and cycle B local 0 (H1) are MERGED; A local 1 (H1) and B local 0 (H1) are SPLIT
    local_keys = {(c, int(s)) for c, t in (("A", tA), ("B", tB)) for s in t["station_idx"]}
    name_keys = {int(g) for t in (tA, tB) for g in t["station_gid"]}
    assert len(local_keys) == 3 and len(name_keys) == 2                                                      # 3 "stations" by local index, 2 real stations by name
    assert set(tA["station_name"]) == set(held_names[:2]) and set(tB["station_name"]) == {held_names[1]} and name_keys == {tbl["gid"][held_names[0]], tbl["gid"][held_names[1]]}
    assert all(tbl["role"][str(n)] == "heldout" for t in (tA, tB) for n in t["station_name"])                         # held-out names ⊆ the frozen list
    # the context path carries NO identity (names never enter the model path); the audit reads context names from the view's own table
    cA = OB.metar_tokens(_metar_view_for_ids(vA, rA, stA), vA, heldout=False); assert "station_name" not in cA and "station_gid" not in cA and cA["n"] == 2
    assert not (set(str(np.asarray(stA, dtype=object)[cA["station_idx"]])) & set(tA["station_name"])), "context ∩ held-out names = ∅ within a cycle"
    # per-cycle identity / time carried with the token table for the evaluator's cross-checks
    assert str(_metar_view_for_ids(vA, rA, stA)["valid_time"]) == str(pd.Timestamp(vA).isoformat())


def test_prepared_source_without_knn_keeps_the_physical_operator_identical():
    """Operator-only preparation (statistics audits) must not run the neighbour search and must give the same h_phys / h_norm."""
    lat, lon, p = _points(40, seed=9); rng = np.random.default_rng(9)
    toks = _tokens("aircraft", lat, lon, p, lambda n, k: np.full((n, k), 250.0), rng); u = _model(42); xc = torch.from_numpy(_state())
    full = M.PreparedSource("aircraft", toks, "cpu", u.static_raw, u.q_unit); part = M.PreparedSource("aircraft", toks, "cpu", u.static_raw, u.q_unit, knn=False)
    assert part.idx.shape == (M.Q, 0) and not part.has_any.any() and full.idx.shape == (M.Q, M.K_OF["aircraft"])
    for var in OB.ACARS_VARS:
        assert torch.equal(u._hxc_phys(xc, part)[var][0], u._hxc_phys(xc, full)[var][0]) and torch.equal(u._hxc(xc, part)[var][0], u._hxc(xc, full)[var][0])
    assert torch.equal(part.unit, full.unit) and torch.equal(part.land, full.land)


# ---------------------------------------------------------------------------------------------- resume protocol (RESUME_PLAN §2.4): pure CPU checks
def test_heldout_identity_accumulators_use_the_stable_gid_not_the_local_index():
    """Same local index → different stations across cycles; same station → different local indices: the gid-based accumulator sees 3 stations
    and 2 local positions (the original scorer's 5,150-'station' error), with the right per-station / per-local report counts."""
    import research_v2_r1b_fix_audit as A
    acc = A.heldout_accumulators(); rng = np.random.default_rng(0)
    def cyc(stations):
        n = len(stations); var = np.zeros(n, np.int64); val = rng.normal(290, 3, n); gids = np.asarray([g for g, _ in stations]); local = np.asarray([l for _, l in stations])
        A.heldout_accumulate(acc, var, val, gids, local, 0, {k: val + rng.normal(0, 1, n) for k in A.ARMS_H}, np.ones(n, bool))
    cyc([(10, 0), (11, 1)]); cyc([(12, 0), (10, 1)]); cyc([(11, 0)])
    s = A.heldout_summaries(acc, {"gid": {str(g): g for g in (10, 11, 12)}})
    assert s["n_stations_gid"] == 3 and s["n_local_idx"] == 2 and s["counts"]["T2M:nc"] == 5
    assert acc["station_acc"][(10, "T2M", "nc")][1] == 2 and acc["local_acc"][(0, "T2M", "nc")][1] == 3 and s["names_by_var"]["T2M"] == ["10", "11", "12"]


def test_resume_budget_never_lends_the_f3_allowance(monkeypatch, tmp_path):
    """stage remaining = min(cap − used, 6 h − used − reserved later stages): F1 / F2 over-use shrinks their own allowance first; F3 is borrowed by
    nobody; the historical seconds are counted exactly (never rounded)."""
    from offgrid_da.research_v2.r1b import common as C
    run = tmp_path / "run"; run.mkdir(); monkeypatch.setattr(C, "RUN_DIR", run); monkeypatch.setattr(C, "RUN_ID", "unit")
    auth = {"authorized_at": "2026-12-25T20:00:00", "historical_gpu_seconds": {"total": 1912.1}}
    monkeypatch.setattr(C, "resume_authorization", lambda require=True: auth)
    def ev(stage, s, at):
        return {"at": at, "event": "inference", "stage": stage, "gpu_seconds": s}
    events = [ev("F0-regression", 1061.3, "2026-12-25T15:33:00"), ev("F1-x", 850.8, "2026-12-25T18:22:00")]
    monkeypatch.setattr(C, "ledger_events", lambda: list(events))
    b = C.resume_budget(); caps = C.RESUME["budget_gpu_seconds"]
    assert abs(b["historical_seconds"] - 1912.1) < 1e-9 and b["remaining"] == {"F1": 720.0, "F2": 17100.0, "F3": 1800.0}
    events.append(ev("F1-smoke", 700.0, "2026-12-25T20:10:00")); b = C.resume_budget()
    assert abs(b["remaining"]["F1"] - 20.0) < 1e-9 and b["remaining"]["F2"] == 17100.0 and b["remaining"]["F3"] == 1800.0          # F3 untouched by F1 use
    events.append(ev("F2-train-segment-REAL-s42", 18000.0, "2026-12-26T00:00:00")); b = C.resume_budget()
    assert b["remaining"]["F2"] <= 0 and abs(b["remaining"]["F3"] - (caps["total"] - 1912.1 - 700.0 - 18000.0)) < 1e-6 and b["remaining"]["F3"] < 1800.0   # F2 over-use → total caps F3 too (never lent), F2 itself negative
    with pytest.raises(PermissionError):
        C.check_resume_budget("F3", 1000.0)          # more than the 987.9 s the 6 h leaves for F3 → refused before the GPU is reserved


def test_resume_02_caps_come_from_the_authorization_and_the_f1_counter_never_resets(monkeypatch, tmp_path):
    """FINAL_RESUME_PLAN: from the resume_02 authorisation the F1 allowance is 900 s FROM NOW on top of resume_01's exact used seconds,
    counted from the FIRST authorisation's boundary; F2 16,200 / F3 1,800 / total 21,600; a re-issue with the same boundary changes nothing."""
    from offgrid_da.research_v2.r1b import common as C
    run = tmp_path / "run"; run.mkdir(); monkeypatch.setattr(C, "RUN_DIR", run); monkeypatch.setattr(C, "RUN_ID", "unit")
    auth = {"authorized_at": "2026-12-25T23:30:00", "accounting_since": "2026-12-25T21:46:13", "historical_gpu_seconds": {"total": 1912.1}, "resume_id": "resume_02",
            "resume_02": {"resume_01_used_seconds_at_stop": 378.3}, "caps": {"F1": 378.3 + 900.0, "F2": 16200.0, "F3": 1800.0, "total": 21600.0}}
    monkeypatch.setattr(C, "resume_authorization", lambda require=True: dict(auth))
    def ev(stage, s, at):
        return {"at": at, "event": "inference", "stage": stage, "gpu_seconds": s}
    events = [ev("F0-regression", 1061.3, "2026-12-25T15:33:00"), ev("F1-attempt", 850.8, "2026-12-25T18:22:00"), ev("F1-smoke", 49.3, "2026-12-25T21:47:00"), ev("F1-smoke", 15.0, "2026-12-25T22:02:00"), ev("F1-smoke", 314.0, "2026-12-25T22:10:00")]
    monkeypatch.setattr(C, "ledger_events", lambda: list(events))
    b = C.resume_budget()
    assert abs(b["used_seconds"]["F1"] - 378.3) < 1e-9 and abs(b["remaining"]["F1"] - 900.0) < 1e-9 and b["remaining"]["F2"] == 16200.0 and b["remaining"]["F3"] == 1800.0
    assert abs(b["remaining_total"] - (21600.0 - 2290.4)) < 1e-6 and abs(b["historical_seconds"] - 1912.1) < 1e-9
    monkeypatch.setattr(C, "resume_authorization", lambda require=True: dict(auth, authorized_at="2026-12-26T10:00:00", revision=5))   # a later re-issue: same boundary
    b2 = C.resume_budget(); assert abs(b2["remaining"]["F1"] - 900.0) < 1e-9
    events.append(ev("F1-replay", 300.0, "2026-12-25T23:40:00")); b3 = C.resume_budget()
    assert abs(b3["remaining"]["F1"] - 600.0) < 1e-9 and abs(b3["remaining"]["F3"] - 1800.0) < 1e-9                       # F3 is never borrowed by F1 use
    with pytest.raises(PermissionError):
        C.check_resume_budget("F1", 700.0)


def test_hang_guard_fires_inside_the_window_ledgers_a_diagnostic_and_kills_the_process_group(tmp_path):
    """Engineering fix 3 diagnostics: a span without heartbeat for ``seconds`` → stacks dumped, GPU seconds ledgered as a HANG (diagnostic, not a
    science verdict), process group killed — so a hang never occupies the card silently (the 22:05 hang cost 314 s)."""
    import os as _os, subprocess, time as _t
    root = tmp_path / "root"; run = root / "unit"; run.mkdir(parents=True)
    code = r'''
import sys, time, os; sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from offgrid_da.research_v2.r1b import common as X
import research_v2_r1b_fix_audit as A
hg = A.HangGuard(1.0, "unit: fake hang", "unit", X.RUN_DIR / "logs/hang_unit.trace").__enter__()
time.sleep(30)
'''
    env = {**_os.environ, "CUDA_VISIBLE_DEVICES": "", "OFFGRID_DA_R1B_RUN_ID": "unit", "OFFGRID_DA_R1B_HDD_ROOT": str(root)}
    t = _t.time(); r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60, start_new_session=True); dt = _t.time() - t
    assert r.returncode == -9 and dt < 10, (r.returncode, dt, r.stderr[-300:])
    led = [json.loads(l) for l in (run / "ledger/events.jsonl").read_text().splitlines() if l.strip()]
    hang = [e for e in led if str(e.get("stage", "")).endswith("-HANG")]
    assert len(hang) == 1 and hang[0]["ok"] is False and "diagnostic" in hang[0]["note"] and "HANG" in hang[0]["error"]
    assert (run / "logs/hang_unit.trace").exists() and "HANG unit: fake hang" in (run / "logs/hang_unit.trace").read_text() and "Thread" in (run / "logs/hang_unit.trace").read_text()


def _replay_rec(cycles, resumed, whole_pass, per_cycle=None, verdict="META_REUSE_VERIFIED", smoke=False, limit=None, seconds=None):
    return {"verdict": verdict, "smoke": smoke, "limit": limit, "full_replay_2021": {"cycles": cycles, "resumed_cycles_from_partial": resumed, "seconds": seconds, "seconds_per_cycle": per_cycle if per_cycle is not None else whole_pass, "seconds_per_cycle_whole_pass": whole_pass}}


def test_bench_cost_inputs_must_be_measured_and_representative(monkeypatch, tmp_path):
    """Engineering fix 4 (resume_02 stop: two ``None`` cost inputs raised after the 128 steps).  Validation cost = the COMPLETE FRESH replay's per-cycle time;
    the final record resumed from the per-cycle partials (residual wall ÷ 1,460 → under-estimate), a 3-cycle smoke, a failed verdict and non-finite values
    are refused.  F3 cost: the 3-cycle resume_01 stand-in is start-up dominated (not comparable) → the four-arm entry is probed; the two-point steady state
    is derived, not guessed.  Unmeasured defaults / anchors / guesses never reach the projection."""
    import research_v2_r1b_fix_audit as A
    fresh = _replay_rec(1460, 0, 0.1508, seconds=220.2)
    assert A.fresh_replay_timing(fresh, 1460) == (True, 0.1508)
    resumed = _replay_rec(1460, 1460, 0.0702, per_cycle=102.5296)                                     # the resume_02 final record: residual accumulation only
    assert A.fresh_replay_timing(resumed, 1460)[0] is False                                           # counter-example: the under-estimate
    assert A.fresh_replay_timing(_replay_rec(3, 0, 2.1477, smoke=True), 1460)[0] is False                # smoke
    assert A.fresh_replay_timing(_replay_rec(1460, 0, 0.1508, verdict="META_REUSE_FAILED"), 1460)[0] is False
    assert A.fresh_replay_timing(_replay_rec(1460, 0, float("nan")), 1460)[0] is False
    assert A.fresh_replay_timing(_replay_rec(1460, 0, 0.1508, limit=3), 1460)[0] is False
    # the resolved replay cost: evidence record + fresh timing source (files), with the under-estimating record explicitly listed as not used
    d = tmp_path / "f1"; (d / "run1_replay_double_count").mkdir(parents=True); fresh_rel = A.FRESH_REPLAY_TIMING.split("/", 1)[1]
    ev = {**fresh, "ok": True, "full_replay_2021": {**fresh["full_replay_2021"], "score_matches": True, "score_META_ema": 0.913}}
    (d / "meta_reuse.json").write_text(json.dumps({**resumed, "ok": True, "full_replay_2021": {**resumed["full_replay_2021"], "score_matches": True, "score_META_ema": 0.913}}))
    (d / fresh_rel).write_text(json.dumps({**fresh, "git_head": "g"})); monkeypatch.setattr(A, "f1_dir", lambda: d); monkeypatch.setattr(X, "RUN_DIR", tmp_path)
    monkeypatch.setattr(X, "ledger_events", lambda: [{"stage": "F1-replay", "git_head": "g", "ok": False, "gpu_seconds": 236.0}, {"stage": "F1-replay", "git_head": "g", "ok": False, "gpu_seconds": 3.1}])
    rc = A.replay_cost_input()
    assert rc["ok"] and rc["seconds_per_cycle"] == 0.1508 and rc["timing_source"]["ledger_whole_process_wall_s_of_that_run"] == 236.0 and rc["not_used"]["f1/meta_reuse.json (final record, resumed 1460 from partials)"] == 0.0702
    (d / fresh_rel).write_text(json.dumps(resumed))
    with pytest.raises(PermissionError):
        A.replay_cost_input()                                                                          # no fresh timing → refused before the GPU is occupied
    # F3 stand-in comparability and the measured-cost rule
    assert A.f3_standin_usable({"stand_in": True, "cycles": 3, "seconds_per_cycle": 3.4667})[0] is False  # the resume_01 record: 3 cycles, start-up dominated
    assert A.f3_standin_usable({"stand_in": True, "cycles": 60, "seconds_per_cycle": 0.31}) == (True, 0.31)
    assert A.f3_standin_usable({"stand_in": False, "cycles": 60, "seconds_per_cycle": 0.31})[0] is False
    assert A.measured_cost((37.0 - 17.0) / (48 - 24), "F3") == pytest.approx(20.0 / 24.0)                    # two-point steady state from T(24) = 17 s, T(48) = 37 s
    for bad in (None, 0.0, -1.0, float("inf"), float("nan"), True, "0.5"):
        with pytest.raises(PermissionError):
            A.measured_cost(bad, "x")


def test_resume_03_authorisation_two_states_and_inherited_counter(tmp_path):
    """resume_03 (GPU_FINAL_EXECUTION_PLAN §2.1): the rev5 authorisation inherits rev4's caps verbatim — the F1 counter is never reset (used ≥ resume_02's
    exact used at its stop; cap = resume_01 used + 900); the resume_02 block is archived, fix #4 is sha-bound; ``diagnostic`` carries NO consistency
    claim and never authorises close / F2 / F3; ``formal`` needs the PASS record.  Counter-examples: a raised / reset cap, an under-reported resume_02
    use, an unknown mode, a PASS claim inside the diagnostic state."""
    from offgrid_da.research_v2.r1b import common as C
    run = tmp_path / "run"; d3 = run / C.RESUME3["dir"]; d3.mkdir(parents=True); (d3 / "BLOCKED_F1.archived").write_text("x"); (d3 / "resume_02_evidence.json").write_text("{}")
    (d3 / C.RESUME3["engineering_fix_record"]).write_text("fix 4"); fix_sha = C.R.sha256_file(d3 / C.RESUME3["engineering_fix_record"])
    caps = {"F1": 378.3 + 900.0, "F2": 16200.0, "F3": 1800.0, "total": 21600.0}
    a = {"resume_id": "resume_03", "mode": "diagnostic", "consistency": None, "caps": dict(caps), "resume_02": {"resume_01_used_seconds_at_stop": 378.3},
         "resume_03": {"resume_02_used_seconds_at_stop": 530.1, "rev4_caps": dict(caps), "engineering_fix_4_sha256": fix_sha}}
    chk = C.resume3_checks(a, 378.3 + 530.1, {}, run)
    assert all(v is True for v in chk.values()), chk                                                      # 908.4 s used of the 1,278.3 s cap → 369.9 s left, nothing reset
    assert C.resume3_checks({**a, "mode": "formal"}, 908.4, {"status": "PASS"}, run)["resume3_diagnostic_makes_no_pass_claim"] is True
    assert C.resume3_checks(a, 908.4, {"status": "PASS"}, run)["resume3_diagnostic_makes_no_pass_claim"] is False     # a PASS claim inside the diagnostic state
    assert C.resume3_checks({**a, "mode": "trial"}, 908.4, {}, run)["resume3_authorization_mode_known"] is False
    raised = {**a, "caps": {**caps, "F1": caps["F1"] + 369.9}}; assert C.resume3_checks(raised, 908.4, {}, run)["resume3_f1_counter_inherited_never_reset"] is False   # counter-example: adding the balance to the cap
    assert C.resume3_checks(a, 400.0, {}, run)["resume3_f1_counter_inherited_never_reset"] is False                 # counter-example: under-reporting resume_02's use
    assert C.resume3_checks({**a, "resume_03": {**a["resume_03"], "engineering_fix_4_sha256": "0" * 64}}, 908.4, {}, run)["resume3_engineering_fix_4_record_bound"] is False
    (run / "BLOCKED_F1").write_text("still active"); assert C.resume3_checks(a, 908.4, {}, run)["resume3_resume_02_block_archived_not_deleted"] is False
    (run / "BLOCKED_F1").unlink()
    with pytest.raises(PermissionError):
        C.require_formal_authorization(a, "F2 REAL s42 retraining")
    C.require_formal_authorization({**a, "mode": "formal"}, "F2 REAL s42 retraining")
    C.require_formal_authorization({"resume_id": "resume_02"}, "F2 (rev ≤ 4 carry no mode → formal)")


def test_strata_t2m_rmse_pools_channel_2_and_the_two_d_index_is_a_counter_example():
    """Engineering fix #5 (rev6; the resume_03 stop): ``fin['strata_sse'][sk][k]`` is the POOLED (82,) SSE of a stratum, not (cycles, 82).  The T2M RMSE is
    sqrt(SSE[MT.IDX['2t']] / stratum denominator); it must equal the RMSE obtained by pooling the per-cycle channel-2 SSE independently (plan §2, two
    paths).  The former ``[:, 2]`` raises IndexError on the real shape (counter-example) and would silently mis-read a (cycles, 82) array if reshaped."""
    import research_v2_r1b_fix_resume as RS
    from offgrid_da.research_v2 import metrics as MT
    assert MT.IDX["2t"] == 2
    rng = np.random.default_rng(0); cyc = rng.uniform(0.1, 5.0, size=(37, 82)); den = 2.5e5
    fin = {"strata_sse": {"land": {"REAL_ema": cyc.sum(0).tolist(), "nc": (cyc * 1.1).sum(0).tolist()}}, "strata_den": {"land": den}}
    per = [{"strata": {"land": {"REAL_ema": c.tolist(), "nc": (c * 1.1).tolist()}}} for c in cyc]
    for k in ("REAL_ema", "nc"):
        direct = RS.strata_t2m_rmse_from_pooled_sse(fin, "land", k); pooled = float(np.sqrt(sum(r["strata"]["land"][k][2] for r in per) / den))
        assert direct == pooled and abs(direct - float(np.sqrt(cyc[:, 2].sum() * (1.1 if k == "nc" else 1.0) / den))) < 1e-12
    with pytest.raises(IndexError):
        float(np.sqrt(np.asarray(fin["strata_sse"]["land"]["REAL_ema"])[:, 2].sum() / den))          # the L272 counter-example
    v = RS.verify_strata_pooling(fin, per); assert v["ok"] and v["max_abs_sse_diff"] == 0.0 and v["max_rel_rmse_diff"] == 0.0
    bad = json.loads(json.dumps(fin)); bad["strata_sse"]["land"]["REAL_ema"][5] += 1.0                        # a tampered accumulation is caught
    assert RS.verify_strata_pooling(bad, per)["ok"] is False
    wrong_shape = {"strata_sse": {"land": {"REAL_ema": cyc.tolist()}}, "strata_den": {"land": den}}                 # (cycles, 82) is NOT the contract
    assert RS.verify_strata_pooling(wrong_shape, per)["ok"] is False
    with pytest.raises(ValueError):
        RS.strata_t2m_rmse_from_pooled_sse(wrong_shape, "land", "REAL_ema")
    assert RS.verify_strata_pooling({"strata_sse": {"land": fin["strata_sse"]["land"]}, "strata_den": {"land": 0.0}}, per)["ok"] is False   # non-positive denominator refused


def test_rev6_decision_only_authorisation_inherits_rev5_and_refuses_gpu(tmp_path, monkeypatch):
    """rev6 (REV6_DECISION_CLOSEOUT_PLAN §3): the caps are rev5's verbatim, the L272 block is archived (not deleted) with its exact error, rev5 + the original
    F1 certificate are preserved byte-for-byte, zero GPU seconds may be added after the authorisation, every GPU entry is refused, and the F1 certificate is
    verified through a successor binding (original ready → rev5; rev6 → the same evidence) — never re-issued."""
    from offgrid_da.research_v2.r1b import common as C
    import research_v2_r1b_fix_resume as RS
    run = tmp_path / "run"; d6 = run / C.RESUME6["dir"]; d6.mkdir(parents=True); (run / "f1").mkdir()
    (d6 / "BLOCKED_F3.archived").write_text("2026-12-26T06:06:00 decide crashed at line 272 (strata export) → IndexError"); (d6 / C.RESUME6["fix_record"]).write_text("fix 5")
    (d6 / "authorization_resume_03_rev5_formal.json").write_text('{"revision": 5, "resume_id": "resume_03", "mode": "formal"}')
    (run / "f1/evidence.json").write_text('{"ok": true}'); (run / "f1/ready.json").write_text(json.dumps({"ok": True, "resume_authorization_sha256": C.R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json"), "evidence_sha256": {"evidence.json": C.R.sha256_file(run / "f1/evidence.json")}}))
    shutil.copy2(run / "f1/ready.json", d6 / "ready_rev5_original.json")
    caps = {"F1": 378.3 + 900.0, "F2": 16200.0, "F3": 1800.0, "total": 21600.0}
    events = [{"at": "2026-12-26T05:55:03", "event": "inference", "stage": "F2-train-segment-REAL-s42", "gpu_seconds": 15200.7}]
    monkeypatch.setattr(C, "ledger_events", lambda: list(events))
    a = {"resume_id": "resume_06", "mode": "formal", "scope": C.RESUME6["scope"], "revision": 6, "resume_02": {"resume_01_used_seconds_at_stop": 378.3},
         "resume_06": {"caps_inherited": dict(caps), "spent_seconds_at_rev6": {"total": 15200.7}, "gpu_seconds_added_by_rev6": 0.0, "rev5_authorization_sha256": C.R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json"), "rev5_ready_sha256": C.R.sha256_file(run / "f1/ready.json"), "fix_5_sha256": C.R.sha256_file(d6 / C.RESUME6["fix_record"])},
         "caps": dict(caps), "historical_evidence": {"files": {"f1/evidence.json": C.R.sha256_file(run / "f1/evidence.json"), "f1/ready.json": C.R.sha256_file(run / "f1/ready.json")}}}
    chk = C.resume6_checks(a, run); file_checks = {k: v for k, v in chk.items() if k != "resume6_plan"}
    assert all(v is True for k, v in file_checks.items()), file_checks                                                     # plan check needs the real repo (covered by the gate)
    assert C.resume6_checks({**a, "scope": "full"}, run)["resume6_scope_decision_only_formal"] is False
    assert C.resume6_checks({**a, "caps": {**caps, "F2": caps["F2"] + 1.0}}, run)["resume6_caps_inherited_from_rev5"] is False   # counter-example: a raised cap
    assert C.resume6_checks({**a, "resume_06": {**a["resume_06"], "gpu_seconds_added_by_rev6": 0.1}}, run)["resume6_no_gpu_seconds_added"] is False
    events.append({"at": "2026-12-26T10:00:00", "event": "inference", "stage": "F3-final-s42", "gpu_seconds": 1.0})
    assert C.resume6_checks(a, run)["resume6_no_gpu_seconds_added"] is False                                                   # counter-example: any GPU second after rev6
    events.pop()
    (run / "BLOCKED_F3").write_text("still active"); assert C.resume6_checks(a, run)["resume6_block_f3_archived_not_deleted"] is False; (run / "BLOCKED_F3").unlink()
    (d6 / "BLOCKED_F3.archived").write_text("some other stop"); assert C.resume6_checks(a, run)["resume6_block_f3_archived_not_deleted"] is False          # not the L272 stop
    (d6 / "BLOCKED_F3.archived").write_text("2026-12-26T06:06:00 decide crashed at line 272 (strata export) → IndexError")
    (run / "f1/evidence.json").write_text('{"ok": false}'); assert C.resume6_checks(a, run)["resume6_original_ready_preserved"] is True                                      # the certificate itself is intact
    (run / "f1/evidence.json").write_text('{"ok": true}')
    monkeypatch.setattr(C, "RUN_DIR", run)
    bound, detail = C.ready_binding_rev6(a); assert bound is True and detail["inherited_not_rerun"] and detail["original_ready_bound_to_rev5_authorisation"]
    assert C.ready_binding_rev6({**a, "historical_evidence": {}})[0] is False                                                   # rev6 must bind the same evidence
    (run / "f1/evidence.json").write_text('{"ok": false}'); assert C.ready_binding_rev6(a)[0] is False                            # a changed evidence file breaks the chain
    (run / "f1/evidence.json").write_text('{"ok": true}')
    rev5 = {"resume_id": "resume_03", "mode": "formal"}
    with pytest.raises(PermissionError):
        C.refuse_decision_scope(a, "F3 final scoring (GPU)")
    with pytest.raises(PermissionError):
        C.refuse_decision_scope({**a, "scope": "full"}, "F2 training")                                                        # the resume id alone already refuses
    C.refuse_decision_scope(rev5, "F3 final scoring (GPU)")                                                                   # rev5 is untouched
    C.require_formal_authorization(a, "F3 decision")
