"""Research V2 · R1b · B2 — the observation-increment branch: KNN reconciliation against a brute-force reference, the torch operator
against ``dataset_v1.operator``, zero-head / empty-source bitwise identity, META value-invariance vs REAL value response, gradient
flow into all three encoders, determinism, save / reload (plan §3.2).  Synthetic tensors only (CPU); the real-root invariants and
timing are exercised by ``scripts/research_v2_r1b_smoke.py`` on GPU 2 / 3.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.dataset_v1.operator import state_equiv, PRESSURE as NP_PRESSURE  # noqa: E402
from offgrid_da.models.nc_static import torch_flatten_state  # noqa: E402

torch.set_num_threads(4)


# ---------------------------------------------------------------------------------------------- synthetic fixtures
def _stats(seed=0):
    rng = np.random.default_rng(seed); keys = {}
    for src, vars_ in (("metar", ("T2M", "U10", "V10", "Td", "MSLP")), ("aircraft", ("T", "U", "V")), ("drifter", ("T2M", "MSLP"))):
        for v in vars_:
            supp = OB.SUPPORTED[(src, v)]
            keys[f"{src}/{v}"] = {"y": {"n": 1000, "mean": float(rng.normal(280, 10)), "std": float(rng.uniform(1, 5))}, "d": {"n": 1000 if supp else 0, "mean": float(rng.normal(0, 0.1)) if supp else 0.0, "std": float(rng.uniform(1, 4)) if supp else 1.0},
                                  "supported": supp, "innovation_valid": supp}
    body = {"schema": "research_v2_r1b.obs_stats/1", "seed": 42, "keys": keys}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def _static(seed=1):
    rng = np.random.default_rng(seed); s = rng.uniform(0, 1, (8, 121, 240)).astype(np.float32); s[1] = rng.uniform(0, 3000, (121, 240)).astype(np.float32); return s


def _tokens(src, n, seed=2):
    rng = np.random.default_rng(seed); lat = rng.uniform(-88, 88, n); lon = rng.uniform(0, 359, n); t0 = 0.0
    age = rng.uniform(0.05, 5.9, n).astype(np.float32); lat_min = rng.uniform(-5, 60, n).astype(np.float32)
    base = {"source": src, "n": n, "status": "ok", "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "age_h": age, "latency_min": lat_min, "funnel_summary": {}}
    if src == "metar":
        var = rng.integers(0, 5, n).astype(np.int8); mask = rng.uniform(size=(n, 6)) > 0.3; mask[:, 5] = True
        vals = np.where(mask, rng.normal(280, 10, (n, 6)), 0.0)
        return {**base, "variable": var, "elev_m": rng.uniform(0, 2000, n).astype(np.float32), "slot_mask": mask, "slot_age_h": rng.uniform(0.05, 5.9, (n, 6)).astype(np.float32) * mask,
                "slot_latency_min": rng.uniform(-5, 60, (n, 6)).astype(np.float32), "slot_values": vals, "age_h": age, "value": vals[:, 5], "latest_slot": np.full(n, 5, np.int8)}
    if src == "aircraft":
        p = rng.choice([150.0, 200.0, 250.0, 300.0, 500.0, 850.0, 1000.0, 1020.0], n).astype(np.float32)
        masks = {v: rng.uniform(size=n) > 0.1 for v in ("T", "U", "V")}; values = {v: np.where(masks[v], rng.normal(0, 10, n), 0.0).astype(np.float32) for v in ("T", "U", "V")}
        return {**base, "p_hpa": p, "p_source_code": rng.integers(0, 5, n).astype(np.int8), "p_gt_1000": p > 1000.0, "ialt_m": rng.uniform(1000, 12000, n).astype(np.float32), "masks": masks, "values": values}
    masks = {v: rng.uniform(size=n) > 0.1 for v in ("T2M", "MSLP")}; values = {v: np.where(masks[v], rng.normal(1e5 if v == "MSLP" else 290, 1000 if v == "MSLP" else 5, n), 0.0).astype(np.float32) for v in ("T2M", "MSLP")}
    return {**base, "elev_m": np.zeros(n, np.float32), "masks": masks, "values": values}


def _obs(seed=2, n_metar=300, n_acars=500, n_drifter=120):
    return {"metar": _tokens("metar", n_metar, seed), "aircraft": _tokens("aircraft", n_acars, seed + 1), "drifter": _tokens("drifter", n_drifter, seed + 2)}


def _model(seed=42, stats=None):
    st = stats or _stats(); mean = np.zeros(82, np.float32); std = np.ones(82, np.float32)
    return M.ObsIncrement(_static(), st, seed, mean, std), mean, std


def _inputs(seed=3):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(1, 14, 61, 120, 96, generator=g); xc = torch.randn(1, 82, 121, 240, generator=g) * 0.1
    return feats, xc, xc.clone()


# ---------------------------------------------------------------------------------------------- KNN vs brute force
def _brute_knn(q_unit, t_unit, k, radius_km):
    dot = (q_unit.double()[:, None, :] * t_unit.double()[None, :, :]).sum(-1)
    dist = M.EARTH_RADIUS_KM * np.arccos(np.clip(dot.numpy(), -1, 1)); N = t_unit.shape[0]
    idx = np.zeros((q_unit.shape[0], k), np.int64); d_out = np.full((q_unit.shape[0], k), np.inf); valid = np.zeros((q_unit.shape[0], k), bool)
    key = dot.numpy() - np.arange(N)[None, :] * M.TIE_EPS
    for i in range(q_unit.shape[0]):
        order = np.argsort(-key[i], kind="stable")                                               # same rule as the branch: key = dot − idx·ε (near-ties toward the lower index)
        sel = [j for j in order[:k] if dist[i, j] <= radius_km]
        idx[i, :len(sel)] = sel; d_out[i, :len(sel)] = dist[i, sel]; valid[i, :len(sel)] = True
    return torch.as_tensor(idx), torch.as_tensor(d_out), torch.as_tensor(valid)


@pytest.mark.parametrize("chunk", [256, 7, 7320])
def test_knn_matches_brute_force_including_poles_seam_and_chunk_boundaries(chunk, monkeypatch):
    monkeypatch.setattr(M, "Q_CHUNK", chunk)
    qlat, qlon = M.patch_centres(); q = M.unit_vectors(qlat.ravel(), qlon.ravel())
    rng = np.random.default_rng(5); lat = np.concatenate([rng.uniform(-90, 90, 900), [89.99, -89.99, -90.0, 89.25, 0.0, 0.0]]); lon = np.concatenate([rng.uniform(0, 360, 900), [0.0, 359.999, 10.0, 0.75, 0.75, 359.9999]])
    t = M.unit_vectors(lat, lon)
    idx, dist, valid = M.knn_chunked(q, t, 48, chunk=chunk); bidx, bdist, bvalid = _brute_knn(q, t, 48, M.RADIUS_KM)
    assert torch.equal(idx, bidx) and torch.equal(valid, bvalid) and torch.allclose(dist[valid], bdist[valid], rtol=0, atol=1e-9)
    # the south-pole query row (lat −90) has the −89.99 / −90 points as neighbours; the seam column has the 359.999 / 0.0 points
    pole_row = torch.as_tensor(qlat.ravel() == -90.0); assert valid[pole_row].any()
    seam_col = torch.as_tensor((qlon.ravel() < 1.0) & (qlat.ravel() == qlat[30, 40])); assert valid[seam_col].any()
    # empty source and fewer tokens than k
    e = M.knn_chunked(q, torch.zeros(0, 3, dtype=torch.float64), 48); assert e[0].shape == (M.Q, 0) and e[1].shape == (M.Q, 0)
    few = M.knn_chunked(q, t[:10], 48); assert few[0].shape == (M.Q, 48) and few[2].sum() <= 10 * M.Q and (few[1][:, 10:] == float("inf")).all()


def test_distance_bias_feature_and_radius():
    qlat, qlon = M.patch_centres(); q = M.unit_vectors(qlat.ravel(), qlon.ravel())
    t = M.unit_vectors(np.array([qlat[30, 40]]), np.array([qlon[30, 40]]))
    _, dist, valid = M.knn_chunked(q, t, 1)
    i = 30 * 120 + 40; assert valid[i, 0] and dist[i, 0] < 1e-3                                                  # own position: arccos precision near 1 (≈ 0.1 m)
    far = M.unit_vectors(np.array([-(qlat[30, 40])]), np.array([qlon[30, 40] + 180.0]))
    _, d2, v2 = M.knn_chunked(q, far, 1); assert not v2[i, 0] and torch.isinf(d2[i, 0])                        # antipode: outside the radius


# ---------------------------------------------------------------------------------------------- operator vs numpy
def test_points_operator_matches_dataset_v1_operator():
    rng = np.random.default_rng(7); state = rng.normal(0, 1, (1, 82, 121, 240)).astype(np.float64)
    lat = np.concatenate([rng.uniform(-89, 89, 200), [90.0, -90.0, 45.0, 45.0]]); lon = np.concatenate([rng.uniform(0, 360, 200), [0.0, 123.4, 359.999, 0.0]])
    p = np.concatenate([rng.uniform(60, 1040, 200), [500.0, 850.0, 1020.0, 1100.0]])                       # includes clamped (1000, 1050] and invalid (> 1050)
    pts = M.Points(lat, lon, p)
    ref = state_equiv(state[0], "aircraft", lat, lon, p, mode="logp", surface_clamp_hpa=M.SURFACE_CLAMP_HPA)
    for var in ("T", "U", "V"):
        v, ok_ac, cl = pts.level(torch.as_tensor(state), M.LEVEL_CH[{"T": "t", "U": "u", "V": "v"}[var]])
        np.testing.assert_allclose(v[0].numpy()[ok_ac[0].numpy()], ref[var]["value"][ref[var]["valid"]], rtol=1e-12, atol=1e-12)   # identical where valid (numpy gives NaN where invalid; the branch masks)
        assert np.array_equal(ok_ac[0].numpy(), ref[var]["valid"]); assert np.array_equal(cl[0].numpy(), ref[var]["clamped"])
    ref_m = state_equiv(state[0], "metar", lat, lon, mode="logp")
    for var, ch in M.SURF_CH.items():
        v, ok = pts.surface(torch.as_tensor(state), ch); np.testing.assert_allclose(v[0].numpy()[ok[0].numpy()], ref_m[var]["value"][ref_m[var]["valid"]], rtol=1e-12, atol=1e-12); assert np.array_equal(ok[0].numpy(), ref_m[var]["valid"])
    # float32 path: close to the float64 reference
    v32, ok32, _ = pts.level(torch.as_tensor(state.astype(np.float32)), M.LEVEL_CH["t"])
    np.testing.assert_allclose(v32[0].double().numpy()[ok32[0].numpy()], ref["T"]["value"][ref["T"]["valid"]], rtol=1e-5, atol=1e-5)
    assert not ok_ac[0].numpy()[-1] and ok_ac[0].numpy()[-2] and cl[0].numpy()[-2] and not cl[0].numpy()[-1]   # 1100 hPa invalid; 1020 hPa clamped


# ---------------------------------------------------------------------------------------------- invariants of the branch
def test_zero_head_identity_and_layout():
    model, mean, std = _model(); feats, xc, xc_phys = _inputs(); prep = M.prepare_batch(_obs(), "cpu", model.static_raw, model.q_unit)
    out = model(feats, xc, xc_phys, prep, "REAL")
    assert torch.equal(out["obs_increment"], torch.zeros_like(xc)) and torch.equal(out["analysis"], xc) and torch.equal(out["nc_analysis"], xc)
    assert out["any_observation"] and out["has_any_patch"].float().mean() > 0.3
    # after a few steps the head writes a real increment; the layout equals the OutputHeads layout (checked via torch_flatten_state round trip)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2); target = torch.randn_like(xc)
    for _ in range(3):
        opt.zero_grad(); loss = (model(feats, xc, xc_phys, prep, "REAL")["analysis"] - target).square().mean(); loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()); opt.step()
    out = model(feats, xc, xc_phys, prep, "REAL")
    assert out["obs_increment"].abs().max() > 0 and not torch.equal(out["analysis"], xc)
    assert torch.equal(out["analysis"], xc + out["obs_increment"]) or torch.allclose(out["analysis"], xc + out["obs_increment"])
    # patches without any neighbour are exactly the NC output
    nom = (~out["has_any_patch"]).view(61, 120)
    if nom.any():
        cells = nom[:, None, :, None].expand(61, 2, 120, 2).reshape(122, 240)[:121]                      # the 2×2 cells of every neighbour-less patch
        assert torch.equal(out["obs_increment"][0][:, cells], torch.zeros_like(out["obs_increment"][0][:, cells]))
        assert torch.equal(out["analysis"][0][:, cells], xc[0][:, cells])


def test_empty_sources_return_nc_bitwise_even_with_trained_heads():
    model, mean, std = _model(); feats, xc, xc_phys = _inputs(); target = torch.randn_like(xc); opt = torch.optim.SGD(model.parameters(), lr=1e-1)
    prep = M.prepare_batch(_obs(), "cpu", model.static_raw, model.q_unit)
    for _ in range(3):
        opt.zero_grad(); (model(feats, xc, xc_phys, prep, "REAL")["analysis"] - target).square().mean().backward(); opt.step()
    assert model.head_surface[-1].weight.abs().max() > 0
    empty = M.prepare_batch({"metar": {"n": 0, "status": "empty"}, "aircraft": {"n": 0, "status": "archive_missing"}, "drifter": {"n": 0, "status": "ok"}}, "cpu", model.static_raw, model.q_unit)
    xc2 = xc.clone(); xc2[0, 0, 0, 0] = -0.0                                                               # a signed zero must also come back bitwise
    for mode in ("REAL", "META"):
        out = model(feats, xc2, xc_phys, empty, mode)
        assert torch.equal(out["obs_increment"], torch.zeros_like(xc2)) and torch.equal(out["analysis"], xc2) and not out["any_observation"]
    single = M.prepare_batch({"metar": _tokens("metar", 50), "aircraft": {"n": 0, "status": "archive_missing"}, "drifter": {"n": 0, "status": "ok"}}, "cpu", model.static_raw, model.q_unit)
    out = model(feats, xc, xc_phys, single, "REAL"); assert out["any_observation"]
    d = model(feats, xc, xc_phys, single, "REAL", want_diagnostics=True)["diagnostics"]; assert d["knn"]["aircraft"]["n_tokens"] == 0 and d["knn"]["metar"]["n_tokens"] == 50


def test_meta_is_bitwise_invariant_to_measurement_values_real_responds():
    model, mean, std = _model(); feats, xc, xc_phys = _inputs(); obs = _obs(); prep = M.prepare_batch(obs, "cpu", model.static_raw, model.q_unit)
    # a few steps so that the branch is sensitive
    opt = torch.optim.SGD(model.parameters(), lr=1e-2); target = torch.randn_like(xc)
    for _ in range(3):
        opt.zero_grad(); (model(feats, xc, xc_phys, prep, "REAL")["analysis"] - target).square().mean().backward(); opt.step()
    base_real = model(feats, xc, xc_phys, prep, "REAL")["analysis"]; base_meta = model(feats, xc, xc_phys, prep, "META")["analysis"]
    assert not torch.equal(base_real, base_meta)                                                           # the numerics do enter REAL
    obs2 = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in obs.items()}
    for s in obs2:                                                                                          # perturb every measurement numeric (values, slot histories) by a finite random amount
        for k in ("values", "slot_values", "value"):
            if k in obs2[s]:
                if isinstance(obs2[s][k], dict):
                    for v_ in obs2[s][k]: obs2[s][k][v_] = obs2[s][k][v_] * 7.0 + 123.0
                else:
                    arr = obs2[s][k]; m = (arr != 0) if k == "slot_values" else np.ones_like(arr, bool); obs2[s][k] = np.where(m, arr * 7.0 + 123.0, arr)
    prep2 = M.prepare_batch(obs2, "cpu", model.static_raw, model.q_unit)
    for s in X.SOURCES:                                                                                     # indices / masks / distances identical: positions did not change
        assert torch.equal(prep[s].idx, prep2[s].idx) and torch.equal(prep[s].valid, prep2[s].valid) and torch.equal(prep[s].dist, prep2[s].dist)
    meta2 = model(feats, xc, xc_phys, prep2, "META")["analysis"]; real2 = model(feats, xc, xc_phys, prep2, "REAL")["analysis"]
    assert torch.equal(base_meta, meta2)                                                                    # META: bitwise identical under any finite change of the numerics
    assert not torch.equal(base_real, real2) and (real2 - base_real).abs().max() > 0                                        # REAL: responds
    # the common background equivalent is NOT a measurement: perturbing it (through xc) changes both arms
    meta3 = model(feats, xc, xc_phys + 1.0, prep, "META")["analysis"]; assert not torch.equal(base_meta, meta3)
    assert model(feats, xc, xc_phys, prep, "META", want_diagnostics=True)["diagnostics"]["knn"] == model(feats, xc, xc_phys, prep, "REAL", want_diagnostics=True)["diagnostics"]["knn"]


def test_td_numeric_dims_are_zero_in_both_arms():
    model, mean, std = _model(); feats, xc, xc_phys = _inputs(); obs = _obs()
    obs["metar"]["variable"][:] = 3                                                                          # every METAR token is Td
    obs["metar"]["slot_values"] = np.abs(obs["metar"]["slot_values"]) * 3.0 + 50.0
    prep = M.prepare_batch(obs, "cpu", model.static_raw, model.q_unit)
    r = model(feats, xc, xc_phys, prep, "REAL")["analysis"]; m = model(feats, xc, xc_phys, prep, "META")["analysis"]
    assert torch.equal(r, m)                                                                                 # Td carries metadata only → the arms coincide on a Td-only cycle


def test_gradients_reach_all_three_encoders_after_the_head_moves():
    model, _, _ = _model(); feats, xc, xc_phys = _inputs(); prep = M.prepare_batch(_obs(), "cpu", model.static_raw, model.q_unit)
    opt = torch.optim.SGD(model.parameters(), lr=1e-1); target = torch.randn_like(xc)
    for step in range(4):
        opt.zero_grad(); (model(feats, xc, xc_phys, prep, "REAL")["analysis"] - target).square().mean().backward()
        if step >= 1:
            for name in ("metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "query", "fuse"):
                g = sum(float(p.grad.abs().sum()) for p in model.get_submodule(name).parameters() if p.grad is not None)
                assert g > 0.0, f"no gradient in {name} at step {step}"
        opt.step()
    assert float(model.cross["metar"].dist_bias.detach().abs().sum()) > 0 and float(model.cross["aircraft"].dist_bias.detach().abs().sum()) > 0


def test_determinism_init_identity_and_reload():
    a, _, _ = _model(42); b, _, _ = _model(42); c, _, _ = _model(43)
    sha = lambda mdl: hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in mdl.parameters())).hexdigest()  # noqa: E731
    assert sha(a) == sha(b) and sha(a) != sha(c) and a.obs_stats_sha256 == b.obs_stats_sha256
    feats, xc, xc_phys = _inputs(); prep = M.prepare_batch(_obs(), "cpu", a.static_raw, a.q_unit)
    o1 = a(feats, xc, xc_phys, prep, "REAL"); o2 = a(feats, xc, xc_phys, M.prepare_batch(_obs(), "cpu", a.static_raw, a.q_unit), "REAL")
    assert torch.equal(o1["analysis"], o2["analysis"]) and torch.equal(o1["obs_increment"], o2["obs_increment"])
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "u.pt"); torch.save({"model": a.state_dict(), "obs_stats_sha256": a.obs_stats_sha256, "seed": 42, "config": a.config}, p)
        ck = torch.load(p, weights_only=False); b.load_state_dict(ck["model"], strict=True)
    assert torch.equal(a(feats, xc, xc_phys, prep, "REAL")["analysis"], b(feats, xc, xc_phys, prep, "REAL")["analysis"])


def test_param_report_and_fixed_constants():
    model, _, _ = _model(); rep = model.param_report(); feats, xc, xc_phys = _inputs()
    assert rep["total"] == rep["trainable"] and 250_000 < rep["total"] < 600_000 and set(rep["by_module"]) >= {"query", "metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross", "fuse", "head_surface", "head_upper"}
    assert model.config["K"] == {"metar": 80, "aircraft": 48, "drifter": 24} and model.config["radius_km"] == 1000.0 and model.config["d"] == 96 and model.config["heads"] == 4
    qlat, qlon = M.patch_centres(); assert qlat.shape == (61, 120) and qlat[60, 0] == -90.0 and abs(qlat[0, 0] - 89.25) < 1e-12 and abs(qlon[0, 0] - 0.75) < 1e-12 and abs(qlon[0, 119] - 357.75) < 1e-12
    empty = M.prepare_batch({}, "cpu", model.static_raw, model.q_unit)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 13, 61, 120, 96), xc, xc_phys, empty, "REAL")                              # wrong feature shape
    with pytest.raises(ValueError):
        model(torch.zeros(1, 14, 61, 120, 96), xc, xc_phys, empty, "meta")                              # mode must be REAL / META


def test_non_finite_measurement_numerics_are_refused_before_the_encoder():
    model, _, _ = _model(); feats, xc, xc_phys = _inputs()
    obs = _obs(); obs["aircraft"]["values"]["T"] = obs["aircraft"]["values"]["T"].astype(np.float32).copy(); obs["aircraft"]["values"]["T"][5] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        M.prepare_batch(obs, "cpu", model.static_raw, model.q_unit)                                     # data STOP for both arms — never masked away
    obs2 = _obs(); obs2["metar"]["slot_values"] = obs2["metar"]["slot_values"].astype(np.float32).copy(); obs2["metar"]["slot_values"][3, 2] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        M.prepare_batch(obs2, "cpu", model.static_raw, model.q_unit)
    obs3 = _obs(); obs3["drifter"]["lat"] = obs3["drifter"]["lat"].astype(np.float32).copy(); obs3["drifter"]["lat"][0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        M.prepare_batch(obs3, "cpu", model.static_raw, model.q_unit)


def test_nullable_station_and_platform_statics_are_flagged_not_imputed():
    """Drifter SELV / station elevation / aircraft IALT may be missing: the validity flag is kept, the value is written as 0, the
    output stays finite and the zero-head identity holds (the 2026-12-25 B2 replay caught NaN drifter elevations)."""
    model, _, _ = _model(); feats, xc, xc_phys = _inputs(); obs = _obs()
    obs["drifter"]["elev_m"] = obs["drifter"]["elev_m"].astype(np.float32).copy(); obs["drifter"]["elev_m"][:20] = np.nan
    obs["metar"]["elev_m"] = obs["metar"]["elev_m"].astype(np.float32).copy(); obs["metar"]["elev_m"][:7] = np.nan
    obs["aircraft"]["ialt_m"] = obs["aircraft"]["ialt_m"].astype(np.float32).copy(); obs["aircraft"]["ialt_m"][:9] = np.nan
    prep = M.prepare_batch(obs, "cpu", model.static_raw, model.q_unit)
    assert int(prep["drifter"].elev_ok.sum()) == prep["drifter"].n - 20 and int(prep["metar"].elev_ok.sum()) == prep["metar"].n - 7 and int(prep["aircraft"].ialt_ok.sum()) == prep["aircraft"].n - 9
    assert torch.isfinite(prep["drifter"].elev).all() and torch.isfinite(prep["aircraft"].ialt_orog).all() and torch.isfinite(prep["metar"].elev).all()
    out = model(feats, xc, xc_phys, prep, "REAL")
    assert torch.isfinite(out["analysis"]).all() and torch.equal(out["analysis"], xc)
    assert model.METAR_IN == 25 and model.ACARS_IN == 30 and model.DRIFTER_IN == 18


def test_dense_masked_local_attention_equals_the_gathered_reference_in_values_and_gradients():
    """The default (dense-masked, recompute-in-backward) local attention is the same function as the gathered reference: outputs and
    every gradient (queries, tokens, distance bias) agree to float32 round-off; the distance feature is r / 1000 km."""
    torch.manual_seed(0); h, Q, N, K, dh = 4, 300, 700, 24, 24
    lat = np.random.default_rng(1).uniform(-80, 80, N); lon = np.random.default_rng(2).uniform(0, 360, N); qlat, qlon = M.patch_centres()
    idx, dist, valid = M.knn_chunked(M.unit_vectors(qlat.ravel()[:Q], qlon.ravel()[:Q]), M.unit_vectors(lat, lon), K)
    ref = M.LocalCrossAttention(4 * dh, h); ref.gathered = True
    with torch.no_grad():
        ref.dist_bias.normal_(0, 0.3)
    new = M.LocalCrossAttention(4 * dh, h); new.load_state_dict(ref.state_dict())
    q0 = torch.randn(1, Q, 4 * dh); t0 = torch.randn(1, N, 4 * dh); g = torch.randn(1, Q, 4 * dh)
    qa, ta = q0.clone().requires_grad_(True), t0.clone().requires_grad_(True); qb, tb = q0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    o1 = ref(qa, ta, idx, dist, valid); o2 = new(qb, tb, idx, dist, valid)
    assert (o1 - o2).abs().max() < 1e-5 and torch.isfinite(o2).all()                                            # float32 round-off (measured 1.8e-7)
    o1.backward(g); o2.backward(g)
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), new.named_parameters()):
        assert p1.grad is not None and p2.grad is not None and (p1.grad - p2.grad).abs().max() < 1e-4, n1         # measured ≤ 6e-6 (reduction order differs)
    assert (qa.grad - qb.grad).abs().max() < 1e-5 and (ta.grad - tb.grad).abs().max() < 1e-5 and ref.dist_bias.grad.abs().sum() > 0
    # the distance feature is r / 1000 km: with q = k = 0 the logits are b·r/1000, so w1/w2 = exp(b·(r1 − r2)/1000)
    h2, dh2, N2, K2 = 1, 2, 2, 2
    qz = torch.zeros(1, 1, dh2); kz = torch.zeros(1, N2, dh2); vz = torch.eye(N2)[None]                               # v = identity → out = attention weights
    idx2 = torch.tensor([[0, 1]]); dist2 = torch.tensor([[250.0, 750.0]]); valid2 = torch.ones(1, 2, dtype=torch.bool); bias2 = torch.tensor([2.0])
    mask2 = torch.tensor([[True, True]]); dr2 = dist2 / M.RADIUS_KM
    o = M._LocalAttentionFn.apply(qz, kz, vz, idx2, dr2, valid2, bias2, mask2, 1.0 / math.sqrt(dh2), 256)
    ratio = float(o[0, 0, 0] / o[0, 0, 1]); expected = math.exp(2.0 * (250.0 - 750.0) / 1000.0)
    assert abs(ratio - expected) < 1e-5, (ratio, expected)
    # a query without any neighbour → exactly zero output and zero gradient rows; invalid slots never mask a real neighbour (idx 0)
    valid2 = valid.clone(); valid2[5] = False; o3 = new(qb.detach(), tb.detach(), idx, dist, valid2)
    assert torch.equal(o3[0, 5], torch.zeros(4 * dh)) and not torch.isnan(o3).any()
    keep = valid.any(-1).clone(); keep[5] = False
    assert torch.equal(o3[0][keep], o2.detach()[0][keep])
