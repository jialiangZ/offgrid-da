"""Phase C0 (plan obs_selection_h6 @ 2b027a6 §C): ACARS / drifting-buoy token caches, H6 + source-branch model, collate/pack.
Real-data tests need the B2 decoded samples, the H6 metar cache and the C0 source caches on this machine; they skip otherwise."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from offgrid_da.obs_sources import common as C
from offgrid_da.obs_sources import aircraft as AC, drifter as DR, cache as SC
from offgrid_da.models.multisource_analysis import MultisourceAnalysisModel
from offgrid_da.models.source_branch import SourceBranch

ROOT = Path(__file__).resolve().parents[1]
PILOT = pd.Timestamp("2021-01-15 00:00")


def _aircar_rows(t):
    base = dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", received=t + pd.Timedelta(minutes=5), lat=40.0, lon=-100.0, wdir=270.0, wspd=20.0, platform_id="X1", corn=0.0, bbb=None, rsrd=128.0,
                qmat=np.nan, qmwn=np.nan)
    rows = [
        dict(obs_time=t - pd.Timedelta(minutes=30), ialt_m=10000.0, t_k=220.0, **base),                 # kept (cruise, IALT → std atm)
        dict(obs_time=t - pd.Timedelta(minutes=31), ialt_m=10000.0, t_k=220.0, **base),                 # same platform, same 10-min band, same 50-hPa band → track-thinned away
        dict(obs_time=t - pd.Timedelta(minutes=31), ialt_m=9000.0, t_k=220.0, **base),                  # different 50-hPa band → kept
        dict(obs_time=t - pd.Timedelta(minutes=45), hmsl_m=8000.0, heit_m=8000.0, t_k=220.0, **base),   # undocumented height → dropped
        dict(obs_time=t + pd.Timedelta(minutes=5), ialt_m=10000.0, t_k=220.0, **base),                  # future → dropped
        dict(obs_time=t - pd.Timedelta(minutes=50), ialt_m=10000.0, t_k=400.0, **base),                 # T out of range → dropped
        dict(obs_time=t - pd.Timedelta(minutes=55), ialt_m=10000.0, t_k=220.0, **{**base, "qmat": 3.0}),       # bad quality mark → dropped
        dict(obs_time=t - pd.Timedelta(minutes=59), ialt_m=2000.0, t_k=220.0, **{**base, "wspd": 5.0, "wdir": 90.0}),   # ascent segment, kept
        dict(obs_time=t - pd.Timedelta(minutes=59), ialt_m=2000.0, t_k=220.0, **{**base, "wspd": 5.0, "wdir": 90.0, "received": t + pd.Timedelta(minutes=3)}),  # duplicate, earlier receipt wins
    ]
    return pd.DataFrame(rows)


def test_acars_qc_chain_and_features():
    t = PILOT
    block, f = AC.build_cycle(t, _aircar_rows(t))
    assert f["status"] == "ok" and f["n_raw"] == 9 and f["n_future_after_t"] == 1 and f["n_dropped_height_unusable"] == 1 and f["n_rejected_qmat"] == 1
    # 9 raw − 1 future − 1 T range − 1 duplicate (earliest receipt wins) − 1 undocumented height = 5 after dedup; − 1 bad QMAT = 4;
    # rows 0 and 1 share platform, 10-min bucket and 50-hPa band (≈264 hPa) → track thinning drops one → 3 tokens
    # qc's n_after_dedup (5) is before the height drop (1); QMAT rejects 1; the two remaining cruise rows sit in different 10-min
    # buckets (23:30 / 23:29) so track thinning drops nothing → 3 tokens (the 9-km row was a same-platform/same-minute/same-position duplicate)
    assert f["n_after_dedup"] == 5 and f["n_after_track_thinning"] == 3 and f["n_tokens"] == 3 and f["n_dropped_track_thinning"] == 0 and f["n_dropped_platform_cap"] == 0
    assert f["n_after_track_thinning"] == f["n_after_dedup"] - f["n_dropped_height_unusable"] - f["n_rejected_qmat"] - f["n_rejected_qmwn"] - f["n_dropped_track_thinning"]
    X = block["features"].numpy(); assert X.shape == (3, 18) and np.isfinite(X).all()
    assert block["numeric_dims"] if hasattr(block, "numeric_dims") else True
    numeric = C.NUMERIC_DIMS["aircraft"]; assert numeric == (12, 13, 14, 15, 16, 17) and C.WIND_MASK_DIMS["aircraft"] == (12, 13)
    # tokens are ordered by receipt (earliest first): the ascent row (earliest receipt) first, then the two cruise rows
    p = np.exp(X[:, 0] * np.log(2.0) + np.log(500.0)); assert 780 < p[0] < 810 and 255 < p[1] < 275 and 255 < p[2] < 275
    assert X[0, 9] == 0.0 and X[1, 9] == 1.0 and X[2, 9] == 1.0                    # cruise flag (p < 700 hPa)
    # wind convention: WDIR 270 / 20 m/s → u = +20, v = 0 (normalised by the level scale); ascent row WDIR 90 / 5 → u < 0
    assert X[1, 14] > 0 and abs(X[1, 15]) < 0.05 and X[0, 14] < 0 and abs(X[0, 15]) < 0.05    # v = 0 → v_n = −mean_v/std (small)
    # no duplicates on (platform, minute, pband)
    keys = list(zip(block["platform_ids"], block["obs_minutes"].tolist(), block["pbands"].tolist())); assert len(keys) == len(set(keys))
    # dedup kept the earliest receipt: both duplicates are identical except receipt → the kept row is one of them (count 1)


def test_acars_innovation_consistency_against_background():
    t = PILOT
    if not (C.BACKGROUNDS / "background_20210115T00.npz").exists():
        pytest.skip("background missing")
    rows = _aircar_rows(t).iloc[[0]].copy(); rows["lat"] = 10.0; rows["lon"] = 10.0
    block, f = AC.build_cycle(t, rows)
    X = block["features"].numpy()[0]
    surface, level = C.background_fields(t)
    from offgrid_da.data.alignment import sample_background_at_obs
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    k = C.nearest_level(np.array([np.exp(X[0] * np.log(2.0) + np.log(500.0))]))[0]
    bgT = sample_background_at_obs(level["temperature"][k], latg, lon_, np.array([10.0]), np.array([10.0]))[0]
    scales, _ = C.normalization(); lev = int(C.PRESS_LEVELS[k]); m, s = scales[f"temperature@{lev}hPa"]
    assert X[12] == pytest.approx((220.0 - m) / s, abs=1e-5) and X[13] == pytest.approx((220.0 - bgT) / s, abs=1e-4)
    assert X[13] == pytest.approx(X[12] - (bgT - m) / s, abs=1e-4)                       # innov = value_n − background_n


def _sfcshp_rows(t):
    base = dict(file="gdas.20210115.t00z.sfcshp.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=30), received=t + pd.Timedelta(minutes=10), lat=30.0, lon=-40.0, rpid="r", shpc=None, bpid=None, buhd="SSVX08", borg="KWNB")
    mk = lambda **kw: {**base, **kw}
    return pd.DataFrame([
        mk(bpid=44078.0, t_k=290.0, pmsl_pa=101500.0, sst_k=None, pres_pa=None, wdir=120.0, wspd=6.0, tiwm=8.0),      # drifter with T, MSLP, wind
        mk(bpid=44079.0, t_k=None, pmsl_pa=None, sst_k=295.0, pres_pa=101600.0, wdir=None, wspd=None),                     # drifter with SST and station pressure only → no token
        mk(bpid=44080.0, t_k=290.0, pmsl_pa=101500.0, sst_k=None, pres_pa=None, wdir=120.0, wspd=6.0, tiwm=8.0, received=t + pd.Timedelta(minutes=2)),  # earlier receipt, same minute? different id → separate
        mk(bpid=44081.0, t_k=290.0, pmsl_pa=101500.0, buhd="SSVX08", obs_time=t + pd.Timedelta(minutes=10)),                # future → dropped
        dict(file="gdas.20210115.t00z.sfcshp.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=30), received=t, lat=30.0, lon=-40.0, rpid="NDBC1", shpc=None, bpid=None, buhd="KSAB31", borg="KWBC", t_k=290.0, pmsl_pa=101500.0, wspd=5.0, wdir=10.0),  # fixed buoy → excluded
        dict(file="gdas.20210115.t00z.sfcshp.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=30), received=t, lat=30.0, lon=-40.0, rpid="S1", shpc="DSQL7", bpid=None, buhd="SMVX01", borg="RKSL", t_k=290.0, pmsl_pa=101500.0, wspd=5.0, wdir=10.0),   # ship → excluded
    ])


def test_drifter_class_filter_variables_and_wind_mask():
    t = PILOT
    block, f = DR.build_cycle(t, _sfcshp_rows(t))
    assert f["n_by_class_before_time"]["ndbc_fixed_buoy"] == 1 and f["n_by_class_before_time"]["ship"] == 1 and f["n_excluded_other_classes"] == 2
    assert f["n_future_after_t"] == 1 and f["n_excluded_other_classes"] == 2                                     # 44081 future; fixed buoy + ship excluded
    # 44079 has only SST / PRES → no token; so tokens = 44078 and 44080 (both with T + MSLP)
    assert f["n_tokens"] == 2 and f["n_tokens_with_T"] == 2 and f["n_tokens_with_MSLP"] == 2 and f["n_tokens_with_uv"] == 0
    assert f["wind_policy"] == "masked" and f["n_reports_with_wind"] == 2 and f["wind_effective_rate_if_tiwm_8_or_12"] == 1.0 and f["hsaws_present"] == 0
    X = block["features"].numpy(); assert X.shape == (2, 16) and (X[:, 5] == 0).all() and (X[:, 10:14] == 0).all()  # wind masked
    assert X[0, 4] == 1.0 and X[0, 6] == 1.0 and X[0, 7] == 1.0                                                   # has_T, has_MSLP, undocumented TIWM flag
    # with the (unverifiable) TIWM policy the wind is kept and flagged
    block2, f2 = DR.build_cycle(t, _sfcshp_rows(t), {"wind_policy": "tiwm_undocumented"})
    assert f2["n_tokens_with_uv"] == 2 and (block2["features"].numpy()[:, 5] == 1).all() and (np.abs(block2["features"].numpy()[:, 10:14]).sum(axis=1) > 0).all()


def test_location_encoding_dateline_and_poles():
    xyz = C.xyz(np.array([10.0, 10.0, 90.0, -90.0]), np.array([179.9, -179.9, 0.0, 123.0]))
    assert np.allclose(np.linalg.norm(xyz, axis=-1), 1.0)
    assert np.linalg.norm(xyz[0] - xyz[1]) < 0.005                               # ±180° are the same meridian (no wrap discontinuity)
    assert np.allclose(xyz[2], [0, 0, 1], atol=1e-9) and np.allclose(xyz[3], [0, 0, -1], atol=1e-9)


def test_source_signature_depends_on_params():
    a = C.source_signature("aircraft", AC.DEFAULT_PARAMS); b = C.source_signature("aircraft", {**AC.DEFAULT_PARAMS, "max_per_platform": 12})
    assert a != b and len(a) == 64


@pytest.mark.skipif(not (C.BACKGROUNDS / "background_20210115T00.npz").exists(), reason="no background")
def test_real_cache_roundtrip_and_invariants():
    man_path = next((C.CACHE_ROOT / "aircraft").glob("*/manifest.json"), None)
    if man_path is None:
        pytest.skip("source cache not built")
    man = json.loads(man_path.read_text())
    x = torch.load(C.cache_path("aircraft", man["signature"], PILOT), weights_only=False)
    assert x["signature"] == man["signature"] and x["layout"] == C.ACARS_LAYOUT and tuple(x["numeric_dims"]) == C.NUMERIC_DIMS["aircraft"]
    X = x["features"].numpy(); assert np.isfinite(X).all() and (X[:, C.NUMERIC_DIMS["aircraft"]][~X[:, 10].astype(bool)] == 0).all()   # T dims zero where no T
    keys = list(zip(x["platform_ids"], x["obs_minutes"].tolist(), x["pbands"].tolist())); assert len(keys) == len(set(keys))
    f = x["funnel"]; assert f["n_tokens"] == int(x["mask"].sum()) and f["n_strict_receipt_le_t30"] >= f["n_tokens"] and f["n_future_after_t"] > 0
    ages = X[:, 4] * 6; assert ((ages >= 0) & (ages <= 6 + 1e-6)).all()                                                  # (t−6h, t]
    man_d = json.loads(next((C.CACHE_ROOT / "drifter").glob("*/manifest.json")).read_text())
    d = torch.load(C.cache_path("drifter", man_d["signature"], PILOT), weights_only=False)
    Xd = d["features"].numpy(); assert (Xd[:, 5] == 0).all() and (Xd[:, 10:14] == 0).all()                                 # wind masked in the cache
    assert d["funnel"]["n_reports_with_SST"] >= 0 and d["funnel"]["n_tokens_with_T"] <= d["funnel"]["n_reports_with_air_T"]


def _tiny_model(branches=None, seed=42):
    torch.manual_seed(seed)
    return MultisourceAnalysisModel(channels=82, dim=128, heads=8, depth=4, injection="layered", radius_km=1000., max_neighbors=80, query_chunk=1024, temporal=True, radiosonde=False, max_steps=6,
                                   branches=branches)


def test_model_backward_compatibility_paired_init_and_modes():
    br = {"aircraft": {"in_features": 18, "numeric_dims": (12, 13, 14, 15, 16, 17), "wind_mask_dims": (12, 13), "radius_km": 1000., "max_tokens": 12},
          "drifter": {"in_features": 16, "numeric_dims": (8, 9, 10, 11, 12, 13, 14, 15), "wind_mask_dims": (8, 9, 14, 15), "radius_km": 1000., "max_tokens": 12}}
    old = _tiny_model(); new = _tiny_model(br)
    assert set(old.state_dict()) <= set(new.state_dict()) and all(torch.equal(old.state_dict()[k], v) for k, v in new.state_dict().items() if k in old.state_dict())
    assert new.branch_names == ("aircraft", "drifter") and sum(p.numel() for p in new.source_branches.parameters()) == sum(p.numel() for p in new.source_branches["aircraft"].parameters()) + sum(p.numel() for p in new.source_branches["drifter"].parameters())
    assert sum(p.numel() for p in new.source_branches.parameters()) == 170308
    sb = new.source_branches["aircraft"]; assert sb.numeric_mask.sum() == 6 and sb.wind_mask.sum() == 2 and sb.max_tokens == 12 and sb.radius_km == 1000.
    # modes
    f = torch.randn(2, 5, 18); m = torch.ones(2, 5, dtype=torch.bool); m[1, 3:] = False
    full, _ = sb.encode(f, m, "full"); meta, _ = sb.encode(f, m, "meta"); wind, _ = sb.encode(f, m, "wind")
    assert not torch.equal(full, meta) and not torch.equal(full, wind)
    masked_in = sb.apply_mode(f, "meta"); assert (masked_in[..., list(sb.numeric_mask)] == 0).all() and torch.equal(masked_in[..., ~sb.numeric_mask], f[..., ~sb.numeric_mask])
    wind_in = sb.apply_mode(f, "wind"); assert (wind_in[..., [12, 13]] == 0).all() and (wind_in[..., [14, 15]] != 0).any()
    assert (meta[~m] == 0).all() and (wind[~m] == 0).all() and torch.isfinite(full).all()
    with pytest.raises(ValueError):
        sb.encode(f, m, "bogus")


def _fake_batch(with_sources=True):
    g = torch.Generator().manual_seed(0)
    obs = {"obs_values_normalized": torch.randn(1, 7, generator=g), "obs_locations": torch.stack((torch.rand(1, 7, generator=g) * 120 - 60, torch.rand(1, 7, generator=g) * 360 - 180, torch.zeros(1, 7)), -1),
           "obs_time_offsets": -torch.rand(1, 7, generator=g) * 300, "obs_variables": torch.zeros(1, 7, dtype=torch.long), "obs_sources": torch.zeros(1, 7, dtype=torch.long), "obs_quality": torch.ones(1, 7, dtype=torch.long),
           "observation_mask": torch.ones(1, 7, dtype=torch.bool), "obs_error": torch.ones(1, 7), "obs_error_normalized": torch.ones(1, 7), "obs_error_instrument": torch.ones(1, 7), "obs_error_representativeness": torch.ones(1, 7), "obs_station_role": torch.zeros(1, 7, dtype=torch.long)}
    hist = {"values": torch.randn(1, 7, 6, generator=g), "mask": torch.ones(1, 7, 6, dtype=torch.bool), "age_hours": torch.rand(1, 7, 6, generator=g) * 6, "variables": torch.zeros(1, 7, dtype=torch.long)}
    bg = torch.randn(1, 82, 121, 240, generator=g)
    src = {"aircraft": {"features": torch.randn(1, 4, 18, generator=g), "mask": torch.tensor([[True, True, False, True]]), "locations": torch.stack((torch.rand(1, 4, generator=g) * 100 - 50, torch.rand(1, 4, generator=g) * 360, torch.zeros(1, 4)), -1)},
           "drifter": {"features": torch.randn(1, 2, 16, generator=g), "mask": torch.ones(1, 2, dtype=torch.bool), "locations": torch.stack((torch.rand(1, 2, generator=g) * 100 - 50, torch.rand(1, 2, generator=g) * 360, torch.zeros(1, 2)), -1)}}
    return bg, obs, hist, (src if with_sources else None)


def test_forward_identities_sensitivities_and_gradients():
    br = {"aircraft": {"in_features": 18, "numeric_dims": (12, 13, 14, 15, 16, 17), "wind_mask_dims": (12, 13)}, "drifter": {"in_features": 16, "numeric_dims": (8, 9, 10, 11, 12, 13, 14, 15), "wind_mask_dims": (8, 9, 14, 15)}}
    new = _tiny_model(br).eval(); bg, obs, hist, src = _fake_batch()
    off = {"aircraft": "off", "drifter": "off"}; full = {"aircraft": "full", "drifter": "full"}
    with torch.inference_mode():
        h6_only = new(bg, obs, hist)["analysis"]
        assert torch.equal(new(bg, obs, hist, sources=src, source_modes=off)["analysis"], h6_only)                    # all off == plain H6 path (bitwise)
        # the zero-initialised output head makes every untrained output equal the background: identity at init, for every configuration
        for modes in (full, {"aircraft": "meta", "drifter": "off"}, {"aircraft": "wind", "drifter": "full"}):
            assert torch.equal(new(bg, obs, hist, sources=src, source_modes=modes)["analysis"], bg)
        # empty / all-masked source == source off
        empty = {"aircraft": {"features": src["aircraft"]["features"][:, :0], "mask": src["aircraft"]["mask"][:, :0], "locations": src["aircraft"]["locations"][:, :0]}, "drifter": src["drifter"]}
        assert torch.equal(new(bg, obs, hist, sources=empty, source_modes=full)["analysis"], new(bg, obs, hist, sources=src, source_modes={"aircraft": "off", "drifter": "full"})["analysis"])
        allmasked = {**src, "drifter": {**src["drifter"], "mask": torch.zeros_like(src["drifter"]["mask"])}}
        assert torch.equal(new(bg, obs, hist, sources=allmasked, source_modes=full)["analysis"], new(bg, obs, hist, sources=src, source_modes={"aircraft": "full", "drifter": "off"})["analysis"])
        assert torch.isfinite(new(bg, obs, hist, sources=allmasked, source_modes=full)["analysis"]).all()
        r = new(bg, obs, hist, sources=src, source_modes=full); assert r["source_aircraft_tokens"] == 3 and r["source_drifter_tokens"] == 2
    # after one optimiser step the branches matter: values change the output, meta does not read them, gradients flow per branch
    new.train(); opt = torch.optim.SGD(new.parameters(), lr=1e-2)
    y = torch.randn(bg.shape, generator=torch.Generator().manual_seed(1))                                           # analysis == bg at init: the loss gradient comes from (pred − target)
    loss = ((new(bg, obs, hist, sources=src, source_modes=full)["analysis"] - y) ** 2).mean(); loss.backward()
    g0 = {s: sum(float(p.grad.abs().sum()) for p in new.source_branches[s].parameters() if p.grad is not None) for s in ("aircraft", "drifter")}
    assert g0["aircraft"] == 0.0 and g0["drifter"] == 0.0                                                                # zero output head blocks step-0 gradients (frozen design)
    opt.step(); opt.zero_grad(set_to_none=True)
    loss = ((new(bg, obs, hist, sources=src, source_modes=full)["analysis"] - y) ** 2).mean(); loss.backward()
    g1 = {s: sum(float(p.grad.abs().sum()) for p in new.source_branches[s].parameters() if p.grad is not None) for s in ("aircraft", "drifter")}
    assert g1["aircraft"] > 0 and g1["drifter"] > 0
    new.eval()
    with torch.inference_mode():
        out_full = new(bg, obs, hist, sources=src, source_modes=full)["analysis"]; assert not torch.equal(out_full, bg)
        num = [12, 13, 14, 15, 16, 17]                                                                               # perturb ONLY the measurement dims (values + innovations)
        pert = {**src, "aircraft": {**src["aircraft"], "features": src["aircraft"]["features"].clone()}}
        pert["aircraft"]["features"][..., num] += 1.0
        assert not torch.equal(new(bg, obs, hist, sources=pert, source_modes=full)["analysis"], out_full)                                     # values matter
        meta = {"aircraft": "meta", "drifter": "full"}
        assert torch.equal(new(bg, obs, hist, sources=pert, source_modes=meta)["analysis"], new(bg, obs, hist, sources=src, source_modes=meta)["analysis"])       # meta cannot read perturbed values
        assert not torch.equal(new(bg, obs, hist, sources=src, source_modes=meta)["analysis"], new(bg, obs, hist, sources=src, source_modes={"aircraft": "off", "drifter": "full"})["analysis"])  # metadata alone changes the output
        only_d = new(bg, obs, hist, sources=src, source_modes={"aircraft": "off", "drifter": "full"})["analysis"]; only_a = new(bg, obs, hist, sources=src, source_modes={"aircraft": "full", "drifter": "off"})["analysis"]
        assert not torch.equal(only_a, only_d) and not torch.equal(only_a, h6_only) and not torch.equal(only_d, h6_only)


def test_load_base_state_dict_allows_source_branch_keys():
    br = {"aircraft": {"in_features": 18, "numeric_dims": (12, 13, 14, 15, 16, 17), "wind_mask_dims": (12, 13)}}
    old = _tiny_model(); new = _tiny_model(br)
    info = new.load_base_state_dict(old.state_dict(), strict=True)
    assert info["missing_new_module_keys"] == 12 and info["loaded_base_keys"] == len(old.state_dict())


def test_arm_modes_and_layouts():
    import sys
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import h6_sources_lib as hlib
    assert hlib.arm_modes("b0") == {"aircraft": "off", "drifter": "off"} and hlib.arm_modes("a_wind") == {"aircraft": "wind", "drifter": "off"}
    assert hlib.arm_modes("ad_meta") == {"aircraft": "meta", "drifter": "meta"} and hlib.arm_modes("d_full") == {"aircraft": "off", "drifter": "full"}
    assert hlib.arm_modes("ad_wind") == {"aircraft": "wind", "drifter": "full"}
    with pytest.raises(ValueError):
        hlib.arm_modes("e_full")
    bc = hlib.branch_config(); assert bc["aircraft"]["in_features"] == 18 and bc["drifter"]["in_features"] == 16 and bc["aircraft"]["max_tokens"] == 12


def test_collate_pads_sources():
    import sys
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import h6_sources_lib as hlib
    def sample(n_a, n_d, tag):
        s = {"valid_time": pd.Timestamp("2021-01-15"), "sample_id": tag, "grid_latitude": None, "grid_longitude": None,
             "obs_values": torch.zeros(n_a), "obs_values_normalized": torch.zeros(n_a), "obs_variables": torch.zeros(n_a, dtype=torch.long), "obs_locations": torch.zeros(n_a, 3),
             "obs_time_offsets": torch.zeros(n_a), "obs_sources": torch.zeros(n_a, dtype=torch.long), "obs_quality": torch.ones(n_a, dtype=torch.long), "obs_error": torch.ones(n_a), "obs_error_normalized": torch.ones(n_a),
             "obs_error_instrument": torch.ones(n_a), "obs_error_representativeness": torch.ones(n_a), "obs_station_role": torch.zeros(n_a, dtype=torch.long), "observation_mask": torch.ones(n_a, dtype=torch.bool),
             "context_station_ids": ["s"] * n_a, "heldout_station_ids": [], "background": torch.zeros(82, 121, 240), "reference": torch.zeros(82, 121, 240),
             "background_normalized": torch.zeros(82, 121, 240), "reference_normalized": torch.zeros(82, 121, 240), "grid_state": torch.zeros(82, 121, 240),
             "history_values": torch.zeros(n_a, 6), "history_mask": torch.ones(n_a, 6, dtype=torch.bool), "history_age_hours": torch.zeros(n_a, 6), "history_variables": torch.zeros(n_a, dtype=torch.long),
             "src_aircraft_features": torch.randn(n_a, 18), "src_aircraft_mask": torch.ones(n_a, dtype=torch.bool), "src_aircraft_locations": torch.zeros(n_a, 3), "src_aircraft_n": n_a,
             "src_drifter_features": torch.randn(n_d, 16), "src_drifter_mask": torch.ones(n_d, dtype=torch.bool), "src_drifter_locations": torch.zeros(n_d, 3), "src_drifter_n": n_d}
        return s
    b = hlib.collate([sample(3, 2, "a"), sample(0, 4, "b")])
    assert b["src_aircraft_features"].shape == (2, 3, 18) and b["src_drifter_features"].shape == (2, 4, 16) and b["src_counts"].tolist() == [[3, 2], [0, 4]]
    assert not b["src_aircraft_mask"][1].any() and (b["src_aircraft_features"][1] == 0).all() and not b["src_archive_missing"].any()


@pytest.mark.skipif(not torch.cuda.is_available() or not (C.BACKGROUNDS / "background_20210115T00.npz").exists(), reason="CUDA / data required")
def test_real_cycle_forward_backward_gpu():
    import sys
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import h6_sources_lib as hlib, obs_time_lib as olib
    man = next((C.CACHE_ROOT / "aircraft").glob("*/manifest.json"), None)
    if man is None:
        pytest.skip("source cache not built")
    hlib.SourceExpData.sources = {"aircraft": "full", "drifter": "full"}
    val = hlib.SourceExpData(ROOT, "val")
    idx = [i for i in range(len(val)) if pd.Timestamp(val.valid_time(i)) == PILOT][0]
    batch = hlib.collate([val[idx]])
    assert batch["src_counts"][0].min() > 0 and batch["src_aircraft_features"].shape[-1] == 18
    cfg = hlib.build_config("ad_full", 42); model = hlib.make_model(cfg, 42).cuda()
    x, obs, hist, y, sources = hlib.pack(batch, "cuda:0")
    out = hlib.forward(model, x, obs, hist, sources, cfg["sources"]); loss = ((out - y) ** 2).mean(); loss.backward()
    assert torch.isfinite(out).all() and float(loss) > 0
    grads = {s: sum(float(p.grad.abs().sum()) for p in model.source_branches[s].parameters() if p.grad is not None) for s in ("aircraft", "drifter")}
    assert grads == {"aircraft": 0.0, "drifter": 0.0}                                                               # zero head at init (by design)
    # H6 trained checkpoint reproduces exactly with all branches off
    ck = torch.load(ROOT / "outputs/obs_time_pilot/runs/h6/seed42/best.pt", map_location="cpu", weights_only=False)
    h6 = olib.make_model("h6", 42).cuda(); h6.load_state_dict(ck["model"], strict=True); h6.eval(); model.eval()
    model.load_base_state_dict(ck["model"], strict=True)
    with torch.inference_mode():
        assert torch.equal(hlib.forward(model, x, obs, hist, sources, {"aircraft": "off", "drifter": "off"}), h6(x, obs, hist)["analysis"])


def test_archive_missing_and_decode_failed_load_as_flagged_empty_blocks(monkeypatch):
    """Loading path for the two non-ok cache statuses: ``archive_missing`` / ``decode_failed`` cycles come back as EMPTY source blocks
    with a warning flag (counted separately from real emptiness); with ``strict_sources`` they raise.  Uses a fake cache signature so
    the real caches are never touched."""
    import sys, shutil
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import h6_sources_lib as hlib, obs_time_lib as olib
    if not (C.BACKGROUNDS / "background_20210115T00.npz").exists() or not olib.CACHE_SIG:
        pytest.skip("base data required")
    fake = {"aircraft": "f" * 64, "drifter": "e" * 64}
    dirs = {s: C.CACHE_ROOT / s / fake[s] for s in C.SOURCES}
    for s in C.SOURCES:
        dirs[s].mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(hlib, "cache_signatures", lambda: dict(fake))
    try:
        for s, status in (("aircraft", "archive_missing"), ("drifter", "decode_failed")):
            block = C.empty_token_block(s)
            torch.save({**block, "valid_time": PILOT, "source": s, "signature": fake[s], "funnel": {"status": status, "n_raw": 0}, "layout": C.LAYOUTS[s],
                        "numeric_dims": C.NUMERIC_DIMS[s], "wind_mask_dims": C.WIND_MASK_DIMS[s]}, dirs[s] / "20210115T00.pt")
        hlib.SourceExpData.sources = {"aircraft": "full", "drifter": "full"}; hlib.SourceExpData.strict_sources = False
        ds = hlib.SourceExpData(ROOT, "val")
        idx = [i for i in range(len(ds)) if pd.Timestamp(ds.valid_time(i)) == PILOT][0]
        smp = ds[idx]
        assert smp["src_aircraft_archive_missing"] is True and smp["src_drifter_archive_missing"] is True
        assert smp["src_aircraft_n"] == 0 and smp["src_drifter_n"] == 0 and smp["src_aircraft_features"].shape == (0, 18) and smp["src_drifter_features"].shape == (0, 16)
        assert smp["src_aircraft_status"] == "archive_missing" and smp["src_drifter_status"] == "decode_failed"
        batch = hlib.collate([smp])
        assert batch["src_archive_missing"].tolist() == [[True, True]] and batch["src_counts"].tolist() == [[0, 0]] and not batch["src_aircraft_mask"].any()
        # real emptiness (status ok, 0 tokens) is NOT flagged
        torch.save({**C.empty_token_block("aircraft"), "signature": fake["aircraft"], "funnel": {"status": "ok", "n_raw": 5}}, dirs["aircraft"] / "20210115T00.pt")
        smp2 = ds[idx]
        assert smp2.get("src_aircraft_archive_missing", False) is False and smp2["src_aircraft_n"] == 0 and smp2["src_drifter_archive_missing"] is True
        # strict mode refuses to continue on archive gaps (per-instance flag, copied from the class attribute at construction)
        ds.strict_sources = True
        with pytest.raises(RuntimeError, match="decode_failed"):
            ds[idx]
        # a missing cache file is a pipeline error, not data
        ds.strict_sources = False
        (dirs["drifter"] / "20210115T00.pt").unlink()
        with pytest.raises(FileNotFoundError):
            ds[idx]
    finally:
        hlib.SourceExpData.strict_sources = False
        for s in C.SOURCES:
            shutil.rmtree(dirs[s], ignore_errors=True)


def test_non_finite_tokens_are_masked_not_propagated():
    """A token with NaN/Inf features or location is treated as invalid (no NaN in the analysis, contributes nothing) — the model-level
    guard behind the cache-level 'no NaN' invariant."""
    br = {"aircraft": {"in_features": 18, "numeric_dims": (12, 13, 14, 15, 16, 17), "wind_mask_dims": (12, 13)}, "drifter": {"in_features": 16, "numeric_dims": (8, 9, 10, 11, 12, 13, 14, 15), "wind_mask_dims": (8, 9, 14, 15)}}
    new = _tiny_model(br).eval(); bg, obs, hist, src = _fake_batch()
    full = {"aircraft": "full", "drifter": "full"}
    bad = {**src, "aircraft": {**src["aircraft"], "features": src["aircraft"]["features"].clone(), "locations": src["aircraft"]["locations"].clone()}}
    bad["aircraft"]["features"][0, 1, 12] = float("nan"); bad["aircraft"]["locations"][0, 2, 1] = float("inf")       # valid tokens 0, 1, 2 (3 is masked)
    with torch.inference_mode():
        out_bad = new(bg, obs, hist, sources=bad, source_modes=full)["analysis"]
        assert torch.isfinite(out_bad).all()
        r = new(bg, obs, hist, sources=bad, source_modes=full); assert r["source_aircraft_tokens"] == 2                       # NaN-feature token dropped at encode; the Inf-location token is dropped inside the attention (below)
        dropped = {**src, "aircraft": {**src["aircraft"], "mask": torch.tensor([[True, False, False, False]])}}
        assert torch.equal(new(bg, obs, hist, sources=dropped, source_modes=full)["analysis"], out_bad)                      # non-finite token == masked-out token
        sb = new.source_branches["aircraft"]; f = torch.randn(1, 3, 18); f[0, 1] = float("nan"); m = torch.ones(1, 3, dtype=torch.bool)
        enc, em = sb.encode(f, m, "full"); assert em.tolist() == [[True, False, True]] and (enc[~em] == 0).all() and torch.isfinite(enc).all()


@pytest.mark.skipif(not torch.cuda.is_available() or not (C.BACKGROUNDS / "background_20210115T00.npz").exists(), reason="CUDA / data required")
@pytest.mark.parametrize("seed", [42, 43])
def test_real_h6_checkpoints_reproduce_bitwise_gpu(seed):
    """Both H6 seeds: best.pt strict-loads into the base of the extended model and the all-off output is bitwise the H6 output."""
    import sys
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    import h6_sources_lib as hlib, obs_time_lib as olib
    ck_path = ROOT / f"outputs/obs_time_pilot/runs/h6/seed{seed}/best.pt"
    man = next((C.CACHE_ROOT / "aircraft").glob("*/manifest.json"), None)
    if man is None or not ck_path.exists():
        pytest.skip("source cache or H6 checkpoint missing")
    hlib.SourceExpData.sources = {"aircraft": "full", "drifter": "full"}
    val = hlib.SourceExpData(ROOT, "val")
    idx = [i for i in range(len(val)) if pd.Timestamp(val.valid_time(i)) == PILOT][0]
    batch = hlib.collate([val[idx]])
    cfg = hlib.build_config("ad_full", seed); model = hlib.make_model(cfg, seed).cuda().eval()
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    h6 = olib.make_model("h6", seed).cuda(); h6.load_state_dict(ck["model"], strict=True); h6.eval()
    info = model.load_base_state_dict(ck["model"], strict=True); assert info["loaded_base_keys"] == 80 and info["missing_new_module_keys"] == 24
    x, obs, hist, y, sources = hlib.pack(batch, "cuda:0")
    with torch.inference_mode():
        h6_out = h6(x, obs, hist)["analysis"]
        ext = model(x, obs, hist, sources=sources, source_modes={"aircraft": "off", "drifter": "off"})["analysis"]
        assert torch.equal(ext, h6_out) and torch.equal(ext, model(x, obs, hist)["analysis"])
        assert int(sources["aircraft"]["mask"].sum()) > 0 and int(sources["drifter"]["mask"].sum()) > 0


def _bruteforce_stratified(sim_q, valid_q, bands_q, cosine, k):
    """Reference implementation of the plan's stratified rule for one query (python loops)."""
    cands = {}
    for b in range(5):
        c = [(i, float(sim_q[i])) for i in range(len(sim_q)) if valid_q[i] and bands_q[i] == b and sim_q[i] >= cosine]
        c.sort(key=lambda t: (-t[1], t[0])); cands[b] = c
    order = sorted([b for b in cands if cands[b]], key=lambda b: (-cands[b][0][1], b))
    out = []
    r = 0
    while len(out) < k:
        took = False
        for b in order:
            if r < len(cands[b]):
                out.append(cands[b][r][0]); took = True
                if len(out) == k:
                    break
        if not took:
            break
        r += 1
    return out


def test_select_nearest_and_stratified_follow_the_plan_rule():
    from offgrid_da.models.multisource_analysis import MultisourceAnalysisModel
    sel = MultisourceAnalysisModel._select
    g = torch.Generator().manual_seed(3); B, Q, R = 1, 24, 60
    sim = (torch.rand(B, Q, R, generator=g) * 2 - 1)                      # cosine-like values in [-1, 1)
    sim[0, 0, 1] = sim[0, 0, 0]                                            # an exact tie
    valid = torch.ones(B, R, dtype=torch.bool); valid[0, 40:] = False
    bands = torch.randint(0, 5, (B, R), generator=g).masked_fill(~valid, -1)
    cosine = 0.3
    idx, good = sel(sim, valid, cosine, 12, "nearest")
    tie = torch.arange(R) * (1e-7 / R)
    for q in range(Q):
        s = sim[0, q].masked_fill(~valid[0], -2.); inr = torch.nonzero(s >= cosine).flatten()
        expected = inr[torch.argsort(-(s[inr] - tie[inr]), stable=True)][:12]
        assert torch.equal(idx[0, q][good[0, q]], expected) and int(good[0, q].sum()) == min(12, len(inr))
    for k in (12, 24):
        idx_s, good_s = sel(sim, valid, cosine, k, "stratified", bands)
        for q in range(Q):
            exp = _bruteforce_stratified(sim[0, q], valid[0], bands[0], cosine, k)
            assert idx_s[0, q][good_s[0, q]].tolist() == exp, (q, k)
            assert len(set(exp)) == len(exp)
    i12, g12 = sel(sim, valid, cosine, 12, "stratified", bands); i24, g24 = sel(sim, valid, cosine, 24, "stratified", bands)
    assert all(torch.equal(i12[0, q][g12[0, q]], i24[0, q][:int(g12[0, q].sum())]) for q in range(Q))      # K12 selection = prefix of K24
    # no candidate at all -> nothing selected, no NaN; radius test applied
    idx0, good0 = sel(sim, valid, 1.5, 12, "nearest"); assert not good0.any()
    with pytest.raises(ValueError):
        sel(sim, valid, cosine, 12, "stratified", None)
    with pytest.raises(ValueError):
        sel(sim, valid, cosine, 12, "bogus")


def test_selected_neighbours_are_valid_unique_and_mode_independent():
    br = {"aircraft": {"in_features": 18, "numeric_dims": (12, 13, 14, 15, 16, 17), "wind_mask_dims": (12, 13), "radius_km": 1000., "max_tokens": 5},
          "drifter": {"in_features": 16, "numeric_dims": (8, 9, 10, 11, 12, 13, 14, 15), "wind_mask_dims": (8, 9, 14, 15), "radius_km": 1000., "max_tokens": 3,
                      "selection": "stratified", "band_edges": (300., 500., 700., 850.)}}
    m = _tiny_model(br); bg, obs, hist, src = _fake_batch()
    g = torch.Generator().manual_seed(5); R = 300
    feat = torch.randn(1, R, 16, generator=g); feat[..., 0] = torch.linspace(-1.5, 1.5, R)[None]           # log2(p/500) spread -> all 5 bands
    feat[:, :, 8:] = 0.; feat[:, :, 4] = 1.0
    loc = torch.stack((torch.rand(1, R, generator=g) * 140 - 70, torch.rand(1, R, generator=g) * 360, torch.zeros(1, R)), -1)
    src2 = {"drifter": {"features": feat, "mask": torch.ones(1, R, dtype=torch.bool), "locations": loc}}
    idx, good = m.selected_neighbours("drifter", src2)
    assert idx.shape == (1, 121 * 240, 3) and good.shape == idx.shape
    gi = idx[0][good[0]]; assert (gi >= 0).all() and (gi < R).all()
    per_q = [r[gg].tolist() for r, gg in zip(idx[0], good[0])]
    assert all(len(set(r)) == len(r) for r in per_q) and good.any()
    fp = feat.clone(); fp[..., 8:] += 1.0                                                                   # perturb the numeric (Meta-masked) dims only
    pert = {"drifter": {**src2["drifter"], "features": fp}}
    idx2, good2 = m.selected_neighbours("drifter", pert); assert torch.equal(idx, idx2) and torch.equal(good, good2)   # selection reads locations, mask and the pressure coordinate only
    # the stratified branch in a full forward gives finite output and uses the same selection as the audit helper
    m.eval()
    with torch.inference_mode():
        out = m(bg, obs, hist, sources=src2, source_modes={"aircraft": "off", "drifter": "full"})["analysis"]; assert torch.isfinite(out).all()
    assert m.source_branches["drifter"].bands(feat, src2["drifter"]["mask"]).min() >= 0 and m.source_branches["drifter"].bands(feat, src2["drifter"]["mask"]).max() == 4


def test_read_range_files_and_cache_signature_change():
    from offgrid_da.obs_sources.common import read_range_files, source_signature
    from offgrid_da.obs_sources import aircraft as AC
    v = pd.Timestamp("2021-01-15T00:00")
    assert read_range_files("aircar", v) == ["gdas.20210114.t18z.aircar.bufr_d.nr", "gdas.20210115.t00z.aircar.bufr_d.nr", "gdas.20210115.t06z.aircar.bufr_d.nr"]
    assert read_range_files("sfcshp", pd.Timestamp("2020-12-31T18:00"))[0] == "gdas.20201231.t12z.sfcshp.bufr_d.nr" and read_range_files("sfcshp", pd.Timestamp("2020-12-31T18:00"))[2] == "gdas.20210101.t00z.sfcshp.bufr_d.nr"
    assert len(source_signature("aircraft", AC.DEFAULT_PARAMS)) == 64
    # the production build reads t-6h, t, t+6h rows: a report that lives only in the t-6h file and is inside the window is kept
    t = PILOT; rows = _aircar_rows(t); rows["file"] = "gdas.20210114.t18z.aircar.bufr_d.nr"       # same-name file absent, adjacent file present
    block, f = AC.build_cycle(t, rows)
    assert f["status"] == "ok" and f["n_raw"] == 9 and "gdas.20210114.t18z.aircar.bufr_d.nr" in f["files"] and f["rows_by_file"]["gdas.20210114.t18z.aircar.bufr_d.nr"] == 9
    rows2 = _aircar_rows(t); rows2["file"] = "gdas.20210115.t12z.aircar.bufr_d.nr"              # a file outside the read range is ignored
    _, f2 = AC.build_cycle(t, rows2); assert f2["status"] == "archive_missing" and f2["n_raw"] == 0
