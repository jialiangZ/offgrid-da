"""Tests for Step 8 (heldout-station verification + dewpoint masking) helpers, 2026-12-02.

Pure-logic checks without the datasets: dewpoint masking is exactly the var-3 tokens and is
equivalent to physically removing them (traditional_da convention), heldout T2M selection,
nearest-input distances, per-date / per-station sufficient statistics, the paired moving-block
weights, the pre-specified sign conventions and the 365-day validator.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_heldout_station_da12 as ev  # noqa: E402
import summarize_step8_heldout as sm  # noqa: E402
from offgrid_da.models import CrossAttentionAnalysisModel  # noqa: E402
from step3_obs_content_diag import OBS_KEYS  # noqa: E402


def _obs(n=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    var = torch.tensor([0, 1, 2, 3, 4] * (n // 5))[None]
    return {"obs_values_normalized": torch.randn(1, n, generator=g),
            "obs_locations": torch.stack([torch.rand(1, n, generator=g) * 160 - 80, torch.rand(1, n, generator=g) * 360,
                                          torch.rand(1, n, generator=g) * 2000], -1),
            "obs_time_offsets": -torch.rand(1, n, generator=g) * 60,
            "obs_variables": var, "obs_sources": torch.zeros(1, n, dtype=torch.long),
            "obs_quality": torch.full((1, n), 3, dtype=torch.long), "observation_mask": torch.ones(1, n, dtype=torch.bool)}


def test_mask_dewpoint_masks_exactly_dewpoint_and_keeps_shapes():
    obs = _obs()
    m = ev.mask_dewpoint(obs)
    assert m["observation_mask"].dtype == torch.bool
    assert torch.equal(~m["observation_mask"], obs["obs_variables"] == 3)
    assert all(m[k].shape == v.shape for k, v in obs.items())
    assert int(m["observation_mask"].sum()) == int((obs["obs_variables"] != 3).sum())
    # other keys untouched
    assert torch.equal(m["obs_values_normalized"], obs["obs_values_normalized"])


def test_masking_equals_physical_removal_on_a_trained_like_model():
    torch.manual_seed(0)
    model = CrossAttentionAnalysisModel(channels=82, dim=8, heads=2, depth=2, radius_km=20000.0, max_neighbors=64)
    with torch.no_grad():  # make the attention pathway matter (zero-initialised output would hide differences)
        model.output.weight.normal_(0, 0.05)
    x = torch.randn(1, 82, 6, 10)
    obs = _obs(60)
    obs["observation_mask"][0, 3] = False  # a pre-masked non-dewpoint token stays masked
    masked, removed = ev.mask_dewpoint(obs), ev.remove_dewpoint(obs)
    assert removed["obs_values_normalized"].shape[1] == int((obs["obs_variables"][0] != 3).sum())
    with torch.inference_mode():
        a, b = model(x, masked)["analysis"], model(x, removed)["analysis"]
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    with torch.inference_mode():
        full = model(x, obs)["analysis"]
    assert not torch.allclose(full, a)  # masking dewpoint must change the output


def test_heldout_t2m_selects_only_unmasked_finite_t2m():
    var = torch.tensor([[0, 3, 0, 0, 4, 0]])
    batch = {"heldout_obs_variables": var, "heldout_obs_mask": torch.tensor([[True, True, True, False, True, True]]),
             "heldout_obs_locations": torch.tensor([[[1., 2., 3.], [4., 5., 6.], [float("nan"), 1., 1.], [7., 8., 9.], [1., 1., 1.], [0., 0., 0.]]]),
             "heldout_obs_values": torch.tensor([[280., 270., 281., 282., 101325., 283.]]),
             "heldout_obs_time_offsets": torch.tensor([[0., -10., -5., -1., -2., -3.]]),
             "heldout_obs_quality": torch.tensor([[3, 3, 3, 3, 3, 2]]),
             "heldout_station_ids": [["A", "B", "C", "D", "E", "F"]]}
    h = ev.heldout_t2m(batch)
    # A (var 0, unmasked, finite) and F qualify; B is dewpoint, C has a NaN location, D is masked, E is MSLP
    assert h["station"] == ["A", "F"] and h["t_obs"].tolist() == [280.0, 283.0] and h["quality"].tolist() == [3, 2]


def test_nearest_input_distance():
    tree_batch = {"obs_variables": torch.tensor([[0, 3]]), "observation_mask": torch.tensor([[True, True]]),
                  "obs_locations": torch.tensor([[[0., 0., 0.], [10., 90., 0.]]])}
    d_any = ev.nearest_input_km(tree_batch, np.array([0.0, 0.0, 45.0]), np.array([1.5, 0.0, 0.0]))
    d_t2m = ev.nearest_input_km(tree_batch, np.array([0.0, 0.0, 45.0]), np.array([1.5, 0.0, 0.0]), only_t2m=True)
    assert d_any[1] == pytest.approx(0.0, abs=1e-9)
    assert d_t2m[1] == pytest.approx(0.0, abs=1e-9)
    assert d_any[0] == pytest.approx(6371.0 * np.deg2rad(1.5), rel=1e-6)  # 1.5 deg along the equator
    assert (d_any <= d_t2m + 1e-9).all()  # the nearest T2M token can only be farther
    assert np.isinf(ev.nearest_input_km({"obs_variables": torch.tensor([[3]]), "observation_mask": torch.tensor([[True]]),
                                        "obs_locations": torch.tensor([[[0., 0., 0.]]])}, np.array([0.]), np.array([0.]), True)[0])


def _records(n_days=20, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    stations = ["S%d" % i for i in range(6)]
    for d in range(n_days):
        k = 5 + d % 4
        t_obs = 280 + rng.random(k) * 10
        rec = {"valid_utc": (pd.Timestamp("2022-01-01") + pd.Timedelta(days=d)).isoformat(), "sample_id": f"s{d}", "year": 2022,
               "n_input_valid": 100, "n_td_masked": 20, "den": 10.0, "sse_n": {a: list(rng.random(82)) for a in ev.ARMS},
               "t2m_sse": {a: float(rng.random()) for a in ev.ARMS}, "qc_report": {},
               "heldout_t2m": {"station": [stations[i % 6] for i in range(k)], "lat": list(rng.random(k)), "lon": list(rng.random(k)), "elev_m": list(rng.random(k) * 2000),
                               "toff_min": list(-rng.random(k) * 60), "t_obs": t_obs.tolist(), "quality": [3] * k,
                               "dist_any_km": list(rng.random(k) * 1500), "dist_t2m_km": list(rng.random(k) * 1500),
                               "h": {a: (t_obs + rng.normal(0, s, k)).tolist() for a, s in [(x, 0.5) for x in ev.ARMS] + [("era5", 0.3)]}}}
        recs.append(rec)
    return recs


def test_flatten_and_errors():
    recs = _records()
    rep, e, e_era = sm.flatten(recs)
    assert len(rep["t_obs"]) == sum(len(r["heldout_t2m"]["t_obs"]) for r in recs)
    assert rep["date"].max() == len(recs) - 1
    np.testing.assert_allclose(e["da12_s42"][:5], np.array(recs[0]["heldout_t2m"]["h"]["da12_s42"]) - np.array(recs[0]["heldout_t2m"]["t_obs"]))
    np.testing.assert_allclose(e_era["nc12_s42"][:5], np.array(recs[0]["heldout_t2m"]["h"]["nc12_s42"]) - np.array(recs[0]["heldout_t2m"]["h"]["era5"]))


def test_per_date_and_station_statistics():
    recs = _records()
    rep, e, _ = sm.flatten(recs)
    sidx, stations = sm.station_index(rep["station"])
    assert len(stations) == 6 and sidx.max() == 5
    sse, cnt = sm.per_date_sse(e, rep["date"], len(recs))
    assert cnt.sum() == len(rep["t_obs"]) and (cnt > 0).all()
    r = sm.rmse_from_sse(sse, cnt)
    direct = np.sqrt(np.mean(e["da12_s42"] ** 2))
    assert r[list(e).index("da12_s42")] == pytest.approx(direct)
    # masked subset
    m = rep["dist_any_km"] < 500
    sse_m, cnt_m = sm.per_date_sse(e, rep["date"], len(recs), m)
    assert cnt_m.sum() == m.sum()
    assert sm.rmse_from_sse(sse_m, cnt_m)[list(e).index("da12_s42")] == pytest.approx(np.sqrt(np.mean(e["da12_s42"][m] ** 2)))
    # per-station equal weight differs from pooled unless every station has the same count
    sse_ds, cnt_ds = sm.per_date_station_sse(e, rep["date"], sidx, len(recs), len(stations))
    assert cnt_ds.sum() == len(rep["t_obs"])
    r_st = sm.station_equal(sse_ds, cnt_ds)
    per_st = np.array([np.mean(e["da12_s42"][sidx == i] ** 2) for i in range(len(stations))])
    assert r_st[list(e).index("da12_s42")] == pytest.approx(np.sqrt(per_st.mean()))


def test_mbb_weights_are_paired_deterministic_and_complete():
    W, idx = sm.mbb_weights(30, 7, 50, 3)
    assert W.shape == (50, 30) and (W.sum(1) == 30).all() and idx.shape == (50, 30)
    assert np.array_equal(W, sm.mbb_weights(30, 7, 50, 3)[0]) and not np.array_equal(W, sm.mbb_weights(30, 7, 50, 4)[0])
    # replicate RMSE with W equals the per-replicate pooled RMSE computed from the drawn indices
    recs = _records(30)
    rep, e, _ = sm.flatten(recs)
    sse, cnt = sm.per_date_sse(e, rep["date"], 30)
    rw = sm.rmse_from_sse(sse, cnt, W)
    a = list(e).index("nc12_s42")
    manual = []
    for row in idx:  # every drawn date enters with its multiplicity; the count follows the same weights
        mult = np.bincount(row, minlength=30)[rep["date"]]
        manual.append(np.sqrt(np.sum(e["nc12_s42"] ** 2 * mult) / mult.sum()))
    assert np.allclose(rw[:, a], manual)


def test_delta_sign_conventions():
    gi = {a: i for i, a in enumerate(sm.ALL)}
    r = np.array([3.0, 2.5, 2.5, 2.0, 2.0, 2.8, 2.8, 2.2])  # bg, nc42, nc43, da42, da43, datd42, datd43, era5
    d = sm.deltas(r, gi)
    assert d["G"]["mean"] == pytest.approx(0.5) and d["C"]["mean"] == pytest.approx(0.8) and d["NC_minus_DAtd"]["mean"] == pytest.approx(-0.3)
    assert d["G_pct_vs_NC_mean"] == pytest.approx(20.0)
    rb = np.stack([r, r + 0.1])  # a uniform shift cancels in paired differences
    assert (sm.deltas(rb, gi)["G"]["mean"] == 0.5).all()


def test_load_rejects_incomplete_year(tmp_path):
    recs = _records(364)
    p = tmp_path / "per_cycle_2022_o0.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    with pytest.raises(ValueError, match="365-day"):
        sm.load(tmp_path, 2022, 0)
    recs2 = _records(365)
    p.write_text("\n".join(json.dumps(r) for r in recs2))
    recs_out, info = sm.load(tmp_path, 2022, 0)
    assert info["ok"] and len(recs_out) == 365 and recs_out[0]["valid_utc"].startswith("2022-01-01")


def test_load_records_refuses_partial_arms(tmp_path):
    recs = _records(3)
    del recs[1]["heldout_t2m"]["h"]["da12td_s43"]
    p = tmp_path / "per_cycle.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    with pytest.raises(ValueError, match="lacks arms"):
        ev.load_records(p)
