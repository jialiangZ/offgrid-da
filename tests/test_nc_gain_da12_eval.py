"""Tests for the da_12 NC/DA observation-marginal evaluation helpers (2026-12-02).

Covers the pieces that must not silently break: NC checkpoints are loaded only
through the training-time BackgroundCorrection wrapper with strict state_dict,
a DA checkpoint is rejected, per-cycle sufficient statistics aggregate by group
NAME (the frozen core always put the background first), the moving-block
bootstrap is deterministic and shares its date resamples across groups, and the
365-day 00Z cycle-list validator reads actual valid times.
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

import eval_independent_2022_da12 as ev  # noqa: E402
import smoke_nc_gain_da12 as sk  # noqa: E402
import summarize_nc_gain_da12 as sm  # noqa: E402
import error_balanced_trainer as trainer  # noqa: E402
from offgrid_da.data.full_state_data import digest  # noqa: E402
from offgrid_da.models import CrossAttentionAnalysisModel  # noqa: E402


def _tiny_nc_checkpoint(tmp_path: Path, kind="neural_correction", channels=82):
    template = CrossAttentionAnalysisModel(channels=channels, dim=8, heads=2, depth=1)
    model = trainer.BackgroundCorrection(template)
    with torch.no_grad():
        model.output.bias.fill_(0.1)
    (tmp_path / "config.json").write_text(json.dumps({"name": "tiny", "model": {"dim": 8, "heads": 2, "depth": 1}}))
    ck = {"model": model.state_dict(),
          "signature": {"kind": kind, "config_sha256": digest(tmp_path / "config.json")}}
    torch.save(ck, tmp_path / "best.pt")
    return tmp_path / "best.pt", model


def test_nc_loader_uses_training_wrapper_and_strict_state_dict(tmp_path):
    path, trained = _tiny_nc_checkpoint(tmp_path)
    loaded = ev.load_nc_model(path, torch.device("cpu"))
    assert isinstance(loaded, trainer.BackgroundCorrection)
    for k, v in trained.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)
    x = torch.randn(1, 82, 5, 8)
    assert torch.equal(loaded(x)["analysis"], trained(x)["analysis"])


def test_nc_loader_rejects_da_checkpoint(tmp_path):
    path, _ = _tiny_nc_checkpoint(tmp_path, kind="da")
    with pytest.raises(ValueError, match="neural_correction"):
        ev.load_nc_model(path, torch.device("cpu"))


def test_nc_loader_rejects_config_mismatch(tmp_path):
    path, _ = _tiny_nc_checkpoint(tmp_path)
    (tmp_path / "config.json").write_text('{"name": "edited"}')
    with pytest.raises(ValueError, match="config.json"):
        ev.load_nc_model(path, torch.device("cpu"))


def test_nc_loader_is_strict_on_missing_key(tmp_path):
    path, _ = _tiny_nc_checkpoint(tmp_path)
    ck = torch.load(path, weights_only=False)
    del ck["model"]["output.bias"]
    ck["signature"]["config_sha256"] = digest(tmp_path / "config.json")
    torch.save(ck, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        ev.load_nc_model(path, torch.device("cpu"))


def test_background_correction_ignores_observations():
    nc = trainer.BackgroundCorrection(CrossAttentionAnalysisModel(channels=82, dim=8, heads=2, depth=1))
    x = torch.randn(1, 82, 5, 8)
    obs = {"obs_values_normalized": torch.randn(1, 4), "obs_locations": torch.tensor([[[0., 0., 0.]]] * 4),
           "obs_variables": torch.arange(4)[None], "observation_mask": torch.ones(1, 4, dtype=torch.bool)}
    changed = {**obs, "obs_values_normalized": obs["obs_values_normalized"] + 100}
    assert torch.equal(nc(x, obs)["analysis"], nc(x, changed)["analysis"])
    assert torch.equal(nc(x, obs)["analysis"], nc(x)["analysis"])


def _fake_records(groups, n=6, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        sse = rng.random(len(groups)) + 0.5
        recs.append({"valid_utc": f"2022-01-{i + 1:02d}T00:00:00", "sample_id": f"f{i}", "year": 2022,
                     "den": 10.0, "t2m_w": 10.0, "n_obs_valid": 1,
                     "sse_n": {g: list(rng.random(82)) for g in groups},
                     "t2m_sse": {g: float(sse[k]) for k, g in enumerate(groups)},
                     "dist_sse": {g: [list(rng.random(3)) for _ in range(4)] for g in groups},
                     "dist_den": [list(rng.random(3) + 0.1) for _ in range(4)],
                     "st_sse": {g: [[0.0, 0.0, 0.0]] * 2 for g in groups}, "st_n": [1, 1]})
    return recs


def test_aggregate_aligns_by_group_name_not_by_position():
    groups = ["background", "da12_s42", "da12_s43", "nc12_s42", "nc12_s43"]
    recs = _fake_records(groups)
    a = ev.aggregate(recs, groups)[0]
    b = ev.aggregate(recs, list(reversed(groups)))[0]
    for i, g in enumerate(groups):
        assert np.allclose(a[i], b[len(groups) - 1 - i])
    sub = ["nc12_s42", "background"]  # a subset that does NOT start with 'background'
    c = ev.aggregate(recs, sub)[0]
    assert np.allclose(c[0], a[3]) and np.allclose(c[1], a[0])


def test_aggregate_reproduces_sequential_accumulation():
    groups = ["background", "nc12_s42"]
    recs = _fake_records(groups, n=5, seed=3)
    sse = np.zeros((2, 82))
    for r in recs:
        sse += np.stack([r["sse_n"][g] for g in groups])
    assert np.array_equal(ev.aggregate(recs, groups)[0], sse)
    # unordered input is sorted by valid_utc before accumulation
    assert np.array_equal(ev.aggregate(list(reversed(recs)), groups)[0], sse)


def test_load_records_refuses_partial_groups(tmp_path):
    groups = ["background", "nc12_s42", "da12_s42"]
    recs = _fake_records(groups[:2])
    p = tmp_path / "per_cycle.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs))
    with pytest.raises(ValueError, match="lacks groups"):
        ev.load_records(p, groups)
    assert len(ev.load_records(p, groups[:2])) == len(recs)


def test_moving_block_bootstrap_is_deterministic_and_paired():
    rng = np.random.default_rng(1)
    sse = rng.random((60, 5)) + 1
    w = np.full(60, 3.0)
    a = sm.moving_block_bootstrap(sse, w, 7, 200, 11)
    assert a.shape == (200, 5)
    assert np.array_equal(a, sm.moving_block_bootstrap(sse, w, 7, 200, 11))
    assert not np.array_equal(a, sm.moving_block_bootstrap(sse, w, 7, 200, 12))
    sse2 = sse.copy()
    sse2[:, 3] = sse2[:, 1]  # identical per-date SSE -> identical replicates (shared date resample)
    c = sm.moving_block_bootstrap(sse2, w, 7, 200, 11)
    assert np.array_equal(c[:, 1], c[:, 3])
    # constant per-date weights w=3: a replicate is sqrt(mean_t sse_t / 3), strictly between the
    # per-date RMSE extremes sqrt(min sse / 3), sqrt(max sse / 3) for a non-degenerate series
    lo, hi = np.sqrt(sse.min(0) / 3.0), np.sqrt(sse.max(0) / 3.0)
    assert (a > lo).all() and (a < hi).all()
    assert not np.allclose(a[0], a[1])  # replicates differ
    d = sm.boot_delta_summary(a, sm.GROUPS, 7)
    assert d["mean"]["ci95"][0] <= d["mean"]["ci95"][1] and 0 <= d["mean"]["p_gt0"] <= 1


def test_year_list_validator_reads_actual_valid_times():
    class Fake:  # 4 rows per day (00/06/12/18Z) like the real manifests -> stride 4 picks daily 00Z
        year = 2022
        rows = [{"valid_utc": f"{d:%Y-%m-%d}T{h:02d}:00:00Z"}
                for d in pd.date_range("2022-01-01", "2022-12-31") for h in (0, 6, 12, 18)]

        def __len__(self):
            return len(self.rows)

    ds = Fake()
    info, idxs = sk.check_year_list(ds, 4, 0)
    assert info["ok"] and len(idxs) == 365 and info["all_00z"] and info["n_days_covered"] == 365
    ds.rows[40]["valid_utc"] = "2022-01-11T06:00:00Z"  # a selected slot (day 11, 00Z) moved to 06Z
    info, _ = sk.check_year_list(ds, 4, 0)
    assert not info["ok"] and not info["all_00z"] and info["hours"] == [0, 6]
    assert info["missing_days"] == [] and info["duplicates"] == 0  # the day is still covered, at the wrong hour
    ds.rows[40]["valid_utc"] = "2022-01-12T00:00:00Z"  # now day 11 is missing and day 12 duplicated
    info, _ = sk.check_year_list(ds, 4, 0)
    assert not info["ok"] and info["missing_days"] == ["2022-01-11"] and info["duplicates"] == 1


def test_deltas_sign_convention():
    r = {"background": 0.40, "nc12_s42": 0.35, "nc12_s43": 0.36, "da12_s42": 0.34, "da12_s43": 0.35}
    d = sm.deltas(r)
    assert d["s42"] == pytest.approx(0.01) and d["s43"] == pytest.approx(0.01) and d["mean"] == pytest.approx(0.01)
    assert d["improvement_pct_mean"] == pytest.approx(100 * 0.01 / 0.355)


def test_rmse_from_pools_sse_before_sqrt():
    # per-date RMSE 1 and 3 with weights 1 and 3: pooled = sqrt((1*1 + 9*3) / 4) = sqrt(7), not the daily mean (2)
    sse = np.array([[1.0], [27.0]])  # already weighted: weight * rmse^2
    w = np.array([1.0, 3.0])
    assert sm.rmse_from(sse, w)[0] == pytest.approx(np.sqrt(7.0))
    # bootstrap with one block spanning all dates is the identity resample -> exactly the pooled RMSE
    rep = sm.moving_block_bootstrap(np.hstack([sse, sse]), w, 2, 10, 5)
    assert np.allclose(rep, np.sqrt(7.0))


def test_stratified_delta_uses_the_stratum_denominator():
    w = np.array([1.0, 1.0, 2.0, 2.0])
    v = np.array([1.0, 1.0, 9.0, 9.0])  # per-date RMSE^2
    sse = (w * v)[:, None, None] * np.ones((1, 5, 1))  # per-date SSE = w * v, identical for all groups
    out = sm.stratified_delta(sse, w, np.ones(4, bool), sm.GROUPS)
    weighted = np.sqrt((w * v).sum() / w.sum())  # 38/6
    unweighted = np.sqrt(v.mean())  # 20/4 - what an unweighted denominator would give
    assert all(out["rmse"][g] == pytest.approx(weighted) for g in sm.GROUPS)
    assert not np.isclose(weighted, unweighted)
    assert out["delta_mean"] == pytest.approx(0.0)
    out2 = sm.stratified_delta(sse, w, np.array([True, True, False, False]), sm.GROUPS)  # the two unit-weight dates
    assert out2["rmse"]["background"] == pytest.approx(1.0)
