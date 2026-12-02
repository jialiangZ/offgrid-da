"""Tests for the Step 7 82-channel supplement (2026-12-02): pure-logic checks plus the T2M anchor
against the real Step 7 per-cycle statistics (skipped when the outputs are absent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import summarize_channels82_da12 as sc  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS, LEVEL, PRESSURE, SURFACE  # noqa: E402


def test_channel_units_follow_channel_order():
    u = sc.channel_units()
    assert len(u) == 82 and u[:4] == ["m/s", "m/s", "K", "Pa"]
    assert u[4 + 13 * 5] == "Pa/s" and u[4 + 13 * 4 + 2] == "kg/kg" and u[4 + 13 * 0 + 5] == "m2/s2"


def test_per_channel_rmse_pools_before_sqrt_per_seed():
    rng = np.random.default_rng(0)
    sse = rng.random((5, 5, 82)) + 0.1
    den = np.full(5, 7.0)
    std = np.linspace(0.5, 2.0, 82)
    r = sc.per_channel_rmse(sse, den, std)
    for g in range(5):
        for c in (0, 2, 40, 81):
            assert r[g, c] == pytest.approx(np.sqrt(sse[:, g, c].sum() / den.sum()) * std[c])
    assert not np.allclose(r, np.sqrt(sse / den[:, None, None]).mean(0) * std)  # not the mean of daily RMSE


def test_gains_sign_and_seed_mean():
    r = np.zeros((5, 82))
    gi = {g: i for i, g in enumerate(sc.GROUPS)}
    r[gi["nc12_s42"], 3] = 2.0; r[gi["da12_s42"], 3] = 1.5     # G42 = +0.5
    r[gi["nc12_s43"], 3] = 3.0; r[gi["da12_s43"], 3] = 2.0     # G43 = +1.0
    G = sc.gains(r)
    assert G["G_s42"][3] == pytest.approx(0.5) and G["G_s43"][3] == pytest.approx(1.0) and G["G_mean"][3] == pytest.approx(0.75)
    assert G["rel_pct_mean"][3] == pytest.approx(100 * 0.75 / 2.5)  # NC mean = 2.5
    assert G["bg_minus_NC"][3] == pytest.approx(-2.5)


def test_longest_negative_run():
    assert sc.longest_negative_run(np.array([False, True, True, False, True])) == 2
    assert sc.longest_negative_run(np.array([True] * 13)) == 13
    assert sc.longest_negative_run(np.array([False] * 13)) == 0


def test_mbb_weights_deterministic_and_complete():
    W = sc.mbb_weights(365, 7, 50, 20261202)
    assert W.shape == (50, 365) and (W.sum(1) == 365).all()
    assert np.array_equal(W, sc.mbb_weights(365, 7, 50, 20261202))
    assert not np.array_equal(W, sc.mbb_weights(365, 3, 50, 20261202))


def test_analyse_flags_and_structure():
    rng = np.random.default_rng(1)
    gi = {g: i for i, g in enumerate(sc.GROUPS)}
    sse = rng.random((30, 5, 82)) + 0.1
    for s in (42, 43):  # DA slightly better than NC everywhere by construction ...
        sse[:, gi[f"da12_s{s}"]] = sse[:, gi[f"nc12_s{s}"]] * 0.9
    sse[:, gi["da12_s42"], 69:71] *= 1.2; sse[:, gi["da12_s43"], 69:71] *= 1.2  # ... except w at 50/100 hPa
    den = np.full(30, 3.0)
    std = np.ones(82)
    res, _ = sc.analyse(sse, den, std, {"block_lengths": [7], "n_boot": 100, "seed": 1})
    assert res["G_s42"][69] < 0 and res["G_s43"][69] < 0 and res["G_s43"][70] < 0
    assert res["upper_air_structure"]["vertical_velocity"]["levels_degraded_both_seeds"] == [50, 100]
    assert res["upper_air_structure"]["vertical_velocity"]["longest_consecutive_degradation_both_seeds"] == 2
    assert res["upper_air_structure"]["geopotential"]["longest_consecutive_degradation_both_seeds"] == 0
    assert len(res["boot_main"]["G_mean_ci95_lo"]) == 82 and res["n_channels_both_seeds_neg"] >= 2


@pytest.mark.skipif(not Path("outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl").exists(), reason="Step 7 outputs absent")
def test_t2m_anchor_matches_step7():
    sse, den, worst = sc.load_sse(Path("outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl"), 2022)
    assert worst == 0.0 and sse.shape == (365, 5, 82)
    norm = json.loads(Path("outputs/single_da_12_aifs_background/normalization.json").read_text())
    ls = json.loads(Path("outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    std = np.array(norm["input_std"])
    r = sc.per_channel_rmse(sse, den, std)
    G = sc.gains(r)
    assert G["G_mean"][sc.T2M] == pytest.approx(0.002337, abs=1e-6)
    assert np.isclose(std[sc.T2M], ls["physical_std"][sc.T2M])  # T2M scale kept from the legacy normalisation
    assert not np.allclose(std, ls["physical_std"])              # ... but the other channels were refit on AIFS
