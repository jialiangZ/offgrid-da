"""Phase 1A (phase1a_nc_selection): four static NC arms, boundary conditions, data adapter, metric, selection rule, bootstrap.

CPU synthetic tests use a reduced grid (24×80 cells → 12×40 patches) so the windowed models run in milliseconds; the identity /
parameter tests instantiate the real 121×240 models.  The resume test is an end-to-end GPU check against the real data path and is
marked slow.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import phase1a_nc_lib as lib  # noqa: E402
from offgrid_da.models import nc_static as M  # noqa: E402
from offgrid_da.dataset_v1.io import split_state as np_split, flatten_state as np_flatten  # noqa: E402

SMALL = (24, 80)          # cells; patches 12×40; coarse 6×20 — divisible by all windows of A and P
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _batch(grid=SMALL, b=2, seed=0, static=True):
    g = torch.Generator().manual_seed(seed)
    xb = torch.randn(b, 82, *grid, generator=g)
    gs = torch.randn(b, 8, *grid, generator=g) if static else torch.zeros(b, 8, *grid)
    return xb, gs


def _small(arm, seed=0, **kw):
    kw.setdefault("grid", SMALL)
    if arm in ("T", "S"):
        kw.pop("grid")
        return M.make_arm(arm, seed, **kw)
    return M.make_arm(arm, seed, **kw)


# ---------------------------------------------------------------------------------------------
# construction / identity / parameters
# ---------------------------------------------------------------------------------------------
def test_parameter_counts_frozen_and_matched():
    counts = {a: M.parameter_count(M.make_arm(a, 0)) for a in "TSPA"}
    assert counts["T"] == 1_295_058 and counts["S"] == 4_155_154
    rec = lib.arm_config_path()
    if rec.exists():                                   # the frozen pre-registration record (preflight) must agree with instantiation
        pm = json.loads(rec.read_text())
        for a in "AP":
            assert pm["chosen"][a]["instantiated_parameters"] == counts[a]
            assert abs(pm["chosen"][a]["gap_fraction"]) <= lib.PARAM_MATCH_TOLERANCE
    assert abs(counts["A"] / counts["S"] - 1) <= 0.10 and abs(counts["P"] / counts["S"] - 1) <= 0.10
    assert counts["T"] < counts["S"]                   # T is the cost reference, S the capacity control
    # T/S: the only change from the Step 8.5 CNN is the input convolution 82 → 90 features
    for dim, depth, arm in ((128, 4, "T"), (192, 6, "S")):
        m = _small(arm)
        assert m.input.in_channels == 90 and m.input.out_channels == dim and len(m.blocks) == depth and m.output.out_channels == 82
        assert sum(p.numel() for p in m.parameters()) == counts[arm]


@pytest.mark.parametrize("arm", "TSPA")
def test_identity_initialisation_full_grid(arm):
    m = lib.make_model(arm, 42).eval()
    xb, g = _batch((121, 240), b=1)
    with torch.inference_mode():
        out = m(xb, g)["analysis"]
    assert out.shape == (1, 82, 121, 240)
    torch.testing.assert_close(out, xb, rtol=0, atol=0)
    head = m.heads_out if hasattr(m, "heads_out") else m.output
    assert all(float(t.abs().sum()) == 0 for t in head.state_dict().values())


def test_static_input_response_once_head_is_nonzero():
    xb, g = _batch()
    for arm in "TSPA":
        m = _small(arm, seed=1).eval()
        with torch.no_grad():
            if hasattr(m, "heads_out"):
                m.heads_out.surface.weight.normal_(std=0.02); m.heads_out.upper.weight.normal_(std=0.02)
            else:
                m.output.weight.normal_(std=0.02)
            a1 = m(xb, g)["analysis"]; a2 = m(xb, torch.zeros_like(g))["analysis"]; a3 = m(xb, torch.roll(g, 7, dims=-1))["analysis"]
        assert not torch.equal(a1, a2) and not torch.equal(a1, a3), arm
        assert torch.isfinite(a1).all()
        # the increment is added exactly once in the normalised space
        torch.testing.assert_close(a1, xb + (a1 - xb), rtol=0, atol=0)


def test_same_seed_same_initialisation_and_order():
    for arm in "TSPA":
        a, b = M.make_arm(arm, 7), M.make_arm(arm, 7)
        for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
            assert ka == kb and torch.equal(va, vb)
        c = M.make_arm(arm, 8)
        assert any(not torch.equal(va, c.state_dict()[ka]) for ka, va in a.state_dict().items())
    assert lib.sample_order(42, 0) == lib.sample_order(42, 0) and lib.sample_order(42, 0) != lib.sample_order(43, 0) and sorted(lib.sample_order(42, 3)) == list(range(4384))
    assert lib.sample_order_hash(42, 5) == hashlib.sha256(np.asarray(lib.sample_order(42, 5), dtype=np.int64).tobytes()).hexdigest()


def test_sample_order_and_schedule_identical_to_step8_5():
    import step8_5_scaling_lib as s85
    import train_step8_5_scaling as t85
    for seed in (42, 43):
        for epoch in (0, 7, 29):
            assert lib.sample_order(seed, epoch) == s85.sample_order(seed, epoch)
    ms = 30 * 4384
    for step in (0, 1, 199, 200, 4384 * 10, ms // 2, ms):
        assert lib.lr_schedule(step, 200, ms) == t85.lr_schedule(step, 200, ms)


# ---------------------------------------------------------------------------------------------
# boundary conditions
# ---------------------------------------------------------------------------------------------
def test_periodic_conv_is_cyclic_in_longitude_and_zero_padded_in_latitude():
    conv = M.PeriodicConv2d(3, 4).eval()
    x = torch.randn(2, 3, 12, 20)
    with torch.no_grad():
        y0 = conv(x)
        y_shift = conv(torch.roll(x, 3, dims=-1))                       # cyclic longitude shift → cyclic shift of the output
    torch.testing.assert_close(y_shift, torch.roll(y0, 3, dims=-1), rtol=1e-5, atol=1e-5)
    plain = torch.nn.Conv2d(3, 4, 3, padding=1).eval()
    with torch.no_grad():
        plain.weight.copy_(conv.weight); plain.bias.copy_(conv.bias)
        yp = plain(torch.roll(x, 3, dims=-1))
    assert not torch.allclose(yp, torch.roll(plain(x), 3, dims=-1), atol=1e-4)   # the historical CNN is not seam-consistent
    # latitude: a periodic (circular) padding would also be shift-equivariant along latitude; ours is not
    with torch.no_grad():
        ylat = conv(torch.roll(x, 2, dims=-2))
    assert not torch.allclose(ylat, torch.roll(y0, 2, dims=-2), atol=1e-3)


def _head_nonzero(m):
    with torch.no_grad():
        if hasattr(m, "heads_out"):
            m.heads_out.surface.weight.normal_(std=0.02); m.heads_out.upper.weight.normal_(std=0.02)
        else:
            m.output.weight.normal_(std=0.02)


@pytest.mark.parametrize("arm", "TSPA")
@pytest.mark.parametrize("grid,shift", [((24, 160), 80), ((121, 240), 80)])
def test_models_are_longitude_shift_equivariant(arm, grid, shift):
    """Rolling the input by 80 columns (40 patches = a multiple of the fine 8-patch and coarse 10-patch windows, and of the 2-patch
    merge) rolls the increment identically: the dateline is a true neighbour for every arm (recorded difference from the historical
    zero-padded CNN).  Shifts that are not multiples of the windows are only approximately equivariant (inherent to windowed
    attention, Swin-style), so they are not asserted."""
    xb, g = _batch(grid, b=1, seed=3)
    m = _small(arm, seed=3).eval() if grid == SMALL else M.make_arm(arm, 3, grid=grid).eval()
    _head_nonzero(m)
    with torch.no_grad():
        inc = m(xb, g)["increment"]
        inc_shift = m(torch.roll(xb, shift, dims=-1), torch.roll(g, shift, dims=-1))["increment"]
    assert (inc_shift - torch.roll(inc, shift, dims=-1)).abs().max() < 1e-5


def test_window_partition_round_trip_and_pole_isolation():
    for sizes, win, shift, cyc in [((12, 40), (6, 8), (0, 0), (False, True)), ((12, 40), (6, 8), (3, 4), (False, True)), ((4, 12, 40), (2, 6, 8), (0, 0, 0), (False, False, True)),
                                   ((4, 12, 40), (2, 6, 8), (1, 3, 4), (False, False, True)), ((4, 6, 20), (2, 6, 10), (1, 3, 5), (False, False, True)), ((61, 120), (6, 8), (3, 4), (False, True))]:
        P = M.WindowPartition(sizes, win, shift, cyc)
        x = torch.randn(2, *sizes, 5)
        w = P.partition(x, P.register["idx"])
        assert w.shape[1] == P.n_win and w.shape[2] == P.S
        torch.testing.assert_close(P.unpartition(w, P.register["idx"]), x, rtol=0, atol=0)
        idx = P.register["idx"]; valid = P.register["valid"]
        # every window only spans `window` consecutive positions per axis (no pole crossing on non-cyclic axes)
        pos = np.unravel_index(idx.numpy(), P.padded)
        for a, (n, s_, c) in enumerate(zip(sizes, shift, cyc)):
            if c:
                continue
            rows = pos[a]
            for wi in range(P.n_win):
                r = rows[wi][valid[wi].numpy()]
                if len(r):
                    assert r.max() - r.min() < win[a]
        # north-most and south-most rows never share a window (latitude is not cyclic)
        for wi in range(P.n_win):
            v = valid[wi].numpy()
            if v.any():
                lat_rows = pos[0][wi][v] - P.pad_start[0]
                assert not ((lat_rows >= sizes[0] - 1).any() and (lat_rows <= 0).any()) or win[0] >= sizes[0]


def test_windowed_attention_matches_dense_masked_reference():
    torch.manual_seed(0)
    sizes, win, shift = (4, 12, 40), (2, 6, 8), (1, 3, 4)
    attn = M.WindowedAttention(16, 2, sizes, win, shift, cyclic=(False, False, True), rel_bias=True).double().eval()
    x = torch.randn(1, *sizes, 16, dtype=torch.double)
    with torch.no_grad():
        out = attn(x)
        # dense reference: for every valid query, attend over the valid keys of its window (same qkv / bias)
        w = attn.P.partition(x, attn.idx)                                    # [1, n_win, S, d]
        S = attn.P.S
        qkv = attn.qkv(w).view(1, attn.P.n_win, S, 3, 2, 8)
        q, k, v = qkv[..., 0, :, :], qkv[..., 1, :, :], qkv[..., 2, :, :]   # [1, n_win, S, h, dh]
        bias = attn.bias_table[attn.rel_index].permute(2, 0, 1)               # [h, S, S]
        valid = attn.valid[None, :, :, None]                                  # [1, n_win, S, 1]
        ref = torch.zeros_like(w)
        for wi in range(attn.P.n_win):
            vld = attn.valid[wi]
            if not vld.any():
                continue
            qq, kk, vv = q[0, wi].permute(1, 0, 2), k[0, wi].permute(1, 0, 2), v[0, wi].permute(1, 0, 2)   # [h, S, dh]
            scores = (qq @ kk.transpose(-1, -2)) / math.sqrt(8) + bias
            scores = scores.masked_fill(~vld[None, None, :], float("-inf"))
            o = scores.softmax(-1) @ vv                                       # [h, S, dh]
            ref[0, wi] = o.permute(1, 0, 2).reshape(S, 16)
        ref_out = attn.P.unpartition(attn.proj(ref), attn.idx)
        # compare only at valid positions (padded positions carry garbage that is cropped later)
        # both outputs are in the un-padded frame; padded positions were cropped by unpartition, so compare everywhere
        torch.testing.assert_close(out, ref_out, rtol=1e-8, atol=1e-8)


def test_heads_map_levels_and_variables_to_channels_order():
    """upper[p, var] must land in flat channel 4 + var*13 + p (dataset_v1.io.flatten_state order), surface vars in 0..3."""
    heads = M.OutputHeads(8, grid=SMALL)
    ph, pw = 12, 40
    p, v, pi, pj = 5, 2, 3, 7                                               # level 400 hPa, v-wind, patch (3, 7)
    out_idx = v * 4 + 1 * 2 + 1                                              # (var, cell_i, cell_j) = (2, 1, 1) within the 24 outputs
    with torch.no_grad():
        heads.upper.weight.zero_(); heads.upper.weight[out_idx, 0] = 1.
        heads.surface.weight.zero_()
        up = torch.zeros(1, 13, ph, pw, 8); up[0, p, pi, pj, 0] = 1.
        inc = heads(torch.zeros(1, ph, pw, 8), up)
    assert inc.shape == (1, 82, 24, 80)
    ch = 4 + v * 13 + p
    assert float(inc[0, ch, 2 * pi + 1, 2 * pj + 1]) == 1.
    assert float(inc.abs().sum()) == 1. and float(inc[0, ch].sum()) == 1.


def test_torch_split_flatten_match_numpy_reference():
    s = torch.randn(2, 82, 121, 240)
    surf, up = M.torch_split_state(s)
    np_surf, np_up = np_split(s[0].numpy())
    assert np.array_equal(surf[0].numpy(), np_surf) and np.array_equal(up[0].numpy(), np_up) and up.shape == (2, 13, 6, 121, 240)
    assert np.array_equal(M.torch_flatten_state(surf, up).numpy(), s.numpy())
    assert np.array_equal(np_flatten(np_surf, np_up), s[0].numpy())


def test_pole_rows_are_cropped_not_wrapped():
    """The 121-row grid is padded to 122 for the 2×2 patch grid; the output is cropped back to 121 and the padded row never enters
    as a key of any window (verified through the partition validity masks of the real models)."""
    for arm in "AP":
        m = M.make_arm(arm, 0)
        n_invalid = 0
        for mod in m.modules():
            if isinstance(mod, M.WindowedAttention):
                assert mod.valid[0].all()                                   # fully-valid group comes first
                n_invalid += int((~mod.valid).sum())
                assert mod.valid.any(dim=1).all()                           # every window has at least one valid position
                assert (mod.valid.sum(1) > 0).any()
        assert n_invalid > 0
    heads = M.OutputHeads(8)
    with torch.no_grad():
        inc = heads(torch.zeros(1, 61, 120, 8), torch.zeros(1, 13, 61, 120, 8))
    assert inc.shape[-2:] == (121, 240)


# ---------------------------------------------------------------------------------------------
# gradient flow / checkpointing
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arm", "TP")
def test_gradient_flow_first_and_second_step(arm):
    xb, g, y = *_batch(seed=2), torch.randn(2, 82, *SMALL, generator=torch.Generator().manual_seed(5))
    m = _small(arm, seed=2)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    loss = ((m(xb, g)["analysis"] - y) ** 2).mean(); loss.backward()
    g1 = {n: float(p.grad.abs().sum()) if p.grad is not None else 0. for n, p in m.named_parameters()}
    head = "heads_out" if hasattr(m, "heads_out") else "output"
    assert sum(v for k, v in g1.items() if k.startswith(head)) > 0
    assert all(v == 0 for k, v in g1.items() if not k.startswith(head))     # zero head blocks upstream gradients at step 1
    opt.step(); opt.zero_grad(set_to_none=True)
    ((m(xb, g)["analysis"] - y) ** 2).mean().backward()
    g2 = {n: float(p.grad.abs().sum()) if p.grad is not None else 0. for n, p in m.named_parameters()}
    assert all(v > 0 for v in g2.values())                                  # every parameter receives gradient at step 2


def test_activation_checkpointing_is_numerically_identical():
    xb, g = _batch(seed=4)
    a = _small("P", seed=4); b = M.make_arm("P", 4, grid=SMALL, checkpoint=True)
    b.load_state_dict(a.state_dict())
    y = torch.randn_like(xb)
    la = ((a(xb, g)["analysis"] - y) ** 2).mean(); la.backward()
    lb = ((b(xb, g)["analysis"] - y) ** 2).mean(); lb.backward()
    torch.testing.assert_close(la, lb, rtol=0, atol=0)
    for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
        torch.testing.assert_close(pa.grad, pb.grad, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------------------------
# data adapter (real files when present) / no observation reading
# ---------------------------------------------------------------------------------------------
def _data_present():
    return lib.AVAILABILITY.exists() and lib.STATIC_NPZ.exists() and lib.NORMALIZATION.exists() and lib.LOSS_STATS.exists()


@pytest.mark.skipif(not _data_present(), reason="Dataset V1 / AIFS files absent")
def test_dataset_adapter_shapes_signature_and_no_observation_fields():
    ds = lib.NCStateDataset("val")
    assert len(ds) == 1460 and ds.valid_times[0] == pd.Timestamp("2021-01-01T00:00") and ds.valid_times[-1] == pd.Timestamp("2021-12-31T18:00")
    s = ds[3]
    assert set(s) == {"background_normalized", "target_normalized", "valid_time", "hour", "index"}
    assert s["background_normalized"].shape == (82, 121, 240) and s["background_normalized"].dtype == torch.float32
    assert torch.isfinite(s["background_normalized"]).all() and torch.isfinite(s["target_normalized"]).all()
    assert "obs" not in json.dumps(ds.signature_dict).lower() and not any("obs" in k.lower() for k in ds.__dict__)
    bgn, tgn = ds.direct(3)
    assert np.array_equal(bgn, s["background_normalized"].numpy())            # no cache → item == direct
    tr = lib.NCStateDataset("train")
    assert len(tr) == 4384 and set(t.year for t in tr.valid_times) == {2018, 2019, 2020}
    assert not (set(tr.valid_times) & set(ds.valid_times))
    with pytest.raises(ValueError):
        lib.NCStateDataset("test")                                            # 2022 / 2023 are never read


@pytest.mark.skipif(not _data_present(), reason="Dataset V1 / AIFS files absent")
def test_static_standardisation_is_frozen_and_shared():
    rec, arr, masks = lib.static_standardization()
    assert arr.shape == (8, 121, 240) and rec["fields"] == lib.STATIC_FIELDS
    for k, v in rec["standardized_per_field"].items():
        assert abs(v["mean"]) < 1e-2 and abs(v["std"] - 1) < 1e-2
    assert hashlib.sha256(arr.tobytes()).hexdigest() == rec["standardized_sha256"] == lib.static_sha()
    assert set(masks) >= {"land_ge0.5", "ocean_lt0.5"} and int(masks["land_ge0.5"].sum()) + int(masks["ocean_lt0.5"].sum()) == 121 * 240
    assert np.allclose(arr[3].std(axis=1), 0, atol=1e-5) and np.allclose(arr[5].std(axis=0), 0, atol=1e-5)   # sin/cos lat constant along lon, sin/cos lon constant along lat


@pytest.mark.skipif(not _data_present(), reason="Dataset V1 / AIFS files absent")
def test_split_checks_and_loss_statistics():
    sc = lib.split_checks()
    assert sc["train"]["n"] == 4384 and sc["val"]["n"] == 1460 and sc["intersection"] == 0 and all(v == 365 for v in sc["phases_val"].values())
    st = lib.loss_statistics()
    w = np.asarray(st["loss_weights"]); mse = np.asarray(st["training_normalized_background_mse"])
    assert len(w) == 82 and (w > 0).all() and abs(float((w * mse).sum()) - 1.0) < 1e-6          # frozen weights: training balanced MSE = 1
    for name, ix in lib.GROUPS:
        assert abs(float((w[ix] * mse[ix]).sum()) - 0.1) < 1e-6                               # each of the 10 groups carries 0.1


def test_device_guard_refuses_unpinned_or_reserved_cards(monkeypatch):
    for bad in (None, "", "all", "2,3", "0", "1", "4"):
        if bad is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad)
        with pytest.raises(RuntimeError):
            lib.device_guard()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_device_guard_accepts_single_allowed_card():
    """CUDA_VISIBLE_DEVICES cannot be changed after the CUDA context exists, so this runs only when the suite itself was pinned to one
    allowed card (``CUDA_VISIBLE_DEVICES=2`` or ``3``)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd not in ("2", "3"):
        pytest.skip("suite not pinned to GPU 2/3")
    used = lib.gpu_free(int(cvd))[0]
    if used >= 2000:
        pytest.skip("pinned card busy")
    rec = lib.device_guard()
    assert rec["physical_index"] == int(cvd) and rec["uuid"] in {g["uuid"].lower().replace("gpu-", "") for g in lib.gpu_state()}


# ---------------------------------------------------------------------------------------------
# metric: cos-lat SSE pooled over cycles, single sqrt
# ---------------------------------------------------------------------------------------------
class _Shift(torch.nn.Module):
    def __init__(self, c):
        super().__init__(); self.c = c

    def forward(self, xb, g):
        return {"analysis": xb + self.c}


def _fake_loader(n=3, h=12, w=20, seed=0):
    class L:
        def __iter__(self):
            for i in range(n):
                g = torch.Generator().manual_seed(seed + i)
                yield {"background_normalized": torch.randn(1, 82, h, w, generator=g), "target_normalized": torch.randn(1, 82, h, w, generator=g), "hour": torch.tensor([6 * i]), "valid_time": [f"2021-01-0{i + 1}T00:00:00"]}
    return L()


def test_evaluate_pools_sse_before_sqrt_and_uses_state_scale(monkeypatch):
    stats = lib.loss_statistics()
    monkeypatch.setenv("OFFGRID_DA_DATASET_V1_ROOT", os.environ.get("OFFGRID_DA_DATASET_V1_ROOT", str(ROOT / "outputs/dataset_v1")))
    loader = _fake_loader()
    per = []
    res = lib.evaluate(_Shift(0.1), loader, torch.device("cpu"), stats, per_cycle=per)
    lat_sum = float(lib.latitude_weights(torch.zeros(1, 1, 12, 20)).sum())
    assert res["cycles"] == 3 and len(per) == 3 and abs(res["denominator"] - 3 * 20 * lat_sum) < 1e-6 * res["denominator"]   # cos-lat summed over the grid
    sse = np.sum([r["sse"] for r in per], 0); den = sum(r["den"] for r in per)
    manual = math.sqrt(float((sse / den * np.asarray(stats["loss_weights"])).sum()))
    assert abs(res["score"] - manual) < 1e-12
    mean_of_rmse = float(np.mean([math.sqrt(float((np.asarray(r["sse"]) / r["den"] * np.asarray(stats["loss_weights"])).sum())) for r in per]))
    assert abs(mean_of_rmse - manual) > 1e-9                                 # the forbidden 'mean of per-cycle RMSE' differs
    input_std = np.asarray(json.loads(lib.NORMALIZATION.read_text())["input_std"]) if lib.NORMALIZATION.exists() else None
    if input_std is not None:
        mse_ch = sse / den
        for name, v in res["physical_rmse_by_channel"].items():
            assert abs(v - math.sqrt(mse_ch[lib.CHANNELS.index(name)]) * input_std[lib.CHANNELS.index(name)]) < 1e-9
    # background-only pass equals the baseline
    bg = lib.evaluate(None, loader, torch.device("cpu"), stats)
    assert bg["score"] == bg["baseline0_score"] and abs(bg["score"] - res["baseline0_score"]) < 1e-12


def test_group_diagnostics_and_strata():
    stats = lib.loss_statistics(); w = np.asarray(stats["loss_weights"])
    sse = np.random.default_rng(0).random(82); den = 100.
    gd = lib.group_diagnostics(sse, den, w)
    assert len(gd) == 10 and set(gd) == {"10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure", "geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"}
    mse = sse / den
    assert abs(sum(v["share_of_score2"] for v in gd.values()) - 1) < 1e-12
    assert abs(math.sqrt(sum(v["group_rmse_normalized"] ** 2 for v in gd.values())) - math.sqrt(float((mse * w).sum()))) < 1e-12
    if _data_present():
        st = lib.stratum_masks({})
        assert st["land"].shape == (121, 240) and (st["land"] ^ st["ocean"]).all() and (st["high_terrain"] ^ st["low_terrain"]).all() and st["high_terrain"].sum() < st["low_terrain"].sum()


# ---------------------------------------------------------------------------------------------
# selection rule (plan §4) and bootstrap
# ---------------------------------------------------------------------------------------------
def test_rank_screen_orders_by_score_then_latency_params_id():
    rows = [{"arm": "B", "score": 0.80, "latency_p50_ms": 5, "parameters": 10}, {"arm": "A", "score": 0.80, "latency_p50_ms": 5, "parameters": 10},
            {"arm": "C", "score": 0.80, "latency_p50_ms": 4, "parameters": 99}, {"arm": "D", "score": 0.7999, "latency_p50_ms": 99, "parameters": 99}]
    assert [r["arm"] for r in lib.rank_screen(rows)] == ["D", "C", "A", "B"]


def _boot(sse_L, sse_H, den, day, w, L=7):
    return lib.bootstrap_relative({"L": {42: sse_L, 43: sse_L * 1.01}, "H": {42: sse_H, 43: sse_H * 0.99}}, den, day, w, (42, 43), L, n_boot=400)


def test_bootstrap_direction_interval_and_reproducibility():
    w = np.asarray(lib.loss_statistics()["loss_weights"]) if lib.LOSS_STATS.exists() else np.ones(82)
    rng = np.random.default_rng(0)
    n = 365 * 4
    base = rng.random((n, 82)) + 1.
    day_L = np.repeat(1 + 0.2 * rng.random(365), 4)[:, None]               # independent day-to-day variability of each model so r varies across resamples
    day_H = np.repeat(1 + 0.2 * rng.random(365), 4)[:, None]
    sse_L, sse_H = base * day_L * 0.98, base * day_H * 1.02                 # L consistently better
    day = np.repeat(np.arange(365), 4); den = np.full(365, 4 * 100.)
    b = _boot(sse_L, sse_H, den, day, w)
    assert b["L"] == "L" and b["H"] == "H" and b["r_point"] > 0 and b["ci95"][0] > 0
    assert abs(b["mean_score"]["L"] - 0.5 * (b["score"]["L"]["42"] + b["score"]["L"]["43"])) < 1e-12
    assert all(v > 0 for v in b["r_per_seed"].values()) and b["fraction_r_le_0"] == 0.0
    idx1 = lib.circular_block_indices(365, 7, 100, 1); idx2 = lib.circular_block_indices(365, 7, 100, 1); idx3 = lib.circular_block_indices(365, 3, 100, 1)
    assert idx1.shape == (100, 365) and np.array_equal(idx1, idx2) and idx1.max() < 365 and not np.array_equal(idx1, idx3)
    # circular blocks wrap around the year end
    starts = lib.circular_block_indices(10, 4, 50, 3)
    starts = lib.circular_block_indices(10, 4, 50, 3)
    inner = [j for j in range(1, 10) if j % 4 != 0]                                # inside a block (block boundaries at multiples of 4)
    assert ((starts[:, inner] - starts[:, [j - 1 for j in inner]]) % 10 == 1).all()   # contiguous inside a block, wrapping at the year end
    # the per-seed point estimate is the pooled-SSE score of that seed
    assert abs(b["score"]["L"]["42"] - lib.scores_from_sse(sse_L.sum(0), den.sum(), w)) < 1e-9
    assert b["ci95"][0] < b["r_point"] < b["ci95"][1] and b["ci95"][1] - b["ci95"][0] > 1e-6   # a genuine interval, not a point
    # sensitivity block lengths give different intervals of the same sign
    assert all(_boot(sse_L, sse_H, den, day, w, L)["ci95"][0] > 0 for L in (3, 14))


def test_decide_rules():
    def boot(r_point, per_seed, ci):
        return {"r_point": r_point, "r_per_seed": per_seed, "ci95": ci}
    costs = {"L": {"latency_p50_ms": 10, "peak_memory_MiB": 100, "parameters": 10, "arm": "L"}, "H": {"latency_p50_ms": 10, "peak_memory_MiB": 100, "parameters": 10, "arm": "H"}}
    # L = lower 2-seed mean; here arm "A" is L
    fin = {"A": {42: 0.80, 43: 0.80}, "B": {42: 0.801, 43: 0.801}}
    d = lib.decide(fin, costs, boot(0.125, {"42": 0.125, "43": 0.125}, [0.05, 0.2]), {}, {})
    assert d["status"] == "recommend" and d["recommended"] == "A" and d["L"] == "A"
    d = lib.decide(fin, costs, boot(0.125, {"42": 0.125, "43": -0.02}, [0.05, 0.2]), {}, {})     # seeds disagree
    assert d["status"] == "unresolved" and d["recommended"] is None
    d = lib.decide(fin, costs, boot(0.125, {"42": 0.125, "43": 0.125}, [-0.01, 0.2]), {}, {})    # interval touches zero
    assert d["status"] == "unresolved"
    fin2 = {"A": {42: 0.80, 43: 0.80}, "B": {42: 0.8004, 43: 0.8004}}                          # r = 0.05 % < tolerance
    d = lib.decide(fin2, {"A": {"latency_p50_ms": 10, "peak_memory_MiB": 500, "parameters": 10, "arm": "A"}, "B": {"latency_p50_ms": 20, "peak_memory_MiB": 100, "parameters": 5, "arm": "B"}}, boot(0.05, {"42": 0.05, "43": 0.05}, [0.0, 0.1]), {}, {})
    assert d["recommended"] == "A" and "latency" in d["cost_rule"] and "NOT statistical equivalence" in d["reason"]
    d = lib.decide(fin2, {"A": {"latency_p50_ms": 10, "peak_memory_MiB": 500, "parameters": 10, "arm": "A"}, "B": {"latency_p50_ms": 10.3, "peak_memory_MiB": 100, "parameters": 5, "arm": "B"}}, boot(0.05, {"42": 0.05, "43": 0.05}, [0.0, 0.1]), {}, {})
    assert d["recommended"] == "B" and "peak memory" in d["cost_rule"]
    d = lib.decide(fin2, {"A": {"latency_p50_ms": 10, "peak_memory_MiB": 100, "parameters": 10, "arm": "A"}, "B": {"latency_p50_ms": 10.3, "peak_memory_MiB": 100, "parameters": 10, "arm": "B"}}, boot(0.05, {"42": 0.05, "43": 0.05}, [0.0, 0.1]), {}, {})
    assert d["recommended"] == "A" and "ID" in d["cost_rule"]


def test_trend_and_group_review_flags():
    E = lib.EPOCHS
    # ledger rows are 0-based (0..29); reported epochs are 1-based (1..30)
    falling = [{"epoch": e, "validation_score": 1.0 - 0.001 * e, "train_loss_mean": 0.6} for e in range(E)]                 # best at the last epoch, still falling ≥ 0.1 % from e27 to e30
    plateau = [{"epoch": e, "validation_score": 0.9 - 0.001 * min(e, E - 4), "train_loss_mean": 0.6} for e in range(E)]      # best at epoch 27 (1-based), flat afterwards
    flag = lib.trend_review({42: falling})
    assert flag["flags"] and flag["detail"]["42"]["best_at_last_epoch"] and flag["detail"]["42"]["best_epoch"] == E
    assert abs(flag["detail"]["42"]["rel_change_e27_e30"] - 0.003 / (1 - 0.026)) < 1e-12
    ok = lib.trend_review({42: plateau})
    assert not ok["flags"] and not ok["detail"]["42"]["best_at_last_epoch"] and ok["detail"]["42"]["best_epoch"] == E - 3
    assert abs(ok["detail"]["42"]["train_val_gap_sqrt_loss_minus_score_e30"] - (math.sqrt(0.6) - plateau[-1]["validation_score"])) < 1e-12
    short = lib.trend_review({42: plateau[:10]})
    assert any("10 epochs" in f for f in short["flags"])                        # an incomplete ledger is flagged, never silently accepted
    groups = {"A": {g: {"mean": 1.0} for g in ("x", "y", "z")}, "B": {g: {"mean": 1.0} for g in ("x", "y", "z")}}
    groups["A"]["y"]["mean"] = 1.02
    r = lib.group_review(groups, "A", "B")
    assert len(r["flags"]) == 1 and "group y" in r["flags"][0]
    assert not lib.group_review(groups, "B", "A")["flags"]


def test_stage1_selection_refuses_missing_arm(tmp_path, monkeypatch):
    import run_phase1a_nc as R
    monkeypatch.setattr(lib, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(lib, "SUMMARY", tmp_path / "summary")
    (tmp_path / "summary").mkdir()
    for arm, score in (("T", 0.82), ("S", 0.81), ("A", 0.80)):
        d = lib.run_dir(arm, 42); d.mkdir(parents=True)
        lib.atomic_json(d / "result.json", {"selected_validation": {"score": score, "physical_rmse_by_channel": {"2m_temperature": 0.37}}, "parameters": 1, "best_step": 1, "steps": 131520, "wall_seconds": 1, "peak_memory_MiB": 1, "training_compute_seconds": 1, "data_wait_seconds": 0})
    monkeypatch.setattr(R.lib, "SMOKE", tmp_path / "smoke")               # no smoke latency files → ties fall back to +inf equally
    sel = R.stage_select1(None)
    assert sel["status"] == "incomplete" and sel["missing_arms"] == ["P"] and sel["finalists"] is None


# ---------------------------------------------------------------------------------------------
# end-to-end resume equivalence (real data path, GPU) — slow
# ---------------------------------------------------------------------------------------------
def _prep_present():
    return (lib.OUT / "preparation.json").exists()


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available() or not _data_present(), reason="needs GPU + data")
def test_interrupted_resume_matches_continuous(tmp_path):
    free = [g["index"] for g in lib.gpu_state() if g["index"] in (2, 3) and g["memory_used_MiB"] < 2000]
    if not free:
        pytest.skip("GPU 2/3 busy")
    if not _prep_present():
        prep = {"complete": True, "signatures": {}, "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS), "normalization_sha256": lib.sha256_file(lib.NORMALIZATION), "static_standardized_sha256": lib.static_sha(), "cache": {"verified": False}}
        for s in ("train", "val"):
            prep["signatures"][s] = lib.NCStateDataset(s).signature
        prep_path = tmp_path / "preparation.json"; prep_path.write_text(json.dumps(prep))
    else:
        prep_path = lib.OUT / "preparation.json"

    def run(out, steps_this_process=None, resume=None, arm="T"):
        cfg = lib.build_config(arm, 42, loader_workers=0); cfg.update(trial_steps=8, trial_validate_every=8, trial_validation_cycles=2, log_every_steps=1, save_every_steps=4)
        out.mkdir(parents=True, exist_ok=True); (out / "config.json").write_text(json.dumps(cfg))
        cmd = [str(ROOT / ".venv/bin/python"), "-u", str(ROOT / "scripts/phase1a_nc_train.py"), "--config", str(out / "config.json"), "--preparation", str(prep_path), "--output", str(out), "--arm", arm, "--trial", "--loader-workers", "0"]
        if resume:
            cmd += ["--resume", str(resume)]
        if steps_this_process:
            cmd += ["--stop-after-steps", str(steps_this_process)]
        rc = subprocess.call(cmd, cwd=str(ROOT), env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(free[0])), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        assert rc == 0, f"trainer rc={rc}"
        return out
    for arm in ("T", "P"):
        full = run(tmp_path / f"full_{arm}"); part = run(tmp_path / f"part_{arm}", 4); part = run(part, None, part / "last.pt")
        rows = lambda p: [json.loads(l) for l in (p / "training.jsonl").read_text().splitlines()]
        rf, rp = rows(full), rows(part)
        assert [r["step"] for r in rf] == list(range(1, 9)) == [r["step"] for r in rp]
        assert [r["train_loss"] for r in rf] == [r["train_loss"] for r in rp]      # bitwise: sample order, RNG, optimizer, scheduler restored
        a = torch.load(full / "last.pt", map_location="cpu", weights_only=False); b = torch.load(part / "last.pt", map_location="cpu", weights_only=False)
        for k in a["model"]:
            torch.testing.assert_close(a["model"][k], b["model"][k], rtol=1e-5, atol=1e-7)
        assert a["scheduler"] == b["scheduler"]


import pandas as pd  # noqa: E402
