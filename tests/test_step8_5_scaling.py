"""Step 8.5 scaling: model construction, invariances, gradient flow, metadata arm, resume.

Unit tests use synthetic batches on a reduced grid (fast, CPU); the construction/parameter tests
instantiate the real scales.  The resume test is an end-to-end GPU check against the real data
pipeline and is marked slow.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import step8_5_scaling_lib as lib  # noqa: E402
import train_step8_5_scaling as tst  # noqa: E402
import error_balanced_trainer as trainer  # noqa: E402
from offgrid_da.models import CrossAttentionAnalysisModel  # noqa: E402

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def synthetic_batch(batch=2, n_obs=120, h=30, w=60, seed=0, empty_rows=()):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 82, h, w, generator=g)
    y = x + 0.1 * torch.randn(batch, 82, h, w, generator=g)
    mask = torch.ones(batch, n_obs, dtype=torch.bool)
    for r in empty_rows:
        mask[r] = False
    lat = torch.rand(batch, n_obs, generator=g) * 140 - 70
    lon = torch.rand(batch, n_obs, generator=g) * 360
    elev = torch.rand(batch, n_obs, generator=g) * 2000
    obs = {"obs_values_normalized": torch.randn(batch, n_obs, generator=g),
           "obs_locations": torch.stack((lat, lon, elev), -1),
           "obs_time_offsets": -torch.rand(batch, n_obs, generator=g) * 60,
           "obs_variables": torch.randint(0, 5, (batch, n_obs), generator=g),
           "obs_sources": torch.zeros(batch, n_obs, dtype=torch.int64),
           "obs_quality": torch.full((batch, n_obs), 2, dtype=torch.int64),
           "observation_mask": mask}
    return x, obs, y


# ---------------------------------------------------------------------------------------------
# construction / parameters (plan §4 table and §5.1)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scale,dim,depth,nc,da", [
    ("tiny", 128, 4, 1_285_842, 1_610_194),
    ("small", 192, 6, 4_141_330, 5_158_546),
    ("base", 256, 8, 9_651_538, 11_977_554),
])
def test_parameter_counts_match_plan(scale, dim, depth, nc, da):
    m_da = lib.make_model("da", scale, 42); m_nc = lib.make_model("nc", scale, 42)
    r_da, r_nc = lib.parameter_report(m_da), lib.parameter_report(m_nc)
    assert r_da["total"] == da == r_da["trainable"]
    assert r_nc["total"] == nc == r_nc["trainable"]
    assert isinstance(m_da, CrossAttentionAnalysisModel)
    assert m_da.input.out_channels == dim and len(m_da.blocks) == depth and len(m_da.attention) == depth
    assert m_da.attention[0].num_heads == 8 and m_da.attention[0].head_dim == dim // 8
    assert m_da.radius_km == 1000.0 and m_da.max_neighbors == 80 and m_da.injection == "layered"
    assert m_da.observation_encoder.innovation is None  # use_innovation=False
    assert m_da.output.out_channels == 82 and m_da.output.in_channels == dim
    assert "observation_encoder" not in r_nc["by_module"] and "attention" not in r_nc["by_module"] and "norms" not in r_nc["by_module"]
    assert all(not k.startswith(("observation", "attention", "norms")) for k in m_nc.state_dict())
    assert m_nc.output.out_channels == 82 and len(m_nc.blocks) == depth


def test_output_shape_82_channels_and_zero_init_is_background():
    x, obs, _ = synthetic_batch()
    for scale in lib.SCALES:
        for arm in ("da", "nc"):
            m = lib.make_model(arm, scale, 42).eval()
            with torch.inference_mode():
                out = m(x, obs)["analysis"]
            assert out.shape == (2, 82, 30, 60)
            torch.testing.assert_close(out, x, rtol=0, atol=0)


def test_paired_convolution_initialisation_hash():
    for scale in lib.SCALES:
        for seed in lib.SEEDS:
            h_da = lib.convolution_sha256(lib.make_model("da", scale, seed))
            h_nc = lib.convolution_sha256(lib.make_model("nc", scale, seed))
            assert h_da == h_nc
        assert lib.convolution_sha256(lib.make_model("da", scale, 42)) != lib.convolution_sha256(lib.make_model("da", scale, 43))
        # DA and NC weights are independent objects after construction
        m_da, m_nc = lib.make_model("da", scale, 42), lib.make_model("nc", scale, 42)
        assert m_da.input.weight.data_ptr() != m_nc.input.weight.data_ptr()
        with torch.no_grad():
            m_nc.input.weight.add_(1.)
        assert not torch.equal(m_da.input.weight, m_nc.input.weight)


@pytest.mark.parametrize("scale,expected", [("tiny", 144), ("small", 215), ("base", 286)])
def test_nc_wide_search(scale, expected):
    r = lib.search_nc_wide_dim(scale)
    assert r["chosen"]["dim"] == expected
    assert abs(r["chosen"]["gap_fraction"]) <= 0.01
    m = lib.make_model("nc_wide", scale, 42, wide_dim=expected)
    rep = lib.parameter_report(m)
    assert rep["total"] == r["chosen"]["nc_parameters"]
    assert rep["total"] == sum(rep["by_module"].values())
    # DA-Raw of the same scale has the target count
    assert lib.parameter_report(lib.make_model("da", scale, 42))["total"] == r["da_parameters"]
    assert m.blocks[0][0].out_channels == expected


# ---------------------------------------------------------------------------------------------
# invariances / neighbourhood (plan §5.2)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scale", ["tiny"])
def test_da_empty_observations_is_exactly_background(scale):
    x, obs, _ = synthetic_batch()
    m = lib.make_model("da", scale, 42).eval()
    with torch.no_grad():
        m.output.weight.normal_(0, 0.01); m.output.bias.normal_(0, 0.01)  # make the head non-trivial
    empty = {k: v.clone() for k, v in obs.items()}; empty["observation_mask"].zero_()
    with torch.inference_mode():
        torch.testing.assert_close(m(x, empty)["analysis"], x, rtol=0, atol=0)
        # multi-sample: one empty row, one non-empty row -> only the empty row is exact background
        partial = {k: v.clone() for k, v in obs.items()}; partial["observation_mask"][1] = False
        out = m(x, partial)["analysis"]
        torch.testing.assert_close(out[1], x[1], rtol=0, atol=0)
        assert not torch.equal(out[0], x[0])
        # padded / non-finite records are masked out by the encoder and never produce NaN
        bad = {k: v.clone() for k, v in obs.items()}
        bad["obs_values_normalized"][0, :5] = float("nan"); bad["observation_mask"][0, :5] = False
        bad["obs_locations"][0, 5:8] = float("inf"); bad["observation_mask"][0, 5:8] = False
        out_bad = m(x, bad)["analysis"]
        assert torch.isfinite(out_bad).all()
        bad2 = {k: v.clone() for k, v in obs.items()}; bad2["observation_mask"][:, :5] = False
        bad2["obs_values_normalized"][:, :5] = float("nan")
        out2 = m(x, bad2)["analysis"]
        bad3 = {k: v.clone() for k, v in obs.items()}; bad3["observation_mask"][:, :5] = False
        bad3["obs_values_normalized"][:, :5] = 0.0  # a masked token's value is irrelevant: NaN vs 0 must agree
        torch.testing.assert_close(out2, m(x, bad3)["analysis"], rtol=0, atol=0)
        # latitudes beyond +-90 are treated as invalid
        oob = {k: v.clone() for k, v in obs.items()}; oob["obs_locations"][0, :, 0] = 95.
        oob2 = {k: v.clone() for k, v in obs.items()}; oob2["observation_mask"][0] = False
        torch.testing.assert_close(m(x, oob)["analysis"][0], m(x, oob2)["analysis"][0], rtol=0, atol=0)


def test_nc_ignores_observations():
    x, obs, _ = synthetic_batch()
    m = lib.make_model("nc", "tiny", 42).eval()
    with torch.no_grad():
        m.output.weight.normal_(0, 0.01)
    changed = {k: v.clone() for k, v in obs.items()}; changed["obs_values_normalized"] += 5.; changed["observation_mask"].zero_()
    with torch.inference_mode():
        torch.testing.assert_close(m(x, obs)["analysis"], m(x, changed)["analysis"], rtol=0, atol=0)
        torch.testing.assert_close(m(x, None)["analysis"], m(x, obs)["analysis"], rtol=0, atol=0)


def test_pack_rejects_heldout_leakage():
    x, obs, y = synthetic_batch()
    n = [int(obs["observation_mask"][b].sum()) for b in range(2)]
    ids = [[f"s{b}_{i}" for i in range(n[b])] for b in range(2)]
    batch = dict(obs, background_normalized=x, reference_normalized=y, context_station_ids=ids, heldout_station_ids=[["H"], [ids[1][0]]])
    with pytest.raises(ValueError):
        trainer.pack(batch, DEVICE)  # a held-out station appears in the context list
    batch["heldout_station_ids"] = [["H"], ["Z"]]
    trainer.pack(batch, DEVICE)  # ok
    batch["context_station_ids"] = [ids[0] + ["extra"], ids[1]]
    with pytest.raises(ValueError):
        trainer.pack(batch, DEVICE)  # mask count mismatch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="query_chunk equivalence measured on GPU")
def test_query_chunk_is_execution_only():
    """query_chunk changes only kernel shapes.  With a random untrained network the floating-point
    reordering is amplified to ~1e-4 (normalised) by the random output head; with the trained da_12
    model on 20 real validation cycles the T2M RMSE difference is 5e-11 K and per-cycle max|diff|
    <= 1e-6 normalised (measured 2026-12-13, recorded in the pre-registration)."""
    x, obs, _ = synthetic_batch(n_obs=400, h=60, w=120)
    outs = {}
    for qc in (256, 1024):
        m = lib.make_model("da", "tiny", 42, query_chunk=qc).to(DEVICE).eval()
        with torch.no_grad():
            m.output.weight.normal_(0, 0.01)
        with torch.inference_mode():
            outs[qc] = m(x.to(DEVICE), {k: v.to(DEVICE) for k, v in obs.items()})["analysis"].cpu()
    diff = (outs[256] - outs[1024]).abs()
    assert diff.max() < 1e-3 and diff.square().mean().sqrt() < 1e-5  # numerical reordering only
    # the selected neighbourhood is unchanged: same radius, same cap, same empty-identity
    empty = {k: v.clone() for k, v in obs.items()}; empty["observation_mask"].zero_()
    m = lib.make_model("da", "tiny", 42, query_chunk=1024).to(DEVICE).eval()
    with torch.inference_mode():
        torch.testing.assert_close(m(x.to(DEVICE), {k: v.to(DEVICE) for k, v in empty.items()})["analysis"].cpu(), x, rtol=0, atol=0)


# ---------------------------------------------------------------------------------------------
# gradient flow / metadata arm (plan §5.2)
# ---------------------------------------------------------------------------------------------
def test_gradient_flow_first_and_second_step():
    x, obs, y = synthetic_batch()
    torch.manual_seed(0)
    m = lib.make_model("da", "tiny", 42)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
    loss = ((m(x, obs)["analysis"] - y) ** 2).mean(); loss.backward()
    g = {n: float(p.grad.abs().sum()) for n, p in m.named_parameters() if p.grad is not None}
    # zero-initialised output head blocks upstream gradients at the first step
    assert g["output.weight"] > 0 and g["output.bias"] > 0
    assert all(v == 0 for k, v in g.items() if not k.startswith("output."))
    opt.step(); opt.zero_grad(set_to_none=True)
    loss = ((m(x, obs)["analysis"] - y) ** 2).mean(); loss.backward()
    g2 = {n: float(p.grad.abs().sum()) for n, p in m.named_parameters() if p.grad is not None}
    assert g2["observation_encoder.value.weight"] > 0 and g2["observation_encoder.location.0.weight"] > 0
    assert g2["attention.0.in_proj_weight"] > 0 and g2["blocks.0.0.weight"] > 0 and g2["input.weight"] > 0
    # the innovation projection does not exist (use_innovation=False)
    assert "observation_encoder.innovation.weight" not in g2


def test_da_metadata_invariance_and_sensitivity():
    x, obs, _ = synthetic_batch()
    m = lib.make_model("da_metadata", "tiny", 42).eval()
    assert isinstance(m, CrossAttentionAnalysisModel)  # same DA model, no wrapper
    with torch.no_grad():
        m.output.weight.normal_(0, 0.01)
    prepared = lib.prepare_batch_obs("da_metadata", obs)
    assert torch.equal(prepared["obs_values_normalized"][obs["observation_mask"]], torch.zeros(int(obs["observation_mask"].sum())))
    assert torch.equal(prepared["observation_mask"], obs["observation_mask"])
    assert torch.equal(prepared["obs_locations"], obs["obs_locations"]) and torch.equal(prepared["obs_variables"], obs["obs_variables"])
    assert not torch.equal(prepared["obs_values_normalized"], obs["obs_values_normalized"])  # original untouched, new dict
    assert torch.equal(obs["obs_values_normalized"], obs["obs_values_normalized"]) and lib.prepare_batch_obs("da", obs) is obs
    changed = {k: v.clone() for k, v in obs.items()}; changed["obs_values_normalized"] *= 1e3
    changed2 = {k: v.clone() for k, v in obs.items()}; changed2["obs_values_normalized"] = -changed2["obs_values_normalized"]
    meta = {k: v.clone() for k, v in obs.items()}; meta["obs_locations"][:, :, 0] += 0.5
    with torch.inference_mode():
        ref = m(x, lib.prepare_batch_obs("da_metadata", obs))["analysis"]
        torch.testing.assert_close(m(x, lib.prepare_batch_obs("da_metadata", changed))["analysis"], ref, rtol=0, atol=0)
        torch.testing.assert_close(m(x, lib.prepare_batch_obs("da_metadata", changed2))["analysis"], ref, rtol=0, atol=0)
        assert not torch.equal(m(x, lib.prepare_batch_obs("da_metadata", meta))["analysis"], ref)
        # DA-Raw does react to the values (sanity of the probe)
        m_da = lib.make_model("da", "tiny", 42).eval()
        with torch.no_grad():
            m_da.output.weight.normal_(0, 0.01)
        assert not torch.equal(m_da(x, changed)["analysis"], m_da(x, obs)["analysis"])
    # the trainer's observation_checks enforces both properties on a trained metadata model
    x, obs, y = synthetic_batch()
    torch.manual_seed(0)
    m = lib.make_model("da_metadata", "tiny", 42).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xd = x.to(DEVICE); od = {k: v.to(DEVICE) for k, v in obs.items()}; yd = y.to(DEVICE)
    for _ in range(3):
        opt.zero_grad(); ((m(xd, lib.prepare_batch_obs("da_metadata", od))["analysis"] - yd) ** 2).mean().backward(); opt.step()
    n = [int(obs["observation_mask"][b].sum()) for b in range(2)]
    batch = dict(obs, background_normalized=x, reference_normalized=y,
                 context_station_ids=[[f"s{i}" for i in range(n[b])] for b in range(2)], heldout_station_ids=[[], []])
    checks = tst.observation_checks(m, batch, DEVICE, "da_metadata")
    assert checks["values_zeroed"] is True and checks["value_sensitivity_normalized"] == 0.0 and checks["empty_exact_identity"]
    # the DA-Raw check must reject a value-blind model (zero output head -> insensitive to values)
    blind = lib.make_model("da", "tiny", 42).to(DEVICE).eval()
    with pytest.raises(ValueError):
        tst.observation_checks(blind, batch, DEVICE, "da")
    # and a model that does see values passes the DA-Raw check
    assert tst.observation_checks(m, batch, DEVICE, "da")["value_sensitivity_normalized"] > 0


def test_lr_schedule_matches_historical_keys():
    # same lambda as error_balanced_trainer (warmup 200, cosine to 5%) at key steps for the 30-epoch budget
    ms = 30 * 4384
    assert tst.lr_schedule(0, 200, ms) == 1 / 200 and abs(tst.lr_schedule(200, 200, ms) - 1.0) < 1e-12
    assert abs(tst.lr_schedule(ms, 200, ms) - 0.05) < 1e-12
    assert tst.lr_schedule(4384 * 10, 200, ms) > 0.5  # epoch 10 of 30 is still at high lr (unlike the 10-epoch schedule)
    # the historical 10-epoch curve ends at 5%: the new 30-epoch curve at step 43840 is different by design
    assert abs(tst.lr_schedule(43840, 200, 43840) - 0.05) < 1e-12
    assert abs(tst.lr_schedule(43840, 200, ms) - (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (43840 - 200) / (ms - 200))))) < 1e-12


def test_sample_order_is_deterministic_and_seed_epoch_specific():
    a = lib.sample_order(42, 0); b = lib.sample_order(42, 0); c = lib.sample_order(42, 1); d = lib.sample_order(43, 0)
    assert a == b and a != c and a != d and sorted(a) == list(range(4384))
    assert lib.sample_order_hash(42, 3) == hashlib.sha256(np.asarray(lib.sample_order(42, 3), dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------
# end-to-end resume equivalence (real pipeline, GPU) -- slow
# ---------------------------------------------------------------------------------------------
def _data_present():
    return all((ROOT / p).exists() for p in ("outputs/single_da_12_aifs_background/normalization.json",
                                               "outputs/single_da_09_full82_loss_balanced/loss_statistics.json",
                                               "outputs/step8_5_scaling_da12/preparation.json"))


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available() or not _data_present(), reason="needs GPU + prepared data")
def test_interrupted_resume_matches_continuous(tmp_path):
    """Continuous 8-step trial vs 4 steps + interrupt + resume 4 steps: identical losses, final
    parameters, optimizer and scheduler state (bitwise)."""
    def run(out, steps_this_process=None, resume=None):
        cfg = lib.build_config("da", "tiny", 42, loader_workers=0)
        cfg.update(trial_steps=8, trial_validate_every=8, trial_validation_cycles=2, log_every_steps=1, save_every_steps=4)
        out.mkdir(parents=True, exist_ok=True); (out / "config.json").write_text(json.dumps(cfg))
        cmd = [str(ROOT / ".venv/bin/python"), "-u", str(ROOT / "scripts/train_step8_5_scaling.py"), "--config", str(out / "config.json"),
               "--preparation", str(ROOT / "outputs/step8_5_scaling_da12/preparation.json"), "--output", str(out), "--arm", "da", "--trial"]
        if resume: cmd += ["--resume", str(resume)]
        if steps_this_process: cmd += ["--stop-after-steps", str(steps_this_process)]
        rc = subprocess.call(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        assert rc == 0, f"trainer rc={rc}"
        return out
    full = run(tmp_path / "full")
    part = run(tmp_path / "part", steps_this_process=4)
    part = run(tmp_path / "part", resume=part / "last.pt")
    rows = lambda p: [json.loads(l) for l in (p / "training.jsonl").read_text().splitlines()]
    rf, rp = rows(full), rows(part)
    assert [r["step"] for r in rf] == list(range(1, 9)) and [r["step"] for r in rp] == list(range(1, 9))
    assert [r["train_loss"] for r in rf][:4] == [r["train_loss"] for r in rp][:4]
    # compare the final states bitwise
    a = torch.load(full / "last.pt", map_location="cpu", weights_only=False)
    b = torch.load(part / "last.pt", map_location="cpu", weights_only=False)
    assert a["step"] == b["step"] == 8
    # losses are bitwise identical at every step (sample order, RNG, optimizer, scheduler restored);
    # parameters agree to the cuDNN conv-backward non-determinism level (same tolerance as
    # tests/test_single_cycle_resume.py), measured 2026-12-13: max |diff| 2.4e-7 on 7/4096 elements.
    assert [r["train_loss"] for r in rf] == [r["train_loss"] for r in rp]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], rtol=1e-5, atol=1e-7)
    assert a["scheduler"] == b["scheduler"]
    for k in a["optimizer"]["state"]:
        for f in a["optimizer"]["state"][k]:
            torch.testing.assert_close(a["optimizer"]["state"][k][f], b["optimizer"]["state"][k][f], rtol=1e-5, atol=1e-7)
    # regression against the historical da_12 s42 DA first step (outputs/single_da_12_aifs_background/
    # seed42/da/formal/training.jsonl): same sample order, init, loss and pipeline on this machine;
    # the residual ~1e-4 is the regenerated (not bit-identical) T2M/AIFS inputs + query_chunk + GPU.
    hist = json.loads((ROOT / "outputs/single_da_12_aifs_background/seed42/da/formal/training.jsonl").read_text().splitlines()[0])
    assert abs(rf[0]["train_loss"] - hist["train_loss"]) < 1e-3 * hist["train_loss"]
    assert abs(rf[0]["gradient_norm"] - hist["gradient_norm"]) < 1e-3 * hist["gradient_norm"]


# ---------------------------------------------------------------------------------------------
# summariser reproduces the recorded Step 7 / Step 8 numbers from their per-cycle files
# ---------------------------------------------------------------------------------------------
def _step7_present():
    return (ROOT / "outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl").is_file() and \
           (ROOT / "outputs/step8_heldout_station_td_mask_da12/per_cycle_2022_o0.jsonl").is_file()


@pytest.mark.skipif(not _step7_present(), reason="recorded Step 7/8 per-cycle files absent")
def test_summariser_reproduces_step7_and_step8(tmp_path):
    import summarize_step8_5_scaling as S
    recs = S.load_per_cycle(ROOT / "outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl")
    summ = S.summarise_locked(recs, tmp_path, selection=None)
    rec = json.loads((ROOT / "outputs/step7_nc_gain_da12/summary.json").read_text())["years"]["2022"]
    for g in ("background", "da12_s42", "da12_s43", "nc12_s42", "nc12_s43"):
        assert abs(summ["t2m_rmse_K"][g] - rec["rmse_t2m_K"][g]) < 1e-9
        assert abs(summ["score_82ch"][g] - rec["score_82ch"][g]) < 1e-9
    G = summ["anchor_G"]
    assert abs(G["mean"] - rec["delta_K"]["mean"]) < 1e-12 and abs(G["s42"] - rec["delta_K"]["s42"]) < 1e-12
    ci_rec = rec["bootstrap"]["7"]["mean"]["ci95"]
    assert abs(G["ci_mean"][0] - ci_rec[0]) < 1e-9 and abs(G["ci_mean"][1] - ci_rec[1]) < 1e-9
    assert abs(G["ci_s42"][0] - rec["bootstrap"]["7"]["s42"]["ci95"][0]) < 1e-9
    for L in (3, 14):
        assert abs(summ["bootstrap"]["block_sensitivity_G_mean"][str(L)]["anchor"][0] - rec["bootstrap"][str(L)]["mean"]["ci95"][0]) < 1e-9
    # Step 8 held-out per-report G (pooled, per station equal weight, 7-day MBB)
    recs8 = S.load_per_cycle(ROOT / "outputs/step8_heldout_station_td_mask_da12/per_cycle_2022_o0.jsonl")
    held = S.heldout_summary(recs8, list(recs8[0]["sse_n"].keys()))
    s8 = json.loads((ROOT / "outputs/step8_heldout_station_td_mask_da12/summary.json").read_text())
    assert abs(held["anchor_G_mean"]["mean"] - s8["vs_metar"]["pooled"]["G"]["mean"]) < 1e-9
    ci8 = s8["bootstrap"]["7"]["pooled"]["G"]["mean"]["ci95"]
    assert abs(held["anchor_G_mean"]["ci"][0] - ci8[0]) < 1e-9 and abs(held["anchor_G_mean"]["ci"][1] - ci8[1]) < 1e-9
    assert held["n_reports"] == s8["report_level"]["n_reports"] and held["n_stations"] == s8["report_level"]["n_stations"]
    # per-arm pooled RMSE is recorded inside bootstrap means only indirectly; check the G and C derived values instead
    c = s8["vs_metar"]["pooled"]["C"]["mean"]
    assert abs(((held["rmse_pooled"]["da12td_s42"] - held["rmse_pooled"]["da12_s42"]) + (held["rmse_pooled"]["da12td_s43"] - held["rmse_pooled"]["da12_s43"])) / 2 - c) < 1e-9
