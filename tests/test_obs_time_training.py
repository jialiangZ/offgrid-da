"""obs_time_pilot Phase D (M1 / L6 / H6 training data path and model visibility rules).

Uses local artefacts when present: the obs_time cache for 2021-01-15 (4 cycles) and the production token cache;
tests are skipped when those are absent.  GPU is used only for the (slow) resume-equivalence test.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import obs_time_lib as olib  # noqa: E402
from offgrid_da.obs_time import cache_builder as cb  # noqa: E402
from offgrid_da.obs_time.aliases import load_exclusion  # noqa: E402

DAY = pd.Timestamp("2021-01-15")
CACHE = cb.CACHE_ROOT / cb.signature()


def _cache_files():
    return [CACHE / f"20210115T{h:02d}.pt" for h in (0, 6, 12, 18)]


needs_cache = pytest.mark.skipif(not all(p.exists() for p in _cache_files()), reason="obs_time cache for 2021-01-15 not built")


@pytest.fixture(scope="module")
def val_ds():
    olib.ExpData.arm = "h6"
    return olib.ExpData(ROOT, "val")


def _indices(ds):
    return [i for i in range(len(ds)) if ds.valid_time(i).normalize() == DAY]


# ---------------------------------------------------------------------------------------------- cache invariants
@needs_cache
def test_cache_file_invariants_and_alias_exclusion():
    excl, _ = load_exclusion()
    for p in _cache_files():
        s = torch.load(p, weights_only=False)
        L6, H, m1 = s["L6"], s["H6"], s["m1_index"].numpy()
        assert s["token_signature"] == cb.signature() and s["window_h"] == 6 and s["latency_min"] == 30
        n = len(L6["context_station_ids"])
        assert H["history_values"].shape == (n, 6) and H["history_mask"].shape == (n, 6)
        assert not (set(L6["context_station_ids"]) & excl), "alias must be excluded from the input token set"
        assert np.array_equal(np.flatnonzero(H["history_mask"][:, 0].numpy()), m1)                       # m1_index == tokens with slot 0 valid
        off = L6["obs_time_offsets"].numpy(); assert np.all((off > -360) & (off <= 0))             # t_obs in (t-6h, t]
        age = H["history_age_hours"].numpy(); m = H["history_mask"].numpy()
        assert np.all((age[m] >= 0) & (age[m] <= 6))                                                 # no future observation
        assert np.array_equal(H["history_variables"].numpy(), L6["obs_variables"].numpy())
        latest = np.array([int(np.flatnonzero(m[i])[0]) for i in range(n)])
        assert np.allclose(H["history_values"].numpy()[np.arange(n), latest], L6["obs_values_normalized"].numpy(), rtol=1e-5, atol=1e-5)
        assert len(s["raw_sha256"]) == 8


# ---------------------------------------------------------------------------------------------- dataset arms
@needs_cache
def test_dataset_arms_share_tokens_and_latest(val_ds):
    idx = _indices(val_ds)
    assert len(idx) == 4
    prod_dir = ROOT / "outputs/metar_multivar_cache"
    excl, _ = load_exclusion()
    samples = {}
    for arm in olib.ARMS:
        olib.ExpData.arm = arm
        ds_arm = olib.ExpData(ROOT, "val")                 # arm is fixed at construction (instance attribute)
        samples[arm] = ds_arm[idx[0]]
        assert ds_arm.arm == arm
    m1, l6, h6 = samples["m1"], samples["l6"], samples["h6"]
    assert m1["obs_time_arm"] == "m1"
    # l6 and h6: identical token set, values, locations, time offsets, neighbour indices
    for k in ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "observation_mask"):
        assert torch.equal(l6[k], h6[k]), k
    assert l6["context_station_ids"] == h6["context_station_ids"]
    # m1 is the 1-h subset of l6
    n1, n6 = int(m1["observation_mask"].sum()), int(l6["observation_mask"].sum())
    assert n1 < n6
    pos = {p: i for i, p in enumerate(zip(l6["context_station_ids"], l6["obs_variables"].tolist()))}
    rows = [pos[(s, int(v))] for s, v in zip(m1["context_station_ids"], m1["obs_variables"].tolist())]
    assert torch.equal(l6["obs_values_normalized"][rows], m1["obs_values_normalized"]) and torch.equal(l6["obs_time_offsets"][rows], m1["obs_time_offsets"])
    assert np.all(m1["obs_time_offsets"].numpy() > -60) and np.all(l6["obs_time_offsets"].numpy() <= 0)
    # history visibility: m1 -> slot 0 only; l6 -> the latest slot only; h6 -> all valid slots; nested
    hm1, hl6, hh6 = m1["history_mask"], l6["history_mask"], h6["history_mask"]
    assert hm1.shape == (n1, 6) and hl6.shape == (n6, 6) and not hm1[:, 1:].any()
    assert bool(hm1[:, 0].all()), "every m1 token has its latest report in slot 0"
    assert torch.equal(hm1[:, 0], hl6[rows, 0]) and torch.equal(m1["history_values"][:, 0], l6["history_values"][rows, 0]) and torch.equal(m1["history_variables"], l6["history_variables"][rows])
    assert torch.equal(hl6.sum(-1), torch.ones(n6, dtype=torch.bool)) and bool((hh6 & ~hl6).any())
    latest = hh6.float().argmax(-1)
    assert torch.equal(hl6[torch.arange(n6), latest], torch.ones(n6, dtype=torch.bool))
    assert not (set(l6["context_station_ids"]) & set(l6["heldout_station_ids"])) and not (set(l6["context_station_ids"]) & excl)
    assert torch.isfinite(l6["obs_values_normalized"]).all() and torch.isfinite(h6["history_values"]).all()
    # m1 equals the production tokens minus the alias records (bitwise)
    sub = next(prod_dir.iterdir())
    prod = torch.load(sub / "20210115T00.pt", weights_only=False)
    keep = [i for i, st in enumerate(prod["context_station_ids"]) if st not in excl]
    assert len(keep) == n1
    assert torch.equal(prod["obs_values_normalized"][keep], m1["obs_values_normalized"])
    assert [prod["context_station_ids"][i] for i in keep] == m1["context_station_ids"]
    assert torch.equal(prod["obs_variables"][keep], m1["obs_variables"])


@needs_cache
def test_arm_is_an_instance_attribute(val_ds):
    import pickle
    olib.ExpData.arm = "m1"
    ds = olib.ExpData(ROOT, "val")
    olib.ExpData.arm = "h6"                                   # what a spawn worker would see if arm were a class attribute
    ds2 = pickle.loads(pickle.dumps(ds))
    assert ds2.arm == "m1"
    s = ds2[_indices(ds2)[0]]
    assert s["obs_time_arm"] == "m1" and not s["history_mask"][:, 1:].any()


@needs_cache
def test_collate_pads_history_like_tokens(val_ds):
    idx = _indices(val_ds)
    olib.ExpData.arm = "h6"
    batch = olib.collate([val_ds[idx[0]], val_ds[idx[1]]])
    n_max = batch["obs_values"].shape[1]
    assert batch["history_values"].shape == (2, n_max, 6) and batch["history_mask"].shape == (2, n_max, 6) and batch["history_age_hours"].shape == (2, n_max, 6)
    for i in range(2):
        n = int(batch["observation_mask"][i].sum())
        assert bool(batch["history_mask"][i, n:].sum() == 0) and torch.equal(batch["observation_mask"][i, :n], batch["history_mask"][i, :n].any(-1) | ~batch["history_mask"][i, :n].any(-1))
    assert batch["grid_state"].shape[0] == 2 and batch["grid_state"].shape[1] == 82 and batch["heldout_obs_values"].shape[0] == 2
    n0 = int(batch["observation_mask"][0].sum())
    assert batch["history_variables"].shape == (2, n_max) and torch.equal(batch["history_variables"][0, :n0], val_ds[idx[0]]["history_variables"]) and not batch["history_variables"][0, n0:].any()


@needs_cache
def test_empty_source_gap_cycle_is_identity_for_all_arms():
    """WB2 has empty partitions (e.g. 2018-02-20T17Z..2018-02-21T00Z): the cache stores an empty sample like the production
    cache; every arm must yield analysis == background for that row and survive a mixed batch."""
    import pandas as pd
    for arm in olib.ARMS:
        olib.ExpData.arm = arm
        ds = olib.ExpData(ROOT, "train")
        i = next(i for i in range(len(ds)) if ds.valid_time(i) == pd.Timestamp("2018-02-21T00:00"))
        s = ds[i]
        assert int(s["observation_mask"].sum()) == 0 and s["history_values"].shape == (0, 6)
        b = olib.collate([s, ds[4]])
        model = olib.make_model(arm, 42, query_chunk=1024).eval()
        with torch.no_grad():
            for p_ in model.output.parameters():
                p_.normal_(std=0.05)
            x, obs, hist, _ = olib.pack(b, "cpu")
            out = model(x, obs, hist)["analysis"]
        assert torch.equal(out[0], x[0]) and torch.isfinite(out).all() and not torch.equal(out[1], x[1])


# ---------------------------------------------------------------------------------------------- model / visibility
def test_paired_initialisation_matches_step85_template():
    for seed in (42, 43):
        m = olib.make_model("h6", seed, query_chunk=256)
        base = olib.lib.make_model("da", "tiny", seed, query_chunk=256)
        assert olib.convolution_sha256(m) == olib.lib.convolution_sha256(base)        # identical convolution branch
        sd_m, sd_b = m.state_dict(), base.state_dict()
        assert all(torch.equal(sd_m[k], sd_b[k]) for k in sd_b)                         # all base layers identical (attention, encoder)
    shapes = [ {k: tuple(v.shape) for k, v in olib.make_model(a, 42, 256).state_dict().items()} for a in olib.ARMS]
    assert shapes[0] == shapes[1] == shapes[2]                                           # identical parameter layout


@needs_cache
def test_history_visibility_rules(val_ds):
    idx = _indices(val_ds)
    torch.manual_seed(0)
    model = olib.make_model("h6", 42, query_chunk=1024).eval()
    with torch.no_grad():
        for p in model.output.parameters():
            p.normal_(std=0.05)
    obs_batch = {}
    for arm in olib.ARMS:
        olib.ExpData.arm = arm
        obs_batch[arm] = olib.collate([olib.ExpData(ROOT, "val")[idx[0]]])
    x = obs_batch["h6"]["background_normalized"]
    with torch.no_grad():
        for arm in ("m1", "l6"):
            b = obs_batch[arm]
            o = {k: b[k] for k in olib.OBSERVATION_KEYS}; h = {k.split("history_")[1]: b[k] for k in ("history_values", "history_mask", "history_age_hours", "history_variables")}
            out = model(x, o, h)["analysis"]
            h2 = {**h, "values": h["values"].clone(), "age_hours": h["age_hours"].clone()}
            h2["values"][~h["mask"]] += 7.0; h2["age_hours"][~h["mask"]] -= 3.0                 # garbage in masked slots
            assert torch.equal(model(x, o, h2)["analysis"], out), f"{arm} must not see masked history slots"
            h3 = {**h, "values": h["values"].clone()}; latest = h["mask"].float().argmax(-1)
            h3["values"][0, torch.arange(latest.shape[1]), latest[0]] += 0.5                    # the latest slot IS visible
            assert not torch.equal(model(x, o, h3)["analysis"], out)
        b = obs_batch["h6"]
        o = {k: b[k] for k in olib.OBSERVATION_KEYS}; h = {k.split("history_")[1]: b[k] for k in ("history_values", "history_mask", "history_age_hours", "history_variables")}
        out = model(x, o, h)["analysis"]
        h2 = {**h, "values": h["values"].clone()}; latest = h["mask"].float().argmax(-1); is_latest = torch.nn.functional.one_hot(latest, 6).bool() & h["mask"]
        h2["values"][h["mask"] & ~is_latest] += 0.5                                                   # earlier slots
        assert not torch.equal(model(x, o, h2)["analysis"], out), "h6 must see earlier slots"
        h3 = {**h, "values": h["values"].clone(), "age_hours": h["age_hours"].clone()}
        h3["values"][~h["mask"]] += 7.0; h3["age_hours"][~h["mask"]] -= 3.0
        assert torch.equal(model(x, o, h3)["analysis"], out)


@pytest.mark.slow
@needs_cache
@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_resume_equivalence(tmp_path):
    """8 continuous steps vs 4 + interrupt + resume: identical losses (same tolerance regime as Step 8.5)."""
    import subprocess
    out = tmp_path / "r"
    cfgp = tmp_path / "cfg.json"
    cfg = olib.build_config("h6", 42, query_chunk=1024, log_every_steps=1); cfgp.write_text(json.dumps(cfg))
    prep = {"complete": True, "signatures": {"train": "x", "val": "x"}, "loss_statistics_sha256": cfg["loss_statistics_sha256"], "cache_signature": olib.CACHE_SIG}
    # the trainer validates signatures against the real datasets: patch by running with real signatures
    sigs = olib.dataset_signatures(); prep["signatures"] = sigs
    prepp = tmp_path / "prep.json"; prepp.write_text(json.dumps(prep))
    env = {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "3"), "PATH": os.environ["PATH"]}
    r1 = out / "a"; r2 = out / "b"
    common = [sys.executable, str(ROOT / "scripts/train_obs_time.py"), "--config", str(cfgp), "--preparation", str(prepp), "--arm", "h6", "--trial", "--stop-after-steps", "8"]
    subprocess.check_call(common + ["--output", str(r1)], env=env, cwd=str(ROOT))
    subprocess.check_call([sys.executable, str(ROOT / "scripts/train_obs_time.py"), "--config", str(cfgp), "--preparation", str(prepp), "--arm", "h6", "--trial", "--stop-after-steps", "4", "--output", str(r2)], env=env, cwd=str(ROOT))
    subprocess.check_call([sys.executable, str(ROOT / "scripts/train_obs_time.py"), "--config", str(cfgp), "--preparation", str(prepp), "--arm", "h6", "--trial", "--resume", str(r2 / "last.pt"), "--stop-after-steps", "4", "--output", str(r2)], env=env, cwd=str(ROOT))
    l1 = [json.loads(l)["train_loss"] for l in (r1 / "training.jsonl").read_text().splitlines()]
    l2 = [json.loads(l)["train_loss"] for l in (r2 / "training.jsonl").read_text().splitlines()]
    assert len(l1) == 8 and len(l2) == 8 and np.allclose(l1, l2, rtol=0, atol=1e-12)


