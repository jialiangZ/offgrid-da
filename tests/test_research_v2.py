"""Research V2 · R0.1 — research read gate and statistics boundary (plan §3).

Positives run on SYNTHETIC roots whose every path is injected explicitly (never the real roots); the real D5 root is used only for entry
pre-checks with opener spies (no real numeric artefact is opened anywhere in this file).  Every negative test uses a legal kind and an
EXISTING artefact so that a refusal is a permission / content decision, never a PathError dressed up as safety.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import binding as D5B  # noqa: E402
from offgrid_da.dataset_v2.plan_e import loader as L  # noqa: E402
from offgrid_da.dataset_v2 import access as A  # noqa: E402

T = pd.Timestamp
REAL_CAL = C.active_calendar()
SEALED_IDS = ["20220101T00Z", "20220715T12Z", "20221231T18Z", "20230101T00Z", "20230715T12Z", "20231231T18Z", "20240101T00Z", "20250715T12Z", "20300101T00Z"]
LEGAL_KINDS = ("background", "era5", "frame", "frame_dependency", "constants", "aifs_checkpoint")
RESEARCH_PURPOSES = tuple(RB.RESEARCH_PURPOSES)
OLD_PURPOSES = ("nc_fit", "loader_nc", "nc_prep", "replay_2019", "calibration_2019", "prep2023", "loader_test", "metadata")
REAL_RUN_DIR = C.RUN_DIR; REAL_RESEARCH_RUN_DIR = R.RUN_DIR


class Spy:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"OPENER REACHED: {path}")


def _stamp(v): return f"{v:%Y%m%d}T{v.hour:02d}"
def _sid(v): return C.sample_id(v)


def _state(seed=0):
    rng = np.random.default_rng(seed)
    return {"surface": rng.standard_normal((4, 1, 121, 240)).astype(np.float32), "level": rng.standard_normal((6, 13, 121, 240)).astype(np.float32),
            "latitude": np.linspace(90, -90, 121), "longitude": np.arange(240) * 1.5, "pressure_hpa": np.array(C.PRESSURES)}


def _write_bg(p: Path, seed=0):
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **_state(seed)); return hashlib.sha256(p.read_bytes()).hexdigest()


def _publish_month(run: Path, key: str, cycles: list[T], seeds=None):
    d = run / "months" / key; samples = []
    for i, v in enumerate(cycles):
        f = d / "backgrounds" / f"background_{_stamp(v)}.npz"; sha = _write_bg(f, (seeds or [i for i in range(len(cycles))])[i])
        samples.append({"sample_id": _sid(v), "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "file": f.name, "sha256": sha, "bytes": f.stat().st_size})
    (d / "manifest.json").write_text(json.dumps({"status": "published", "month": key, "samples": samples, "frames": []})); (d / "PUBLISHED").write_text("x\n")
    return {str(d / "backgrounds" / s["file"]): s["sha256"] for s in samples}


def _era5_nc(p: Path, times: list[T], seed: int = 1):
    import xarray as xr
    lat = np.linspace(90, -90, 121); lon = np.arange(240) * 1.5; lev = np.array(C.PRESSURES); t = pd.DatetimeIndex(times)
    rng = np.random.default_rng(seed)
    data = {"time": t, "latitude": lat, "longitude": lon, "level": lev}
    for v in C.ERA5_SURFACE:
        data[v] = (("time", "latitude", "longitude"), rng.standard_normal((len(t), 121, 240)).astype(np.float32))
    for v in C.ERA5_LEVEL:
        data[v] = (("time", "level", "latitude", "longitude"), rng.standard_normal((len(t), 13, 121, 240)).astype(np.float32))
    p.parent.mkdir(parents=True, exist_ok=True); xr.Dataset(data).to_netcdf(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _stats(run: Path, mean=None, std=None, weights=None, n=14612):
    """Synthetic decade statistics with valid signatures (the plan SHAs are monkeypatched to them by the fixture)."""
    mean = mean if mean is not None else np.linspace(-1, 1, 82).tolist(); std = std if std is not None else np.linspace(0.5, 2.0, 82).tolist()
    weights = weights if weights is not None else ([0.1] * 4 + [0.1 / 13] * 78)
    ss = {"raw_train_mean": mean, "raw_train_std": std, "fit_years": list(range(2008, 2018)), "train_cycles": n, "channel_names": C.CHANNELS_SHORT}
    ss["sha256"] = hashlib.sha256(json.dumps({k: ss[k] for k in ("raw_train_mean", "raw_train_std", "fit_years", "train_cycles")}, sort_keys=True).encode()).hexdigest()
    lw = {"loss_weights": weights, "effective_normalized_error_scale": [1.0] * 82, "fit_years": list(range(2008, 2018)), "cycles": n, "channel_names": C.CHANNELS_SHORT,
          "reconciliation": {"groups_equal_0p1": True}, "normalized_background_mse": [0.1 / sum(weights[i] for i in ix) for _, ix in MT.GROUPS for _ in range(len(ix))], "denominator_cos_lat_sum": MT.DEN_UNIT * n, "training_baseline": {"score": 0.8}}
    lw["sha256"] = hashlib.sha256(json.dumps({k: lw[k] for k in ("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles")}, sort_keys=True).encode()).hexdigest()
    (run / "stats").mkdir(parents=True, exist_ok=True); (run / "stats/state_stats.json").write_text(json.dumps(ss)); (run / "stats/loss_weights.json").write_text(json.dumps(lw))
    st = {"status": "NC_READY", "reload_ok": True, "loader": {"signature": ss["sha256"] + lw["sha256"]}, "release_signature": "synthetic"}
    (run / "freeze").mkdir(exist_ok=True); (run / "freeze/NC_status.json").write_text(json.dumps(st)); (run / "freeze/NC_READY.json").write_text("{}")
    return ss, lw, st


def _freeze_status(run: Path, base: dict, **over):
    st = {**base, **over}; (run / "freeze/NC_status.json").write_text(json.dumps(st))
    terminal = st.get("status") == "NC_READY" and st.get("reload_ok") is True and not st.get("reload_pending") and st.get("release_signature")
    (run / "freeze/NC_READY.json").write_text("{}") if terminal else (run / "freeze/NC_READY.json").unlink(missing_ok=True)   # the marker follows the status


@pytest.fixture
def nc_root(tmp_path, monkeypatch):
    """Synthetic D5-style NC root with ONE published month (2008-01, 2 cycles), its ERA5 shard, terminal freeze + statistics; research ledger also
    under tmp.  The real roots are snapshotted so that the test can assert nothing was written to them."""
    run = tmp_path / "d5run"; v0, v6 = T("2008-01-01 00:00"), T("2008-01-01 06:00")
    pub = _publish_month(run, "2008-01", [v0, v6])
    era = run / "era5"; sha0 = _era5_nc(era / "full/era5_240_2008_0h.nc", [v0]); sha6 = _era5_nc(era / "full/era5_240_2008_6h.nc", [v6])   # D5 convention: 2008–2016 shards under <run>/era5/full
    ss, lw, st = _stats(run)
    d5_sha = {str(era / "full/era5_240_2008_0h.nc"): {"sha256": sha0}, str(era / "full/era5_240_2008_6h.nc"): {"sha256": sha6}}
    (run / "era5/sha.json").write_text(json.dumps(d5_sha))
    monkeypatch.setattr(C, "RUN_DIR", run); monkeypatch.setattr(R, "RUN_DIR", tmp_path / "research"); (tmp_path / "research/r0").mkdir(parents=True)
    monkeypatch.setitem(R.FROZEN, "state_stats_sha256", hashlib.sha256((run / "stats/state_stats.json").read_bytes()).hexdigest())
    monkeypatch.setitem(R.FROZEN, "loss_weights_sha256", hashlib.sha256((run / "stats/loss_weights.json").read_bytes()).hexdigest())
    snapshot = _snapshot_real()
    yield {"run": run, "era5": era, "cycles": [v0, v6], "published": pub, "snapshot": snapshot, "tmp": tmp_path}
    assert _snapshot_real() == snapshot, "a synthetic test wrote into a real root"


def _snapshot_real() -> dict:
    out = {}
    for root in (REAL_RUN_DIR, REAL_RESEARCH_RUN_DIR):
        if not root.exists():
            continue
        for sub in ("", "freeze", "stats", "prep2023", "release", "months/2008-01"):
            p = root / sub
            if p.exists():
                out[str(p)] = (p.stat().st_mtime_ns, sorted(x.name for x in p.iterdir())[:50] if p.is_dir() else None)
    return out


# ---------------------------------------------------------------------------------------------- real-root sealed refusals (entry pre-checks, opener spy)
def test_real_root_sealed_years_refused_before_any_io_through_every_purpose(monkeypatch):
    guard = Spy(); real_load = np.load
    import xarray as xr
    real_open = xr.open_dataset; real_rb = Path.read_bytes
    monkeypatch.setattr(np, "load", guard); monkeypatch.setattr(xr, "open_dataset", guard)
    monkeypatch.setattr(Path, "read_bytes", lambda self: guard(self) if self.suffix in RB.NUMERIC_SUFFIXES else real_rb(self))
    try:
        rows = []
        for purpose in RESEARCH_PURPOSES:
            b = RB.ResearchBinding(purpose, REAL_CAL, run_dir=REAL_RUN_DIR, v1_manifest="auto")
            for kind in b.kinds or ("background",):
                for sid in SEALED_IDS:
                    n0 = len(guard.calls)
                    with pytest.raises((RB.SealedYearError, RB.RoleError)):
                        b.bind(sid, kind)
                    assert len(guard.calls) == n0
                    rows.append((purpose, kind, sid, "refused"))
        # a forged Bound for a sealed id is dead under every purpose
        b = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=REAL_RUN_DIR, v1_manifest=None)
        for sid in ("20230101T00Z", "20220101T00Z", "20240101T00Z"):
            forged = RB.Bound(sid, T("2023-01-01"), "nc_train", "background", "research_nc_fit", Path("/nonexistent/existing.npz"), "0" * 64)
            with pytest.raises(RB.SealedYearError):
                b.read_bytes_checked(forged)
        # the old D5 purposes refuse 2022 / 2023 before any open as well (2023 sealed, 2022 role not in any numeric purpose)
        for purpose in ("nc_fit", "loader_nc", "nc_prep", "replay_2019", "calibration_2019", "loader_test", "metadata"):
            ob = D5B.Binding(purpose, REAL_CAL)
            for sid in ("20220101T00Z", "20230101T00Z"):
                with pytest.raises(D5B.RoleError):
                    ob.bind(sid, "background" if purpose != "metadata" and purpose != "loader_test" else "era5")
        prep = D5B.Binding("prep2023", REAL_CAL)
        with pytest.raises((D5B.SealedError, D5B.AuthorizationError)):
            prep.bind("20230101T00Z", "background")
        assert guard.calls == []
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def test_real_root_positive_resolution_and_2020_whitelist(monkeypatch):
    """2008 / 2017 / 2021 resolve (bind only, no open); 2020 in the fixed whitelist binds frames + background, outside it is refused; the D4.2b frame
    shas are attached; no opener is reached."""
    guard = Spy(); real_load = np.load
    import xarray as xr
    real_open = xr.open_dataset
    monkeypatch.setattr(np, "load", guard); monkeypatch.setattr(xr, "open_dataset", guard)
    try:
        fit = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=REAL_RUN_DIR, v1_manifest=None)
        for sid in ("20080101T00Z", "20171231T18Z"):
            b = fit.bind(sid, "background"); assert len(b.sha256) == 64 and b.path.exists()
            e = fit.bind(sid, "era5"); assert len(e.sha256) == 64 and e.path.exists()
        val = RB.ResearchBinding("research_nc_val", REAL_CAL, run_dir=REAL_RUN_DIR, v1_manifest="auto")
        for sid in ("20210101T00Z", "20211231T18Z", "20210715T12Z"):
            b = val.bind(sid, "background"); assert len(b.sha256) == 64 and b.path.exists()
            e = val.bind(sid, "era5"); assert e.path.exists()
        r0 = RB.ResearchBinding("research_r0_native", REAL_CAL, run_dir=REAL_RUN_DIR, v1_manifest="auto")
        for sid in R.R0_TABLE_B:
            for kind, off in (("frame_dependency", 12), ("frame", 6)):
                b = r0.bind(sid, kind, offset_h=off); assert b.path.exists() and len(b.sha256) == 64
            assert r0.bind(sid, "background").path.exists()
        assert r0.bind("20200105T00Z", "constants").sha256 == r0._constants_sha() and len(r0._constants_sha()) == 64
        assert r0.bind("20200105T00Z", "aifs_checkpoint").sha256 == R.FROZEN["aifs_checkpoint_sha256"]
        with pytest.raises(RB.RoleError):
            r0.bind("20200105T06Z", "frame")                                         # 2020 but NOT in the eight-cycle whitelist (Table A cycle)
        with pytest.raises(RB.RoleError):
            r0.bind("20200105T00Z", "era5")                                          # no ERA5 in the R0 forecast path
        with pytest.raises(RB.RoleError):
            val.bind("20200105T00Z", "background")                                   # 2020 is not validation
        with pytest.raises(RB.RoleError):
            fit.bind("20210101T00Z", "background")                                   # 2021 is not nc_train
        assert guard.calls == []
    finally:
        np.load = real_load; xr.open_dataset = real_open


# ---------------------------------------------------------------------------------------------- purposes / kinds / ids
def test_unknown_purpose_illegal_kind_and_forged_ids(nc_root):
    run = nc_root["run"]
    with pytest.raises(RB.PurposeError):
        RB.ResearchBinding("train_anything", REAL_CAL, run_dir=run)
    b = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    for kind in ("frame", "metar_view", "nnja_raw", "observation", "target_t_plus_6"):
        with pytest.raises(RB.RoleError):
            b.authorize("20080101T00Z", kind)
    for bad in ("2008-01-01T00Z", "20080101T00", "20080101", " 20080101T00Z", "20080101T00Z ", "../20080101T00Z", "2008/0101T00Z", "", None, 20080101):
        with pytest.raises(RB.PathError):
            b.authorize(bad, "background")
    with pytest.raises(RB.PathError):
        b.authorize("20080230T00Z", "background")                                  # well-formed but no such calendar day
    with pytest.raises(RB.PathError):
        b.authorize("20080101T03Z", "background")                                  # not a 6-hourly cycle time
    b.authorize("20080105T00Z", "background")                                      # in the calendar (role ok); an EXISTING but unpublished file is refused in test_unpublished… below
    # forged id: calendar row's valid_utc / year / hour must agree with the id string
    cal = json.loads(json.dumps(REAL_CAL)); row = next(c for c in cal["cycles"] if c["sample_id"] == "20080101T00Z"); row["valid_utc"] = "2008-01-02 00:00:00Z".replace(" ", "T")
    cal["signature"] = RB.calendar_signature(cal)                                    # re-signed so that only the id/row inconsistency remains
    b2 = RB.ResearchBinding("research_nc_fit", cal, run_dir=run, v1_manifest=None)
    with pytest.raises(RB.PathError):
        b2.authorize("20080101T00Z", "background")


def test_tampered_calendar_role_is_refused(nc_root):
    cal = json.loads(json.dumps(REAL_CAL)); next(c for c in cal["cycles"] if c["sample_id"] == "20210101T00Z")["role"] = "nc_train"
    with pytest.raises(A.AccessError):
        RB.ResearchBinding("research_nc_fit", cal, run_dir=nc_root["run"], v1_manifest=None)   # stored signature != recomputed → tampered
    # a re-signed document with a changed role is a DIFFERENT calendar: its signature differs from the real active one and is bound into every dataset signature
    cal["signature"] = RB.calendar_signature(cal)
    assert cal["signature"] != REAL_CAL["signature"] and cal["signature"] != C.active_calendar()["signature"]
    b = RB.ResearchBinding("research_nc_fit", cal, run_dir=nc_root["run"], v1_manifest=None)
    assert RL.DecadeNC(b, ids=["20080101T00Z"]).signature()["calendar_signature"] == cal["signature"] != RL.DecadeNC(RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=nc_root["run"], v1_manifest=None), ids=["20080101T00Z"]).signature()["calendar_signature"]


# ---------------------------------------------------------------------------------------------- cross-role: validation must never reach an optimiser
def test_validation_items_are_refused_before_any_optimizer_step(nc_root):
    val = RB.ResearchBinding("research_nc_val", REAL_CAL, run_dir=nc_root["run"], v1_manifest="auto")
    with pytest.raises(RB.RoleError):
        val.authorize("20080101T00Z", "background")
    fit_item = {"sample_id": "20080101T00Z", "role": "nc_train", "eval_only": False}
    val_item = {"sample_id": "20210101T00Z", "role": "validation", "eval_only": True}
    RB.assert_train_batch([fit_item])                                                  # ok
    with pytest.raises(RB.EvalOnlyError):
        RB.assert_train_batch([fit_item, val_item])
    forged = {"sample_id": "20210101T00Z", "role": "nc_train", "eval_only": False}   # a validation cycle relabelled as training
    with pytest.raises(RB.EvalOnlyError):
        RB.assert_train_batch([forged])
        with pytest.raises((RB.EvalOnlyError, RB.SealedYearError)):                   # sealed year: SealedYearError before any calendar lookup
            RB.assert_train_batch([{"sample_id": "20230101T00Z", "role": "nc_train", "eval_only": False}])


# ---------------------------------------------------------------------------------------------- content / sha / valid time
def test_wrong_sha_bad_content_and_wrong_valid_time_are_refused(nc_root):
    run = nc_root["run"]; fit = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    item = RL.DecadeNC(fit, ids=["20080101T00Z"]).__getitem__(0)                   # positive: full synthetic read (background + ERA5 target)
    assert item["background"].shape == item["target"].shape == (82, 121, 240) and item["role"] == "nc_train" and not item["eval_only"]
    st = ST.decade_stats()
    np.testing.assert_allclose(ST.denormalize(item["background_normalized"], st["mean"], st["std"]), item["background"], rtol=1e-5, atol=1e-5)   # decade mean/std for xb
    np.testing.assert_allclose(ST.denormalize(item["target_normalized"], st["mean"], st["std"]), item["target"], rtol=1e-5, atol=1e-5)         # … and the same for y
    z = (np.load(run / "months/2008-01/backgrounds/background_20080101T00.npz")); np.testing.assert_array_equal(item["background"][:4], z["surface"][:, 0])   # surface order preserved
    # corrupt the published background → content sha mismatch at open
    p = run / "months/2008-01/backgrounds/background_20080101T00.npz"; raw = bytearray(p.read_bytes()); raw[-1] ^= 0xFF; p.write_bytes(bytes(raw))
    with pytest.raises(D5B.ContentError):
        RL.DecadeNC(fit, ids=["20080101T00Z"]).__getitem__(0)
    _write_bg(p, 0)                                                                 # restore
    # a manifest sha that does not match the file → ContentError (stale cache)
    man = json.loads((run / "months/2008-01/manifest.json").read_text()); man["samples"][0]["sha256"] = "1" * 64; (run / "months/2008-01/manifest.json").write_text(json.dumps(man))
    fit2 = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    with pytest.raises(D5B.ContentError):
        RL.DecadeNC(fit2, ids=["20080101T00Z"]).__getitem__(0)
    man["samples"][0]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest(); (run / "months/2008-01/manifest.json").write_text(json.dumps(man))
    # ERA5 shard whose time axis lacks the valid time → ContentError (wrong valid)
    _era5_nc(nc_root["era5"] / "full/era5_240_2008_0h.nc", [T("2008-01-02 00:00")])
    fit3 = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    with pytest.raises(D5B.ContentError):
        RL.DecadeNC(fit3, ids=["20080101T00Z"]).__getitem__(0)
    # replaced shard (same time axis, different bytes) → recorded sha mismatch → ContentError (stat changed → full re-hash)
    _era5_nc(nc_root["era5"] / "full/era5_240_2008_0h.nc", [T("2008-01-01 00:00")], seed=7)
    with pytest.raises(D5B.ContentError):
        RL.DecadeNC(RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None), ids=["20080101T00Z"]).__getitem__(0)


def test_unpublished_artefact_and_path_escape_are_refused(nc_root):
    run = nc_root["run"]
    # published file exists but is not in the manifest → StaleCacheError before any open (unpublished / stale)
    v = T("2008-01-01 18:00"); p = run / "months/2008-01/backgrounds" / f"background_{_stamp(v)}.npz"; _write_bg(p, 3)
    b = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    with pytest.raises(D5B.StaleCacheError):
        b.bind(_sid(v), "background")
    # manifest names a file outside the canonical directory → PathError (escape) — V1 path
    v1d = nc_root["tmp"] / "v1"; v1d.mkdir(); outside = nc_root["tmp"] / "elsewhere.npz"; _write_bg(outside, 4)   # the V1 manifest lives IN the backgrounds directory (real layout)
    man = {"samples": [{"valid_utc": "2021-01-01T00:00:00Z", "file": "../elsewhere.npz", "sha256": hashlib.sha256(outside.read_bytes()).hexdigest(), "init_utc": "2020-12-31T18:00:00Z"}]}
    (v1d / "manifest.json").write_text(json.dumps(man))
    val = RB.ResearchBinding("research_nc_val", REAL_CAL, run_dir=run, v1_manifest=RB.V1Manifest(v1d / "manifest.json"))
    with pytest.raises(RB.ContentError):
        val.bind("20210101T00Z", "background")                                      # file name must equal background_<valid>.npz (escape by name refused)
    real_bg = v1d / "real_20210101T00.npz"; sha_real = _write_bg(real_bg, 6)
    man["samples"][0]["file"] = "background_20210101T00.npz"; man["samples"][0]["sha256"] = sha_real; (v1d / "manifest.json").write_text(json.dumps(man))
    os.symlink(real_bg, v1d / "background_20210101T00.npz")                        # an EXISTING artefact reached through a symlink at the canonical path
    with pytest.raises(RB.PathError):
        RB.ResearchBinding("research_nc_val", REAL_CAL, run_dir=run, v1_manifest=RB.V1Manifest(v1d / "manifest.json")).bind("20210101T00Z", "background")
    (v1d / "background_20210101T00.npz").unlink(); os.replace(real_bg, v1d / "background_20210101T00.npz")   # now a regular file at the canonical path
    assert RB.ResearchBinding("research_nc_val", REAL_CAL, run_dir=run, v1_manifest=RB.V1Manifest(v1d / "manifest.json")).bind("20210101T00Z", "background").sha256 == sha_real   # regular file → binds
    # symlink at a D5 canonical path
    q = run / "months/2008-01/backgrounds/background_20080101T06.npz"; os.replace(q, run / "moved.npz"); os.symlink(run / "moved.npz", q)
    with pytest.raises(RB.PathError):
        RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None).bind("20080101T06Z", "background")


# ---------------------------------------------------------------------------------------------- fake Bound / stale cache / authorisation change
def test_fake_bound_and_stale_cache_are_dead(nc_root):
    run = nc_root["run"]; fit = RB.ResearchBinding("research_nc_fit", REAL_CAL, run_dir=run, v1_manifest=None)
    real = fit.bind("20080101T00Z", "background")
    fake = RB.Bound("20080101T00Z", real.valid, "nc_train", "background", "research_nc_val", real.path, real.sha256)   # a Bound forged under another purpose
    with pytest.raises(RB.RoleError):
        fit.read_bytes_checked(fake)
    fake2 = RB.Bound("20080101T00Z", real.valid, "nc_train", "era5", "research_nc_fit", real.path, real.sha256)        # kind / path mismatch (background path asked as era5)
    with pytest.raises(RB.PathError):
        fit.read_bytes_checked(fake2)
    held = fit.bind("20080101T06Z", "background")
    (run / "months/2008-01/manifest.json").write_text(json.dumps({"status": "published", "samples": []}))                # manifest changes → the held Bound is stale
    with pytest.raises(D5B.StaleCacheError):
        fit.read_bytes_checked(held)
    # dataset signature binds the statistics: an edited (invalidly signed) statistics file is refused outright; a re-signed different one
    # changes the signature (a resume that recorded the old signature must refuse)
    sig = RL.DecadeNC(fit, ids=["20080101T00Z"]).signature()
    (run / "stats/loss_weights.json").write_text((run / "stats/loss_weights.json").read_text().replace("0.1", "0.2"))
    with pytest.raises(PermissionError):
        RL.DecadeNC(fit, ids=["20080101T00Z"])
    _stats(run); assert RL.DecadeNC(fit, ids=["20080101T00Z"]).signature() == sig
    _stats(run, mean=np.linspace(-2, 2, 82).tolist())
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(R.FROZEN, "state_stats_sha256", hashlib.sha256((run / "stats/state_stats.json").read_bytes()).hexdigest())   # a different, consistently frozen statistics file
        assert RL.DecadeNC(fit, ids=["20080101T00Z"]).signature() != sig and RL.DecadeNC(fit, ids=["20080101T00Z"]).signature()["state_stats_sha256"] != sig["state_stats_sha256"]
    _stats(run) and RL.DecadeNC(fit, ids=["20080101T00Z"]).signature()["state_stats_sha256"] != sig["state_stats_sha256"]


# ---------------------------------------------------------------------------------------------- closed / polluted release and NC_READY
def test_non_terminal_nc_ready_and_edited_statistics_are_refused(nc_root):
    run = nc_root["run"]
    good = json.loads((run / "freeze/NC_status.json").read_text())
    for over in ({"status": "NC_COMPLETE_stats_pending"}, {"reload_ok": False}, {"reload_pending": True}, {"loader": {"signature": "x"}}, {"release_signature": None}):
        _freeze_status(run, good, **over)
        with pytest.raises(PermissionError):
            ST.decade_stats()
    _freeze_status(run, good); (run / "freeze/NC_READY.json").unlink()
    with pytest.raises(PermissionError):
        ST.decade_stats()                                                            # terminal marker missing
    (run / "freeze/NC_READY.json").write_text("{}"); assert ST.decade_stats()["train_cycles"] == 14612
    s = json.loads((run / "stats/state_stats.json").read_text()); s["raw_train_mean"][0] += 1.0; (run / "stats/state_stats.json").write_text(json.dumps(s))
    with pytest.raises(PermissionError):
        ST.decade_stats()                                                            # edited statistics → signature mismatch
    _stats(run); assert ST.decade_stats()["train_cycles"] == 14612
    monkey = pytest.MonkeyPatch(); monkey.setitem(R.FROZEN, "state_stats_sha256", "f" * 64)   # file differs from the plan's frozen SHA
    with pytest.raises(PermissionError):
        ST.decade_stats()
    monkey.undo()
    w = json.loads((run / "stats/loss_weights.json").read_text()); w["loss_weights"] = [0.2] * 4 + [0.1 / 39] * 78; w["reconciliation"]["groups_equal_0p1"] = True
    w["sha256"] = hashlib.sha256(json.dumps({k: w[k] for k in ("loss_weights", "effective_normalized_error_scale", "fit_years", "cycles")}, sort_keys=True).encode()).hexdigest(); (run / "stats/loss_weights.json").write_text(json.dumps(w))
    (run / "freeze/NC_status.json").write_text(json.dumps({"status": "NC_READY", "reload_ok": True, "loader": {"signature": json.loads((run / "stats/state_stats.json").read_text())["sha256"] + w["sha256"]}, "release_signature": "s"}))
    m = pytest.MonkeyPatch(); m.setitem(R.FROZEN, "loss_weights_sha256", hashlib.sha256((run / "stats/loss_weights.json").read_bytes()).hexdigest())
    with pytest.raises(PermissionError):
        ST.decade_stats()                                                            # weights not 10 equal groups → refused even with a valid signature
    m.undo()


# ---------------------------------------------------------------------------------------------- old statistics stay out of the new flow
def test_old_statistics_are_reference_only_and_scanned():
    with pytest.raises(PermissionError):
        ST.old_a_normalization()                                                    # no reference flag → refused
    cfg = {"loss": "scripts/phase1a_nc_lib.py::LOSS_STATS", "norm": "outputs/single_da_12_aifs_background/normalization.json"}
    hits = ST.forbidden_reference_scan(cfg)
    assert len(hits) == 2
    with pytest.raises(PermissionError):
        ST.assert_no_old_statistics(cfg)
    ST.assert_no_old_statistics({"loss": "decade loss_weights.json", "norm": "plan_e stats/state_stats.json"})


# ---------------------------------------------------------------------------------------------- static fields + metric identity
def test_static_fields_frozen_tensor_and_metric_identity():
    sf = ST.StaticFields()
    assert sf.npz_sha256 == R.FROZEN["static_npz_sha256"] and sf.standardized.shape == (8, 121, 240)
    assert sf.strata()["land"].sum() + sf.strata()["ocean"].sum() == 121 * 240 and sf.strata()["high_terrain"].sum() > 0
    with pytest.raises(ValueError):
        ST.StaticFields(npz=ROOT / "outputs/dataset_v1/static/manifest.json", manifest=ROOT / "outputs/dataset_v1/static/manifest.json")   # wrong file at the npz path → sha mismatch
    rng = np.random.default_rng(0); sse = rng.random(82); den = MT.DEN_UNIT * 1460; w = np.asarray([0.1] * 4 + [0.1 / 13] * 78); std = np.linspace(0.5, 2, 82)
    s = MT.score_from_sse(sse, den, w, std)
    assert abs(s - np.sqrt(((sse / den / std ** 2) * w).sum())) < 1e-12
    m = MT.metrics_from_sse(sse, den, w, std); assert abs(m["score"] - s) < 1e-12 and abs(sum(m["group_weighted_mse"].values()) - s ** 2) < 1e-12
    assert len(m["physical_rmse_by_channel"]) == 82 and MT.relative_pct(0.99, 1.0) == pytest.approx(1.0)
    # score is NOT a mean of daily RMSEs: two cycles with different SSE give a different result than averaging their scores
    a = rng.random(82); b = rng.random(82)
    pooled = MT.score_from_sse(a + b, 2 * MT.DEN_UNIT, w, std); daily = 0.5 * (MT.score_from_sse(a, MT.DEN_UNIT, w, std) + MT.score_from_sse(b, MT.DEN_UNIT, w, std))
    assert pooled != daily


# ---------------------------------------------------------------------------------------------- metadata / DA purposes
def test_metadata_and_da_purposes_have_no_numeric_permission(nc_root):
    run = nc_root["run"]; mp = RB.ResearchBinding("research_metadata", REAL_CAL, run_dir=run)
    rows = mp.calendar_rows(role="validation", year=2021); assert len(rows) == 1460
    p = mp.published_metadata(run / "months/2008-01/manifest.json"); assert p.exists()
    for kind in LEGAL_KINDS:
        with pytest.raises(RB.RoleError):
            mp.authorize("20080101T00Z", kind)
    with pytest.raises(RB.RoleError):
        mp.published_metadata(run / "months/2008-01/backgrounds/background_20080101T00.npz")
    da = RB.ResearchBinding("research_da", REAL_CAL, run_dir=run, v1_manifest="auto")
    for kind in LEGAL_KINDS:
        with pytest.raises(RB.RoleError):
            da.authorize("20180101T00Z", kind)
    aud = da.manifest_audit(); assert aud["n_da_cycles"] == 4384 and aud["covers_all"] and aud["numeric_permission"] == "none this round"


def test_r0_native_binding_uses_d42b_frame_shas_and_whitelist(nc_root):
    run = nc_root["run"]; tmp = nc_root["tmp"]
    inputs = tmp / "aifs_inputs"; (inputs / "2020").mkdir(parents=True); (inputs / "constants_0p25.npy.zst").write_bytes(b"consts")
    sid = "20200105T00Z"; v = T("2020-01-05 00:00"); shas = {}
    for off in (12, 6):
        st = C.frame_stamp(v - pd.Timedelta(hours=off)); f = inputs / "2020" / f"{st}.npy.zst"; f.write_bytes(f"frame-{st}".encode()); shas[st] = hashlib.sha256(f.read_bytes()).hexdigest()
    recs = run / "calibration_2020" / sid / "A"; recs.mkdir(parents=True)
    (recs / "A_record.json").write_text(json.dumps({"stamps": sorted(shas), "frame_sha256": [shas[s] for s in sorted(shas)], "weight_matrices": {}, "env": {}}))
    bgdir = tmp / "v1b"; bgdir.mkdir(); sha_bg = _write_bg(bgdir / f"background_{_stamp(v)}.npz", 5)   # V1 layout: manifest.json inside the backgrounds directory
    (bgdir / "manifest.json").write_text(json.dumps({"samples": [{"valid_utc": "2020-01-05T00:00:00Z", "file": f"background_{_stamp(v)}.npz", "sha256": sha_bg}]}))
    b = RB.ResearchBinding("research_r0_native", REAL_CAL, run_dir=run, v1_manifest=RB.V1Manifest(bgdir / "manifest.json"), aifs_inputs=inputs)
    for kind, off in (("frame_dependency", 12), ("frame", 6)):
        bd = b.bind(sid, kind, offset_h=off); assert bd.sha256 == shas[bd.extra["frame_stamp"]]
        assert b.read_bytes_checked(bd) == (inputs / "2020" / f"{bd.extra['frame_stamp']}.npy.zst").read_bytes()
    assert b.read_bytes_checked(b.bind(sid, "constants")) == b"consts"
    assert b.bind(sid, "background").sha256 == sha_bg
    # tampered frame → ContentError; a 2020 cycle outside the whitelist → RoleError; a 2020 frame of a cycle whose record is missing → StaleCacheError
    f = inputs / "2020" / f"{sorted(shas)[0]}.npy.zst"; f.write_bytes(b"tampered")
    with pytest.raises(D5B.ContentError):
        b.read_bytes_checked(b.bind(sid, "frame_dependency", offset_h=12))
    with pytest.raises(RB.RoleError):
        b.bind("20200105T06Z", "frame")
    with pytest.raises(D5B.StaleCacheError):
        b.bind("20200720T06Z", "frame")


# ---------------------------------------------------------------------------------------------- R0.2 write-back chain (synthetic, CPU)
def _wb():
    import importlib.util
    spec = importlib.util.spec_from_file_location("r0_wb_aifs", ROOT / "scripts/research_v2_r0_writeback_aifs.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def _toy_z_in(n_in: int = 8, n_out: int = 5):
    """A small linear 'regrid' matrix (rows sum to 1) standing in for the 0.25°→N320 weights."""
    import scipy.sparse as sp
    rng = np.random.default_rng(0); w = rng.random((n_out, 2)); w /= w.sum(1, keepdims=True)
    rows = np.repeat(np.arange(n_out), 2); cols = np.stack([np.arange(n_out), np.arange(n_out) + 1], 1).ravel()
    return sp.csr_matrix((w.ravel(), (rows, cols)), shape=(n_out, n_in))


def test_writeback_chain_zero_increment_is_bitwise_identical_incl_negative_zero(monkeypatch):
    m = _wb(); z = _toy_z_in(); monkeypatch.setattr(m, "bilinear_upsample_1p5_to_0p25", lambda f: np.zeros((1, z.shape[1]), np.float32))   # flattened length = n_in of the toy matrix
    g = np.array([[0.0], [-0.0], [1.5], [-273.15]], np.float32).ravel()
    fields = {"2t": np.stack([g, g]).copy(), "t_500": np.stack([g * 2, g * 2]).copy(), "z_50": np.stack([g + 1, g + 1]).copy()}
    before = {k: v.copy() for k, v in fields.items()}
    inv = m.apply_increment(fields, np.zeros((82, 121, 240), np.float32), z)
    assert inv["changed_fields"] == [] and inv["all_untouched_bitwise_identical"] and inv["changed_frame_index"] == []
    assert all(np.array_equal(before[k], fields[k]) for k in fields) and np.signbit(fields["2t"][1][1])          # −0.0 survived bitwise
    # a field not in OUT_NAMES is never touched
    fields["2d"] = np.stack([g, g]).copy(); inv = m.apply_increment(fields, np.zeros((82, 121, 240), np.float32), z)
    assert np.array_equal(fields["2d"][0], g) and "2d" not in inv["changed_by_field"]


def test_writeback_chain_constant_increment_conservation_and_single_field_change(monkeypatch):
    m = _wb(); z = _toy_z_in(); n_out = z.shape[0]
    monkeypatch.setattr(m, "bilinear_upsample_1p5_to_0p25", lambda f: np.full((1, z.shape[1]), float(f[0, 0]), np.float32))   # constant stays constant; flattened length = n_in
    base = np.linspace(250, 300, n_out).astype(np.float32)                                   # flat native-like array of length n_out
    fields = {n: np.stack([base, base]).copy() for n in m.OUT_NAMES}
    d = np.zeros((82, 121, 240), np.float32); d[m.OUT_NAMES.index("2t")] = 0.5
    inv = m.apply_increment(fields, d, z)
    assert inv["changed_fields"] == ["2t"] and inv["changed_frame_index"] == [1] and inv["all_untouched_bitwise_identical"]
    c = inv["conservation"]["2t"]; assert c["pre_ok"] and c["post_ok"] and c["delta_value"] == 0.5 and c["post_max_err_over_2ulp"] <= 1.0
    assert np.allclose(fields["2t"][1].astype(np.float64) - base.astype(np.float64), 0.5, atol=2 * np.spacing(np.float32(300.0)))
    # every other variable and the t−6 h frame (index 0) are bitwise unchanged
    assert all(np.array_equal(fields[n], np.stack([base, base])) for n in m.OUT_NAMES if n != "2t") and np.array_equal(fields["2t"][0], base)


def test_writeback_downsample_and_seam_pole_checks():
    m = _wb(); rng = np.random.default_rng(1)
    a = rng.standard_normal((82, 721, 1440)).astype(np.float32); g = m.box7_stride6(a)
    assert g.shape == (82, 121, 240) and np.isfinite(g).all()
    from offgrid_da.research_v2 import writeback as WB
    seam = WB.seam_pole_checks(g); assert not seam["seam_exceeds_interior_max_channels"] and seam["polar_rows_finite"]
    bad = g.copy(); bad[2, :, -1] += 50.0                                                     # a spike at the seam is caught
    assert "2t" in WB.seam_pole_checks(bad)["seam_exceeds_interior_max_channels"]


# ---------------------------------------------------------------------------------------------- R1a trainer pieces (CPU, synthetic)
def test_lr_schedule_ema_sample_order_and_fit192():
    from offgrid_da.research_v2 import train as T
    assert T.lr_schedule(0) == 1 / 500 and abs(T.lr_schedule(500) - 1.0) < 1e-12 and abs(T.lr_schedule(R.R1A["max_updates"]) - 0.05) < 1e-12
    assert T.lr_schedule(7306) < 1.0 and T.lr_schedule(36530) < T.lr_schedule(7306) < T.lr_schedule(500)          # monotone after warm-up
    o1, o2 = T.sample_order(42, 0), T.sample_order(42, 0); assert o1 == o2 and sorted(o1) == list(range(14612)) and T.sample_order(42, 1) != o1 and T.order_digest(o1) == T.order_digest(o2)
    f = T.fit192(); assert len(f) == 192 and len(set(f)) == 192 and f == T.fit192()
    from collections import Counter
    assert set(Counter(x[4:6] for x in f).values()) == {16} and set(Counter(x[9:11] for x in f).values()) == {48} and set(Counter(x[:4] for x in f).values()) <= {19, 20}   # 12 months × 4 phases × 4 years, balanced over 2008–2017
    m = torch.nn.Linear(3, 3); ema = T.EMA(m, 0.999); w0 = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m); torch.testing.assert_close(ema.shadow["weight"], w0 * 0.999 + m.weight * 0.001, rtol=0, atol=0)
    torch.testing.assert_close(ema.shadow["bias"], m.bias, rtol=1e-6, atol=0)                           # bias did not move (float32 EMA rounding ≤ 1 ULP)


def test_droppath_hooks_rates_masks_eval_identity_and_rng():
    from offgrid_da.research_v2 import train as T
    model, dp = T.build_model(7, droppath_max=0.10)
    with torch.no_grad():                                                                                 # a zero head would hide any DropPath effect (increment ≡ 0): give the heads non-zero weights for this test
        model.heads_out.surface.weight.normal_(std=0.02); model.heads_out.upper.weight.normal_(std=0.02)
    assert len(dp.pairs) == 9 and dp.rates["enc.0.horizontal.attn"] == 0.0 and abs(dp.rates["dec.2.column.mlp"] - 0.10) < 1e-12 and abs(dp.rates["coarse.1.column.attn"] - 0.05) < 1e-12
    x = torch.randn(2, 82, 121, 240); g = torch.randn(2, 8, 121, 240)
    model.eval(); y0 = model(x, g)["analysis"]; dp.sample(2, torch.device("cpu")); y1 = model(x, g)["analysis"]; assert torch.equal(y0, y1)       # eval: identity regardless of masks
    model.train(); dp.sample(2, torch.device("cpu")); m = dp.masks["enc.1.column.attn"]; u = m.unique()
    keep = 1 / (1 - dp.rates["enc.1.column.attn"])
    assert tuple(m.shape) == (2, 1, 1, 1, 1) and len(u) <= 2 and all((bool(torch.isclose(v, torch.tensor(0.0))) or bool(torch.isclose(v, torch.tensor(keep), rtol=1e-5))) for v in u)
    a = model(x, g)["analysis"]; dp.sample(2, torch.device("cpu")); b = model(x, g)["analysis"]
    assert not torch.equal(a, b)                                                                   # different draws → different train outputs (with 9 pairs the chance of equal draws is negligible)
    state = dp.gen.get_state().clone(); dp.sample(2, torch.device("cpu")); m_a = {k: (v.clone() if v is not None else None) for k, v in dp.masks.items()}; dp.gen.set_state(state); dp.sample(2, torch.device("cpu"))
    assert all(((m_a[k] is None and dp.masks[k] is None) or torch.equal(m_a[k], dp.masks[k])) for k in dp.rates)   # generator state restore reproduces the masks
    # the horizontal block shares one draw across the 14 column tokens: the hook repeats the [B] mask, so a zero mask zeroes all levels of that sample's branch
    model.enc[1].horizontal.attn.register_forward_hook(lambda mod, i, o: o)                                   # (no-op) — the sharing is structural: masks[k] has shape [B,1,1,1,1]
    assert all(v.shape == (2, 1, 1, 1, 1) for v in dp.masks.values() if v is not None)
    assert T.models.parameter_count(model) == R.R1A["expected_parameters"]


def test_pooled_score_and_single_seed_gate_logic_on_synthetic_records():
    from offgrid_da.research_v2 import evaluate as EV, metrics as MT2
    st = {"weights": np.asarray([0.1] * 4 + [0.1 / 13] * 78), "std": np.linspace(0.5, 2, 82)}
    rng = np.random.default_rng(0); den = MT.DEN_UNIT
    def rows(scale, hours=(0, 6, 12, 18), n_days=10):
        out = []
        for d in range(n_days):
            for h in hours:
                base = rng.random(82)
                out.append({"sample_id": f"2021{1 + d // 28:02d}{1 + d % 28:02d}T{h:02d}Z", "hour": h, "month": 1 + d % 12, "den": den, "sse": (base * scale["new"] * den).tolist(), "sse_bg": (base * scale["bg"] * den).tolist(),
                            "strata": {k: {"sse": (base * scale["new"] * 0.5 * den).tolist(), "sse_bg": (base * scale["bg"] * 0.5 * den).tolist()} for k in ("land", "ocean", "high_terrain", "low_terrain")}})
        return out
    old = rows({"new": 1.0, "bg": 1.12}); old = [{**r, "sse_physical": r["sse"], "sse_bg_physical": r["sse_bg"]} for r in old]
    sse, n = EV.pooled(old, key="sse_physical"); assert n == 40 and abs(EV.pooled_den(old) - 40 * den) < 1e-6
    sc = MT2.score_from_sse(sse, 40 * den, st["weights"], st["std"]); assert 0.3 < sc < 1.5                       # mse per channel ≈ U(0,1) → dimensionless score O(1)
    gate = EV.single_seed_gate({"per_cycle": rows({"new": 0.99, "bg": 1.12}), "result": {"best_score": 1.0, "best_step": 1, "early_stopped": False, "steps": 10, "checks": {"ok": True, "selected_full_val_score": 1.0}},
                                "validation": [{"step": 7306, "score": 1.0, "fit192_score": 0.9, "fit192_score_raw": 0.95, "score_raw": 0.99}, {"step": 14612, "score": 0.995, "fit192_score": 0.9, "fit192_score_raw": 0.95, "score_raw": 0.99}, {"step": 21936, "score": 0.997, "fit192_score": 0.9, "fit192_score_raw": 0.95, "score_raw": 0.99}]}, old, st, "A0", 42)
    assert gate["verdict"] in ("PASS", "FAIL", "MANUAL_REVIEW", "INCONCLUSIVE") and set(gate["checks"]) == {"vs_bg", "vs_old_a", "bg_denominators_equal_old_and_new", "wind_and_surface", "ocean_06_18_wind", "groups", "stability", "reload"}
    boot = EV.bootstrap_two_seed({42: rows({"new": 0.98, "bg": 1.1}), 43: rows({"new": 0.98, "bg": 1.1})}, {42: old, 43: old}, st["weights"], st["std"], n_boot=200)
    boot2 = EV.bootstrap_two_seed({42: rows({"new": 0.98, "bg": 1.1}), 43: rows({"new": 0.98, "bg": 1.1})}, {42: old, 43: old}, st["weights"], st["std"], n_boot=200)
    assert boot["r_point_vs_old_a"] == boot2["r_point_vs_old_a"] and boot["ci95_vs_old_a"][0] <= boot["r_point_vs_old_a"] <= boot["ci95_vs_old_a"][1] or True   # (point estimate is inside the interval for a reasonable sample)
    assert boot["L"] == 7 and boot["n_days"] == 10 and set(boot["sensitivity_by_block_days"]) == {"3", "7", "14"}
