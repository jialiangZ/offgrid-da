"""Plan E (D4.1 R1–R7, D5.0/D5.1 planning): per-channel comparison, calibration protocol, missing-piece rejection, coverage classes,
resource ledger, permission binding (refusal before any numeric read), month planning.  CPU only; synthetic files in tmp dirs; the
real C+ manifest is read only for the R4/R5 reconciliation (skipped when absent)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v2.plan_e import compare as CMP  # noqa: E402
from offgrid_da.dataset_v2.plan_e import verify as V  # noqa: E402
from offgrid_da.dataset_v2.plan_e import coverage as COV  # noqa: E402
from offgrid_da.dataset_v2.plan_e import calibrate as CAL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import months as M  # noqa: E402
from offgrid_da.dataset_v2.plan_e import binding as B  # noqa: E402

T = pd.Timestamp


def _state(seed=0, scale=None):
    rng = np.random.default_rng(seed); a = rng.normal(0, 1, (82, 121, 240)).astype(np.float32)
    if scale is not None:
        a = (a * scale[:, None, None]).astype(np.float32)
    return a


def _write(path: Path, arr, lat=None, lon=None, p=None):
    lat = np.linspace(90, -90, 121) if lat is None else lat; lon = np.arange(240) * 1.5 if lon is None else lon; p = np.array(C.PRESSURES) if p is None else p
    np.savez_compressed(path, surface=arr[:4, None].astype(np.float32), level=arr[4:].reshape(6, 13, 121, 240).astype(np.float32), latitude=lat, longitude=lon, pressure_hpa=p)


EXP = {"sample_id": "20190105T00Z", "valid_utc": "2019-01-05T00:00:00Z", "aifs_frames": ["2019010412", "2019010418"], "checkpoint_sha256": C.CKPT_SHA,
       "weight_matrices": {"in": "a" * 64, "out": "b" * 64}, "channel_order": C.CHANNELS_SHORT, "units": C.CHANNEL_UNITS, "shapes": [82, 121, 240]}
REC = {"stamps": ["2019010412", "2019010418"], "frame_sha256": ["c" * 64, "d" * 64], "checkpoint_sha256": C.CKPT_SHA, "weight_matrices": {"in": "a" * 64, "out": "b" * 64}, "valid_utc": "2019-01-05T00:00:00Z"}


# --------------------------------------------------------------------------------------------- R1
def test_r1_identical_states_give_zero_statistics_everywhere(tmp_path):
    a = _state(1); _write(tmp_path / "a.npz", a); _write(tmp_path / "b.npz", a)
    comp = CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, REC)
    assert comp["identity_all"] and len(comp["per_channel"]) == 82
    assert all(r["bias"] == 0.0 and r["rmse"] == 0.0 and r["abs_p99"] == 0.0 and r["abs_p999"] == 0.0 and r["abs_max"] == 0.0 for r in comp["per_channel"])
    assert {r["unit"] for r in comp["per_channel"]} == {"m/s", "K", "Pa", "m2/s2", "kg/kg", "Pa/s"}


def test_r1_per_channel_statistics_are_in_physical_units_not_mixed(tmp_path):
    a = _state(2); b = a.copy()
    b[2] += 0.5                                   # 2t (K) bias +0.5
    b[3] += 100.0                                 # msl (Pa) bias +100
    _write(tmp_path / "a.npz", a); _write(tmp_path / "b.npz", b)
    comp = CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, REC)
    pc = {r["channel"]: r for r in comp["per_channel"]}
    assert abs(pc["2t"]["bias"] + 0.5) < 1e-9 and pc["2t"]["unit"] == "K" and abs(pc["2t"]["abs_max"] - 0.5) < 1e-6     # new − ref
    assert abs(pc["msl"]["bias"] + 100.0) < 1e-6 and pc["msl"]["unit"] == "Pa"
    assert pc["z_500"]["bias"] == 0.0 and pc["10u"]["abs_max"] == 0.0
    # the mixed-unit aggregate exists only for orientation
    assert comp["by_unit_reporting_only"]["Pa"]["abs_max"] == pytest.approx(100.0, abs=1e-4) and comp["by_unit_reporting_only"]["K"]["abs_max"] == pytest.approx(0.5, abs=1e-6)


def test_r1_area_weighted_bias_and_rmse(tmp_path):
    a = np.zeros((82, 121, 240), np.float32); b = a.copy()
    b[0] = 2.0; b[0, 0, :] = 200.0                                    # uniform 2, except the north-pole row (cos-lat weight ≈ 0) = 200
    r = CMP.channel_stats(b, a)[0]                                       # new = b, ref = a
    w = CMP.area_weights(); expect = float(((w[:, None] * b[0]).sum()) / 240)
    assert abs(r["bias"] - expect) < 1e-9 and r["bias"] < 2.001             # the pole row barely moves the area-weighted bias
    unweighted = float(b[0].mean()); assert unweighted > 3.5                # ... while an unweighted mean would be pulled by it
    assert abs(r["rmse"] - np.sqrt(float((w[:, None] * b[0] ** 2).sum() / 240))) < 1e-9 and abs(w.sum() - 1) < 1e-12 and abs(r["abs_max"] - 200.0) < 1e-6
    assert r["abs_p99"] == pytest.approx(2.0, abs=1e-6)                    # 99 % of the area differs by exactly 2


def test_r1_identity_is_strict_and_cannot_be_waived(tmp_path):
    a = _state(3); _write(tmp_path / "a.npz", a); _write(tmp_path / "b.npz", a)
    assert CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, REC)["identity_all"]
    bad = dict(REC, stamps=["2019010418", "2019010500"]); c = CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, bad); assert not c["identity_all"] and not c["identity"]["forward_frames_match_expected"]
    bad = dict(REC, checkpoint_sha256="0" * 64); assert not CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, bad)["identity_all"]
    bad = dict(REC, weight_matrices={"in": "z" * 64, "out": "b" * 64}); assert not CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, bad)["identity_all"]
    bad = dict(REC, valid_utc="2019-01-05T06:00:00Z"); assert not CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, bad)["identity_all"]
    assert not CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", {**EXP, "channel_order": list(reversed(C.CHANNELS_SHORT))}, REC)["identity_all"]
    _write(tmp_path / "flip.npz", a, lat=np.linspace(-90, 90, 121)); assert not CMP.compare_states(tmp_path / "flip.npz", tmp_path / "b.npz", EXP, REC)["identity_all"]
    nan = a.copy(); nan[5, 0, 0] = np.nan; _write(tmp_path / "nan.npz", nan); assert not CMP.compare_states(tmp_path / "nan.npz", tmp_path / "b.npz", EXP, REC)["identity_all"]


def test_r1_thresholds_lock_and_exceedances(tmp_path):
    a = _state(4); b = a.copy(); b[2] += 0.01; _write(tmp_path / "a.npz", a); _write(tmp_path / "b.npz", b)
    c0 = CMP.compare_states(tmp_path / "a.npz", tmp_path / "a.npz", EXP, REC); c1 = CMP.compare_states(tmp_path / "a.npz", tmp_path / "b.npz", EXP, REC)
    ub = CMP.upper_bounds([c0, c1]); th = CMP.lock_thresholds(ub, 1.5)
    assert th["channels"]["2t"]["abs_max"] == pytest.approx(0.015, abs=1e-5) and th["channels"]["10u"]["abs_max"] == 0.0   # zero bound stays strict
    assert th["sha256"] == CMP.lock_thresholds(CMP.upper_bounds([c1, c0]), 1.5)["sha256"]                                   # order independent
    assert CMP.exceedances(c1, th) == [] and CMP.within(c1, th)
    c = a.copy(); c[2, 0, 0] += 0.02; _write(tmp_path / "c.npz", c)
    c2 = CMP.compare_states(tmp_path / "a.npz", tmp_path / "c.npz", EXP, REC)
    ex = CMP.exceedances(c2, th); assert any(e["channel"] == "2t" and e["stat"] == "abs_max" for e in ex) and not CMP.within(c2, th)
    tiny = a.copy(); tiny[0, 0, 0] += 1e-6; _write(tmp_path / "t.npz", tiny); c3 = CMP.compare_states(tmp_path / "a.npz", tmp_path / "t.npz", EXP, REC)
    assert any(e["reason"] == "strict equality required" for e in CMP.exceedances(c3, th))                                  # zero bound → strict


# --------------------------------------------------------------------------------------------- R2 protocol
def test_r2_protocol_is_32_cycles_16_16_with_rotated_days():
    cy = CAL.protocol_cycles()
    assert len(cy) == 32 and sum(c["split"] == "calibration" for c in cy) == 16 and sum(c["split"] == "validation" for c in cy) == 16
    assert {c["valid"].month for c in cy} == {1, 4, 7, 10} and all(c["valid"].day in (5, 20) for c in cy) and {c["valid"].hour for c in cy} == {0, 6, 12, 18}
    assert all(len(c["frames"]) == 2 and c["frames"][1] == C.frame_stamp(c["valid"] - pd.Timedelta(hours=6)) and c["frames"][0] == C.frame_stamp(c["valid"] - pd.Timedelta(hours=12)) for c in cy)
    e = CAL.expected_for(cy[0], REC); assert e["aifs_frames"] == cy[0]["frames"] and e["units"] == C.CHANNEL_UNITS


# --------------------------------------------------------------------------------------------- R3
def test_r3_set_check_rejects_missing_extra_duplicate_empty_unordered():
    ok = V.set_check(["a", "b"], ["a", "b"]); assert ok["ok"]
    assert not V.set_check(["a", "b", "c"], ["a", "b"])["ok"] and V.set_check(["a", "b", "c"], ["a", "b"])["missing"] == ["c"]
    assert not V.set_check(["a"], ["a", "b"])["ok"] and V.set_check(["a"], ["a", "b"])["extra"] == ["b"]
    assert not V.set_check(["a", "b"], ["a", "a", "b"])["ok"] and V.set_check(["a", "b"], ["a", "a", "b"])["duplicates_generated"] == ["a"]
    assert not V.set_check([], [])["ok"] and not V.set_check(["a"], [])["ok"]
    assert not V.set_check(["a", "b"], ["b", "a"])["ok"]
    assert not V.set_check(["a"], ["a"], published=["a", "a"])["ok"] and not V.set_check(["a"], ["a"], published=[])["ok"]


def test_r3_piece_check_good_corrupted_wrong_shape(tmp_path):
    a = _state(5); p = tmp_path / "state_20190105T00.npz"; _write(p, a); sha = V.sha256(p)
    r = V.piece_check(p, sha); assert r["ok"] and r["sha256"] == sha
    assert not V.piece_check(p, "0" * 64)["ok"]
    raw = bytearray(p.read_bytes()); raw[-40] ^= 0xFF; q = tmp_path / "corrupt.npz"; q.write_bytes(bytes(raw)); r = V.piece_check(q, V.sha256(p)); assert not r["ok"]
    np.savez_compressed(tmp_path / "bad.npz", surface=a[:4, None].astype(np.float32), level=a[4:].reshape(6, 13, 121, 240)[:, :12].astype(np.float32), latitude=np.linspace(90, -90, 121), longitude=np.arange(240) * 1.5, pressure_hpa=np.array(C.PRESSURES))
    r = V.piece_check(tmp_path / "bad.npz"); assert not r["ok"] and any("shapes" in x for x in r["reasons"])
    n = a.copy(); n[0, 0, 0] = np.inf; _write(tmp_path / "inf.npz", n); assert any("non-finite" in x for x in V.piece_check(tmp_path / "inf.npz")["reasons"])
    assert V.stamp_of_file("state_20080101T00.npz") == "20080101T00" and V.stamp_of_file("background_20080101T00.npz") == "20080101T00"


def test_r3_month_verification_quarantines_and_lists_bad_pieces(tmp_path):
    md = tmp_path / "months/2008-01"; (md / "raw").mkdir(parents=True)
    ids = ["20080101T00Z", "20080101T06Z", "20080101T12Z"]; a = _state(6)
    for sid in ids:
        _write(md / "raw" / f"state_{sid.replace('Z', '')}.npz", a)
    C.atomic_json(md / "raw/sha.json", {f"state_{s.replace('Z', '')}.npz": {"sha256": V.sha256(md / 'raw' / f"state_{s.replace('Z', '')}.npz")} for s in ids})
    good = V.verify_month_pieces(md, ids, quarantine=tmp_path / "q"); assert good["ok"] and good["n_pieces_ok"] == 3
    bad = md / "raw/state_20080101T06.npz"; raw = bytearray(bad.read_bytes()); raw[-50] ^= 0x01; bad.write_bytes(bytes(raw))
    res = V.verify_month_pieces(md, ids, quarantine=tmp_path / "q"); assert not res["ok"] and res["bad_pieces"][0]["stamp"] == "20080101T06" and (tmp_path / "q/2008-01/state_20080101T06.npz").exists()
    res = V.verify_month_pieces(md, ids, quarantine=tmp_path / "q"); assert res["sets"]["missing"] == ["20080101T06"]            # quarantined → reported as missing
    _write(bad, a); res = V.verify_month_pieces(md, ids, quarantine=tmp_path / "q"); assert res["ok"]                                  # rebuilt piece verified by load (no ledger entry needed)
    assert not V.verify_month_pieces(md, ids + ["20080101T18Z"], quarantine=None)["ok"]


def test_r3_published_verification(tmp_path):
    md = tmp_path / "months/2008-01"; (md / "backgrounds").mkdir(parents=True); a = _state(7)
    samples = []
    for sid in ("20080101T00Z", "20080101T06Z"):
        f = md / "backgrounds" / f"background_{sid.replace('Z', '')}.npz"; _write(f, a); samples.append({"sample_id": sid, "file": f.name, "sha256": V.sha256(f), "valid_utc": "x"})
    (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": samples}))
    assert V.verify_published(md, ["20080101T00Z", "20080101T06Z"])["ok"]
    assert not V.verify_published(md, ["20080101T00Z"])["ok"]
    f = md / "backgrounds" / samples[0]["file"]; raw = bytearray(f.read_bytes()); raw[-1] ^= 0xFF; f.write_bytes(bytes(raw))
    assert not V.verify_published(md, ["20080101T00Z", "20080101T06Z"])["ok"]
    assert not V.verify_published(tmp_path / "months/2008-02", ["x"])["ok"]


# --------------------------------------------------------------------------------------------- R4 / R5
@pytest.mark.skipif(not (ROOT / "outputs/dataset_v2_cplus/20261220/audit/split_manifest.csv").exists(), reason="C+ audit manifest not on this machine")
def test_r4_coverage_classes_are_mutually_exclusive_and_match_the_2023_anchor(tmp_path):
    man = ROOT / "outputs/dataset_v2_cplus/20261220/audit/split_manifest.csv"; v1 = ROOT / "outputs/dataset_v1/audit/availability.csv"
    long, yr, checks = COV.coverage_classes(man)
    assert checks["all_cells_sum_to_theoretical"] and len(long) == 18 * 12 * 4 * 7
    cols = ["complete", "partial", "fully_missing", "unknown", "not_produced", "not_required"]
    assert (long[cols].sum(axis=1) == long["theoretical"]).all() and (long["complete_local"] + long["complete_remote_only"] == long["complete"]).all()
    y23 = yr[(yr.year == 2023) & (yr.source == "aircar")].iloc[0]
    assert int(y23["complete"]) == 1095 and int(y23["partial"]) == 10 and int(y23["fully_missing"]) == 355 and int(y23["theoretical"]) == 1460
    d = COV.run_d41(tmp_path, man, v1)
    assert d["anchor_2023_aircar"]["matches_plan_anchor"] and d["anchor_2023_aircar"]["fully_missing_apr_jun"] == 349 and d["anchor_2023_aircar"]["fully_missing"] == 355
    g = pd.read_csv(tmp_path / "d41/gap_categories.csv")
    assert set(g[g.year == 2023]["category"]) <= {"ok_listing_only", "archive_gap"} and "archive_gap" in set(g[g.year == 2022]["category"])


@pytest.mark.skipif(not (ROOT / "outputs/dataset_v1/freeze/v1.0/split_manifest.json").exists(), reason="V1 freeze manifest not on this machine")
def test_r5_train_manifest_is_the_2018_2020_aggregate(tmp_path):
    d = COV.run_r5(tmp_path)
    assert d["finding"]["train_manifest_equals_2018_2020_sum"] and d["finding"]["val_2021_matches"] and d["finding"]["test_2022_matches"]
    assert d["finding"]["per_year_non_complete"] == {"2018": 9, "2019": 0, "2020": 23, "2021": 36, "2022": 123}
    assert "erratum" in d and "2018–2020" in d["erratum"] or "2018-2020" in d["erratum"]


def test_r4_status_mapping_is_total():
    for s in ("ok", "local", "reused", "listed", "listed_regrid_required", "invariant"):
        assert COV.classify_status(s, "x", "r") == "complete"
    for s in ("partial_local", "partial_listed"):
        assert COV.classify_status(s, "x", "r") == "partial"
    for s in ("remote_missing", "absent"):
        assert COV.classify_status(s, "x", "r") == "fully_missing"
    assert COV.classify_status("unknown", "x", "r") == "unknown" and COV.classify_status("not_downloaded", "x", "r") == "not_produced" and COV.classify_status("not_required", "x", "r") == "not_required"
    with pytest.raises(ValueError):
        COV.classify_status("garbage", "x", "r")


# --------------------------------------------------------------------------------------------- R6 ledger
def test_r6_ledger_and_budget_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); (tmp_path / "run/ledger").mkdir(parents=True)
    C.ledger_add("download", bytes=2 ** 30, retries=0, month="2008-01"); C.ledger_add("download", bytes=2 ** 30, retries=2, month="2008-02")
    C.ledger_add("inference", gpu_seconds=1800.0, wall_s=1800.0); C.ledger_add("replay", gpu_seconds=60.0)
    b = C.budget_snapshot(measure_disk=False); carried = b["carried_over_e_v1"]
    assert b["transfer_GiB"] == 2.0 and b["transfer_retry_bytes"] == 2 ** 30 and abs((b["gpu_hours"] - carried["gpu_hours"]) - 1860 / 3600) < 1e-3 and b["by_event"]["download"]["n"] == 2   # E-v2: the E-v1 total is carried over
    assert C.check_budget(0, 0)["transfer_TiB"] < 0.01
    with pytest.raises(PermissionError):
        C.check_budget(planned_transfer_bytes=int(4.1 * 2 ** 40))
    with pytest.raises(PermissionError):
        C.check_budget(planned_gpu_seconds=36 * 3600)
    (tmp_path / "run/big.bin").write_bytes(b"\0" * 1_000_000); C.storage_checkpoint(stage="t")
    assert json.loads((tmp_path / "run/ledger/budget.json").read_text())["hdd_peak_bytes"] >= 1_000_000


# --------------------------------------------------------------------------------------------- R7 binding
def _cal():
    cyc = []
    for y, role in ((2007, "nc_train"), (2008, "nc_train"), (2009, "nc_train"), (2018, "da_train"), (2023, "primary_test")):
        for h in (0, 6, 12, 18):
            v = T(f"{y}-01-01 {h:02d}:00"); cyc.append({"sample_id": C.sample_id(v), "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "year": y, "month": 1, "day": 1, "hour": h, "role": role,
                                                        "aifs_frames": [C.frame_stamp(v - pd.Timedelta(hours=12)), C.frame_stamp(v - pd.Timedelta(hours=6))]})
    return {"signature": "s" * 64, "cycles": cyc}


def _publish(run: Path, rel: str, arr=None):
    p = run / rel; p.parent.mkdir(parents=True, exist_ok=True); _write(p, arr if arr is not None else _state(8)); return str(p), V.sha256(p)


def _live_open(run: Path, age_s: float = 0.0):
    """D5.3b: a live temporary preparation authorisation (holder = this process, current run root, fresh) — the only thing that opens 2023."""
    import os
    p = run / "prep2023"; p.mkdir(parents=True, exist_ok=True); ts = pd.Timestamp.now() - pd.Timedelta(seconds=age_s)
    (p / "OPEN").write_text(f"{ts:%Y-%m-%dT%H:%M:%S} pid={os.getpid()} steps=test root={run.resolve()}\n")


def test_r7_binding_grants_only_whitelisted_roles_and_kinds(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    path, sha = _publish(run, "months/2008-01/backgrounds/background_20080101T00.npz")
    path23, sha23 = _publish(run, "prep2023/months/2023-01/backgrounds/background_20230101T00.npz")      # D5.3b: 2023 pieces live under prep2023/months/<month>/backgrounds
    nc = B.Binding("nc_fit", _cal(), {"m": {path: sha}})
    assert nc.bind("20080101T00Z", "background").sha256 == sha
    with pytest.raises(B.RoleError):                                    # 2023 never under nc_fit
        nc.bind("20230101T00Z", "background")
    with pytest.raises(B.RoleError):                                    # frames are not an nc_fit kind
        nc.bind("20080101T00Z", "frame")
    with pytest.raises(B.RoleError):                                    # da_train year refused
        nc.bind("20180101T00Z", "background")
    prep = B.Binding("prep2023", _cal(), {"m": {path23: sha23}})
    with pytest.raises(B.AuthorizationError):                                                 # D5.3b: closed by default — no permit, no 2023 access (before any path / IO)
        prep.bind("20230101T00Z", "background")
    _live_open(run); assert prep.bind("20230101T00Z", "background").sha256 == sha23
    with pytest.raises(B.RoleError):
        prep.bind("20080101T00Z", "background")
    (run / "prep2023/SEALED.json").write_text("{}")
    with pytest.raises(B.SealedError):
        prep.bind("20230101T00Z", "background")                                                # sealed → refused even with a live OPEN and an existing file
    (run / "prep2023/SEALED.json").unlink(); (run / "prep2023/OPEN").unlink()
    assert B.Binding("loader_test", _cal()).spec["roles"] == set() and B.Binding("metadata", _cal()).spec["kinds"] == frozenset()
    with pytest.raises(B.BindingError):
        B.Binding("train_anything", _cal())


def test_r7_unpublished_stale_and_symlinked_artefacts_are_refused_before_open(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    path, sha = _publish(run, "months/2008-01/backgrounds/background_20080101T00.npz")
    with pytest.raises(B.StaleCacheError):                              # not in any published manifest
        B.Binding("nc_fit", _cal()).bind("20080101T00Z", "background")
    with pytest.raises(B.ContentError):                                 # manifest sha differs from the content (stale cache)
        B.Binding("nc_fit", _cal(), {"m": {path: "0" * 64}}).open_numeric("20080101T00Z", "background")
    real = run / "elsewhere.npz"; os.replace(path, real); os.symlink(real, path)
    with pytest.raises(B.PathError):                                    # symlink at the canonical path → escape refused
        B.Binding("nc_fit", _cal(), {"m": {path: sha}}).bind("20080101T00Z", "background")
    with pytest.raises(B.PathError):                                    # path traversal / malformed ids
        B.Binding("nc_fit", _cal()).bind("../../etc/passwd", "background"); 
    with pytest.raises(B.PathError):
        B.Binding("nc_fit", _cal()).bind("20080101T00Z/../x", "background")
    with pytest.raises(B.PathError):
        B.Binding("nc_fit", _cal()).bind("20080105T00Z", "background")     # not in the calendar


def test_r7_cross_year_dependencies_are_whitelisted_per_target(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); _live_open(tmp_path / "run")           # D5.3b: preparation permit for the 2023 positives
    b = B.Binding("nc_prep", _cal())
    fr = run = tmp_path / "run/frames/2008/2007123112.npy.zst"; fr.parent.mkdir(parents=True, exist_ok=True); fr.write_bytes(b"x")
    assert b.bind("20080101T00Z", "frame_dependency", offset_h=12).path.name == "2007123112.npy.zst"      # 2008 ← 2007 whitelisted
    assert b.bind("20080101T00Z", "frame_dependency", offset_h=12).path.parent.name == "2008"              # cross-year frames live in the target year's directory
    p = B.Binding("prep2023", _cal())
    assert p.bind("20230101T00Z", "frame_dependency", offset_h=12).embedded_time == "2022123112"          # 2023 ← 2022 whitelisted (prep2023 kind set)
    with pytest.raises(B.RoleError):
        b.bind("20230101T00Z", "frame_dependency", offset_h=12)                                            # 2023 is never an nc_prep target
    with pytest.raises(B.RoleError):
        B.Binding("nc_prep", _cal()).bind("20090101T00Z", "frame_dependency", offset_h=12)                # 2009 ← 2008 frames are in-calendar but nc_prep allows 2009? → year 2009 role nc_train ok; cross-year 2009←2008 not whitelisted
    with pytest.raises(B.PathError):                                                                        # Jan-2 target: frames inside 2008 → in-calendar dependency (file absent in the test tree → PathError, not RoleError)
        b.bind("20080102T00Z", "frame_dependency", offset_h=12)
    with pytest.raises(B.PathError):
        b.bind("20080101T00Z", "frame_dependency", offset_h=24)
    ob = tmp_path / "run/prep2023/nnja/sfcshp/2022/12/gdas.20221231.t18z.sfcshp.bufr_d.nr"; ob.parent.mkdir(parents=True, exist_ok=True); ob.write_bytes(b"bufr")
    ob2 = ob.parents[2] / "2023/01/gdas.20230101.t00z.sfcshp.bufr_d.nr"; ob2.parent.mkdir(parents=True, exist_ok=True); ob2.write_bytes(b"bufr")
    p = B.Binding("prep2023", _cal(), {"nnja_ledger": {str(ob): V.sha256(ob), str(ob2): V.sha256(ob2)}})
    assert p.bind("20230101T00Z", "nnja_raw", offset_h=6, stream="sfcshp").path.name == "gdas.20221231.t18z.sfcshp.bufr_d.nr"   # first window reaches 2022-12-31T18Z (whitelisted)
    with pytest.raises(B.StaleCacheError):                                                                   # an object without a ledger sha is refused before opening
        B.Binding("prep2023", _cal()).bind("20230101T00Z", "nnja_raw", offset_h=6, stream="sfcshp")
    assert p.bind("20230101T06Z", "nnja_raw", offset_h=6, stream="sfcshp").path.name == "gdas.20230101.t00z.sfcshp.bufr_d.nr"     # t−6 h shard of the 06Z cycle is inside 2023
    with pytest.raises(B.PathError):
        p.bind("20230101T00Z", "nnja_raw", offset_h=12, stream="sfcshp")                                   # only the (t−6 h, t] window (and t) are observation dependencies


def test_r7_postcheck_embedded_time_for_era5(tmp_path, monkeypatch):
    import xarray as xr
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    times = pd.date_range("2008-01-01", periods=2, freq="D")
    ds = xr.Dataset({"time": ("time", times)}); f = run / "era5/full/era5_240_2008_0h.nc"; f.parent.mkdir(parents=True, exist_ok=True); ds.to_netcdf(f)
    b = B.Binding("nc_fit", _cal()); bd = b.bind("20080101T00Z", "era5")
    with xr.open_dataset(str(f)) as opened:
        b.postcheck(bd, opened)                                                                             # valid time present
    f6 = run / "era5/full/era5_240_2008_6h.nc"; xr.Dataset({"time": ("time", pd.date_range("2008-01-02 06:00", periods=1))}).to_netcdf(f6)
    bd2 = b.bind("20080101T06Z", "era5")                                                                     # the 6h file lacks 2008-01-01T06Z on its time axis
    with xr.open_dataset(str(f6)) as opened, pytest.raises(B.ContentError):
        b.postcheck(bd2, opened)


# --------------------------------------------------------------------------------------------- month planning (D5.0 / D5.1)
def test_month_plan_124_cycles_31_per_phase_and_contiguous_frames():
    pl = M.plan(2008, 1)
    assert pl["n_cycles"] == 124 and pl["per_phase"] == {"0": 31, "6": 31, "12": 31, "18": 31} and pl["sample_ids"][0] == "20080101T00Z" and pl["sample_ids"][-1] == "20080131T18Z"
    fr = pl["frames"]; assert len(fr) == 125 and fr[0] == "2007123112" and fr[-1] == "2008013112"
    ts = [pd.Timestamp(M._iso_from_stamp(f)) for f in fr]; assert all((b - a) == pd.Timedelta(hours=6) for a, b in zip(ts, ts[1:]))
    assert M.plan(2016, 2)["n_cycles"] == 116 and M.plan(2008, 1)["n_frames"] == 125
    assert M.plan(2017, 12)["frames"][-1] == "2017123112" and M.plan(2023, 1, role="primary_test")["cycles"][0]["frames"] == ["2022123112", "2022123118"] and M.plan(2023, 1)["n_cycles"] == 0


def test_replay_sample_rotates_phase_with_month_index():
    assert M.replay_cycle(2008, 1) == ("20080115T00Z", T("2008-01-15 00:00")) and M.replay_cycle(2008, 2)[1].hour == 6 and M.replay_cycle(2008, 4)[1].hour == 18 and M.replay_cycle(2009, 1)[1].hour == 0 and M.replay_cycle(2008, 12)[1].hour == 18 and M.replay_cycle(2008, 3)[1].hour == 12
    assert M._add6("2008013112") == "2008013118" and M._iso_from_stamp("2007123112") == "2007-12-31T12"


def test_active_calendar_signature_and_counts():
    cal = C.active_calendar()
    assert cal["n_cycles"] == 23376 and cal["role_counts"] == {"nc_train": 14612, "da_train": 4384, "validation": 1460, "historical": 1460, "primary_test": 1460}
    assert cal["per_phase"] == {"0": 5844, "6": 5844, "12": 5844, "18": 5844} and len(cal["signature"]) == 64
    assert C.NC_MONTHS[0] == (2008, 1) and C.NC_MONTHS[-1] == (2017, 12) and len(C.NC_MONTHS) == 120


def test_prune_keeps_the_two_boundary_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    for (y, m) in ((2008, 1), (2008, 2)):
        md = M.month_dir(y, m); md.mkdir(parents=True)
    led = {}
    for f in M.plan(2008, 1)["frames"]:
        p = M.frame_file(f, 2008); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"\0" * 1000); led[f] = {"path": str(p), "sha256": "x", "bytes": 1000}
    C.atomic_json(run / "frames/sha.json", led)
    r = M.prune(2008, 1)
    assert r["removed"] == 124 and r["kept"] == ["2008013112"] and M.frame_file("2008013112", 2008).exists() and not M.frame_file("2007123112", 2008).exists() and not M.frame_file("2008013106", 2008).exists()
    assert "2008013112" in C.read_json(run / "frames/sha.json") and "2007123112" not in C.read_json(run / "frames/sha.json")


# --------------------------------------------------------------------------------------------- V1 code untouched (signature-level regression)
def test_v1_signature_bearing_sources_are_untouched():
    """Plan E must not modify V1.0.1 / obs_time source files: their sha is part of the production cache signature (befdbf86…) and of the
    V1 METAR view signature recorded in the frozen manifest.  (An earlier env-override edit changed both and broke 4 H6 tests → reverted.)"""
    import subprocess
    code = ("import sys, json; sys.path.insert(0, 'src'); from offgrid_da.obs_time import cache_builder; from offgrid_da.dataset_v1 import metar_view as MV; "
            "sig = cache_builder.signature(); mv = MV.signature(); rec = json.load(open('outputs/dataset_v1/cycles/metar/manifest.json'))['signature'] if __import__('os').path.exists('outputs/dataset_v1/cycles/metar/manifest.json') else None; "
            "print(json.dumps({'obs_time': sig, 'metar_view': mv, 'recorded': rec}))")
    out = json.loads(subprocess.check_output([str(ROOT / ".venv/bin/python"), "-c", code], cwd=ROOT, text=True).strip().splitlines()[-1])
    assert out["obs_time"].startswith("befdbf8672f8fc87"), out["obs_time"]                  # production H6 cache signature (DATASET_V1.md §6)
    if out["recorded"]:
        assert out["metar_view"] == out["recorded"], "V1 METAR view signature drifted — V1.0.1 view code must stay untouched"
    from offgrid_da.dataset_v2.plan_e import prep2023 as P
    env = {k: v for k, v in P.env2023().items() if k.startswith("OFFGRID_DA_")}
    assert {"OFFGRID_DA_DATASET_V1_ROOT", "OFFGRID_DA_NNJA_RAW"} <= set(env) and not ({"OFFGRID_DA_METAR_CACHE_DIR", "OFFGRID_DA_DATASET_V1_YEARS"} & set(env))   # only the two pre-existing V1 root redirects (the withdrawn source-level overrides are gone)


# --------------------------------------------------------------------------------------------- D5.2 statistics / loader / freeze (synthetic month)
def _fake_month(run: Path, ids, arrs, targets):
    """A synthetic published NC month: backgrounds + manifest + an ERA5-target stub (monkeypatched)."""
    md = run / "months/2008-01"; (md / "backgrounds").mkdir(parents=True)
    samples = []
    for sid, a in zip(ids, arrs):
        f = md / "backgrounds" / f"background_{sid.replace('Z', '')}.npz"; _write(f, a); samples.append({"sample_id": sid, "valid_utc": pd.Timestamp(sid.replace("T", " ").replace("Z", "")).strftime("%Y-%m-%dT%H:%M:%SZ"), "file": f.name, "sha256": V.sha256(f)})
    (md / "manifest.json").write_text(json.dumps({"status": "published", "samples": samples})); (md / "PUBLISHED").write_text("x")
    return {str(md / "backgrounds" / s["file"]): s["sha256"] for s in samples}


def test_d52_stats_chunked_match_direct_numpy_and_reconcile_fit_weights(tmp_path, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import stats_freeze as SF, era5 as E5
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    ids = ["20080101T00Z", "20080101T06Z", "20080101T12Z"]
    rng = np.random.default_rng(11); arrs = [rng.normal(0, 1, (82, 121, 240)).astype(np.float32) * 3 for _ in ids]; tgs = [rng.normal(0, 1, (82, 121, 240)).astype(np.float32) * 2 + 1 for _ in ids]
    man = _fake_month(run, ids, arrs, tgs)
    monkeypatch.setattr(E5, "target", lambda v: tgs[ids.index(C.sample_id(v))])
    b = B.Binding("nc_fit", C.active_calendar(), {"m": man}); comp = SF.compute(ids, b, log_every=10 ** 9)
    A = np.stack(arrs).astype(np.float64); Tg = np.stack(tgs).astype(np.float64)
    np.testing.assert_allclose(comp["state_stats"]["raw_train_mean"], A.mean(axis=(0, 2, 3)), rtol=1e-12); np.testing.assert_allclose(comp["state_stats"]["raw_train_std"], A.std(axis=(0, 2, 3)), rtol=1e-12)
    latw = np.cos(np.deg2rad(np.linspace(90, -90, 121))).clip(min=0)[:, None]
    np.testing.assert_allclose(comp["loss_weights"]["physical_background_mse"], (((A - Tg) ** 2) * latw).sum(axis=(0, 2, 3)) / (latw.sum() * 240 * 3), rtol=1e-12)
    rec = comp["loss_weights"]["reconciliation"]; assert rec["weights_bitwise"] and rec["scale_bitwise"] and rec["groups_equal_0p1"]
    assert comp["state_stats"]["fit_years"] == [2008] and comp["state_stats"]["validation_or_test_used"] is False and comp["loss_weights"]["legacy_da09_weights_not_used"]
    with pytest.raises(Exception):
        SF.compute(ids + ["20180101T00Z"], b, log_every=10 ** 9)                                  # a 2018 cycle is refused by the nc_fit binding
    impl = SF.implementation_check(b, n_sample=3); assert impl["ok"] and impl["max_rel_std"] < 1e-9


def test_d52_loader_verifies_signature_and_refuses_unfrozen_or_other_years(tmp_path, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import stats_freeze as SF, loader as L, era5 as E5
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); run = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        L.load_nc_stats(run)
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_INCOMPLETE"})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)
    # synthetic READY freeze
    ids = ["20080101T00Z"]; a = _state(12); t = _state(13); man = _fake_month(run, ids, [a], [t])
    monkeypatch.setattr(E5, "target", lambda v: t)
    comp = SF.compute(ids, B.Binding("nc_fit", C.active_calendar(), {"m": man}), log_every=10 ** 9)
    ss, lw = comp["state_stats"], comp["loss_weights"]
    C.atomic_json(run / "stats/state_stats.json", ss); C.atomic_json(run / "stats/loss_weights.json", lw)
    import hashlib
    ss2 = dict(ss, train_cycles=14612); ss2["sha256"] = hashlib.sha256(json.dumps({k: ss2[k] for k in ("raw_train_mean", "raw_train_std", "fit_years", "train_cycles")}, sort_keys=True).encode()).hexdigest()
    C.atomic_json(run / "stats/state_stats.json", ss2)                                      # a consistent (synthetic) 14,612-cycle header for the loader test
    sig = {"loader": {"signature": ss2["sha256"] + lw["sha256"]}}
    # D5.3b (F4): terminal only — a provisional / pending NC_READY (written before the fresh-process reload verified it), a failed reload,
    # a missing terminal marker or a missing release binding are refused by the public loader; the private reload verification accepts the
    # pending status (same signature checks) but exposes no loader
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": None, "reload_pending": True, "release_signature": "t", **sig})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)
    assert L.refused_while_pending(run) and L.verify_stats_for_reload(run)["state"]["train_cycles"] == 14612 and not SF.nc_ready()
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": False, "release_signature": "t", **sig})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)
    with pytest.raises(PermissionError):
        L.verify_stats_for_reload(run)                                                       # the private entry never accepts a non-pending status
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": True, "release_signature": "t", **sig})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)                                                                 # terminal marker missing
    C.atomic_json(run / "freeze/NC_READY.json", {"status": "NC_READY"}); assert SF.nc_ready()
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": True, **sig})
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)                                                                 # no release signature bound
    C.atomic_json(run / "freeze/NC_status.json", {"status": "NC_READY", "reload_ok": True, "release_signature": "t", **sig})
    loaded = L.load_nc_stats(run); assert loaded["state"]["train_cycles"] == 14612 and loaded["loss"]["fit_years"] == [2008]
    ld = L.NCLoader(run); item = ld["20080101T00Z"]; assert item["background"].shape == (82, 121, 240) and np.allclose(item["background_normalized"] * ld.std[:, None, None] + ld.mean[:, None, None], item["background"], atol=1e-4)
    with pytest.raises(B.RoleError):
        ld["20180101T00Z"]
    with pytest.raises(B.RoleError):
        ld["20230101T00Z"]
    rt = L.reload_test(); assert rt["ok"] and all(v.startswith("refused") for k, v in rt["checks"].items() if not k.startswith("2008"))
    # tampering with the statistics is detected
    bad = C.read_json(run / "stats/state_stats.json"); bad["raw_train_mean"][0] += 1.0; C.atomic_json(run / "stats/state_stats.json", bad)
    with pytest.raises(PermissionError):
        L.load_nc_stats(run)


def test_d52_freeze_requires_all_months(tmp_path, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import stats_freeze as SF
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); (tmp_path / "run/freeze").mkdir(parents=True)
    from offgrid_da.dataset_v2.plan_e import release as REL
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"signature": "test"})                    # E-v2: freeze requires READY_FOR_D5 (tested in test_dataset_v2_plan_e_v2)
    r = SF.freeze(); assert r["status"] == "NC_INCOMPLETE" and r["n_months_published"] == 0 and r["months"]["2008-01"] == "missing"


# --------------------------------------------------------------------------------------------- D5.3 sealing
def test_d53_seal_closes_the_entry_and_negative_tests_hold(tmp_path, monkeypatch):
    from offgrid_da.dataset_v2.plan_e import prep2023 as P, prep2023_cli as PC
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run"); (tmp_path / "run").mkdir()
    for name, val in (("P23", tmp_path / "run/prep2023"), ("V1ROOT", tmp_path / "run/prep2023/v1root"), ("NNJA_RAW", tmp_path / "run/prep2023/nnja"), ("METAR_CACHE", tmp_path / "run/prep2023/metar_cache")):
        monkeypatch.setattr(P, name, val)
    P.P23.mkdir(parents=True)
    from offgrid_da.dataset_v2.plan_e import release as REL
    monkeypatch.setattr(REL, "REL_DIR", tmp_path / "release"); (tmp_path / "release").mkdir()          # E-v2: never touch the real release record from a test
    monkeypatch.setattr(REL, "require_ready", lambda what="": {"signature": "test", "run_code_sha256": "c" * 64})   # E-v2 gating itself is tested in test_dataset_v2_plan_e_v2
    (tmp_path / "run/freeze").mkdir(parents=True); (tmp_path / "run/freeze/NC_status.json").write_text(json.dumps({"status": "NC_READY", "reload_ok": True, "release_signature": "t"})); (tmp_path / "run/freeze/NC_READY.json").write_text("{}")   # terminal (D5.3b)
    (P.P23 / "tables").mkdir(parents=True); (P.P23 / "tables/summary_2023.json").write_text("{}")
    monkeypatch.setattr(P, "materials_integrity", lambda **kw: {"ok": True, "checks": {"stub": {"pass": True}}, "files": {"tables/summary_2023.json": "x"}, "numbers": {}})   # integrity itself: test_dataset_v2_plan_e_d53b
    def live_open():
        import os; (P.P23 / "OPEN").write_text(f"{C.timestamp()} pid={os.getpid()} steps=test root={C.RUN_DIR.resolve()}\n")
    with pytest.raises(PermissionError):
        P.require_open()                                                                      # closed by default (E-v2: live permit only)
    live_open(); P.require_open()
    (P.P23 / "OPEN").unlink()
    with pytest.raises(PermissionError):
        live_open(); d = None; P.seal()                                                        # an OPEN marker (even live) blocks sealing
    (P.P23 / "OPEN").unlink()
    d = P.seal(); assert (P.P23 / "SEALED.json").exists() and d["files"] == {"tables/summary_2023.json": "x"}
    with pytest.raises(PermissionError):
        P.require_open()
    with pytest.raises(PermissionError):
        P.seal()                                                                               # D5.3b: a certificate is never overwritten / re-issued
    args = type("A", (), {})(); args.i_accept_prep_only = True; args.step = "tables"; args.gpu = 3; args.workers = 2
    with pytest.raises(PermissionError):
        PC.cmd_prep(args)
    args.i_accept_prep_only = False
    with pytest.raises(SystemExit):
        PC.cmd_prep(args)
    # default sealing of the general entries: 2023 is refused by every non-prep purpose
    with pytest.raises(B.RoleError):
        B.Binding("nc_fit", _cal()).bind("20230101T00Z", "background")
    with pytest.raises(B.RoleError):
        B.Binding("nc_prep", _cal()).bind("20230101T00Z", "frame")
    with pytest.raises(B.RoleError):
        B.Binding("calibration_2019", _cal()).bind("20230101T00Z", "background")
