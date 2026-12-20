"""dataset_v2_cplus (D0–D4): C+ calendar, sealed-year guard (before open), partition / fit-scope isolation, cache signatures, manifest,
forecast denominators, pilot structural checks and budget guards.  CPU only; synthetic data; never touches real sealed-year data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from offgrid_da.dataset_v2 import split as S  # noqa: E402
from offgrid_da.dataset_v2 import access as A  # noqa: E402
from offgrid_da.dataset_v2 import manifest as M  # noqa: E402
from offgrid_da.dataset_v2 import pilot as P  # noqa: E402
from offgrid_da.dataset_v2 import common as C  # noqa: E402

T = pd.Timestamp


# --------------------------------------------------------------------------------------------- calendar
def test_calendar_totals_and_roles():
    cal = S.build_calendar()
    ver = S.verify_calendar(cal)
    assert ver["ok"], ver["problems"]
    assert len(cal) == 26300 == ver["theory_total"]
    assert ver["role_counts"] == {"nc_train": 14612, "da_train": 4384, "validation": 1460, "historical": 1460, "primary_test": 1460, "secondary_test": 1464, "extended_test": 1460}
    assert ver["first"] == "2008-01-01T00:00:00Z" and ver["last"] == "2025-12-31T18:00:00Z"
    assert S.ROLE_YEARS == {"nc_train": (2008, 2017), "da_train": (2018, 2020), "validation": (2021, 2021), "historical": (2022, 2022), "primary_test": (2023, 2023), "secondary_test": (2024, 2024), "extended_test": (2025, 2025)}


@pytest.mark.parametrize("year,n", [(2008, 1464), (2009, 1460), (2012, 1464), (2016, 1464), (2020, 1464), (2021, 1460), (2024, 1464), (2025, 1460)])
def test_leap_years_and_phase_set(year, n):
    cy = S.cycles_of_year(year)
    assert len(cy) == n == S.theoretical_cycles(year)
    assert {c.hour for c in cy} == {0, 6, 12, 18}
    assert cy[0] == T(f"{year}-01-01 00:00") and cy[-1] == T(f"{year}-12-31 18:00")
    assert all((b - a) == pd.Timedelta(hours=6) for a, b in zip(cy, cy[1:]))


def test_leap_day_cycles_present():
    cy = S.cycles_of_year(2012)
    feb29 = [c for c in cy if (c.month, c.day) == (2, 29)]
    assert [c.hour for c in feb29] == [0, 6, 12, 18]
    c = S.make_cycle(T("2012-02-29 00:00"))
    assert c.role == "nc_train" and c.aifs_frames == ("2012022812", "2012022818")


def test_year_boundary_roles_and_first_cycle_frames():
    last17 = S.make_cycle(T("2017-12-31 18:00")); first18 = S.make_cycle(T("2018-01-01 00:00"))
    assert last17.role == "nc_train" and first18.role == "da_train"
    assert first18.aifs_frames == ("2017123112", "2017123118")            # 2018 cycle needs the 2017-12-31 tail (exists locally)
    assert S.make_cycle(T("2008-01-01 00:00")).aifs_frames == ("2007123112", "2007123118")
    assert S.make_cycle(T("2021-12-31 18:00")).role == "validation" and S.make_cycle(T("2022-01-01 00:00")).role == "historical"
    assert S.make_cycle(T("2023-12-31 18:00")).role == "primary_test" and S.make_cycle(T("2024-01-01 00:00")).role == "secondary_test"


def test_dependency_times_obs_window_and_receipt():
    c = S.make_cycle(T("2019-01-15 06:00"))
    assert c.aifs_init_utc == "2019-01-15T00:00:00Z" and c.aifs_frames == ("2019011418", "2019011500")   # t−12 h, t−6 h
    assert c.obs_window_utc == ("2019-01-15T00:00:00Z", "2019-01-15T06:00:00Z") and c.obs_window_lower_open
    assert c.receipt_deadline_utc == "2019-01-15T06:30:00Z"
    assert c.sample_id == "20190115T06Z" and S.background_name(T("2019-01-15 06:00")) == "state_20190115T06.npz"


def test_make_cycle_rejects_non_synoptic_time():
    with pytest.raises(ValueError):
        S.make_cycle(T("2019-01-15 03:00"))
    with pytest.raises(ValueError):
        S.make_cycle(T("2019-01-15 06:07"))
    with pytest.raises(ValueError):
        S.role_of_year(2026)


def test_signature_is_order_independent_and_content_sensitive():
    cal = S.build_calendar(); sig = S.calendar_signature(cal)
    rng = np.random.default_rng(0); perm = [cal[i] for i in rng.permutation(len(cal))]
    assert S.calendar_signature(perm) == sig
    other = list(cal); other[5] = S.make_cycle(T(other[5].valid_utc.replace("Z", "")) + pd.Timedelta(hours=6))
    assert S.calendar_signature(other) != sig


# --------------------------------------------------------------------------------------------- duplicate / missing / extra cycles
def test_verify_detects_duplicate_missing_and_phase_errors():
    cal = S.build_calendar(range(2018, 2021))
    dup = cal + [cal[10]]
    v = S.verify_calendar(dup); assert not v["ok"] and any("duplicate" in p for p in v["problems"])
    missing = [c for i, c in enumerate(cal) if i != 100]
    v = S.verify_calendar(missing); assert not v["ok"] and any("contiguous" in p or "theory" in p for p in v["problems"])
    extra = cal + [S.make_cycle(T("2019-06-15 00:00"))]            # duplicate id → caught as duplicate
    assert not S.verify_calendar(extra)["ok"]


# --------------------------------------------------------------------------------------------- observation window / receipt rules
def test_obs_window_bounds_equality_and_future_obs():
    t = T("2020-03-01 12:00")
    assert S.in_obs_window(t, t)                                           # upper bound closed
    assert not S.in_obs_window(t - pd.Timedelta(hours=6), t)              # lower bound open
    assert S.in_obs_window(t - pd.Timedelta(hours=5, minutes=59), t)
    assert not S.in_obs_window(t - pd.Timedelta(hours=6, minutes=1), t)       # 6 h 1 min before t is outside the open lower bound
    assert not S.in_obs_window(t + pd.Timedelta(minutes=1), t)            # future observation (obs > t) is out


def test_receipt_deadline_equality_and_missing():
    t = T("2020-03-01 12:00")
    assert S.received_in_time(t + pd.Timedelta(minutes=30), t)            # equality allowed
    assert not S.received_in_time(t + pd.Timedelta(minutes=31), t)
    assert not S.received_in_time(None, t) and not S.received_in_time(np.nan, t)
    assert not S.received_in_time(pd.NaT, t)


def test_cross_year_context_flag():
    assert S.cross_year_context(T("2021-01-01 00:00")) and S.cross_year_context(T("2021-01-01 06:00"))
    assert not S.cross_year_context(T("2021-01-01 12:00")) and not S.cross_year_context(T("2021-06-15 00:00"))
    c = S.make_cycle(T("2021-01-01 00:00"))
    assert c.obs_window_utc[0].startswith("2020-12-31") and c.role == "validation"   # context from 2020, label year 2021
    assert c.obs_history_context_utc[0] == "2020-12-31T17:00:00Z"                       # first METAR hourly partition (t−6 h−45 min)
    assert S.make_cycle(T("2021-01-01 06:00")).obs_history_context_utc[0] == "2020-12-31T23:00:00Z"


# --------------------------------------------------------------------------------------------- access policy: sealed years intercepted before open
def test_default_policy_denies_everything_and_metadata_is_open():
    pol = A.AccessPolicy.deny_all()
    for y in (2019, 2022, 2023):
        with pytest.raises(A.SealedAccessError):
            pol.authorize(T(f"{y}-06-15 00:00"), "numeric")
        assert pol.authorize(T(f"{y}-06-15 00:00"), "metadata") == S.role_of_year(y)
    with pytest.raises(A.AccessError):
        pol.authorize(T("2019-06-15 00:00"), "write")


def test_sealed_access_is_refused_before_the_file_is_opened(tmp_path):
    missing = tmp_path / "does_not_exist.npz"                              # opening it would raise FileNotFoundError
    for y in (2022, 2023, 2024, 2025):
        with pytest.raises(A.SealedAccessError):
            P.POLICY_PILOT.open_numeric(T(f"{y}-06-15 00:00"), missing)
    with pytest.raises((A.SealedAccessError, A.PartitionError)):
        P.POLICY_PILOT.open_numeric(T("2026-01-01 00:00"), missing)        # outside the split → PartitionError (AccessError subclass)
    f = tmp_path / "x.npz"; np.savez(f, a=np.arange(3))
    with np.load(f) as z:
        ref = z["a"].copy()
    with P.POLICY_PILOT.open_numeric(T("2019-06-15 00:00"), f) as z:        # open year → open proceeds
        assert np.array_equal(z["a"], ref)


def test_policy_refuses_unknown_roles_and_override():
    with pytest.raises(A.AccessError):
        A.AccessPolicy.for_purpose("x", ("nc_train", "nope"))
    with pytest.raises(A.AccessError):
        A.assert_role_override("da_train", T("2008-01-01 00:00"))          # nc_train stamp asked as da_train
    assert A.assert_role_override("nc_train", T("2008-01-01 00:00")) is None


def test_partition_isolation_mixed_years_and_cross_partition_labels():
    with pytest.raises(A.PartitionError):
        A.assert_same_partition([T("2017-12-31 18:00"), T("2018-01-01 00:00")])
    assert A.assert_same_partition([T("2018-01-01 00:00"), T("2020-12-31 18:00")]) == "da_train"
    with pytest.raises(A.PartitionError):
        A.assert_same_partition([T("2021-01-01 00:00")], role="da_train")
    with pytest.raises(A.PartitionError):
        A.assert_label_in_partition(T("2018-01-01 00:00"), T("2017-12-31 18:00"))   # label in the next partition
    A.assert_label_in_partition(T("2019-01-01 00:00"), T("2019-01-01 06:00"))


# --------------------------------------------------------------------------------------------- fit scopes / refit / units / reconciliation
def test_fit_scope_rules():
    with pytest.raises(A.PartitionError):
        A.assert_fit_scope("nc", [2018, 2019, 2020])                       # old 2018–2020 statistics are not admissible for NC
    with pytest.raises(A.PartitionError):
        A.assert_fit_scope("nc", list(range(2008, 2018)) + [2021])
    with pytest.raises(A.PartitionError):
        A.assert_fit_scope("da", [2018, 2021])
    with pytest.raises(A.PartitionError):
        A.assert_fit_scope("selection", [2020])
    sig = A.assert_fit_scope("nc", range(2008, 2018))
    assert sig == A.fit_years_signature("nc", range(2008, 2018)) and len(sig) == 64
    assert A.scope_years("da") == (2018, 2019, 2020) and A.scope_years("nc") == tuple(range(2008, 2018))


def test_legacy_headers_without_scope_are_historical_only():
    legacy = {"interval": ["2018-01-01", "2021-01-01"], "loss_weights": [1.0] * 82}
    with pytest.raises(A.PartitionError):
        A.assert_stats_header(legacy, "nc")
    with pytest.raises(A.PartitionError):
        A.assert_stats_header(legacy, "da")                                # same years but unsigned → still not admissible
    good = {"fit_years": list(range(2008, 2018))}
    assert A.assert_stats_header(good, "nc").startswith


def test_refit_loss_weights_same_formula_signed_scope():
    sys.path.insert(0, str(ROOT / "scripts"))
    import error_balanced as EB
    rng = np.random.default_rng(1)
    per = {f"2008-{m:02d}": rng.random(82) + 0.5 for m in range(1, 13)}
    out = A.refit_loss_weights(per, "nc")
    mse = np.mean(np.stack(list(per.values())), axis=0); w, scale = EB.fit_weights(mse)
    assert np.allclose(out["loss_weights"], w) and np.allclose(out["effective_normalized_error_scale"], scale)
    assert out["fit_years"] == [2008] and out["fit_years_signature"] == A.fit_years_signature("nc", [2008])
    with pytest.raises(A.PartitionError):
        A.refit_loss_weights({"2019-01": per["2008-01"]}, "nc")          # 2019 errors into NC weights → refused
    with pytest.raises(A.PartitionError):
        A.refit_loss_weights({"2019-01": per["2008-01"], "2021-02": per["2008-02"]}, "da")  # 2021 into DA fit → refused
    ok_da = A.refit_loss_weights({"2019-01": per["2008-01"], "2020-02": per["2008-02"]}, "da")
    assert ok_da["fit_years"] == [2019, 2020]
    with pytest.raises(ValueError):
        A.refit_loss_weights({"2008-01": np.zeros(82)}, "nc")            # fit_weights needs positive finite moments


def test_unit_round_trip_and_scale_reconciliation():
    x = np.array([[250.0, 290.0], [100000.0, 95000.0]]); mean = np.array([280.0, 98000.0]); std = np.array([15.0, 1200.0])
    err = A.round_trip_check(x, mean, std)
    assert err < 1e-9
    new = {"mean": mean.tolist(), "std": std.tolist(), "fit_years": [2008], "fit_years_signature": "s", "split_version": "v"}
    old = {"mean": (mean + 2).tolist(), "std": (std * 1.1).tolist()}
    rec = A.reconcile_scales(new, old)
    assert len(rec["per_channel"]["std_ratio_new_over_old"]) == 2 and np.allclose(rec["per_channel"]["std_ratio_new_over_old"], 1 / 1.1)
    assert abs(A.score_under_scale(np.array([1.0, 2.0]), std) - (15.0 + 2400.0) / 2) < 1e-9


# --------------------------------------------------------------------------------------------- cache signature / recovery
def test_cache_signature_rejects_stale_and_recovers(tmp_path):
    sig = A.cache_signature("cal", "da_train", A.fit_years_signature("da", [2018]), "fit")
    assert sig != A.cache_signature("cal", "nc_train", A.fit_years_signature("da", [2018]), "fit")
    assert sig != A.cache_signature("cal", "da_train", A.fit_years_signature("da", [2018, 2019]), "fit")
    h = tmp_path / "h.json"
    r = A.load_or_rebuild(h, sig, lambda s: {"written": s}); assert r["status"] == "rebuilt" or r["status"] == "reused"
    # the rebuild above did not write the header (stub) → write a stale one and check refusal + rebuild path
    h.write_text(json.dumps({"signature": "stale", "fit_years": [2018, 2019, 2020]}))
    with pytest.raises(A.CacheSignatureError):
        A.check_cache_header(json.loads(h.read_text()), sig)
    calls = []

    def rebuild(s):
        calls.append(s); h.write_text(json.dumps({"signature": s}))
        return "ok"
    r = A.load_or_rebuild(h, sig, rebuild); assert r["status"] == "rebuilt" and calls == [sig]
    r = A.load_or_rebuild(h, sig, rebuild); assert r["status"] == "reused" and len(calls) == 1     # resume: identical rerun reuses


# --------------------------------------------------------------------------------------------- forecast batches
def test_forecast_leads_grouped_by_init_year_and_denominators():
    assert S.forecast_leads_within_partition(T("2019-12-31 12:00"), 240) == [6]             # 2020-01-01T00 (lead 12) is already 2020 → excluded
    assert S.forecast_leads_within_partition(T("2020-12-31 12:00"), 240) == [6]             # +12 h already lands in 2021 (validation)
    assert len(S.forecast_leads_within_partition(T("2019-06-15 00:00"), 240)) == 40
    recs = S.forecast_records([T("2025-12-31 12:00")], 240)
    last = recs[-1]
    assert last["valid_utc"].startswith("2026-01-10") and last["valid_role"] == "outside_split" and last["label_in_partition"] is False
    d = S.forecast_denominator([T("2019-12-31 12:00")], 240)
    assert d["per_init_year"]["2019"]["dropped_cross_partition"] == 39 and d["per_init_year"]["2019"]["label_in_partition"] == 1
    d25 = S.forecast_denominator([T("2025-12-31 12:00")], 240)
    assert d25["per_init_year"]["2025"]["reference_years_needed"] == [2025, 2026]
    with pytest.raises(ValueError):
        S.forecast_records([T("2019-06-15 06:00")], 240)                                     # 00/12 UTC main table only


# --------------------------------------------------------------------------------------------- manifest
def test_calendar_document_and_manifest_roundtrip(tmp_path):
    doc = M.build_calendar_document()
    assert doc["n_cycles"] == 26300 and doc["kind"] == "split_calendar" and doc["signature"] == S.calendar_signature(S.build_calendar())
    p = tmp_path / "cal.json"; info = M.write_calendar(p)
    loaded = M.load_document(p, "split_calendar"); assert loaded["signature"] == doc["signature"]
    sm = M.SplitManifest(loaded, p)
    assert len(sm) == 26300 and sm.role_of("20230315T12Z") == "primary_test" and sm.role_of_time(T("2008-01-01")) == "nc_train"
    assert len(sm.cycles("nc_train")) == 14612 and sm.sample_ids("secondary_test")[0] == "20240101T00Z"
    with pytest.raises(A.AccessError):
        sm.sample("20230101T00Z", role="validation")
    with pytest.raises(A.AccessError):
        sm.sample("20260101T00Z")
    rows = [{"sample_id": c["sample_id"], "aifs_background": "ok" if c["role"] == "nc_train" else "not_downloaded", "era5_1p5": "reused", "pair_ok": c["role"] == "nc_train"} for c in loaded["cycles"]]
    man = M.attach_status(loaded, rows)
    assert man["kind"] == "split_manifest" and man["calendar_signature"] == loaded["signature"] and man["signature"] == loaded["signature"]
    assert man["summary"]["nc_train"]["pair_ok"] == 14612 and man["summary"]["primary_test"]["aifs_background"] == {"not_downloaded": 1460}
    mp = tmp_path / "man.json"; M.write_manifest(man, mp); m2 = M.load_document(mp, "split_manifest")
    assert M.SplitManifest(m2).counts()["extended_test"] == 1460
    with pytest.raises(ValueError):
        M.attach_status(loaded, rows[:-1])                                                  # missing cycles refused
    df = M.manifest_table(m2); assert len(df) == 26300 and set(df.columns) >= {"sample_id", "role", "aifs_background", "missing"}


def test_tampered_calendar_or_manifest_is_rejected(tmp_path):
    doc = M.build_calendar_document()
    doc["cycles"][7]["role"] = "da_train"                                                   # edit one role → signature mismatch
    p = tmp_path / "cal.json"; p.write_text(json.dumps(doc))
    with pytest.raises(A.AccessError):
        M.load_document(p, "split_calendar")
    doc2 = M.build_calendar_document(); doc2["cycles"] = doc2["cycles"][:-1]               # truncated
    p.write_text(json.dumps(doc2))
    with pytest.raises(A.AccessError):
        M.load_document(p, "split_calendar")
    doc3 = M.build_calendar_document(); doc3["cycles"][3]["receipt_deadline_utc"] = "2008-01-01T00:31:00Z"   # deadline edited
    p.write_text(json.dumps(doc3))
    with pytest.raises(A.AccessError):
        M.load_document(p, "split_calendar")


# --------------------------------------------------------------------------------------------- pilot: structural checks, comparison, budget
def _synthetic_bg(seed=0, n_lon=240, lat_flip=False, pressure=None, t2m_shift=0.0):
    rng = np.random.default_rng(seed)
    lat = np.linspace(90, -90, 121); lon = np.arange(n_lon) * 1.5
    p = np.array(pressure or [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
    s = np.zeros((4, 1, 121, n_lon), np.float32); l = np.zeros((6, 13, 121, n_lon), np.float32)
    s[0] = rng.normal(0, 5, (121, n_lon)); s[1] = rng.normal(0, 5, (121, n_lon)); s[2] = 280 + 20 * np.cos(np.deg2rad(lat))[:, None] + t2m_shift + rng.normal(0, 2, (121, n_lon)); s[3] = 100000 + rng.normal(0, 1000, (121, n_lon))
    l[:] = rng.normal(0, 10, (6, 13, 121, n_lon))
    if lat_flip:
        lat = lat[::-1]
    return {"surface": s, "level": l, "latitude": lat, "longitude": lon, "pressure_hpa": p}


def test_structural_checks_pass_and_catch_grid_errors():
    ok = P.structural_checks(_synthetic_bg(), "ok")
    assert ok["lat_ok"] and ok["lon_ok"] and ok["pressure_ok"] and ok["finite"] and ok["units_plausible"]
    assert P.structural_checks(_synthetic_bg(lat_flip=True), "flip")["lat_ok"] is False
    assert P.structural_checks(_synthetic_bg(pressure=[1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]), "p")["pressure_ok"] is False
    bad = _synthetic_bg(); bad["surface"][2, 0, 0, 0] = np.nan
    assert P.structural_checks(bad, "nan")["finite"] is False
    assert P.structural_checks(_synthetic_bg(t2m_shift=60.0), "units")["units_plausible"] is False     # +60 K → implausible, flagged


def test_compare_one_bitwise_and_difference_reporting(tmp_path):
    a = _synthetic_bg(1); b = {k: v.copy() for k, v in a.items()}
    pa, pb = tmp_path / "a.npz", tmp_path / "b.npz"
    for p, d in ((pa, a), (pb, b)):
        np.savez_compressed(p, **d)
    r = P.compare_one(pa, pb); assert r["bitwise_equal_all_channels"] and r["max_abs_diff_overall"] == 0.0 and r["n_channels_bitwise"] == 82 and r["grid_equal"]
    b["surface"][2, 0, 3, 4] += 0.5; np.savez_compressed(pb, **b)
    r = P.compare_one(pa, pb); assert not r["bitwise_equal_all_channels"] and r["n_channels_bitwise"] == 81 and abs(r["max_abs_diff_overall"] - 0.5) < 1e-6
    assert r["per_channel"][2]["channel"] == "2t" and r["per_channel"][2]["max_abs_diff"] > 0     # generator short names, surface order 10u,10v,2t,msl


def test_pilot_specs_follow_the_frame_rule_and_budget_guard(tmp_path):
    for name, spec in P.PILOTS.items():
        day = pd.Timestamp(spec["day"])
        for h in P.PHASES:
            c = S.make_cycle(day + pd.Timedelta(hours=h))
            assert set(c.aifs_frames) <= set(spec["stamps"]), (name, c)
        assert spec["role"] in S.OPEN_ROLES                                            # no sealed year is ever piloted
    led = tmp_path / "pilot_ledger.jsonl"
    led.write_text(json.dumps({"stage": "download", "status": "ok", "bytes_new": 17 * 2 ** 30}) + "\n")
    with pytest.raises(A.AccessError):
        P._check_budget(tmp_path, 1)                                                   # 17 GiB already > 16 GiB transfer budget
    assert P.budget_snapshot(tmp_path)["external_transfer_GiB"] == 17.0
    assert P.TOLERANCE["bitwise"] is True and P.TOLERANCE["max_abs_diff"] == 0.0


def test_budget_snapshot_sums_gpu_and_bytes(tmp_path):
    led = tmp_path / "pilot_ledger.jsonl"
    led.write_text("\n".join(json.dumps(e) for e in [{"stage": "download", "status": "ok", "bytes_new": 2 ** 30}, {"stage": "chain", "status": "ok", "gpu_seconds": 900.0}, {"stage": "chain", "status": "failed", "gpu_seconds": 100.0}]) + "\n")
    b = P.budget_snapshot(tmp_path)
    assert b["external_transfer_GiB"] == 1.0 and abs(b["gpu_hours"] - 1000.0 / 3600) < 1e-4 and b["gpu_limit_hours"] == C.BUDGET["gpu_hours"] == 1.0


def test_budget_constants_match_the_plan():
    assert C.BUDGET == {"external_transfer_GiB": 16.0, "new_data_peak_GiB": 32.0, "gpu_hours": 1.0, "gpus": 1, "heavy_io_jobs": 1, "cpu_workers": 4}
    assert P.PILOTS["y2008"]["stamps"][0] == "2007123112" and P.PILOTS["y2017"]["link_existing"]["2017123112"].name == "2017123112.npy.zst"
