"""Dataset V1 tests (plan §D1, §D3, §D5, §D6, §D7): operator, static fields, cycle views (synthetic), METAR view vs the frozen H6 cache,
dataset interface, legacy H6 reproduction, statistics rules.  Real-data tests are skipped when the local data is absent."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from offgrid_da.dataset_v1 import operator as O  # noqa: E402
from offgrid_da.dataset_v1 import canonical as C  # noqa: E402
from offgrid_da.dataset_v1 import views as V  # noqa: E402
from offgrid_da.dataset_v1.common import ROOT  # noqa: E402

STATIC = ROOT / "outputs/dataset_v1/static/static_1p5.npz"
C0P_MASK = ROOT / "outputs/obs_selection_h6/c0plus/mask/era5_lsm_1p5.npz"
H6_CACHE = ROOT / "outputs/obs_time_pilot/metar_cache/befdbf8672f8fc87c071010a37ec5487253540744bd85b7ca530a8140cb612f8"
METAR_VIEW = ROOT / "outputs/dataset_v1/cycles/metar"
AVAIL = ROOT / "outputs/dataset_v1/audit/availability.csv"
STATS_CUR = ROOT / "outputs/dataset_v1/stats/current.json"
LATG = np.linspace(90, -90, 121); LON = np.arange(240) * 1.5


# ---------------------------------------------------------------------------------------------- operator
def _state_with_known_levels():
    bg = np.zeros((82, 121, 240), np.float32)
    for k, p in enumerate(O.PRESSURE):
        bg[O.LEVEL_CH["temperature"][int(p)]] = 300.0 - 10 * k
        bg[O.LEVEL_CH["u_component_of_wind"][int(p)]] = 2.0 * k
    bg[O.SURF_CH["T2M"]] = 280.0; bg[O.SURF_CH["MSLP"]] = 101325.0
    return bg


def test_operator_constant_and_analytic_fields():
    v, ok = O.bilinear(np.full((121, 240), 3.5), [0.0, 45.3, -70.1], [10.0, 200.5, 359.2], LATG, LON)
    assert ok.all() and np.allclose(v, 3.5)
    LA, LO = np.meshgrid(LATG, LON, indexing="ij"); f = 1.0 + 0.5 * LA - 0.25 * LO
    lat = np.array([10.3, -55.2, 0.7, 33.3]); lon = np.array([14.2, 200.1, 357.9, 1.6])
    v, ok = O.bilinear(f, lat, lon, LATG, LON)
    assert np.abs(v - (1.0 + 0.5 * lat - 0.25 * lon)).max() < 1e-10


def test_operator_periodic_longitude_seam_and_poles():
    LA, LO = np.meshgrid(LATG, LON, indexing="ij"); f = np.sin(np.deg2rad(LO)) + np.cos(np.deg2rad(LA))
    v, ok = O.bilinear(f, [0.0, 20.0, 89.95], [359.6, 0.4, 123.0], LATG, LON)
    assert ok.all()
    i0 = 60; wj = (359.6 - LON[239]) / 1.5                                 # between column 239 (358.5) and column 0 (0 == 360): periodic wrap
    expected_seam = f[i0, 239] * (1 - wj) + f[i0, 0] * wj
    assert abs(v[0] - expected_seam) < 1e-12 and abs(v[0] - (np.sin(np.deg2rad(359.6)) + 1)) < 1e-3
    assert abs(v[1] - (np.sin(np.deg2rad(0.4)) + np.cos(np.deg2rad(20.0)))) < 1e-3 and abs(v[2] - (np.sin(np.deg2rad(123.0)) + np.cos(np.deg2rad(89.95)))) < 1e-3   # bilinear error of a curved field on 1.5 deg
    v, ok = O.bilinear(f, [90.0, -90.0, 90.1, -90.05], [0, 0, 0, 0], LATG, LON)
    assert ok[0] and ok[1] and not ok[2] and not ok[3] and np.isfinite(v[0]) and np.isfinite(v[1]) and v[0] == f[0, 0]


def test_operator_logp_exact_levels_brackets_and_limits():
    bg = _state_with_known_levels()
    lat = np.full(6, 10.0); lon = np.full(6, 20.0); p = np.array([50.0, 100.0, 75.0, 250.0, 30.0, 1100.0])
    eq = O.state_equiv(bg, "aircraft", lat, lon, p, variables=["T"], mode="logp")
    v = eq["T"]["value"]
    assert v[0] == 300.0 and v[1] == 290.0 and v[2] == pytest.approx(300.0 - 10 * (1 - eq["T"]["w"][2]), abs=1e-9) and v[3] == 260.0
    assert eq["T"]["valid"][:4].all() and not eq["T"]["valid"][4:].any() and np.isnan(v[4]).all()
    # surface clamp option: 1013 hPa evaluated at the lowest level with the clamped flag
    eq = O.state_equiv(bg, "aircraft", lat[:2], lon[:2], np.array([1013.25, 1060.0]), variables=["T"], mode="logp", surface_clamp_hpa=1050.0)
    assert eq["T"]["valid"][0] and eq["T"]["clamped"][0] and eq["T"]["value"][0] == 180.0 and not eq["T"]["valid"][1]
    # nearest-level mode equals the level value
    eq = O.state_equiv(bg, "aircraft", lat[:1], lon[:1], np.array([260.0]), variables=["T"], mode="nearest")
    assert eq["T"]["value"][0] == 260.0 and eq["T"]["interp"] == "nearest_level"     # 260 hPa -> nearest level 250 hPa -> T = 300 - 10*4


def test_operator_surface_and_unsupported_quantity():
    bg = _state_with_known_levels()
    eq = O.state_equiv(bg, "metar", [10.0, -40.0], [20.0, 300.0], variables=["T2M", "Td", "MSLP", "U10", "V10"])
    assert np.allclose(eq["T2M"]["value"], 280.0) and np.allclose(eq["MSLP"]["value"], 101325.0)
    assert eq["Td"]["supported"] is False and np.isnan(eq["Td"]["value"]).all()
    assert eq["T2M"]["interp"] == "surface" and eq["Td"]["channel"] is None


# ---------------------------------------------------------------------------------------------- static
@pytest.mark.skipif(not STATIC.exists() or not C0P_MASK.exists(), reason="static fields / C0+ mask not built")
def test_static_fields_channels_and_masks():
    from offgrid_da.dataset_v1.static import CHANNELS
    z = np.load(STATIC); c0 = np.load(C0P_MASK)
    assert all(c in z for c in CHANNELS) and all(z[c].shape == (121, 240) for c in CHANNELS)
    assert np.array_equal(z["land_fraction"], c0["land_fraction"])
    w = np.cos(np.deg2rad(LATG)).clip(min=0)[:, None] * np.ones((1, 240))
    ocean = float((w * (z["land_fraction"] < 0.5)).sum() / w.sum()); ocean01 = float((w * (z["land_fraction"] < 0.1)).sum() / w.sum())
    assert abs(ocean - 0.713) < 0.002 and abs(ocean01 - 0.668) < 0.002
    assert 4000 < z["orography_m"].max() < 6000 and -200 < z["orography_m"].min() < 100 and (z["orography_std_m"] >= 0).all()
    assert np.allclose(z["sin_lat"], np.sin(np.deg2rad(LATG))[:, None]) and np.allclose(z["cos_lon"], np.cos(np.deg2rad(LON))[None, :])
    # seam: the adjacent-column difference at 0/360 must not be an outlier among all adjacent-column differences
    d_seam = np.abs(np.diff(z["coast_distance_km"][:, [0, -1]], axis=1)).max()
    d_all = np.abs(np.diff(z["coast_distance_km"], axis=1))
    assert d_seam <= np.quantile(d_all, 0.999) * 1.5
    # poles: north pole row is ocean (distance to coast > 0), south pole row is land
    assert z["land_fraction"][0].mean() < 0.1 and z["land_fraction"][-1].mean() > 0.9 and z["orography_m"][-1].mean() > 2000


# ---------------------------------------------------------------------------------------------- canonical flags
def test_canonical_qc_flags_and_wind_convention():
    assert C.REJECT & C.F_NORECEIPT == 0 and C.REJECT & C.F_PID_MASKED == 0          # annotations never reject
    u, v = C.wind_uv([0.0, 90.0, 180.0, 270.0], [10.0, 10.0, 10.0, 10.0])
    assert np.allclose(u, [0.0, -10.0, 0.0, 10.0]) and np.allclose(v, [-10.0, 0.0, 10.0, 0.0])
    u, v = C.wind_uv([np.nan, 10.0], [5.0, np.nan]); assert np.isnan(u).all() and np.isnan(v).all()
    assert abs(C.std_atm_pressure_hpa(0.0) - 1013.25) < 1e-6 and abs(C.std_atm_pressure_hpa(11000.0) - 226.32) < 0.05 and abs(C.std_atm_pressure_hpa(5574.0) - 500.0) < 1.0


# ---------------------------------------------------------------------------------------------- cycle views (synthetic)
def _synthetic(stream: str, rows: list[dict]) -> pd.DataFrame:
    base = {"source_id": stream, "file": "x", "msg": 0, "subset": 0, "report_id": "r", "platform_id": "P1", "platform_masked": False, "lat": 45.0, "lon": 10.0, "elev_m": np.nan,
            "obs_time": pd.NaT, "received": pd.NaT, "rcts": pd.NA, "receipt_verifiable": True, "qc_flags": 0, "var_ok": 7, "n_elements": 1, "rsrd": pd.NA, "exprsrd_h": pd.NA, "bbb": None, "corn": pd.NA,
            "T_k": 280.0, "wdir_deg": 180.0, "wspd_ms": 10.0, "u_ms": 10.0, "v_ms": 10.0}
    if stream == "aircar":
        base.update({"prlc_pa": np.nan, "ialt_m": 10000.0, "flvl_m": np.nan, "flvlst_m": np.nan, "psal_m": np.nan, "hmsl_m": np.nan, "heit_m": np.nan, "p_hpa": 264.0, "p_source": "ialt_std_atm", "pof": pd.NA, "dpof": pd.NA, "qmat": pd.NA, "qmwn": pd.NA, "qmdd": pd.NA, "td_k": np.nan, "mixr": np.nan, "rehu": np.nan})
    else:
        base.update({"s1_class": "drifting_buoy", "td_k": np.nan, "pres_pa": np.nan, "pmsl_pa": 101000.0, "sst_k": np.nan, "tiwm": pd.NA, "hsaws_m": np.nan, "hovi_m": np.nan, "pcat": pd.NA, "itso": pd.NA, "tost": pd.NA,
                     "qmat": pd.NA, "qmwn": pd.NA, "qmpr": pd.NA, "qmdd": pd.NA, "qmst": pd.NA, "buhd": "SNVD70", "shpc": "DB123", "bpid": "DB123"})
    frames = []
    for i, r in enumerate(rows):
        d = {**base, **r}; d["subset"] = i; d["report_id"] = f"r{i}"
        frames.append(pd.DataFrame([d]))
    df = pd.concat(frames, ignore_index=True)
    df["obs_time"] = pd.to_datetime(df["obs_time"], utc=True); df["received"] = pd.to_datetime(df["received"], utc=True)
    return df


def _patch_read(monkeypatch, frames_by_file):
    def fake(stream, valid):
        key = pd.Timestamp(valid).strftime("%Y%m%dT%H")
        if key not in frames_by_file:
            return None, "missing"
        return frames_by_file[key], "ok"
    monkeypatch.setattr(V, "_read_canonical", fake)


def test_view_window_receipt_and_dedup_rules(monkeypatch):
    t = pd.Timestamp("2021-03-01T00:00:00Z")
    def ts(s):
        return pd.Timestamp(s, tz="UTC")
    rows_prev = [  # file t-6h (2021-02-28T18): obs in [t-6h, t-3h15]
        {"obs_time": ts("2021-02-28T18:00:00"), "received": ts("2021-02-28T18:20:00"), "lat": 1.0},          # exactly t-6h → excluded (open lower bound)
        {"obs_time": ts("2021-02-28T18:00:01"), "received": ts("2021-02-28T18:20:00"), "lat": 2.0},          # 1 s inside → kept
        {"obs_time": ts("2021-02-28T20:00:00"), "received": ts("2021-02-28T20:10:00"), "lat": 3.0},          # kept
        {"obs_time": ts("2021-02-28T20:00:00"), "received": ts("2021-02-28T21:30:01"), "lat": 3.0, "T_k": 281.0},   # same report, later (corrected) transmission → dropped by dedup (earliest receipt wins)
        {"obs_time": ts("2021-02-28T21:30:00"), "received": ts("2021-03-01T00:30:01"), "lat": 4.0},          # receipt 1 s after t+30min → excluded
        {"obs_time": ts("2021-02-28T21:29:00"), "received": ts("2021-03-01T00:30:00"), "lat": 5.0},          # receipt exactly t+30min → kept
        {"obs_time": ts("2021-02-28T21:00:00"), "received": pd.NaT, "lat": 6.0},                            # no receipt → excluded from strict input
        {"obs_time": ts("2021-02-28T22:00:00"), "received": ts("2021-02-28T22:05:00"), "lat": 7.0, "qc_flags": C.F_QM},   # rejected QC
        {"obs_time": ts("2021-02-28T23:00:00"), "received": ts("2021-02-28T23:05:00"), "lat": 8.0, "var_ok": 0},           # no usable variable
        {"obs_time": ts("2021-02-28T20:50:00"), "received": ts("2021-02-28T21:05:00"), "lat": 10.0},          # same report relayed in the t-6h file with a LATER receipt → duplicate dropped
    ]
    rows_t = [  # file t (2021-03-01T00): obs in [t-3h15, t]
        {"obs_time": ts("2021-02-28T20:50:00"), "received": ts("2021-02-28T21:04:00"), "lat": 10.0, "file": "t"},   # EARLIER receipt of a report that also sits in the t-6h file (overlap zone) → this one wins
        {"obs_time": ts("2021-03-01T00:00:00"), "received": ts("2021-03-01T00:10:00"), "lat": 11.0, "file": "t"},    # obs exactly at t → kept (closed upper bound)
        {"obs_time": ts("2021-03-01T00:00:01"), "received": ts("2021-03-01T00:10:00"), "lat": 12.0, "file": "t"},    # future → excluded
        {"obs_time": ts("2021-02-28T22:00:00"), "received": ts("2021-02-28T22:05:00"), "lat": 13.0, "file": "t", "platform_id": "P2", "platform_masked": False},
    ]
    _patch_read(monkeypatch, {"20210228T18": _synthetic("aircar", rows_prev), "20210301T00": _synthetic("aircar", rows_t)})
    arr, f = V.build_view("aircraft", t)
    lats = sorted(np.round(arr["lat"], 3).tolist())
    assert lats == [2.0, 3.0, 5.0, 10.0, 11.0, 13.0], lats
    assert f["n_on_lower_boundary_excluded"] == 1 and f["n_receipt_after_cutoff_excluded"] == 1 and f["n_receipt_missing_in_window"] == 1 and f["n_future_after_t"] == 1
    assert f["n_duplicates_dropped"] == 2 and f["n_duplicate_groups"] == 2 and f["n_cross_file_duplicate_groups"] == 1 and f["status"] == "ok"
    # the cross-file duplicate kept the EARLIEST receipt (00:04 file from file t, not the 20:10 one from file t-6h)
    kept = arr["recv_s"][np.round(arr["lat"], 3) == 10.0][0]
    epoch = pd.Timestamp("2018-01-01T00:00:00Z")
    assert kept == int((ts("2021-02-28T21:04:00") - epoch).total_seconds())
    # closed lower bound (historical audit convention) keeps the t-6h report
    arr2, f2 = V.build_view("aircraft", t, lower_bound="closed")
    assert 1.0 in np.round(arr2["lat"], 3).tolist() and f2["n_tokens"] == f["n_tokens"] + 1


def test_view_masked_platforms_are_not_merged(monkeypatch):
    t = pd.Timestamp("2020-02-29T06:00:00Z")   # leap day
    def ts(s):
        return pd.Timestamp(s, tz="UTC")
    rows = [{"obs_time": ts("2020-02-29T03:00:00"), "received": ts("2020-02-29T03:10:00"), "lat": 5.0 + 0.1 * i, "lon": 98.0, "platform_id": "MASKSTID", "platform_masked": True, "shpc": "MASKSTID", "bpid": None} for i in range(5)]
    rows += [{"obs_time": ts("2020-02-29T03:00:00"), "received": ts("2020-02-29T03:11:00"), "lat": 5.0, "lon": 98.0, "platform_id": "MASKSTID", "platform_masked": True, "shpc": "MASKSTID", "bpid": None},   # exact duplicate (other file)
             {"obs_time": ts("2020-02-29T03:00:00"), "received": ts("2020-02-29T03:10:00"), "lat": 6.0, "lon": 99.0, "platform_id": None, "platform_masked": True, "shpc": None, "bpid": None},       # no id at all
             {"obs_time": ts("2020-02-29T03:00:00"), "received": ts("2020-02-29T03:10:00"), "lat": 6.5, "lon": 99.5, "s1_class": "ndbc_fixed_buoy", "qc_flags": C.F_CLASS, "platform_id": "46001", "bpid": None, "shpc": "46001", "buhd": "KSAA30"},  # fixed buoy → excluded
             {"obs_time": ts("2020-02-29T05:00:00"), "received": ts("2020-02-29T05:10:00"), "lat": -60.0, "lon": 300.0, "platform_id": "DB123", "bpid": "DB123", "shpc": "DB123"}]
    _patch_read(monkeypatch, {"20200229T00": _synthetic("sfcshp", rows[:6]), "20200229T06": _synthetic("sfcshp", rows[6:])})
    arr, f = V.build_view("drifter", t)
    assert f["n_tokens"] == 7 and f["n_platforms"] == 7 and f["n_platforms_masked"] == 6 and f["n_duplicates_dropped"] == 1
    assert f["s1_class_counts"] == {"drifting_buoy": 7}


def test_view_archive_status_classes(monkeypatch):
    t = pd.Timestamp("2018-01-01T00:00:00Z")     # year boundary: needs the 2017-12-31T18 object
    _patch_read(monkeypatch, {})
    arr, f = V.build_view("aircraft", t)
    assert f["status"] == "archive_missing" and arr["status"] == "archive_missing" and str(arr["valid_time"]).startswith("2018-01-01")
    rows = [{"obs_time": pd.Timestamp("2017-12-31T21:00:00", tz="UTC"), "received": pd.Timestamp("2017-12-31T21:10:00", tz="UTC"), "lat": 1.0}]
    _patch_read(monkeypatch, {"20171231T18": _synthetic("aircar", rows)})
    arr, f = V.build_view("aircraft", t)
    assert f["status"] == "partial_archive" and f["n_tokens"] == 1 and f["files"]["20180101T00"]["status"] == "missing"
    _patch_read(monkeypatch, {"20171231T18": _synthetic("aircar", rows), "20180101T00": _synthetic("aircar", [{"obs_time": pd.Timestamp("2018-01-01T00:00:00", tz="UTC"), "received": pd.Timestamp("2018-01-01T00:05:00", tz="UTC"), "lat": 2.0}])})
    arr, f = V.build_view("aircraft", t)
    assert f["status"] == "ok" and f["n_tokens"] == 2 and set(f["rows_by_file"]) == {"20171231T18", "20180101T00"}


# ---------------------------------------------------------------------------------------------- METAR view vs the frozen H6 cache
@pytest.mark.skipif(not METAR_VIEW.exists() or not H6_CACHE.exists(), reason="METAR view / H6 cache not present")
@pytest.mark.parametrize("valid", ["2018-01-05T00", "2021-01-15T00", "2022-12-31T18"])
def test_metar_view_reproduces_h6_tokens(valid):
    if not (METAR_VIEW / valid[:4] / (valid.replace("-", "").replace("T", "T") + ".npz")).exists():
        pytest.skip("cycle not built")
    from offgrid_da.dataset_v1.legacy_h6 import compare_with_cache
    r = compare_with_cache(valid)
    assert r["all_equal"], {k: v for k, v in r["equal"].items() if not v}
    assert r["n_tokens_cache"] > 0


@pytest.mark.skipif(not METAR_VIEW.exists() or not H6_CACHE.exists(), reason="METAR view / H6 cache not present")
def test_metar_view_heldout_never_in_input_and_latency_consistent():
    p = METAR_VIEW / "2018" / "20180105T00.npz"
    if not p.exists():
        pytest.skip("cycle not built")
    z = np.load(p, allow_pickle=True)
    ctx = (z["role"] == 0) & (z["alias_excluded"] == 0); held = z["role"] == 1
    assert not set(z["station_idx"][ctx]) & set(z["station_idx"][held])
    age_h = -z["obs_s"] / 3600.0 + (pd.Timestamp(str(z["valid_time"])) - pd.Timestamp("2018-01-01")).total_seconds() / 3600.0
    assert ((age_h >= 0) & (age_h <= 6)).all() and (z["bin"] == (age_h.astype(int) + 1)).all()
    assert np.allclose((z["recv_s"] - z["obs_s"]) / 60.0, z["latency_min"], atol=0.01)
    assert (z["recv_s"] <= (pd.Timestamp(str(z["valid_time"])) - pd.Timestamp("2018-01-01")).total_seconds() + 1800).all()


# ---------------------------------------------------------------------------------------------- dataset interface
requires_data = pytest.mark.skipif(not (AVAIL.exists() and STATS_CUR.exists() and METAR_VIEW.exists()), reason="dataset_v1 products not built")


@requires_data
def test_dataset_interface_layouts_and_isolation():
    from offgrid_da.dataset_v1.dataset import OffgridDataset, collate_offgrid, collate_packed, regression_check
    from offgrid_da.dataset_v1.io import split_state, flatten_state
    ds = OffgridDataset(split="val", limit=4)
    s = ds[1]
    assert s["background"].shape == (82, 121, 240) and s["target"].shape == (82, 121, 240) and s["static"].shape == (8, 121, 240)
    assert s["sample_id"] == f"v1:{s['valid_time'][:4]}{s['valid_time'][5:7]}{s['valid_time'][8:10]}T{s['valid_time'][11:13]}"
    x = s["background"].numpy(); xn = s["background_normalized"].numpy()
    mean = np.asarray(ds.state_stats["input_mean"], np.float32)[:, None, None]; std = np.asarray(ds.state_stats["input_std"], np.float32)[:, None, None]
    assert np.allclose(xn * std + mean, x, rtol=1e-4, atol=1e-3)                       # normalisation round trip
    ds2 = OffgridDataset(split="val", limit=4, state_layout="split", include_static=False)
    s2 = ds2[1]
    assert s2["background"][0].shape == (4, 121, 240) and s2["background"][1].shape == (13, 6, 121, 240) and "static" not in s2
    assert np.array_equal(flatten_state(s2["background"][0].numpy(), s2["background"][1].numpy()), x)
    surf, up = split_state(x); assert np.array_equal(flatten_state(surf, up), x) and np.array_equal(up[4, 1], x[4 + 13 + 4])   # upper[p, var] = flat[4 + var*13 + p]
    # observations: context tokens only, held-out separate; target not among observations
    obs = s["observations"]
    held = s["evaluation"]["metar_heldout"]
    assert not (set(obs["metar"]["station_idx"].tolist()) & set(held["station_idx"].tolist()))   # context and held-out stations are disjoint (station table shared)
    assert "target" not in obs and all(not k.endswith("heldout") for k in obs)
    assert obs["metar"]["n"] == obs["metar"]["value"].shape[0] == obs["metar"]["history_values"].shape[0]
    assert regression_check(ds, 1)["metar"] and regression_check(ds, 1)["background_equal"]
    # collate
    batch = collate_offgrid([ds[0], ds[1], ds[2]])
    assert batch["background"].shape == (3, 82, 121, 240) and batch["static"].shape == (3, 8, 121, 240)
    for src in ("metar", "aircraft", "drifter"):
        blk = batch["observations"][src]
        assert blk["mask"].shape == (3, int(blk["n"].max())) and torch.equal(blk["mask"].sum(1), blk["n"])
    packed = collate_packed([ds[0], ds[1], ds[2]])
    for src in ("metar", "aircraft", "drifter"):
        assert packed["observations_packed"][src]["segment"].shape[0] == int(packed["observations"][src]["n"].sum())
    with pytest.raises(ValueError):
        OffgridDataset(split="sealed")


@requires_data
def test_dataset_innovations_and_ages():
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    ds = OffgridDataset(split="test_00z", limit=2, sources=("metar", "aircraft"))
    s = ds[0]; a = s["observations"]["aircraft"]
    if a["n"] > 0:
        assert torch.allclose(a["innov"]["T"][a["masks"]["T"] & a["bg_valid"]["T"]], (a["values"]["T"] - a["bg_equiv"]["T"])[a["masks"]["T"] & a["bg_valid"]["T"]], rtol=1e-5, atol=1e-3)
        assert ((a["age_h"] >= 0) & (a["age_h"] < 6)).all() and (a["latency_min"] > 0).float().mean() > 0.95
        assert a["p_hpa"].min() > 100 and a["p_hpa"].max() < 1100
    assert ds.split == "test_00z" and all(v.hour == 0 for v in ds.valid_times)


# ---------------------------------------------------------------------------------------------- legacy H6 forward
@pytest.mark.skipif(not torch.cuda.is_available() or not H6_CACHE.exists() or not METAR_VIEW.exists(), reason="needs GPU 2/3 and the H6 cache")
@pytest.mark.slow
def test_legacy_h6_checkpoint_forward():
    from offgrid_da.dataset_v1.legacy_h6 import forward_check, compare_with_cache
    assert compare_with_cache("2021-01-15T00")["all_equal"]
    r = forward_check("2021-01-15T00", device="cuda:0")
    assert r["analysis_max_abs_diff"] == 0.0 and r["analysis_abs_max"] > 0.01


# ---------------------------------------------------------------------------------------------- statistics rules
def test_physical_rmse_and_wind_vector_pooling():
    from offgrid_da.dataset_v1.io import read_background
    from offgrid_da.data.full_state_data import CHANNELS
    p = ROOT / "outputs/single_da_12_aifs_background/normalization.json"
    if not p.exists():
        pytest.skip("legacy normalisation absent")
    lg = json.loads(p.read_text()); std = np.asarray(lg["input_std"])
    rng = np.random.default_rng(0); err_n = rng.normal(size=(82, 121, 240)).astype(np.float32)
    iu, iv = CHANNELS.index("10m_u_component_of_wind"), CHANNELS.index("10m_v_component_of_wind")
    mse_n = (err_n ** 2).mean((1, 2))
    phys = np.sqrt(mse_n) * std                                     # physical RMSE per channel = normalised RMSE × state std
    assert np.allclose(phys[iu], np.sqrt(((err_n[iu] * std[iu]) ** 2).mean()), rtol=1e-5)
    wind = np.sqrt((mse_n[[iu, iv]] * std[[iu, iv]] ** 2).mean())   # pool SSE of u and v (in physical units), then one sqrt
    assert abs(wind - np.sqrt((((err_n[iu] * std[iu]) ** 2).sum() + ((err_n[iv] * std[iv]) ** 2).sum()) / (2 * err_n[iu].size))) < 1e-6
    assert abs(wind - 0.5 * (phys[iu] + phys[iv])) > 1e-3           # NOT the mean of two RMSEs


@requires_data
def test_stats_are_train_only_and_complete():
    cur = json.loads(STATS_CUR.read_text()); d = ROOT / cur["dir"]
    st = json.loads((d / "state_stats.json").read_text()); ob = json.loads((d / "obs_stats.json").read_text())
    assert st["train_cycles"] == 4384 and st["legacy"]["max_rel_std_diff"] < 1e-3
    keys = ob["keys"]
    for k in ("metar/T2M", "metar/Td", "metar/MSLP", "aircraft/T/300-500", "aircraft/U/300-500", "drifter/T2M", "drifter/MSLP"):
        assert keys[k]["value"]["n"] > 0 and keys[k]["value"]["std"] > 0
    assert keys["metar/Td"]["extra"]["background_supported"] is False and keys["metar/T2M"]["extra"]["background_supported"] is True
    assert keys["metar/T2M"]["innov"]["n"] > 0 and abs(keys["metar/T2M"]["innov"]["mean"]) < 1.0
    assert all(not k.startswith("drifter/U") for k in keys)       # drifter wind masked by decision


@requires_data
def test_dataset_empty_source_bad_cache_signature_and_workers(tmp_path):
    import torch
    from torch.utils.data import DataLoader
    from offgrid_da.dataset_v1.dataset import OffgridDataset, collate_offgrid
    from offgrid_da.dataset_v1.common import AUDIT
    av = pd.read_csv(AUDIT / "availability.csv")
    # empty source: a 2022 cycle whose aircar objects are absent in the archive → explicit empty block with status, never a fake observation
    gap = av.loc[(av.split == "test") & (av.aircraft_archive_status == "archive_missing")].sort_values("valid")
    if len(gap):
        ds = OffgridDataset(split="test", limit=None, sources=("metar", "aircraft"))
        i = ds.valid_times.index(pd.Timestamp(gap.valid.iloc[0]))
        s = ds[i]; a = s["observations"]["aircraft"]
        assert a["n"] == 0 and a["status"] == "archive_missing" and s["metadata"]["source_status"]["aircraft"] == "archive_missing"
        assert torch.isfinite(s["background"]).all() and s["observations"]["metar"]["n"] > 0
        with pytest.raises(RuntimeError):
            OffgridDataset(split="test", limit=None, sources=("metar", "aircraft"), strict_sources=True)[i]
    # derived cache: written, reused, rejected when stale, rejected when corrupt
    cache = tmp_path / "derived"
    ds = OffgridDataset(split="val", limit=3, sources=("metar",), derived_cache=cache)
    d0 = ds.derived(0); n_files = len(list(cache.rglob("*.pt")))
    assert n_files == 1 and ds.derived(0)["observations"]["metar"]["n"] == d0["observations"]["metar"]["n"]
    ds2 = OffgridDataset(split="val", limit=3, sources=("metar",), derived_cache=cache, window_hours=5)   # different rule → different signature → no stale reuse
    assert ds2.signature != ds.signature and len(list((cache / ds2.signature).rglob("*.pt"))) == 0     # new signature → nothing reused until derived() runs
    f = next((cache / ds.signature).glob("*.pt")); f.write_bytes(b"corrupt")
    with pytest.raises(Exception):
        ds.derived(0)
    # multiprocessing determinism: the same index through a 2-worker DataLoader equals the single-process sample
    ds3 = OffgridDataset(split="val", limit=4, sources=("metar", "aircraft"))
    dl = DataLoader(ds3, batch_size=1, shuffle=False, num_workers=2, collate_fn=lambda x: x[0])
    got = list(iter(dl))
    for i, s in enumerate(got):
        ref = ds3[i]
        assert s["sample_id"] == ref["sample_id"] and torch.equal(s["background"], ref["background"]) and torch.equal(s["observations"]["metar"]["value"], ref["observations"]["metar"]["value"])
