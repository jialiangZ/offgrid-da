"""obs_selection_h6 (plan e888f20 §A/§B) — regression tests for the input switch, coverage geometry, budget ledger, decoders' pure
helpers and the ingest token layout.  No network, no GPU, no raw data required (slow/GPU-dependent steps live in the CLI)."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from offgrid_da.obs_selection import audit as A
from offgrid_da.obs_selection import common as C
from offgrid_da.obs_selection import satwnd as S
from offgrid_da.obs_selection import ingest as I
from offgrid_da.obs_selection.budget import extrapolate_effective


def _aircraft_df():
    t = pd.Timestamp("2021-01-15 00:00")
    rows = [
        # in window, receipt ok -> strict
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=30), received=t + pd.Timedelta(minutes=10), lat=40.0, lon=-100.0, platform_id="A1", acid="A1", acrn=None, rpid=None, t_k=270.0, wdir=270.0, wspd=20.0, rsrd=128.0, exprsrd_h=48.0, flvl_m=10000.0, dpof=5.0, pof=3.0, qmat=None, qmwn=None, mixr=None, rehu=None, td_k=None, u_ms=None, v_ms=None),
        # duplicate of the first (same platform, minute, position) -> dropped
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=30), received=t + pd.Timedelta(minutes=12), lat=40.0, lon=-100.0, platform_id="A1", acid="A1", acrn=None, rpid=None, t_k=270.1, wdir=270.0, wspd=20.0, rsrd=128.0, exprsrd_h=48.0, flvl_m=10000.0, dpof=5.0, pof=3.0, qmat=None, qmwn=None, mixr=None, rehu=None, td_k=None, u_ms=None, v_ms=None),
        # in window but received after t+30 -> excluded from strict (retrospective)
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=20), received=t + pd.Timedelta(minutes=45), lat=41.0, lon=-101.0, platform_id="A2", acid=None, acrn="N2", rpid="R2", t_k=271.0, wdir=280.0, wspd=21.0, rsrd=128.0, exprsrd_h=48.0, flvl_m=2000.0, dpof=6.0, pof=5.0, qmat=None, qmwn=None, mixr=0.001, rehu=None, td_k=None, u_ms=None, v_ms=None),
        # AFTER t -> never used
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t + pd.Timedelta(minutes=30), received=t + pd.Timedelta(minutes=35), lat=42.0, lon=-102.0, platform_id="A3", acid="A3", acrn=None, rpid=None, t_k=272.0, wdir=290.0, wspd=22.0, rsrd=128.0, exprsrd_h=48.0, flvl_m=11000.0, dpof=5.0, pof=3.0, qmat=None, qmwn=None, mixr=None, rehu=None, td_k=None, u_ms=None, v_ms=None),
        # older than the window
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t - pd.Timedelta(hours=7), received=t - pd.Timedelta(hours=6), lat=43.0, lon=-103.0, platform_id="A4", acid="A4", acrn=None, rpid=None, t_k=273.0, wdir=300.0, wspd=23.0, rsrd=128.0, exprsrd_h=48.0, flvl_m=11000.0, dpof=5.0, pof=3.0, qmat=None, qmwn=None, mixr=None, rehu=None, td_k=None, u_ms=None, v_ms=None),
        # no receipt time -> excluded from strict
        dict(file="gdas.20210115.t00z.aircar.bufr_d.nr", obs_time=t - pd.Timedelta(minutes=10), received=pd.NaT, lat=44.0, lon=-104.0, platform_id="A5", acid="A5", acrn=None, rpid=None, t_k=274.0, wdir=310.0, wspd=24.0, rsrd=None, exprsrd_h=None, flvl_m=11000.0, dpof=5.0, pof=3.0, qmat=None, qmwn=None, mixr=None, rehu=None, td_k=None, u_ms=None, v_ms=None),
    ]
    return pd.DataFrame(rows)


def test_select_strict_drops_future_late_and_noreceipt():
    t = pd.Timestamp("2021-01-15 00:00"); df = _aircraft_df()
    strict = A.select_strict(df, t)
    assert set(strict.platform_id) == {"A1"}                       # only the in-window, receipt<=t+30 report
    retro = A.select_strict(df, t, require_receipt=False)
    assert set(retro.platform_id) == {"A1", "A2", "A5"}            # retrospective group keeps late / no-receipt in-window rows, never after-t rows
    by_t = A.select_strict(df, t, latency_min=0)
    assert set(by_t.platform_id) == set()                           # sensitivity: receipt <= t excludes the +10 min report


def test_select_strict_without_receipt_column_is_empty_strict():
    t = pd.Timestamp("2021-01-15 00:00"); df = _aircraft_df().drop(columns=["received"])
    assert A.select_strict(df, t).empty
    assert len(A.select_strict(df, t, require_receipt=False)) == 4   # ascatw-like stream: retrospective only (6 − after-t − outside-window)


def test_select_strict_last_image_rule():
    t = pd.Timestamp("2021-01-15 00:00"); df = _aircraft_df().iloc[:2].copy()
    df["last_image_time"] = [t - pd.Timedelta(minutes=5), t + pd.Timedelta(minutes=1)]
    strict = A.select_strict(df, t, last_image=True)
    assert len(strict) == 1 and strict.last_image_time.iloc[0] < t
    assert len(A.select_strict(df, t)) == 2   # the switch does not de-duplicate (the audit does)


def test_aircraft_audit_funnel_counts():
    df = _aircraft_df(); pc, fields = A.audit_aircraft(df, "S4_aircar")
    r = pc.iloc[0]
    assert r.n_raw == 6 and r.n_future_after_t == 1 and r.n_in_window_6h == 4 and r.n_strict_receipt_le_t30 == 2
    assert r.n_receipt_missing == 1 and r.n_duplicated_dropped == 1 and r.n_effective == 1 and r.n_valid_T == 1 and r.n_valid_humidity == 0
    assert r.n_cruise_ge3000m == 1 and r.frac_rsrd_restricted == 1.0 and r.latency_min_p50 == pytest.approx(40.0)  # recv - obs = 40 min
    assert r.area_1000km > 0 and r.new_area_1000km_vs_H6 >= 0


def test_coverage_masks_and_new_coverage():
    lat = np.array([0.0, 0.0]); lon = np.array([10.0, 170.0])
    cov = A.coverage_masks(lat, lon)
    # two caps of radius R cover 2·2π(1−cos(R/6371))/4π of the sphere (minus overlap): ~0.025 % at 100 km, ~1.2 % at 1000 km
    assert 0 < cov[100.0]["fraction_area"] < 0.001 < cov[1000.0]["fraction_area"] < 0.02
    assert cov[1000.0]["fraction_area"] == pytest.approx(0.0123, rel=0.1)
    assert cov[300.0]["fraction_cells"] == pytest.approx(cov[300.0]["mask"].mean())
    same = A.coverage_masks(lat, lon)
    assert A.new_coverage(cov, same)[300.0]["fraction_area"] == 0.0        # identical positions -> nothing new
    far = A.coverage_masks(np.array([-80.0]), np.array([-150.0]))
    nc = A.new_coverage(cov, far)
    assert nc[100.0]["fraction_of_source_area"] == pytest.approx(1.0)       # nothing of the source within 100 km of the far point
    assert A.coverage_masks(np.array([]), np.array([]))[300.0]["fraction_area"] == 0.0


def test_cycle_of_file_and_stream_key():
    assert A.cycle_of_file("gdas.20210115.t06z.aircft.bufr_d.nr") == pd.Timestamp("2021-01-15 06:00")
    assert C.stream_key("S6_satwnd", "2021-01-15T18") == f"{C.NNJA_PREFIX}/amv/satwnd/2021/01/bufr/gdas.20210115.t18z.satwnd.tm00.bufr_d"
    assert C.stream_key("S4_aircft", "2018-03-15T00").endswith("/2018/03/gdas.20180315.t00z.aircft.bufr_d.nr")
    assert C.cycle_of_key("a/b/gdas.20200101.t12z.x.nr") == "20200101t12"


def test_download_budget_is_enforced(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "budget_ledger_path", lambda: tmp_path / "download_ledger.json")
    monkeypatch.setattr(C, "budget_ledger", lambda: {"budget_bytes": 1000, "files": [{"bytes": 900, "seconds": 1, "key": "k", "stream": "s", "path": "p", "sha256": "x", "recorded": "t"}]})
    monkeypatch.setattr(C, "budget_used", lambda: 900)
    monkeypatch.setattr(C, "DOWNLOAD_BUDGET_BYTES", 1000)
    monkeypatch.setattr(C, "RAW", tmp_path / "raw")

    class _Resp:
        headers = {"Content-Length": "500"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return b""
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _Resp())
    with pytest.raises(RuntimeError, match="budget exceeded"):
        C.download("S4_aircft", "2021-01-15T00")
    assert not (tmp_path / "raw").exists()      # nothing written before the check


def test_ledger_records_bytes_and_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "budget_ledger_path", lambda: tmp_path / "led.json")
    f = tmp_path / "f.bin"; f.write_bytes(b"abc")
    C.record_download("S5_ascatw", "k", f, 1.5)
    led = C.budget_ledger()
    assert led["total_bytes"] == 3 and led["files"][0]["sha256"].startswith("ba7816bf") and led["total_seconds"] == 1.5
    C.record_download("S5_ascatw", "k", f, 1.0)       # same key -> replaced, not double counted
    assert C.budget_used() == 3


def test_parse_intervals_tsig():
    obs = dt.datetime(2021, 1, 14, 23, 10, 0)
    els = [(4001, 2021), (8021, 28), (4004, 22), (4005, 50), (4006, 20), (8021, 29), (4004, 23), (4005, 0), (4006, 20),
           (11001, 281), (11002, 29.4), (8021, 28), (4004, 23), (4005, 0), (4006, 20), (8021, 29), (4004, 23), (4005, 10), (4006, 20),
           (8021, None), (4004, None), (4005, None), (4006, None)]
    iv = S.parse_intervals(els, obs)
    assert iv[0]["start"] == dt.datetime(2021, 1, 14, 22, 50, 20) and iv[0]["end"] == dt.datetime(2021, 1, 14, 23, 0, 20)
    assert iv[1]["end"] == dt.datetime(2021, 1, 14, 23, 10, 20)       # end-of-scan AFTER the nominal wind time -> must be checked against t
    assert len(iv) == 2 and S.parse_intervals([(11001, 1)], obs) == []


def test_point_tokens_layout_and_normalisation():
    F, L = I.point_tokens([0.0, 45.0], [10.0, -170.0], [275.7, 900.0], [1.0, 2.0], [np.nan, 280.0], [5.0, -3.0], [1.0, 2.0], elev=[0.0, 500.0])
    assert F.shape == (2, 15) and L.shape == (2, 3)
    assert list(F[0, 12:15]) == [0, 0, 1] and list(F[1, 12:15]) == [1, 0, 0]
    assert F[0, 10] == 0.0 and F[1, 10] == 1.0 and F[0, 11] == 1.0          # valid_T / valid_uv masks
    um, us = I.state_scales()["u_component_of_wind@500hPa"]
    assert F[0, 7] == pytest.approx((5.0 - um) / us)
    assert F[0, 1] == pytest.approx(np.cos(np.deg2rad(10.0))) and F[0, 2] == pytest.approx(np.sin(np.deg2rad(10.0)))
    assert F[0, 3] == pytest.approx(0.0) and F[1, 3] == pytest.approx(np.sin(np.deg2rad(45.0)))
    assert I.std_atm_pressure_hpa(0.0) == pytest.approx(1013.25) and 220 < I.std_atm_pressure_hpa(11000.0) < 230


def test_retrieval_profile_counts_and_truncation():
    rng = np.random.default_rng(0)
    L = np.stack((rng.uniform(-70, 70, 500), rng.uniform(-180, 180, 500), np.zeros(500)), -1).astype(np.float32)
    r = I.retrieval_profile(L)
    assert r["n_tokens"] == 500 and 0 < r["frac_queries_with_any"] <= 1 and 0 <= r["truncation_rate_cap12"] <= 1 and r["neighbours_p95"] >= r["neighbours_within_1000km_p50"]


def test_extrapolate_effective_phase_weighting():
    pc = pd.DataFrame({"source": "x", "hour": [0, 6], "n_effective": [100, 300]})
    med, mean, p95 = extrapolate_effective(pc, "n_effective")
    # phases 12/18 not sampled -> mean of sampled phases (200); total per cycle = 100+300+200+200 = 800 -> x 7304/4 … computed per phase
    assert med == pytest.approx((100 + 300 + 200 + 200) * C.CYCLES_5Y / 4) and mean == med and p95 == med
    assert extrapolate_effective(pd.DataFrame(columns=["hour", "n_effective"]), "n_effective") == (0.0, 0.0, 0.0)


def test_budget_stream_summary_matches_inventory():
    inv = json.loads((C.INV / "nnja_inventory_2018_2022.json").read_text()) if (C.INV / "nnja_inventory_2018_2022.json").exists() else None
    if inv is None:
        pytest.skip("inventory not built on this machine")
    for s in ("S6_satwnd", "S5_ascatw", "S4_aircft", "S3q_adpupa"):
        y = inv["streams"][s]["years"]
        assert sum(d["cycles_present"] for d in y.values()) + sum(d["n_missing_cycles"] for d in y.values()) == sum(d["expected_cycles"] for d in y.values())
    assert inv["streams"]["S6_merged"]["years"]["2021"]["n_cycle_files"] == 0   # archive ends 2019: counted as missing, not zero bytes
    assert inv["streams"]["S6_satwnd"]["years"]["2021"]["bytes"] > 3e11
