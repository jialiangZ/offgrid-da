"""obs_selection_h6 B2 (plan e2ef36b §B2.1–B2.4) — regression tests: frozen validation dates, independent B2 ledger with round-1 reuse,
aircraft QC (height rule, ranges, dedup, cross-stream), thinning, S1/S2 classification and alias matching.  No network, no GPU."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from offgrid_da.obs_selection import b2 as B
from offgrid_da.obs_selection import b2_aircraft as A
from offgrid_da.obs_selection import b2_surface as S
from offgrid_da.obs_selection import b2_checks as K
from offgrid_da.obs_selection import decode as D


def test_validation_dates_rule():
    v = B.validation_dates(2020)
    assert len(v) == 36 and v.hour.value_counts().to_dict() == {0: 9, 6: 9, 12: 9, 18: 9}
    assert v.season.value_counts().to_dict() == {"DJF": 9, "MAM": 9, "JJA": 9, "SON": 9}
    r = v.loc[(v.month_idx == 0) & (v.day_idx == 0)].iloc[0]
    assert r.date == "2020-01-05" and r.hour == 0
    r = v.loc[(v.month_idx == 1) & (v.day_idx == 2)].iloc[0]
    assert r.date == "2020-02-25" and r.hour == 18           # (1 + 2) mod 4 = 3 → 18Z
    assert set(v.loc[v.month_idx == 11, "date"]) == {"2020-12-05", "2020-12-15", "2020-12-25"}
    assert v.loc[v.date == "2020-04-15", "hour"].iloc[0] == 0  # round-1 15th-00Z date inside the table
    assert (v.cycle.dt.hour == v.hour).all()


def test_b2_ledger_independent_and_cumulative(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "B2_DIR", tmp_path)
    monkeypatch.setattr(B, "round1_ledger", lambda: {"total_bytes": 2042 * 2 ** 20, "files": [{"bytes": 1}] * 3})
    led = B.b2_ledger()
    assert led["budget_bytes"] == 4 * 2 ** 30 and led["round1_used_bytes"] == 2042 * 2 ** 20 and led["round1_n_objects"] == 3 and led["files"] == []
    f = tmp_path / "a.bin"; f.write_bytes(b"12345")
    B.record("S4_aircar", "k", f, 1.0); B.record("S4_aircar", "k2", f, 1.0, reused=True, version="round1-object")
    led = B.b2_ledger()
    assert B.b2_used_bytes() == 5 and len(led["files"]) == 2 and led["cumulative_with_round1_bytes"] == 5 + 2042 * 2 ** 20
    assert B.SEASON[12] == "DJF" and B.SEASON[10] == "SON"


def test_b2_download_budget_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "B2_DIR", tmp_path); monkeypatch.setattr(B, "B2_RAW", tmp_path / "raw"); monkeypatch.setattr(B, "B2_BUDGET_BYTES", 100)
    # reuse: hard link to a round-1 file records 0 bytes
    r1 = tmp_path / "r1.bin"; r1.write_bytes(b"abcdef")
    p = B.download("S4_aircft", "2020-01-05T00", round1_fallback=r1)
    assert p.exists() and p.stat().st_size == 6 and B.b2_used_bytes() == 0
    # budget: HEAD says 200 bytes > remaining budget → refused before writing
    import urllib.request
    class _R:
        headers = {"Content-Length": "200", "Last-Modified": "x"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _R())
    with pytest.raises(RuntimeError, match="B2 budget exceeded"):
        B.download("S4_aircft", "2020-02-15T12")
    assert not (tmp_path / "raw" / "S4_aircft" / "gdas.20200215.t12z.aircft.bufr_d.nr").exists()


def _ac_df():
    t = pd.Timestamp("2021-01-15 00:00")
    base = dict(file="gdas.20210115.t00z.aircft.bufr_d.nr", received=t + pd.Timedelta(minutes=5), lat=40.0, lon=-100.0, wdir=270.0, wspd=20.0, platform_id="X1", corn=0.0, bbb=None, rsrd=128.0)
    rows = [
        dict(obs_time=t - pd.Timedelta(minutes=30), prlc_pa=25000.0, flvl_m=10000.0, ialt_m=9000.0, t_k=220.0, **base),          # direct pressure wins (but see duplicate below)
        dict(obs_time=t - pd.Timedelta(minutes=31), flvlst_m=10363.0, ialt_m=9000.0, t_k=220.0, **base),                         # FLVLST (pressure altitude) → std atm
        dict(obs_time=t - pd.Timedelta(minutes=32), psal_m=5000.0, hmsl_m=5000.0, t_k=220.0, **base),                             # PSAL before HMSL
        dict(obs_time=t - pd.Timedelta(minutes=33), ialt_m=3000.0, t_k=220.0, **base),                                            # IALT fallback
        dict(obs_time=t - pd.Timedelta(minutes=34), hmsl_m=8000.0, heit_m=8000.0, t_k=220.0, **base),                             # only undocumented heights → dropped
        dict(obs_time=t - pd.Timedelta(minutes=35), ialt_m=2000.0, t_k=400.0, **base),                                            # T out of range → dropped
        dict(obs_time=t - pd.Timedelta(minutes=36), ialt_m=2000.0, **{**base, "wspd": 200.0}),                                     # wspd out of range → dropped
        dict(obs_time=t + pd.Timedelta(minutes=10), ialt_m=2000.0, t_k=220.0, **base),                                            # after t → dropped
        dict(obs_time=t - pd.Timedelta(minutes=30), ialt_m=10000.0, t_k=220.0, **{**base, "received": t + pd.Timedelta(minutes=2)}),    # same platform/minute/pos as row 0 but earlier receipt → kept, row 0 dropped
    ]
    return pd.DataFrame(rows)


def test_aircraft_qc_height_rule_ranges_dedup():
    t = pd.Timestamp("2021-01-15 00:00"); df = _ac_df(); q, st = A.qc(df, t)
    assert st["n_after_dedup_and_height"] == 4
    kept = q.sort_values("obs_time")
    assert list(kept.p_source) == ["ialt_std_atm", "psal_std_atm", "flvlst_std_atm", "ialt_std_atm"]   # the earliest-receipt duplicate (IALT) replaced the PRLC row
    assert st["n_dropped_unknown_ref_height_hmsl_heit"] == 1 and st["n_strict_before_dedup"] == 6   # 9 rows − 2 range-filtered (T 400 K, wspd 200) − 1 after t
    # std-atm values: FLVLST 10363 m → 250 hPa; PSAL 5000 m → ~540 hPa; IALT 3000 m → ~701 hPa
    p = kept.set_index("p_source").p_hpa
    ialts = p["ialt_std_atm"] if hasattr(p["ialt_std_atm"], "__len__") else [p["ialt_std_atm"]]
    assert p["flvlst_std_atm"] == pytest.approx(250.0, abs=1.0) and 500 < p["psal_std_atm"] < 560 and any(690 < x < 710 for x in ialts) and any(255 < x < 275 for x in ialts)   # 10 km → ≈264 hPa
    # direct pressure preferred when present on the kept row
    df2 = _ac_df().iloc[[0]]; q2, _ = A.qc(df2, t); assert q2.p_source.iloc[0] == "prlc_direct" and q2.p_hpa.iloc[0] == 250.0
    # u/v convention
    assert q.u.iloc[0] == pytest.approx(-20.0 * np.sin(np.deg2rad(270.0))) and q.v.iloc[0] == pytest.approx(-20.0 * np.cos(np.deg2rad(270.0)))


def test_cross_stream_duplicates_and_sensitivity():
    t = pd.Timestamp("2021-01-15 00:00")
    base = dict(obs_time=t - pd.Timedelta(minutes=30), received=t, lat=40.0, lon=-100.0, wdir=270.0, wspd=20.0, t_k=220.0, platform_id="A", corn=0.0, bbb=None, rsrd=128.0, ialt_m=10000.0)
    ac = pd.DataFrame([dict(**base), dict(**{**base, "lat": 41.0, "platform_id": "B"})])
    af = pd.DataFrame([dict(**{**base, "obs_time": t - pd.Timedelta(minutes=30) - pd.Timedelta(seconds=30)}),     # same report (30 s, ≤1 km, same p, consistent)
                       dict(**{**base, "p_hpa": 500.0, "platform_id": "A"}),                                 # same track, different height → never merged
                       dict(**{**base, "lat": 41.0, "wdir": 200.0, "p_hpa": 280.0, "platform_id": "B"})])  # wind inconsistent → not a duplicate
    ac["p_hpa"] = [280.0, 280.0]; af["p_hpa"] = [280.0, 500.0, 280.0]
    for d in (ac, af):
        d["cruise"] = True; d["u"], d["v"] = -20.0 * np.sin(np.deg2rad(d.wdir)), -20.0 * np.cos(np.deg2rad(d.wdir))
    pr, x = A.cross_stream_duplicates(ac, af)
    assert x["n_pairs"] == 1 and list(pr.iloc[0]) == [0, 0]
    _, x2 = A.cross_stream_duplicates(ac, af, {k: v * 0.1 for k, v in A.CROSS_STREAM_THRESH.items()}); assert x2["n_pairs"] == 0   # 30 s > 6 s
    m = A.merge_streams(ac, af, pr); assert len(m) == 4 and (m.stream == "aircft").sum() == 2 and "aircar" in set(m.stream)


def test_thinning_modes_keep_one_per_bucket():
    t = pd.Timestamp("2021-01-15 00:00"); n = 2000; rng = np.random.default_rng(0)
    m = pd.DataFrame({"lat": rng.uniform(39, 41, n), "lon": rng.uniform(-101, -99, n), "p_hpa": rng.uniform(150, 1000, n), "platform_id": rng.integers(0, 20, n).astype(str),
                      "obs_time": t - pd.Timedelta(minutes=1) * rng.integers(0, 60, n), "received": t, "u": 1.0, "v": 1.0})
    full = A.thin(m, "full"); tr = A.thin(m, "track_10min"); cell = A.thin(m, "cell_1deg")
    assert len(full) == n and len(tr) < n and len(cell) < n and len(cell) < len(tr)
    assert tr.groupby(["platform_id", tr.obs_time.dt.floor("10min"), (tr.p_hpa // 50).astype(int).rename("pb")]).size().max() == 1
    k = cell.assign(ilat=np.floor(cell.lat + 90), ilon=np.floor(cell.lon % 360))
    assert k.groupby([k.obs_time.dt.floor("10min"), (cell.p_hpa // 50).astype(int).rename("pb"), "ilat", "ilon"]).size().max() == 1


def test_classify_s1_and_alias_match():
    df = pd.DataFrame({"buhd": ["KSAB31", "SXUS22", "SSVX08", "SMVX01", "SXUS23", "IOBX02"], "bpid": [np.nan, np.nan, 44078.0, np.nan, np.nan, np.nan],
                       "shpc": [np.nan, np.nan, np.nan, "DSQL7", "MASKSTID", "7101553"], "rpid": ["r1", "MKGM4", "DBJM", "H3DP", "r5", "r6"]})
    c = S.classify_s1(df)
    assert list(c.s1_class) == ["ndbc_fixed_buoy", "us_marine_fixed_station", "drifting_buoy", "ship", "masked_ship_or_platform", "drifting_buoy"] and c.platform_id.iloc[0] == "r1" and c.platform_id.iloc[4] == "MASKSTID"
    t = pd.Timestamp("2021-01-15 00:00")
    synop = pd.DataFrame({"lat": [45.0, 45.01, 45.5], "lon": [10.0, 10.0, 10.0], "obs_time": [t - pd.Timedelta(minutes=30)] * 3, "t_k": [280.0, 280.05, 290.0], "wmob": [1, 1, 1], "wmos": [1, 2, 3]})
    metar = pd.DataFrame({"stationName": ["AAAA", "BBBB"], "latitude": [45.0, 45.01], "longitude": [10.0, 10.0], "timeObs": [t - pd.Timedelta(minutes=30)] * 2, "temperature": [280.0, 281.0], "role": ["context", "heldout"]})
    out = S.alias_match(synop, metar)
    assert out.is_alias.tolist() == [True, False, False] and out.h6_role.iloc[0] == "context"    # station 2: T differs by 0.95 K → not an alias
    synop2 = synop.copy(); synop2.loc[1, "t_k"] = 281.0
    out2 = S.alias_match(synop2, metar); assert out2.is_alias.tolist() == [True, True, False] and out2.h6_role.iloc[1] == "heldout"


def test_surface_decoder_field_map_turbulence_not_wind():
    assert D.SURFACE_FIELDS[11031] == "turb_deg" and "u_ms" not in D.AIRCRAFT_FIELDS.values() and "v_ms" not in D.AIRCRAFT_FIELDS.values()
    assert D.AIRCRAFT_FIELDS[11031] == "turb_deg" and D.AIRCRAFT_FIELDS[7010] == "flvlst_m" and D.AIRCRAFT_FIELDS[7007] == "heit_m"


def test_grid250_covered_flag_and_parse_intervals():
    assert S.S1_CLASSES[0] == "ndbc_fixed_buoy"
    assert K.satwnd_thinning.__doc__ and K.ascat_receipt_evidence.__doc__
    els = [(4001, 2021), (8021, 28), (4004, 22), (4005, 50), (4006, 20), (8021, 29), (4004, 23), (4005, 0), (4006, 20)]
    iv = K.__dict__["parse_intervals"] if "parse_intervals" in K.__dict__ else None
    from offgrid_da.obs_selection.satwnd import parse_intervals
    assert parse_intervals(els, dt.datetime(2021, 1, 14, 23, 10)) == [{"start": dt.datetime(2021, 1, 14, 22, 50, 20), "end": dt.datetime(2021, 1, 14, 23, 0, 20)}]
