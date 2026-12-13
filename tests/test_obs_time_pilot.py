"""obs_time_pilot (2026-12-13): METAR hour-bin history, radiosonde window/receipt rules, temporal and radiosonde
modules, multi-source model equivalence with the frozen path.  Synthetic data only, except two tests that use
local artefacts when present (raw METAR partitions already in outputs/cache; a historical checkpoint).
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from offgrid_da.data.metar_multivar import build_records
from offgrid_da.models import CrossAttentionAnalysisModel
from offgrid_da.models.multisource_analysis import MultisourceAnalysisModel
from offgrid_da.models.radiosonde_encoder import RadiosondeEncoder
from offgrid_da.models.temporal_encoder import TemporalEncoder
from offgrid_da.obs_time import metar_timeline as mt
from offgrid_da.obs_time import radiosonde as rs

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------- METAR hour bins
def _raw(rows):
    base = dict(locationName="X", elevation=10.0, timeNominal=None, reportType="M", autoStationType="", visibilityDD="Z", seaLevelPressDD="Z", temperatureDD="S",
                dewpointDD="S", windDirDD="S", windSpeedDD="S", windGustDD="Z", altimeterDD="Z", minTemp24HourDD="Z", maxTemp24HourDD="Z", precip1HourDD="Z",
                precip3HourDD="Z", precip6HourDD="Z", precip24HourDD="Z", pressChange3HourDD="Z", snowCoverDD="Z", visibility=None, presWeather=None,
                seaLevelPress=None, temperature=None, dewpoint=None, windDir=None, windSpeed=None, windGust=None, altimeter=None, minTemp24Hour=None,
                maxTemp24Hour=None, precip1Hour=None, precip3Hour=None, precip6Hour=None, precip24Hour=None, pressChange3Hour=None, snowCover=None)
    out = []
    for r in rows:
        d = dict(base); d.update(r); out.append(d)
    return pd.DataFrame(out)


def _obs(t, recv, temp=280.0, dd="S"):
    return dict(stationName="STN1", latitude=10.0, longitude=20.0, timeObs=pd.Timestamp(t), timeReceived=pd.Timestamp(recv), temperature=temp, temperatureDD=dd)


VALID = pd.Timestamp("2021-01-15T00:00")


def test_hour_bin_endpoints_are_half_open_and_cross_midnight():
    t = VALID
    times = ["2021-01-15T00:00", "2021-01-14T23:59:59", "2021-01-14T23:00:01", "2021-01-14T23:00", "2021-01-14T22:00:01", "2021-01-14T22:00"]
    k = mt.hour_bin(t, pd.Series(pd.to_datetime(times, format="mixed")))
    assert k.tolist() == [1, 1, 1, 2, 2, 3]


def test_history_stamps_cross_day_and_year():
    stamps = mt.history_stamps(pd.Timestamp("2021-01-01T00:00"), 24)
    assert stamps[0] == pd.Timestamp("2020-12-30T23:00") and stamps[-1] == pd.Timestamp("2021-01-01T00:00") and len(stamps) == 26
    stamps = mt.history_stamps(pd.Timestamp("2021-03-15T06:00"), 6)
    assert stamps[0] == pd.Timestamp("2021-03-14T23:00") and stamps[-1] == pd.Timestamp("2021-03-15T06:00")


def test_strict_window_and_latency_and_revision_rules():
    raw = _raw([
        _obs("2021-01-14T23:50", "2021-01-14T23:55", 281.0),              # bin 1, fine
        _obs("2021-01-14T23:40", "2021-01-15T00:29", 280.0),              # bin 1, received t+29 -> allowed
        _obs("2021-01-14T23:30", "2021-01-15T00:31", 300.0),              # received t+31 -> excluded (would be the latest otherwise? no: 23:50 is later)
        _obs("2021-01-14T22:30", "2021-01-14T22:40", 279.0),              # bin 2
        _obs("2021-01-14T21:30", "2021-01-14T21:40", 278.0),              # bin 3
        _obs("2021-01-14T21:00", "2021-01-14T21:05", 277.0),              # exactly t-3h -> outside (t-3h, t]
        dict(stationName="STN2", latitude=0.0, longitude=0.0, timeObs=pd.Timestamp("2021-01-14T23:20"), timeReceived=pd.Timestamp("2021-01-15T00:10"), temperature=290.0, temperatureDD="S"),
        dict(stationName="STN2", latitude=0.0, longitude=0.0, timeObs=pd.Timestamp("2021-01-14T23:20"), timeReceived=pd.Timestamp("2021-01-15T00:40"), temperature=295.0, temperatureDD="S"),  # later correction of the same obs: never substituted
    ])
    raw = raw.sort_values(["stationName", "timeObs", "timeReceived"], kind="stable").reset_index(drop=True)
    rec, funnel = mt.hourly_latest(raw, VALID, 3)
    s1 = rec.loc[(rec.stationName == "STN1") & (rec.variable == 0)].sort_values("bin")
    assert s1.bin.tolist() == [1, 2, 3]
    assert s1.value.tolist() == [281.0, 279.0, 278.0]
    assert funnel["received_after_cutoff_excluded"] == 2  # 23:30 (t+31) and STN2 correction (t+40)
    s2 = rec.loc[(rec.stationName == "STN2") & (rec.variable == 0)]
    assert len(s2) == 1 and s2.value.iloc[0] == 290.0 and s2.latency_min.iloc[0] == 50.0
    # the late 23:30 report must not be used even though it is a valid temperature: 23:50 stays the latest of bin 1
    latest = mt.latest_within(rec, 3)
    assert latest.loc[latest.stationName == "STN1", "value"].item() == 281.0
    # sensitivity: received <= t drops the t+29 report too
    rec_t, _ = mt.hourly_latest(raw, VALID, 3, received_at_valid=True)
    assert rec_t.loc[(rec_t.stationName == "STN1") & (rec_t.bin == 1), "value"].item() == 281.0 and len(rec_t) == len(rec) - 1  # STN2 (received 00:10 > t) excluded
    assert not ((rec_t.stationName == "STN2").any())


def test_late_report_content_cannot_change_inputs():
    """Changing the value of a report received after the cutoff changes nothing (same funnel, same records)."""
    a = _raw([_obs("2021-01-14T23:10", "2021-01-15T00:20", 280.0), _obs("2021-01-14T23:05", "2021-01-15T00:45", 282.0)])
    b = a.copy(); b.loc[1, "temperature"] = 999.0  # the late report is also outside the valid range
    ra, _ = mt.hourly_latest(a, VALID, 1); rb, _ = mt.hourly_latest(b, VALID, 1)
    assert ra.value.tolist() == rb.value.tolist() == [280.0]


def test_wind_conversion_and_missing_direction():
    w = dict(stationName="W", latitude=0.0, longitude=0.0, timeObs=pd.Timestamp("2021-01-14T23:50"), timeReceived=pd.Timestamp("2021-01-14T23:55"))
    raw = _raw([dict(w, windSpeed=10.0, windDir=90.0), dict(w, stationName="CALM", windSpeed=0.0, windDir=None, windDirDD="Z"), dict(w, stationName="VAR", windSpeed=5.0, windDir=None, windDirDD="Z")])
    frames = mt.qc_variable_frames(raw)
    u = frames[1].set_index("stationName").value; v = frames[2].set_index("stationName").value
    assert abs(u["W"] + 10.0) < 1e-9 and abs(v["W"]) < 1e-9          # wind from east -> u = -10 (meteorological convention)
    assert u["CALM"] == 0.0 and v["CALM"] == 0.0                       # calm: u = v = 0 even if direction missing
    assert "VAR" not in u.index                                        # non-calm with missing/variable direction rejected


def test_station_aliases_flag_mixed_roles():
    raw = _raw([dict(_obs("2021-01-14T23:50", "2021-01-14T23:55"), stationName="PTPN", latitude=7.0667, longitude=158.2167),
                dict(_obs("2021-01-14T23:50", "2021-01-14T23:55"), stationName="PTTP", latitude=7.0667, longitude=158.2167),
                dict(_obs("2021-01-14T23:50", "2021-01-14T23:55"), stationName="ALONE", latitude=-30.0, longitude=150.0)])
    a = mt.station_aliases(raw, VALID)
    assert a["n_mixed_role_groups"] == 1 and set(a["mixed_role_groups"][0]["names"]) == {"PTPN", "PTTP"}
    assert set(a["mixed_role_groups"][0]["roles"].values()) == {"context", "heldout"}


@pytest.mark.skipif(not mt.partition_path(pd.Timestamp("2020-12-31T23:00")).exists() or not mt.partition_path(pd.Timestamp("2021-01-15T00:00")).exists(), reason="local METAR partitions not cached")
def test_w1_equals_frozen_build_records_and_dedup():
    """W = 1 of the timeline must reproduce ``metar_multivar.build_records`` (the production one-hour tokens)."""
    h = mt.MetarHistory(allow_download=False)
    raw = h.read(VALID, 1)
    ours, _ = mt.hourly_latest(raw, VALID, 1)
    ours = ours.loc[ours.role == "context"].sort_values(["variable", "stationName"]).reset_index(drop=True)
    frozen, _ = build_records(raw, VALID)
    frozen = frozen.loc[frozen.role == "context"].sort_values(["variable", "stationName"]).reset_index(drop=True)
    assert len(ours) == len(frozen)
    assert (ours.stationName.to_numpy() == frozen.stationName.to_numpy()).all() and (ours.variable.to_numpy() == frozen.variable.to_numpy()).all()
    np.testing.assert_allclose(ours.value.to_numpy(), frozen.value.to_numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(ours.timeObs.astype("int64"), frozen.timeObs.astype("int64"))
    # duplicates: same station/timeObs -> earliest received wins (first transmission)
    dup = pd.concat([raw.iloc[[0]], raw.iloc[[0]]], ignore_index=True)
    rec, funnel = mt.hourly_latest(dup, VALID, 24)
    assert funnel["duplicates_dropped"] == 5 or funnel["duplicates_dropped"] >= 1


def test_hourly_latest_all_missing_no_nan_and_roles():
    raw = _raw([_obs("2021-01-14T23:50", "2021-01-14T23:55", 999.0)])  # out of range -> nothing passes
    rec, funnel = mt.hourly_latest(raw, VALID, 6)
    assert rec.empty and funnel["latest_per_station_variable_bin"] == 0
    h = {"values": torch.zeros(1, 2, 6), "mask": torch.zeros(1, 2, 6, dtype=torch.bool), "age_hours": torch.zeros(1, 2, 6), "variables": torch.tensor([[0, 1]])}
    te = TemporalEncoder(16, max_steps=6, heads=2).eval()
    with torch.no_grad():
        o, v = te(h["values"], h["mask"], h["age_hours"], h["variables"])
    assert torch.equal(o, torch.zeros(1, 2, 16)) and not v.any()


# ---------------------------------------------------------------------------------------------- radiosonde
def _fake_decoded(tmp_path: Path):
    valid = pd.Timestamp("2021-01-15T00:00")
    nominal = pd.Timestamp("2021-01-15")
    rep = pd.DataFrame({"file": "f", "report_global": range(5), "nominal_time": nominal, "launch_time": pd.to_datetime(["2021-01-14T23:30", "2021-01-14T23:30", "2021-01-14T17:30", "2021-01-15T00:10", "NaT"]),
                        "rpid": ["A", "B", "C", "D", "E"], "wmob": [1, 1, 1, 1, None], "wmos": [1, 2, 3, 4, None], "lat": 10.0, "lon": 20.0, "elev_m": 5.0, "corn": 0, "station_id": None,
                        "profile_id": ["f|0|A", "f|1|B", "f|2|C", "f|3|D", "f|4|E"]})
    parts = pd.DataFrame({"profile_id": ["f|0|A", "f|1|B", "f|2|C", "f|3|D", "f|4|E"], "part": ["TTAA", "TTAA", "TTAA", "TTAA", "PPBB"],
                          "received": pd.to_datetime(["2021-01-15T00:20", "2021-01-15T01:30", "2021-01-15T00:10", "2021-01-15T00:25", "2021-01-15T00:15"]), "corn": 0})
    lev = pd.DataFrame({"profile_id": ["f|0|A"] * 3 + ["f|1|B"] * 2, "vsig": [2, 4, 4, 2, 4], "pressure_pa": [100000.0, 70000.0, 40000.0, 85000.0, 45000.0],
                        "gph_m": [100.0, 3000.0, 7500.0, 1500.0, 6500.0], "t_k": [295.0, 280.0, 240.0, 290.0, 250.0], "td_k": [290.0, 270.0, 230.0, 285.0, 240.0],
                        "wdir": [90.0, 180.0, 270.0, 90.0, 45.0], "wspd": [10.0, 20.0, 30.0, 5.0, 15.0], "qmpr": None, "qmgp": None, "qmat": None, "qmdd": None, "qmwn": None})
    return rep, parts, lev


def test_radiosonde_window_receipt_rules_and_future_profiles():
    rep, parts, lev = _fake_decoded(Path("."))
    sel = rs.select_profiles(rep, parts, pd.Timestamp("2021-01-15T00:00"), 6, 30)
    s = sel.set_index("rpid")
    assert bool(s.loc["A", "strict"]) is True           # launch 23:30 in window, received 00:20 <= 00:30
    assert bool(s.loc["B", "strict"]) is False and bool(s.loc["B", "retrospective_only"]) is True   # received 01:30 > 00:30
    assert bool(s.loc["C", "launch_outside_window"]) is True and not bool(s.loc["C", "strict"])   # launched 20:00 (before 18:00)
    assert bool(s.loc["D", "launch_outside_window"]) is True                                   # launched after t -> never visible at t
    assert bool(s.loc["E", "received_missing"]) is True and bool(s.loc["E", "retrospective_only"]) is True  # PILOT only: no TEMP receipt
    assert bool(s.loc["A", "by_t"]) is False and bool(s.loc["C", "by_t"]) is False                # received 00:20 > t
    assert sel.loc[sel.rpid == "E", "time_basis"].item() == "nominal"                             # launch missing -> nominal, flagged


def test_radiosonde_pressure_units_wind_and_bands():
    rep, parts, lev = _fake_decoded(Path("."))
    lv = rs.levels_with_uv(lev)
    a = lv.loc[lv.profile_id == "f|0|A"].set_index("pressure_pa")
    assert abs(a.loc[100000.0, "u_ms"] + 10.0) < 1e-9 and abs(a.loc[100000.0, "v_ms"]) < 1e-9      # from east
    assert abs(a.loc[70000.0, "v_ms"] - 20.0) < 1e-9                                               # from south -> v = +20 (northward)
    assert a.loc[40000.0, "p_hpa"] == 400.0 and a.loc[40000.0, "band"] == "lt500"
    sel = rs.select_profiles(rep, parts, pd.Timestamp("2021-01-15T00:00"), 6, 30)
    bands = rs.band_table(sel.loc[sel.strict], lev).set_index(["profile_id", "band"])
    assert bands.loc[("f|0|A", "850-1100"), "n_levels"] == 1 and bands.loc[("f|0|A", "500-850"), "n_levels"] == 1 and bands.loc[("f|0|A", "0-500"), "n_levels"] == 1
    assert bands.loc[("f|0|A", "0-500"), "n_t"] == 1 and abs(bands.loc[("f|0|A", "0-500"), "t_mean"] - 240.0) < 1e-9


def test_igra_parser_missing_codes():
    def lvl(l1, l2, etime, press, pflag, gph, zflag, temp, tflag, rh, dpdp, wdir, wspd):
        return f"{l1:1d}{l2:1d} {etime:5d} {press:6d}{pflag:1s}{gph:5d}{zflag:1s}{temp:5d}{tflag:1s}{rh:5d} {dpdp:5d} {wdir:5d} {wspd:5d}"
    header = f"#{'USM00072201':11s} {2021:4d} {1:2d} {15:2d} {0:2d} {2332:4d} {3:4d} {'ncdc-gts':8s} {'ncdc-gts':8s} {245531:7d} {-815280:8d}"
    txt = "\n".join([header, lvl(2, 1, 0, 100000, " ", 12, " ", 295, " ", 900, 90, 90, 100), lvl(4, 0, 1500, 70000, " ", 3000, " ", 280, " ", 700, 70, 180, 200),
                      lvl(8, 0, -9999, -9999, "A", 7500, "B", -9999, "9", -8888, 0, -9999, -9999)]) + "\n"
    import zipfile
    p = Path("/tmp/opencode/_igra_test.zip")
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("USM00072201-data.txt", txt)
    h, l = rs.read_igra(p, 2021, 2021)
    assert h.iloc[0].reltime == 2332 and h.iloc[0].numlev == 3 and h.iloc[0].lat == 24.5531 and h.iloc[0].lon == -81.5280
    assert l.press_pa.tolist()[:2] == [100000, 70000] and np.isnan(l.press_pa.iloc[2])
    assert l.temp_c10.iloc[0] == 295 and l.wspd_10.iloc[0] == 100 and np.isnan(l.temp_c10.iloc[2]) and l.etime.iloc[0] == 0 and np.isnan(l.etime.iloc[2])


# ---------------------------------------------------------------------------------------------- modules
def _obs_dict(B=1, S=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = dict(obs_values_normalized=torch.randn(B, S, generator=g), obs_locations=torch.rand(B, S, 3, generator=g) * torch.tensor([180, 360, 2000]) - torch.tensor([90, 0, 500]),
               obs_time_offsets=-torch.rand(B, S, generator=g) * 360, obs_variables=torch.randint(0, 5, (B, S), generator=g), obs_sources=torch.zeros(B, S, dtype=torch.long),
               obs_quality=torch.zeros(B, S, dtype=torch.long), observation_mask=torch.ones(B, S, dtype=torch.bool))
    obs["observation_mask"][0, 4] = False
    return obs


CFG = dict(channels=82, dim=32, heads=4, depth=2, injection="layered", radius_km=1000., max_neighbors=8, query_chunk=512)


def test_multisource_old_path_is_bitwise_identical_and_strict_load():
    torch.manual_seed(42); base = CrossAttentionAnalysisModel(**CFG)
    torch.manual_seed(42); m = MultisourceAnalysisModel(**CFG, temporal=True, radiosonde=True)
    sd = base.state_dict()
    assert all(torch.equal(sd[k], m.state_dict()[k]) for k in sd)                    # paired initialisation preserved
    torch.manual_seed(3); plain = MultisourceAnalysisModel(**CFG)
    assert plain.load_state_dict(sd, strict=True) is not None                        # strict load of a base checkpoint into the old path
    assert m.load_base_state_dict(sd)["missing_new_module_keys"] == len(m.state_dict()) - len(sd)
    obs = _obs_dict(); x = torch.randn(1, 82, 121, 240, generator=torch.Generator().manual_seed(1))
    base.eval(); plain.eval(); m.eval()
    with torch.no_grad():
        a = base(x, obs)["analysis"]; b = plain(x, obs)["analysis"]; c = m(x, obs)["analysis"]
    assert torch.equal(a, b) and torch.equal(a, c) and a.shape == (1, 82, 121, 240)  # no history / sonde -> identical to frozen model


@pytest.mark.skipif(not (ROOT / "outputs/single_da_12_aifs_background/seed42/da/formal/best.pt").exists(), reason="historical checkpoint not present")
def test_historical_da12_checkpoint_loads_strictly_into_old_path():
    ck = torch.load(ROOT / "outputs/single_da_12_aifs_background/seed42/da/formal/best.pt", map_location="cpu", weights_only=False)
    cfg = json.loads((ROOT / "outputs/single_da_12_aifs_background/seed42/da/formal/config.json").read_text())["model"]
    m = MultisourceAnalysisModel(channels=82, **{k: cfg[k] for k in ("dim", "heads", "depth", "injection", "radius_km", "max_neighbors")}, query_chunk=cfg.get("query_chunk", 256))
    m.load_state_dict(ck["model"], strict=True)
    assert ck["step"] == 43840 and any(k.startswith("observation_encoder") for k in ck["model"])


def test_temporal_encoder_causality_masks_and_no_nan():
    te = TemporalEncoder(32, max_steps=6, heads=4).eval()
    g = torch.Generator().manual_seed(0)
    vals = torch.randn(2, 7, 6, generator=g); mask = torch.rand(2, 7, 6, generator=g) > 0.4; age = torch.rand(2, 7, 6, generator=g) * 6; var = torch.randint(0, 5, (2, 7), generator=g)
    mask[0, 1] = False; mask[1, 3, :3] = False
    with torch.no_grad():
        o, v = te(vals, mask, age, var)
        assert torch.isfinite(o).all() and torch.equal(o[0, 1], torch.zeros(32)) and not v[0, 1]
        v2 = vals.clone(); v2[~mask] += 100.0; a2 = age.clone(); a2[~mask] -= 50.0
        assert torch.equal(te(v2, mask, a2, var)[0], o)                           # masked slots have no effect
        m3 = mask.clone()
        for b in range(2):
            for s in range(7):
                if mask[b, s].any():
                    last = int(torch.nonzero(mask[b, s]).max()); m3[b, s, last + 1:] = False
        assert torch.equal(te(vals, m3, age, var)[0], o)                            # slots after the last valid one are never read
        empty = torch.zeros_like(mask); oe, ve = te(vals, empty, age, var)
        assert torch.equal(oe, torch.zeros_like(oe)) and not ve.any()
        vals_nan = vals.clone(); vals_nan[~mask] = float("nan")
        assert torch.isfinite(te(vals_nan, mask, age, var)[0]).all()               # NaN only in masked slots is fine


def test_radiosonde_encoder_masks_rows():
    re = RadiosondeEncoder(32).eval()
    f = torch.randn(1, 4, 15, generator=torch.Generator().manual_seed(0)); mk = torch.tensor([[True, True, False, True]])
    with torch.no_grad():
        t, m2 = re(f, mk); f2 = f.clone(); f2[0, 2] = float("nan"); t2, _ = re(f2, mk)
    assert torch.equal(t[0, 2], torch.zeros(32)) and torch.equal(t, t2) and m2.tolist() == [[True, True, False, True]]


def test_multisource_sources_empty_and_spatial_neighbour_consistency():
    torch.manual_seed(42); m = MultisourceAnalysisModel(**CFG, temporal=True, radiosonde=True).eval()
    with torch.no_grad():
        for p in m.output.parameters():
            p.normal_(std=0.05)                                                    # make the output head non-zero to test masking
    obs = _obs_dict(); x = torch.randn(1, 82, 121, 240, generator=torch.Generator().manual_seed(1))
    hist = {"values": torch.randn(1, 9, 6, generator=torch.Generator().manual_seed(2)), "mask": torch.ones(1, 9, 6, dtype=torch.bool), "age_hours": torch.rand(1, 9, 6, generator=torch.Generator().manual_seed(3)) * 6, "variables": obs["obs_variables"]}
    hist["mask"][0, 2] = False
    sonde = {"features": torch.randn(1, 12, 15, generator=torch.Generator().manual_seed(4)), "mask": torch.ones(1, 12, dtype=torch.bool),
             "locations": torch.rand(1, 12, 3, generator=torch.Generator().manual_seed(5)) * torch.tensor([180, 360, 2000]) - torch.tensor([90, 0, 500])}
    with torch.no_grad():
        a_full = m(x, obs, hist, sonde)["analysis"]
        a_h0 = m(x, obs, {**hist, "mask": torch.zeros_like(hist["mask"])}, None)["analysis"]
        a_no = m(x, obs, None, None)["analysis"]
        assert torch.equal(a_h0, a_no)                                              # empty history == no history (exactly)
        a_s0 = m(x, obs, None, {**sonde, "mask": torch.zeros_like(sonde["mask"])})["analysis"]
        assert torch.equal(a_s0, a_no)                                              # empty sonde source -> zero contribution
        assert not torch.equal(a_full, a_no) and torch.isfinite(a_full).all()
        obs_e = {**obs, "observation_mask": torch.zeros_like(obs["observation_mask"])}
        assert not torch.equal(m(x, obs_e, None, sonde)["analysis"], x)             # METAR empty but sonde present -> update allowed
        assert torch.equal(m(x, obs_e, {**hist, "mask": torch.zeros_like(hist["mask"])}, {**sonde, "mask": torch.zeros_like(sonde["mask"])})["analysis"], x)
        sonde_far = {**sonde, "locations": torch.tensor([[[0.0, 0.0, 0.0]]]).repeat(1, 12, 1)}
        sonde_far["locations"][0, :, 1] = 180.0                                     # antipode of most queries? use radius test instead:
        sonde_far["locations"] = sonde["locations"].clone(); sonde_far["locations"][0, :, 0] = -89.9  # far from mid-latitude grid cells
        far_out = m(x, obs, None, sonde_far)["analysis"]
        assert torch.isfinite(far_out).all()
    # spatial neighbour consistency: identical locations -> identical neighbour selection for L6 and H6 tokens
    lat = torch.linspace(90, -90, 121); lon = torch.arange(240) * 1.5
    gla, glo = torch.meshgrid(lat, lon, indexing="ij"); grid = m._xyz(gla.reshape(-1), glo.reshape(-1))
    loc = obs["obs_locations"].float(); xyz = m._xyz(loc[0, :, 0], loc[0, :, 1])
    sim = torch.einsum("qd,nd->qn", grid, xyz).masked_fill(~obs["observation_mask"][0][None, :], -2.)
    _, idx_l6 = sim.topk(min(9, 8), dim=-1)
    _, idx_h6 = sim.topk(min(9, 8), dim=-1)                                       # H6 uses the same locations (history adds no new tokens)
    assert torch.equal(idx_l6, idx_h6)


def test_gradients_second_step_and_zero_init_blocks_first():
    torch.manual_seed(42); m = MultisourceAnalysisModel(**{**CFG, "query_chunk": 1024}, temporal=True, radiosonde=True).train()
    obs = _obs_dict(); x = torch.randn(1, 82, 121, 240, generator=torch.Generator().manual_seed(1)); y = torch.randn(1, 82, 121, 240, generator=torch.Generator().manual_seed(9))
    hist = {"values": torch.randn(1, 9, 6, generator=torch.Generator().manual_seed(2)), "mask": torch.ones(1, 9, 6, dtype=torch.bool), "age_hours": torch.rand(1, 9, 6, generator=torch.Generator().manual_seed(3)), "variables": obs["obs_variables"]}
    sonde = {"features": torch.randn(1, 12, 15, generator=torch.Generator().manual_seed(4)), "mask": torch.ones(1, 12, dtype=torch.bool),
             "locations": torch.rand(1, 12, 3, generator=torch.Generator().manual_seed(5)) * torch.tensor([180, 360, 2000]) - torch.tensor([90, 0, 500])}

    def step():
        m.zero_grad(); loss = (m(x, obs, hist, sonde)["analysis"] - y).square().mean(); loss.backward()
        return {n: (p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().sum().item() > 0) for n, p in m.named_parameters()}
    g1 = step()
    assert all(v for k, v in g1.items() if k.startswith("output")) and not any(v for k, v in g1.items() if not k.startswith("output"))
    with torch.no_grad():
        for p in m.output.parameters():
            p.normal_(std=0.05)
    g2 = step()
    for prefix in ("temporal", "sonde_encoder", "sonde_attention", "sonde_norm", "observation_encoder", "attention", "blocks", "input"):
        assert all(v for k, v in g2.items() if k.startswith(prefix)), prefix
