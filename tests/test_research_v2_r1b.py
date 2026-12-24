"""Research V2 · R1b · B1 — the signed read gate, the three-source token construction, the held-out isolation and the observation
statistics accumulator (plan §2).

Positives run on SYNTHETIC roots whose every path is injected explicitly (never the real roots); the real calendar / D5 statistics are
used only as read-only metadata and the real numeric artefacts are never opened anywhere in this file (opener spy on the real root).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import loader as RL  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v1.features import thin_aircraft_legacy  # noqa: E402

T = pd.Timestamp
EPOCH_NAIVE = pd.Timestamp("2018-01-01T00:00:00"); EPOCH_UTC = pd.Timestamp("2018-01-01T00:00:00Z")
SIG = {"metar_view": "a" * 64, "aircraft_view": "b" * 64, "drifter_view": "b" * 64, "static_sha256": "c" * 64}
V1 = {"20180105T00Z": T("2018-01-05 00:00"), "20210105T00Z": T("2021-01-05 00:00"), "20180812T12Z": T("2018-08-12 12:00"), "20210725T00Z": T("2021-07-25 00:00")}
REAL_CAL = C.active_calendar()


def _sid(v): return C.sample_id(v)
def _stamp(v): return v.strftime("%Y%m%dT%H")
def _sha(p: Path): return hashlib.sha256(p.read_bytes()).hexdigest()


def _cycle(v: T, role: str) -> dict:
    f = lambda t: t.strftime("%Y%m%d%H")  # noqa: E731
    return {"sample_id": _sid(v), "valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "year": v.year, "month": v.month, "day": v.day, "hour": v.hour, "role": role,
            "aifs_frames": [f(v - pd.Timedelta(hours=12)), f(v - pd.Timedelta(hours=6))], "receipt_deadline_utc": (v + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _write_bg(p: Path, seed=0):
    rng = np.random.default_rng(seed); p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, surface=rng.standard_normal((4, 1, 121, 240)).astype(np.float32), level=rng.standard_normal((6, 13, 121, 240)).astype(np.float32),
                        latitude=np.linspace(90, -90, 121), longitude=np.arange(240) * 1.5, pressure_hpa=np.array(C.PRESSURES))
    return _sha(p)


def _write_era5(p: Path, times, seed=1):
    import xarray as xr
    rng = np.random.default_rng(seed); lat = np.linspace(90, -90, 121); lon = np.arange(240) * 1.5; lev = np.array(C.PRESSURES); t = pd.DatetimeIndex(times)
    data = {"time": t, "latitude": lat, "longitude": lon, "level": lev}
    for v in C.ERA5_SURFACE:
        data[v] = (("time", "latitude", "longitude"), rng.standard_normal((len(t), 121, 240)).astype(np.float32))
    for v in C.ERA5_LEVEL:
        data[v] = (("time", "level", "latitude", "longitude"), rng.standard_normal((len(t), 13, 121, 240)).astype(np.float32))
    p.parent.mkdir(parents=True, exist_ok=True); xr.Dataset(data).to_netcdf(p); return _sha(p)


def _metar_view(p: Path, valid: T, stations=("AAAA", "BBBB", "CCCC", "DDDD"), seed=3):
    """Context station AAAA (alias-excluded: role 0, alias 1), context BBBB / CCCC (role 0), held-out DDDD (role 1); bins 1..6."""
    rng = np.random.default_rng(seed); t0 = (valid - EPOCH_NAIVE).total_seconds(); rows = []
    for si, st in enumerate(stations):
        role = 1 if st == "DDDD" else 0; alias = 1 if st == "AAAA" else 0
        for var in range(5):
            for b in range(1, 7):
                if (si + var + b) % 3 == 0 and b > 2:
                    continue                                                                  # some missing slots
                obs = t0 - (b - 0.5) * 3600; recv = obs + 600 + (si * 60)
                rows.append({"station_idx": si, "variable": var, "bin": b, "value": 280.0 + var * 1.5 - b * 0.1 + rng.normal(0, 0.05), "lat": 10.0 + si, "lon": 20.0 + si, "elev": 100.0 * si,
                             "obs_s": int(obs), "recv_s": int(recv), "age_min": (b - 0.5) * 60, "latency_min": 10 + si, "quality": 2, "role": role, "alias_excluded": alias})
    df = pd.DataFrame(rows).sort_values(["station_idx", "variable", "bin"], kind="stable").reset_index(drop=True)
    funnel = {"valid": valid.isoformat(), "status": "ok", "records_context_input": int(((df.role == 0) & (df.alias_excluded == 0)).sum()), "records_heldout": int((df.role == 1).sum())}
    arr = {"schema_version": np.array("dataset_v1.metar_cycle/1"), "valid_time": np.array(valid.isoformat()), "station_id": np.array(list(stations), dtype=object),
           "station_idx": df.station_idx.to_numpy(np.int32), "variable": df.variable.to_numpy(np.int8), "bin": df.bin.to_numpy(np.int8), "value": df.value.to_numpy(np.float64),
           "lat": df.lat.to_numpy(np.float32), "lon": df.lon.to_numpy(np.float32), "elev": df.elev.to_numpy(np.float32), "obs_s": df.obs_s.to_numpy(np.int64), "recv_s": df.recv_s.to_numpy(np.int64),
           "age_min": df.age_min.to_numpy(np.float32), "latency_min": df.latency_min.to_numpy(np.float32), "quality": df.quality.to_numpy(np.int8), "role": df.role.to_numpy(np.int8),
           "alias_excluded": df.alias_excluded.to_numpy(np.int8), "funnel": np.array(json.dumps(funnel)), "window_h": np.array(6), "latency_cutoff_min": np.array(30)}
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **arr); return _sha(p)


def _acars_view(p: Path, valid: T, n=200, seed=4):
    rng = np.random.default_rng(seed); t0 = (valid.tz_localize("UTC") - EPOCH_UTC).total_seconds()
    plat = rng.integers(0, 5, n); obs = t0 - rng.integers(60, 6 * 3600 - 60, n); recv = obs + rng.integers(60, 1200, n); p_hpa = rng.choice([200.0, 250.0, 850.0, 1013.0], n)
    psrc = rng.integers(0, 4, n); var_ok = rng.choice([1, 3, 7], n)
    arr = {"schema_version": np.array("dataset_v1.cycle_view/2"), "signature": np.array(SIG["aircraft_view"]), "valid_time": np.array(valid.tz_localize("UTC").isoformat()), "source": np.array("aircraft"),
           "file_idx": rng.integers(0, 2, n).astype(np.int8), "msg": np.arange(n, dtype=np.int32), "subset": np.zeros(n, np.int32), "platform_idx": plat.astype(np.int32),
           "platform_key": np.array([f"P{i}" for i in range(5)], dtype=object), "platform_id": np.array([f"P{i}" for i in range(5)], dtype=object), "platform_masked": np.array([False] * 5),
           "lat": rng.uniform(-80, 80, n), "lon": rng.uniform(0, 359, n), "elev_m": np.zeros(n, np.float32), "obs_s": obs.astype(np.int64), "recv_s": recv.astype(np.int64),
           "qc_flags": np.zeros(n, np.int32), "var_ok": var_ok.astype(np.int8), "T_k": rng.uniform(220, 300, n).astype(np.float32), "u_ms": rng.uniform(-40, 40, n).astype(np.float32), "v_ms": rng.uniform(-40, 40, n).astype(np.float32),
           "wdir_deg": np.zeros(n, np.float32), "wspd_ms": np.zeros(n, np.float32), "rsrd": np.zeros(n, np.int32), "bbb_present": np.zeros(n, bool), "corn": np.full(n, -1, np.int32),
           "window_h": np.array(6), "lower_bound": np.array("open"), "latency_min": np.array(30), "p_hpa": p_hpa.astype(np.float32), "p_source_code": psrc.astype(np.int8),
           "p_source_codes": np.array(["prlc_direct", "flvl_std_atm", "flvlst_std_atm", "psal_std_atm", "ialt_std_atm", "none"], dtype=object), "prlc_pa": np.zeros(n, np.float32),
           "ialt_m": np.full(n, 10000.0, np.float32), "pof": np.full(n, -127, np.int8), "dpof": np.full(n, -127, np.int8), "qmat": np.full(n, -1, np.int8), "qmwn": np.full(n, -1, np.int8),
           "funnel": np.array(json.dumps({"status": "ok", "n_tokens": int(n), "n_raw_rows": int(n)}))}
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **arr); return _sha(p)


def _gap_view(p: Path, valid: T, source: str, status: str):
    arr = {"schema_version": np.array("dataset_v1.cycle_view/2"), "signature": np.array(SIG[f"{source}_view"]), "valid_time": np.array(valid.tz_localize("UTC").isoformat()), "source": np.array(source),
           "status": np.array(status), "funnel": np.array(json.dumps({"status": status, "n_tokens": 0, "n_raw_rows": 0})), "window_h": np.array(6)}
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **arr); return _sha(p)


def _drifter_view(p: Path, valid: T, n=50, seed=5):
    rng = np.random.default_rng(seed); t0 = (valid.tz_localize("UTC") - EPOCH_UTC).total_seconds(); obs = t0 - rng.integers(60, 6 * 3600 - 60, n); recv = obs + 300
    arr = {"schema_version": np.array("dataset_v1.cycle_view/2"), "signature": np.array(SIG["drifter_view"]), "valid_time": np.array(valid.tz_localize("UTC").isoformat()), "source": np.array("drifter"),
           "file_idx": np.zeros(n, np.int8), "msg": np.arange(n, dtype=np.int32), "subset": np.zeros(n, np.int32), "platform_idx": np.arange(n, dtype=np.int32),
           "platform_key": np.array([f"B{i}" for i in range(n)], dtype=object), "platform_id": np.array([f"B{i}" for i in range(n)], dtype=object), "platform_masked": np.array([i % 7 == 0 for i in range(n)]),
           "lat": rng.uniform(-70, 70, n), "lon": rng.uniform(0, 359, n), "elev_m": np.zeros(n, np.float32), "obs_s": obs.astype(np.int64), "recv_s": recv.astype(np.int64),
           "qc_flags": np.zeros(n, np.int32), "var_ok": rng.choice([1, 5, 7], n).astype(np.int8), "T_k": rng.uniform(280, 305, n).astype(np.float32), "u_ms": np.zeros(n, np.float32), "v_ms": np.zeros(n, np.float32),
           "wdir_deg": np.zeros(n, np.float32), "wspd_ms": np.zeros(n, np.float32), "rsrd": np.zeros(n, np.int32), "bbb_present": np.zeros(n, bool), "corn": np.full(n, -1, np.int32),
           "window_h": np.array(6), "lower_bound": np.array("open"), "latency_min": np.array(30), "pmsl_pa": rng.uniform(98000, 103000, n).astype(np.float32), "pres_pa": rng.uniform(98000, 103000, n).astype(np.float32),
           "sst_k": rng.uniform(280, 305, n).astype(np.float32), "tiwm": np.full(n, -1, np.int16), "hsaws_m": np.zeros(n, np.float32), "s1_class_code": np.zeros(n, np.int8), "s1_class_codes": np.array(["drifting_buoy"], dtype=object),
           "qmat": np.full(n, -1, np.int8), "qmwn": np.full(n, -1, np.int8), "qmpr": np.full(n, -1, np.int8), "funnel": np.array(json.dumps({"status": "ok", "n_tokens": int(n)}))}
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **arr); return _sha(p)


@pytest.fixture
def v1_root(tmp_path):
    """Synthetic V1.0.1-style root: two real cycles (2018-01-05T00 da_train, 2021-01-05T00 validation) + one gap cycle per split
    (2018-08-12T12 archive_missing, 2021-07-25T00 partial_archive), with backgrounds, ERA5 shards, three views and manifests."""
    root = tmp_path / "v1"; bg_root = tmp_path / "aifs_background"; era_dir = tmp_path / "era5"; sig = SIG
    # the synthetic calendar also lists an NC-year and a sealed-year cycle (no files: both must be refused before any path / IO)
    cycles = [_cycle(T("2008-01-05 00:00"), "nc_train"), _cycle(V1["20180105T00Z"], "da_train"), _cycle(V1["20180812T12Z"], "da_train"), _cycle(V1["20210105T00Z"], "validation"), _cycle(V1["20210725T00Z"], "validation"), _cycle(T("2022-01-05 00:00"), "historical")]
    cal = RB.make_active_calendar(cycles, "parent")
    bg = {"checkpoint_sha256": X.R.FROZEN["aifs_checkpoint_sha256"], "downscale": "synthetic", "samples": [], "complete": True}
    for sid, v in V1.items():
        f = bg_root / f"background_{sid.replace('Z', '')}.npz"; s = _write_bg(f, seed=int(sid[6:8])); bg["samples"].append({"valid_utc": v.strftime("%Y-%m-%dT%H:%M:%SZ"), "init_utc": (v - pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "file": f.name, "sha256": s, "device": "aifs", "precision": "float32"})
    (bg_root / "manifest.json").write_text(json.dumps(bg))
    by_shard = {}
    for v in V1.values():
        by_shard.setdefault(f"era5_240_{v.year}_{v.hour}h.nc", []).append(v)
    era = {name: _write_era5(era_dir / name, times, seed=times[0].year - 2000) for name, times in by_shard.items()}
    metar = []; funnel = {"aircraft": [], "drifter": []}
    for sid, v in V1.items():
        year = "train" if v.year < 2021 else "val"
        s = _metar_view(root / "cycles/metar" / str(v.year) / f"{_stamp(v)}.npz", v)
        metar.append({"valid": v.isoformat(), "status": "ok", "sha256": s, "n_records": 100, "n_context_input": 60, "n_heldout": 20, "n_tokens_context_latest": 12})
        if sid == "20180812T12Z":
            s = _gap_view(root / "cycles/aircraft/2018" / f"{_stamp(v)}.npz", v, "aircraft", "archive_missing"); funnel["aircraft"].append({"valid": v.tz_localize("UTC").isoformat(), "status": "archive_missing", "sha256": s, "n_tokens": 0, "n_raw_rows": 0, "n_platforms": 0, "bytes": 0})
        elif sid == "20210725T00Z":
            s = _gap_view(root / "cycles/aircraft/2021" / f"{_stamp(v)}.npz", v, "aircraft", "partial_archive"); funnel["aircraft"].append({"valid": v.tz_localize("UTC").isoformat(), "status": "partial_archive", "sha256": s, "n_tokens": 0, "n_raw_rows": 0, "n_platforms": 0, "bytes": 0})
        else:
            s = _acars_view(root / "cycles/aircraft" / str(v.year) / f"{_stamp(v)}.npz", v); funnel["aircraft"].append({"valid": v.tz_localize("UTC").isoformat(), "status": "ok", "sha256": s, "n_tokens": 200, "n_raw_rows": 200, "n_platforms": 5, "bytes": 0})
        s = _drifter_view(root / "cycles/drifter" / str(v.year) / f"{_stamp(v)}.npz", v); funnel["drifter"].append({"valid": v.tz_localize("UTC").isoformat(), "status": "ok", "sha256": s, "n_tokens": 50, "n_raw_rows": 50, "n_platforms": 50, "bytes": 0})
    (root / "cycles/metar/manifest.json").write_text(json.dumps({"signature": sig["metar_view"], "schema": "dataset_v1.metar_cycle/1", "window_h": 6, "latency_min": 30, "cycles_detail": metar,
                                                                 "stations": {"n": 4, "n_context": 3, "n_heldout": 1}, "alias_excluded_from_input": ["AAAA"]}))
    params = {"window_h": 6, "latency_min": 30, "lower_bound": "open", "upper_bound": "closed"}
    for src in ("aircraft", "drifter"):
        pd.DataFrame(funnel[src]).to_csv(root / f"cycles/{src}/funnel.csv", index=False)
        (root / f"cycles/{src}/manifest.json").write_text(json.dumps({"signature": sig[f"{src}_view"], "schema": "dataset_v1.cycle_view/2", "params": params}))
    freeze_doc = {"status": "FROZEN", "version": "v1.0.1", "signatures": sig, "splits": {"train": {"cycles": 2}, "val": {"cycles": 2}}, "alias_excluded_from_input": ["AAAA"]}
    views = XB.ViewManifest(v1_root=root, freeze=tmp_path / "freeze.json", freeze_doc=freeze_doc, expected_n=4)
    v1m = RB.V1Manifest(path=bg_root / "manifest.json")
    shas = RB.Era5ShardShas(research_ledger=tmp_path / "ledger/era5.json", d5_sha_path=tmp_path / "nonexistent.json")
    kw = dict(calendar=cal, era5_dir=era_dir, v1_manifest=v1m, era5_shas=shas, views=views, authorised_roots=[root.resolve(), bg_root.resolve(), era_dir.resolve()])
    yield {"root": root, "kw": kw, "cal": cal, "era": era, "freeze_doc": freeze_doc, "views": views, "tmp": tmp_path}


def _binding(purpose, fx): return XB.R1bBinding(purpose, **fx["kw"])


# ---------------------------------------------------------------------------------------------- positives
def test_fit_item_through_the_signed_gate(v1_root):
    fx = v1_root; b = _binding("r1b_fit", fx); ds = D.FitPairs(binding=b, ids=["20180105T00Z"])
    it = ds[0]
    assert it["role"] == "da_train" and it["eval_only"] is False and it["purpose"] == "r1b_fit" and it["background"].shape == (82, 121, 240) and it["target"].shape == (82, 121, 240)
    assert ds.numeric_reads == 5 and len(b.opener_calls) == 5                                   # background + 3 views + ERA5
    assert all(it["source_status"][s] == "ok" for s in OB.SOURCES)
    assert it["observations"]["metar"]["n"] > 0 and it["observations"]["aircraft"]["n"] > 0 and it["observations"]["drifter"]["n"] > 0
    # the ERA5 shard sha was recorded once (permitted non-sealed shard) and the ledger now carries it
    led = json.loads((fx["tmp"] / "ledger/era5.json").read_text()); assert any("2018_0h" in k for k in led)


def test_eval_item_is_eval_only_and_gap_cycles_keep_their_status(v1_root):
    fx = v1_root; b = _binding("r1b_eval_context", fx); ds = D.EvalPairs(binding=b, ids=["20210105T00Z", "20210725T00Z"])
    a, g = ds[0], ds[1]
    assert a["eval_only"] is True and a["role"] == "validation" and "heldout" not in a
    assert g["source_status"]["aircraft"] == "partial_archive" and g["observations"]["aircraft"]["n"] == 0 and g["observations"]["metar"]["n"] > 0 and g["observations"]["drifter"]["n"] > 0
    bt = _binding("r1b_fit", fx); gt = D.FitPairs(binding=bt, ids=["20180812T12Z"])[0]
    assert gt["source_status"]["aircraft"] == "archive_missing" and gt["observations"]["aircraft"]["n"] == 0


def test_metar_tokens_slots_alias_and_heldout(v1_root):
    fx = v1_root; b = _binding("r1b_fit", fx); ds = D.StatsPairs(binding=b, ids=["20180105T00Z"]); m = ds[0]["observations"]["metar"]
    stations = ["AAAA", "BBBB", "CCCC", "DDDD"]
    assert set(np.unique(m["station_idx"]).tolist()) == {1, 2}                                       # alias-excluded AAAA and held-out DDDD never enter
    assert m["slot_mask"].shape == (m["n"], 6) and m["slot_values"].shape == (m["n"], 6)
    assert np.all((m["latest_slot"] >= 0) & (m["latest_slot"] < 6)) and np.all(m["slot_mask"][np.arange(m["n"]), m["latest_slot"]])
    assert np.allclose(m["value"], m["slot_values"][np.arange(m["n"]), m["latest_slot"]])
    assert np.all((m["age_h"] > 0) & (m["age_h"] <= 6)) and np.all(m["latency_min"] >= 0)
    # every valid slot of a token carries the same position / elevation
    for k in ("lat", "lon", "elev_m"):
        v = m[k]; assert v.shape == (m["n"],)
    assert m["funnel_summary"]["records_heldout"] > 0 and m["funnel_summary"]["records_context_input"] > 0
    h = D.HeldoutMetar(_binding("r1b_eval_heldout", fx), ids=["20210105T00Z"])[0]["heldout"]
    assert set(np.unique(h["station_idx"]).tolist()) == {3} and h["n"] > 0 and np.all(h["age_h"] < 1)       # bin 1 only: t−1h < obs ≤ t


def test_acars_thinning_is_the_v1_rule_and_drifter_has_no_wind(v1_root):
    fx = v1_root; b = _binding("r1b_fit", fx); ds = D.StatsPairs(binding=b, ids=["20180105T00Z"]); o = ds[0]["observations"]
    z = np.load(XB.view_path(fx["root"], "aircraft", V1["20180105T00Z"]), allow_pickle=True); z = {k: z[k] for k in z.files}
    keep = thin_aircraft_legacy(z)
    assert o["aircraft"]["n"] == len(keep) and o["aircraft"]["n_view_records"] == 200 and o["aircraft"]["n_thinned"] == 200 - len(keep)
    assert o["aircraft"]["masks"]["T"].sum() > 0 and set(o["aircraft"]["masks"]) == {"T", "U", "V"}
    assert "p_gt_1000" in o["aircraft"] and o["aircraft"]["p_gt_1000"].sum() > 0
    assert set(o["drifter"]["masks"]) == {"T2M", "MSLP"} and "u_ms" not in o["drifter"]["values"] and o["drifter"]["wind_masked_by_decision"] is True
    # per platform ≤ 24 per cycle (the cap) after thinning
    cnt = pd.Series(o["aircraft"]["platform_idx"]).value_counts(); assert cnt.max() <= 24


def test_stats_accumulator_means_and_td_rule(v1_root):
    fx = v1_root; b = _binding("r1b_fit", fx); ds = D.StatsPairs(binding=b, ids=["20180105T00Z"]); it = ds[0]
    xc = np.full((82, 121, 240), 280.0, np.float64); xc[C.CHANNELS_SHORT.index("msl")] = 100000.0; xc[C.CHANNELS_SHORT.index("10u")] = 0.0; xc[C.CHANNELS_SHORT.index("10v")] = 0.0
    for ch in C.CHANNELS_SHORT[4:]:
        xc[C.CHANNELS_SHORT.index(ch)] = 250.0
    acc = {}
    for src in OB.SOURCES:
        D._accumulate_source(acc, src, it["observations"][src], xc)
    keys = {k: {"y": a["y"].out(), "d": a["d"].out(), "n_valid": a["n_valid"]} for k, a in acc.items()}
    assert set(keys) >= {"metar/T2M", "metar/U10", "metar/Td", "metar/MSLP", "aircraft/T", "aircraft/U", "aircraft/V", "drifter/T2M", "drifter/MSLP"}
    assert keys["metar/T2M"]["d"]["n"] == keys["metar/T2M"]["y"]["n"] > 0                                   # supported: d over every valid y
    assert abs(keys["metar/T2M"]["d"]["mean"] - (keys["metar/T2M"]["y"]["mean"] - 280.0)) < 1e-9             # H(xc) = 280 everywhere → d = y − 280
    assert keys["metar/Td"]["d"]["n"] == 0 and keys["metar/Td"]["y"]["n"] > 0                               # Td: no operator → no innovation
    assert abs(keys["drifter/MSLP"]["d"]["mean"] - (keys["drifter/MSLP"]["y"]["mean"] - 100000.0)) < 1e-6
    assert OB.SUPPORTED[("metar", "Td")] is False and OB.SUPPORTED[("aircraft", "T")] is True


# ---------------------------------------------------------------------------------------------- negatives (synthetic root; every refusal precedes the opener)
class _Spy:
    def __init__(self): self.calls = []
    def __call__(self, path, **kw): self.calls.append(str(path)); raise AssertionError(f"OPENER REACHED: {path}")


@pytest.fixture
def spy(monkeypatch):
    import xarray as xr
    g = _Spy(); monkeypatch.setattr(np, "load", g); monkeypatch.setattr(xr, "open_dataset", g)
    real_rb = Path.read_bytes; monkeypatch.setattr(Path, "read_bytes", lambda self: g(self) if self.suffix in XB.NUMERIC_SUFFIXES else real_rb(self))
    return g


def _refused(fn, exc, spy, n0):
    with pytest.raises(exc):
        fn()
    assert len(spy.calls) == n0


def test_purposes_and_kinds(v1_root, spy):
    fx = v1_root; n0 = len(spy.calls)
    for p in XB.REFUSED_OLD_PURPOSES:
        _refused(lambda p=p: XB.R1bBinding(p, **fx["kw"]), XB.PurposeError, spy, n0)
    _refused(lambda: XB.R1bBinding("research_da", **fx["kw"]), XB.PurposeError, spy, n0)
    _refused(lambda: XB.R1bBinding("nc_fit", **fx["kw"]), XB.PurposeError, spy, n0)
    fit = _binding("r1b_fit", fx); val = _binding("r1b_eval_context", fx); held = _binding("r1b_eval_heldout", fx); meta = _binding("r1b_metadata", fx)
    for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view", "frame", "constants", "aifs_checkpoint", "derived", "metar_heldout"):
        _refused(lambda kind=kind: meta.bind("20180105T00Z", kind), XB.RoleError, spy, n0)
    for kind in ("background", "era5", "aircraft_view", "drifter_view"):
        _refused(lambda kind=kind: held.bind("20210105T00Z", kind), XB.RoleError, spy, n0)
    for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint", "nnja_raw", "canonical"):
        _refused(lambda kind=kind: fit.bind("20180105T00Z", kind), XB.RoleError, spy, n0)


def test_sealed_nc_and_cross_role_years(v1_root, spy):
    fx = v1_root; n0 = len(spy.calls)
    fit = _binding("r1b_fit", fx); val = _binding("r1b_eval_context", fx); held = _binding("r1b_eval_heldout", fx)
    for sid in ("20220101T00Z", "20221231T18Z", "20230101T00Z", "20240101T00Z", "20300715T12Z"):
        for b in (fit, val, held):
            for kind in ("background", "era5", "metar_view"):
                _refused(lambda b=b, sid=sid, kind=kind: b.bind(sid, kind), XB.SealedYearError, spy, n0)
    for b in (fit, val, held):
        _refused(lambda b=b: b.bind("20080105T00Z", "background"), XB.RoleError, spy, n0)     # NC year in the calendar: role / year refusal under every R1b purpose
        _refused(lambda b=b: b.bind("20080105T00Z", "metar_view"), XB.RoleError, spy, n0)
    _refused(lambda: fit.bind("20171231T18Z", "background"), XB.PathError, spy, n0)           # NC year not in the synthetic calendar: still refused before IO
    _refused(lambda: fit.bind("20210105T00Z", "background"), XB.RoleError, spy, n0)                  # 2021 under fit
    _refused(lambda: val.bind("20180105T00Z", "background"), XB.RoleError, spy, n0)                 # 2018 under eval
    _refused(lambda: fit.bind("19990105T00Z", "background"), XB.PathError, spy, n0)                 # not in the calendar
    _refused(lambda: fit.bind("20180105T03Z", "background"), XB.PathError, spy, n0)                 # wrong phase
    _refused(lambda: fit.bind("../20180105T00Z", "background"), XB.PathError, spy, n0)


def test_loader_constructors_and_batch_guards(v1_root, spy):
    fx = v1_root; n0 = len(spy.calls); fit = _binding("r1b_fit", fx); val = _binding("r1b_eval_context", fx); held = _binding("r1b_eval_heldout", fx)
    _refused(lambda: D.FitPairs(binding=val), PermissionError, spy, n0)
    _refused(lambda: D.EvalPairs(binding=fit), PermissionError, spy, n0)
    _refused(lambda: D.HeldoutMetar(fit), PermissionError, spy, n0)
    _refused(lambda: D.HeldoutMetar(val), PermissionError, spy, n0)
    _refused(lambda: D.R1bPairs(held, ["20210105T00Z"], "validation", True), PermissionError, spy, n0)
    _refused(lambda: D.FitPairs(binding=fit, ids=["20210105T00Z"])[0], XB.RoleError, spy, n0)
    _refused(lambda: D.FitPairs(binding=fit, ids=["20220105T00Z"])[0], XB.SealedYearError, spy, n0)
    _refused(lambda: D.FitPairs(binding=fit, ids=["20080105T00Z"])[0], XB.RoleError, spy, n0)
    _refused(lambda: D.EvalPairs(binding=val, ids=["20180105T00Z"])[0], XB.RoleError, spy, n0)
    _refused(lambda: D.FitPairs(binding=fit), PermissionError, spy, n0)                             # full split: 4,384 expected, synthetic has 2
    _refused(lambda: XB.assert_train_batch([{"sample_id": "20210105T00Z", "role": "da_train"}], fit), XB.EvalOnlyError, spy, n0)
    _refused(lambda: XB.assert_train_batch([{"sample_id": "20180105T00Z", "role": "da_train", "eval_only": True}], fit), XB.EvalOnlyError, spy, n0)
    _refused(lambda: XB.assert_train_batch([{"sample_id": "20180105T00Z", "role": "da_train", "heldout": {}}], fit), XB.EvalOnlyError, spy, n0)
    _refused(lambda: XB.assert_train_batch([{"sample_id": "20180105T00Z", "role": "da_train"}], val), XB.EvalOnlyError, spy, n0)
    _refused(lambda: XB.assert_eval_batch([{"sample_id": "20210105T00Z", "role": "validation", "eval_only": True, "heldout": {}}], val), XB.EvalOnlyError, spy, n0)
    _refused(lambda: D.collate_r1b([{"sample_id": "20210105T00Z", "role": "validation", "purpose": "r1b_eval_heldout", "eval_only": True, "heldout": {"n": 1}}]), XB.EvalOnlyError, spy, n0)
    _refused(lambda: D.collate_r1b([{"sample_id": "x"}]), KeyError, spy, n0)


def test_forged_bound_stale_manifest_and_tampered_content(v1_root):
    fx = v1_root; fit = _binding("r1b_fit", fx)
    good = fit.bind("20180105T00Z", "background")                                                 # resolution + pre-check only
    with pytest.raises(XB.RoleError): fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, "r1b_eval_context", good.path, good.sha256))
    with pytest.raises(XB.RoleError): _binding("r1b_eval_context", fx)._precheck(good)
    with pytest.raises(XB.RoleError): fit._precheck(XB.Bound(good.sample_id, good.valid, "validation", good.kind, good.purpose, good.path, good.sha256))
    with pytest.raises(XB.PathError): fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, good.purpose, good.path.with_name("background_20180106T00.npz"), good.sha256))
    with pytest.raises(XB.PathError): fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, good.purpose, Path("/etc/passwd"), good.sha256))
    with pytest.raises(XB.StaleCacheError): fit._precheck(XB.Bound(good.sample_id, good.valid, good.role, good.kind, good.purpose, good.path, None))
    with pytest.raises(XB.SealedYearError): fit._precheck(XB.Bound("20220105T00Z", good.valid, good.role, good.kind, good.purpose, good.path, good.sha256))
    b = fit.bind("20180105T00Z", "metar_view"); e = fx["views"].files["metar"]["20180105T00Z"]; real = e["sha256"]
    e["sha256"] = "1" * 64
    try:
        with pytest.raises(XB.StaleCacheError): fit.read_bytes_checked(b)
    finally:
        e["sha256"] = real
    e["sha256"] = "0" * 64
    try:
        with pytest.raises(XB.ContentError): fit.open_numeric("20180105T00Z", "metar_view")     # content sha ≠ published → refused after the open
    finally:
        e["sha256"] = real
    # an embedded valid time that disagrees with the calendar is a content error
    p = XB.view_path(fx["root"], "drifter", V1["20180105T00Z"]); z = dict(np.load(p, allow_pickle=True)); z["valid_time"] = np.array(V1["20180105T00Z"].tz_localize("UTC").isoformat().replace("T00", "T06"))
    np.savez_compressed(p, **z); fx["views"].files["drifter"]["20180105T00Z"]["sha256"] = _sha(p)
    with pytest.raises(XB.ContentError): fit.open_numeric("20180105T00Z", "drifter_view")


def test_symlink_and_root_escape(v1_root, tmp_path):
    fx = v1_root; fit = _binding("r1b_fit", fx)
    p = XB.view_path(fx["root"], "drifter", V1["20180105T00Z"]); real_target = tmp_path / "elsewhere.npz"; p.rename(real_target); p.symlink_to(real_target)
    fx["views"].files["drifter"]["20180105T00Z"]["sha256"] = _sha(real_target)
    with pytest.raises(XB.PathError): fit.bind("20180105T00Z", "drifter_view")                   # published artefacts must be regular files
    real_target.rename(p)
    kw2 = {**fx["kw"], "authorised_roots": [(tmp_path / "other").resolve()]}
    b2 = XB.R1bBinding("r1b_fit", **kw2)
    with pytest.raises(XB.PathError): b2.bind("20180105T00Z", "background")                        # outside the authorised roots


def test_metadata_purpose(v1_root):
    fx = v1_root; meta = _binding("r1b_metadata", fx)
    rows = meta.calendar_rows(role="da_train"); assert len(rows) == 2 and all(r["role"] == "da_train" for r in rows)
    assert len(meta.calendar_rows(role="nc_train")) == 1 and len(meta.calendar_rows(year=2022)) == 1
    with pytest.raises(XB.RoleError): _binding("r1b_fit", fx).calendar_rows()
    with pytest.raises(XB.RoleError): meta.published_metadata(XB.view_path(fx["root"], "metar", V1["20180105T00Z"]))
    with pytest.raises(XB.RoleError): meta.authorize("20180105T00Z", "background")


# ---------------------------------------------------------------------------------------------- real root: sealed refusals through the loader, opener spy only
def test_real_root_loader_sealed_and_scope_refusals_before_io(spy, tmp_path):
    n0 = len(spy.calls)
    # no run id in tests: inject a throw-away ledger so that nothing can be written to a read-only root; nothing is opened anyway
    shas = RB.Era5ShardShas(research_ledger=tmp_path / "ledger/era5.json", d5_sha_path=tmp_path / "none.json")
    fit = XB.R1bBinding("r1b_fit", calendar=REAL_CAL, era5_shas=shas); val = XB.R1bBinding("r1b_eval_context", calendar=REAL_CAL, era5_shas=shas)
    assert fit.purpose == "r1b_fit" and fit.kinds == frozenset(("background", "era5", "metar_view", "aircraft_view", "drifter_view"))
    for sid in ("20220101T00Z", "20221231T18Z", "20230101T00Z", "20240101T00Z"):
        _refused(lambda sid=sid: fit.bind(sid, "metar_view"), XB.SealedYearError, spy, n0)
        _refused(lambda sid=sid: val.bind(sid, "era5"), XB.SealedYearError, spy, n0)
    for sid in ("20080101T00Z", "20171231T18Z"):
        _refused(lambda sid=sid: fit.bind(sid, "background"), XB.RoleError, spy, n0)
    _refused(lambda: fit.bind("20210105T00Z", "background"), XB.RoleError, spy, n0)
    _refused(lambda: val.bind("20180105T00Z", "background"), XB.RoleError, spy, n0)
    for p in XB.REFUSED_OLD_PURPOSES:
        _refused(lambda p=p: XB.R1bBinding(p, calendar=REAL_CAL), XB.PurposeError, spy, n0)
    assert len(spy.calls) == n0


def test_real_root_full_split_counts_and_join_signatures():
    """Metadata only: the full split constructors resolve the real calendar; the id SHAs equal the pre-registered join."""
    fit_ids = sorted(c["sample_id"] for c in REAL_CAL["cycles"] if c["role"] == "da_train"); val_ids = sorted(c["sample_id"] for c in REAL_CAL["cycles"] if c["role"] == "validation")
    assert len(fit_ids) == 4384 and len(val_ids) == 1460 and X.ids_sha(fit_ids) == "33eac405f50d14a82acdd3fe12ce7019f39343e5e7d69ceb505af3665fae89c3" and X.ids_sha(val_ids) == "c1332b305e318d2528b76ee7bcdddc516479e1e12f5c80b1d115dbfb67cd6cc3"


def test_static_scan_and_frozen_constants():
    import re
    srcs = list((ROOT / "src/offgrid_da/research_v2/r1b").glob("*.py"))
    assert all("OffgridDataset" not in p.read_text() for p in srcs)
    for p in srcs:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if line.strip().startswith("#") or '"""' in line:
                continue
            for m in re.finditer(r"[\"'][^\"'\n]*(/2022|/2023|2022/|2023/|_2022|_2023)[^\"'\n]*[\"']", line):
                pytest.fail(f"{p.name}:{i}: path-like 2022/2023 literal {m.group(0)!r}")
    assert X.A0_BEST[42]["sha256"] == "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3" and X.A0_BEST[43]["sha256"] == "5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990"
    assert X.V1_SIGNATURES["metar_view"] == "52f9c8347528604b9394db58215ac79df23ef3edabbc9710a2d429f7160cf196" and X.PLAN["commit"] == "94ed52b67bdb85b8fefbc8419f8f0ae580491420"
    assert X.R1B["max_updates"] == 43840 and X.R1B["model"]["K"] == {"metar": 80, "aircraft": 48, "drifter": 24} and X.R1B["model"]["radius_km"] == 1000.0 and X.R1B["stats_cycles"]["n"] == 288


def test_metar_position_consistency_rule_is_metadata_only_and_recorded():
    """Records of a (station, variable) token whose position disagrees with the token's latest record are not merged (both arms), counted
    and listed; consistent cycles are untouched.  V1.0.1 scan 2026-12-25: one cycle of 5,844 (20200918T18Z, 271 records / 20 ids)."""
    import numpy as np
    valid = T("2018-01-05 00:00"); t0 = (valid - pd.Timestamp("2018-01-01T00:00:00")).total_seconds()
    rows = []
    for si, st in enumerate(("AAAA", "BBBB")):
        for b in (1, 2, 3):
            obs = t0 - (b - 0.5) * 3600
            rows.append({"station_idx": si, "variable": 0, "bin": b, "value": 280.0, "lat": 10.0 if (st == "AAAA" or b != 2) else 75.0, "lon": 20.0 if (st == "AAAA" or b != 2) else 200.0,
                         "elev": 100.0, "obs_s": int(obs), "recv_s": int(obs + 600), "age_min": (b - 0.5) * 60, "latency_min": 10.0, "quality": 2, "role": 0, "alias_excluded": 0})
    df = pd.DataFrame(rows).sort_values(["station_idx", "variable", "bin"], kind="stable").reset_index(drop=True)
    arr = {"schema_version": np.array("dataset_v1.metar_cycle/1"), "valid_time": np.array(valid.isoformat()), "station_id": np.array(["AAAA", "BBBB"], dtype=object),
           "station_idx": df.station_idx.to_numpy(np.int32), "variable": df.variable.to_numpy(np.int8), "bin": df.bin.to_numpy(np.int8), "value": df.value.to_numpy(np.float64),
           "lat": df.lat.to_numpy(np.float32), "lon": df.lon.to_numpy(np.float32), "elev": df.elev.to_numpy(np.float32), "obs_s": df.obs_s.to_numpy(np.int64), "recv_s": df.recv_s.to_numpy(np.int64),
           "age_min": df.age_min.to_numpy(np.float32), "latency_min": df.latency_min.to_numpy(np.float32), "quality": df.quality.to_numpy(np.int8), "role": df.role.to_numpy(np.int8),
           "alias_excluded": df.alias_excluded.to_numpy(np.int8), "funnel": np.array(json.dumps({"status": "ok"})), "window_h": np.array(6), "latency_cutoff_min": np.array(30)}
    toks = OB.metar_tokens(arr, valid)
    assert toks["n"] == 2 and toks["n_position_inconsistent_records_excluded"] == 1 and toks["position_inconsistent_stations"] == ["BBBB"]
    b_tok = toks["variable"] == 0; assert int(toks["slot_mask"][toks["station_idx"] == 1].sum()) == 2 and toks["slot_mask"][toks["station_idx"] == 1][:, 1].sum() == 0   # bin 2 (the displaced report) not merged
    assert int(toks["slot_mask"][toks["station_idx"] == 0].sum()) == 3 and np.allclose(toks["lat"][toks["station_idx"] == 1], 10.0)
    assert OB.POSITION_TOL_DEG == 1e-4 and OB.POSITION_TOL_M == 1.0
    arr_ok = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arr.items()}; arr_ok["lat"][:] = 10.0; arr_ok["lon"][:] = 20.0
    t2 = OB.metar_tokens(arr_ok, valid); assert t2["n_position_inconsistent_records_excluded"] == 0 and int(t2["slot_mask"].sum()) == 6
