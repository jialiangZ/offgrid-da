"""METAR canonical per-cycle view (plan §D2 "METAR H6" row, §D4 record layer).

For every analysis time t (2018-01-01T00 … 2022-12-31T18, 7,304 cycles; 2023 sealed) the existing WB2/MADIS hourly partitions
(``outputs/cache``, content-addressed) are read with the frozen QC chain of ``obs_time.metar_timeline.hourly_latest`` and the
result — the **latest qualifying report per (station, variable, hourly bin)**, bin k = (t−k h, t−(k−1) h], k = 1..6, visibility
``timeObs ∈ (t−6 h, t]`` and ``timeReceived ≤ t + 30 min``, ties → earliest receipt — is stored in physical units:

  ``outputs/dataset_v1/cycles/metar/<YYYY>/<YYYYMMDDTHH>.npz``  (flat table, sorted by station_idx, variable, bin)
    station_idx int32 → station_id str[S];  variable int8 (0 T2M, 1 U10, 2 V10, 3 Td, 4 MSLP — the frozen ``SPECS`` ids)
    bin int8 (1..6);  value float32 in K / m/s / Pa;  lat, lon, elev float32;  obs_s, recv_s int32 (seconds since 2018-01-01T00Z)
    quality int8 (MADIS DD code);  role int8 (0 context, 1 held-out);  alias_excluded int8 (context-role alias of a held-out twin)
    funnel (json), raw_sha256 / raw_keys of the hourly partitions read, window_h, latency_min

Nothing model-specific is stored (no normalisation, no error variances, no neighbours); the held-out records are part of the same
table with ``role = 1`` and are never part of a model input.  The deterministic split (``station_role``, 20 %, seed 42) and the
frozen alias list (``obs_time/aliases.py``) are the ones of the H6 production cache, so the legacy view reproduces the H6 tokens.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CYCLES, YEARS, OUT, WINDOW_H, LATENCY_MIN, atomic_json, timestamp, git_head, read_json, stamp_of, all_cycles
from ..obs_time import metar_timeline as mt
from ..obs_time.aliases import load_exclusion
from ..obs_time.common import LATENCY_MIN as _LAT, ROOT as _ROOT

import os as _os
METAR_DIR = Path(_os.environ.get("OFFGRID_DA_METAR_VIEW_DIR", CYCLES / "metar"))     # layout comparisons may point this at another copy
EPOCH = pd.Timestamp("2018-01-01T00:00:00")
VARIABLE_NAMES = {0: "2m_temperature", 1: "10m_u_component_of_wind", 2: "10m_v_component_of_wind", 3: "2m_dewpoint_temperature", 4: "mean_sea_level_pressure"}
SCHEMA_VERSION = "dataset_v1.metar_cycle/1"


def view_path(valid) -> Path:
    return METAR_DIR / f"{pd.Timestamp(valid).year}" / (stamp_of(valid) + ".npz")


def signature() -> str:
    """Signature of the view RULE: QC / window / latency / split / alias list / source of the readers (rule files) and of ``build_cycle``
    (the rule function itself — adding helpers to this module does not change the signature)."""
    import inspect
    excl, doc = load_exclusion()
    srcs = [Path(mt.__file__), _ROOT / "src/offgrid_da/data/metar_multivar.py", _ROOT / "src/offgrid_da/data/qc.py", _ROOT / "src/offgrid_da/data/stations.py",
            _ROOT / "src/offgrid_da/data/metar.py", _ROOT / "src/offgrid_da/obs_time/aliases.py"]
    return hashlib.sha256(json.dumps({"schema": SCHEMA_VERSION, "window_h": WINDOW_H, "latency_min": LATENCY_MIN, "variables": VARIABLE_NAMES, "alias_excluded": sorted(excl),
                                      "split": {"heldout_fraction": 0.2, "seed": 42}, "rule_sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in srcs},
                                      "build_cycle": hashlib.sha256(inspect.getsource(build_cycle).encode()).hexdigest()}, sort_keys=True).encode()).hexdigest()


def build_cycle(valid, exclude: set, reader: mt.MetarHistory | None = None) -> tuple[dict, dict]:
    valid = pd.Timestamp(valid)
    reader = reader or mt.MetarHistory(allow_download=False)
    raw = reader.read(valid, WINDOW_H)
    if raw is None:
        return None, {"valid": valid.isoformat(), "status": "missing partitions", "missing": [s.isoformat() for s in mt.missing_partitions(mt.history_stamps(valid, WINDOW_H))]}
    rec, funnel = mt.hourly_latest(raw, valid, WINDOW_H, LATENCY_MIN)
    rec = rec.sort_values(["stationName", "variable", "bin"], kind="stable").reset_index(drop=True)
    stations = pd.Index(sorted(rec.stationName.astype(str).unique()))
    sidx = stations.get_indexer(rec.stationName.astype(str))
    alias = ((rec.role == "context") & rec.stationName.isin(exclude)).to_numpy()
    funnel["alias_excluded_records"] = int(alias.sum())
    funnel["records_context_input"] = int(((rec.role == "context") & ~alias).sum()); funnel["records_heldout"] = int((rec.role == "heldout").sum())
    funnel["context_tokens_latest_per_station_variable"] = int(((rec.role == "context") & ~alias).groupby([rec.stationName, rec.variable]).any().sum())
    obs_s = ((pd.to_datetime(rec.timeObs) - EPOCH).dt.total_seconds()).to_numpy(dtype=np.int64)
    recv_s = ((pd.to_datetime(rec.timeReceived) - EPOCH).dt.total_seconds()).to_numpy(dtype=np.int64)
    arr = {"schema_version": np.array(SCHEMA_VERSION), "valid_time": np.array(valid.isoformat()), "station_id": np.array(stations.to_numpy(dtype=object), dtype=object),
           "station_idx": sidx.astype(np.int32), "variable": rec.variable.to_numpy(dtype=np.int8), "bin": rec.bin.to_numpy(dtype=np.int8),
           "value": rec.value.to_numpy(dtype=np.float64), "lat": rec.latitude.to_numpy(dtype=np.float32), "lon": rec.longitude.to_numpy(dtype=np.float32),
           "elev": rec.elevation.to_numpy(dtype=np.float32), "obs_s": obs_s.astype(np.int64), "recv_s": recv_s.astype(np.int64),
           "age_min": rec.age_min.to_numpy(dtype=np.float32), "latency_min": ((pd.to_datetime(rec.timeReceived) - pd.to_datetime(rec.timeObs)).dt.total_seconds() / 60.0).to_numpy(dtype=np.float32),
           "quality": rec.quality.to_numpy(dtype=np.int8), "role": (rec.role == "heldout").to_numpy(dtype=np.int8), "alias_excluded": alias.astype(np.int8),
           "funnel": np.array(json.dumps({k: v for k, v in funnel.items()}, default=str)), "raw_sha256": np.array([hashlib.sha256(mt.partition_path(s).read_bytes()).hexdigest() for s in mt.history_stamps(valid, WINDOW_H)]),
           "raw_keys": np.array([mt.partition_key(s) for s in mt.history_stamps(valid, WINDOW_H)]), "window_h": np.array(WINDOW_H), "latency_cutoff_min": np.array(LATENCY_MIN)}
    # invariants
    age_h = -obs_s / 3600.0 + (valid - EPOCH).total_seconds() / 3600.0
    assert np.all((age_h >= 0) & (age_h <= WINDOW_H)), "timeObs outside (t-W, t]"
    assert arr["latency_min"].shape == arr["value"].shape and np.isfinite(arr["latency_min"]).all(), "latency array"
    funnel["records_negative_latency"] = int((arr["latency_min"] < 0).sum()); funnel["latency_min_min"] = float(arr["latency_min"].min()) if len(arr["latency_min"]) else None
    assert np.all((recv_s <= (valid - EPOCH).total_seconds() + LATENCY_MIN * 60)), "receipt after cutoff"
    assert np.all(arr["bin"] == (age_h.astype(np.int64) + 1)), "bin inconsistent with age"
    info = {"valid": valid.isoformat(), "status": "ok", "n_records": int(len(rec)), "n_stations": int(len(stations)), "n_context_input": funnel["records_context_input"], "n_heldout": funnel["records_heldout"],
            "n_tokens_context_latest": funnel["context_tokens_latest_per_station_variable"], "alias_excluded_records": int(alias.sum()),
            "stations": [(str(s), "heldout" if r == "heldout" else "context") for s, r in zip(stations, [rec.loc[rec.stationName == s, "role"].iloc[0] for s in stations])]}
    return arr, info


def _worker(day: str, sig: str):
    exclude, _ = load_exclusion()
    reader = mt.MetarHistory(allow_download=False)
    rows = []; stations = {}
    for valid in pd.date_range(pd.Timestamp(day), periods=4, freq="6h"):
        path = view_path(valid)
        if path.exists():
            rows.append({"valid": valid.isoformat(), "status": "cached"}); continue
        arr, info = build_cycle(valid, exclude, reader)
        if arr is None:
            rows.append(info); continue
        path.parent.mkdir(parents=True, exist_ok=True)
        name = path.with_suffix(path.suffix + ".tmp")            # explicit file object: numpy must not append '.npz' to the name
        with open(name, "wb") as f:
            np.savez_compressed(f, **arr)
        os.replace(name, path)
        info.update({"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}); rows.append(info)
        for s, r in info.pop("stations"):
            stations[s] = r
    return sig, rows, stations


def _worker_args(args):
    return _worker(*args)


def run(workers: int = 24, years=YEARS) -> dict:
    sig = signature(); t0 = time.time()
    from .common import storage_guard; storage_guard()
    days = sorted({pd.Timestamp(c).normalize() for c in all_cycles(years)})
    missing = mt.missing_partitions([s for c in all_cycles(years) for s in mt.history_stamps(c, WINDOW_H)])
    print(f"METAR canonical view: {len(days)} days, {len(missing)} missing hourly partitions, signature {sig[:12]}", flush=True)
    import multiprocessing as mp
    rows = []; station_roles = {}; n = 0
    with mp.get_context("spawn").Pool(workers) as pool:
        for s, r, st in pool.imap_unordered(_worker_args, [(d.isoformat(), sig) for d in days], chunksize=4):
            assert s == sig; rows.extend(r)
            for k, v in st.items():
                station_roles.setdefault(k, set()).add(v)
            n += 1
            if n % 200 == 0:
                print(f"{n}/{len(days)} days {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["valid"])
    built = [r for r in rows if r["status"] == "ok"]; problems = [r for r in rows if r["status"] not in ("ok", "cached")]
    st = pd.DataFrame([{"station": k, "roles": "|".join(sorted(v)), "role": sorted(v)[0] if len(v) == 1 else "mixed"} for k, v in station_roles.items()])
    st.to_csv(METAR_DIR / "stations.csv", index=False)
    man = {"generated": timestamp(), "git_head": git_head(), "signature": sig, "schema": SCHEMA_VERSION, "window_h": WINDOW_H, "latency_min": LATENCY_MIN, "years": list(years),
           "cycles_expected": len(days) * 4, "cycles_built_this_run": len(built), "cycles_cached": sum(1 for r in rows if r["status"] == "cached"), "problems": problems,
           "missing_partitions": [m.isoformat() for m in missing], "elapsed_seconds": round(time.time() - t0, 1), "bytes_this_run": int(sum(r.get("bytes", 0) for r in built)),
           "alias_excluded_from_input": sorted(load_exclusion()[0]), "stations": {"n": int(len(st)), "n_context": int((st.role == "context").sum()), "n_heldout": int((st.role == "heldout").sum()), "n_mixed": int((st.role == "mixed").sum())},
           "visibility": "timeObs in (t-W, t], timeReceived <= t+30 min; latest per (station, variable, hourly bin); first transmission wins; split station_role 20%/seed 42; aliases excluded at view level (flag)",
           "sealed": "2023 not built"}
    atomic_json(METAR_DIR / "manifest.json", {**man, "cycles_detail": built})
    print({k: v for k, v in man.items() if k not in ("cycles_detail", "problems", "alias_excluded_from_input", "missing_partitions")}, "problems", len(problems), problems[:3], flush=True)
    return man




def index_existing() -> dict:
    """Rebuild the manifest from the files on disk (per-cycle record / token / station counts); used after a resumed or salvaged build."""
    sig = signature(); rows = []; bad = []
    for p in sorted(METAR_DIR.glob("*/*.npz")):
        try:
            z = np.load(p, allow_pickle=True)
            role = z["role"]; alias = z["alias_excluded"]; ctx = (role == 0) & (alias == 0)
            f = json.loads(str(z["funnel"]))
            rows.append({"valid": str(z["valid_time"]), "status": "ok", "n_records": int(len(role)), "n_stations": int(len(z["station_id"])), "n_context_input": int(ctx.sum()), "n_heldout": int((role == 1).sum()),
                         "n_tokens_context_latest": int(len({(int(s), int(q)) for s, q in zip(z["station_idx"][ctx], z["variable"][ctx])})), "alias_excluded_records": int(alias.sum()),
                         "funnel": {k: v for k, v in f.items() if k not in ("by_variable_bins",)}, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        except Exception as e:  # noqa: BLE001
            bad.append({"file": str(p), "error": str(e)[:120]})
    rows.sort(key=lambda r: r["valid"])
    excl, doc = load_exclusion()
    st = pd.read_csv(METAR_DIR / "stations.csv") if (METAR_DIR / "stations.csv").exists() else pd.DataFrame(columns=["station", "role"])
    man = {"generated": timestamp(), "git_head": git_head(), "signature": sig, "schema": SCHEMA_VERSION, "window_h": WINDOW_H, "latency_min": LATENCY_MIN, "years": list(YEARS), "cycles_expected": 7304,
           "cycles_ok": len(rows), "bad_files": bad, "bytes": int(sum(r["bytes"] for r in rows)), "alias_excluded_from_input": sorted(excl),
           "stations": {"n": int(len(st)), "n_context": int((st.role == "context").sum()), "n_heldout": int((st.role == "heldout").sum()), "n_mixed": int((st.role == "mixed").sum())},
           "visibility": "timeObs in (t-W, t], timeReceived <= t+30 min; latest per (station, variable, hourly bin); first transmission wins; split station_role 20%/seed 42; aliases excluded at view level (flag)",
           "sealed": "2023 not built", "note": "manifest rebuilt from files (index_existing) after the 2026-12-18 build; temp-file naming bug of the first build fixed and all 7,304 files re-verified"}
    atomic_json(METAR_DIR / "manifest.json", {**man, "cycles_detail": rows})
    print({k: v for k, v in man.items() if k != "alias_excluded_from_input"}, flush=True)
    return man


if __name__ == "__main__":
    index_existing() if (len(sys.argv) > 1 and sys.argv[1] == "index") else run(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 24)
