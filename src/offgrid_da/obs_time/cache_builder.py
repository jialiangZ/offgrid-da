"""Versioned METAR token cache for the M1 / L6 / H6 arms (new cache; the production caches are never touched).

Per analysis time t (every 6 h, 2018-01-01T00 .. 2022-12-31T18; 2023 sealed) one file
``outputs/obs_time_pilot/metar_cache/<signature>/<YYYYMMDDTHH>.pt`` with

  L6        tokens of the latest qualifying report per (station, variable) within 6 h (context stations, alias-excluded)
            -- same arrays as the production tokens (values, values_normalized, variables, locations, time_offsets,
            sources, quality, error*, station ids, mask)
  m1_index  int64 index into L6: tokens whose latest report is within 1 h  (M1 == L6[m1_index], bitwise)
  H6        history_values [N, 6] / history_mask / history_age_hours aligned with the L6 tokens: per hourly bin
            k = 1..6 (bin k = (t-kh, t-(k-1)h]) the latest qualifying report (real age in hours, mask = present)
  funnel    QC counts; raw_sha256 of the 8 source partitions; valid_time; window/latency/exclusion provenance

Visibility rule (identical for every arm): timeObs in (t-W, t], timeReceived <= t + 30 min; per (station, variable,
bin) the latest timeObs wins, ties by earliest receipt (first transmission; later corrections never substituted).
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
import torch

from .common import OUT, ROOT, LATENCY_MIN, atomic_json, timestamp, git_head
from . import metar_timeline as mt
from .aliases import load_exclusion
from .sample_builder import pack_context, history_tensors

CACHE_ROOT = OUT / "metar_cache"
WINDOW_H = 6


def signature(window_h: int = WINDOW_H) -> str:
    excl, _ = load_exclusion()
    srcs = [Path(__file__), Path(mt.__file__), ROOT / "src/offgrid_da/data/metar_multivar.py", ROOT / "src/offgrid_da/data/qc.py",
            ROOT / "src/offgrid_da/data/stations.py", ROOT / "src/offgrid_da/data/metar.py"]
    h = hashlib.sha256(json.dumps({"window_h": window_h, "latency_min": LATENCY_MIN, "exclude": sorted(excl), "m1_window_h": 1,
                                   "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in srcs}}, sort_keys=True).encode()).hexdigest()
    return h


def all_cycles():
    return list(pd.date_range("2018-01-01T00:00", "2022-12-31T18:00", freq="6h"))


def build_cycle(valid, window_h: int = WINDOW_H, exclude: set | None = None, reader: mt.MetarHistory | None = None, scales=None):
    valid = pd.Timestamp(valid)
    exclude = load_exclusion()[0] if exclude is None else set(exclude)
    reader = reader or mt.MetarHistory(allow_download=False)
    if scales is None:
        from .sample_builder import _scales
        scales = _scales()
    raw = reader.read(valid, window_h)
    if raw is None:
        return None, {"valid": valid.isoformat(), "status": "missing partitions", "missing": [s.isoformat() for s in mt.missing_partitions(mt.history_stamps(valid, window_h))]}
    per_bin, funnel = mt.hourly_latest(raw, valid, window_h, LATENCY_MIN)
    # alias handling: drop context-role aliases from model input (held-out twins untouched)
    n_before = int((per_bin.role == "context").sum())
    per_bin = per_bin.loc[~((per_bin.role == "context") & per_bin.stationName.isin(exclude))].reset_index(drop=True)
    funnel["context_records_before_alias_exclusion"] = n_before
    funnel["alias_excluded_records"] = n_before - int((per_bin.role == "context").sum())
    l6 = mt.latest_within(per_bin, window_h); l6 = l6.loc[l6.role == "context"].reset_index(drop=True)
    l6 = l6.sort_values(["variable", "stationName"], kind="stable").reset_index(drop=True)   # frozen production ordering
    # source gaps (e.g. 2018-02-20T17Z .. 2018-02-21T00Z are empty partitions in WB2) yield an EMPTY sample, exactly like the
    # production cache (0 context tokens -> model input empty -> identity); it is stored, not skipped, so every cycle exists.
    if l6.empty:
        l6 = l6.astype({"variable": "int64", "value": "float64", "quality": "int64", "bin": "int64", "age_min": "float64", "latency_min": "float64", "latitude": "float64", "longitude": "float64", "elevation": "float64"})
    tokens = pack_context(l6, valid, scales)
    m1_index = np.flatnonzero(l6.bin.to_numpy() == 1)
    hist = history_tensors(l6, per_bin.loc[per_bin.role == "context"], window_h, scales)
    # invariants
    assert hist["history_mask"][:, 0].sum() == len(m1_index)
    latest_slot = l6.bin.to_numpy() - 1
    assert np.allclose(hist["history_values"][np.arange(len(l6)), latest_slot].numpy(), tokens["obs_values_normalized"].numpy(), rtol=1e-5, atol=1e-5)  # float32 vs float64 normalisation rounding
    assert np.all(hist["history_mask"][np.arange(len(l6)), latest_slot].numpy())
    ages = hist["history_age_hours"].numpy(); assert np.all((ages[hist["history_mask"].numpy()] >= 0) & (ages[hist["history_mask"].numpy()] <= window_h))  # timeObs == t allowed (half-open)
    off = tokens["obs_time_offsets"].numpy(); assert np.all((off > -window_h * 60) & (off <= 0))
    sample = {"valid_time": valid, "L6": tokens, "m1_index": torch.from_numpy(m1_index.astype(np.int64)), "H6": hist, "funnel": funnel,
              "raw_sha256": [hashlib.sha256(mt.partition_path(s).read_bytes()).hexdigest() for s in mt.history_stamps(valid, window_h)],
              "raw_keys": [mt.partition_key(s) for s in mt.history_stamps(valid, window_h)], "window_h": window_h, "latency_min": LATENCY_MIN,
              "alias_excluded": sorted(exclude)}
    return sample, {"valid": valid.isoformat(), "n_L6": int(len(l6)), "n_M1": int(len(m1_index)), "stations_L6": int(l6.stationName.nunique()),
                    "alias_excluded_records": funnel["alias_excluded_records"], "history_fill": float(hist["history_mask"].float().mean()),
                    "funnel": {k: v for k, v in funnel.items() if not isinstance(v, dict)}}


def _worker_args(args):
    return _worker(*args)


def _worker(day_stamp: str, sig: str, window_h: int):
    import torch
    reader = mt.MetarHistory(allow_download=False)
    rows = []
    for valid in pd.date_range(pd.Timestamp(day_stamp), periods=4, freq="6h"):
        if valid > pd.Timestamp("2022-12-31T18:00"):
            continue
        path = CACHE_ROOT / sig / (valid.strftime("%Y%m%dT%H") + ".pt")
        if path.exists():
            rows.append({"valid": valid.isoformat(), "status": "cached"}); continue
        try:
            sample, row = build_cycle(valid, window_h, reader=reader)
        except Exception as e:  # noqa: BLE001
            rows.append({"valid": valid.isoformat(), "status": f"error {type(e).__name__}: {e}"}); continue
        if sample is None:
            rows.append(row); continue
        sample["token_signature"] = sig
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=path.name, dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            torch.save(sample, f)
        os.replace(name, path)
        rows.append({**row, "status": "built", "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return rows


def run(window_h: int = WINDOW_H, workers: int = 24, years=(2018, 2019, 2020, 2021, 2022), allow_missing: bool = False) -> dict:
    sig = signature(window_h)
    (CACHE_ROOT / sig).mkdir(parents=True, exist_ok=True)
    days = sorted({pd.Timestamp(c).normalize() for c in all_cycles() if pd.Timestamp(c).year in years})
    missing = mt.missing_partitions([s for c in all_cycles() if pd.Timestamp(c).year in years for s in mt.history_stamps(c, window_h)])
    if missing and not allow_missing:
        print(f"{len(missing)} partitions still missing (first {missing[0]}); wait for the fetch or pass allow_missing", flush=True)
    t0 = time.time(); rows = []
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    tasks = [(d.isoformat(), sig, window_h) for d in days]
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker_args, tasks, chunksize=4)):
            rows.extend(r)
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(days)} days {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["valid"])
    built = [r for r in rows if r["status"] == "built"]; cached = [r for r in rows if r["status"] == "cached"]
    problems = [r for r in rows if r["status"] not in ("built", "cached")]
    man = {"generated": timestamp(), "git_head": git_head(), "signature": sig, "window_h": window_h, "latency_min": LATENCY_MIN, "years": list(years),
           "cycles": len(rows), "built": len(built), "cached": len(cached), "problems": problems, "elapsed_seconds": time.time() - t0,
           "bytes": sum(r.get("bytes", 0) for r in built), "alias_excluded": load_exclusion()[1]["exclude_from_input"],
           "sealed": "2023 not built", "visibility": "timeObs in (t-W, t], timeReceived <= t+30min; latest per (station, variable, bin); first transmission wins"}
    atomic_json(CACHE_ROOT / sig / "manifest.json", {**man, "cycles_detail": rows})
    print(json.dumps({k: v for k, v in man.items() if k != "problems"}, indent=1), "problems:", len(problems), problems[:3], flush=True)
    return man


if __name__ == "__main__":
    run(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 24, years=tuple(int(y) for y in sys.argv[2].split(",")) if len(sys.argv) > 2 else (2018, 2019, 2020, 2021, 2022),
        allow_missing="--allow-missing" in sys.argv)
