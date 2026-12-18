"""D0.1 — asset table: every input of Dataset V1 and of the historical experiments it must keep reproducible, with location, source,
format, version / hash, licence, size, coverage, live dependencies, reusability and gaps.

Historical datasets index their cycles through the ArchesWeather T2M background families (``MultivarMetarDataset →
FullStateInputDataset → LazyArchesDataset``: ``bg_t2m_train_2018_2020`` / ``bg_t2m_val_2021`` + the legacy sample cache + the
production METAR token cache).  Dataset V1 does **not** use them: it pairs every component by UTC valid time through the AIFS
manifests and the ERA5 time coordinates (``availability.csv``).  The legacy entry points stay untouched so the old experiments
remain constructible.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, STATIC, STATS, CYCLES, CANON, RAW_DIR, YEARS, SEALED_YEAR, read_json, atomic_json, timestamp, git_head, sha256_file, RAW_NNJA, nnja_name
from .raw import INVENTORY, ledger_index

HDD = Path("/home/user/hdd/jialiang/offgrid-da/data")
A = ROOT / "outputs/single_da_12_aifs_background"
H6_RUN = ROOT / "outputs/obs_time_pilot/runs/h6"


def _dir_stats(path: Path, pattern: str = "*") -> dict:
    files = [p for p in path.rglob(pattern) if p.is_file()] if path.exists() else []
    return {"files": len(files), "bytes": int(sum(p.stat().st_size for p in files)) if files else 0}


def _ledger_stats(stream: str) -> dict:
    idx = ledger_index(); e = [v for v in idx.values() if v.get("stream") == stream and v.get("status") != "failed"]
    return {"objects": len(e), "bytes": int(sum(v["bytes"] for v in e)), "reused_from_earlier_phases": int(sum(1 for v in e if v["status"] == "reused")), "downloaded": int(sum(1 for v in e if v["status"] == "downloaded"))}


def build() -> tuple[pd.DataFrame, dict]:
    inv = read_json(INVENTORY); rows = []

    def add(name, category, path, fmt, source, version, license_, size, coverage, depends_on, reusable, gap, role):
        rows.append({"asset": name, "category": category, "path": str(path), "format": fmt, "source": source, "version_or_hash": version, "license": license_, "size": size, "coverage": coverage,
                     "live_dependencies": depends_on, "reusability_for_v1": reusable, "gap_or_note": gap, "role_in_v1": role})

    # backgrounds / references
    m = read_json(A / "backgrounds/manifest.json"); st = _dir_stats(A / "backgrounds", "*.npz")
    add("aifs_background_2018_2021", "state", A / "backgrounds", "npz (surface [4,1,121,240], level [6,13,121,240], float32)", "AIFS-single-1.1 +6h via run_aifs_background.py",
        f"manifest sha {sha256_file(A / 'backgrounds/manifest.json')[:16]}; ckpt {m['checkpoint_sha256'][:16]}; downscale {m['downscale']}", "ECMWF AIFS weights (research use, per ECMWF licence); derived fields internal",
        st, f"{m['valid_interval']} ({m['n_samples']} cycles)", "da_12 / Step 8.5 / obs_time / obs_selection datasets (by manifest valid_utc)", "reused unchanged — V1 reads the same files and sha256",
        "2022 not in this manifest", "background state (all splits 2018–2021)")
    m22 = ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json"
    if m22.exists():
        mm = read_json(m22); st = _dir_stats(m22.parent, "state_*.npz")
        add("aifs_background_2022", "state", m22.parent, "npz (same layout)", "AIFS-single-1.1 +6h", f"manifest sha {sha256_file(m22)[:16]}", "as above", st, f"2022-01-01T00 … 2023-01-01T00 ({mm['n_samples']} states incl. one 2023 trailing state)",
            "step6/step7/step8 2022 evaluations (by manifest valid_utc)", "reused unchanged", "only one 2023 state (2023-01-01T00): 2023 backgrounds not prepared (sealed)", "background state (test split 2022)")
    era5 = HDD / "arches/era5_240/full"; st = _dir_stats(era5, "*.nc")
    add("era5_1p5_2017_2023", "state", era5, "NetCDF, one file per year × UTC hour, 10 variables", "WeatherBench2 / ARCO ERA5 on the 1.5° grid (era5_240)", "file sizes verified against the ingest snapshot (rebuild 2026-12-12)", "Copernicus ERA5 (open data)", st,
        "2017–2023 (28 files; 2018–2023 time coordinates verified in availability.csv)", "all experiments (reference / target; xarray lazy open)", "reused unchanged", "—", "reference / target state (all splits); 2023 integrity only")
    add("arches_t2m_background_families", "legacy index", HDD / "arches/bg_t2m_train_2018_2020", "npz per cycle", "ArchesWeather 250k T2M forecasts", "frozen 2026-10-31", "—", _dir_stats(HDD / "arches/bg_t2m_train_2018_2020"),
        "2018–2020", "MultivarMetarDataset → FullStateInputDataset → LazyArchesDataset (index of da_12 / Step 8.5 / obs_time datasets)", "NOT used by V1 (V1 pairs by UTC valid time)", "kept for historical reproducibility only", "legacy index dependency of the historical da_12-family datasets")
    add("legacy_sample_cache", "legacy index", ROOT / "outputs/da_sample_cache", "pt per cycle", "single_da_06 observation cache", "signature-protected", "internal", _dir_stats(ROOT / "outputs/da_sample_cache"), "2018–2022", "MultivarMetarDataset (cache_signature check)", "NOT used by V1", "kept for historical reproducibility", "legacy")
    # METAR
    cache = ROOT / "outputs/cache"; st = _dir_stats(cache)
    add("wb2_metar_hourly_partitions", "observation raw", cache, "content-addressed parquet (sha1 of the gs URL)", "WeatherBench2/MADIS METAR timeObs-by-hour", "layout metar-timeObs-by-hour_2001-07-01T00_2024-01-01T00", "MADIS/NOAA public (WB2)", st,
        "2018–2022 (43,848 hourly partitions; 2023 not fetched)", "metar_timeline.MetarHistory (V1 METAR view) and the H6 production cache", "reused unchanged", "—", "raw METAR (all splits)")
    h6c = ROOT / "outputs/obs_time_pilot/metar_cache/befdbf8672f8fc87c071010a37ec5487253540744bd85b7ca530a8140cb612f8"; st = _dir_stats(h6c, "*.pt")
    add("h6_production_metar_cache", "legacy derived", h6c, "torch pt per cycle (normalised tokens)", "obs_time cache_builder (signature befdbf86)", "befdbf86…", "internal", st, "2018–2022 (7,304 files)", "H6 / L6 / M1 / C0 / C0+ experiments (obs_time_lib.ExpData)", "NOT used by V1; reproduced bit-for-bit by dataset_v1.legacy_h6", "kept for historical reproducibility", "legacy derived view")
    mm = read_json(CYCLES / "metar/manifest.json")
    add("metar_v1_cycle_view", "observation canonical (V1)", CYCLES / "metar", "npz per cycle (physical units; latest per station × variable × hourly bin; context + held-out + alias flag)", "WB2/MADIS partitions → metar_timeline.hourly_latest (frozen QC chain)",
        f"signature {mm['signature'][:16]}", "derived from MADIS/NOAA public data", {"files": mm["cycles_ok"], "bytes": mm["bytes"]}, "2018–2022 (7,304 cycles); 2023 sealed", "V1 dataset (metar_records) and legacy_h6", "V1 product", "—", "METAR canonical view")
    # NNJA raw + canonical
    for stream, label in (("aircar", "ACARS (NNJA aircar)"), ("sfcshp", "drifting buoys (NNJA sfcshp)")):
        ls = _ledger_stats(stream); d = inv["streams"][stream]
        miss = {y: len(v["missing_cycles"]) for y, v in d["years"].items()}
        add(f"nnja_{stream}_raw", "observation raw", RAW_NNJA / stream, "BUFR (NCEP re-encoded WMO BUFR, bufr_d)", f"NOAA/NCEP NNJA conv/convbufr/{stream} (s3://noaa-reanalyses-pds)", f"ledger {ledger_index().__len__()} entries; per-object sha256 in raw/ledger.jsonl",
            "U.S. Government work (public domain)", ls, f"2018–2022 ({sum(v['cycles_present'] for v in d['years'].values())} cycles present of 14,608 expected; boundary 2017-12-31T18; 2023 listed only: {d['sealed']['cycles_present']}/{d['sealed']['cycles_expected']})",
            "V1 canonical decode (venv-bufr)", "V1 raw layer", f"archive gaps by year {miss}; 2023: {'incomplete' if d['sealed']['missing_cycles'] else 'complete'} (not downloaded)", f"raw {label}")
        cm = read_json(CANON / "summary.json") if (CANON / "summary.json").exists() else {}
        cs = read_json(CANON / f"{stream}/canonical_stats.json") if (CANON / f"{stream}/canonical_stats.json").exists() else {}
        add(f"canonical_{stream}", "observation canonical (V1)", CANON / stream, "parquet per NNJA object (all decoded reports, physical units, QC flags, var masks)", "pybufrkit 0.2.26 decoders (obs_selection.decode) + dataset_v1.canonical",
            f"schema {cs.get('schema', 'dataset_v1.canonical/1')}", "derived from NNJA public domain", cs.get("stats", {}), "2018–2022 (+ boundary object)", "V1 cycle views (views.build_view)", "V1 product", "—", f"canonical {label}")
        vm = read_json(CYCLES / f"{'aircraft' if stream == 'aircar' else 'drifter'}/manifest.json") if (CYCLES / f"{'aircraft' if stream == 'aircar' else 'drifter'}/manifest.json").exists() else {}
        add(f"cycle_view_{'aircraft' if stream == 'aircar' else 'drifter'}", "observation view (V1)", CYCLES / ("aircraft" if stream == "aircar" else "drifter"), "npz per cycle (strict records, physical units, no thinning)", "dataset_v1.views (window (t−6h, t], receipt ≤ t+30 min, stable-key dedup)",
            f"signature {vm.get('signature', '')[:16]}", "derived from NNJA public domain", {"cycles": vm.get("cycles"), "bytes": vm.get("bytes"), "status": vm.get("status_counts")}, "2018–2022", "V1 dataset (features.derive_source_records), stats, legacy_sources", "V1 product", "archive gaps flagged per cycle (partial_archive / archive_missing)", f"cycle view {label}")
    # static
    sm = read_json(STATIC / "manifest.json")
    add("static_1p5", "static", STATIC / "static_1p5.npz", "npz (8 channels + 3 scoring masks + 0.25° sources)", "ARCO-ERA5 land_sea_mask + geopotential_at_surface", f"sha {sm['output_sha256'][:16]}", "Copernicus ERA5 (open data)", {"bytes": (STATIC / 'static_1p5.npz').stat().st_size}, "invariant", "V1 dataset (include_static), scoring masks, orography differences", "V1 product", "optional fields (lakes, vegetation, soil) recorded as available, not required", "static channels")
    # stats
    cur = read_json(STATS / "current.json") if (STATS / "current.json").exists() else None
    if cur:
        add("stats_v1", "statistics", STATS / cur["signature"], "json (state / obs / loss-weight reference)", "dataset_v1.stats (train 2018–2020 only)", cur["signature"][:16], "internal", _dir_stats(STATS / cur["signature"]), "fitted on 2018–2020", "V1 dataset (normalisation = obs_moments)", "V1 product", "legacy_state normalisation remains the default for reproduction", "versioned statistics")
    add("legacy_normalization_da12", "statistics", A / "normalization.json", "json", "prepare_full_state_input.py (train 2018–2020 82ch moments)", f"sha {sha256_file(A / 'normalization.json')[:16]}", "internal", {"bytes": (A / 'normalization.json').stat().st_size}, "2018–2020", "all historical experiments; V1 default normalisation (legacy_state)", "reused unchanged", "—", "state normalisation (legacy_state) + METAR/ACARS token normalisation")
    add("legacy_loss_statistics_da09", "statistics", ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json", "json", "error-balanced loss weights (frozen)", f"sha {sha256_file(ROOT / 'outputs/single_da_09_full82_loss_balanced/loss_statistics.json')[:16]}", "internal", {"bytes": (ROOT / 'outputs/single_da_09_full82_loss_balanced/loss_statistics.json').stat().st_size}, "2018–2020", "all DA training / evaluation of the da_09/da_12/obs_time/obs_selection lines", "reused unchanged (referenced by loss_weights.json)", "—", "loss weights (reproduction)")
    # checkpoints kept
    for name, p in (("h6_seed42_best", H6_RUN / "seed42/best.pt"), ("h6_seed43_best", H6_RUN / "seed43/best.pt"), ("da12_seed42_da_best", A / "seed42/da/formal/best.pt"), ("da12_seed43_da_best", A / "seed43/da/formal/best.pt")):
        add(name, "checkpoint", p, "torch pt (state_dict + optimizer)", "obs_time_pilot Phase D-METAR (H6 tiny)" if "h6" in name else "single_da_12 (DA tiny)", f"sha {sha256_file(p)[:16] if p.exists() else 'MISSING'}", "internal", {"bytes": p.stat().st_size if p.exists() else 0}, "trained 2018–2020", "legacy_h6.forward_check (H6); historical evaluations", "kept; never modified", "—", "frozen weights (reproduction only)")
    add("c0_c0plus_source_caches", "legacy derived", ROOT / "outputs/obs_selection_h6/c0/cache", "torch pt per cycle (normalised A/D tokens)", "obs_sources.cache (C0 / C0+ signatures)", "C0+ signatures f5c9ecdd… / bdafd6c5…", "internal", _dir_stats(ROOT / "outputs/obs_selection_h6/c0/cache"), "design cycles 2018–2021", "C0 / C0+ smokes and audits", "reference for legacy_sources comparison", "kept for historical reproducibility", "legacy derived view")
    df = pd.DataFrame(rows)
    AUDIT.mkdir(parents=True, exist_ok=True)
    df.to_csv(AUDIT / "assets.csv", index=False)
    atomic_json(AUDIT / "assets.json", {"generated": timestamp(), "git_head": git_head(), "assets": rows, "pairing": "V1 pairs by UTC valid time (availability.csv): AIFS manifests + ERA5 time coordinates + cycle views; no array-index alignment between sources; the ArchesWeather T2M families are NOT a dependency of V1"})
    return df, {"n": len(df)}


if __name__ == "__main__":
    df, s = build(); print(df[["asset", "size", "role_in_v1"]].to_string())
