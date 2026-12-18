"""D0.3 / D1 / D7 — the cycle table: expected / actual / usable cycles for every analysis time 2018–2023 and every component.

One row per 6-hourly cycle (``audit/availability.csv``): split (train 2018–2020 / val 2021 / test 2022 with the 00Z development
re-evaluation subset flagged / sealed 2023), background presence + sha (2018–2021 assembled experiment backgrounds, 2022
``bg_aifs_2022``), ERA5 reference presence (file + time coordinate of the yearly NetCDF, metadata only), METAR canonical view
(records / tokens / held-out), ACARS and drifter archive status (from the inventory: ``ok`` / ``partial_archive`` /
``archive_missing``) and view status / token counts.  2023 is checked for integrity and availability only (listing, file and
coordinate presence): nothing is decoded, read numerically, fitted or evaluated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, YEARS, SEALED_YEAR, TRAIN_YEARS, VAL_YEAR, LOCKED_YEAR, all_cycles, expected_cycles, stamp_of, read_json, atomic_json, timestamp, git_head, raw_path, nnja_key
from .raw import INVENTORY, ledger_index

AIFS_MANIFESTS = {"train_val": ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json", "2022": ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json"}
ERA5_DIR = ROOT / "experiments/archesweather-reproduction/data/era5_240/full"


def split_of(valid: pd.Timestamp) -> str:
    y = valid.year
    if y in TRAIN_YEARS:
        return "train"
    if y == VAL_YEAR:
        return "val"
    if y == LOCKED_YEAR:
        return "test"
    return "sealed"


def background_index() -> dict:
    """valid_utc (naive) -> (path, sha256, init_utc)."""
    out = {}
    for tag, p in AIFS_MANIFESTS.items():
        if not p.exists():
            continue
        m = read_json(p)
        for r in m["samples"]:
            v = pd.Timestamp(r["valid_utc"]).tz_convert("UTC").tz_localize(None)
            out[v] = {"path": p.parent / r["file"], "sha256": r["sha256"], "init_utc": r["init_utc"], "manifest": tag, "downscale": m.get("downscale"), "checkpoint_sha256": m.get("checkpoint_sha256")}
    return out


def era5_time_index(years) -> dict:
    """year -> {hour: sorted numpy array of valid times in era5_240_<year>_<hour>h.nc} (metadata only; xarray lazy open)."""
    import xarray as xr
    out = {}
    for y in years:
        out[y] = {}
        for h in (0, 6, 12, 18):
            p = ERA5_DIR / f"era5_240_{y}_{h}h.nc"
            if not p.exists():
                out[y][h] = None; continue
            with xr.open_dataset(str(p)) as ds:
                t = pd.to_datetime(pd.Index(ds["time"].values)).tz_localize(None)
                lat = ds["latitude"].values if "latitude" in ds else None; lon = ds["longitude"].values if "longitude" in ds else None
                vars_ = list(ds.data_vars)
            out[y][h] = {"n_times": int(len(t)), "times": set(t), "lat_first_last": [float(lat[0]), float(lat[-1])] if lat is not None else None, "lon_first_last": [float(lon[0]), float(lon[-1])] if lon is not None else None,
                         "n_vars": len(vars_), "bytes": p.stat().st_size}
    return out


def nnja_archive_status(inv: dict, stream: str, valid: pd.Timestamp) -> tuple[str, dict]:
    """Archive status from the listing (not from local files): ok / partial_archive / archive_missing for the two window objects."""
    present = {}
    for dh in (-6, 0):
        f = valid + pd.Timedelta(hours=dh)
        d = inv["streams"][stream]["years"].get(str(f.year), {})
        key = nnja_key(stream, f)
        if dh == -6 and f.year == 2017:
            present[str(dh)] = bool(inv["streams"][stream]["boundary"].get("bytes"))
        else:
            present[str(dh)] = any(o["key"] == key for o in d.get("objects", []))
    n = sum(present.values())
    return ("ok" if n == 2 else ("partial_archive" if n == 1 else "archive_missing")), present


def build(include_2023_check: bool = True) -> tuple[pd.DataFrame, dict]:
    inv = read_json(INVENTORY); bg = background_index()
    years = list(YEARS) + ([SEALED_YEAR] if include_2023_check else [])
    era5 = era5_time_index(years)
    rows = []
    from .views import view_path
    for y in years:
        for v in expected_cycles(y):
            r = {"valid": v.isoformat(), "year": y, "month": v.month, "day": v.day, "hour": v.hour, "split": split_of(v), "dev_reeval_00z": bool(y == LOCKED_YEAR and v.hour == 0)}
            b = bg.get(v)
            r["background_present"] = bool(b is not None and b["path"].exists()); r["background_path"] = str(b["path"]) if b else None; r["background_sha256"] = b["sha256"] if b else None
            r["background_init"] = b["init_utc"] if b else None; r["background_manifest"] = b["manifest"] if b else None
            if b and pd.Timestamp(b["init_utc"]).tz_localize(None) != v - pd.Timedelta(hours=6):
                raise ValueError(f"background init is not t-6h for {v}: {b['init_utc']}")
            e = era5[y][v.hour]
            r["era5_file"] = str(ERA5_DIR / f"era5_240_{y}_{v.hour}h.nc"); r["era5_present"] = bool(e is not None and v in e["times"])
            r["era5_n_times_in_file"] = e["n_times"] if e else None
            r["pair_ok"] = bool(r["background_present"] and r["era5_present"])
            # METAR view
            if y != SEALED_YEAR:
                mp = ROOT / "outputs/dataset_v1/cycles/metar" / str(y) / (stamp_of(v) + ".npz")
                if mp.exists():
                    z = np.load(mp, allow_pickle=True); role = z["role"]; alias = z["alias_excluded"]
                    r["metar_status"] = "ok"; r["metar_records"] = int(len(role)); r["metar_records_context_input"] = int(((role == 0) & (alias == 0)).sum()); r["metar_records_heldout"] = int((role == 1).sum())
                    ctx = (role == 0) & (alias == 0)
                    r["metar_tokens_context_latest"] = int(len({(int(s), int(q)) for s, q in zip(z["station_idx"][ctx], z["variable"][ctx])}))
                    r["metar_stations_context"] = int(len(set(z["station_idx"][ctx].tolist()))); r["metar_alias_excluded"] = int(alias.sum())
                else:
                    r["metar_status"] = "missing"
                for src, stream in (("aircraft", "aircar"), ("drifter", "sfcshp")):
                    st, present = nnja_archive_status(inv, stream, v)
                    r[f"{src}_archive_status"] = st; r[f"{src}_file_t-6h_present"] = present["-6"]; r[f"{src}_file_t_present"] = present["0"]
                    vp = view_path(src, v)
                    if vp.exists():
                        zz = np.load(vp, allow_pickle=True); f = json.loads(str(zz["funnel"]))
                        r[f"{src}_view_status"] = f["status"]; r[f"{src}_records"] = int(f.get("n_tokens", 0)); r[f"{src}_platforms"] = int(f.get("n_platforms", 0)); r[f"{src}_with_T"] = int(f.get("n_with_T", 0)); r[f"{src}_with_uv"] = int(f.get("n_with_uv", 0))
                    else:
                        r[f"{src}_view_status"] = "not built"
            else:
                for src, stream in (("aircraft", "aircar"), ("drifter", "sfcshp")):
                    st, present = nnja_archive_status(inv, stream, v)
                    r[f"{src}_archive_status"] = st; r[f"{src}_file_t-6h_present"] = present["-6"]; r[f"{src}_file_t_present"] = present["0"]; r[f"{src}_view_status"] = "sealed (not built)"
                r["metar_status"] = "sealed (not built)"
            rows.append(r)
    df = pd.DataFrame(rows)
    AUDIT.mkdir(parents=True, exist_ok=True)
    df.to_csv(AUDIT / "availability.csv", index=False)
    summary = {}
    for (split,), g in df.groupby(["split"]):
        summary[split] = {"cycles": int(len(g)), "background_present": int(g["background_present"].sum()), "era5_present": int(g["era5_present"].sum()), "pair_ok": int(g["pair_ok"].sum()),
                          "metar_ok": int((g.get("metar_status") == "ok").sum()) if "metar_status" in g else None}
        if split != "sealed":
            for src in ("aircraft", "drifter"):
                summary[split][f"{src}_archive"] = {k: int(v) for k, v in g[f"{src}_archive_status"].value_counts().items()}
                summary[split][f"{src}_view"] = {k: int(v) for k, v in g[f"{src}_view_status"].value_counts().items()}
                summary[split][f"{src}_records_median"] = float(g[f"{src}_records"].median()) if f"{src}_records" in g else None
    summary["dev_reeval_00z"] = {"cycles": int(df["dev_reeval_00z"].sum())}
    meta = {"generated": timestamp(), "git_head": git_head(), "expected_cycles": {str(y): len(expected_cycles(y)) for y in years}, "splits": {"train": "2018–2020 (4,384 cycles)", "val": "2021 (1,460)", "test": "2022 (1,460); dev_reeval_00z = 365 cycles at 00Z (subset, not counted twice)", "sealed": "2023 (integrity / availability only)"},
            "era5_files": {str(y): {str(h): ({k: v for k, v in e.items() if k != "times"} if e else None) for h, e in d.items()} for y, d in era5.items()},
            "background_manifests": {k: str(v) for k, v in AIFS_MANIFESTS.items()}, "summary": summary, "cycles_2018_2022": 7304, "note": "pairing is by UTC valid time; nothing assumes array-index alignment between sources"}
    atomic_json(AUDIT / "availability_summary.json", meta)
    return df, meta


if __name__ == "__main__":
    df, meta = build()
    print(json.dumps(meta["summary"], indent=1))
