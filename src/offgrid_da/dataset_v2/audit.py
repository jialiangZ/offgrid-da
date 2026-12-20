"""D2 — data availability and external coverage (year × month × phase × source), metadata only.

Everything here reads listings, manifests, file names / sizes, Zarr ``.zmetadata`` and *time coordinates*.  No meteorological field
value is decoded for any year; for 2022–2025 that is a hard rule of the plan (``POLICY_AUDIT_METADATA`` denies numeric access to
every role), and the local NetCDF / npz files are only ``stat``-ed.  Columns per cell: theoretical / registered / readable_local /
pairable / unknown (plan §D1: "理论、已登记、实际可读、可配对和未知分列").

Sources and their "registered" evidence:
  aifs_input      0.25° ARCO-ERA5 v3 frames (zarr time coordinate = remote index; local ``aifs_inputs/<Y>/YYYYMMDDHH.npy.zst`` listing)
  aifs_background assembled 2018–2021 manifest + bg_aifs_2022 manifest (sha per cycle; 2023: one trailing state) — else absent
  era5_1p5        local ``era5_240_<Y>_<h>h.nc`` (time coordinate, header only); remote WB2 conservative zarrs (1959–2022 / …2023_01_10)
                  and ARCO v3 for 2024–2025 (regrid required, as for 2023)
  metar           WB2/MADIS hourly partitions (``metar-timeObs-by-hour_2001-07-01T00_2024-01-01T00``): local content-addressed cache
                  2018–2022; HEAD probes for 2023 (every hour) and 2024–2025 (1st/15th, 00/12Z)
  aircar/sfcshp   NNJA convbufr on S3: local objects 2018–2022 (+ 2017-12-31 18Z boundary); fresh ListObjectsV2 for 2023–2025
  static          ``static_1p5.npz`` (invariant; sha)
  aifs_checkpoint ``aifs-single-mse-1.1.ckpt`` (invariant; sha vs manifests)
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (ROOT, RUN_DIR, AIFS_INPUTS, AIFS_DIR, AIFS_CKPT, ASSEMBLED_BG_MANIFEST, ERA5_1P5_DIR, DATASET_V1_AUDIT, DATASET_V1_INVENTORY, METAR_CACHE, STATIC_NPZ,
                     atomic_json, read_json, timestamp, git_head, sha256_file, PLAN_SHA, EXP_ID)
from .split import (YEARS, ROLE_OF_YEAR, ROLE_ORDER, PHASES_UTC, shard_stamp, sample_id, cycles_of_year, make_cycle, theoretical_cycles, in_obs_window)
from .manifest import SOURCE_KEYS, attach_status, write_manifest, manifest_table, load_document
from .access import POLICY_AUDIT_METADATA

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_HTTP = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2_ERA5 = {2008: "gs://weatherbench2/datasets/era5/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr",
            2022: "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"}
NNJA_BUCKET = "https://noaa-reanalyses-pds.s3.amazonaws.com"
NNJA_CONV = "observations/reanalysis/conv/convbufr"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CYCLE_RE = re.compile(r"gdas\.(\d{8})\.t(\d{2})z\.")
WB2_METAR = ("gs://weatherbench2/datasets/metar", "metar-timeObs-by-hour_2001-07-01T00_2024-01-01T00")

AIFS_INPUT_CHANNELS = {"surface": ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"],
                       "level_vars": ["u", "v", "t", "w", "z", "q"], "levels_hpa": [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000], "n": 90}
ARCO_VAR_MAP = {"2t": ("2m_temperature", None), "10u": ("10m_u_component_of_wind", None), "10v": ("10m_v_component_of_wind", None), "2d": ("2m_dewpoint_temperature", None),
                "msl": ("mean_sea_level_pressure", None), "sp": ("surface_pressure", None), "skt": ("skin_temperature", None), "tcw": ("total_column_water_vapour", None),
                "stl1": ("soil_temperature_level_1", None), "stl2": ("soil_temperature_level_2", None), "swvl1": ("volumetric_soil_water_layer_1", None), "swvl2": ("volumetric_soil_water_layer_2", None),
                "u": "u_component_of_wind", "v": "v_component_of_wind", "t": "temperature", "w": "vertical_velocity", "z": "geopotential", "q": "specific_humidity"}


# ---------------------------------------------------------------------------------------------- traffic ledger (metadata bytes)
class Traffic:
    def __init__(self):
        self.bytes = 0; self.requests = 0; self.by_kind: dict[str, int] = {}

    def add(self, n: int, kind: str):
        self.bytes += n; self.requests += 1; self.by_kind[kind] = self.by_kind.get(kind, 0) + n

    def snapshot(self) -> dict:
        return {"bytes": self.bytes, "MiB": round(self.bytes / 2 ** 20, 3), "requests": self.requests, "by_kind_MiB": {k: round(v / 2 ** 20, 3) for k, v in self.by_kind.items()}}


TRAFFIC = Traffic()


def http_get(url: str, kind: str, timeout: int = 120, method: str = "GET") -> tuple[int, bytes | None]:
    req = urllib.request.Request(url, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read() if method == "GET" else None
        n = len(body) if body is not None else len(r.headers.get("Content-Length", "0") or "0")
        TRAFFIC.add(len(body) if body is not None else 512, kind)       # HEAD: count header bytes conservatively
        return r.status, body


def list_prefix(prefix: str, kind: str, max_pages: int = 60) -> dict:
    """S3 ListObjectsV2 (metadata): key -> (bytes, LastModified)."""
    token = None; seen = {}; pages = 0
    for _ in range(max_pages):
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        _, body = http_get(f"{NNJA_BUCKET}/?{urllib.parse.urlencode(q)}", kind)
        root = ET.fromstring(body); pages += 1
        for c in root.findall(NS + "Contents"):
            k = c.find(NS + "Key").text
            if k not in seen:
                seen[k] = (int(c.find(NS + "Size").text), c.find(NS + "LastModified").text)
        tok = root.find(NS + "NextContinuationToken")
        if tok is None:
            break
        token = tok.text
    return {"objects": seen, "pages": pages}


def nnja_cycle_of_key(key: str) -> str | None:
    m = CYCLE_RE.search(key.rsplit("/", 1)[-1])
    return f"{m.group(1)}t{m.group(2)}z" if m else None


# ---------------------------------------------------------------------------------------------- local listings
def local_aifs_inputs() -> dict[str, Path]:
    out = {}
    for yd in sorted(AIFS_INPUTS.glob("[0-9][0-9][0-9][0-9]")):
        for p in yd.glob("*.npy.zst"):
            out[p.name[:10]] = p
        for p in yd.glob("*.npy"):
            out.setdefault(p.name[:10], p)
    return out


def local_backgrounds() -> tuple[dict, dict]:
    """valid stamp -> {path, sha256, manifest, init} from the two registered manifests (no file content read)."""
    idx = {}
    for tag, p in (("train_val_2018_2021", ASSEMBLED_BG_MANIFEST), ("2022", AIFS_DIR / "bg_aifs_2022/manifest.json"), ("raw_2018", AIFS_DIR / "bg_aifs_train_2018/manifest.json"),
                   ("raw_2019", AIFS_DIR / "bg_aifs_train_2019/manifest.json"), ("raw_2020", AIFS_DIR / "bg_aifs_train_2020/manifest.json"), ("raw_2021", AIFS_DIR / "bg_aifs_2021/manifest.json")):
        if not p.exists():
            continue
        m = read_json(p)
        if "samples" in m:
            for r in m["samples"]:
                v = pd.Timestamp(r["valid_utc"]).tz_convert("UTC").tz_localize(None)
                idx.setdefault(sample_id(v), {})[tag] = {"path": str(p.parent / r["file"]), "sha256": r["sha256"], "init_utc": r["init_utc"], "exists": Path(p.parent / r["file"]).exists()}
        else:
            # raw generator manifests list no samples; count files on disk (listing only)
            files = sorted(p.parent.glob("state_*.npz"))
            for f in files:
                sid = f.stem.replace("state_", "")
                idx.setdefault(sid, {})[tag] = {"path": str(f), "sha256": None, "exists": True, "checkpoint_sha256": m.get("checkpoint_sha256")}
    return idx, {tag: (str(p), sha256_file(p)) for tag, p in (("train_val_2018_2021", ASSEMBLED_BG_MANIFEST), ("2022", AIFS_DIR / "bg_aifs_2022/manifest.json")) if p.exists()}


def local_era5_times() -> dict[int, dict[int, set]]:
    """year -> hour -> set of valid times read from the NetCDF time coordinate (header / coordinate only)."""
    import xarray as xr
    out = {}
    for p in sorted(ERA5_1P5_DIR.glob("era5_240_*_*h.nc")):
        m = re.match(r"era5_240_(\d{4})_(\d+)h\.nc", p.name)
        y, h = int(m.group(1)), int(m.group(2))
        with xr.open_dataset(str(p), decode_times=True) as ds:
            t = set(pd.to_datetime(pd.Index(ds["time"].values)).tz_localize(None) if pd.Index(ds["time"].values).tz is None else pd.to_datetime(pd.Index(ds["time"].values)).tz_convert("UTC").tz_localize(None))
            nvars = len(ds.data_vars); lat0, lat1 = float(ds["latitude"].values[0]), float(ds["latitude"].values[-1])
        out.setdefault(y, {})[h] = {"times": t, "bytes": p.stat().st_size, "n_vars": nvars, "lat_first_last": [lat0, lat1], "file": str(p)}
    return out


def local_nnja(stream: str) -> dict[str, Path]:
    from ..dataset_v1.common import RAW_NNJA
    out = {}
    for p in RAW_NNJA.glob(f"{stream}/*/*/*.nr"):
        c = nnja_cycle_of_key(p.name)
        if c:
            out[c] = p
    return out


def local_metar_keys() -> set[str]:
    return {p.name for p in METAR_CACHE.iterdir() if p.is_file()}


def metar_partition_key(stamp: pd.Timestamp) -> str:
    import hashlib
    from ..data.metar import metar_hour_url
    from ..utils.io import gs_to_https
    return hashlib.sha1(gs_to_https(metar_hour_url(WB2_METAR[0], WB2_METAR[1], stamp)).encode()).hexdigest()


def metar_history_hours(valid: pd.Timestamp) -> list[pd.Timestamp]:
    """Hourly partitions that can hold timeObs in (t−6 h, t] (MADIS hourly files span [H−15, H+44] min) — V1 convention."""
    first = (valid - pd.Timedelta(hours=6) - pd.Timedelta(minutes=45)).floor("h"); last = valid.floor("h")
    return list(pd.date_range(min(first, last), max(first, last), freq="h"))


# ---------------------------------------------------------------------------------------------- remote metadata
def arco_metadata() -> dict:
    """.zmetadata (versions, shapes, chunks, dtypes, units) + the time coordinate (index) of the AIFS input source."""
    _, body = http_get(f"{ARCO_HTTP}/.zmetadata", "arco_zmetadata")
    meta = json.loads(body)["metadata"]
    attrs = meta.get(".zattrs", {})
    chans = {}
    for name, arco in ARCO_VAR_MAP.items():
        v = arco if isinstance(arco, str) else arco[0]
        za = meta.get(f"{v}/.zattrs", {}); zarr = meta.get(f"{v}/.zarray", {})
        chans[name] = {"arco_variable": v, "units": za.get("units"), "long_name": za.get("long_name"), "dtype": zarr.get("dtype"), "chunks": zarr.get("chunks"), "shape": zarr.get("shape")}
    levels = meta.get("level/.zattrs", {}); time_z = meta.get("time/.zarray", {}); time_a = meta.get("time/.zattrs", {})
    out = {"store": ARCO, "attrs": attrs, "channels": chans, "level_units": levels.get("units"), "time": {"units": time_a.get("units"), "shape": time_z.get("shape"), "chunks": time_z.get("chunks")},
           "n_channels_checked": len(chans), "all_units_present": all(c["units"] for c in chans.values())}
    # time coordinate (index only): decode the int64 hours-since-1900 values of the time chunks
    import xarray as xr
    ds = xr.open_zarr(ARCO, storage_options={"token": "anon"}, chunks=None)
    TRAFFIC.add(int(ds["time"].nbytes), "arco_time_coordinate")
    t = pd.to_datetime(pd.Index(ds["time"].values))
    out["time_coord"] = {"first": t[0].isoformat(), "last": t[-1].isoformat(), "n": int(len(t)), "step": str(pd.Timedelta(t[1] - t[0])),
                         "note": "the time coordinate is a fixed hourly template (1900–2050); data validity is given by the store attributes valid_time_start / valid_time_stop (ERA5) and valid_time_stop_era5t (preliminary ERA5T) — both recorded under attrs"}
    out["validity_covers_2008_2025"] = bool(pd.Timestamp(attrs.get("valid_time_start", "1900-01-01")) <= pd.Timestamp("2008-01-01") and pd.Timestamp(attrs.get("valid_time_stop", "1900-01-01")) >= pd.Timestamp("2025-12-31 18:00"))
    out["time_set_6h"] = set(t[(t.hour % 6 == 0) & (t.minute == 0)])
    ds.close()
    return out


def wb2_era5_time(zarr: str) -> set:
    import xarray as xr
    ds = xr.open_zarr(zarr, storage_options={"token": "anon"}, chunks=None)
    TRAFFIC.add(int(ds["time"].nbytes), "wb2_era5_time_coordinate")
    t = pd.to_datetime(pd.Index(ds["time"].values)); ds.close()
    return set(t)


def wb2_metar_head(stamp: pd.Timestamp) -> int | None:
    from ..data.metar import metar_hour_url
    from ..utils.io import gs_to_https
    url = gs_to_https(metar_hour_url(WB2_METAR[0], WB2_METAR[1], stamp))
    try:
        status, _ = http_get(url, "wb2_metar_head", timeout=30, method="HEAD")
        return status
    except urllib.error.HTTPError as e:
        TRAFFIC.add(512, "wb2_metar_head_error")
        return e.code
    except Exception:  # noqa: BLE001
        return None


def wb2_metar_layouts() -> list[str] | None:
    """Try the public JSON listing of the WB2 metar folder for newer layouts (metadata).  None when the bucket forbids listing."""
    try:
        url = "https://storage.googleapis.com/storage/v1/b/weatherbench2/o?prefix=datasets/metar/&delimiter=/&maxResults=1000"
        _, body = http_get(url, "wb2_metar_layout_list")
        js = json.loads(body)
        return [p["prefix"] for p in js.get("prefixes", [])]
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------- audit
def _blank_sources() -> dict:
    return {k: "unknown" for k in SOURCE_KEYS}


def run_audit(calendar_path, out_dir: Path, probe_remote: bool = True, metar_head_threads: int = 12, remote_evidence: Path | None = None) -> dict:
    """``remote_evidence``: path of a cached remote-evidence JSON (written by a probing run).  When it exists the probes are not
    repeated (reproducible tables, zero traffic); ``probe_remote`` then only controls whether the cached evidence is used at all."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cached = None
    if remote_evidence and Path(remote_evidence).exists():
        cached = read_json(remote_evidence); probe_remote = False
    POLICY_AUDIT_METADATA.authorize(pd.Timestamp("2008-01-01"), "metadata")          # metadata is always allowed (sanity)
    cal = load_document(calendar_path, "split_calendar")
    cycles = cal["cycles"]
    stamp_to_sid = {shard_stamp(pd.Timestamp(c["valid_utc"].replace("Z", ""))): c["sample_id"] for c in cycles}

    # ---- local evidence
    aifs_local = local_aifs_inputs()
    bg_idx, bg_manifest_sha = local_backgrounds()
    era5_local = local_era5_times()
    nnja_local = {s: local_nnja(s) for s in ("aircar", "sfcshp")}
    nnja_listed_cycles: dict[str, set[str]] = {"aircar": set(), "sfcshp": set()}   # filled from the fresh listings (all years merged)
    metar_local = local_metar_keys()
    inv = read_json(DATASET_V1_INVENTORY) if DATASET_V1_INVENTORY.exists() else None
    v1_avail = DATASET_V1_AUDIT / "availability.csv"

    # ---- remote evidence (metadata only)
    remote = {"probed": bool(probe_remote), "reused_from": str(remote_evidence) if cached else None}
    if cached is not None:
        remote.update(cached); remote["probed"] = False; remote["reused_from"] = str(remote_evidence)
        arco_times = set(pd.to_datetime(list(remote["arco_time_set_6h"])))
        wb2_times = {int(k): set(pd.to_datetime(v)) for k, v in remote["wb2_era5_time_sets"].items()}
        nnja_remote = {s_: {int(y): {k: tuple(v) for k, v in d.items()} for y, d in yy.items()} for s_, yy in remote["nnja_objects"].items()}
        remote["metar_2023_ok_hours"] = set(remote["metar_2023_ok_hours"]); remote["metar_2024_2025_ok_hours"] = set(remote["metar_2024_2025_ok_hours"])
    if probe_remote:
        remote["arco"] = arco_metadata()
        arco_times = remote["arco"].pop("time_set_6h")
        remote["wb2_era5"] = {}
        wb2_times = {}
        for y, z in WB2_ERA5.items():
            wb2_times[y] = wb2_era5_time(z); t = sorted(wb2_times[y]); remote["wb2_era5"][str(y)] = {"store": z, "first": t[0].isoformat(), "last": t[-1].isoformat(), "n": len(t)}
        remote["nnja"] = {}
        nnja_remote = {}
        for s in ("aircar", "sfcshp"):
            nnja_remote[s] = {}
            for y in (2023, 2024, 2025):
                lst = list_prefix(f"{NNJA_CONV}/{s}/{y}/", f"nnja_list_{s}")
                nnja_remote[s][y] = lst["objects"]
                nnja_listed_cycles[s] |= {nnja_cycle_of_key(k) for k in lst["objects"] if nnja_cycle_of_key(k)}
                remote["nnja"][f"{s}/{y}"] = {"objects": len(lst["objects"]), "bytes": int(sum(v[0] for v in lst["objects"].values())), "pages": lst["pages"],
                                              "cycles": len({nnja_cycle_of_key(k) for k in lst["objects"] if nnja_cycle_of_key(k)})}
        remote["wb2_metar"] = {"layout": WB2_METAR[1], "layouts_visible": wb2_metar_layouts(), "head_2023": {}, "head_2024_2025": {}}
        # HEAD probes: 2023 every hour (H6 history needs hourly partitions), 2024/2025 1st & 15th at 00/12Z
        stamps_2023 = list(pd.date_range("2023-01-01 00:00", "2023-12-31 23:00", freq="h"))
        stamps_2425 = [pd.Timestamp(f"{y}-{m:02d}-{d:02d} {h:02d}:00") for y in (2024, 2025) for m in range(1, 13) for d in (1, 15) for h in (0, 12)]
        with ThreadPoolExecutor(max_workers=metar_head_threads) as ex:
            codes_2023 = list(ex.map(wb2_metar_head, stamps_2023)); codes_2425 = list(ex.map(wb2_metar_head, stamps_2425))
        remote["wb2_metar"]["head_2023"] = {"probed": len(stamps_2023), "200": sum(1 for c in codes_2023 if c == 200), "404": sum(1 for c in codes_2023 if c == 404), "other": sum(1 for c in codes_2023 if c not in (200, 404)),
                                            "first_404": next((s.isoformat() for s, c in zip(stamps_2023, codes_2023) if c == 404), None)}
        remote["wb2_metar"]["head_2024_2025"] = {"probed": len(stamps_2425), "200": sum(1 for c in codes_2425 if c == 200), "404": sum(1 for c in codes_2425 if c == 404), "other": sum(1 for c in codes_2425 if c not in (200, 404))}
        remote["metar_2023_ok_hours"] = {s.isoformat() for s, c in zip(stamps_2023, codes_2023) if c == 200}
        remote["metar_2024_2025_ok_hours"] = {s.isoformat() for s, c in zip(stamps_2425, codes_2425) if c == 200}
        # compare the fresh 2023 listing with the V1 inventory (consistency of two listings 2 days apart)
        if inv:
            for s in ("aircar", "sfcshp"):
                remote["nnja"][f"{s}/2023"]["inventory_v1_cycles_present"] = inv["streams"][s]["sealed"]["cycles_present"]
                remote["nnja"][f"{s}/2023"]["inventory_v1_objects"] = inv["streams"][s]["sealed"]["objects"]
        atomic_json(out_dir / "remote_evidence.json", {**{k: v for k, v in remote.items() if k != "arco"}, "arco": {k: v for k, v in remote["arco"].items()},
            "arco_time_set_6h": [t.isoformat() for t in sorted(arco_times)], "wb2_era5_time_sets": {str(k): [t.isoformat() for t in sorted(v)] for k, v in wb2_times.items()},
            "nnja_objects": {s_: {str(y): d for y, d in yy.items()} for s_, yy in nnja_remote.items()}, "metar_2023_ok_hours": sorted(remote["metar_2023_ok_hours"]), "metar_2024_2025_ok_hours": sorted(remote["metar_2024_2025_ok_hours"]), "probed_at": timestamp()})
    elif cached is None:
        arco_times = wb2_times = nnja_remote = None
    if cached is not None:
        for s_ in ("aircar", "sfcshp"):
            for yy in cached.get("nnja_objects", {}).get(s_, {}).values():
                nnja_listed_cycles[s_] |= {nnja_cycle_of_key(k) for k, v in yy.items() if nnja_cycle_of_key(k)}

    use_remote = probe_remote or cached is not None

    # ---- per-cycle status rows
    static_sha = sha256_file(STATIC_NPZ) if STATIC_NPZ.exists() else None
    static_manifest_sha = read_json(STATIC_NPZ.parent / "manifest.json").get("output_sha256") if (STATIC_NPZ.parent / "manifest.json").exists() else None
    ckpt_sha = sha256_file(AIFS_CKPT) if AIFS_CKPT.exists() else None
    rows = []
    for c in cycles:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); y = v.year; role = c["role"]
        s = _blank_sources(); reasons = {}
        # AIFS input frames
        frames = c["aifs_frames"]
        loc = {f: (f in aifs_local) for f in frames}
        if all(loc.values()):
            s["aifs_input_t-12h"] = s["aifs_input_t-6h"] = "local"
        elif use_remote:
            reg = {f: (pd.Timestamp(f[:4] + "-" + f[4:6] + "-" + f[6:8] + " " + f[8:10] + ":00") in arco_times) for f in frames}
            for f, k in zip(frames, ("aifs_input_t-12h", "aifs_input_t-6h")):
                s[k] = "listed" if reg[f] else "remote_missing"
                if not reg[f]:
                    reasons[k] = "frame not in ARCO time index"
        else:
            for k in ("aifs_input_t-12h", "aifs_input_t-6h"):
                s[k] = "local" if loc[frames[0 if k.endswith("12h") else 1]] else "unknown"
        # background
        b = bg_idx.get(c["sample_id"])
        if b:
            any_tag = next(iter(b)); s["aifs_background"] = "ok" if b[any_tag].get("sha256") else "local"
            if not b[any_tag]["exists"]:
                s["aifs_background"] = "absent"; reasons["aifs_background"] = "manifest entry but file missing"
        else:
            s["aifs_background"] = "not_downloaded" if role in ("nc_train", "secondary_test", "extended_test") or (role == "primary_test" and v > pd.Timestamp("2023-01-01 00:00")) else "absent"
            reasons["aifs_background"] = "no background generated for this cycle"
        # ERA5 1.5°
        e = era5_local.get(y, {}).get(v.hour)
        if e and v in e["times"]:
            s["era5_1p5"] = "reused"
        elif use_remote:
            if y <= 2021:
                s["era5_1p5"] = "listed" if v in wb2_times.get(2008, set()) else "remote_missing"
            elif y == 2022:
                s["era5_1p5"] = "listed" if v in wb2_times.get(2022, set()) else "remote_missing"
            else:
                s["era5_1p5"] = "listed_regrid_required" if v in arco_times else "remote_missing"
                reasons["era5_1p5"] = "WB2 conservative zarr ends 2023-01-10; ARCO 0.25° present but needs the 2023 first-order conservative regrid"
        else:
            s["era5_1p5"] = "unknown"
        s["pair_ok"] = bool(s["aifs_background"] in ("ok", "local") and s["era5_1p5"] in ("reused",))
        # observations (only required for DA roles; NC roles: not_required)
        obs_roles = {"da_train", "validation", "historical", "primary_test", "secondary_test", "extended_test"}
        if role in obs_roles:
            # METAR: hourly partitions of the 6 h history
            hours = metar_history_hours(v)
            keys = [metar_partition_key(h) for h in hours]
            n_loc = sum(1 for k in keys if k in metar_local)
            if n_loc == len(keys):
                s["metar"] = "local"
            elif use_remote:
                if y == 2023:
                    n_ok = n_loc + sum(1 for h, k in zip(hours, keys) if k not in metar_local and h.isoformat() in remote["metar_2023_ok_hours"])
                    s["metar"] = "listed" if n_ok == len(keys) else ("partial_listed" if n_ok else "remote_missing")
                elif y in (2024, 2025):
                    s["metar"] = "remote_missing" if remote["wb2_metar"]["head_2024_2025"]["200"] == 0 else "unknown"
                    reasons["metar"] = "WB2 layout ends 2024-01-01T00 (HEAD 404 on 1st/15th 00/12Z probes); alternative source not assessed"
                else:
                    s["metar"] = "partial_local" if n_loc else "absent"
            else:
                s["metar"] = "partial_local" if n_loc else "unknown"
            if n_loc and s["metar"] != "local" and not use_remote:
                reasons["metar"] = f"{n_loc}/{len(keys)} hourly partitions local"
            # NNJA streams: window objects t−6h and t; an end is available when local, else when listed (any year's listing → boundary objects)
            for src, stream in (("aircar", "aircar"), ("sfcshp", "sfcshp")):
                ends = [v - pd.Timedelta(hours=6), v]
                cyc = [f"{e:%Y%m%d}t{e.hour:02d}z" for e in ends]
                avail = []
                for cc in cyc:
                    if cc in nnja_local[stream]:
                        avail.append("local")
                    elif use_remote and cc in nnja_listed_cycles[stream]:
                        avail.append("listed")
                    elif (not use_remote) and inv and y <= 2022:
                        yr = inv["streams"][stream]["years"].get(str(int(cc[:4])), {})
                        have = any(o["key"].endswith(f"gdas.{cc[:8]}.t{cc[9:11]}z.{stream}.bufr_d.nr") for o in yr.get("objects", [])) or (cc == "20171231t18z" and inv["streams"][stream]["boundary"].get("bytes"))
                        avail.append("listed" if have else "missing")
                    else:
                        avail.append("missing")
                n_avail = sum(1 for a in avail if a != "missing")
                if n_avail == 2:
                    s[src] = "local" if all(a == "local" for a in avail) else "listed"
                elif n_avail == 1:
                    s[src] = "partial_local" if "local" in avail and not use_remote else "partial_listed"
                    reasons[src] = ("t-6h" if avail[0] == "missing" else "t") + " window object missing in the archive listing"
                else:
                    s[src] = ("partial_local" if False else "absent") if (not use_remote and y <= 2022) else "remote_missing"
                    reasons[src] = "both window objects missing in the archive listing (source gap)"
        else:
            s["metar"] = s["aircar"] = s["sfcshp"] = "not_required"
        s["static"] = "invariant" if static_sha and static_sha == static_manifest_sha else ("unknown" if static_sha else "absent")
        s["aifs_checkpoint"] = "invariant" if ckpt_sha else "absent"
        ev = {"bg_manifest": next(iter(b)) if b else None, "era5_file": (e or {}).get("file"), "v1_inventory": str(DATASET_V1_INVENTORY) if inv else None}
        row = {"sample_id": c["sample_id"], **s, "pair_ok": s["pair_ok"], "evidence": ev, "missing_keys": ",".join(k for k in SOURCE_KEYS if k in reasons or s[k] in ("remote_missing", "partial_listed", "partial_local", "absent", "not_downloaded", "listed_regrid_required") and k not in ("aifs_background",) or (k == "aifs_background" and s[k] in ("absent",))) }
        for k, r in reasons.items():
            row[f"{k}_reason"] = r
        rows.append(row)

    manifest = attach_status(cal, rows)
    write_manifest(manifest, out_dir / "split_manifest.json")
    tbl = manifest_table(manifest)
    tbl.to_csv(out_dir / "split_manifest.csv", index=False)

    # ---- availability by year × month × phase × source
    av_rows = []
    for (y, m, ph), g in tbl.groupby(["year", "month", "phase_utc"]):
        role = ROLE_OF_YEAR[y]; n = len(g)
        r = {"year": y, "month": m, "phase_utc": ph, "role": role, "theoretical": n}
        for k in SOURCE_KEYS:
            vc = g[k].value_counts()
            r[f"{k}_registered"] = int(vc.get("ok", 0) + vc.get("listed", 0) + vc.get("listed_regrid_required", 0) + vc.get("partial_listed", 0) + vc.get("reused", 0) + vc.get("local", 0))
            r[f"{k}_readable_local"] = int(vc.get("local", 0) + vc.get("ok", 0) + vc.get("reused", 0))
            r[f"{k}_unknown"] = int(vc.get("unknown", 0))
            # R4 (Plan E): "registered" already includes local files → the old "missing" column went negative; report what is neither registered nor unknown nor not required
            r[f"{k}_not_registered"] = int(n - r[f"{k}_registered"] - r[f"{k}_unknown"] - r[f"{k}_not_required"]) if k not in ("metar", "aircar", "sfcshp") or role != "nc_train" else 0
            r[f"{k}_not_required"] = int(vc.get("not_required", 0))
        r["pairable"] = int(g["pair_ok"].sum())
        av_rows.append(r)
    av = pd.DataFrame(av_rows)
    av.to_csv(out_dir / "availability.csv", index=False)
    by_year = av.drop(columns=["month", "phase_utc"]).groupby(["year", "role"]).sum().reset_index()
    by_year.to_csv(out_dir / "availability_by_year.csv", index=False)

    # ---- missing / gaps
    miss = tbl[tbl["missing_keys"] != ""][["sample_id", "valid_utc", "year", "month", "phase_utc", "role", "missing_keys", "missing", "aifs_background", "era5_1p5", "metar", "aircar", "sfcshp"]]
    miss.to_csv(out_dir / "missing.csv", index=False)
    gap_summary = {}
    gm = tbl[tbl["missing_keys"] != ""]
    for y, g in gm.groupby("year"):
        cnt = {}
        for m in g["missing_keys"]:
            for k in filter(None, m.split(",")):
                cnt[k] = cnt.get(k, 0) + 1
        gap_summary[str(y)] = {"cycles_with_gap": int(len(g)), "by_source": cnt, "role": ROLE_OF_YEAR[y], "note": "aifs_background not_downloaded is expected for every not-yet-generated year and is not counted as a gap; see role_counts for per-source status"}
    # cross-check with the V1 availability table (2018–2023 registered evidence)
    xcheck = None
    if v1_avail.exists():
        v1 = pd.read_csv(v1_avail)
        xcheck = {}
        for y, g1 in v1.groupby("year"):
            mine = tbl[tbl["year"] == y]
            xcheck[str(int(y))] = {"v1_background_present": int(g1["background_present"].sum()), "v2_background_ok": int((mine["aifs_background"].isin(["ok", "local"])).sum()),
                                   "v1_era5_present": int(g1["era5_present"].sum()), "v2_era5_reused": int((mine["era5_1p5"] == "reused").sum()),
                                   "v1_metar_ok": int((g1.get("metar_status") == "ok").sum()) if "metar_status" in g1 else None, "v2_metar_local": int((mine["metar"] == "local").sum()),
                                   "v1_aircraft_ok": int((g1.get("aircraft_archive_status") == "ok").sum()) if "aircraft_archive_status" in g1 else None, "v2_aircar_local": int((mine["aircar"] == "local").sum()),
                                   "v1_drifter_ok": int((g1.get("drifter_archive_status") == "ok").sum()) if "drifter_archive_status" in g1 else None, "v2_sfcshp_local": int((mine["sfcshp"] == "local").sum())}
    summary = {"experiment": EXP_ID, "generated": timestamp(), "git_head": git_head(), "plan_sha": PLAN_SHA, "access_policy": POLICY_AUDIT_METADATA.describe(),
               "role_counts": manifest["summary"], "gaps": gap_summary, "local": {"aifs_inputs_shards": len(aifs_local), "aifs_inputs_years": sorted({p.parent.name for p in aifs_local.values()}),
               "background_manifests": bg_manifest_sha, "era5_1p5_files": {str(y): sorted(d) for y, d in era5_local.items()}, "era5_1p5_bytes": {str(y): sum(e["bytes"] for e in d.values()) for y, d in era5_local.items()},
               "nnja_local_objects": {s: len(d) for s, d in nnja_local.items()}, "metar_local_partitions": len(metar_local), "static_sha256": static_sha, "static_manifest_sha256": static_manifest_sha, "aifs_checkpoint_sha256": ckpt_sha,
               "aifs_checkpoint_matches_manifests": all(m.get("checkpoint_sha256") == ckpt_sha for m in [read_json(p) for _, p in [("x", ASSEMBLED_BG_MANIFEST)] if p.exists()])},
               "remote": {k: v for k, v in remote.items() if k not in ("metar_2023_ok_hours", "metar_2024_2025_ok_hours", "arco_time_set_6h", "wb2_era5_time_sets", "nnja_objects")}, "v1_cross_check": xcheck, "traffic_metadata": TRAFFIC.snapshot(),
               "remote_evidence_full": str(out_dir / "remote_evidence.json") if (out_dir / "remote_evidence.json").exists() else None,
               "notes": ["directory / object presence is not valid coverage; values were not decoded for any year", "2022–2025: listings, manifests, Zarr metadata and time coordinates only",
                         "ERA5 1.5° 2024–2025 exists only as ARCO 0.25° (listed_regrid_required): the 2023 first-order conservative regrid must be validated for those years before use",
                         "METAR 2024–2025: the WB2/MADIS hourly layout ends 2024-01-01T00; no alternative source assessed in this round (UNKNOWN)"]}
    atomic_json(out_dir / "availability_summary.json", summary)
    return {"summary": summary, "availability": av, "by_year": by_year, "manifest_summary": manifest["summary"]}
