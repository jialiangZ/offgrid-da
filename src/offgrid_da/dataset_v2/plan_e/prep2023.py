"""D5.3 — isolated preparation of 2023 (primary_test): materials only, scoring sealed.

What is produced (all under ``<run>/prep2023/``, never through a general training / evaluation entry):
  backgrounds/   AIFS +6 h for all 1,460 cycles (same unmodified chain, same R3 piece verification, structural checks only — no
                 background-vs-target error, no innovation statistics, no model output, no ranking, no selection by weather)
  era5_identity  the four local ``era5_240_2023_*`` shards validated against the WB2 contract (dims, daily time axis, grid, levels,
                 finite boundaries), sha-recorded, provenance (ARCO first-order conservative regrid validated on 2022) and grid equality
                 with the 2017–2022 shards
  metar_cache/   8,760 WB2/MADIS hourly partitions (content-addressed, verified), then the unchanged V1.0.1 METAR view
                 (``dataset_v1.metar_view`` in an isolated process: own root, own cache dir, years = 2023)
  nnja/          aircar / sfcshp objects listed for 2023 (downloaded with the V1.0.1 ledgered downloader), decoded with the unchanged
                 V1.0.1 canonical decoder (venv-bufr), per-cycle views with the unchanged V1.0.1 view builder (window (t−6 h, t],
                 receipt ≤ t+30 min, dedup, IOB* rules).  Archive gaps stay gaps: nothing is repaired, back-filled or substituted.
  tables/        per-cycle status (1,460), main table, complete / non-complete / complete-without-ACARS subsets, seasonal / monthly /
                 phase summaries, double-column source status (D4 listing vs this preparation), anchor check
  SEALED.json    closes the entry: the ``prep2023`` command refuses to run afterwards; negative tests prove the default sealing.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from . import months as M, era5 as E5, verify as V, compare as CMP
from .binding import Binding

YEAR = 2023
P23 = C.RUN_DIR / "prep2023"
V1ROOT = P23 / "v1root"
NNJA_RAW = P23 / "nnja"
METAR_CACHE = P23 / "metar_cache"
REMOTE_EVIDENCE = C.CPLUS_RUN / "audit/remote_evidence.json"
ENV1 = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONPATH": str(C.ROOT / "src")}


def env2023() -> dict:
    # only the two pre-existing V1 root redirects are used; no V1 source file is touched (their sha is part of the obs_time / V1 view signatures)
    return {**os.environ, **ENV1, "OFFGRID_DA_DATASET_V1_ROOT": str(V1ROOT), "OFFGRID_DA_NNJA_RAW": str(NNJA_RAW)}


def sealed() -> bool:
    return (P23 / "SEALED.json").exists()


def require_open() -> None:
    """Temporary authorisation exists only while a ``prep2023`` invocation is running (OPEN marker written by the CLI, removed on any exit)."""
    if sealed():
        raise PermissionError("prep2023 is SEALED — the preparation entry is closed (default sealing); nothing can be materialised here any more")
    if not (P23 / "OPEN").exists():
        raise PermissionError("prep2023 entry is closed — run only through `prep2023 --i-accept-prep-only` (temporary authorisation)")


def ensure_v1root() -> dict:
    """Create the isolated V1.0.1 code-reuse root with a COMPLETE storage marker: every V1 entry reused here (``raw.run_download``,
    ``decode.run``, ``views.run`` and the metar-view subprocess) calls ``dataset_v1.storage.guard``, which refuses a marker whose
    ``st_dev`` differs from the device the root sits on (a marker without ``st_dev`` is refused as well)."""
    from offgrid_da.dataset_v1.storage import device_of
    V1ROOT.mkdir(parents=True, exist_ok=True)
    d = device_of(V1ROOT)
    C.atomic_json(V1ROOT / ".storage_device", {"root": str(V1ROOT), "resolved": d["resolved"], "st_dev": d["st_dev"], "source": d.get("source"), "mount": d.get("mount"),
                                                 "purpose": "prep2023 isolated V1.0.1 code reuse — materials only; never the frozen V1.0.1 tree", "at": C.timestamp(), "git_head": C.git_head()})
    return d


def v1_boundary_raw(stream: str) -> Path:
    """The 2022-12-31T18Z boundary object in the frozen V1 archive (read-only source of a hard link; never modified).  The first 2023
    cycle (window (t−6 h, t]) needs it exactly as V1 needed 2017-12-31T18Z for 2018-01-01T00Z."""
    from offgrid_da.dataset_v1.common import RAW_NNJA as V1_RAW
    return V1_RAW / stream / "2022/12" / f"gdas.20221231.t18z.{stream}.bufr_d.nr"


# ---------------------------------------------------------------------------------------------- backgrounds
def backgrounds(gpu_index: int = 3) -> dict:
    require_open()
    """Monthly: download frames (Jan reuses the local 2022-12-31 12/18 UTC pair) → chain → R3 verify (quarantine + rebuild) → structural
    checks → month manifest → prune.  No replay-vs-target, no scoring."""
    from ..pilot import structural_checks
    cal = C.active_calendar(); results = []
    for m in range(1, 13):
        key = C.month_key(YEAR, m); md = M.month_dir(YEAR, m, "primary_test"); md.mkdir(parents=True, exist_ok=True)
        if (md / "PUBLISHED").exists() and C.read_json(md / "manifest.json").get("status") == "published":
            results.append({"month": key, "status": "published"}); continue
        C.check_budget(planned_transfer_bytes=0)
        if m == 1:
            E5.ensure_year(YEAR)
            tail = C.AIFS_EXP / "data/bg_aifs_2022/state_20230101T00.npz"                   # R6: the 2023-01-01T00 state already exists (2022 run) — reuse, do not regenerate
            dst = md / "raw/state_20230101T00.npz"; dst.parent.mkdir(parents=True, exist_ok=True)
            if tail.exists() and not dst.exists():
                os.link(tail, dst)
        dl = M.download(YEAR, m, M.DOWNLOAD_WORKERS, role="primary_test")
        gpu = M.wait_for_gpu(gpu_index)
        gen = M.generate(YEAR, m, gpu, role="primary_test")
        pl = M.plan(YEAR, m, role="primary_test")
        ver = V.verify_month_pieces(md, pl["sample_ids"], quarantine=C.RUN_DIR / "quarantine")
        if ver["bad_pieces"]:
            M.generate(YEAR, m, gpu, subset_stamps=[b["stamp"] for b in ver["bad_pieces"]], role="primary_test")
            ver = V.verify_month_pieces(md, pl["sample_ids"], quarantine=C.RUN_DIR / "quarantine")
        if not ver["ok"]:
            (md / "FAILED").write_text(f"{C.timestamp()} verify failed {json.dumps(ver['sets'])[:300]}\n")
            raise RuntimeError(f"{key}: piece verification failed — 2023 backgrounds incomplete (not sealed-ready)")
        # structural checks on every piece (finite / grid / pressure / units / poles / seam) — no target comparison
        led = C.read_json(md / "raw/sha.json"); bad_struct = []
        bdir = md / "backgrounds"; bdir.mkdir(exist_ok=True)
        for sid in pl["sample_ids"]:
            st = C.stamp_of(pd.Timestamp(sid.replace("T", " ").replace("Z", "")))
            arr, meta = CMP.load_state(md / "raw" / f"state_{st}.npz")
            sc = structural_checks({"surface": arr[:4, None].astype(np.float32), "level": arr[4:].reshape(6, 13, 121, 240).astype(np.float32), "latitude": meta["lat"], "longitude": meta["lon"], "pressure_hpa": meta["pressure"]}, f"2023 {st}")
            if not (sc["finite"] and sc["lat_ok"] and sc["lon_ok"] and sc["pressure_ok"] and sc["units_plausible"]):
                bad_struct.append({"sample_id": sid, "checks": {k: sc[k] for k in ("finite", "lat_ok", "lon_ok", "pressure_ok", "units_plausible")}})
            dst = bdir / f"background_{st}.npz"
            if not dst.exists():
                os.link(md / "raw" / f"state_{st}.npz", dst)
        if bad_struct:
            raise RuntimeError(f"{key}: structural check failed for {len(bad_struct)} pieces: {bad_struct[:2]}")
        samples = [{"sample_id": sid, "valid_utc": pd.Timestamp(sid.replace("T", " ").replace("Z", "")).strftime("%Y-%m-%dT%H:%M:%SZ"), "file": f"background_{C.stamp_of(pd.Timestamp(sid.replace('T', ' ').replace('Z', '')))}.npz",
                    "sha256": led[f"state_{C.stamp_of(pd.Timestamp(sid.replace('T', ' ').replace('Z', '')))}.npz"]["sha256"]} for sid in pl["sample_ids"]]
        man = {"plan": {"version": C.PLAN_VERSION, "sha": C.PLAN_SHA}, "month": key, "status": "published", "published_at": C.timestamp(), "git_head": C.git_head(), "role": "primary_test", "purpose": "prep2023 — materials only, scoring sealed",
               "n_cycles": pl["n_cycles"], "per_phase": pl["per_phase"], "samples": samples, "frames": pl["frames"], "frames_sha256": {f: M.frames_ledger().get(f, {}).get("sha256") for f in pl["frames"]},
               "chain": M.chain_signature(), "download": {k: v for k, v in dl.items() if k in ("n_new", "n_linked_reused", "bytes_new", "wall_s", "retries")}, "generate": {k: v for k, v in gen.items() if k != "cmd"},
               "verify": {"sets": ver["sets"], "n_pieces_ok": ver["n_pieces_ok"], "bad_pieces_handled": ver["bad_pieces"]}, "structural_checks": "all pieces finite / grid / pressure / units plausible"}
        tmp = md / "manifest.json.tmp"; tmp.write_text(json.dumps(man, indent=1, default=C._json_default) + "\n"); os.replace(tmp, md / "manifest.json")
        (md / "PUBLISHED").write_text(C.timestamp() + "\n")
        pr = M.prune(YEAR, m, role="primary_test")
        results.append({"month": key, "status": "published", "n": pl["n_cycles"], "download_GiB": round(dl["bytes_new"] / 2 ** 30, 2), "generate_s": gen["wall_s"], "pruned_GiB": round(pr["freed_bytes"] / 2 ** 30, 2)})
        C.storage_checkpoint(stage="D5.3-backgrounds", month=key)
    # annual manifest
    samples = []
    for m in range(1, 13):
        man = C.read_json(M.month_dir(YEAR, m, "primary_test") / "manifest.json"); samples += man["samples"]
    samples.sort(key=lambda s: s["valid_utc"])
    ids = [s["sample_id"] for s in samples]; exp = [c["sample_id"] for c in cal["cycles"] if c["year"] == YEAR]
    out = {"status": "published" if ids == exp and len(ids) == 1460 else "incomplete", "year": YEAR, "n": len(ids), "per_phase": {str(h): sum(1 for s in samples if s["valid_utc"][11:13] == f"{h:02d}") for h in (0, 6, 12, 18)},
           "samples": samples, "chain": M.chain_signature(), "purpose": "prep2023 materials only", "months": results}
    C.atomic_json(P23 / "backgrounds_manifest.json", out); C.ledger_add("publish", stage="D5.3-backgrounds-annual", objects=len(ids), status=out["status"])
    return out


# ---------------------------------------------------------------------------------------------- ERA5 identity
def era5_identity() -> dict:
    """Contract of the four 2023 shards against the 2022 WB2 shards: identical shapes / levels / variables / daily time axis and a grid equal
    within 1e-9° (strict float equality is meaningless for coordinates produced by different generators: the ARCO-regridded 2023 lat / lon differ
    from the 2022 WB2 values by ≤ 5.7e-14).  The maximum absolute differences are recorded next to the verdict."""
    mod = E5.prep_module(); rep = E5.ensure_year(YEAR)                            # validates the 4 local shards, records sha, no download (2017+ reuse)
    prov_p = C.ERA5_ARCHES_DIR.parent / "prepare_2023_report.json"; prov = C.read_json(prov_p) if prov_p.exists() else None
    import xarray as xr
    contract = {}; GRID_ATOL = 1e-9
    ref = C.ERA5_ARCHES_DIR / "era5_240_2022_0h.nc"
    with xr.open_dataset(str(ref)) as r:
        ref_grid = {"latitude": r["latitude"].values, "longitude": r["longitude"].values, "level": r["level"].values, "vars": sorted(r.data_vars)}
    for h in (0, 6, 12, 18):
        p = E5.files_of_year(YEAR)[h]
        with xr.open_dataset(str(p)) as ds:
            dlat = float(np.max(np.abs(ds["latitude"].values - ref_grid["latitude"]))) if ds["latitude"].shape == ref_grid["latitude"].shape else None
            dlon = float(np.max(np.abs(ds["longitude"].values - ref_grid["longitude"]))) if ds["longitude"].shape == ref_grid["longitude"].shape else None
            contract[str(h)] = {"lat_equal_2022": dlat is not None and dlat <= GRID_ATOL, "lon_equal_2022": dlon is not None and dlon <= GRID_ATOL, "grid_atol_deg": GRID_ATOL,
                                "max_abs_dlat_deg": dlat, "max_abs_dlon_deg": dlon,
                                "level_equal_2022": bool(np.array_equal(ds["level"].values, ref_grid["level"])), "vars_equal_2022": sorted(ds.data_vars) == ref_grid["vars"],
                                "n_times": int(ds.sizes["time"]), "attrs": {k: str(v)[:120] for k, v in ds.attrs.items()}}
    ok = all(all(v[k] for k in ("lat_equal_2022", "lon_equal_2022", "level_equal_2022", "vars_equal_2022")) and v["n_times"] in (365, 366) for v in contract.values())
    doc = {"generated": C.timestamp(), "files": rep["files"], "contract_vs_2022": contract, "contract_ok": ok, "contract_rule": "shapes / levels / variables exact; latitude / longitude equal within 1e-9°; 365 or 366 daily steps per shard",
           "grid_max_abs_diff_deg": {"lat": max(v["max_abs_dlat_deg"] for v in contract.values() if v["max_abs_dlat_deg"] is not None), "lon": max(v["max_abs_dlon_deg"] for v in contract.values() if v["max_abs_dlon_deg"] is not None)} if ok else None,
           "provenance": {"report": str(prov_p), "source": (prov or {}).get("source"), "purpose": (prov or {}).get("purpose"), "notes": (prov or {}).get("notes")},
           "identity": "ARCO-ERA5 0.25° first-order conservative regrid onto the WB2 240×121 grid, validated against the WB2 2022 shards on 2026-12-12 (prepare_era5_2023_arco.py); identity established → accepted; not isolated",
           "rule": "ERA5 targets are materialised read-only (no copy); no background-vs-target error is computed in this preparation"}
    C.atomic_json(P23 / "era5_identity.json", doc); return doc


# ---------------------------------------------------------------------------------------------- METAR
def metar_fetch(workers: int = 4) -> dict:
    """Fetch every hourly WB2/MADIS partition of 2022-12-31 17Z … 2023-12-31 18Z (the H6 history of all 2023 cycles) into the isolated
    content-addressed cache, with the V1 verification (sha, parquet readable, timeObs span)."""
    from offgrid_da.obs_time import metar_fetch as MF, metar_timeline as mt
    mt.CACHE_DIR = METAR_CACHE; METAR_CACHE.mkdir(parents=True, exist_ok=True)
    stamps = list(pd.date_range("2022-12-31 17:00", "2023-12-31 18:00", freq="h"))
    led_p = P23 / "metar_fetch_ledger.jsonl"; done = {}
    if led_p.exists():
        for l in led_p.read_text().splitlines():
            e = json.loads(l); done[e["key"]] = e
    todo = [s for s in stamps if not (METAR_CACHE / mt.partition_key(s)).exists()]
    C.check_budget(planned_transfer_bytes=int(len(todo) * 0.3 * 2 ** 20))
    t0 = time.time(); recs = []
    with ThreadPoolExecutor(max_workers=workers) as ex, led_p.open("a") as f:
        for r in ex.map(MF.fetch_one, todo):
            recs.append(r); f.write(json.dumps(r, default=C._json_default) + "\n")
    bad = [r for r in recs if r.get("status") not in ("fetched", "cached")]
    fetched_bytes = int(sum(r.get("downloaded_bytes", 0) for r in recs))
    C.ledger_add("download", stage="D5.3-metar", kind="wb2_metar_hourly_partition", bytes=fetched_bytes, wall_s=round(time.time() - t0, 1), parallelism=f"{workers} workers", cache="cold", objects=len(recs), retries=0)
    summ = {"generated": C.timestamp(), "stamps": len(stamps), "fetched_this_run": sum(1 for r in recs if r["status"] == "fetched"), "cached_before": len(stamps) - len(todo), "bytes_this_run": fetched_bytes,
            "problems": bad[:20], "n_problems": len(bad), "all_present": all((METAR_CACHE / mt.partition_key(s)).exists() for s in stamps), "wall_s": round(time.time() - t0, 1)}
    C.atomic_json(P23 / "metar_fetch_summary.json", summ); return summ


def metar_view(workers: int = 4) -> dict:
    """Unchanged V1.0.1 METAR view builder (``metar_view._worker`` = ``build_cycle`` + npz write) in an ISOLATED SUBPROCESS whose
    ``OFFGRID_DA_DATASET_V1_ROOT`` is the prep2023 root (so ``CYCLES``/``METAR_DIR`` never point at the frozen V1.0.1 tree) and whose
    METAR partition cache is the isolated 2023 cache (module attribute set in that process; a thread pool shares it — a spawn pool
    would not).  The manifest is written in the same format as ``metar_view.run``.  No V1 source file is modified."""
    code = f"""
import json, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from offgrid_da.obs_time import metar_timeline as mt
from offgrid_da.dataset_v1 import metar_view as MV
from offgrid_da.dataset_v1.common import storage_guard, OUT
import offgrid_da.dataset_v2.plan_e.common as C
assert str(OUT) == {str(V1ROOT)!r}, ('isolated root mismatch', OUT)
mt.CACHE_DIR = C.Path({str(METAR_CACHE)!r}); storage_guard()
sig = MV.signature(); t0 = time.time()
days = sorted({{pd.Timestamp(c["valid_utc"].replace("Z", "")).normalize() for c in C.active_calendar()["cycles"] if c["year"] == {YEAR}}})
missing = mt.missing_partitions([s for d in days for c in pd.date_range(d, periods=4, freq="6h") for s in mt.history_stamps(c, MV.WINDOW_H)])
rows = []; station_roles = {{}}; n = 0
with ThreadPoolExecutor(max_workers={workers}) as ex:
    for s_, r, st in ex.map(lambda d: MV._worker(d, sig), [d.isoformat() for d in days]):
        assert s_ == sig; rows.extend(r)
        for k, v in st.items():
            station_roles.setdefault(k, set()).add(v)
        n += 1
        if n % 100 == 0: print(f"metar view 2023: {{n}}/{{len(days)}} days {{time.time() - t0:.0f}}s", flush=True)
rows.sort(key=lambda r: r["valid"])
built = [r for r in rows if r["status"] == "ok"]; problems = [r for r in rows if r["status"] not in ("ok", "cached")]
sdf = pd.DataFrame([{{"station": k, "roles": "|".join(sorted(v)), "role": sorted(v)[0] if len(v) == 1 else "mixed"}} for k, v in station_roles.items()])
MV.METAR_DIR.mkdir(parents=True, exist_ok=True); sdf.to_csv(MV.METAR_DIR / "stations.csv", index=False)
man = {{"generated": C.timestamp(), "git_head": C.git_head(), "signature": sig, "schema": MV.SCHEMA_VERSION, "window_h": MV.WINDOW_H, "latency_min": MV.LATENCY_MIN, "years": [{YEAR}],
       "cycles_expected": len(days) * 4, "cycles_built_this_run": len(built), "cycles_cached": sum(1 for r in rows if r["status"] == "cached"), "problems": problems,
       "missing_partitions": [m.isoformat() for m in missing], "elapsed_seconds": round(time.time() - t0, 1), "bytes_this_run": int(sum(r.get("bytes", 0) for r in built)),
       "alias_excluded_from_input": sorted(MV.load_exclusion()[0]), "stations": {{"n": int(len(sdf)), "n_context": int((sdf.role == "context").sum()), "n_heldout": int((sdf.role == "heldout").sum()), "n_mixed": int((sdf.role == "mixed").sum())}},
       "visibility": "timeObs in (t-W, t], timeReceived <= t+30 min; latest per (station, variable, hourly bin); first transmission wins; split station_role 20%/seed 42; aliases excluded at view level (flag)",
       "sealed": "prep2023 — materials only, scoring sealed", "runner": "plan_e.prep2023.metar_view (unchanged metar_view._worker in an isolated subprocess, in-process cache-dir redirection)", "isolated_root": str(OUT)}}
C.atomic_json(MV.METAR_DIR / "manifest.json", {{**man, "cycles_detail": built}})
print("PREP2023_METAR_VIEW_DONE", json.dumps({{"built": len(built), "problems": len(problems), "missing_partitions": len(missing), "root": str(OUT)}}))
"""
    ensure_v1root()
    log = C.RUN_DIR / "logs/prep2023_metar_view.log"
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} metar_view 2023 (isolated subprocess, workers={workers})\n"); f.flush()
        p = subprocess.run([str(C.REPO_PY), "-c", code], cwd=str(C.ROOT), env=env2023(), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0 or "PREP2023_METAR_VIEW_DONE" not in log.read_text(errors="replace").split("### ")[-1]:
        raise RuntimeError(f"metar_view failed rc={p.returncode}; see {log}")
    man = C.read_json(V1ROOT / "cycles/metar/manifest.json")
    C.ledger_add("note", stage="D5.3-metar-view", cycles=man["cycles_built_this_run"], problems=len(man["problems"]), signature=man["signature"][:16], isolated_root=str(V1ROOT))
    return man


# ---------------------------------------------------------------------------------------------- NNJA
def nnja_inventory() -> dict:
    ensure_v1root()
    ev = C.read_json(REMOTE_EVIDENCE); inv = {"generated": C.timestamp(), "git_head": C.git_head(), "bucket": "https://noaa-reanalyses-pds.s3.amazonaws.com", "prefix": "observations/reanalysis/conv/convbufr",
                                              "license": "NOAA/NCEP NNJA public domain", "method": "objects from the 2026-12-20 ListObjectsV2 listing (C+ remote_evidence.json); boundary object 2022-12-31T18Z is local (V1 archive)",
                                              "streams": {}}
    for stream in ("aircar", "sfcshp"):
        objs = ev["nnja_objects"][stream]["2023"]; rows = []
        for k, (b, lm) in objs.items():
            import re
            m = re.search(r"gdas\.(\d{8})\.t(\d{2})z\.", k); cyc = f"{m.group(1)}t{m.group(2)}z"
            rows.append({"key": k, "cycle": cyc, "bytes": int(b), "last_modified": lm})
        rows.sort(key=lambda o: o["cycle"])
        bp = v1_boundary_raw(stream)
        if not bp.exists():
            raise FileNotFoundError(f"V1 boundary object missing: {bp}")                           # the first 2023 cycle cannot be covered without it
        # ``bytes`` is required by the unchanged V1 decoder (``decode.groups`` includes the boundary group only when it is set), so that the
        # 2022-12-31T18Z object is decoded into the isolated canonical store and the 2023-01-01T00Z view is complete (as V1 did for 2018)
        inv["streams"][stream] = {"years": {"2023": {"objects": rows, "cycles_present": len(rows), "missing_cycles": []}}, "boundary": {"key": f"observations/reanalysis/conv/convbufr/{stream}/2022/12/gdas.20221231.t18z.{stream}.bufr_d.nr", "cycle": "20221231t18z", "bytes": int(bp.stat().st_size), "local_path": str(bp)}}
    C.atomic_json(V1ROOT / "raw/inventory.json", inv); return inv


def link_boundary_objects() -> dict:
    """Hard-link the two V1 boundary objects into the isolated NNJA raw dir (read-only source; same HDD file system) so the unchanged V1
    downloader records them as verified_existing — no network, no copy.  A different file system falls back to a byte copy."""
    import shutil
    out = {}
    for stream in ("aircar", "sfcshp"):
        name = f"gdas.20221231.t18z.{stream}.bufr_d.nr"; src = v1_boundary_raw(stream); dst = NNJA_RAW / stream / "2022/12" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        how = "present"
        if src.exists() and not dst.exists():
            try:
                os.link(src, dst); how = "hard_link"
            except OSError:
                shutil.copyfile(src, dst); how = "copy"
        out[stream] = {"present": dst.exists(), "how": how, "bytes": dst.stat().st_size if dst.exists() else None}
    return out


def nnja_download(workers: int = 4) -> dict:
    """Unchanged V1.0.1 ledgered downloader (plan = the 2023 listing + the local 2022-12-31T18Z boundary object) in an isolated process."""
    code = ("import json, os; from offgrid_da.dataset_v1 import raw as R; from offgrid_da.dataset_v1.common import raw_path; "
            "inv = json.load(open(%r)); plan = []\n"
            "for stream in ('aircar', 'sfcshp'):\n"
            "    b = inv['streams'][stream]['boundary']; bp = raw_path(stream, '20221231T18')\n"
            "    plan.append({'stream': stream, 'key': b['key'], 'cycle': b['cycle'], 'bytes': os.path.getsize(str(bp)), 'role': 'boundary', 'path': str(bp)})\n"
            "    for o in inv['streams'][stream]['years']['2023']['objects']:\n"
            "        plan.append({'stream': stream, 'key': o['key'], 'cycle': o['cycle'], 'bytes': o['bytes'], 'last_modified': o['last_modified'], 'role': 'canonical', 'path': str(raw_path(stream, o['cycle']))})\n"
            "s = R.run_download(workers=%d, plan=plan); v = R.verify(workers=8); print(json.dumps({'download': {k: v for k, v in s.items() if k != 'failures'}, 'verify_ok': v['ok'], 'n_bad': len(v.get('bad', []))}))") % (str(V1ROOT / "raw/inventory.json"), workers)
    linked = link_boundary_objects()
    for stream, r in linked.items():
        if not r["present"]:
            raise FileNotFoundError(f"boundary object for {stream} not materialised in {NNJA_RAW}")
    log = C.RUN_DIR / "logs/prep2023_nnja_download.log"
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} nnja download 2023\n"); f.flush(); p = subprocess.run([str(C.REPO_PY), "-c", code], cwd=str(C.ROOT), env=env2023(), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"nnja download failed rc={p.returncode}; see {log}")
    summ = C.read_json(V1ROOT / "raw/ledger_summary.json"); ver = C.read_json(V1ROOT / "raw/verify.json")
    C.ledger_add("download", stage="D5.3-nnja", kind="nnja_bufr_object", bytes=int(summ.get("network_bytes_this_run", 0) or 0), wall_s=summ.get("elapsed_seconds"), parallelism=f"{workers} workers", cache="cold",
                 objects=summ.get("fetched_this_run"), retries=len(summ.get("failures", [])))
    return {"summary": {k: v for k, v in summ.items() if k != "failures"}, "verify_ok": ver.get("ok"), "n_bad": len(ver.get("bad", []))}


def nnja_decode(workers: int = 4) -> dict:
    """Unchanged V1.0.1 canonical decoder (venv-bufr) in an isolated process with years = 2023."""
    log = C.RUN_DIR / "logs/prep2023_nnja_decode.log"
    code = "import offgrid_da.dataset_v1.decode as d; d.YEARS = (2023,); r = d.run(follow=True, workers=%d); print(r)" % workers     # in-process year selection; fork-based pool inherits it
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} nnja decode 2023 (venv-bufr, workers={workers})\n"); f.flush()
        p = subprocess.run([str(C.BUFR_VENV_PY), "-c", code], cwd=str(C.ROOT), env=env2023(), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"decode failed rc={p.returncode}; see {log}")
    C.ledger_add("note", stage="D5.3-nnja-decode", workers=workers)
    return C.read_json(V1ROOT / "canonical/summary.json") if (V1ROOT / "canonical/summary.json").exists() else {"status": "no summary"}


def nnja_views(workers: int = 4) -> dict:
    code = "from offgrid_da.dataset_v1 import views; import json; o = views.run(years=(2023,), workers=%d); print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'params'} for k, v in o.items()}))" % workers
    log = C.RUN_DIR / "logs/prep2023_nnja_views.log"
    with log.open("a") as f:
        f.write(f"\n### {C.timestamp()} nnja views 2023\n"); f.flush(); p = subprocess.run([str(C.REPO_PY), "-c", code], cwd=str(C.ROOT), env=env2023(), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"views failed rc={p.returncode}; see {log}")
    return {s: C.read_json(V1ROOT / "cycles" / s / "manifest.json") for s in ("aircraft", "drifter")}


# ---------------------------------------------------------------------------------------------- tables
def _funnel(path: Path) -> dict:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=True) as z:
        if "funnel" not in z.files:
            return {}
        return json.loads(str(z["funnel"]))


def tables() -> dict:
    from ..audit import nnja_cycle_of_key
    cal = C.active_calendar(); cycles = [c for c in cal["cycles"] if c["year"] == YEAR]
    bg = {s["sample_id"]: s for s in C.read_json(P23 / "backgrounds_manifest.json")["samples"]}
    ev = C.read_json(REMOTE_EVIDENCE); listed = {s: {nnja_cycle_of_key(k) for k in ev["nnja_objects"][s]["2023"]} for s in ("aircar", "sfcshp")}     # cycle strings 'YYYYMMDDtHHz'
    ledger = {}
    lp = V1ROOT / "raw/ledger.jsonl"
    if lp.exists():
        for l in lp.read_text().splitlines():
            e = json.loads(l); ledger[e["key"]] = e
    ti = E5.time_index(YEAR)
    mm = C.read_json(V1ROOT / "cycles/metar/manifest.json") if (V1ROOT / "cycles/metar/manifest.json").exists() else {}
    def _naive(iso: str) -> str:                                                                                              # view rows carry tz-aware 'valid'; cycles are naive UTC
        t = pd.Timestamp(iso); return (t.tz_convert(None) if t.tzinfo is not None else t).isoformat()
    metar_detail = {_naive(r["valid"]): r for r in mm.get("cycles_detail", [])}
    rows = []
    for c in cycles:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); sid = c["sample_id"]; ends = [v - pd.Timedelta(hours=6), v]
        r = {"sample_id": sid, "valid_utc": c["valid_utc"], "year": YEAR, "month": v.month, "phase_utc": v.hour, "season": {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[v.month]}
        bgp = M.month_dir(YEAR, v.month, "primary_test") / "backgrounds" / bg[sid]["file"] if sid in bg else None     # published pieces live under prep2023/months/<month>/backgrounds (R3-verified at publish; sha in the manifest)
        r["background_present"] = bgp is not None and bgp.exists() and bgp.stat().st_size > 0; r["background_sha256"] = bg.get(sid, {}).get("sha256")
        r["era5_present"] = v in ti.get(v.hour, set())
        mv = V1ROOT / "cycles/metar/2023" / f"{C.stamp_of(v)}.npz"; f = _funnel(mv); md = metar_detail.get(v.isoformat(), {})
        r["metar_view_present"] = mv.exists(); r["metar_status"] = md.get("status") or ("present" if mv.exists() else "missing"); r["metar_records"] = md.get("records"); r["metar_tokens"] = md.get("tokens"); r["metar_heldout"] = md.get("heldout")
        r["metar_missing_reason"] = "ok" if mv.exists() else ("source partitions missing" if md.get("status") == "missing partitions" else "view not built")
        for src in ("aircraft", "drifter"):
            stream = {"aircraft": "aircar", "drifter": "sfcshp"}[src]
            cyc = lambda e: f"{e:%Y%m%d}t{e.hour:02d}z"                                                                    # same format as nnja_cycle_of_key
            arch = [cyc(e) in listed[stream] or (e.year == 2022) for e in ends]                                            # the 2022 boundary object is local, not in the 2023 listing
            r[f"{src}_d4_listing"] = "complete" if all(arch) else ("partial" if any(arch) else "fully_missing")
            r[f"{src}_download_status"] = None
            dl = [any(k.endswith(f"gdas.{e:%Y%m%d}.t{e.hour:02d}z.{stream}.bufr_d.nr") and ledger.get(k, {}).get("status") not in (None, "failed") for k in ledger) or (e.year == 2022) for e in ends]
            r[f"{src}_download"] = "complete" if all(dl) else ("partial" if any(dl) else "none"); r[f"{src}_download_status"] = r[f"{src}_download"]
            vp = V1ROOT / "cycles" / src / "2023" / f"{C.stamp_of(v)}.npz"; fv = _funnel(vp)
            r[f"{src}_view_status"] = fv.get("status") or ("present" if vp.exists() else "not_built")
            r[f"{src}_tokens"] = fv.get("n_tokens"); r[f"{src}_records"] = fv.get("n_raw_rows")
            r[f"{src}_missing_reason"] = ("ok" if fv.get("status") == "ok" else ("archive_gap" if fv.get("status") in ("partial_archive", "archive_missing") else (fv.get("status") or "not_built")))
        r["source_gap_aircar"] = r["aircraft_d4_listing"] != "complete"                     # archive gap = absent from the listing (source), never a transfer / decode problem
        r["transfer_or_decode_failure_aircar"] = bool(r["aircraft_d4_listing"] == "complete" and (r["aircraft_download"] != "complete" or r["aircraft_view_status"] not in ("ok",)))
        r["transfer_or_decode_failure_drifter"] = bool(r["drifter_d4_listing"] == "complete" and (r["drifter_download"] != "complete" or r["drifter_view_status"] not in ("ok",)))
        r["complete"] = bool(r["background_present"] and r["era5_present"] and r["metar_view_present"] and r["aircraft_view_status"] == "ok" and r["drifter_view_status"] == "ok")
        r["complete_without_acars"] = bool(r["background_present"] and r["era5_present"] and r["metar_view_present"] and r["drifter_view_status"] == "ok")
        r["non_complete"] = not r["complete"]
        r["missing_reasons"] = "; ".join(f"{k}={r[k]}" for k in ("metar_missing_reason", "aircraft_missing_reason", "drifter_missing_reason") if r[k] != "ok") + ("" if r["background_present"] else "; background=missing") + ("" if r["era5_present"] else "; era5=missing")
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("sample_id"); T = P23 / "tables"; T.mkdir(parents=True, exist_ok=True)
    df.to_csv(T / "cycles_2023_status.csv", index=False)
    main_ids = df["sample_id"].tolist(); comp = df[df["complete"]]["sample_id"].tolist(); nonc = df[df["non_complete"]]["sample_id"].tolist(); cwa = df[df["complete_without_acars"]]["sample_id"].tolist()
    C.atomic_json(T / "subsets.json", {"main": {"n": len(main_ids), "ids": main_ids}, "complete": {"n": len(comp), "ids": comp}, "non_complete": {"n": len(nonc), "ids": nonc}, "complete_without_acars": {"n": len(cwa), "ids": cwa},
                                        "note": "full-year 1,460 is the primary table; complete / non-complete strata are secondary; the ACARS-masked complete group is reserved for a future same-cycle controlled comparison; no cross-season attribution"})
    for keys, name in ((["season"], "by_season"), (["month"], "by_month"), (["phase_utc"], "by_phase"), (["season", "phase_utc"], "by_season_phase")):
        g = df.groupby(keys).agg(theoretical=("sample_id", "size"), complete=("complete", "sum"), complete_without_acars=("complete_without_acars", "sum"), background=("background_present", "sum"), era5=("era5_present", "sum"), metar_view=("metar_view_present", "sum"),
                                 aircraft_view_ok=("aircraft_view_status", lambda s: int((s == "ok").sum())), drifter_view_ok=("drifter_view_status", lambda s: int((s == "ok").sum())), aircraft_archive_gap=("aircraft_missing_reason", lambda s: int((s == "archive_gap").sum()))).reset_index()
        g.to_csv(T / f"{name}.csv", index=False)
    # anchor vs the D4 listing and double-column source status
    a23 = df[df["aircraft_d4_listing"] != "complete"]; anchor = {"d4_objects_listed": 1100, "d4_complete_cycles": int((df["aircraft_d4_listing"] == "complete").sum()), "d4_partial": int((df["aircraft_d4_listing"] == "partial").sum()), "d4_fully_missing": int((df["aircraft_d4_listing"] == "fully_missing").sum()),
             "d4_non_complete": int(len(a23)), "d4_fully_missing_apr_jun": int(((df["aircraft_d4_listing"] == "fully_missing") & df["month"].isin([4, 5, 6])).sum()),
             "now_complete_cycles": int((df["aircraft_download"] == "complete").sum()), "now_partial": int((df["aircraft_download"] == "partial").sum()), "now_fully_missing": int((df["aircraft_download"] == "none").sum()),
             "view_ok": int((df["aircraft_view_status"] == "ok").sum()), "view_partial_archive": int((df["aircraft_view_status"] == "partial_archive").sum()), "view_archive_missing": int((df["aircraft_view_status"] == "archive_missing").sum()),
             "view_other": int((~df["aircraft_view_status"].isin(["ok", "partial_archive", "archive_missing"])).sum()),
             "matches_plan_anchor": bool((df["aircraft_d4_listing"] == "complete").sum() == 1095 and (df["aircraft_d4_listing"] == "partial").sum() == 10 and (df["aircraft_d4_listing"] == "fully_missing").sum() == 355 and ((df["aircraft_d4_listing"] == "fully_missing") & df["month"].isin([4, 5, 6])).sum() == 349),
             "rule": "archive gaps are source gaps (objects absent from the S3 listing); they are not business stoppages; download failures / undecoded / unverifiable sources are recorded separately and never masquerade as archive gaps"}
    summary = {"generated": C.timestamp(), "git_head": C.git_head(), "year": YEAR, "theoretical": len(df), "complete": len(comp), "non_complete": len(nonc), "complete_without_acars": len(cwa),
               "source_gap_aircar_cycles": int(df["source_gap_aircar"].sum()), "transfer_or_decode_failure_cycles": {"aircar": int(df["transfer_or_decode_failure_aircar"].sum()), "drifter": int(df["transfer_or_decode_failure_drifter"].sum()),
               "note": "transfer / decode / verification failures are counted here and never masquerade as source gaps; the historical listing 1,095 complete / 10 partial / 355 fully missing is kept as the anchor"},
               "entry_open_marker_present": (P23 / "OPEN").exists(),
               "backgrounds": int(df["background_present"].sum()), "era5": int(df["era5_present"].sum()), "metar_view": int(df["metar_view_present"].sum()), "aircraft_view_ok": int((df["aircraft_view_status"] == "ok").sum()), "drifter_view_ok": int((df["drifter_view_status"] == "ok").sum()),
               "aircraft_missing_reasons": df["aircraft_missing_reason"].value_counts().to_dict(), "drifter_missing_reasons": df["drifter_missing_reason"].value_counts().to_dict(), "metar_missing_reasons": df["metar_missing_reason"].value_counts().to_dict(),
               "anchor_2023_aircar": anchor, "scoring_sealed": True, "no_error_metrics_computed": True}
    C.atomic_json(T / "summary_2023.json", summary)
    return summary


def seal() -> dict:
    T = P23 / "tables"; files = {str(p.relative_to(P23)): C.sha256_file(p) for p in sorted(T.glob("*")) + sorted(P23.glob("*.json"))}
    doc = {"sealed_at": C.timestamp(), "git_head": C.git_head(), "plan_sha": C.PLAN_SHA, "purpose": "prep2023 materials only — scoring sealed; the preparation entry is closed",
           "files": files, "rule": "no background-vs-target error, no innovation statistics, no model outputs, no ranking, no selection by weather; no access through general training / evaluation entries"}
    C.atomic_json(P23 / "SEALED.json", doc); C.ledger_add("note", stage="D5.3-sealed", files=len(files)); return doc
