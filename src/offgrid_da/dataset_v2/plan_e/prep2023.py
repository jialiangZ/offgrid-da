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
from . import binding as B
from .binding import Binding, SealedError, AuthorizationError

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


def require_open() -> dict:
    """The single preparation permit (``binding.prep_permit``): every materialisation / decode / view / table sub-entry of D5.3 requires a
    live temporary authorisation and refuses when sealed — closed by default, never a scoring permission.  Returns the permit status."""
    st = B.prep_permit(C.RUN_DIR)
    if st["sealed"]:
        raise SealedError("prep2023 is SEALED — the preparation entry is closed (default sealing); nothing can be materialised here any more")
    if not st["ok"]:
        raise AuthorizationError(f"prep2023 entry is closed — run only through `prep2023 --i-accept-prep-only` (temporary authorisation): {st['reason']}")
    return st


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
    require_open()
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
    require_open()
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
    require_open()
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
    require_open(); ensure_v1root()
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
    require_open()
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
    require_open()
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
    require_open()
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
    require_open()                                                                  # opens observation views (funnels) → preparation permit only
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
    # V1 metar_view.build_cycle records n_records / n_tokens_context_latest (context stations, latest per station-variable hourly bin — not the
    # H6 full-series token count) / n_heldout (heldout RECORDS, not stations); a row without counts is missing evidence (NaN), never 0
    def _count(md: dict, key: str):
        v = md.get(key); return None if not isinstance(v, int) or isinstance(v, bool) or v < 0 else int(v)

    rows = []
    for c in cycles:
        v = pd.Timestamp(c["valid_utc"].replace("Z", "")); sid = c["sample_id"]; ends = [v - pd.Timedelta(hours=6), v]
        r = {"sample_id": sid, "valid_utc": c["valid_utc"], "year": YEAR, "month": v.month, "phase_utc": v.hour, "season": {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}[v.month]}
        bgp = M.month_dir(YEAR, v.month, "primary_test") / "backgrounds" / bg[sid]["file"] if sid in bg else None     # published pieces live under prep2023/months/<month>/backgrounds (R3-verified at publish; sha in the manifest)
        r["background_present"] = bgp is not None and bgp.exists() and bgp.stat().st_size > 0; r["background_sha256"] = bg.get(sid, {}).get("sha256")
        r["era5_present"] = v in ti.get(v.hour, set())
        mv = V1ROOT / "cycles/metar/2023" / f"{C.stamp_of(v)}.npz"; f = _funnel(mv); md = metar_detail.get(v.isoformat(), {})
        r["metar_view_present"] = mv.exists(); r["metar_status"] = md.get("status") or ("present" if mv.exists() else "missing"); r["metar_records"] = _count(md, "n_records"); r["metar_tokens"] = _count(md, "n_tokens_context_latest"); r["metar_heldout"] = _count(md, "n_heldout")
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
    summary["metar_count_columns"] = {"metar_records": "manifest n_records (records in the (t-6h,t] window after QC / receipt cutoff)", "metar_tokens": "manifest n_tokens_context_latest (context stations, latest per station-variable hourly bin; NOT the H6 full-series token count)",
                                      "metar_heldout": "manifest n_heldout (heldout RECORDS, not heldout stations)", "rows_with_counts": int(df["metar_records"].notna().sum()), "rows_missing_counts": int(df["metar_records"].isna().sum())}
    C.atomic_json(T / "field_mapping.json", summary["metar_count_columns"])
    C.atomic_json(T / "summary_2023.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------- integrity (metadata only)
NUMERIC_SUFFIXES = (".npz", ".nc", ".parquet", ".npy", ".zarr", ".bufr_d.nr")
COUNT_COLS = {"metar_records": "n_records", "metar_tokens": "n_tokens_context_latest", "metar_heldout": "n_heldout"}
COUNT_SEMANTICS = {"metar_records": "manifest n_records (records in the (t-6h,t] window after QC / receipt cutoff)", "metar_tokens": "manifest n_tokens_context_latest (context stations, latest per station-variable hourly bin; NOT the H6 full-series token count)",
                   "metar_heldout": "manifest n_heldout (heldout RECORDS, not heldout stations)"}


class MetaReader:
    """Reads metadata (json / csv / jsonl / txt) and records every read; numeric artefacts are only ``stat``ed — opening one is refused."""

    def __init__(self):
        self.reads = []; self.stats = []

    def read_bytes(self, p: Path) -> bytes:
        p = Path(p)
        if p.suffix in NUMERIC_SUFFIXES or p.name.endswith(NUMERIC_SUFFIXES):
            raise PermissionError(f"numeric artefact read refused (metadata-only integrity): {p}")
        b = p.read_bytes(); self.reads.append({"path": str(p), "bytes": len(b)}); return b

    def read_json(self, p: Path):
        return json.loads(self.read_bytes(p))

    def read_csv(self, p: Path) -> pd.DataFrame:
        import io
        return pd.read_csv(io.BytesIO(self.read_bytes(p)))

    def read_jsonl(self, p: Path) -> list:
        return [json.loads(l) for l in self.read_bytes(p).decode(errors="replace").splitlines() if l.strip()]

    def sha(self, p: Path) -> str:
        import hashlib
        return hashlib.sha256(self.read_bytes(p)).hexdigest()

    def stat(self, p: Path) -> dict:
        p = Path(p)
        try:
            st = p.lstat(); self.stats.append({"path": str(p), "size": st.st_size}); return {"exists": True, "regular": p.is_file() and not p.is_symlink(), "size": st.st_size}
        except FileNotFoundError:
            self.stats.append({"path": str(p), "size": None}); return {"exists": False}


def _naive_iso(v) -> str:
    t = pd.Timestamp(v); t = t.tz_convert(None) if t.tzinfo is not None else t; return t.isoformat()


def _bool_col(d: pd.DataFrame, c: str) -> pd.Series:
    return d[c].astype(str).str.lower().map({"true": True, "false": False})


def recount(d: pd.DataFrame) -> dict:
    """Numbers that must agree between the per-cycle table, the summary, the subsets and the month / season / phase tables."""
    b = {c: _bool_col(d, c) for c in ("complete", "complete_without_acars", "non_complete", "background_present", "era5_present", "metar_view_present", "source_gap_aircar", "transfer_or_decode_failure_aircar", "transfer_or_decode_failure_drifter")}
    return {"theoretical": int(len(d)), "complete": int(b["complete"].sum()), "non_complete": int(b["non_complete"].sum()), "complete_without_acars": int(b["complete_without_acars"].sum()),
            "backgrounds": int(b["background_present"].sum()), "era5": int(b["era5_present"].sum()), "metar_view": int(b["metar_view_present"].sum()),
            "aircraft_view_ok": int((d["aircraft_view_status"] == "ok").sum()), "drifter_view_ok": int((d["drifter_view_status"] == "ok").sum()),
            "source_gap_aircar_cycles": int(b["source_gap_aircar"].sum()), "transfer_or_decode_failure": {"aircar": int(b["transfer_or_decode_failure_aircar"].sum()), "drifter": int(b["transfer_or_decode_failure_drifter"].sum())},
            "fully_missing_apr_jun": int(((d["aircraft_d4_listing"] == "fully_missing") & d["month"].isin([4, 5, 6])).sum()), "non_complete_apr_jun": int((b["non_complete"] & d["month"].isin([4, 5, 6])).sum()),
            "aircraft_status": {k: int(v) for k, v in d["aircraft_view_status"].value_counts().items()}, "drifter_status": {k: int(v) for k, v in d["drifter_view_status"].value_counts().items()},
            "aircraft_d4_listing": {k: int(v) for k, v in d["aircraft_d4_listing"].value_counts().items()}}


def _group_tables(d: pd.DataFrame) -> dict:
    out = {}
    for keys, name in ((["season"], "by_season"), (["month"], "by_month"), (["phase_utc"], "by_phase"), (["season", "phase_utc"], "by_season_phase")):
        g = d.groupby(keys).agg(theoretical=("sample_id", "size"), complete=("complete", "sum"), complete_without_acars=("complete_without_acars", "sum"), background=("background_present", "sum"), era5=("era5_present", "sum"), metar_view=("metar_view_present", "sum"),
                                aircraft_view_ok=("aircraft_view_status", lambda s: int((s == "ok").sum())), drifter_view_ok=("drifter_view_status", lambda s: int((s == "ok").sum())),
                                aircraft_archive_gap=("aircraft_missing_reason", lambda s: int((s == "archive_gap").sum()))).reset_index()
        out[name] = g.sort_values(keys).reset_index(drop=True)
    return out


def materials_integrity(p23: Path | None = None, v1root: Path | None = None, tables_dir: Path | None = None, calendar: dict | None = None, check_release: bool = True) -> dict:
    """Every hard predicate of §5 (metadata only): calendar / manifests / stat of pieces / summary-subsets-group consistency / anchor /
    METAR counts / views / NNJA / ERA5 identity / NC terminal / release / entry closed / run root.  Returns ok + per-check detail + the SHAs of
    the metadata files that a certificate must bind.  Nothing numeric is opened."""
    from . import release as REL, stats_freeze as SF
    p23 = Path(p23 or P23); v1root = Path(v1root or p23 / "v1root"); T = Path(tables_dir or p23 / "tables"); rd = MetaReader(); missing = []
    def J(p, name):
        """Metadata read that turns a missing file into a hard failure of the named check (the verdict is 'no certificate', never a crash)."""
        try:
            return rd.read_json(p)
        except FileNotFoundError:
            missing.append(name); check(name, False, missing=str(p)); return None
    def CS(p, name):
        try:
            return rd.read_csv(p)
        except FileNotFoundError:
            missing.append(name); check(name, False, missing=str(p)); return None
    rep = {"generated": C.timestamp(), "ok": True, "checks": {}, "numbers": {}, "files": {}, "run_root": str(C.RUN_DIR), "p23": str(p23), "tables_dir": str(T)}
    def check(name, ok, **detail):
        rep["ok"] &= bool(ok); rep["checks"][name] = {"pass": bool(ok), **detail}
    # calendar + per-cycle table
    cal = calendar or C.active_calendar(); cal23 = [c for c in cal["cycles"] if c["year"] == YEAR]; ids_cal = [c["sample_id"] for c in cal23]; valid = {c["sample_id"]: c["valid_utc"] for c in cal23}
    df = CS(T / "cycles_2023_status.csv", "table_1460_unique_calendar_exact")
    if df is None:
        rep["ok"] = False; rep["access"] = {"metadata_reads": len(rd.reads), "stat_calls": len(rd.stats), "numeric_opens": 0, "missing_files": missing}; return rep
    ids = df["sample_id"].tolist(); rep["files"]["tables/cycles_2023_status.csv"] = rd.sha(T / "cycles_2023_status.csv")
    check("table_1460_unique_calendar_exact", len(df) == 1460 and len(set(ids)) == 1460 and sorted(ids) == sorted(ids_cal), n=len(df), n_unique=len(set(ids)))
    check("table_valid_utc_equals_calendar", all(r.valid_utc == valid.get(r.sample_id) for r in df.itertuples()))
    ph = {h: int((df["valid_utc"].str[11:13].astype(int) == h).sum()) for h in (0, 6, 12, 18)}; check("table_per_phase_365", all(v == 365 for v in ph.values()), per_phase=ph)
    # annual + monthly manifests
    ann = J(p23 / "backgrounds_manifest.json", "annual_manifest_published_1460") or {"samples": []}; rep["files"]["backgrounds_manifest.json"] = rd.sha(p23 / "backgrounds_manifest.json") if (p23 / "backgrounds_manifest.json").exists() else None; anns = {s_["sample_id"]: s_ for s_ in ann.get("samples", [])}
    check("annual_manifest_published_1460", ann.get("status") == "published" and ann.get("n") == 1460 and len(anns) == 1460 and ann.get("per_phase") == {"0": 365, "6": 365, "12": 365, "18": 365})
    mon = {}; monthly_ok = True; n_mon = 0
    for m in range(1, 13):
        mp = p23 / "months" / f"{YEAR}-{m:02d}" / "manifest.json"
        if not mp.exists(): monthly_ok = False; missing.append(f"months/{YEAR}-{m:02d}/manifest.json"); continue
        mm = rd.read_json(mp); rep["files"][f"months/{YEAR}-{m:02d}/manifest.json"] = rd.sha(mp)
        monthly_ok &= mm.get("status") == "published" and mm.get("role") == "primary_test"
        for s_ in mm["samples"]: mon[s_["sample_id"]] = (m, s_); n_mon += 1
    check("monthly_manifests_12_published", monthly_ok and n_mon == 1460, n=n_mon)
    check("annual_equals_monthly", set(mon) == set(anns) and all(anns[k]["sha256"] == mon[k][1]["sha256"] and anns[k]["valid_utc"] == mon[k][1]["valid_utc"] and anns[k]["file"] == mon[k][1]["file"] for k in anns), n=len(anns))
    check("annual_valid_equals_calendar_and_month_dir", set(anns) <= set(mon) and all(pd.Timestamp(anns[k]["valid_utc"].replace("Z", "")) == pd.Timestamp(valid[k].replace("Z", "")) and int(anns[k]["valid_utc"][5:7]) == mon[k][0] and anns[k]["file"] == f"background_{C.stamp_of(pd.Timestamp(valid[k].replace('Z', '')))}.npz" for k in anns if k in mon), n=len(anns))
    row_sha = dict(zip(df["sample_id"], df["background_sha256"])); check("table_sha_equals_annual", all(row_sha.get(k) == anns[k]["sha256"] for k in anns) and all(k in row_sha for k in anns), n=len(anns))
    check("annual_equals_table_ids", set(anns) == set(ids), n_annual=len(anns), n_table=len(ids))
    st_rows = {k: rd.stat(p23 / "months" / f"{YEAR}-{mon[k][0]:02d}" / "backgrounds" / mon[k][1]["file"]) for k in mon}
    bad = [k for k, st in st_rows.items() if not (st["exists"] and st["regular"] and st["size"] > 0)]
    check("background_pieces_stat_regular_nonempty", not bad, n=len(st_rows), n_bad=len(bad), total_bytes=int(sum(st["size"] for st in st_rows.values() if st["exists"])), note="stat only — bytes are not re-read / re-hashed (SHA from the published manifests)")
    # summaries
    for c in ("complete", "complete_without_acars", "non_complete", "background_present", "era5_present", "metar_view_present", "source_gap_aircar", "transfer_or_decode_failure_aircar", "transfer_or_decode_failure_drifter"):
        df[c] = _bool_col(df, c)
    nums = recount(df); rep["numbers"].update(nums)
    summ = J(T / "summary_2023.json", "summary_equals_recount") or {}; rep["files"]["tables/summary_2023.json"] = rd.sha(T / "summary_2023.json") if (T / "summary_2023.json").exists() else None
    check("summary_equals_recount", bool(summ) and all(summ.get(k) == nums[k] for k in ("theoretical", "complete", "non_complete", "complete_without_acars", "backgrounds", "era5", "metar_view", "aircraft_view_ok", "drifter_view_ok", "source_gap_aircar_cycles"))
          and {k: v for k, v in summ.get("transfer_or_decode_failure_cycles", {}).items() if k != "note"} == nums["transfer_or_decode_failure"], summary={k: summ.get(k) for k in ("theoretical", "complete", "non_complete", "complete_without_acars")})
    a = summ.get("anchor_2023_aircar", {}); check("anchor_matches_d4_listing", bool(summ) and a.get("matches_plan_anchor") is True and nums["aircraft_d4_listing"] == {"complete": 1095, "partial": 10, "fully_missing": 355} and nums["aircraft_status"] == {"ok": 1095, "partial_archive": 10, "archive_missing": 355}
          and nums["drifter_status"] == {"ok": 1460} and nums["complete"] == 1095 and nums["complete_without_acars"] == 1460 and nums["non_complete"] == 365 and nums["fully_missing_apr_jun"] == 349 and nums["non_complete_apr_jun"] == 354, anchor=a)
    check("transfer_decode_failures_zero", nums["transfer_or_decode_failure"] == {"aircar": 0, "drifter": 0})
    check("non_complete_equals_aircar_source_gap", all((not r.complete) == (r.aircraft_view_status != "ok") == (r.aircraft_d4_listing != "complete") for r in df.itertuples()), n=len(df))
    sub = J(T / "subsets.json", "subsets_equal_table") or {}; rep["files"]["tables/subsets.json"] = rd.sha(T / "subsets.json") if (T / "subsets.json").exists() else None
    check("subsets_equal_table", bool(sub) and sub["complete"]["ids"] == df[df["complete"]]["sample_id"].tolist() and sub["non_complete"]["ids"] == df[df["non_complete"]]["sample_id"].tolist() and sub["complete_without_acars"]["ids"] == df[df["complete_without_acars"]]["sample_id"].tolist() and sub["main"]["ids"] == df["sample_id"].tolist(), n={k: sub[k]["n"] for k in ("main", "complete", "non_complete", "complete_without_acars")})
    groups = _group_tables(df)
    for name, g in groups.items():
        t = CS(T / f"{name}.csv", f"{name}_equals_recount"); rep["files"][f"tables/{name}.csv"] = rd.sha(T / f"{name}.csv") if (T / f"{name}.csv").exists() else None
        if t is None: continue
        t = t.sort_values([c for c in g.columns if c in ("season", "month", "phase_utc")]).reset_index(drop=True)
        check(f"{name}_equals_recount", len(t) == len(g) and all((t[c].astype(str) == g[c].astype(str)).all() for c in g.columns), rows=len(g))
    # METAR counts (F3) — from the V1 manifest only
    mv = J(v1root / "cycles/metar/manifest.json", "metar_manifest_1460_ok_join_1to1") or {"cycles_detail": []}; rep["files"]["v1root/cycles/metar/manifest.json"] = rd.sha(v1root / "cycles/metar/manifest.json") if (v1root / "cycles/metar/manifest.json").exists() else None
    det = {}; dup = 0
    for r in mv.get("cycles_detail", []):
        k = _naive_iso(r["valid"]); dup += k in det; det[k] = r
    keys_csv = {_naive_iso(v) for v in df["valid_utc"]}
    check("metar_manifest_1460_ok_join_1to1", len(det) == 1460 and dup == 0 and set(det) == keys_csv and all(r["status"] == "ok" for r in det.values()) and not mv.get("problems"), n=len(det), duplicates=dup, unknown=len(set(det) - keys_csv), manifest_rows_absent=len(keys_csv - set(det)))
    cnt_ok = all(isinstance(r.get(f), int) and not isinstance(r.get(f), bool) and r.get(f) >= 0 for r in det.values() for f in COUNT_COLS.values()) and all(r["n_heldout"] <= r["n_records"] for r in det.values())
    check("metar_manifest_counts_valid", cnt_ok, sum_n_records=int(sum(r.get("n_records", 0) for r in det.values())), sum_n_tokens_context_latest=int(sum(r.get("n_tokens_context_latest", 0) for r in det.values())), sum_n_heldout=int(sum(r.get("n_heldout", 0) for r in det.values())))
    filled = {c: int(df[c].notna().sum()) for c in COUNT_COLS}; viol = int((pd.to_numeric(df["metar_heldout"], errors="coerce") > pd.to_numeric(df["metar_records"], errors="coerce")).sum())
    table_eq = all(pd.notna(r.metar_records) and int(r.metar_records) == det[_naive_iso(r.valid_utc)].get("n_records") and int(r.metar_tokens) == det[_naive_iso(r.valid_utc)].get("n_tokens_context_latest") and int(r.metar_heldout) == det[_naive_iso(r.valid_utc)].get("n_heldout") for r in df.itertuples()) if all(v == 1460 for v in filled.values()) else False
    check("metar_count_columns_filled_from_manifest", all(v == 1460 for v in filled.values()) and viol == 0 and table_eq, filled=filled, heldout_gt_records=viol, note="empty cells are missing evidence (never 0); the original sealed table had all three columns empty (F3)")
    # views / NNJA / ERA5
    for src in ("aircraft", "drifter"):
        f = CS(v1root / f"cycles/{src}/funnel.csv", f"{src}_funnel_equals_table"); man = J(v1root / f"cycles/{src}/manifest.json", f"{src}_funnel_equals_table") or {}; rep["files"][f"v1root/cycles/{src}/manifest.json"] = rd.sha(v1root / f"cycles/{src}/manifest.json") if (v1root / f"cycles/{src}/manifest.json").exists() else None
        if f is None: continue
        fv = {_naive_iso(v): st for v, st in zip(f["valid"], f["status"])}
        check(f"{src}_funnel_equals_table", bool(man) and man.get("cycles") == 1460 and all(fv.get(_naive_iso(v)) == stt for v, stt in zip(df["valid_utc"], df[f"{src}_view_status"])) and man.get("status_counts") == nums[f"{src}_status"], cycles=man.get("cycles"), status_counts=man.get("status_counts"))
    led = J(v1root / "raw/ledger_summary.json", "nnja_download_complete_verified") or {}; ver = J(v1root / "raw/verify.json", "nnja_download_complete_verified") or {}; dec = J(v1root / "canonical/summary.json", "nnja_decode_no_errors") or {}
    for rel in ("raw/ledger_summary.json", "raw/verify.json", "canonical/summary.json"): rep["files"]["v1root/" + rel] = rd.sha(v1root / rel) if (v1root / rel).exists() else None
    check("nnja_download_complete_verified", bool(led) and bool(ver) and led.get("status") == "complete" and not led.get("failures") and ver.get("ok") is True and ver.get("checked") == led.get("plan_objects") and led.get("plan_objects") == 2562, plan_objects=led.get("plan_objects"), checked=ver.get("checked"))
    check("nnja_decode_no_errors", bool(dec) and dec.get("errors") == 0 and dec.get("objects") == 2562, objects=dec.get("objects"), rows=dec.get("rows"))
    era = J(p23 / "era5_identity.json", "era5_identity_contract_ok") or {}; rep["files"]["era5_identity.json"] = rd.sha(p23 / "era5_identity.json") if (p23 / "era5_identity.json").exists() else None
    check("era5_identity_contract_ok", era.get("contract_ok") is True and all(v["lat_equal_2022"] and v["lon_equal_2022"] and v["level_equal_2022"] and v["vars_equal_2022"] and v["n_times"] in (365, 366) for v in era.get("contract_vs_2022", {}).values()) and set(era.get("contract_vs_2022", {})) == {"0", "6", "12", "18"}, grid_max_abs_diff_deg=era.get("grid_max_abs_diff_deg"))
    # NC terminal / release / entry closed / run root
    nc = J(C.RUN_DIR / "freeze/NC_status.json", "nc_ready_terminal") or {}; rep["files"]["freeze/NC_status.json"] = rd.sha(C.RUN_DIR / "freeze/NC_status.json") if (C.RUN_DIR / "freeze/NC_status.json").exists() else None
    check("nc_ready_terminal", nc.get("status") == "NC_READY" and nc.get("reload_ok") is True and not nc.get("reload_pending") and (C.RUN_DIR / "freeze/NC_READY.json").exists() and nc.get("release_signature"), status=nc.get("status"), release_at_freeze=(nc.get("release_signature") or "")[:16])
    if check_release:
        try:
            rel = REL.require_ready("seal / closeout"); rep["release"] = {"signature": rel["signature"], "run_code_sha256": rel["run_code_sha256"]}; check("release_ready", True)
        except Exception as e:  # noqa: BLE001
            check("release_ready", False, error=f"{type(e).__name__}: {str(e)[:120]}")
    st = B.prep_permit(C.RUN_DIR); check("entry_closed_no_open", not st["open"], open=st["open"], sealed=st["sealed"])
    try:
        C.ensure_run_root(create=False); root_ok = str(p23.resolve()).startswith(str(C.RUN_DIR.resolve())); check("run_root_device_valid", root_ok, run_root=str(C.RUN_DIR), p23=str(p23))
    except Exception as e:  # noqa: BLE001
        check("run_root_device_valid", False, error=f"{type(e).__name__}: {str(e)[:120]}")
    rep["access"] = {"metadata_reads": len(rd.reads), "stat_calls": len(rd.stats), "numeric_opens": 0, "missing_files": missing}
    return rep


def _seal_lock():
    import fcntl
    P23.mkdir(parents=True, exist_ok=True); fh = (P23 / ".seal.lock").open("w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close(); raise PermissionError("another seal / closeout transaction holds the preparation lock")
    fh.write(f"{os.getpid()} {C.timestamp()}\n"); fh.flush(); return fh


def _unlock(fh) -> None:
    import fcntl
    try:
        fcntl.flock(fh, fcntl.LOCK_UN); fh.close()
    except Exception:  # noqa: BLE001
        pass


def _bound_certificate(rep: dict, kind: str) -> dict:
    from . import release as REL
    rel = REL.require_ready(kind); nc = C.read_json(C.RUN_DIR / "freeze/NC_status.json"); cal = C.active_calendar()
    return {"kind": kind, "at": C.timestamp(), "git_head": C.git_head(), "pipeline_code_sha256": C.pipeline_code_sha256()["sha256"], "run_id": C.RUN_ID, "run_root": str(C.RUN_DIR),
            "plan_sha": {"e1": C.PLAN_SHA, "e2": C.E2_PLAN_SHA}, "release_signature": rel["signature"], "release_run_code_sha256": rel["run_code_sha256"],
            "nc_ready": {"status_file_sha256": C.sha256_file(C.RUN_DIR / "freeze/NC_status.json"), "release_signature_at_freeze": nc.get("release_signature"), "n_samples": nc.get("n_samples"), "stats_files": nc.get("stats", {}).get("files")},
            "calendar_signature": cal["signature"], "files": rep["files"], "numbers": rep["numbers"], "integrity_checks": {k: v["pass"] for k, v in rep["checks"].items()},
            "rule": "no background-vs-target error, no innovation statistics, no model outputs, no ranking, no selection by weather; no access through general training / evaluation entries; artefact SHAs are the published manifest SHAs (pieces stat()ed, not re-hashed)"}


def seal() -> dict:
    """Fresh seal transaction — only for a never-sealed preparation: refuses when any seal exists (never overwritten, re-issued or deleted),
    takes the preparation lock, requires the entry closed (no OPEN, not even stale), run root / device valid, release valid, NC_READY terminal
    and every integrity predicate; only then SEALED.json is written atomically.  Any failure leaves no certificate."""
    if sealed() or (P23 / "closeout/CURRENT.json").exists():
        raise SealedError("prep2023 is already SEALED — the certificate is never overwritten, re-issued or deleted (corrections: metadata-only closeout)")
    fh = _seal_lock()
    try:
        st = B.prep_permit(C.RUN_DIR)
        if st["open"]:
            raise AuthorizationError("an OPEN marker exists (live or stale) — the entry must be closed before sealing")
        rep = materials_integrity()
        if not rep["ok"]:
            raise RuntimeError("materials integrity failed — no seal: " + ", ".join(k for k, v in rep["checks"].items() if not v["pass"]))
        doc = _bound_certificate(rep, "seal2023")
        C.atomic_json(P23 / "SEALED.json", doc); C.ledger_add("note", stage="D5.3-sealed", files=len(doc["files"])); return doc
    finally:
        _unlock(fh)


# ---------------------------------------------------------------------------------------------- F3 metadata correction (manifest only)
def correct_metar_columns(csv_path: Path, manifest_path: Path) -> dict:
    """Pure CSV / JSON: fill metar_records / metar_tokens / metar_heldout from the existing V1 METAR manifest (cycles_detail) by a 1:1 join on
    the naive-UTC valid time.  Cached rows without counts stay empty and are reported as missing evidence (never 0).  Every other column of
    the original table is left byte-identical in value; the sample selection cannot change."""
    df = pd.read_csv(csv_path); mv = json.loads(Path(manifest_path).read_text()); det = {}; dup = []
    for r in mv["cycles_detail"]:
        k = _naive_iso(r["valid"]); dup.append(k) if k in det else None; det[k] = r
    keys = [_naive_iso(v) for v in df["valid_utc"]]; csv_dup = [k for k in set(keys) if keys.count(k) > 1]
    join = {"csv_rows": int(len(df)), "manifest_rows": int(len(det)), "manifest_duplicates": dup, "csv_duplicate_valid": csv_dup, "csv_unknown_to_manifest": sorted(set(keys) - set(det)), "manifest_unknown_to_csv": sorted(set(det) - set(keys))}
    if dup or csv_dup or join["csv_unknown_to_manifest"] or join["manifest_unknown_to_csv"]:
        raise RuntimeError(f"METAR join is not 1:1 — no correction: {join}")
    new = df.copy(); missing = []
    for col in COUNT_COLS:
        new[col] = pd.array([pd.NA] * len(df), dtype="Int64")                                     # nullable integers: an empty cell is missing evidence, never 0
    for i, k in enumerate(keys):
        r = det[k]
        for col, f in COUNT_COLS.items():
            v = r.get(f); ok = isinstance(v, int) and not isinstance(v, bool) and v >= 0 and r.get("status") == "ok"
            new.at[i, col] = int(v) if ok else pd.NA
            if not ok: missing.append({"sample_id": df.at[i, "sample_id"], "column": col, "manifest_status": r.get("status"), "manifest_value": v})
        if isinstance(r.get("n_heldout"), int) and isinstance(r.get("n_records"), int) and r["n_heldout"] > r["n_records"]:
            raise RuntimeError(f"n_heldout > n_records for {df.at[i, 'sample_id']} — manifest inconsistent, no correction")
    def _cell(x): return "" if pd.isna(x) else (str(int(x)) if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x == int(x)) else str(x))
    others = [c for c in df.columns if c not in COUNT_COLS]
    unchanged = all(df[c].map(_cell).equals(new[c].map(_cell)) for c in others)
    changed = {c: int(sum(1 for a, b2 in zip(df[c].map(_cell), new[c].map(_cell)) if a != b2)) for c in COUNT_COLS}
    diff = pd.DataFrame({"sample_id": df["sample_id"], **{f"{c}_before": df[c] for c in COUNT_COLS}, **{f"{c}_after": new[c] for c in COUNT_COLS}})
    return {"df": new, "diff": diff, "changed_cells": changed, "other_columns_unchanged": unchanged, "rows_with_counts": int(new["metar_records"].notna().sum()), "rows_missing_counts": int(new["metar_records"].isna().sum()),
            "missing": missing, "join": join, "field_mapping": {**COUNT_COLS, **COUNT_SEMANTICS}, "sums": {c: int(new[c].sum()) for c in COUNT_COLS if new[c].notna().all()},
            "n_heldout_le_n_records": all((pd.isna(a) or pd.isna(b2)) or a <= b2 for a, b2 in zip(new["metar_heldout"], new["metar_records"]))}


# ---------------------------------------------------------------------------------------------- metadata-only corrective closeout
CLOSEOUT = "closeout_d53b"


def current_pointer() -> Path:
    """The atomic successor pointer — always derived from the CURRENT preparation root (never a module constant: a constant captured at import
    time would let a synthetic run write into the real run root)."""
    return P23 / "closeout/CURRENT.json"


def closeout_dir() -> Path:
    return C.RUN_DIR / CLOSEOUT / C.RUN_ID


def closeout(plan_commit: str | None, apply: bool = False, regression_json: Path | None = None, negative_json: Path | None = None, audit_json: Path | None = None) -> dict:
    """Metadata-only corrective closeout (D5.3b): dry-run by default.  Binds the ORIGINAL seal (SHA), the superseded first seal, this plan's
    commit, the fixed code (git + pipeline sha), the current release and NC_READY (explicit succession of the freeze signature), the
    candidate metadata tables (F3 correction only), the METAR / NNJA manifests and download / decode summaries, the regression and negative-test
    evidence.  Byte-level copies of the original SEALED and of every original table are kept with their SHAs.  ``--apply`` publishes a
    versioned successor certificate and switches the atomic ``closeout/CURRENT.json`` pointer LAST; the original SEALED.json is never removed
    and stays the closing guard (the permit treats SEALED or CURRENT as sealed).  Idempotent; a certificate / pointer inconsistency refuses."""
    from . import release as REL
    CO = closeout_dir(); CO.mkdir(parents=True, exist_ok=True)
    orig = P23 / "SEALED.json"; sup1 = P23 / "SEALED_superseded_1_20261223T172049.json"
    if not orig.exists():
        raise AuthorizationError("no original SEALED.json — the corrective closeout needs an existing seal to succeed")
    rel = REL.require_ready("closeout2023"); nc = C.read_json(C.RUN_DIR / "freeze/NC_status.json")
    if nc.get("status") != "NC_READY" or nc.get("reload_ok") is not True or nc.get("reload_pending"):
        raise AuthorizationError("NC_READY is not terminal")
    st = B.prep_permit(C.RUN_DIR)
    if st["open"]:
        raise AuthorizationError(f"an OPEN marker exists ({st['reason']}) — the closeout never opens or seals the entry")
    # 1. original evidence: byte-level copies + SHAs (the original seal, the superseded first seal, every original table / summary)
    O = CO / "original"; O.mkdir(exist_ok=True); orig_files = {}
    for p in [orig, sup1] + sorted((P23 / "tables").glob("*")) + [P23 / "backgrounds_manifest.json", P23 / "era5_identity.json", P23 / "metar_fetch_summary.json"]:
        if not p.exists(): continue
        dst = O / p.relative_to(P23); dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or C.sha256_file(dst) != C.sha256_file(p):
            import shutil; shutil.copyfile(p, dst)
        orig_files[str(p.relative_to(P23))] = {"sha256": C.sha256_file(p), "copy_sha256": C.sha256_file(dst), "bytes": p.stat().st_size}
    if any(v["sha256"] != v["copy_sha256"] for v in orig_files.values()):
        raise RuntimeError("original evidence copy mismatch")
    orig_sealed = C.read_json(orig)
    for relpath, sha in orig_sealed["files"].items():                                   # the original seal must still describe its files
        if orig_files.get(relpath, {}).get("sha256") != sha:
            raise RuntimeError(f"original seal lists {relpath} with a different SHA than the file on disk — evidence drift, no closeout")
    # 2. candidate tables: F3 correction only (manifest → three columns), everything else byte-identical in value
    CAND = CO / "candidate"; CT = CAND / "tables"; CT.mkdir(parents=True, exist_ok=True)
    corr = correct_metar_columns(P23 / "tables/cycles_2023_status.csv", P23 / "v1root/cycles/metar/manifest.json")
    if corr["rows_missing_counts"] or not corr["other_columns_unchanged"]:
        raise RuntimeError(f"METAR correction incomplete ({corr['rows_missing_counts']} rows without counts / other columns changed) — BLOCKED, no candidate")
    corr["df"].to_csv(CT / "cycles_2023_status.csv", index=False); corr["diff"].to_csv(CT / "original_vs_corrected_diff.csv", index=False)
    C.atomic_json(CT / "field_mapping.json", {"mapping": corr["field_mapping"], "changed_cells": corr["changed_cells"], "rows_with_counts": corr["rows_with_counts"], "join": corr["join"], "sums": corr["sums"]})
    for name in ("summary_2023.json", "subsets.json", "by_month.csv", "by_season.csv", "by_phase.csv", "by_season_phase.csv"):
        import shutil; shutil.copyfile(P23 / "tables" / name, CT / name)                    # counts / selection unchanged (verified below by the recount)
    C.atomic_json(CT / "join_audit.json", corr["join"])
    # 3. integrity on the candidate (metadata only); original selection must be unchanged
    rep = materials_integrity(tables_dir=CT)
    if not rep["ok"]:
        C.atomic_json(CO / "closeout_candidate_integrity.json", rep); raise RuntimeError("candidate integrity failed: " + ", ".join(k for k, v in rep["checks"].items() if not v["pass"]))
    orig_rep = materials_integrity(tables_dir=P23 / "tables")                                # the original table: expected to fail exactly on F3
    f3_only = [k for k, v in orig_rep["checks"].items() if not v["pass"]] == ["metar_count_columns_filled_from_manifest"]
    if not f3_only:
        raise RuntimeError(f"original tables differ from the candidate beyond the F3 columns: {[k for k, v in orig_rep['checks'].items() if not v['pass']]}")
    # 4. evidence binding
    ev = {}
    for name, p in (("regression", regression_json), ("negative_tests", negative_json), ("baseline_audit", audit_json)):
        if p is not None and Path(p).exists(): ev[name] = {"path": str(p), "sha256": C.sha256_file(p)}
    if apply and ("regression" not in ev or "negative_tests" not in ev):
        raise AuthorizationError("apply needs the regression summary and the negative-test evidence")
    plan_sha = C.sha256_file(C.ROOT / "docs/DATASET_V2_PLAN_E_D53B_CLOSEOUT.md")
    # the certificate carries content-bound fields ONLY (no timestamps): a re-run with the same inputs regenerates the identical bytes, which is
    # what makes idempotency and "pointer / certificate consistency" decidable; timestamps live in the pointer and the run record
    cert = {"version": 1, "kind": "metadata-only corrective closeout (D5.3b)", "git_head": C.git_head(), "pipeline_code_sha256": C.pipeline_code_sha256()["sha256"], "run_id": C.RUN_ID, "run_root": str(C.RUN_DIR),
            "plan": {"path": "docs/DATASET_V2_PLAN_E_D53B_CLOSEOUT.md", "commit": plan_commit, "document_sha256": plan_sha},
            "predecessor": {"sealed_at": orig_sealed["sealed_at"], "SEALED_sha256": orig_files["SEALED.json"]["sha256"], "git_head_at_seal": orig_sealed.get("git_head"), "superseded_first_seal_sha256": orig_files.get("SEALED_superseded_1_20261223T172049.json", {}).get("sha256")},
            "release": {"signature": rel["signature"], "run_code_sha256": rel["run_code_sha256"]}, "nc_ready": {"status_file_sha256": rep["files"]["freeze/NC_status.json"], "release_signature_at_freeze": nc.get("release_signature"), "n_samples": nc.get("n_samples"), "stats_files": nc.get("stats", {}).get("files"),
                                                                                                                                 "succession": f"NC_READY was frozen under release {str(nc.get('release_signature'))[:16]}; the statistics / loader code and the statistics files are unchanged since (release chain in release.json); this certificate succeeds that signature for metadata only"},
            "calendar_signature": C.active_calendar()["signature"], "original_tables": orig_files, "candidate_tables": {k: v for k, v in rep["files"].items() if k.startswith("tables/")},
            "bound_metadata": {k: v for k, v in rep["files"].items() if not k.startswith("tables/")}, "evidence": ev,
            "correction": {"F3": {"changed_cells": corr["changed_cells"], "rows_with_counts": corr["rows_with_counts"], "sums": corr["sums"], "other_columns_unchanged": corr["other_columns_unchanged"], "join": corr["join"]}},
            "integrity_checks": {k: v["pass"] for k, v in rep["checks"].items()}, "original_integrity": {k: v["pass"] for k, v in orig_rep["checks"].items()},
            "predecessor_timestamps": {"original_sealed_at": orig_sealed["sealed_at"], "superseded_first_seal_at": C.read_json(sup1)["sealed_at"] if sup1.exists() else None},
            "rule": "metadata only: no 2023 numeric artefact was opened, decoded or re-hashed; artefact SHAs are the published manifest SHAs; the original SEALED.json remains the closing guard; not a READY_FOR_D6 and not a scoring authorisation"}
    cert_p = CO / "seal_successor_v1.json"; C.atomic_json(cert_p, cert); cert_sha = C.sha256_file(cert_p)
    out = {"mode": "apply" if apply else "dry-run", "certificate": str(cert_p), "certificate_sha256": cert_sha, "predecessor_sealed_sha256": cert["predecessor"]["SEALED_sha256"], "original_tables_copied": len(orig_files),
           "candidate_tables": str(CT), "correction": cert["correction"]["F3"], "integrity_ok": rep["ok"], "original_failed_checks": [k for k, v in orig_rep["checks"].items() if not v["pass"]], "evidence": sorted(ev)}
    cur = current_pointer()
    if apply:
        if cur.exists():
            c = C.read_json(cur); named = CO / str(c.get("certificate", ""))
            if not named.exists() or C.sha256_file(named) != c.get("certificate_sha256"):
                raise RuntimeError(f"CURRENT pointer inconsistent (certificate {c.get('certificate')} missing or sha mismatch) — refusing; the original seal stays the guard")
            if cert_sha == c.get("certificate_sha256"):
                out["published"] = "already (idempotent)"; C.atomic_json(CO / "closeout_apply.json", out); return out
            raise RuntimeError(f"CURRENT names a different valid successor certificate ({c.get('certificate')} / {str(c.get('certificate_sha256'))[:16]}) — inputs changed; a new closeout needs a new version, refusing to replace it; the original seal stays the guard")
        cur.parent.mkdir(parents=True, exist_ok=True)           # an interrupted earlier publish left no pointer: the identical certificate is re-written and the pointer completes
        C.atomic_json(cur, {"version": 1, "certificate": "seal_successor_v1.json", "certificate_sha256": cert_sha, "predecessor_sealed_sha256": cert["predecessor"]["SEALED_sha256"], "published_at": C.timestamp(), "original_seal_kept": str(orig)})
        out["published"] = str(cur); C.ledger_add("note", stage="D5.3b-closeout-published", certificate_sha256=cert_sha[:16], predecessor=cert["predecessor"]["SEALED_sha256"][:16])
    C.atomic_json(CO / ("closeout_apply.json" if apply else "closeout_dryrun.json"), out)
    return out
