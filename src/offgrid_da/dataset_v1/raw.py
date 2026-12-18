"""D0/D2 — object inventory of the two NNJA streams (listing only) and the full 2018–2022 download with a per-object ledger.

Inventory (``raw/inventory.json``): fresh ``ListObjectsV2`` listing of ``conv/convbufr/{aircar,sfcshp}/{2018..2022}`` plus the
``2017/12`` boundary object (needed for the (t−6h, t] window of 2018-01-01T00) and a listing-only integrity check of 2023
(cycles present / expected, bytes; never downloaded or read in this phase).  Keys are classified as *canonical* (the month folder
matches the file's own cycle stamp — the object the dataset reads) or *alternate* (same cycle stored under another prefix; recorded
with size and Last-Modified, downloaded only when its size differs from the canonical object).

Download (``raw/ledger.jsonl``): resumable, parallel, per-object sha256, temporary ``.part`` file + size check + atomic rename;
objects already on disk from earlier phases (round-1 / B2 / C0+ raw dirs) are copied and recorded as ``reused`` with their
provenance; an interrupted run skips every object that has a successful ledger entry and the right size on disk.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import (RAW_DIR, RAW_NNJA, YEARS, SEALED_YEAR, STREAMS, NNJA_BUCKET, NNJA_CONV, atomic_json, expected_cycles, nnja_key, nnja_name,
                     nnja_url, raw_path, timestamp, git_head, read_json)

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
CYCLE_RE = re.compile(r"(\d{8})\.t(\d{2})z")
BOUNDARY = {"year": 2017, "month": 12, "name": "gdas.20171231.t18z"}
LEDGER = RAW_DIR / "ledger.jsonl"
INVENTORY = RAW_DIR / "inventory.json"
# raw objects downloaded by earlier phases (flat dirs); reused when the size matches, provenance kept in the ledger
LEGACY_RAW_DIRS = {
    "aircar": ["outputs/obs_selection_h6/raw/S4_aircar", "outputs/obs_selection_h6/b2/raw/S4_aircar", "outputs/obs_selection_h6/c0plus/raw/aircar"],
    "sfcshp": ["outputs/obs_selection_h6/b2/raw/S1_sfcshp", "outputs/obs_selection_h6/c0plus/raw/sfcshp"],
}
LEGACY_LEDGERS = ["outputs/obs_selection_h6/download_ledger.json", "outputs/obs_selection_h6/b2/download_ledger.json", "outputs/obs_selection_h6/c0plus/download_ledger.json"]
DOWNLOAD_WORKERS = 16
MAX_ATTEMPTS = 6


# ---------------------------------------------------------------------------------------------- listing
def list_prefix(prefix: str, max_pages: int = 50) -> dict:
    """All objects under ``prefix``: key -> (bytes, LastModified); paged, de-duplicated by key."""
    token = None; seen = {}; pages = 0
    for _ in range(max_pages):
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"{NNJA_BUCKET}/?{urllib.parse.urlencode(q)}", timeout=120) as r:
            root = ET.fromstring(r.read())
        pages += 1
        for c in root.findall(NS + "Contents"):
            k = c.find(NS + "Key").text
            if k not in seen:
                seen[k] = (int(c.find(NS + "Size").text), c.find(NS + "LastModified").text)
        tok = root.find(NS + "NextContinuationToken")
        if tok is None:
            break
        token = tok.text
    return {"objects": seen, "pages": pages}


def head(key: str) -> dict | None:
    try:
        with urllib.request.urlopen(urllib.request.Request(nnja_url(key), method="HEAD"), timeout=60) as r:
            return {"bytes": int(r.headers["Content-Length"]), "last_modified": r.headers.get("Last-Modified")}
    except Exception:  # noqa: BLE001
        return None


def cycle_of_key(key: str):
    m = CYCLE_RE.search(key.rsplit("/", 1)[-1])
    return (f"{m.group(1)}t{m.group(2)}z") if m else None


def run_inventory() -> dict:
    inv = {"generated": timestamp(), "git_head": git_head(), "bucket": NNJA_BUCKET, "prefix": NNJA_CONV, "license": "NOAA/NCEP NNJA public domain (U.S. Government work)",
           "method": "ListObjectsV2 listing only (no object read); boundary object by HEAD", "streams": {}}
    for stream in STREAMS:
        sd = inv["streams"][stream] = {"years": {}, "boundary": None, "sealed": {}}
        for y in YEARS:
            lst = list_prefix(f"{NNJA_CONV}/{stream}/{y}/")
            objs = []
            for k, (sz, lm) in sorted(lst["objects"].items()):
                cyc = cycle_of_key(k)
                if cyc is None:
                    objs.append({"key": k, "cycle": None, "bytes": sz, "last_modified": lm, "canonical": False, "alternate": False, "odd": True})
                    continue
                parts = k.split("/")
                year_s, mon_s = parts[-3], parts[-2]       # .../convbufr/<stream>/<YYYY>/<MM>/<name>
                canonical = (year_s == cyc[:4] and mon_s == cyc[4:6])
                objs.append({"key": k, "cycle": cyc, "bytes": sz, "last_modified": lm, "canonical": canonical, "alternate": not canonical, "odd": False})
            canon = {o["cycle"]: o for o in objs if o["canonical"]}
            alts = {}
            for o in objs:
                if o["alternate"]:
                    alts.setdefault(o["cycle"], []).append({**o, "same_size_as_canonical": (o["bytes"] == canon[o["cycle"]]["bytes"]) if o["cycle"] in canon else None})
            exp = expected_cycles(y)
            exp_stamps = {f"{v:%Y%m%d}t{v.hour:02d}z" for v in exp}
            missing = sorted(exp_stamps - set(canon))
            extra = sorted(set(canon) - exp_stamps)
            n_bytes = sum(o["bytes"] for o in canon.values())
            sd["years"][str(y)] = {"objects_listed": len(objs), "pages": lst["pages"], "canonical_objects": len(canon), "canonical_bytes": n_bytes,
                                   "canonical_GiB": round(n_bytes / 2 ** 30, 3), "cycles_expected": len(exp), "cycles_present": len(canon), "missing_cycles": missing,
                                   "extra_cycles_outside_year": extra, "duplicate_cycles": sorted(c for c in alts if c in canon),
                                   "alternate_objects": sum(len(v) for v in alts.values()), "alternates": alts, "odd_keys": [o["key"] for o in objs if o.get("odd")],
                                   "objects": [o for o in objs if o["canonical"]], "name_patterns": sorted({CYCLE_RE.sub("YYYYMMDD.tHHz", o["key"].rsplit("/", 1)[-1]) for o in canon.values()})}
            print(f"{stream} {y}: canonical {len(canon)}/{len(exp)} cycles, {n_bytes / 2 ** 30:.2f} GiB, missing {len(missing)}, alternates {sum(len(v) for v in alts.values())}", flush=True)
        # boundary object for the (t-6h, t] window of the first cycle
        bk = f"{NNJA_CONV}/{stream}/{BOUNDARY['year']}/{BOUNDARY['month']:02d}/{BOUNDARY['name']}.{stream}.bufr_d.nr"
        h = head(bk)
        sd["boundary"] = {"key": bk, "cycle": "20171231t18z", **h} if h else {"key": bk, "cycle": "20171231t18z", "bytes": None, "last_modified": None, "absent": True}
        # sealed year: listing only
        lst = list_prefix(f"{NNJA_CONV}/{stream}/{SEALED_YEAR}/")
        cyc = {}
        for k, (sz, lm) in lst["objects"].items():
            c = cycle_of_key(k)
            if c and c.startswith(str(SEALED_YEAR)):
                cyc.setdefault(c, []).append((k, sz, lm))
        exp = expected_cycles(SEALED_YEAR); exp_stamps = {f"{v:%Y%m%d}t{v.hour:02d}z" for v in exp}
        sd["sealed"] = {"year": SEALED_YEAR, "status": "listing only — not downloaded, not decoded, not read", "cycles_expected": len(exp), "cycles_present": len(cyc),
                        "missing_cycles": sorted(exp_stamps - set(cyc)), "objects": sum(len(v) for v in cyc.values()), "bytes": sum(sz for v in cyc.values() for _, sz, _ in v),
                        "GiB": round(sum(sz for v in cyc.values() for _, sz, _ in v) / 2 ** 30, 3), "name_patterns": sorted({CYCLE_RE.sub("YYYYMMDD.tHHz", k.rsplit("/", 1)[-1]) for v in cyc.values() for k, _, _ in v})}
        print(f"{stream} {SEALED_YEAR} (sealed, listing only): {len(cyc)}/{len(exp)} cycles, {sd['sealed']['GiB']} GiB", flush=True)
    tot = sum(d["canonical_bytes"] for s in inv["streams"].values() for d in s["years"].values())
    inv["totals"] = {"canonical_objects": sum(d["canonical_objects"] for s in inv["streams"].values() for d in s["years"].values()), "canonical_bytes": tot, "canonical_GiB": round(tot / 2 ** 30, 2),
                     "boundary_bytes": sum((s["boundary"].get("bytes") or 0) for s in inv["streams"].values()),
                     "cycles_present": sum(d["cycles_present"] for s in inv["streams"].values() for d in s["years"].values()),
                     "cycles_expected": sum(d["cycles_expected"] for s in inv["streams"].values() for d in s["years"].values())}
    atomic_json(INVENTORY, inv)
    print("inventory ->", INVENTORY, inv["totals"], flush=True)
    return inv


# ---------------------------------------------------------------------------------------------- plan
def download_plan(inv: dict | None = None) -> list[dict]:
    """Ordered list of objects to fetch: boundary first, then (year, month, stream); alternates only when their size differs."""
    inv = inv or read_json(INVENTORY)
    plan = []
    for stream in STREAMS:
        b = inv["streams"][stream]["boundary"]
        if b.get("bytes"):
            plan.append({"stream": stream, "key": b["key"], "cycle": b["cycle"], "bytes": b["bytes"], "last_modified": b.get("last_modified"), "role": "boundary", "path": str(raw_path(stream, "20171231T18"))})
    for y in YEARS:
        for stream in STREAMS:
            d = inv["streams"][stream]["years"][str(y)]
            for o in d["objects"]:
                plan.append({"stream": stream, "key": o["key"], "cycle": o["cycle"], "bytes": o["bytes"], "last_modified": o["last_modified"], "role": "canonical", "path": str(raw_path(stream, o["cycle"]))})
            for cyc, alts in d["alternates"].items():
                for a in alts:
                    if a["same_size_as_canonical"] is False:
                        plan.append({"stream": stream, "key": a["key"], "cycle": cyc, "bytes": a["bytes"], "last_modified": a["last_modified"], "role": "alternate_size_differs",
                                     "path": str(RAW_NNJA / stream / "variants" / a["key"].split(f"{stream}/", 1)[1].replace("/", "__"))})
    plan.sort(key=lambda o: (o["role"] != "boundary", int(o["cycle"][:4]), int(o["cycle"][4:6]), STREAMS.index(o["stream"]), o["role"] == "alternate_size_differs", o["cycle"]))
    return plan


# ---------------------------------------------------------------------------------------------- ledger
def ledger_index() -> dict:
    """key -> last successful ledger entry."""
    out = {}
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("status") in ("downloaded", "reused", "verified_existing"):
                out[e["key"]] = e
    return out


class Ledger:
    def __init__(self):
        self.lock = threading.Lock(); self.n = 0

    def add(self, entry: dict):
        with self.lock:
            entry = {**entry, "recorded": timestamp()}
            with LEDGER.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            self.n += 1


def _legacy_sha_index() -> dict:
    out = {}
    for lp in LEGACY_LEDGERS:
        p = Path(lp)
        if not p.exists():
            continue
        try:
            for f in read_json(p)["files"]:
                k = f.get("key") or f.get("url", "").replace(NNJA_BUCKET + "/", "")
                if k and f.get("sha256"):
                    out[k.rsplit("/", 1)[-1]] = f["sha256"]
        except Exception:  # noqa: BLE001
            continue
    return out


def fetch_one(obj: dict, led: Ledger, legacy_sha: dict) -> dict:
    """Download (or reuse) one object; returns the ledger entry.  Raises after MAX_ATTEMPTS failed attempts."""
    from .common import ROOT, sha256_file
    dst = Path(obj["path"]); dst.parent.mkdir(parents=True, exist_ok=True)
    url = nnja_url(obj["key"]); t0 = time.time()
    if dst.exists() and dst.stat().st_size == obj["bytes"]:
        sha = sha256_file(dst)
        led.add({"key": obj["key"], "url": url, "path": str(dst), "bytes": obj["bytes"], "sha256": sha, "seconds": round(time.time() - t0, 2), "status": "verified_existing",
                 "role": obj["role"], "stream": obj["stream"], "cycle": obj["cycle"], "last_modified": obj.get("last_modified"), "attempts": 0, "network_bytes": 0})
        return {"status": "verified_existing", "bytes": obj["bytes"]}
    if obj["role"] == "canonical" or obj["role"] == "boundary":
        for d in LEGACY_RAW_DIRS[obj["stream"]]:
            cand = ROOT / d / nnja_name(obj["stream"], obj["cycle"])
            if cand.exists() and cand.stat().st_size == obj["bytes"]:
                sha = sha256_file(cand); known = legacy_sha.get(cand.name)
                if known and known != sha:
                    raise RuntimeError(f"legacy copy sha mismatch {cand}: {known[:12]} vs {sha[:12]}")
                tmp = dst.with_suffix(dst.suffix + ".part"); shutil.copyfile(cand, tmp); tmp.replace(dst)
                led.add({"key": obj["key"], "url": url, "path": str(dst), "bytes": obj["bytes"], "sha256": sha, "seconds": round(time.time() - t0, 2), "status": "reused", "reused_from": str(cand),
                         "role": obj["role"], "stream": obj["stream"], "cycle": obj["cycle"], "last_modified": obj.get("last_modified"), "attempts": 0, "network_bytes": 0})
                return {"status": "reused", "bytes": obj["bytes"]}
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, length=4 * 2 ** 20)
            if tmp.stat().st_size != obj["bytes"]:
                raise IOError(f"size mismatch {tmp.stat().st_size} != {obj['bytes']}")
            sha = sha256_file(tmp); tmp.replace(dst)
            led.add({"key": obj["key"], "url": url, "path": str(dst), "bytes": obj["bytes"], "sha256": sha, "seconds": round(time.time() - t0, 2), "status": "downloaded",
                     "role": obj["role"], "stream": obj["stream"], "cycle": obj["cycle"], "last_modified": obj.get("last_modified"), "attempts": attempt, "network_bytes": obj["bytes"]})
            return {"status": "downloaded", "bytes": obj["bytes"]}
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {str(e)[:160]}"
            if tmp.exists():
                tmp.unlink()
            time.sleep(min(60, 2 ** attempt))
    led.add({"key": obj["key"], "url": url, "path": str(dst), "bytes": obj["bytes"], "sha256": None, "status": "failed", "role": obj["role"], "stream": obj["stream"], "cycle": obj["cycle"], "error": last_err})
    raise RuntimeError(f"{obj['key']}: {last_err}")


def run_download(workers: int = DOWNLOAD_WORKERS, plan: list | None = None) -> dict:
    """Parallel resumable download of the plan; prints progress and writes ``raw/ledger_summary.json``."""
    from .common import storage_guard; storage_guard()
    plan = plan or download_plan()
    done = ledger_index()
    todo = [o for o in plan if not (o["key"] in done and Path(o["path"]).exists() and Path(o["path"]).stat().st_size == o["bytes"])]
    print(f"plan {len(plan)} objects, {sum(o['bytes'] for o in plan) / 2 ** 30:.2f} GiB; already complete {len(plan) - len(todo)}; to fetch {len(todo)} ({sum(o['bytes'] for o in todo) / 2 ** 30:.2f} GiB) with {workers} workers", flush=True)
    led = Ledger(); legacy = _legacy_sha_index(); failures = []; t0 = time.time(); n_bytes = 0; n_done = 0
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_one, o, led, legacy): o for o in todo}
        for fut in as_completed(futs):
            o = futs[fut]
            try:
                r = fut.result(); results.append({**o, **r}); n_bytes += r["bytes"]
            except Exception as e:  # noqa: BLE001
                failures.append({**o, "error": str(e)}); print("FAILED", o["key"], str(e)[:120], flush=True)
            n_done += 1
            if n_done % 25 == 0 or n_done == len(todo):
                el = time.time() - t0; rate = n_bytes / 2 ** 20 / max(el, 1e-6)
                remain = (sum(o["bytes"] for o in todo) - n_bytes) / 2 ** 20 / max(rate, 1e-6)
                print(f"{n_done}/{len(todo)} objects, {n_bytes / 2 ** 30:.2f} GiB, {rate:.1f} MiB/s, elapsed {el / 60:.1f} min, ETA {remain / 60:.1f} min, failures {len(failures)}", flush=True)
                atomic_json(RAW_DIR / "progress.json", {"updated": timestamp(), "done": n_done, "total": len(todo), "bytes": n_bytes, "rate_MiB_s": round(rate, 2), "failures": len(failures)})
    summary = {"generated": timestamp(), "git_head": git_head(), "plan_objects": len(plan), "plan_bytes": sum(o["bytes"] for o in plan), "fetched_this_run": len(results), "network_bytes_this_run": sum(o["bytes"] for o in results if o["status"] == "downloaded"),
               "reused_this_run": sum(1 for o in results if o["status"] == "reused"), "verified_existing_this_run": sum(1 for o in results if o["status"] == "verified_existing"),
               "failures": failures, "elapsed_seconds": round(time.time() - t0, 1), "workers": workers}
    idx = ledger_index()
    ok = [o for o in plan if o["key"] in idx and Path(o["path"]).exists()]
    summary["complete_objects"] = len(ok); summary["complete_bytes"] = sum(o["bytes"] for o in ok)
    summary["by_stream"] = {s: {"objects": sum(1 for o in ok if o["stream"] == s), "bytes": sum(o["bytes"] for o in ok if o["stream"] == s)} for s in STREAMS}
    summary["status"] = "complete" if not failures and len(ok) == len(plan) else "incomplete"
    atomic_json(RAW_DIR / "ledger_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1), "failures:", len(failures), flush=True)
    return summary


def verify(workers: int = 8) -> dict:
    """Re-hash every object on disk and compare with the ledger (integrity audit; no network)."""
    from concurrent.futures import ThreadPoolExecutor
    from .common import sha256_file
    idx = ledger_index(); bad = []; checked = 0; t0 = time.time()

    def chk(item):
        key, e = item; p = Path(e["path"])
        if e["role"] == "alternate_size_differs" or e["status"] == "failed":
            return None
        if not p.exists():
            return {"key": key, "error": "missing on disk"}
        if p.stat().st_size != e["bytes"]:
            return {"key": key, "error": f"size {p.stat().st_size} != {e['bytes']}"}
        sha = sha256_file(p)
        return None if sha == e["sha256"] else {"key": key, "error": f"sha {sha[:12]} != {e['sha256'][:12]}"}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(chk, idx.items()):
            checked += 1
            if r:
                bad.append(r)
    out = {"generated": timestamp(), "checked": checked, "mismatches": bad, "elapsed_seconds": round(time.time() - t0, 1), "ok": not bad}
    atomic_json(RAW_DIR / "verify.json", out)
    print(json.dumps(out, indent=1))
    return out
