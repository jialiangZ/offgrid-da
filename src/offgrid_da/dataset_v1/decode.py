"""D2 — parallel decode of every raw NNJA object into the canonical layer (runs in the isolated ``venv-bufr``: pybufrkit).

Order follows the download month by month (``follow=True``): a (year, month, stream) group is decoded once every canonical object
of the group has a successful ledger entry; already decoded objects (parquet present with the recorded sha256) are skipped, so the
job is resumable.  Each group writes ``canonical/<stream>/<YYYY>/<MM>/manifest.json`` with per-object stats (rows, QC flag counts,
obs/receipt time ranges, raw and canonical sha256, seconds); the global table is ``canonical/manifest.csv``.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

from .common import ROOT, CANON, RAW_DIR, YEARS, STREAMS, atomic_json, read_json, timestamp, git_head, canonical_path, stamp_to_ts, OUT

DECODE_WORKERS = 24


def _decode_one(args):
    raw, out, sha = args
    try:
        from .canonical import decode_to_canonical
        return decode_to_canonical(Path(raw), Path(out), keep_raw_sha=sha)
    except Exception as e:  # noqa: BLE001
        return {"raw_file": Path(raw).name, "canonical_file": out, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-800:]}


def groups(inv: dict) -> list[tuple[str, int, int, list[dict]]]:
    """(stream, year, month, objects) in download order: boundary first, then year / month / stream."""
    out = []
    for stream in STREAMS:
        b = inv["streams"][stream]["boundary"]
        if b.get("bytes"):
            out.append((stream, 2017, 12, [{"cycle": b["cycle"], "key": b["key"], "bytes": b["bytes"], "role": "boundary"}]))
    for y in YEARS:
        for stream in STREAMS:
            d = inv["streams"][stream]["years"][str(y)]
            bym: dict[int, list] = {}
            for o in d["objects"]:
                bym.setdefault(int(o["cycle"][4:6]), []).append(o)
            for m in sorted(bym):
                out.append((stream, y, m, bym[m]))
    return out


def group_ready(objs: list[dict], ledger: dict) -> bool:
    return all(_raw_ok(o, ledger) for o in objs)


def _raw_ok(o: dict, ledger: dict) -> bool:
    from .common import raw_path
    e = ledger.get(o["key"])
    if not e or e.get("status") == "failed":
        return False
    p = Path(e["path"])
    return p.exists() and p.stat().st_size == o["bytes"]


def decode_group(stream: str, year: int, month: int, objs: list[dict], ledger: dict, workers: int, force: bool = False) -> dict:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    tasks = []; skipped = 0
    for o in objs:
        valid = stamp_to_ts(o["cycle"].replace("t", "T").replace("z", ""))
        out = canonical_path(stream, valid)
        man_path = out.parent / "manifest.json"
        if out.exists() and not force:
            done = None
            if man_path.exists():
                done = next((s for s in read_json(man_path).get("objects", []) if s.get("raw_sha256") == ledger.get(o["key"], {}).get("sha256") and s.get("canonical_sha256") == _sha_if_exists(out)), None)
            if done:
                skipped += 1; continue
        tasks.append((ledger[o["key"]]["path"], str(out), ledger[o["key"]]["sha256"]))
    results = []; t0 = time.time()
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_decode_one, t) for t in tasks]
            for f in as_completed(futs):
                results.append(f.result())
                if "error" in results[-1]:
                    print("  DECODE FAILED", results[-1]["raw_file"], results[-1]["error"][:160], flush=True)
    # month manifest (merge with what was already there)
    man_path = CANON / stream / f"{year}" / f"{month:02d}" / "manifest.json"
    prev = read_json(man_path) if man_path.exists() else {"objects": []}
    keep = [s for s in prev["objects"] if s.get("raw_file") not in {r.get("raw_file") for r in results} and "error" not in s]
    objs_all = keep + [r for r in results if "error" not in r]
    objs_all.sort(key=lambda s: s["raw_file"])
    retried = {r.get("raw_file") for r in results}
    errors = [e for e in prev.get("errors", []) if e.get("raw_file") not in retried] + [{k: v for k, v in r.items() if k != "traceback"} for r in results if "error" in r]   # a successful retry clears its old error
    man = {"generated": timestamp(), "git_head": git_head(), "stream": stream, "year": year, "month": month, "objects_expected": len(objs), "objects_ok": len(objs_all),
           "errors": errors, "decoded_this_run": len(tasks), "skipped_already_done": skipped, "elapsed_seconds_this_run": round(time.time() - t0, 1), "workers": workers,
           "rows": int(sum(s["rows"] for s in objs_all)), "raw_bytes": int(sum(s["raw_bytes"] for s in objs_all)), "canonical_bytes": int(sum(s["canonical_bytes"] for s in objs_all)),
           "objects": objs_all}
    atomic_json(man_path, man)
    return man


def _sha_if_exists(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def run(follow: bool = False, workers: int = DECODE_WORKERS, only: list[tuple[str, int, int]] | None = None, poll_s: int = 60, force: bool = False) -> dict:
    from .raw import INVENTORY, ledger_index
    from .common import storage_guard; storage_guard()
    inv = read_json(INVENTORY)
    gs = [(s, y, m, o) for s, y, m, o in groups(inv) if only is None or (s, y, m) in set(only)]
    print(f"{len(gs)} groups; workers {workers}; follow={follow}", flush=True)
    pending = list(gs); done = []
    while pending:
        ledger = ledger_index()
        progressed = False
        for g in list(pending):
            stream, y, m, objs = g
            ready = [o for o in objs if _raw_ok(o, ledger)]
            if len(ready) < len(objs):
                continue
            man = decode_group(stream, y, m, objs, ledger, workers, force)
            done.append((stream, y, m, man["objects_ok"], man["objects_expected"], len(man["errors"])))
            print(f"group {stream} {y}-{m:02d}: ok {man['objects_ok']}/{man['objects_expected']} rows {man['rows']} errors {len(man['errors'])} decoded {man['decoded_this_run']} skipped {man['skipped_already_done']} {man['elapsed_seconds_this_run']}s", flush=True)
            pending.remove(g); progressed = True
            _write_global_manifest()
        if pending and not progressed:
            if not follow:
                print(f"{len(pending)} groups not ready (raw objects still downloading):", [(s, y, m) for s, y, m, _ in pending][:6], flush=True)
                break
            time.sleep(poll_s)
    _write_global_manifest()
    return {"groups": len(gs), "done": len(done), "pending": [(s, y, m) for s, y, m, _ in pending]}


def _write_global_manifest():
    import pandas as pd
    rows = []
    for man in sorted(CANON.glob(f"*/*/*/manifest.json")):
        m = read_json(man)
        for s in m["objects"]:
            rows.append({"stream": m["stream"], "year": m["year"], "month": m["month"], **{k: v for k, v in s.items() if k not in ("qc_flag_counts", "p_source_counts", "s1_class_counts", "tiwm_value_counts", "pof_counts", "obs_time_min_max", "received_min_max")}})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(CANON / "manifest.csv", index=False)
    atomic_json(CANON / "summary.json", {"generated": timestamp(), "objects": int(len(df)), "rows": int(df["rows"].sum()) if len(df) else 0, "raw_bytes": int(df["raw_bytes"].sum()) if len(df) else 0,
                                         "canonical_bytes": int(df["canonical_bytes"].sum()) if len(df) else 0, "decode_seconds": float(df["decode_seconds"].sum()) if len(df) else 0.0,
                                         "errors": int(sum(len(read_json(p)["errors"]) for p in CANON.glob("*/*/*/manifest.json")))})
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--follow", action="store_true"); ap.add_argument("--workers", type=int, default=DECODE_WORKERS); ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="groups as stream:YYYY:MM")
    a = ap.parse_args()
    only = [(x.split(":")[0], int(x.split(":")[1]), int(x.split(":")[2])) for x in a.only] if a.only else None
    r = run(follow=a.follow, workers=a.workers, only=only, force=a.force)
    print(json.dumps(r))
