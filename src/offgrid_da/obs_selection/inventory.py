"""Remote file inventory of NNJA streams 2018–2022 (listing only; plan §A1.1).

Pages through S3 ``ListObjectsV2`` per stream/year, parses the 6-hourly cycle from each key, de-duplicates keys and
aggregates per stream × year × month: file count, bytes, size quantiles, cycles present / expected / missing, distinct
name patterns (versions).  The full key/size listing is kept as JSON so missing cycles and versions stay auditable.
"""
from __future__ import annotations

import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import (CYCLES_5Y, NNJA_BUCKET, OUT, STREAMS, YEARS, atomic_json, cycle_of_key, expected_cycles, timestamp, git_head)

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
INV_DIR = OUT / "inventory"


def _list_pages(prefix: str, max_pages: int = 400):
    """All (key, size, last_modified) under prefix — paged, de-duplicated by key (first occurrence wins)."""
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
            if k in seen:
                continue
            seen[k] = (int(c.find(NS + "Size").text), c.find(NS + "LastModified").text)
        tok = root.find(NS + "NextContinuationToken")
        if tok is None:
            break
        token = tok.text
    return seen, pages


def _pattern(key: str) -> str:
    """File-name pattern with the cycle stamp masked (to detect version / naming variants)."""
    return re.sub(r"\d{8}\.t\d{2}z", "YYYYMMDD.tHHz", key.rsplit("/", 1)[-1])


def run(streams: list[str] | None = None, years=YEARS) -> dict:
    full = {"generated": timestamp(), "git_head": git_head(), "bucket": "s3://noaa-reanalyses-pds", "method": "ListObjectsV2 listing only; no object downloaded",
            "years": list(years), "streams": {}}
    rows = []
    for stream in streams or list(STREAMS):
        s = STREAMS[stream]
        full["streams"][stream] = {"prefix": s["prefix"], "candidate": s["candidate"], "note": s["note"], "years": {}}
        for y in years:
            seen, pages = _list_pages(f"{s['prefix']}/{y}/")
            per_month = defaultdict(lambda: {"keys": [], "bytes": 0})
            cycles = defaultdict(list); patterns = defaultdict(int); odd = []
            for k, (sz, lm) in sorted(seen.items()):
                parts = k.split("/")
                if not parts[-1] or parts[-1].endswith(".md") or "/log/" in k:
                    odd.append(k); continue
                cyc = cycle_of_key(k)
                if cyc is None:
                    odd.append(k); continue
                per_month[cyc[:6]]["keys"].append({"key": k, "bytes": sz, "last_modified": lm}); per_month[cyc[:6]]["bytes"] += sz
                cycles[cyc].append(k); patterns[_pattern(k)] += 1
            sizes = np.array([sz for k, (sz, _) in seen.items() if cycle_of_key(k)], dtype=float)
            exp = expected_cycles(y)
            missing = sorted(exp - set(cycles)); dup = {c: ks for c, ks in cycles.items() if len(ks) > 1}
            months = {}
            for mo in range(1, 13):
                mm = f"{mo:02d}"; pm = per_month[f"{y}{mm}"]
                msz = np.array([x["bytes"] for x in pm["keys"]], dtype=float)
                mcyc = {cycle_of_key(x["key"]) for x in pm["keys"]}
                months[mm] = {"n_files": len(pm["keys"]), "bytes": int(pm["bytes"]), "median_bytes": float(np.median(msz)) if len(msz) else None,
                              "min_bytes": int(msz.min()) if len(msz) else None, "max_bytes": int(msz.max()) if len(msz) else None,
                              "cycles_present": len(mcyc), "expected_cycles": int(len([c for c in exp if c[:6] == f"{y}{mm}"])),
                              "missing_cycles": sorted(c for c in missing if c[:6] == f"{y}{mm}")}
                rows.append({"stream": stream, "candidate": s["candidate"], "year": y, "month": int(mm), "n_files": months[mm]["n_files"], "bytes": months[mm]["bytes"],
                             "median_bytes": months[mm]["median_bytes"], "min_bytes": months[mm]["min_bytes"], "max_bytes": months[mm]["max_bytes"],
                             "cycles_present": months[mm]["cycles_present"], "expected_cycles": months[mm]["expected_cycles"], "n_missing_cycles": len(months[mm]["missing_cycles"]),
                             "missing_cycles": " ".join(months[mm]["missing_cycles"]), "patterns": ";".join(sorted(patterns)), "pages_listed": pages})
            full["streams"][stream]["years"][str(y)] = {
                "n_objects_listed": len(seen), "pages": pages, "n_cycle_files": int(len(sizes)), "bytes": int(sizes.sum()),
                "median_bytes": float(np.median(sizes)) if len(sizes) else None, "min_bytes": int(sizes.min()) if len(sizes) else None, "max_bytes": int(sizes.max()) if len(sizes) else None,
                "cycles_present": len(cycles), "expected_cycles": len(exp), "missing_cycles": missing, "n_missing_cycles": len(missing),
                "duplicate_cycles": {c: ks for c, ks in dup.items()}, "patterns": dict(patterns), "odd_keys": odd[:50], "n_odd_keys": len(odd),
                "first_cycle": min(cycles) if cycles else None, "last_cycle": max(cycles) if cycles else None,
                "last_modified_range": [min(lm for _, (_, lm) in seen.items()) if seen else None, max(lm for _, (_, lm) in seen.items()) if seen else None],
                "months": months}
            print(f"{stream} {y}: files {len(sizes)} cycles {len(cycles)}/{len(exp)} missing {len(missing)} bytes {sizes.sum()/2**30:.2f} GiB median {np.median(sizes)/2**20 if len(sizes) else 0:.2f} MiB pages {pages}", flush=True)
    df = pd.DataFrame(rows)
    INV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(INV_DIR / "source_inventory_monthly.csv", index=False)
    atomic_json(INV_DIR / "nnja_inventory_2018_2022.json", full)
    return full


def source_inventory_table(full: dict) -> pd.DataFrame:
    """Per stream × year: files, GiB, cycles present/missing, median MiB, five-year totals, and a 5-year extrapolation
    to the 7,304-cycle cap (missing cycles counted as gaps, never as zero bytes)."""
    rows = []
    for stream, sd in full["streams"].items():
        tot_bytes = tot_files = tot_cycles = tot_missing = 0
        for y, d in sd["years"].items():
            rows.append({"stream": stream, "candidate": sd["candidate"], "year": int(y), "n_files": d["n_cycle_files"], "bytes": d["bytes"], "GiB": d["bytes"] / 2 ** 30,
                         "median_MiB": (d["median_bytes"] or 0) / 2 ** 20, "cycles_present": d["cycles_present"], "expected_cycles": d["expected_cycles"],
                         "n_missing_cycles": d["n_missing_cycles"], "missing_cycles": " ".join(d["missing_cycles"][:40]) + (" …" if d["n_missing_cycles"] > 40 else ""),
                         "patterns": ";".join(sorted(d["patterns"])), "n_duplicate_cycles": len(d["duplicate_cycles"]), "n_odd_keys": d["n_odd_keys"]})
            tot_bytes += d["bytes"]; tot_files += d["n_cycle_files"]; tot_cycles += d["cycles_present"]; tot_missing += d["n_missing_cycles"]
        mean_bytes = tot_bytes / tot_cycles if tot_cycles else 0.0
        rows.append({"stream": stream, "candidate": sd["candidate"], "year": "2018-2022", "n_files": tot_files, "bytes": tot_bytes, "GiB": tot_bytes / 2 ** 30,
                     "median_MiB": np.nan, "cycles_present": tot_cycles, "expected_cycles": CYCLES_5Y, "n_missing_cycles": tot_missing, "missing_cycles": "", "patterns": "", "n_duplicate_cycles": 0, "n_odd_keys": 0,
                     "mean_MiB_per_cycle": mean_bytes / 2 ** 20, "GiB_if_all_7304_cycles": mean_bytes * CYCLES_5Y / 2 ** 30,
                     "first_cycle": next((d["first_cycle"] for d in sd["years"].values() if d["first_cycle"]), None),
                     "last_cycle": next((d["last_cycle"] for d in reversed(list(sd["years"].values())) if d["last_cycle"]), None)})
    df = pd.DataFrame(rows)
    INV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(INV_DIR / "source_inventory.csv", index=False)
    return df


if __name__ == "__main__":
    full = run()
    print(source_inventory_table(full).to_string())
