"""Cross-alias scan and exclusion list for the new METAR caches.

Two station names are treated as aliases when they share a location (lat/lon rounded to 0.02 deg, i.e. ~2 km) in the
same cycle.  When the deterministic context/heldout roles of the co-located names differ, the context-role alias is
a leakage risk for station-space evaluation (its heldout twin is at the same place).  Conservative handling required
by the plan (§A.6): drop the context-role alias from model INPUT; the held-out twin stays in the (unchanged)
evaluation set.  The scan is run on a stratified sample of cycles (day 15, 00/12 UTC, every month of the data
years) and the resulting exclusion list is frozen in the protocol before any training.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..data.stations import station_role
from ..data.metar_multivar import POLICY
from .common import OUT, atomic_json, timestamp, git_head
from . import metar_timeline as mt

ALIAS_PATH = OUT / "metar_cache" / "alias_exclusion.json"


def scan_cycles(cycles) -> list[dict]:
    hist = mt.MetarHistory(allow_download=False)
    groups = {}
    scanned = []
    for valid in cycles:
        raw = hist.read(valid, 1)
        if raw is None:
            scanned.append({"valid": pd.Timestamp(valid).isoformat(), "status": "missing partitions"}); continue
        a = mt.station_aliases(raw, valid)
        scanned.append({"valid": pd.Timestamp(valid).isoformat(), "stations": a["stations"], "co_located_groups": a["co_located_groups_distinct_names"], "mixed_role_groups": a["n_mixed_role_groups"]})
        for g in a["mixed_role_groups"]:
            key = tuple(g["names"])
            e = groups.setdefault(key, {"names": list(g["names"]), "roles": g["roles"], "lat": g["lat"], "lon": g["lon"], "cycles": []})
            e["cycles"].append(pd.Timestamp(valid).isoformat())
    return [{"names": v["names"], "roles": v["roles"], "lat": v["lat"], "lon": v["lon"], "n_cycles": len(v["cycles"]), "first": v["cycles"][0], "last": v["cycles"][-1]} for v in groups.values()], scanned


def freeze(sample_cycles=None) -> dict:
    if sample_cycles is None:
        sample_cycles = [pd.Timestamp(f"{y}-{m:02d}-15T{h:02d}:00") for y in range(2018, 2023) for m in range(1, 13) for h in (0, 12)]
    groups, scanned = scan_cycles(sample_cycles)
    exclude = sorted({n for g in groups for n, r in g["roles"].items() if r == "context"})
    keep_heldout = sorted({n for g in groups for n, r in g["roles"].items() if r == "heldout"})
    out = {"generated": timestamp(), "git_head": git_head(), "rule": "co-located (0.02 deg) distinct names with mixed context/heldout roles: drop the context-role name from model input; "
           "held-out twin stays in the evaluation set (unchanged)", "sample_cycles": [pd.Timestamp(c).isoformat() for c in sample_cycles],
           "groups": groups, "exclude_from_input": exclude, "heldout_twins": keep_heldout, "scan": scanned,
           "note": "aliases are old/new ICAO codes at the same site (e.g. Canadian CW** -> CY** renames, Palau PTPN/PTTP)"}
    atomic_json(ALIAS_PATH, out)
    return out


def load_exclusion() -> tuple[set, dict]:
    if not ALIAS_PATH.exists():
        raise FileNotFoundError("alias_exclusion.json missing: run freeze() before building caches")
    d = json.loads(ALIAS_PATH.read_text())
    return set(d["exclude_from_input"]), d
