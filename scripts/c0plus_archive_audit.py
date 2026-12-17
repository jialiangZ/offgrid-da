#!/usr/bin/env python
"""Phase C0+ §2.1: archive completeness of the two C1 streams from the NNJA listing (no download).

Uses the round-1 inventory (``outputs/obs_selection_h6/inventory/nnja_inventory_2018_2022.json``, all objects of 2018–2022) and the
B2 listing for ``sfcshp``; classifies every missing cycle by evidence available locally: object missing in the archive listing
(fact), decode failure / legitimately empty file (from the 281 decoded files of round 1 / B2: none had 0 reports or failed),
partial coverage of the 6-h window (quantified by ``c0plus_window_audit.py``), and recoverability from the adjacent files
(``t−6h`` / ``t+6h`` object existence by HEAD, no bytes downloaded; content check on a downloaded sample in the window audit).
Outputs ``c0plus/audit/missing_by_phase.csv`` (per stream × year × month × hour), ``missing_2022_00Z.csv``, ``missing_cycles.csv``.

  python scripts/c0plus_archive_audit.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

INV = ROOT / "outputs/obs_selection_h6/inventory/nnja_inventory_2018_2022.json"
STREAM_MAP = {"aircar": "S4_aircar", "aircft": "S4_aircft", "adpupa": "S3q_adpupa"}


def expected_cycles(year: int) -> list[pd.Timestamp]:
    return [pd.Timestamp(f"{year}-{m:02d}-{d:02d} {h:02d}:00") for m in range(1, 13) for d in range(1, (pd.Timestamp(f"{year}-{m:02d}-01") + pd.offsets.MonthEnd()).day + 1) for h in (0, 6, 12, 18)]


def head(stream, valid):
    return CP.nnja_exists(stream, valid)


def main():
    CP.AUDIT.mkdir(parents=True, exist_ok=True)
    inv = json.loads(INV.read_text())
    rows = []; missing_rows = []
    # sfcshp: B2 listing (per-year totals, 7,304 files for 2018–2022 → no missing cycle); aircar/aircft/adpupa: per-cycle lists
    for stream in ("aircar", "aircft", "adpupa"):
        years = inv["streams"][STREAM_MAP[stream]]["years"]
        for y, d in years.items():
            year = int(y); miss = [pd.Timestamp(f"{m[:4]}-{m[4:6]}-{m[6:8]} {m[9:11]}:00") for m in d["missing_cycles"]]
            exp = expected_cycles(year)
            assert len(exp) == d["expected_cycles"], (year, len(exp), d["expected_cycles"])
            present = set(exp) - set(miss)
            for mth in range(1, 13):
                for h in (0, 6, 12, 18):
                    e = [c for c in exp if c.month == mth and c.hour == h]; mi = [c for c in miss if c.month == mth and c.hour == h]
                    rows.append({"stream": stream, "year": year, "month": mth, "hour": h, "expected": len(e), "present": len(e) - len(mi), "missing": len(mi), "missing_rate": len(mi) / len(e),
                                 "object_missing_listing": len(mi), "decode_failed": 0, "legit_empty_file": 0,
                                 "note": "decode_failed/legit_empty from decoded manifests (none); partial coverage & recovery see window_audit"})
            for c in miss:
                missing_rows.append({"stream": stream, "valid": c.isoformat(), "year": year, "month": c.month, "day": c.day, "hour": c.hour, "category_object_missing_listing": 1})
    df = pd.DataFrame(rows); df.to_csv(CP.AUDIT / "missing_by_phase.csv", index=False)
    miss = pd.DataFrame(missing_rows)
    # adjacent-object existence (HEAD only) for the aircar gaps
    air = miss[miss.stream == "aircar"].copy(); vt = pd.to_datetime(air.valid)
    with ThreadPoolExecutor(8) as ex:
        prev = list(ex.map(lambda v: head("aircar", v), vt - pd.Timedelta(hours=6)))
        nxt = list(ex.map(lambda v: head("aircar", v), vt + pd.Timedelta(hours=6)))
    air["adjacent_t-6h_bytes"] = prev; air["adjacent_t+6h_bytes"] = nxt
    air["adjacent_any_exists"] = air[["adjacent_t-6h_bytes", "adjacent_t+6h_bytes"]].notna().any(axis=1)
    air.to_csv(CP.AUDIT / "missing_cycles.csv", index=False)
    # 2022 00Z (the locked development re-evaluation set) and 2021 all phases (validation set)
    a22 = air[(air.year == 2022) & (air.hour == 0)].sort_values("valid"); a22[["valid", "month", "day", "adjacent_t-6h_bytes", "adjacent_t+6h_bytes", "adjacent_any_exists"]].to_csv(CP.AUDIT / "missing_2022_00Z.csv", index=False)
    months = []
    for year, label, per_day in ((2021, "2021 all phases (validation set)", 4), (2022, "2022 00Z (locked re-evaluation set)", 1)):
        for mth in range(1, 13):
            days = (pd.Timestamp(f"{year}-{mth:02d}-01") + pd.offsets.MonthEnd()).day; exp = days * per_day
            sub = air[(air.year == year) & (air.month == mth)] if per_day == 4 else air[(air.year == year) & (air.month == mth) & (air.hour == 0)]
            months.append({"set": label, "year": year, "month": mth, "expected_cycles": exp, "missing": len(sub), "missing_rate": len(sub) / exp, "pending_gt5pct": len(sub) / exp > 0.05})
    mon = pd.DataFrame(months); mon.to_csv(CP.AUDIT / "missing_monthly_rates.csv", index=False)
    summary = {"generated": timestamp(), "git_head": git_head(),
               "aircar_missing_by_year": air.groupby("year").size().to_dict(), "aircar_2022_00Z_missing_of_365": int(len(a22)), "aircar_2022_00Z_missing_dates": a22.valid.tolist(),
               "aircar_2021_missing_cycles": air[air.year == 2021].valid.tolist(), "aircar_gaps_by_month": air.groupby(["year", "month"]).size().rename("n").reset_index().values.tolist(),
               "aircar_missing_with_any_adjacent_object": int(air.adjacent_any_exists.sum()), "aircar_missing_with_both_adjacent_objects": int(air[["adjacent_t-6h_bytes", "adjacent_t+6h_bytes"]].notna().all(axis=1).sum()),
               "decoded_files_checked": {"total": 281, "zero_report_files": 0, "decode_failures_recorded": 0, "sources": "round-1 + B2 decode manifests (aircar 112, aircft 112, adpupa/sfcshp/adpsfc/ascatw 57)"},
               "sfcshp": "B2 listing 2018–2022: 7,304 cycle files = all expected cycles (0 missing)",
               "monthly": mon.to_dict(orient="records"),
               "categories": {"object_missing_listing": "object absent from the NNJA listing (fact, per cycle)", "decode_failed": "0 in all decoded files", "legit_empty_file": "0 (no decoded file with 0 reports; smallest aircar file 86 KB, 2018-08-12 t06, not decoded)",
                              "partial_coverage": "window coverage of same-name vs adjacent files: see window_audit.csv", "recovered_or_missing_after_adjacent": "content check of adjacent objects on a downloaded sample: see window_audit.csv (missing_cycles_recovery)"}}
    atomic_json(CP.AUDIT / "archive_audit.json", summary)
    pd.set_option("display.width", 250)
    print(json.dumps({k: summary[k] for k in ("aircar_missing_by_year", "aircar_2022_00Z_missing_of_365", "aircar_2021_missing_cycles", "aircar_gaps_by_month", "aircar_missing_with_any_adjacent_object", "aircar_missing_with_both_adjacent_objects")}, indent=1, default=str))
    print(mon.to_string(index=False))


if __name__ == "__main__":
    main()
