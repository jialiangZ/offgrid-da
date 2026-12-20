"""R4 — coverage classes by the *required shard set* of every cycle (mutually exclusive, summing to the theoretical count) and
R5 — reconciliation of the V1.0 freeze manifest with the per-cycle V1 availability table.  The C+ audit columns mixed "registered"
and "readable_local" (overlap → negative "missing"); the corrected classification is written into the Plan E run directory and the
C+ report receives an erratum pointer (its files are not rewritten).

Classes per (cycle, source):  complete  — every required shard available (local or listed)
                              partial   — some required shards available
                              fully_missing — none available (source archive gap)
                              unknown   — undecidable from metadata
                              not_produced — backgrounds this round has not generated (not a source gap)
                              not_required — observations for NC-only years
Local / remote listed separately: complete_local (all required shards on disk), complete_remote_only.
Gap categories (separate columns, evidence-based): archive_gap (listing lacks the object), download_failed, decode_failed,
empty_after_window_qc (decoded but no record in the strict window / after QC); 2023 observations are listing-only this round.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import common as C

AVAILABLE = {"ok", "local", "reused", "listed", "listed_regrid_required", "invariant"}
PARTIAL = {"partial_local", "partial_listed"}
MISSING = {"remote_missing", "absent"}
UNKNOWN = {"unknown"}
OBS_SOURCES = ("metar", "aircar", "sfcshp")
STATE_SOURCES = ("aifs_input_t-12h", "aifs_input_t-6h", "aifs_background", "era5_1p5")


def classify_status(status: str, source: str, role: str) -> str:
    if status in AVAILABLE:
        return "complete"
    if status in PARTIAL:
        return "partial"
    if status in MISSING:
        return "fully_missing"
    if status in UNKNOWN:
        return "unknown"
    if status == "not_downloaded":
        return "not_produced"
    if status == "not_required":
        return "not_required"
    raise ValueError(f"unmapped status {status!r} for {source}")


def coverage_classes(manifest_csv: Path, v1_availability_csv: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """``manifest_csv``: the C+ ``split_manifest.csv`` (per-cycle statuses).  Returns (per year×month×phase×source long table with
    mutually exclusive counts, per-year table, checks)."""
    t = pd.read_csv(manifest_csv)
    sources = STATE_SOURCES + OBS_SOURCES
    rows = []
    for (y, m, ph), g in t.groupby(["year", "month", "phase_utc"]):
        role = g["role"].iloc[0]; n = len(g)
        for s in sources:
            cls = g[s].map(lambda v: classify_status(v, s, role)).value_counts()
            r = {"year": int(y), "month": int(m), "phase_utc": int(ph), "role": role, "source": s, "theoretical": n}
            for k in ("complete", "partial", "fully_missing", "unknown", "not_produced", "not_required"):
                r[k] = int(cls.get(k, 0))
            r["complete_local"] = int(((g[s].isin({"ok", "local", "reused"}))).sum())
            r["complete_remote_only"] = r["complete"] - r["complete_local"]
            r["sum_check"] = sum(r[k] for k in ("complete", "partial", "fully_missing", "unknown", "not_produced", "not_required")) == n
            rows.append(r)
    long = pd.DataFrame(rows)
    yr = long.drop(columns=["month", "phase_utc"]).groupby(["year", "role", "source"]).sum().reset_index()
    yr["sum_check"] = yr.apply(lambda r: sum(r[k] for k in ("complete", "partial", "fully_missing", "unknown", "not_produced", "not_required")) == r["theoretical"], axis=1)
    checks = {"all_cells_sum_to_theoretical": bool(long["sum_check"].all() and yr["sum_check"].all()), "n_cells": len(long)}
    return long, yr, checks


def gap_categories(manifest_csv: Path, v1_availability_csv: Path) -> pd.DataFrame:
    """Per cycle (2018–2023) and observation source: archive_gap / download_failed / decode_failed / empty_after_window_qc / ok /
    not_assessed (2023: listing only).  2018–2022 from the V1 per-cycle view statuses; 2023 from the S3 listing."""
    t = pd.read_csv(manifest_csv); v1 = pd.read_csv(v1_availability_csv)
    v1m = {"aircar": ("aircraft_archive_status", "aircraft_view_status"), "sfcshp": ("drifter_archive_status", "drifter_view_status"), "metar": (None, "metar_status")}
    v1 = v1[v1["split"] != "sealed"].copy(); v1["sample_id"] = v1["valid"].map(lambda s: pd.Timestamp(s).strftime("%Y%m%dT%H") + "Z")
    idx = v1.set_index("sample_id")
    out = []
    for _, r in t.iterrows():
        if r["year"] < 2018 or r["role"] == "nc_train":
            continue
        for s in OBS_SOURCES:
            cat = None
            if r["year"] <= 2022:
                arc, view = v1m[s]; row = idx.loc[r["sample_id"]] if r["sample_id"] in idx.index else None
                if row is None:
                    cat = "not_in_v1_table"
                else:
                    vs = row[view] if view else None
                    if vs == "ok":
                        cat = "ok" if (s == "metar" or int(row.get(f"{s}_records", 1) or 0) > 0) else "empty_after_window_qc"
                    elif vs in ("partial_archive", "archive_missing"):
                        cat = "archive_gap"
                    elif vs == "decode_failed":
                        cat = "decode_failed"
                    elif vs == "empty":
                        cat = "empty_after_window_qc"
                    else:
                        cat = f"other:{vs}"
            else:
                st = r[s]
                cat = {"listed": "ok_listing_only", "partial_listed": "archive_gap", "remote_missing": "archive_gap"}.get(st, f"other:{st}")
            out.append({"sample_id": r["sample_id"], "year": int(r["year"]), "month": int(r["month"]), "phase_utc": int(r["phase_utc"]), "role": r["role"], "source": s, "category": cat,
                        "download_failed": False, "decode_failed": cat == "decode_failed"})
    return pd.DataFrame(out)


def run_d41(run_dir: Path, manifest_csv: Path, v1_availability_csv: Path) -> dict:
    out = run_dir / "d41"; out.mkdir(parents=True, exist_ok=True)
    long, yr, checks = coverage_classes(manifest_csv)
    long.to_csv(out / "coverage_classes_month_phase.csv", index=False); yr.to_csv(out / "coverage_classes_by_year.csv", index=False)
    gaps = gap_categories(manifest_csv, v1_availability_csv); gaps.to_csv(out / "gap_categories.csv", index=False)
    # 2023 anchor (plan E R4): 1,100 objects, 1,095 complete, 10 partial, 355 fully missing, 365 non-complete, 349 fully missing in Apr–Jun
    y23 = yr[(yr.year == 2023)]
    air = y23[y23.source == "aircar"].iloc[0]
    g23 = gaps[(gaps.year == 2023) & (gaps.source == "aircar")]
    fm_month = g23[g23.category == "archive_gap"].groupby("month").size().to_dict()
    anchor = {"objects_listed": 1100, "complete": int(air["complete"]), "partial": int(air["partial"]), "fully_missing": int(air["fully_missing"]), "non_complete": int(air["partial"] + air["fully_missing"]),
              "fully_missing_by_month_archive_gap_rows": fm_month, "note": "archive_gap rows = partial + fully missing cycles; the per-month split of fully-missing comes from the manifest statuses"}
    t = pd.read_csv(manifest_csv); fm = t[(t.year == 2023) & (t.aircar == "remote_missing")]
    anchor["fully_missing_by_month"] = {int(k): int(v) for k, v in fm.groupby("month").size().items()}
    anchor["fully_missing_apr_jun"] = int(fm["month"].isin([4, 5, 6]).sum())
    anchor["matches_plan_anchor"] = bool(anchor["complete"] == 1095 and anchor["partial"] == 10 and anchor["fully_missing"] == 355 and anchor["non_complete"] == 365 and anchor["fully_missing_apr_jun"] == 349)
    anchor["window_rule"] = "a cycle needs the objects of t−6 h and t (two shards); 2023-01-01T00Z uses the local 2022-12-31T18Z object (cross-year boundary dependency); a cycle with one shard is partial, with none fully missing — listing status only, nothing downloaded"
    doc = {"generated": C.timestamp(), "git_head": C.git_head(), "checks": checks, "anchor_2023_aircar": anchor,
           "rules": {"classes": "complete / partial / fully_missing / unknown / not_produced / not_required — mutually exclusive, sum = theoretical per cell", "local_vs_remote": "complete_local counts cycles whose required shards are all on disk; complete_remote_only = complete − complete_local",
                     "gap_categories": "archive_gap (source listing lacks the object) / download_failed / decode_failed / empty_after_window_qc (decoded, no record in the strict window after QC) / ok / ok_listing_only (2023, listing only this round)",
                     "erratum_cplus": "the C+ availability table's *_missing column subtracted registered (which already included local files) → negative values; superseded by this classification"}}
    C.atomic_json(out / "coverage_classes.json", doc)
    return doc


# ---------------------------------------------------------------------------------------------- R5: V1 reconciliation
def run_r5(run_dir: Path) -> dict:
    v1 = C.read_json(C.ROOT / "outputs/dataset_v1/freeze/v1.0/split_manifest.json"); av = pd.read_csv(C.ROOT / "outputs/dataset_v1/audit/availability.csv")
    per_year = {int(y): {"archive_missing": int((g.aircraft_archive_status == "archive_missing").sum()), "partial": int((g.aircraft_archive_status == "partial_archive").sum())} for y, g in av.groupby("year") if int(y) <= 2022}   # 2023 rows are listing-only (sealed), not part of the V1 reconciliation
    man = {k: {"years": v1[k]["years"], "archive_missing": v1[k]["aircraft_archive_missing"], "partial": v1[k]["aircraft_partial"]} for k in ("train", "val", "test")}
    train_sum = {kk: sum(per_year[y][kk] for y in (2018, 2019, 2020)) for kk in ("archive_missing", "partial")}
    by_id = {}
    for y in (2018, 2019, 2020, 2021, 2022):
        g = av[(av.year == y) & (av.aircraft_archive_status != "ok")]
        by_id[str(y)] = sorted(g["valid"].str.slice(0, 13).tolist())
    doc = {"generated": C.timestamp(), "git_head": C.git_head(), "v1_freeze_manifest": man, "v1_availability_per_year": per_year,
           "train_2018_2020_sum": train_sum,
           "finding": {"train_manifest_equals_2018_2020_sum": bool(train_sum["archive_missing"] == man["train"]["archive_missing"] and train_sum["partial"] == man["train"]["partial"]),
                       "val_2021_matches": bool(per_year[2021]["archive_missing"] == 28 and per_year[2021]["partial"] == 8), "test_2022_matches": bool(per_year[2022]["archive_missing"] == 119 and per_year[2022]["partial"] == 4),
                       "per_year_non_complete": {str(y): per_year[y]["archive_missing"] + per_year[y]["partial"] for y in per_year}},
           "erratum": "C+ report §3.1 (2026-12-20) stated the V1 freeze manifest lists '2018: 10 + 22'. The manifest key is 'train' = 2018–2020 aggregate (10 = 3 + 0 + 7 fully missing; 22 = 6 + 0 + 16 partial); there is no inconsistency inside V1. The per-cycle V1 availability table (3 + 6 for 2018; 0 for 2019; 23 for 2020; 36 for 2021; 123 for 2022) is the correct per-year figure and matches the C+ per-cycle audit.",
           "non_complete_ids_by_year": by_id, "action": "diagnosis only — no observation is added, repaired or removed; the V1 files are kept unchanged"}
    C.atomic_json(run_dir / "d41/v1_reconciliation_r5.json", doc)
    return doc


# ---------------------------------------------------------------------------------------------- R6: resource plan (object union − verified reusable)
def run_r6(run_dir: Path) -> dict:
    """Planned external transfer as the union of required objects minus items that already exist with a verified sha (R6):
    2017 ERA5 (4 shards), the 2017-12-31 12Z frame (in the 2018 input dir), the 14 D3-pilot frames of 2008-01-01 / 2012-02-29 /
    2017-12-31, the 2022-12-31 12/18 frames and the 2023-01-01T00 trailing background state.  Reconciles the C+ estimate (2,967.9 GiB)."""
    from . import months as M
    items = []
    def add(name, path, kind):
        p = Path(path)
        if p.exists():
            items.append({"name": name, "path": str(p), "kind": kind, "bytes": p.stat().st_size, "sha256": C.sha256_file(p), "verified": True})
        else:
            items.append({"name": name, "path": str(p), "kind": kind, "bytes": None, "sha256": None, "verified": False})
    for h in (0, 6, 12, 18):
        add(f"era5_240_2017_{h}h.nc", C.ERA5_ARCHES_DIR / f"era5_240_2017_{h}h.nc", "era5_1p5")
    add("frame_2017123112", C.AIFS_INPUTS / "2018/2017123112.npy.zst", "aifs_frame")
    for pil, stamps in (("y2008", ["2007123112", "2007123118", "2008010100", "2008010106", "2008010112"]), ("y2012", ["2012022812", "2012022818", "2012022900", "2012022906", "2012022912"]), ("y2017", ["2017123012", "2017123018", "2017123100", "2017123106"])):
        for st in stamps:
            add(f"pilot_{pil}_{st}", C.CPLUS_RUN / f"pilot/{pil}/download/{pil[1:]}/{st}.npy.zst", "aifs_frame")
    for st in ("2022123112", "2022123118"):
        add(f"frame_{st}", C.AIFS_INPUTS / f"2022/{st}.npy.zst", "aifs_frame_2023_boundary")
    add("state_20230101T00 (2022 run trailing state)", C.AIFS_EXP / "data/bg_aifs_2022/state_20230101T00.npz", "aifs_background_2023")
    frame_GiB = 0.202
    nc_frames = 14614; reused_frames = sum(1 for it in items if it["kind"] == "aifs_frame" and it["verified"])
    plan = {"nc_frames_total": nc_frames, "nc_frames_reusable_verified": reused_frames, "nc_frames_to_fetch": nc_frames - reused_frames, "nc_frames_GiB": round((nc_frames - reused_frames) * frame_GiB, 1),
            "era5_years_to_fetch": 9, "era5_GiB": round(9 * 13.9, 1), "era5_2017_reused": all(it["verified"] for it in items if it["kind"] == "era5_1p5"),
            "frames_2023_to_fetch": 1460, "frames_2023_GiB": round(1460 * frame_GiB, 1), "frames_2023_boundary_reused": sum(1 for it in items if it["kind"] == "aifs_frame_2023_boundary" and it["verified"]),
            "trailing_2023_background_reused": next((it["verified"] for it in items if it["kind"] == "aifs_background_2023"), False),
            "nnja_2023_objects": 2560, "nnja_2023_GiB": 27.6, "metar_2023_partitions": 8760, "metar_2023_GiB": 2.4}
    plan["external_transfer_TiB_planned"] = round((plan["nc_frames_GiB"] + plan["era5_GiB"] + plan["frames_2023_GiB"] + plan["nnja_2023_GiB"] + plan["metar_2023_GiB"]) / 1024, 3)
    plan["cplus_estimate_GiB"] = 2967.9; plan["cplus_estimate_TiB"] = round(2967.9 / 1024, 3); plan["budget_TiB"] = C.BUDGET["external_transfer_TiB"]
    plan["within_budget"] = plan["external_transfer_TiB_planned"] < C.BUDGET["external_transfer_TiB"]
    plan["reusable_items"] = items
    plan["gpu_plan"] = {"nc_backgrounds": 14612, "backgrounds_2023": 1460, "replays": 120, "calibration_cycles": 32, "s_per_output_measured": 4.6, "gpu_hours_estimate": round((14612 + 1460) * 4.6 / 3600 + 120 * 8 / 3600 + 32 * 3 * 8 / 3600, 2), "budget_hours": C.BUDGET["gpu_hours"]}
    plan["hdd_plan"] = {"persistent_TiB": round((14612 + 1460) * 8.23 / 2 ** 20 + 10 * 13.9 / 1024 + 0.04, 2), "transient_frames_peak_TiB": round(2 * 128 * 0.202 / 1024, 3), "budget_TiB": C.BUDGET["hdd_peak_TiB"]}
    plan["rule"] = "real transfer bytes incl. retries, cold/warm cache, serial/parallel wall clock and GPU seconds are recorded per event in ledger/events.jsonl; reused items are not charged again"
    C.atomic_json(run_dir / "d41/resource_plan_r6.json", plan)
    return plan
