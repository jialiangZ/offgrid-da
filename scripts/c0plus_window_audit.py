#!/usr/bin/env python
"""Phase C0+ §2.2: time-window / archive audit with the ADJACENT NNJA files (t−6h, t+6h), under the C0+ 1 GiB ledger.

  python scripts/c0plus_window_audit.py fetch      # download the adjacent objects (HEAD-checked, ledgered) and decode them (venv-bufr)  [tmux]
  python scripts/c0plus_window_audit.py analyse    # same-name vs widened (t−6h, t, t+6h) comparison through the production QC / dedup / thinning

Finding that triggered the production change: every NNJA ``bufr_d`` file named t spans obs times of about t−3h15 … t+3h15, so the
C0 reader (same-name file only) lost every compliant report older than ≈3 h.  The production reader now selects the exact file names
t−6h, t and t+6h (``common.read_range_files``); the time rule ``t−6h < obs ≤ t`` and ``received ≤ t+30 min`` is enforced by the
unchanged production QC, never inferred from file names.  ``analyse`` compares, per cycle: the old same-name read, the widened read
pushed through the unchanged pipeline, and the new production reader (must equal the widened read); it reports the partition of the
strict set over the files, the receipt ranges per file, cross-file duplicates (production dedup key) and their value agreement, the
per-hour-slot token counts and the token age distribution (innovations use the AIFS background valid at t: asynchronous for older
reports).  A recovery check runs the pipeline on the adjacent files of aircar cycles that are missing from the archive.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head, VENV_BUFR  # noqa: E402
from offgrid_da.obs_selection import b2 as B  # noqa: E402
import h6_sources_lib as hlib  # noqa: E402

PILOT = pd.Timestamp("2021-01-15")
DESIGN = [pd.Timestamp(c) for c in ("2020-01-05T00", "2020-01-15T06", "2020-01-25T12", "2020-02-25T18")]
RECOVERY = {"aircar": [pd.Timestamp(c) for c in ("2022-03-22T00", "2022-04-01T00", "2022-04-30T18", "2021-07-25T00", "2021-07-26T18")]}
TAGS = {"aircar": ("aircraft", "aircar_adj"), "sfcshp": ("surface", "sfcshp_adj")}
RAW_DIRS = {"aircar": [CP.RAW / "aircar", B.B2_RAW / "S4_aircar", ROOT / "outputs/obs_selection_h6/raw/S4_aircar"], "sfcshp": [CP.RAW / "sfcshp", B.B2_RAW / "S1_sfcshp", ROOT / "outputs/obs_selection_h6/raw/S1_sfcshp"]}
PARQUETS = {"aircar": sorted(B.B2_DECODED.glob("aircar_*_reports.parquet")) + sorted((ROOT / "outputs/obs_selection_h6/decoded").glob("aircar_*_reports.parquet")) + sorted(CP.DECODED.glob("aircar_*_reports.parquet")),
            "sfcshp": sorted(B.B2_DECODED.glob("sfcshp_*_reports.parquet")) + sorted(B.B2_DECODED.glob("S1_sfcshp_*_reports.parquet")) + sorted((ROOT / "outputs/obs_selection_h6/decoded").glob("S1_sfcshp_*_reports.parquet")) + sorted(CP.DECODED.glob("sfcshp_*_reports.parquet"))}


def name(stream, v):
    v = pd.Timestamp(v); return f"gdas.{v.strftime('%Y%m%d')}.t{v.hour:02d}z.{stream}.bufr_d.nr"


def raw_path(stream, v):
    for d in RAW_DIRS[stream]:
        if (d / name(stream, v)).exists():
            return d / name(stream, v)
    return CP.RAW / stream / name(stream, v)


def cycles_for(stream):
    """Audit cycles with their (t−6h, t, t+6h) files: the 2021-01-15 phases (aircar; 00Z crosses the day boundary) + the 2020 design cycles."""
    out = {}
    for v in [PILOT + pd.Timedelta(hours=h) for h in (0, 6, 12, 18)] + DESIGN:
        if stream == "sfcshp" and v.year == 2021 and v.hour != 0:
            continue                                                   # sfcshp same-name file only decoded for 2021-01-15T00
        out[v] = [v - pd.Timedelta(hours=6), v, v + pd.Timedelta(hours=6)]
    return out


def fetch_plan():
    """(stream, file cycle, note): t−6h file of every 2020 design cycle (both streams) so the caches can be rebuilt with the widened read
    range; the 2021-01-15 adjacent files (cross-day boundary); one t+6h sample per stream (expected to add nothing); recovery sample."""
    plan = {}
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text()); design = [pd.Timestamp(c) for c in idx["validation_cycles"]]
    for stream in ("aircar", "sfcshp"):
        for v in design:
            plan[(stream, v - pd.Timedelta(hours=6))] = "t-6h file of design cycle " + v.isoformat()
        for v, files in cycles_for(stream).items():
            for f in files:
                plan.setdefault((stream, f), "adjacent of " + v.isoformat())
        plan.setdefault((stream, DESIGN[0] + pd.Timedelta(hours=6)), "t+6h sample (expected 0 compliant rows)")
        for v in RECOVERY.get(stream, []):
            for f in (v - pd.Timedelta(hours=6), v + pd.Timedelta(hours=6)):
                if CP.nnja_exists(stream, f) is not None:
                    plan.setdefault((stream, f), "recovery check for missing cycle " + v.isoformat())
    return [(s_, f, note) for (s_, f), note in sorted(plan.items())]


def cmd_fetch(a):
    plan = []; missing = []
    for s_, f, n in fetch_plan():
        if raw_path(s_, f).exists():
            continue
        if CP.nnja_exists(s_, f) is None:                            # object absent from the archive: recorded, not fetched (C0+ ledger untouched)
            missing.append({"stream": s_, "file": name(s_, f), "note": n}); continue
        plan.append((s_, f, n))
    print("to fetch:", len(plan), "objects | absent in archive:", len(missing), flush=True)
    atomic_json(CP.AUDIT / "window_fetch_plan.json", {"generated": timestamp(), "fetched": [{"stream": s_, "file": name(s_, f), "note": n} for s_, f, n in plan], "absent_in_archive": missing})
    CP.RAW.mkdir(parents=True, exist_ok=True); CP.DECODED.mkdir(parents=True, exist_ok=True)
    for stream, f, note in plan:
        url, key = CP.nnja_url(stream, f); p = CP.fetch(url, CP.RAW / stream / name(stream, f), note=note)
        print(timestamp(), stream, name(stream, f), f"{p.stat().st_size / 2 ** 20:.1f} MiB", "| ledger", f"{CP.used_bytes() / 2 ** 20:.0f} MiB", flush=True)
    procs = []                                                          # decode: 4 parallel pybufrkit processes per stream (isolated venv), tags <tag>_0..3
    for stream, (kind, tag) in TAGS.items():
        files = sorted(str(p) for p in (CP.RAW / stream).glob("gdas.*"))
        for i, chunk in enumerate([files[j::4] for j in range(4)]):
            if chunk:
                procs.append(subprocess.Popen([str(VENV_BUFR), "-m", "offgrid_da.obs_selection.decode", "decode", kind, *chunk, "--out", str(CP.DECODED), "--tag", f"{tag}_{i}"],
                                              env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, cwd=ROOT))
    t0 = time.time(); rcs = [pr.wait() for pr in procs]
    print(timestamp(), "decode rcs", rcs, "in", f"{time.time() - t0:.0f}s", flush=True)
    print("fetch+decode done; ledger MiB", round(CP.used_bytes() / 2 ** 20, 1), flush=True)
    if any(rcs):
        raise SystemExit(1)


def _load(stream):
    return pd.concat([pd.read_parquet(p) for p in PARQUETS[stream] if p.exists()], ignore_index=True)


AGE_COL = {"aircraft": 4, "drifter": 3, "aircar": 4, "sfcshp": 3}     # index of age_h (normalised by 6 h) in the two layouts (by source or stream name)


def _slot_counts(block, source):
    age = block["features"][:, AGE_COL[source]].numpy() * 6
    return [int(((age > h) & (age <= h + 1)).sum()) for h in range(6)]


def _pipeline(mod, valid, df, source):
    block, f = mod.build_cycle(valid, df)
    has = bool(block["mask"].any()); age = block["features"][:, AGE_COL[source]].numpy() * 6
    return {"status": f["status"], "n_raw": f.get("n_raw", 0), "n_future_after_t": f.get("n_future_after_t", 0), "n_strict": f.get("n_strict_receipt_le_t30", 0),
            "n_after_dedup": f.get("n_after_dedup", 0), "n_tokens": int(block["mask"].sum()), "n_platforms": f.get("n_platforms", 0), "files": f.get("files", []),
            "slots": _slot_counts(block, source) if has else [0] * 6, "age_p50_h": float(np.median(age)) if has else None, "age_p90_h": float(np.quantile(age, .9)) if has else None,
            "frac_older_3h": float((age > 3).mean()) if has else None}


def _partition_stats(out, merged, valid, stream):
    """Partition of the strict set over the files, receipt ranges, cross-file duplicates (production dedup key).  ``merged`` keeps the original file names."""
    sub = merged.copy()
    hour = sub["file"].str.extract(r"\.t(\d{2})z")[0].astype(int)
    sub["file_orig"] = [("t-6h" if (valid.hour - h) % 24 == 6 else ("t+6h" if (valid.hour - h) % 24 == 18 else "t")) for h in hour]
    age = (valid - sub.obs_time).dt.total_seconds() / 3600; rec = (sub.received - valid).dt.total_seconds() / 60
    strict = sub[(age > 0) & (age <= 6) & (rec <= 30) & sub.lat.notna() & sub.lon.notna()].copy()
    strict["age_h"] = (valid - strict.obs_time).dt.total_seconds() / 3600; strict["receipt_min"] = (strict.received - valid).dt.total_seconds() / 60
    out["strict_rows_by_file"] = {k: int(v) for k, v in strict.file_orig.value_counts().items()}
    out["strict_rows_by_file_and_age"] = {f"{k}|{(i, i + 1)}": int(v) for k, g in strict.groupby("file_orig") for i, v in enumerate(pd.cut(g.age_h, [0, 1, 2, 3, 4, 5, 6], labels=False).value_counts().sort_index().reindex(range(6), fill_value=0).values)}
    out["receipt_by_file_min_max_p50"] = {k: [round(float(g.receipt_min.min()), 1), round(float(g.receipt_min.max()), 1), round(float(g.receipt_min.median()), 1)] for k, g in strict.groupby("file_orig")}
    out["obs_time_by_file_min_max"] = {k: [str(g.obs_time.min()), str(g.obs_time.max())] for k, g in strict.groupby("file_orig")}
    strict = strict.assign(minute=strict.obs_time.dt.floor("min"), lat3=strict.lat.round(3), lon3=strict.lon.round(3))
    key = (["platform_id"] if stream == "aircar" else ["rpid", "bpid"]) + ["minute", "lat3", "lon3"]      # production dedup key (minus the pressure band)
    multi = strict.groupby(key, dropna=False).filter(lambda g: len(g) > 1) if len(strict) else strict
    out["strict_rows"] = int(len(strict)); out["dup_groups"] = int(multi.groupby(key, dropna=False).ngroups) if len(multi) else 0
    out["dup_groups_cross_file"] = int(multi.groupby(key, dropna=False).file_orig.nunique().gt(1).sum()) if len(multi) else 0
    out["dup_rows_earliest_receipt_in_t-6h_file"] = int((multi.sort_values("received").groupby(key, dropna=False).head(1).file_orig == "t-6h").sum()) if len(multi) else 0
    if len(multi):
        vals = ["t_k", "wspd", "wdir", "ialt_m"] if stream == "aircar" else ["t_k", "pmsl_pa", "wdir", "wspd"]
        agree = multi.groupby(key, dropna=False)[vals].agg(lambda s_: s_.dropna().round(3).nunique() <= 1).all(axis=1)
        out["dup_groups_values_agree"] = int(agree.sum()); out["dup_groups_values_differ"] = int((~agree).sum())
        out["dup_groups_receipt_differs"] = int(multi.groupby(key, dropna=False).received.nunique().gt(1).sum())
    if stream == "aircar" and len(strict):
        out["strict_corrected_corn"] = int((pd.to_numeric(strict.corn, errors="coerce") == 1).sum()); out["strict_bbb_revisions"] = int(strict.bbb.notna().sum())
    return out


def cmd_analyse(a):
    from offgrid_da.obs_sources import aircraft as AC, drifter as DR
    from offgrid_da.obs_sources.common import read_range_files
    CP.AUDIT.mkdir(parents=True, exist_ok=True); rows = []
    for stream, mod in (("aircar", AC), ("sfcshp", DR)):
        df = _load(stream); df["file"] = df["file"].astype(str)
        for valid, files in cycles_for(stream).items():
            same_name = name(stream, valid); names = read_range_files(stream, valid); have = [n for n in names if (df.file == n).any()]
            same = df[df.file == same_name]                                                   # OLD production read (same-name file)
            have_all = df[df.file.isin(names)]                                                 # NEW production read (exact names t-6h, t, t+6h)
            merged = have_all.copy(); merged["file"] = same_name                               # widened read through the OLD filter (cross-check)
            r = {"source": stream, "files_available": len(have), "files_available_names": [n.split(".")[1] + "." + n.split(".")[2] for n in have]}
            for label, d in (("same", same), ("widened", merged), ("new_reader", have_all)):
                res = _pipeline(mod, valid, d, stream)
                for k in ("status", "n_raw", "n_future_after_t", "n_strict", "n_after_dedup", "n_tokens", "n_platforms", "age_p50_h", "age_p90_h", "frac_older_3h"):
                    r[f"{k}_{label}"] = res[k]
                for h in range(6):
                    r[f"slot{h}_{label}"] = res["slots"][h]
            r["new_reader_equals_widened"] = r["n_tokens_new_reader"] == r["n_tokens_widened"]
            r["extra_strict_from_adjacent"] = r["n_strict_widened"] - r["n_strict_same"]; r["extra_tokens_from_adjacent"] = r["n_tokens_new_reader"] - r["n_tokens_same"]
            r["token_change_frac"] = (r["n_tokens_new_reader"] - r["n_tokens_same"]) / max(1, r["n_tokens_same"])
            r.update({"valid": valid.isoformat(), "hour": valid.hour, "crosses_day": (valid - pd.Timedelta(hours=6)).day != valid.day})
            _partition_stats(r, have_all, valid, stream)
            rows.append(r); print({k: v for k, v in r.items() if k in ("source", "valid", "files_available", "n_strict_same", "n_strict_new_reader", "n_tokens_same", "n_tokens_new_reader", "new_reader_equals_widened", "strict_rows_by_file", "dup_groups_cross_file", "dup_groups_values_differ")}, flush=True)
        rec_rows = []; real_bg = mod.background_fields
        # the recovery cycles (2021-07 / 2022) have no local AIFS background: counts only need a dummy field (innovations are not audited here)
        from offgrid_da.obs_sources import common as CM
        dummy = ({v: np.zeros((121, 240)) for v in CM.SURFACEV}, {v: np.zeros((13, 121, 240)) for v in CM.LEVELV})
        mod.background_fields = lambda v, _d=dummy: _d
        for valid in RECOVERY.get(stream, []):
            have = [n for n in read_range_files(stream, valid) if (df.file == n).any()]
            res = _pipeline(mod, valid, df[df.file.isin(have)], stream)
            rec_rows.append({"source": stream, "missing_cycle": valid.isoformat(), "adjacent_files_available": have, "n_raw": res["n_raw"], "n_strict": res["n_strict"], "n_tokens_recovered": res["n_tokens"],
                             "n_platforms": res["n_platforms"], "slots": res["slots"], "category": "recovered_partially_from_adjacent" if res["n_tokens"] else "missing_after_adjacent"})
            print(rec_rows[-1], flush=True)
        mod.background_fields = real_bg
        if rec_rows:
            pd.DataFrame(rec_rows).to_csv(CP.AUDIT / f"window_audit_recovery_{stream}.csv", index=False)
    out = pd.DataFrame(rows); out.to_csv(CP.AUDIT / "window_audit.csv", index=False)
    atomic_json(CP.AUDIT / "window_audit_manifest.json", {"generated": timestamp(), "git_head": git_head(), "cycles": {s: [v.isoformat() for v in cycles_for(s)] for s in ("aircar", "sfcshp")},
                "recovery_cycles": {s: [v.isoformat() for v in RECOVERY.get(s, [])] for s in ("aircar", "sfcshp")}, "read_range_files": {s: read_range_files(s, PILOT) for s in ("aircar", "sfcshp")},
                "innovation_background_time": "AIFS background valid at t (background_<t>.npz) is compared with every report in (t-6h, t]; the difference is asynchronous for reports older than t (age distribution reported); no time interpolation",
                "ledger_used_MiB": round(CP.used_bytes() / 2 ** 20, 1)})
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    print(out[["source", "valid", "files_available", "n_strict_same", "n_strict_new_reader", "extra_strict_from_adjacent", "n_tokens_same", "n_tokens_new_reader", "token_change_frac", "new_reader_equals_widened", "dup_groups_cross_file", "dup_groups_values_differ", "strict_rows_by_file"]].to_string(index=False))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    {"fetch": cmd_fetch, "analyse": cmd_analyse}[cmd](None)


if __name__ == "__main__":
    main()
