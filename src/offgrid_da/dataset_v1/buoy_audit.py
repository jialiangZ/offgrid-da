"""P2 — the 2020-10-22 drifting-buoy report drop: breakpoint, per-stage funnel, platform continuity, bulletin-family analysis,
raw-BUFR probe and the v1.0 → v1.0.1 comparison.

Finding (see the report): on 2020-10-22 ≈ 06Z the NNJA ``sfcshp`` stream moved most drifting-buoy reports from the GDP bulletin
families (SNV*/SIV*/SMV*/SSV*) into the ``IOB*`` bulletin family.  ``IOB`` subsets carry only the high-accuracy position descriptors
(005001 CLATH / 006001 CLONH) and no SHPC, while the historical decoder ``obs_selection.decode.decode_surface`` read positions only
from the coarse descriptors (005002 / 006002) and the platform classification recognised drifting buoys by BPID / call sign / the
``S[NMI]V[DBF]`` bulletin pattern.  Result: the positioned reports were decoded without position (bad_position) and classified
``other_marine`` → excluded.  The reports exist upstream (position, WMO id, T / MSLP, receipt time); this is a processing error,
fixed in v1.0.1 (``decode_surface`` falls back to 005001/006001; ``_s1_class`` recognises ``IOB`` bulletins with a platform id).

Outputs (``audit/``): ``buoy_breakpoint.csv`` (daily × phase tokens, v1.0 views, with 2019 / 2021 references), ``buoy_object_table.csv``
(per NNJA object around the breakpoint), ``buoy_stage_funnel.csv``, ``buoy_bulletin_family.csv`` (per family per day), ``buoy_platform_continuity.json``,
``buoy_raw_probe.json`` (descriptor evidence; run ``probe`` in venv-bufr), ``buoy_v1_vs_v101.csv`` (monthly reconciliation after the rebuild).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, CANON, CYCLES, AUDIT, atomic_json, timestamp, git_head, read_json, canonical_path, stamp_of, all_cycles
from .views import view_path

BREAK = pd.Timestamp("2020-10-22T06:00:00")     # naive UTC (funnel valid times are compared naive)
WINDOW = ("2020-09-01", "2020-12-31")


def _funnel(version_dir: Path | None = None) -> pd.DataFrame:
    p = (version_dir or CYCLES) / "drifter" / "funnel.csv"
    f = pd.read_csv(p); f["valid"] = pd.to_datetime(f.valid, utc=True).dt.tz_convert(None).astype("datetime64[ns]"); return f


def breakpoint_table(version_dir: Path | None = None, tag: str = "") -> pd.DataFrame:
    f = _funnel(version_dir)
    for y in (2019, 2020, 2021):
        g = f[(f.valid.dt.year == y) & (f.valid.dt.month.between(9, 12))]
        piv = g.pivot_table(index=[g.valid.dt.month.rename("month"), g.valid.dt.day.rename("day")], columns=g.valid.dt.hour, values="n_tokens", aggfunc="first")
        piv["daily_sum"] = piv.sum(1)
        piv = piv.reset_index(); piv.insert(0, "year", y)
        if y == 2019:
            out = piv
        else:
            out = pd.concat([out, piv])
    # monthly phase medians and their mean (the plan's 5,448 → 1,444 figure)
    rows = []
    for (y, m), g in f.groupby([f.valid.dt.year, f.valid.dt.month]):
        med = g.groupby(g.valid.dt.hour).n_tokens.median()
        rows.append({"year": y, "month": m, "phase_medians_mean": float(med.mean()), **{f"median_{h:02d}Z": float(med.get(h, np.nan)) for h in (0, 6, 12, 18)}, "platforms_median": float(g.n_platforms.median()), "masked_platforms_median": float(g.n_platforms_masked.median())})
    mon = pd.DataFrame(rows); mon.to_csv(AUDIT / f"buoy_monthly_phase_medians{tag}.csv", index=False)
    out.to_csv(AUDIT / f"buoy_breakpoint{tag}.csv", index=False)
    return out


V1_ARCHIVE = CYCLES.parent / "_versions/v1.0/canonical/sfcshp"


def _canon_path(version: str, valid) -> Path:
    """Canonical parquet of a version: 'current' (the authoritative tree) or 'v1_0' (the archived v1.0 shard)."""
    if version == "v1_0" and V1_ARCHIVE.exists():
        v = pd.Timestamp(valid); return V1_ARCHIVE / f"{v.year}/{v.month:02d}/gdas.{v:%Y%m%d}.t{v.hour:02d}z.sfcshp.bufr_d.nr.parquet"
    return canonical_path("sfcshp", valid)

def object_table(valid_from="2020-10-19T00", valid_to="2020-10-26T18",
                 extra=("2020-09-15T12", "2020-11-15T12", "2020-12-15T12", "2019-10-15T12", "2019-11-15T12", "2021-10-15T12", "2021-11-15T12"),
                 versions=("current", "v1_0")) -> pd.DataFrame:
    """Per NNJA sfcshp object: bytes, messages, subsets, bulletin families (rows / positioned / with platform id / T / MSLP), classes.

    ``versions`` compares the authoritative (v1.0.1) canonical with the archived v1.0 shard, so the effect of the decoder fix is visible
    per object and per bulletin family."""
    stamps = sorted({stamp_of(v) for v in all_cycles((2020,)) if pd.Timestamp(valid_from) <= v <= pd.Timestamp(valid_to)}
                    | {stamp_of(pd.Timestamp(e)) for e in extra})
    rows = []
    for version in versions:
        for s in stamps:
            v = pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:00")
            p = _canon_path(version, v)
            if not p.exists():
                rows.append({"object": s, "version": version, "status": "missing"}); continue
            df = pd.read_parquet(p, columns=["buhd", "lat", "lon", "bpid", "shpc", "platform_id", "platform_masked", "s1_class", "T_k", "pmsl_pa", "wspd_ms", "qc_flags", "obs_time", "received", "rcts", "var_ok", "n_elements"])
            man = read_json(p.parent / "manifest.json") if (p.parent / "manifest.json").exists() else {"objects": []}
            o = next((x for x in man["objects"] if x["raw_file"] == p.name.replace(".parquet", "")), {})
            fam = df.buhd.astype(str).str[:3]
            r = {"object": s, "version": version, "valid": s, "raw_bytes": o.get("raw_bytes"), "data_messages": o.get("data_messages"), "rows": len(df), "decode_s": o.get("decode_seconds"),
                 "positioned": int(df.lat.notna().sum()), "with_T": int(df.T_k.notna().sum()), "with_MSLP": int(df.pmsl_pa.notna().sum()), "with_wind": int(df.wspd_ms.notna().sum()),
                 "drifting_buoy_rows": int((df.s1_class == "drifting_buoy").sum()), "other_marine_rows": int((df.s1_class == "other_marine").sum()), "bad_position": int(((df.qc_flags & 2) > 0).sum()),
                 "class_excluded": int(((df.qc_flags & 128) > 0).sum()), "platform_ids": int(df.loc[df.s1_class == "drifting_buoy", "platform_id"].nunique()), "with_bpid": int(df.bpid.notna().sum()),
                 "distinct_bulletins": int(df.buhd.nunique()), "obs_min": str(df.obs_time.min()), "obs_max": str(df.obs_time.max()), "receipt_min": str(df.received.min()), "receipt_max": str(df.received.max())}
            for f_ in ("SNV", "SIV", "SMV", "SSV", "IOB", "IOW", "KSA", "SXU"):
                m = fam == f_
                r[f"{f_}_rows"] = int(m.sum()); r[f"{f_}_positioned"] = int((m & df.lat.notna()).sum()); r[f"{f_}_drifting_class"] = int((m & (df.s1_class == "drifting_buoy")).sum())
            r["other_families_rows"] = int((~fam.isin(["SNV", "SIV", "SMV", "SSV", "IOB", "IOW", "KSA", "SXU"])).sum())
            rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(AUDIT / "buoy_object_table.csv", index=False)
    return out


def bulletin_family_table(dates) -> pd.DataFrame:
    """Per bulletin family × day (2020-09..12 sampled every day at 12Z): rows, positioned, platform ids, T / MSLP, drifting class."""
    rows = []
    for d in dates:
        p = canonical_path("sfcshp", pd.Timestamp(d))
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["buhd", "lat", "bpid", "platform_id", "s1_class", "T_k", "pmsl_pa"])
        fam = df.buhd.astype(str).str[:3]
        for f_ in sorted(fam.unique()):
            m = fam == f_
            rows.append({"day": d[:10], "family": f_, "rows": int(m.sum()), "positioned": int((m & df.lat.notna()).sum()), "with_bpid": int((m & df.bpid.notna()).sum()), "platform_ids": int(df.loc[m, "platform_id"].nunique()),
                         "with_T": int((m & df.T_k.notna()).sum()), "with_MSLP": int((m & df.pmsl_pa.notna()).sum()), "drifting_class": int((m & (df.s1_class == "drifting_buoy")).sum())})
    out = pd.DataFrame(rows); out.to_csv(AUDIT / "buoy_bulletin_family.csv", index=False)
    return out


def stage_funnel(cycles) -> pd.DataFrame:
    """v1.0 (archived) drifter views and canonical: per stage counts for the two objects of each cycle (raw rows → QC pass → in window
    → receipt → strict → dedup → tokens) — the pre-fix funnel that shows where the reports were lost."""
    f = _funnel(CYCLES.parent / "_versions/v1.0/cycles" if (CYCLES.parent / "_versions/v1.0/cycles/drifter/funnel.csv").exists() else None); rows = []
    for c in cycles:
        c = pd.Timestamp(c); r = f.loc[f.valid == c]
        if not len(r):
            continue
        r = r.iloc[0]
        row = {"valid": c.isoformat(), "view_raw_rows": int(r.n_raw_rows), "view_qc_pass": int(r.n_report_qc_pass), "view_in_window": int(r.n_in_window), "view_receipt_excluded": int(r.n_receipt_after_cutoff_excluded),
               "view_strict_before_dedup": int(r.n_strict_before_dedup), "view_duplicates_dropped": int(r.n_duplicates_dropped), "view_tokens": int(r.n_tokens), "view_platforms": int(r.n_platforms), "view_masked_platforms": int(r.n_platforms_masked)}
        for dh in (-6, 0):
            p = _canon_path("v1_0", c + pd.Timedelta(hours=dh))
            if p.exists():
                df = pd.read_parquet(p, columns=["lat", "s1_class", "qc_flags", "T_k", "pmsl_pa", "platform_masked"])
                row[f"canon_t{dh:+d}_rows"] = len(df); row[f"canon_t{dh:+d}_drifting_class"] = int((df.s1_class == "drifting_buoy").sum()); row[f"canon_t{dh:+d}_drifting_positioned"] = int(((df.s1_class == "drifting_buoy") & df.lat.notna()).sum())
                row[f"canon_t{dh:+d}_other_marine"] = int((df.s1_class == "other_marine").sum()); row[f"canon_t{dh:+d}_bad_position"] = int(((df.qc_flags & 2) > 0).sum())
                row[f"canon_t{dh:+d}_drifting_with_T"] = int(((df.s1_class == "drifting_buoy") & df.T_k.notna()).sum()); row[f"canon_t{dh:+d}_drifting_with_MSLP"] = int(((df.s1_class == "drifting_buoy") & df.pmsl_pa.notna()).sum())
                row[f"canon_t{dh:+d}_drifting_masked"] = int(((df.s1_class == "drifting_buoy") & df.platform_masked).sum())
        rows.append(row)
    out = pd.DataFrame(rows); out.insert(0, "version", "v1_0"); out.to_csv(AUDIT / "buoy_stage_funnel_v1_0.csv", index=False)
    return out


def platform_continuity(before="2020-10-15T12", after="2020-11-15T12") -> dict:
    """Identifiable platform ids (BPID / numeric ids) and MASKSTID rows in a file before and after the breakpoint; overlap; per-platform
    report frequency, unique positions, 1° cells, anonymous content-key collisions; never treats anonymous positions as platforms."""
    def load(d):
        df = pd.read_parquet(canonical_path("sfcshp", pd.Timestamp(d)), columns=["platform_id", "platform_masked", "s1_class", "lat", "lon", "obs_time", "received", "T_k", "pmsl_pa", "buhd", "rcts"])
        return df
    out = {"before": before, "after": after}
    for tag, d in (("before", before), ("after", after)):
        df = load(d); dr = df.loc[df.s1_class == "drifting_buoy"]
        ident = dr.loc[~dr.platform_masked]; masked = dr.loc[dr.platform_masked]
        hrs = (dr.obs_time.max() - dr.obs_time.min()).total_seconds() / 3600 or 1
        out[tag] = {"rows": len(df), "drifting_rows": len(dr), "identifiable_rows": len(ident), "identifiable_platforms": int(ident.platform_id.nunique()), "masked_rows": len(masked),
                    "reports_per_identifiable_platform_per_hour": float(len(ident) / max(1, ident.platform_id.nunique()) / hrs), "unique_positions_identifiable": int(len(ident.assign(k=ident.lat.round(2).astype(str) + ":" + ident.lon.round(2).astype(str)).k.unique())),
                    "cells_1deg_identifiable": int(len(ident.assign(k=ident.lat.round(0).astype(str) + ":" + ident.lon.round(0).astype(str)).k.unique())), "lat_range": [float(dr.lat.min()), float(dr.lat.max())],
                    "anonymous_content_key_collisions": int(masked.assign(k=masked.lat.round(2).astype(str) + ":" + masked.lon.round(2).astype(str) + ":" + masked.obs_time.dt.floor("min").astype(str)).k.duplicated().sum()) if len(masked) else 0,
                    "bulletins": {k: int(v) for k, v in dr.buhd.astype(str).str[:3].value_counts().head(8).items()}, "with_T": int(dr.T_k.notna().sum()), "with_MSLP": int(dr.pmsl_pa.notna().sum())}
        out[tag]["_ids"] = set(ident.platform_id.astype(str)) if tag == "before" else None
    after_ids = set(load(after).loc[lambda x: (x.s1_class == "drifting_buoy") & ~x.platform_masked, "platform_id"].astype(str))
    inter = out["before"]["_ids"] & after_ids
    out["identifiable_platform_overlap"] = {"before": len(out["before"]["_ids"]), "after": len(after_ids), "intersection": len(inter), "examples": sorted(inter)[:10]}
    out["before"].pop("_ids")
    # unpositioned rows with a platform id after the break (what the decoder lost)
    df = load(after); lost = df.loc[df.lat.isna() & df.platform_id.notna()]
    out["after_unpositioned_with_id"] = {"rows": int(len(lost)), "platform_ids": int(lost.platform_id.astype(str).nunique()), "id_length_counts": {str(k): int(v) for k, v in lost.platform_id.astype(str).str.len().value_counts().items()},
                                         "bulletins": {str(k): int(v) for k, v in lost.buhd.astype(str).str[:3].value_counts().head(10).items()}, "with_T": int(lost.T_k.notna().sum()), "with_MSLP": int(lost.pmsl_pa.notna().sum()),
                                         "receipt_time_present": int(lost.received.notna().sum())}
    atomic_json(AUDIT / "buoy_platform_continuity.json", {**out, "generated": timestamp(), "git_head": git_head()})
    return out


def raw_probe(files: dict) -> dict:
    """pybufrkit probe (run inside venv-bufr): per bulletin family — subsets, presence of position descriptors (005001/005002/006001/006002),
    BPID (001005), WMO station id (001125), first example values.  ``files`` = {label: path}."""
    from ..obs_selection.decode import messages, _flatten
    out = {"generated": timestamp(), "git_head": git_head(), "files": {}}
    for label, path in files.items():
        fams = {}
        for m in messages(path):
            td = m.template_data.value
            for ds, vs in zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets):
                els = _flatten(ds, vs); ids = [k for k, _ in els]
                buhd = next((v for k, v in els if k == 35021), None); buhd = buhd.decode() if isinstance(buhd, bytes) else str(buhd)
                f = fams.setdefault(buhd[:3], {"subsets": 0, "bulletins": Counter(), "has_5002_coarse_lat": 0, "has_5001_high_lat": 0, "has_6002_coarse_lon": 0, "has_6001_high_lon": 0, "has_bpid_001005": 0, "has_wmo_id_001125": 0, "has_shpc_001007": 0, "example": None})
                f["subsets"] += 1; f["bulletins"][buhd] += 1
                f["has_5002_coarse_lat"] += int(5002 in ids); f["has_5001_high_lat"] += int(5001 in ids); f["has_6002_coarse_lon"] += int(6002 in ids); f["has_6001_high_lon"] += int(6001 in ids)
                f["has_bpid_001005"] += int(1005 in ids); f["has_wmo_id_001125"] += int(1125 in ids); f["has_shpc_001007"] += int(1007 in ids)
                if f["example"] is None:
                    f["example"] = {str(k): (v.decode() if isinstance(v, bytes) else v) for k, v in els if k in (4001, 4002, 4003, 4004, 4005, 1198, 1005, 1125, 1007, 5001, 5002, 6001, 6002, 8202, 4203, 4204, 12101, 10051, 11001, 11002)}
        for f in fams.values():
            f["bulletins"] = dict(f["bulletins"].most_common(12))
        out["files"][label] = {"path": str(path), "families": fams}
    atomic_json(AUDIT / "buoy_raw_probe.json", out)
    return out


def v1_vs_v101(month_from=(2020, 1), version_dir_v1: Path | None = None) -> pd.DataFrame:
    """Monthly reconciliation of drifter records between the v1.0 views (``_versions/v1.0/cycles/drifter``) and the rebuilt v1.0.1 views."""
    new = _funnel(CYCLES); old = _funnel(version_dir_v1 or (CYCLES.parent / "_versions/v1.0/cycles"))
    rows = []
    for (y, m), g in new.groupby([new.valid.dt.year, new.valid.dt.month]):
        o = old.loc[(old.valid.dt.year == y) & (old.valid.dt.month == m)]
        rows.append({"year": y, "month": m, "v1_tokens_median": float(o.n_tokens.median()), "v101_tokens_median": float(g.n_tokens.median()), "v1_platforms_median": float(o.n_platforms.median()), "v101_platforms_median": float(g.n_platforms.median()),
                     "v1_masked_platforms_median": float(o.n_platforms_masked.median()), "v101_masked_platforms_median": float(g.n_platforms_masked.median()), "ratio": float(g.n_tokens.median() / max(1e-9, o.n_tokens.median())),
                     "v1_with_T_median": float(o.n_with_T.median()), "v101_with_T_median": float(g.n_with_T.median()), "v1_with_pmsl_median": float(o.n_with_pmsl.median()), "v101_with_pmsl_median": float(g.n_with_pmsl.median())})
    out = pd.DataFrame(rows); out.to_csv(AUDIT / "buoy_v1_vs_v101.csv", index=False)
    return out


def run() -> dict:
    br = breakpoint_table()
    v1_arch = CYCLES.parent / "_versions/v1.0/cycles"
    if (v1_arch / "drifter/funnel.csv").exists():
        breakpoint_table(v1_arch, tag="_v1_0")
    obj = object_table()
    fam = bulletin_family_table([d.isoformat() for d in pd.date_range("2020-09-01T12", "2020-12-31T12", freq="D")])
    st = stage_funnel(["2020-10-20T00", "2020-10-21T00", "2020-10-21T12", "2020-10-22T00", "2020-10-22T06", "2020-10-22T12", "2020-10-22T18", "2020-10-23T00", "2020-10-29T12", "2020-11-15T12"])
    pc = platform_continuity()
    daily = br.loc[(br.year == 2020) & (br.month.isin([9, 10, 11, 12]))]
    day = pd.to_datetime(daily.year.astype(str) + "-" + daily.month.astype(str) + "-" + daily.day.astype(str)).astype("datetime64[ns]")
    before = daily.loc[day < BREAK]; after = daily.loc[day >= BREAK]
    summary = {"generated": timestamp(), "git_head": git_head(), "breakpoint": BREAK.isoformat(),
               "daily_tokens_mean_before": float(before.daily_sum.mean()) / 4, "daily_tokens_mean_after": float(after.daily_sum.mean()) / 4, "ratio": float(after.daily_sum.mean() / before.daily_sum.mean()),
               "first_affected_cycle": None, "object_table_rows": len(obj), "platform_continuity": {k: v for k, v in pc.items() if k in ("identifiable_platform_overlap", "after_unpositioned_with_id")},
               "root_cause": "upstream bulletin-family change (GDP families → IOB*) + decoder limitation (positions read only from 005002/006002; drifting-buoy class by BPID / call sign / S[NMI]V pattern): IOB subsets carry only 005001/006001 and no SHPC → rows decoded without position and classed other_marine → excluded",
               "raw_probe": "audit/buoy_raw_probe.json (run `probe` in venv-bufr)", "post_fix": "audit/buoy_v1_vs_v101.csv after the v1.0.1 rebuild"}
    f = _funnel(); g = f.loc[(f.valid >= pd.Timestamp("2020-10-21T18")) & (f.valid <= pd.Timestamp("2020-10-22T12"))].copy()
    g["n_tokens"] = g.n_tokens.astype(float)
    summary["first_affected_cycle"] = g.loc[g.n_tokens < 0.5 * g.n_tokens.shift(1), "valid"].min()
    summary["first_affected_cycle"] = summary["first_affected_cycle"].isoformat() if pd.notna(summary["first_affected_cycle"]) else None
    summary["v1_vs_v101"] = v1_vs_v101().to_dict("records")
    atomic_json(AUDIT / "buoy_drop_summary.json", summary)
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        raw_probe({"2020-10-21T12": Path("/home/user/hdd/jialiang/offgrid-da/data/nnja/sfcshp/2020/10/gdas.20201021.t12z.sfcshp.bufr_d.nr"), "2020-10-22T12": Path("/home/user/hdd/jialiang/offgrid-da/data/nnja/sfcshp/2020/10/gdas.20201022.t12z.sfcshp.bufr_d.nr"),
                   "2020-11-15T12": Path("/home/user/hdd/jialiang/offgrid-da/data/nnja/sfcshp/2020/11/gdas.20201115.t12z.sfcshp.bufr_d.nr")})
    else:
        print(json.dumps(run(), indent=1, default=str)[:3000])
