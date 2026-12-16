#!/usr/bin/env python
"""obs_selection_h6 — B2 supplementary screening CLI (plan @ e2ef36b §B2.1–B2.4).  First-round A–B artifacts and ledger stay read-only;
all B2 outputs go to ``outputs/obs_selection_h6/b2/``.

  .venv/bin/python scripts/obs_selection_h6_b2.py sample-manifest        # frozen dates + downloaded objects (sha256) + cumulative cost
  .venv/bin/python scripts/obs_selection_h6_b2.py decode-surface          # sfcshp/adpsfc 2020 (36) + fit subset (24) + ascatw 2022 samples
  .venv/bin/python scripts/obs_selection_h6_b2.py aircraft-qc             # per-cycle QC, height sources, cross-stream dedup (+sensitivity), units
  .venv/bin/python scripts/obs_selection_h6_b2.py aircraft-proxy          # base/meta/wind/full obs-point + fixed 250 hPa grid proxy (36 dates, paired bootstrap)
  .venv/bin/python scripts/obs_selection_h6_b2.py surface                 # S1 buoys/ships + S2 SYNOP audit and proxy
  .venv/bin/python scripts/obs_selection_h6_b2.py checks                  # S6 thinning, S5 receipt evidence, S3 per-level time (no download)
  .venv/bin/python scripts/obs_selection_h6_b2.py thinning                # full / track thinning / 1° bucketing economics
  .venv/bin/python scripts/obs_selection_h6_b2.py smoke --gpu 1           # merged-branch forward/backward checks
  .venv/bin/python scripts/obs_selection_h6_b2.py shortlist --copy        # B2 shortlist + manifest (+ copy small tables to docs/experiment_logs/obs_selection_h6_b2_tables/)
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.obs_selection import common as C  # noqa: E402
from offgrid_da.obs_selection import b2 as B  # noqa: E402


def _fit_cycles():
    out = []
    for y in B.FIT_YEARS if hasattr(B, "FIT_YEARS") else (2018, 2019):
        for _, r in B.validation_dates(y).iterrows():
            if (r.month_idx + r.day_idx) % 3 == 0:
                out.append(r.cycle)
    return out


def _pilot_cycles():
    return [pd.Timestamp(f"2021-01-15T{h:02d}") for h in (0, 6, 12, 18)]


def cmd_sample_manifest(a):
    val = B.validation_dates(2020)
    led = B.b2_ledger(); r1 = B.round1_ledger()
    man = {"generated": C.timestamp(), "git_head": C.git_head(), "plan_head": "e2ef36b930013c178703dd1c35ba0d2c6c577199",
           "validation_2020": {"rule": "month m=0..11 × day in (5,15,25) × hour = 6×[(m+day_idx) mod 4] → 36 dates, 9 per phase, 9 per season; frozen before any result was seen",
                               "dates": [{"date": r.date, "hour": int(r.hour), "season": r.season, "month_idx": int(r.month_idx), "day_idx": int(r.day_idx)} for _, r in val.iterrows()]},
           "fit_2018_2019": {"rule": "same design, dates with (month_idx+day_idx) % 3 == 0 → 12 per year (aircraft); surface streams use the same 24 cycles; round-1 monthly-15th 00Z set (2018-01…2020-06) kept for first-round reproduction only",
                             "aircraft_cycles": [str(c) for c in _fit_cycles()], "aircraft_round1_fit_cycles": "2018-01..2019-12 15th 00Z (24, round 1)"},
           "engineering_pilot_2021": [str(c) for c in _pilot_cycles()], "not_used": "2022 (no screening), 2023 sealed",
           "download_ledger_b2": {"budget_bytes": led["budget_bytes"], "used_bytes": led.get("used_bytes", 0), "n_objects": len(led["files"]), "n_reused_hardlinks": sum(1 for f in led["files"] if f.get("reused")),
                                  "by_stream": {s: {"n": sum(1 for f in led["files"] if f["stream"] == s), "bytes": sum(f["bytes"] for f in led["files"] if f["stream"] == s)} for s in sorted({f["stream"] for f in led["files"]})}},
           "round1_ledger": {"used_bytes": r1.get("total_bytes", 0), "n_objects": len(r1.get("files", [])), "status": "read-only"},
           "cumulative_bytes": led.get("used_bytes", 0) + r1.get("total_bytes", 0),
           "objects": led["files"]}
    C.atomic_json(B.B2_DIR / "sample_manifest.json", man)
    print("validation dates", len(val), "| B2 used MiB", round(led.get("used_bytes", 0) / 2 ** 20, 1), "| cumulative MiB", round(man["cumulative_bytes"] / 2 ** 20, 1), "| objects", len(led["files"]))


def cmd_decode_surface(a):
    V = C.VENV_BUFR; R = B.B2_RAW; O = B.B2_DECODED; env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    O.mkdir(parents=True, exist_ok=True)
    for stream, tag, pat in (("S1_sfcshp", "sfcshp_b2", "gdas.*"), ("S2_adpsfc", "adpsfc_b2", "gdas.*"), ("S5_ascatw", "ascatw_b2", "gdas.*")):
        files = sorted((R / stream).glob(pat))
        if not files:
            print("no files for", stream); continue
        kind = "ascat" if stream == "S5_ascatw" else "surface"
        subprocess.run([str(V), "-m", "offgrid_da.obs_selection.decode", "decode", kind, *map(str, files), "--out", str(O), "--tag", tag], check=True, env=env, cwd=ROOT)


def cmd_aircraft_qc(a):
    from offgrid_da.obs_selection import b2_aircraft as A
    cycles = [pd.Timestamp(c) for c in _fit_cycles()] + list(B.validation_dates(2020).cycle) + _pilot_cycles() + [pd.Timestamp("2020-06-15T00"), pd.Timestamp("2020-04-15T00")]
    rows = []; sens = []
    for c in sorted(set(cycles)):
        rec = {"cycle": c, "hour": int(c.hour), "season": B.SEASON[c.month], "split": "fit" if c.year < 2020 else ("validation" if c.year == 2020 else "pilot")}
        dfs = {}
        for s, key in (("S4_aircar", "ac"), ("S4_aircft", "af")):
            df = A.load_stream(s, [c])
            if df is None:
                continue
            q, st = A.qc(df, c); dfs[key] = q
            for k, v in st.items():
                rec[f"{key}_{k}"] = json.dumps(v) if isinstance(v, dict) else v
        if "ac" in dfs and "af" in dfs:
            pr, x = A.cross_stream_duplicates(dfs["ac"], dfs["af"]); rec["cross_stream_pairs"] = x["n_pairs"]
            for mult in (0.5, 2.0):
                th = {k: v * mult for k, v in A.CROSS_STREAM_THRESH.items()}; _, x2 = A.cross_stream_duplicates(dfs["ac"], dfs["af"], th)
                sens.append({"cycle": c, "multiplier": mult, "n_pairs": x2["n_pairs"]})
        rows.append(rec)
    df = pd.DataFrame(rows); df.to_csv(B.B2_DIR / "aircraft_qc.csv", index=False); pd.DataFrame(sens).to_csv(B.B2_DIR / "aircraft_cross_stream_sensitivity.csv", index=False)
    # units / descriptors verification summary
    t = pd.Timestamp("2021-01-15T00")
    units = {"generated": C.timestamp(), "git_head": C.git_head(), "wind": "WDIR 011001 degrees true (meteorological 'from'), WSPD 011002 m/s; u = −s·sin(dir), v = −s·cos(dir)",
             "temperature": "TMDB 012101 K (ACARS/AMDAR); range check [180, 340] K applied", "pressure": "PRLC 007004 Pa → hPa; FLVL 007197 / FLVLST 007010 / PSAL 007196 / IALT 010070 are metres of pressure altitude → standard atmosphere (flagged); HMSL 007002 / HEIT 007007 reference undocumented → dropped",
             "mislabel_corrected": "first-round 'u_ms/v_ms' were NCEP local 011031 DGOT (degree of turbulence) / 011032 (turbulence height) — not wind components; B2 derives wind only from WDIR/WSPD",
             "height_sources_2021_01_15T00": {s: A.qc(A.load_stream(s, [t]), t)[1]["p_source_counts"] for s in ("S4_aircar", "S4_aircft")}}
    C.atomic_json(B.B2_DIR / "aircraft_units.json", units)
    num = df.select_dtypes("number"); print(num.groupby(df.split).median().T.to_string())


def cmd_aircraft_proxy(a):
    from offgrid_da.obs_selection import b2_aircraft as A
    val = list(B.validation_dates(2020).cycle); fit = [pd.Timestamp(c) for c in _fit_cycles()]
    out = {}
    for name, kwargs in (("obs_point", dict(grid=False)), ("grid250", dict(grid=True))):
        t0 = time.time()
        tabs_f, st_f = A.build_tables(fit, **kwargs); tabs_v, st_v = A.build_tables(val, **kwargs)
        tabs = tabs_f + tabs_v
        arms = A.ARMS_GRID if kwargs["grid"] else A.ARMS_OBS
        targets = ["y_u250", "y_v250"] if kwargs["grid"] else ["y_u", "y_v", "y_T"]
        res, per_date = A.fit_arms(tabs, targets, arms, boot=a.boot)
        res.insert(0, "proxy", name); per_date.insert(0, "proxy", name)
        if kwargs["grid"]:
            # covered region only (cells with ≥1 aircraft report in the 200–300 hPa band within 150 km)
            tabs_c = [t_.loc[t_.ac_covered > 0] for t_ in tabs if len(t_.loc[t_.ac_covered > 0])]
            res_c, per_c = A.fit_arms(tabs_c, targets, arms, boot=a.boot); res_c.insert(0, "proxy", "grid250_covered"); per_c.insert(0, "proxy", "grid250_covered")
            res = pd.concat([res, res_c], ignore_index=True); per_date = pd.concat([per_date, per_c], ignore_index=True)
        out[name] = (res, per_date, st_f, st_v, time.time() - t0)
    res = pd.concat([v[0] for v in out.values()], ignore_index=True); per = pd.concat([v[1] for v in out.values()], ignore_index=True)
    res.to_csv(B.B2_DIR / "proxy_by_date.csv", index=False); per.to_csv(B.B2_DIR / "proxy_by_date_detail.csv", index=False)
    json.dump({"generated": C.timestamp(), "git_head": C.git_head(), "fit_cycles": [str(c) for c in fit], "validation_cycles": [str(c) for c in val], "qc_stats_validation": {k: v for k, v in out["obs_point"][3].items()},
               "arms": {"obs_point": A.ARMS_OBS, "grid250": A.ARMS_GRID}, "model": "HistGradientBoostingRegressor(150 iter, lr 0.05, 31 leaves, min_leaf 50); same capacity for base/meta/wind/full; identical rows across arms (merged sample after QC + cross-stream de-duplication)",
               "bootstrap": f"paired resampling of independent validation dates (n=36), {a.boot} draws, SSE pooled per date", "seconds": {k: round(v[4], 1) for k, v in out.items()}},
              open(B.B2_DIR / "proxy_aircraft_manifest.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    cols = [c for c in ("proxy", "target", "n_fit", "n_val", "n_val_dates", "base_rmse_val", "meta_rmse_val", "wind_rmse_val", "full_rmse_val", "wind_gain_vs_base_pct", "wind_gain_vs_meta_pct", "full_gain_vs_base_pct", "full_gain_vs_meta_pct",
                        "wind_dates_improved_vs_meta", "full_dates_improved_vs_meta", "wind_gain_vs_meta_pct_ci95", "full_gain_vs_meta_pct_ci95") if c in res.columns]
    print(res[cols].round(3).to_string())


def cmd_surface(a):
    from offgrid_da.obs_selection import b2_surface as S
    from offgrid_da.obs_selection.b2_aircraft import fit_arms
    from offgrid_da.obs_selection.b2 import validation_dates
    val = list(validation_dates(2020).cycle); fit = [pd.Timestamp(c) for c in _fit_cycles()]
    s1, f1 = S.audit_s1(val, ascat_from=B.B2_DECODED / "ascatw_b2_reports.parquet"); s1.to_csv(B.B2_DIR / "coverage_s1.csv", index=False)
    s2, f2 = S.audit_s2(val); s2.to_csv(B.B2_DIR / "coverage_s2.csv", index=False)
    C.atomic_json(B.B2_DIR / "surface_fields.json", {"S1_sfcshp": {k: (v if k != "columns" else len(v)) for k, v in f1.items()}, "S2_adpsfc": {k: (v if k != "columns" else len(v)) for k, v in f2.items()}})
    rows = []; pers = []
    specs = [("S1", None, "all"), ("S1", "ndbc_fixed_buoy", "ndbc_fixed_buoy"), ("S1", "drifting_buoy", "drifting_buoy"), ("S1", "us_marine_fixed_station", "us_marine_fixed_station"), ("S2", None, "new_stations"), ("S2", None, "all_incl_alias")]
    for source, cls, label in specs:
        tabs = []
        for c in fit + val:
            try:
                t_ = S.build_surface_table(c, source, cls=cls, only_new=(label == "new_stations"))
            except Exception as e:  # noqa: BLE001
                print("skip", source, label, c, type(e).__name__, str(e)[:60]); continue
            if t_ is not None and len(t_):
                tabs.append(t_)
        if not tabs:
            rows.append({"source": f"{source}_{label}", "status": "no records"}); continue
        targets = ["y_u10", "y_v10", "y_T2M"] if source == "S1" else ["y_T2M", "y_MSLP"]
        res, per = fit_arms(tabs, targets, S.ARMS_SURF, boot=a.boot); res.insert(0, "source", f"{source}_{label}"); per.insert(0, "source", f"{source}_{label}")
        rows.append(res); pers.append(per)
    res = pd.concat(rows, ignore_index=True); res.to_csv(B.B2_DIR / "proxy_surface.csv", index=False)
    if pers:
        pd.concat(pers, ignore_index=True).to_csv(B.B2_DIR / "proxy_surface_by_date.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    cols = [c for c in ("source", "target", "n_fit", "n_val", "n_val_dates", "base_rmse_val", "meta_rmse_val", "real_wind_rmse_val", "real_full_rmse_val", "real_wind_gain_vs_base_pct", "real_full_gain_vs_base_pct",
                        "real_full_gain_vs_meta_pct", "real_full_dates_improved_vs_meta", "real_full_gain_vs_meta_pct_ci95") if c in res.columns]
    print(res[cols].round(3).to_string())
    print(s1.select_dtypes("number").median().round(4).to_string()); print(s2.select_dtypes("number").median().round(4).to_string())


def cmd_checks(a):
    from offgrid_da.obs_selection import b2_checks as K
    out, info = K.satwnd_thinning(); out.to_csv(B.B2_DIR / "satwnd_thinning.csv", index=False); print(out.round(4).T.to_string())
    ev = K.ascat_receipt_evidence(); print({k: v for k, v in ev.items() if k in ("aircar", "aircft", "satwnd", "ascatw")})
    K.s3_per_level_time(ROOT / "outputs/obs_time_pilot/radiosonde/decoded")


def cmd_thinning(a):
    from offgrid_da.obs_selection import b2_aircraft as A
    cycles = list(B.validation_dates(2020).cycle)[::3] + _pilot_cycles()[:1]
    df = A.thinning_profile(cycles); df.to_csv(B.B2_DIR / "thinning.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); print(df.groupby("mode").median(numeric_only=True).round(4).T.to_string())


def cmd_smoke(a):
    from offgrid_da.obs_selection import b2_smoke as SM
    res = SM.run(valid=a.valid, gpu=a.gpu); print(json.dumps(res, indent=1, default=str))


def cmd_shortlist(a):
    from offgrid_da.obs_selection import b2_report as R
    R.build(copy_to=ROOT / "docs/experiment_logs/obs_selection_h6_b2_tables" if a.copy else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample-manifest").set_defaults(fn=cmd_sample_manifest)
    sub.add_parser("decode-surface").set_defaults(fn=cmd_decode_surface)
    sub.add_parser("aircraft-qc").set_defaults(fn=cmd_aircraft_qc)
    p = sub.add_parser("aircraft-proxy"); p.add_argument("--boot", type=int, default=5000); p.set_defaults(fn=cmd_aircraft_proxy)
    p = sub.add_parser("surface"); p.add_argument("--boot", type=int, default=5000); p.set_defaults(fn=cmd_surface)
    sub.add_parser("checks").set_defaults(fn=cmd_checks)
    sub.add_parser("thinning").set_defaults(fn=cmd_thinning)
    p = sub.add_parser("smoke"); p.add_argument("--gpu", type=int, default=1); p.add_argument("--valid", default="2021-01-15T00"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("shortlist"); p.add_argument("--copy", action="store_true"); p.set_defaults(fn=cmd_shortlist)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
