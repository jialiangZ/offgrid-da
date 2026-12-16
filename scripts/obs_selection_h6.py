#!/usr/bin/env python
"""obs_selection_h6 — Phase A/B resource survey CLI (plan docs/OBSERVATION_SELECTION_PLAN.md @ e888f20).

All commands are additive (no frozen protocol, checkpoint or cache is modified). Raw downloads go through the 2 GiB ledger
(``outputs/obs_selection_h6/download_ledger.json``).  Decoding runs in the isolated pybufrkit environment (``venv-bufr``).

  .venv/bin/python scripts/obs_selection_h6.py inventory                 # S3 listing only → source_inventory.csv (+ monthly, JSON)
  .venv/bin/python scripts/obs_selection_h6.py download-samples          # pilot day 2021-01-15 (4 phases) + ascatt/satwnd samples
  .venv/bin/python scripts/obs_selection_h6.py download-proxy            # 15th of each month 2018–2020 (S3q/S4/S5 proxy set)
  venv-bufr/bin/python scripts/obs_selection_h6.py decode                # all downloaded samples → parquet + manifests
  PYTHONPATH=src venv-bufr/bin/python scripts/obs_selection_h6.py decode-satwnd --nproc 6   # SATWND parallel decoder (single process ≈70 min/cycle)
  .venv/bin/python scripts/obs_selection_h6.py audit                     # per-source coverage / latency / dedup → coverage.csv, field_inventory.csv
  .venv/bin/python scripts/obs_selection_h6.py budget                    # storage_budget.csv (+ decode CPU hours, download time)
  .venv/bin/python scripts/obs_selection_h6.py ingest --gpu 1            # H6 vs H6+source step cost / memory / retrieval → ingest_profile.csv
  .venv/bin/python scripts/obs_selection_h6.py proxy                     # residual predictor 2018–19 fit / 2020 validation → proxy.csv
  .venv/bin/python scripts/obs_selection_h6.py report                    # shortlist.md + manifest.json + summary tables
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.obs_selection import common as C  # noqa: E402

PILOT_DAY = pd.Timestamp("2021-01-15")


def cmd_inventory(a):
    from offgrid_da.obs_selection import inventory
    full = inventory.run()
    df = inventory.source_inventory_table(full)
    pd.set_option("display.width", 250)
    print(df[["stream", "year", "n_files", "GiB", "median_MiB", "cycles_present", "expected_cycles", "n_missing_cycles", "mean_MiB_per_cycle", "GiB_if_all_7304_cycles"]].to_string())


def cmd_download_samples(a):
    for h in (0, 6, 12, 18):
        for s in ("S4_aircft", "S4_aircar", "S4_acftprof", "S5_ascatw", "S6_satwnd"):
            p = C.download(s, PILOT_DAY + pd.Timedelta(hours=h)); print(s, p.name, f"{p.stat().st_size/2**20:.1f} MiB", flush=True)
    p = C.download("S5_ascatt", PILOT_DAY); print("S5_ascatt", p.name, f"{p.stat().st_size/2**20:.1f} MiB")
    print("budget used", C.budget_used() / 2 ** 20, "MiB of", C.DOWNLOAD_BUDGET_BYTES / 2 ** 20)


def cmd_download_proxy(a):
    for y in (2018, 2019, 2020):
        for m in range(1, 13):
            day = pd.Timestamp(f"{y}-{m:02d}-15")
            for s, hours in (("S3q_adpupa", (0, 12)), ("S4_aircft", (0,)), ("S5_ascatw", (0,)), ("S4_aircar", (0,))):
                for h in hours:
                    p = C.download(s, day + pd.Timedelta(hours=h)); print(s, p.name, f"{p.stat().st_size/2**20:.1f} MiB | used {C.budget_used()/2**20:.0f} MiB", flush=True)
    print("budget used", C.budget_used() / 2 ** 20, "MiB of", C.DOWNLOAD_BUDGET_BYTES / 2 ** 20)


def _decode(kind, files, out, tag, extra=()):
    if not files:
        print("no files for", tag); return
    cmd = [str(C.VENV_BUFR), "-m", "offgrid_da.obs_selection.decode", "decode", kind, *map(str, files), "--out", str(out), "--tag", tag, *extra]
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)


def cmd_decode(a):
    R = C.RAW; O = C.DECODED
    _decode("aircraft", sorted((R / "S4_aircft").glob("gdas.20210115.*")), O, "aircft_d15")
    _decode("aircraft", sorted((R / "S4_aircar").glob("gdas.20210115.*")), O, "aircar_d15")
    _decode("ascat", sorted((R / "S5_ascatw").glob("gdas.20210115.*")), O, "ascatw_d15")
    _decode("ascat", sorted((R / "S5_ascatt").glob("gdas.20210115.*")), O, "ascatt_d15")
    _decode("satwnd", sorted((R / "S6_satwnd").glob("gdas.20210115.*")), O, "satwnd_d15")
    _decode("prepbufr", sorted((R / "S4_acftprof").glob("gdas.20210115.*")), O, "acftprof_d15")
    pb = ROOT / "outputs/obs_time_pilot/radiosonde/raw_nnja/gdas.20210115.t00z.prepbufr.nr"
    if pb.exists():
        _decode("prepbufr", [pb], O, "prepbufr_d15t00")
    # proxy set
    P = O.parent / "decoded_proxy"
    _decode("aircraft", sorted((R / "S4_aircft").glob("gdas.2018*")) + sorted((R / "S4_aircft").glob("gdas.2019*")) + sorted((R / "S4_aircft").glob("gdas.2020*")), P, "aircft_proxy")
    _decode("aircraft", sorted((R / "S4_aircar").glob("gdas.201[89]*")) + sorted((R / "S4_aircar").glob("gdas.2020*")), P, "aircar_proxy")
    _decode("ascat", sorted((R / "S5_ascatw").glob("gdas.201[89]*")) + sorted((R / "S5_ascatw").glob("gdas.2020*")), P, "ascatw_proxy")
    ad = sorted((R / "S3q_adpupa").glob("gdas.201[89]*.adpupa*")) + sorted((R / "S3q_adpupa").glob("gdas.2020*.adpupa*"))
    if ad:
        s3 = O.parent / "decoded_s3q"; s3.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(C.VENV_BUFR), str(ROOT / "scripts/nnja_bufr_decode.py"), "--files", *map(str, ad), "--out", str(s3), "--tag", "adpupa_proxy"], check=True, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, cwd=ROOT)


def cmd_decode_satwnd(a):
    """Parallel SATWND decode (pybufrkit, fork pool): run with venv-bufr + PYTHONPATH=src."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from offgrid_da.obs_selection import satwnd as S
    files = sorted((C.RAW / "S6_satwnd").glob("gdas.*.satwnd.tm00.bufr_d"))
    def one(f):
        df, st = S.decode_satwnd_parallel(f, nproc=a.nproc)
        tmp = C.DECODED / f"_tmp_{f.name}.parquet"; df.to_parquet(tmp, index=False); return f.name, st
    t0 = time.time()
    with ProcessPoolExecutor(min(4, len(files))) as ex:
        res = list(ex.map(one, files))
    frames = []; man = []
    for name, st in res:
        pq = C.DECODED / f"_tmp_{name}.parquet"; frames.append(pd.read_parquet(pq)); pq.unlink(); man.append(st)
        print(name, st["subsets"], "/", st["expected_subsets"], "skipped", st["skipped_messages"], st["decode_seconds_wall"], "s wall", flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(C.DECODED / f"{a.tag}_reports.parquet", index=False)
    (C.DECODED / f"{a.tag}_manifest.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "satwnd", "files": man, "rows": int(sum(len(f) for f in frames)),
                                                                   "levels": 0, "decode_seconds": round(sum(m["decode_seconds_wall"] for m in man), 1), "total_wall_seconds": round(time.time() - t0, 1)}, indent=2, default=str) + "\n")
    print("done", int(sum(len(f) for f in frames)), "rows", round(time.time() - t0), "s wall")


def cmd_audit(a):
    from offgrid_da.obs_selection import audit as A
    D = C.DECODED; frames = []; fields = {}
    for stream, tag, fn in [("S4_aircft", "aircft_d15", A.audit_aircraft), ("S4_aircar", "aircar_d15", A.audit_aircraft), ("S5_ascatw", "ascatw_d15", A.audit_ascat), ("S6_satwnd", "satwnd_d15", A.audit_satwnd)]:
        p = D / f"{tag}_reports.parquet"
        if not p.exists():
            print("missing decode", tag); continue
        pc, fd = fn(pd.read_parquet(p), stream); frames.append(pc); fields[stream] = fd
        print(stream, "cycles", len(pc))
    s3 = ROOT / "outputs/obs_time_pilot/radiosonde/decoded"
    pc, fd = A.audit_s3q(s3, "adpupa48"); frames.append(pc); fields["S3q_adpupa"] = fd
    cov = pd.concat(frames, ignore_index=True)
    cov.to_csv(C.INV / "coverage.csv", index=False)
    # V1–V4 same-station METAR fields (local WB2 partitions, zero download)
    try:
        from offgrid_da.obs_selection import metar_fields as MF
        pilot = [pd.Timestamp(f"2021-{m:02d}-15T{h:02d}") for m in (1, 4, 7, 10) for h in (0, 6, 12, 18)]
        va = MF.audit(pilot); va.to_csv(C.INV / "metar_field_audit.csv", index=False); print("V audit rows", len(va))
    except Exception as e:  # noqa: BLE001
        print("V audit skipped:", type(e).__name__, str(e)[:100])
    # summary by source × phase (median over sampled cycles) for the report
    num = cov.select_dtypes("number"); summ = num.groupby([cov.source, cov.hour]).median().reset_index()
    summ.to_csv(C.INV / "coverage_by_phase.csv", index=False)
    # field inventory
    rows = []
    for stream, fd in fields.items():
        for c, frac in fd.get("nonnull_fraction", {}).items():
            rows.append({"source": stream, "field": c, "nonnull_fraction_sampled_cycles": round(frac, 4), "role": _role(c)})
    for stream, tag in [("prepbufr_d15t00", "prepbufr_d15t00"), ("acftprof_d15", "acftprof_d15")]:
        m = C.DECODED / f"{tag}_manifest.json"
        if m.exists():
            mm = json.loads(m.read_text()); rep_cols = mm["files"][0].get("report_fields", []); lev_cols = mm["files"][0].get("level_fields", [])
            for c in rep_cols + [c for c in lev_cols if c not in rep_cols]:
                rows.append({"source": stream, "field": c, "nonnull_fraction_sampled_cycles": None, "role": _role(c)})
    fi = pd.DataFrame(rows).drop_duplicates(["source", "field"])
    fi.to_csv(C.INV / "field_inventory.csv", index=False)
    if (D / "prepbufr_d15t00_reports.parquet").exists():
        rep = pd.read_parquet(D / "prepbufr_d15t00_reports.parquet"); lev = pd.read_parquet(D / "prepbufr_d15t00_levels.parquet")
        pc, _ = A.audit_prepbufr(rep, lev, "prepbufr"); pc.sort_values("n_reports", ascending=False).to_csv(C.INV / "prepbufr_d15t00_by_type.csv", index=False)
    print("coverage rows", len(cov), "field rows", len(fi))


def _role(c: str) -> str:
    cu = c.upper()
    if any(k in cu for k in ("FC",)) and cu.endswith("FC"):
        return "GSI background interpolation — FORBIDDEN as input (plan §A.3)"
    if cu in ("PC",) or cu.endswith("PC") or cu.endswith("RC"):
        return "QC event program/reason code (background-based) — metadata only, leakage caveat"
    if cu.endswith("QM") or cu in ("QMAT", "QMWN", "QMDD", "WVCQ", "QMDD"):
        return "quality mark — metadata"
    if any(k in cu for k in ("T_K", "TOB", "TD", "QOB", "MIXR", "REHU", "WSPD", "WDIR", "WS10", "WD10", "UOB", "VOB", "U_MS", "V_MS", "UOB")):
        return "observed value"
    if any(k in cu for k in ("TIME", "RECEIVED", "RCT", "DHR", "RPT", "AGE")):
        return "time / receipt"
    if any(k in cu for k in ("LAT", "LON", "XOB", "YOB", "XDR", "YDR", "POB", "PRLC", "FLVL", "ZOB", "ELV", "HEIGHT", "PSAL", "IALT")):
        return "position / level"
    if any(k in cu for k in ("SID", "RPID", "ACID", "ACRN", "PLATFORM", "SAID", "SAID", "OGCE", "GNAP", "BORG", "BUHD")):
        return "platform identifier"
    return "metadata"


def cmd_budget(a):
    from offgrid_da.obs_selection import budget
    cov = pd.read_csv(C.INV / "coverage.csv")
    df = budget.run(cov)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(df[["stream", "raw_5y_GiB_listed", "raw_new_download_GiB", "decode_MiB_per_s", "decoded_parquet_5y_GiB", "cpu_decode_hours_5y", "download_hours_at_measured_rate", "effective_records_per_cycle_median", "compact_cache_64B_GiB", "peak_keep_all_raw_GiB"]].to_string())


def cmd_ingest(a):
    from offgrid_da.obs_selection import ingest
    df = ingest.run(valid=a.valid, gpu=a.gpu)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(df.to_string())


def cmd_proxy(a):
    from offgrid_da.obs_selection import proxy, metar_fields as MF
    out, pm = proxy.run()
    C.PROXY.mkdir(parents=True, exist_ok=True)
    out.to_csv(C.PROXY / "proxy_S.csv", index=False); pm.to_csv(C.PROXY / "proxy_S_monthly.csv", index=False)
    cycles = sorted({pd.Timestamp(f"{y}-{m:02d}-15T00") for y in (2018, 2019, 2020) for m in range(1, 13)})
    outv, pmv = MF.run(cycles)
    outv.to_csv(C.PROXY / "proxy_V.csv", index=False); pmv.to_csv(C.PROXY / "proxy_V_monthly.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(out.to_string()); print(outv.to_string())


def cmd_report(a):
    from offgrid_da.obs_selection import report
    report.build(copy_to=ROOT / "docs/experiment_logs/obs_selection_h6_tables" if a.copy else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory").set_defaults(fn=cmd_inventory)
    sub.add_parser("download-samples").set_defaults(fn=cmd_download_samples)
    sub.add_parser("download-proxy").set_defaults(fn=cmd_download_proxy)
    sub.add_parser("decode").set_defaults(fn=cmd_decode)
    p = sub.add_parser("decode-satwnd"); p.add_argument("--nproc", type=int, default=6, help="workers per file"); p.add_argument("--tag", default="satwnd_d15"); p.set_defaults(fn=cmd_decode_satwnd)
    sub.add_parser("audit").set_defaults(fn=cmd_audit)
    sub.add_parser("budget").set_defaults(fn=cmd_budget)
    p = sub.add_parser("ingest"); p.add_argument("--gpu", type=int, default=1); p.add_argument("--valid", default="2021-01-15T00"); p.set_defaults(fn=cmd_ingest)
    sub.add_parser("proxy").set_defaults(fn=cmd_proxy)
    p = sub.add_parser("report"); p.add_argument("--copy", action="store_true", help="copy small summary tables into docs/experiment_logs/obs_selection_h6_tables"); p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
