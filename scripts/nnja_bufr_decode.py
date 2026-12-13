#!/usr/bin/env python
"""Decode NOAA/NASA Joint Archive (NNJA) upper-air conventional BUFR (``conv/convbufr/adpupa``) into flat parquet.

Runs in the *isolated* BUFR environment (pybufrkit, pure Python; the project venv is deliberately untouched):
    uv venv /home/user/ssd/jialiang/offgrid-da/venv-bufr && uv pip install --python .../bin/python pybufrkit pandas pyarrow
    .../venv-bufr/bin/python scripts/nnja_bufr_decode.py --files <adpupa.bufr_d.nr ...> --out outputs/obs_time_pilot/radiosonde/decoded

Message layout (verified 2026-12-13 on gdas.20210115.t00z.adpupa.bufr_d, centre 7, master table 29, local table 1,
WMO sequence 3-10-200 wrapped in NCEP local sequences 3-063-218/220/222 + 3-10-001 + 2-06-001):
  nominal YEAR/MNTH/DAYS/HOUR (004001-004004) | per part: RCTS (008202, NCEP local table 0-08-202: 1=NCEP, 2=NWSTG,
  4-7 = TEMP AA/BB/CC/DD receipt, 8-11 = PILOT AA..DD receipt) + RCYR/RCMO/RCDY/RCHR/RCMI (004200-004204) |
  bulletin SEQNUM/BUHD/BORG/BULTIM/BBB (035195/035021/035023/035022/035194) | RPID (001198) CLAT (005002) CLON (006002)
  SELV (007001) WMOB/WMOS (001001/001002) | optional SST1, SIRC, TTSS, UALNHR/UALNMN (004210/004211 launch time) |
  per part: RATP (002011) A4ME (002003) CORN (033215 corrected-report indicator) UAPART (001192 TTAA/TTBB/TTCC/TTDD/
  PPAA/..) TIWM (002002) then delayed-replicated levels: VSIG (008001) QMPR PRLC (007004 Pa) QMGP [GP07 (007008 m2/s2)
  | GP10 (010008 m)] [QMWN WDIR (011001) WSPD (011002)] [QMAT TMDB (012101 K)] [QMDD TMDP (012103 K)] ...
There is NO per-level elapsed time and no receipt time per level: the whole profile is limited by the part receipt time.
Raw report strings (058008 RRSTG) and embedded table-definition messages (205064) are skipped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

logging.disable(logging.WARNING)
RCTS_MEANING = {0: "general decoder", 1: "NCEP", 2: "NWSTG", 3: "ARINC", 4: "TEMP AA", 5: "TEMP BB", 6: "TEMP CC", 7: "TEMP DD",
                8: "PILOT AA", 9: "PILOT BB", 10: "PILOT CC", 11: "PILOT DD"}
RCTS_TO_PART = {4: "TTAA", 5: "TTBB", 6: "TTCC", 7: "TTDD", 8: "PPAA", 9: "PPBB", 10: "PPCC", 11: "PPDD"}
G = 9.80665


def _s(v):
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("ascii").strip() or None
        except UnicodeDecodeError:
            return None
    return v


def _receipt(j, els):
    """RCTS at j followed by RCYR..RCMI; returns (rcts, datetime|None)."""
    if j + 5 >= len(els) or els[j + 1][0] != 4200:
        return None, None
    y, mo, d, h, mi = (els[j + i][1] for i in range(1, 6))
    if not y or y <= 0 or mo is None or d is None or h is None or mi is None:
        return None, None
    try:
        return None, dt.datetime(y, mo, d, h, mi)
    except ValueError:
        return None, None


def decode_file(path: Path):
    from pybufrkit.decoder import Decoder, generate_bufr_message
    dec = Decoder(fallback_or_ignore_missing_tables=True)
    data = path.read_bytes()
    reports, parts, levels = [], [], []
    i_rep = 0
    for m in generate_bufr_message(dec, data, wire_template_data=True):
        td = m.template_data.value
        if not td.decoded_descriptors_all_subsets:
            continue
        for ds, vs in zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets):
            els = [(d.id, v) for d, v in zip(ds, vs)]
            nominal = None; receipts = []; bulletin = {}; rpid = lat = lon = selv = None; wmob = wmos = None
            launch_h = launch_m = None; ratp = a4me = corn = None; sst1 = None
            cur_part = None; cur_level = None; part_list = []; parts0 = len(parts)
            j = 0
            while j < len(els):
                k, v = els[j]
                if k == 4001 and nominal is None and v:
                    try:
                        nominal = dt.datetime(v, els[j + 1][1], els[j + 2][1], els[j + 3][1])
                    except (ValueError, TypeError):
                        nominal = None
                    j += 4; continue
                if k == 8202:
                    rcts, rt = _receipt(j, els)
                    receipts.append({"rcts": v, "rcts_meaning": RCTS_MEANING.get(v), "received": rt, "nominal_in_report": nominal})
                    j += 6; continue
                if k == 35021: bulletin["buhd"] = _s(v)
                elif k == 35023: bulletin["borg"] = _s(v)
                elif k == 35022: bulletin["bultim"] = _s(v)
                elif k == 35194: bulletin["bbb"] = _s(v)
                elif k == 35195: bulletin["seqnum"] = _s(v)
                elif k == 1198: rpid = _s(v)
                elif k == 5002: lat = v
                elif k == 6002: lon = v
                elif k == 7001: selv = v
                elif k == 1001: wmob = v
                elif k == 1002: wmos = v
                elif k == 4210: launch_h = v
                elif k == 4211: launch_m = v
                elif k == 2011: ratp = v
                elif k == 2003: a4me = v
                elif k == 33215: corn = v
                elif k == 22043: sst1 = v
                elif k == 1192:  # UAPART: a part header (all part headers precede ONE delayed replication of levels)
                    cur_part = {"report": i_rep, "part": _s(v) or "?", "ratp": ratp, "a4me": a4me, "corn": corn}
                    parts.append(cur_part); part_list.append(cur_part["part"])
                elif k == 8001:  # VSIG: a new level begins (report-level union: parts cannot be separated in this encoding)
                    cur_level = {"report": i_rep, "vsig": v, "pressure_pa": None, "gph_m": None, "t_k": None, "td_k": None, "wdir": None, "wspd": None,
                                 "qmpr": None, "qmgp": None, "qmat": None, "qmdd": None, "qmwn": None}
                    levels.append(cur_level)
                elif cur_level is not None:
                    if k == 7004: cur_level["pressure_pa"] = v
                    elif k == 7008: cur_level["gph_m"] = (v / G) if v is not None else None
                    elif k == 10008: cur_level["gph_m"] = v
                    elif k == 12101: cur_level["t_k"] = v
                    elif k == 12103: cur_level["td_k"] = v
                    elif k == 11001: cur_level["wdir"] = v
                    elif k == 11002: cur_level["wspd"] = v
                    elif k == 33207: cur_level["qmpr"] = v
                    elif k == 33192: cur_level["qmgp"] = v
                    elif k == 33193: cur_level["qmat"] = v
                    elif k == 33194: cur_level["qmdd"] = v
                    elif k == 33195: cur_level["qmwn"] = v
                j += 1
            # attach receipts to parts: by RCTS->part name, else positional
            by_part = {}
            for r in receipts:
                name = RCTS_TO_PART.get(r["rcts"])
                if name and name in part_list and name not in by_part:
                    by_part[name] = r["received"]
            pos = [r for r in receipts if RCTS_TO_PART.get(r["rcts"]) not in part_list or r["rcts"] in (0, 1, 2, 3)]
            for i, p in enumerate(parts[parts0:]):  # only this report's parts
                p["received"] = by_part.get(p["part"])
                if p["received"] is None and i < len(pos):
                    p["received"] = pos[i]["received"]; p["received_rcts"] = pos[i]["rcts"]
                p["received_rcts"] = p.get("received_rcts", next((r["rcts"] for r in receipts if r["received"] == p["received"] and p["received"] is not None), None))
            launch = None
            if launch_h is not None and nominal is not None:
                base = nominal.replace(hour=0, minute=0)
                if launch_h > 12 and nominal.hour <= 1:  # nominal 00Z report launched the previous evening
                    base -= dt.timedelta(days=1)
                try:
                    launch = base.replace(hour=int(launch_h), minute=int(launch_m or 0))
                except ValueError:
                    launch = None
            reports.append({"report": i_rep, "file": path.name, "nominal_time": nominal, "launch_time": launch, "launch_hour": launch_h, "launch_minute": launch_m,
                            "rpid": rpid, "wmob": wmob, "wmos": wmos, "lat": lat, "lon": lon, "elev_m": selv, "sst1": sst1,
                            "buhd": bulletin.get("buhd"), "borg": bulletin.get("borg"), "bultim": bulletin.get("bultim"), "bbb": bulletin.get("bbb"), "seqnum": bulletin.get("seqnum"),
                            "n_receipts": len(receipts), "receipts": json.dumps([(r["rcts"], r["received"].isoformat() if r["received"] else None) for r in receipts]),
                            "parts": "|".join(part_list), "ratp": ratp, "a4me": a4me, "corn": corn})
            i_rep += 1
    rep = pd.DataFrame(reports); lev = pd.DataFrame(levels)
    received = [p.pop("received") for p in parts]; rcts = [p.pop("received_rcts") for p in parts]
    par = pd.DataFrame(parts)
    par["received"] = pd.to_datetime(pd.Series(received, dtype="object"), errors="coerce")
    par["received_rcts"] = pd.array([int(x) if x is not None else pd.NA for x in rcts], dtype="Int64")
    for df in (rep, par, lev):
        if df.empty:
            raise ValueError(f"no data decoded from {path}")
    par["file"] = path.name; lev["file"] = path.name
    par["report_global"] = par["report"]; lev["report_global"] = lev["report"]
    return rep, par, lev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None, help="group tag (default: common prefix of file names)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, P, L, man = [], [], [], []
    for f in a.files:
        p = Path(f); t0 = time.time()
        rep, par, lev = decode_file(p)
        man.append({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size, "reports": len(rep), "parts": len(par), "levels": len(lev),
                    "decode_seconds": round(time.time() - t0, 2), "nominal_hours": sorted(rep.nominal_time.dt.hour.unique().tolist())})
        R.append(rep); P.append(par); L.append(lev)
        print(f"{p.name}: reports {len(rep)} parts {len(par)} levels {len(lev)} {time.time() - t0:.1f}s", flush=True)
    rep = pd.concat(R, ignore_index=True); par = pd.concat(P, ignore_index=True); lev = pd.concat(L, ignore_index=True)
    off = 0; rep["report_global"] = range(len(rep))
    # make part/level global ids consistent
    par_ids = []; lev_ids = []
    for r in man:
        pass
    par["report_global"] = par.groupby("file").cumcount() if False else par["report"]
    lev["report_global"] = lev["report"]
    # recompute global ids by file order
    o = 0; parts_global = []
    for f in rep["file"].drop_duplicates():
        n = int((rep.file == f).sum()); sel = par.file == f
        par.loc[sel, "report_global"] = par.loc[sel, "report"] + o
        lev.loc[lev.file == f, "report_global"] = lev.loc[lev.file == f, "report"] + o
        o += n
    tag = a.tag or "adpupa"
    rep.to_parquet(out / f"{tag}_reports.parquet", index=False)
    par.to_parquet(out / f"{tag}_parts.parquet", index=False)
    lev.to_parquet(out / f"{tag}_levels.parquet", index=False)
    (out / f"{tag}_manifest.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": man, "reports": len(rep), "parts": len(par), "levels": len(lev),
                                                          "decoder": "pybufrkit", "layout": __doc__}, indent=2) + "\n")
    print("written", out / tag)


if __name__ == "__main__":
    sys.exit(main())
