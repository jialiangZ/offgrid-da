"""Generic NCEP BUFR inspection and flat decoders (pybufrkit 0.2.26, isolated ``venv-bufr``; plan §A1.2 "先核验一份真实文件能否解码").

Streams (NNJA, centre 7, master table 29 / local table 1 — NCEP re-encoded WMO BUFR):
  * ``aircft`` / ``aircar`` — one subset = one aircraft report: nominal YEAR..SECOND, ``RCTS`` + ``RCYR..RCMI`` receipt time
    (NCEP decode receipt), bulletin header, ``RPID``/``ACID``/``ACRN`` platform identifiers, ``CLAT/CLON``, ``FLVL``/``PSAL``/``PRLC``/
    ``IALT`` altitude, phase-of-flight ``POAF/DPOF``, ``RSRD/EXPRSRD`` redistribution flag + expiry, then
    ``QMAT TMDB`` (K), ``QMWN WDIR/WSPD`` (m/s), optional ``11031/11032`` u/v, ``QMDD TMDP``/``MIXR``/``REHU`` humidity, raw strings.
  * ``ascatw`` / ``ascatt`` — one subset = one wind-vector cell: YEAR..SECOND, ``CLAT/CLON``, ``CTCN``, ``WD10/WS10`` (10 m wind),
    ``WVCQ`` (24-bit cell-quality flag table), ``RPID``, ``SAID`` satellite, ``ACAV``, ``BSCD``, ``LKCS``.
  * ``satwnd`` — one subset = one AMV (see ``decode_satwnd`` after inspection of a real file).
  * prepbufr format (``prepbufr.acft_profiles``, ``prepbufr``): NCEP "prepbufr" BUFR (categories 103/104) — per report ``SID XOB YOB
    DHR ELV TYP T29 TSB RPT TCOR RSRD EXPRSRD RCT`` and per level (``CAT``) ``POB PQM TOB TQM QOB QQM ZOB ZQM UOB VOB WQM XDR YDR HRDR`` plus
    the GSI ``*FC`` forecast interpolations and ``*PC/*RC`` event codes (recorded, never used as model input).

Nothing here is specific to a model: decoders emit flat tables + a manifest (sha256, bytes, counts, seconds).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import time
from collections import Counter, OrderedDict
from pathlib import Path

import pandas as pd

logging.disable(logging.WARNING)

RCTS_MEANING = {0: "general decoder", 1: "NCEP", 2: "NWSTG", 3: "ARINC", 4: "TEMP AA", 5: "TEMP BB", 6: "TEMP CC", 7: "TEMP DD",
                8: "PILOT AA", 9: "PILOT BB", 10: "PILOT CC", 11: "PILOT DD"}


def messages(path):
    from pybufrkit.decoder import Decoder, generate_bufr_message
    dec = Decoder(fallback_or_ignore_missing_tables=True)
    data = Path(path).read_bytes()
    for m in generate_bufr_message(dec, data, wire_template_data=True):
        yield m


def _val(m, a):
    v = getattr(m, a)
    return v.value if hasattr(v, "value") else v


def header(m) -> dict:
    return {"edition": _val(m, "edition"), "data_category": _val(m, "data_category"), "centre": _val(m, "originating_centre"),
            "subcentre": _val(m, "originating_subcentre"), "master_table": _val(m, "master_table_number"), "master_version": _val(m, "master_table_version"),
            "local_version": _val(m, "local_table_version"), "n_subsets": _val(m, "n_subsets"), "compressed": _val(m, "is_compressed"),
            "unexpanded": [x.value if hasattr(x, "value") else x for x in _val(m, "unexpanded_descriptors")]}


def _s(v):
    if isinstance(v, (bytes, bytearray)):
        try:
            return v.decode("ascii").strip() or None
        except UnicodeDecodeError:
            return None
    return v


# ---------------------------------------------------------------------------------------------- inspection
def inspect(path, max_messages: int = 400, show: int = 1) -> dict:
    seqs = Counter(); vocab = OrderedDict(); heads = Counter(); n = n_sub = 0; first = None
    for m in messages(path):
        n += 1
        heads[json.dumps(header(m))] += 1
        td = m.template_data.value
        for ds, vs in zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets):
            n_sub += 1
            ids = tuple(d.id for d in ds); seqs[ids] += 1
            for d in ds:
                if getattr(d, "F", None) == 0 and d.id not in vocab:
                    vocab[d.id] = {"FXY": f"{d.F}{d.X:02d}{d.Y:03d}", "name": getattr(d, "name", f"<{type(d).__name__}>"), "unit": getattr(d, "unit", None),
                                   "scale": getattr(d, "scale", None), "refval": getattr(d, "refval", None), "nbits": getattr(d, "nbits", None)}
            if first is None and n <= show and len(ids) < 400:
                first = [(d.id, f"{d.F}{d.X:02d}{d.Y:03d}", getattr(d, "name", "<op>"), getattr(d, "unit", ""), v) for d, v in zip(ds, vs)]
        if n >= max_messages:
            break
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "messages_scanned": n, "subsets_scanned": n_sub, "headers": dict(heads),
            "n_distinct_sequences": len(seqs), "sequences": [{"count": c, "n_descriptors": len(s), "ids": list(s)} for s, c in seqs.most_common(10)],
            "vocab": vocab, "first_message_values": first}


# ---------------------------------------------------------------------------------------------- helpers
def _flatten(ds, vs):
    """Ordered list of (id, value) for element descriptors (F=0); replication factors of 031001 are dropped except when a value is attached."""
    out = []
    for d, v in zip(ds, vs):
        if getattr(d, "F", None) != 0:
            continue
        out.append((d.id, v))
    return out


def _time_from(els, start_idx, with_seconds=False):
    """YEAR MNTH DAYS HOUR [MINU [SECO]] starting at start_idx -> datetime|None."""
    try:
        y, mo, d, h = (els[start_idx + i][1] for i in range(4))
        mi = els[start_idx + 4][1] if with_seconds or len(els) > start_idx + 4 else 0
        se = els[start_idx + 5][1] if with_seconds and len(els) > start_idx + 5 else 0
        if not y or y <= 0 or mo is None or d is None or h is None:
            return None
        return dt.datetime(int(y), int(mo), int(d), int(h), int(mi or 0), int(se or 0))
    except (ValueError, TypeError, IndexError):
        return None


def _receipt(els, j):
    if j + 5 >= len(els) or els[j + 1][0] != 4200:
        return None
    y, mo, d, h, mi = (els[j + i][1] for i in range(1, 6))
    if not y or y <= 0 or mo is None or d is None or h is None or mi is None:
        return None
    try:
        return dt.datetime(int(y), int(mo), int(d), int(h), int(mi))
    except ValueError:
        return None


def _first(els, kid):
    for k, v in els:
        if k == kid and v is not None:
            return v
    return None


# ---------------------------------------------------------------------------------------------- aircraft
AIRCRAFT_FIELDS = {35200: "rsrd", 35201: "exprsrd_h", 35021: "buhd", 35023: "borg", 35022: "bultim", 35194: "bbb", 33215: "corn",
                   1198: "rpid", 1006: "acid", 1008: "acrn", 1111: "oapt", 1112: "dapt", 2065: "arst",
                   7197: "flvl_m", 7196: "psal_m", 7004: "prlc_pa", 10070: "ialt_m", 7002: "height_m", 7007: "flvl_hpa",
                   8004: "pof", 8009: "dpof", 2062: "tadr", 2001: "tost", 2064: "rolq", 2070: "osll", 2005: "pcat", 2002: "tiwm", 33025: "intv", 33026: "mstq",
                   33193: "qmat", 12101: "t_k", 33195: "qmwn", 11001: "wdir", 11002: "wspd", 11031: "u_ms", 11032: "v_ms", 11036: "w_component?",
                   33194: "qmdd", 12103: "td_k", 13002: "mixr", 13003: "rehu", 11100: "tasp", 11101: "avlu", 11102: "avlv", 11104: "acth",
                   20061: "lat_displacement", 20062: "lon_displacement", 1009: "aircraft_type?", 20001: "flight_type?", 7010: "height_of_sensor_m",
                   11033: "w_vertical_ms", 11076: "turbulence?", 20003: "flight_phase_detail?", 20041: "icing?", 2061: "mixing_ratio_type?",
                   1023: "aircraft_type_code?", 20194: "turbulence_code1?", 20195: "turbulence_code2?", 20196: "icing_code1?", 20197: "icing_code2?"}


def decode_aircraft(path) -> tuple[pd.DataFrame, dict]:
    """One row per subset (= one aircraft report) for ``aircft``/``aircar`` NCEP BUFR."""
    path = Path(path); t0 = time.time(); rows = []; n_msg = 0; seqs = Counter(); vocab = OrderedDict()
    for mi, m in enumerate(messages(path)):
        if _val(m, "data_category") not in (4, 11):   # 11 = table-definition/other; aircraft data messages are category 4
            continue
        n_msg += 1
        td = m.template_data.value
        for si, (ds, vs) in enumerate(zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets)):
            els = _flatten(ds, vs)
            seqs[tuple(k for k, _ in els if k >= 100000 or k == 63000)] += 1
            for k, v in els:
                if k not in vocab and k not in (63000, 31001):
                    vocab[k] = None
            r = {"file": path.name, "msg": mi, "subset": si}
            obs = None; recv = None; rcts = None
            for j, (k, v) in enumerate(els):
                if k == 4001 and obs is None:
                    obs = _time_from(els, j, with_seconds=True)
                elif k == 8202:
                    rcts = v; recv = _receipt(els, j)
                elif k in AIRCRAFT_FIELDS and AIRCRAFT_FIELDS[k] not in r:
                    r[AIRCRAFT_FIELDS[k]] = _s(v)
                elif k in (5001, 5002) and "lat" not in r:
                    r["lat"] = float(v) if v is not None else None
                elif k in (6001, 6002) and "lon" not in r:
                    r["lon"] = float(v) if v is not None else None
            r["obs_time"] = obs; r["received"] = recv; r["rcts"] = rcts
            r["platform_id"] = r.get("acid") or r.get("acrn") or r.get("rpid")
            r["n_raw_strings"] = sum(1 for k, _ in els if k == 58008)
            r["n_elements"] = len(els)
            rows.append(r)
    df = pd.DataFrame(rows)
    stats = {"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "data_messages": n_msg, "subsets": len(rows),
             "decode_seconds": round(time.time() - t0, 2), "distinct_sequences": len(seqs), "descriptor_ids_seen": sorted(vocab)}
    return df, stats


# ---------------------------------------------------------------------------------------------- ASCAT
ASCAT_FIELDS = {6034: "ctcn", 11011: "wd10", 11012: "ws10", 21155: "wvcq", 1198: "rpid", 1007: "said", 8022: "acav", 21156: "bscd", 21104: "lkcs",
                22063: "scat_data_type", 22064: "scat_type", 33032: "qifn", 33033: "qiff", 33192: "qm gp", 11031: "u10", 11032: "v10", 22055: "instrument_type",
                22056: "scat_id", 31002: "extended_delayed_repl"}


def decode_ascat(path) -> tuple[pd.DataFrame, dict]:
    """One row per subset (= one wind-vector cell) for ``ascatw``/``ascatt``."""
    path = Path(path); t0 = time.time(); rows = []; n_msg = 0; seqs = Counter(); vocab = OrderedDict()
    for mi, m in enumerate(messages(path)):
        if _val(m, "data_category") not in (1, 4, 10, 12):   # prepbufr categories excluded; keep observation categories
            cat = _val(m, "data_category")
            if cat in (3, 11):
                continue
        n_msg += 1
        td = m.template_data.value
        for si, (ds, vs) in enumerate(zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets)):
            els = _flatten(ds, vs)
            seqs[tuple(k for k, _ in els)] += 1
            for k, v in els:
                if getattr(ds[0], "F", None) == 0 and k not in vocab and k not in (63000, 31001):
                    vocab[k] = getattr(next(d for d, (kk, _) in zip(ds, els) if kk == k), "name", None)
            r = {"file": path.name, "msg": mi, "subset": si}
            obs = None; recv = None
            for j, (k, v) in enumerate(els):
                if k == 4001 and obs is None:
                    obs = _time_from(els, j, with_seconds=True)
                elif k == 8202:
                    recv = _receipt(els, j); r["rcts"] = v
                elif k in ASCAT_FIELDS and ASCAT_FIELDS[k] not in r:
                    r[ASCAT_FIELDS[k]] = _s(v)
                elif k == 5002 and "lat" not in r:
                    r["lat"] = float(v) if v is not None else None
                elif k == 6002 and "lon" not in r:
                    r["lon"] = float(v) if v is not None else None
            r["obs_time"] = obs; r["received"] = recv; r["n_elements"] = len(els)
            rows.append(r)
    df = pd.DataFrame(rows)
    stats = {"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "data_messages": n_msg, "subsets": len(rows),
             "decode_seconds": round(time.time() - t0, 2), "distinct_sequences": len(seqs), "top_sequences": [{"count": c, "ids": list(s)} for s, c in seqs.most_common(3)],
             "descriptor_ids_seen": sorted(vocab)}
    return df, stats


# ---------------------------------------------------------------------------------------------- prepbufr format
# Field names are taken from each file's own descriptor vocabulary (names are unique and table-driven), so no id map is hard-coded.


def _prepbufr_map(m):
    """id -> NAME from the message's own decoded descriptors (names are unique and table-driven)."""
    out = {}
    td = m.template_data.value
    for ds in td.decoded_descriptors_all_subsets:
        for d in ds:
            if getattr(d, "F", None) == 0 and hasattr(d, "name"):
                nm = d.name.strip().split()[0].upper() if d.name else None
                if nm and d.id not in out:
                    out[d.id] = nm
    return out


def decode_prepbufr(path, types: set[int] | None = None, max_reports: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """prepbufr-format file (NCEP categories 103/104) -> reports (one per subset) + levels (one per ``CAT`` block).

    Report fields precede the first ``CAT``; everything after belongs to the current level.  ``*FC`` forecast interpolations and
    ``*PC/*RC`` event codes are emitted for audit only (plan §A.3: never used as model input).
    """
    path = Path(path); t0 = time.time(); reports = []; levels = []; n_msg = 0; typ_counter = Counter(); idmap = {}
    for mi, m in enumerate(messages(path)):
        if _val(m, "data_category") not in (103, 104):
            continue
        n_msg += 1
        idmap.update(_prepbufr_map(m))
        td = m.template_data.value
        for si, (ds, vs) in enumerate(zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets)):
            els = _flatten(ds, vs)
            rid = len(reports)
            cur = {"file": path.name, "msg": mi, "subset": si, "report": rid}; curlev = None; nl = 0
            for k, v in els:
                nm = idmap.get(k)
                if nm is None:
                    continue
                if nm == "CAT":
                    if curlev is not None:
                        levels.append(curlev)
                    curlev = dict(cur, level=nl, CAT=v); nl += 1
                    continue
                if curlev is None:
                    if nm not in cur:
                        cur[nm] = _s(v)
                elif nm not in curlev:
                    curlev[nm] = _s(v)
            if curlev is not None:
                levels.append(curlev)
            cur["n_levels"] = nl
            typ_counter[cur.get("TYP")] += 1
            reports.append(cur)
            if max_reports and len(reports) >= max_reports:
                break
    rep = pd.DataFrame(reports)
    if types is not None and len(rep):
        rep = rep.loc[rep.TYP.isin(types)].reset_index(drop=True)
        keep = set(rep.report)
        levels = [l for l in levels if l["report"] in keep]
    lev = pd.DataFrame(levels)
    stats = {"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "data_messages": n_msg, "reports": len(rep), "levels": len(lev),
             "decode_seconds": round(time.time() - t0, 2), "report_types": {str(k): int(v) for k, v in typ_counter.most_common()},
             "level_fields": sorted(lev.columns.tolist()) if len(lev) else [], "report_fields": sorted(rep.columns.tolist()) if len(rep) else []}
    return rep, lev, stats


# ---------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect"); p.add_argument("file"); p.add_argument("--max-messages", type=int, default=400)
    p = sub.add_parser("decode"); p.add_argument("kind", choices=["aircraft", "ascat", "satwnd", "prepbufr"]); p.add_argument("files", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--types", default=None, help="prepbufr: comma-separated TYP values to keep")
    a = ap.parse_args(argv)
    if a.cmd == "inspect":
        r = inspect(a.file, max_messages=a.max_messages)
        print(json.dumps({k: v for k, v in r.items() if k not in ("vocab", "first_message_values", "sequences", "headers")}, indent=1))
        print("headers:", len(r["headers"]), "distinct sequences", r["n_distinct_sequences"])
        for h, c in list(r["headers"].items())[:3]:
            print(" header", c, h[:200])
        for s in r["sequences"]:
            print(" seq count", s["count"], "len", s["n_descriptors"], s["ids"][:70])
        print("--- vocab")
        for k, v in r["vocab"].items():
            print(k, v["FXY"], str(v["name"])[:60], "|", v["unit"], v["scale"], v["refval"], v["nbits"])
        print("--- first message values")
        for row in r["first_message_values"] or []:
            print(row)
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); R = []; L = []; M = []
    from . import satwnd
    for f in a.files:
        if a.kind == "aircraft":
            df, st = decode_aircraft(f)
        elif a.kind == "ascat":
            df, st = decode_ascat(f)
        elif a.kind == "satwnd":
            df, st = satwnd.decode_satwnd(f)
        else:
            types = {int(x) for x in a.types.split(",")} if a.types else None
            df, lev, st = decode_prepbufr(f, types=types); L.append(lev)
        R.append(df); M.append(st)
        print(f"{Path(f).name}: rows {len(df)} levels {st.get('levels', 0)} {st['decode_seconds']}s", flush=True)
    rep = pd.concat(R, ignore_index=True) if R else pd.DataFrame()
    rep.to_parquet(out / f"{a.tag}_reports.parquet", index=False)
    if L:
        lev = pd.concat(L, ignore_index=True); lev.to_parquet(out / f"{a.tag}_levels.parquet", index=False)
    (out / f"{a.tag}_manifest.json").write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": a.kind, "files": M, "rows": len(rep),
                                                            "levels": int(sum(m.get("levels", 0) for m in M)), "decode_seconds": round(sum(m["decode_seconds"] for m in M), 2)}, indent=2, default=str) + "\n")
    print("written", out / a.tag, "rows", len(rep))


if __name__ == "__main__":
    raise SystemExit(main())
