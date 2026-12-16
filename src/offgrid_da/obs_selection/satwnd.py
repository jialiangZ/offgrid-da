"""SATWND (AMV) decoder for NNJA ``amv/satwnd`` (NCEP re-encoded WMO 3-10-195, centre 7 / master 29).

One subset = one atmospheric motion vector.  Verified layout on ``gdas.20210115.t00z.satwnd.tm00.bufr_d`` (2026-12-16):
  bulletin (SEQNUM/BUHD/BORG/BULTIM/BBB) | RCTS + RCYR..RCMI (NCEP receipt time, per vector) | RPID | CORN |
  SAID OGCE SCLF SAZA SSNX SSNY | YEAR..SECOND (nominal wind time) | CLAT CLON | SIDP SWCM SCCF SCBW | PRLC |
  delayed replication of quality blocks (OGCE GNAP PCCF MAQC NCTH) | WDIR WSPD | quality blocks | CCST |
  up to 4 replicated wind blocks {TSIG(28 start-of-scan) HOUR MINU SECO, TSIG(29 end-of-scan) HOUR MINU SECO, WDIR, WSPD} |
  up to 10 replicated height blocks {HAMD, PRLC, TMDBST}.
WMO 008021: 28 = start of scan, 29 = end of scan or time of ending.  ``last_image_time`` = max populated end-of-scan over the
wind blocks (plan §A1.2 check "生成风矢量所用最后影像时间"); ``first_image_time`` = min populated start-of-scan.

pybufrkit (pure Python) parses SATWND at ≈0.3k subsets/s (≈0.06 MiB/s); a 240 MiB cycle takes ≈70 min single-core, so
``decode_satwnd_parallel`` splits the file at message boundaries (BUFR section-0 3-byte length; the first six messages are the
Table-A / template definitions that every worker needs) and decodes chunks in parallel processes.  Costs are reported in the manifest.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import pandas as pd

from .decode import _flatten, _receipt, _s, _time_from, _val, messages

SATWND_FIELDS = {35195: "seqnum", 35021: "buhd", 35023: "borg", 35022: "bultim", 35194: "bbb", 1198: "rpid", 33215: "corn", 1007: "said", 2020: "sclf",
                 7024: "saza", 2028: "ssnx_m", 2029: "ssny_m", 2152: "sidp", 2023: "swcm", 2153: "sccf_hz", 2154: "scbw_hz", 12071: "ccst_k"}
QUALITY = {1033: "ogce", 1032: "gnap", 33007: "pccf", 33035: "maqc", 33036: "ncth"}


def parse_intervals(els, obs) -> list[dict]:
    """Populated {start, end} scan intervals from the TSIG(28)/HOUR MINU SECO … TSIG(29)/… blocks (times share the vector's date)."""
    intervals = []; j = 0
    while j < len(els):
        k, v = els[j]
        if k == 8021 and j + 3 < len(els) and els[j + 1][0] == 4004 and els[j + 2][0] == 4005 and els[j + 3][0] == 4006 and obs is not None:
            try:
                tt = obs.replace(hour=int(els[j + 1][1] or 0), minute=int(els[j + 2][1] or 0), second=int(els[j + 3][1] or 0))
            except (ValueError, TypeError):
                tt = None
            if v == 28:
                intervals.append({"start": tt, "end": None})
            elif v == 29 and intervals and intervals[-1]["end"] is None:
                intervals[-1]["end"] = tt
            j += 4; continue
        j += 1
    return intervals


def _rows_from_message(m, fname: str, mi: int, si_offset: int = 0) -> list[dict]:
    rows = []
    td = m.template_data.value
    for si, (ds, vs) in enumerate(zip(td.decoded_descriptors_all_subsets, td.decoded_values_all_subsets)):
        els = _flatten(ds, vs)
        r = {"file": fname, "msg": mi, "subset": si + si_offset}
        qblocks = []; cur_q = {}; obs = None; recv = None
        wind_blocks = 0; height_blocks = 0
        j = 0
        while j < len(els):
            k, v = els[j]
            if k == 4001 and obs is None:
                obs = _time_from(els, j, with_seconds=True); j += 6; continue
            if k == 8202:
                r["rcts"] = v; recv = _receipt(els, j); j += 6; continue
            if k in QUALITY:
                cur_q[QUALITY[k]] = v
                if k == 33036:
                    qblocks.append(cur_q); cur_q = {}
                j += 1; continue
            if k == 8021 and j + 3 < len(els) and els[j + 1][0] == 4004 and els[j + 2][0] == 4005 and els[j + 3][0] == 4006 and obs is not None:
                try:
                    tt = obs.replace(hour=int(els[j + 1][1] or 0), minute=int(els[j + 2][1] or 0), second=int(els[j + 3][1] or 0))
                except (ValueError, TypeError):
                    tt = None
                if v == 28:
                    r.setdefault("_iv", []).append({"start": tt, "end": None})
                elif v == 29 and r.get("_iv") and r["_iv"][-1]["end"] is None:
                    r["_iv"][-1]["end"] = tt
                j += 4; continue
            if k == 11001 and v is not None:
                wind_blocks += 1
                if "wdir" not in r:
                    r["wdir"] = v
                j += 1; continue
            if k == 11002 and v is not None and "wspd" not in r:
                r["wspd"] = v; j += 1; continue
            if k == 7004 and "prlc_pa" not in r:
                r["prlc_pa"] = v; j += 1; continue
            if k == 2163 and v is not None and "hamd" not in r:
                r["hamd"] = v; height_blocks += 1; j += 1; continue
            if k == 12001 and v is not None and "tmdbst_k" not in r:
                r["tmdbst_k"] = v; j += 1; continue
            if k == 5002 and "lat" not in r:
                r["lat"] = float(v) if v is not None else None; j += 1; continue
            if k == 6002 and "lon" not in r:
                r["lon"] = float(v) if v is not None else None; j += 1; continue
            if k in SATWND_FIELDS and SATWND_FIELDS[k] not in r:
                r[SATWND_FIELDS[k]] = _s(v)
            j += 1
        r["q_gnap"] = qblocks[0].get("gnap") if qblocks else None; r["q_pccf"] = qblocks[0].get("pccf") if qblocks else None
        r["q_maqc"] = qblocks[0].get("maqc") if qblocks else None; r["q_ncth"] = qblocks[0].get("ncth") if qblocks else None
        r["q_pccf_max"] = max((qb.get("pccf") for qb in qblocks if qb.get("pccf") is not None), default=None)
        r["n_quality_blocks"] = len(qblocks)
        r["obs_time"] = obs; r["received"] = recv
        intervals = r.pop("_iv", [])
        starts = [i["start"] for i in intervals if i["start"] is not None]; ends = [i["end"] for i in intervals if i["end"] is not None]
        r["first_image_time"] = min(starts) if starts else None; r["last_image_time"] = max(ends) if ends else None
        r["n_intervals"] = len(intervals); r["n_wind_blocks"] = wind_blocks; r["n_height_blocks"] = height_blocks
        rows.append(r)
    return rows


def decode_satwnd(path) -> tuple[pd.DataFrame, dict]:
    """Single-process decoder (slow: ≈0.06 MiB/s).  Use ``decode_satwnd_parallel`` for full cycles."""
    path = Path(path); t0 = time.time(); rows = []; n_msg = 0
    for mi, m in enumerate(messages(path)):
        if _val(m, "data_category") != 5 or _val(m, "n_subsets") == 0:
            continue
        n_msg += 1
        rows += _rows_from_message(m, path.name, mi)
    df = pd.DataFrame(rows)
    stats = {"file": path.name, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "data_messages": n_msg, "subsets": len(rows),
             "decode_seconds": round(time.time() - t0, 2), "has_receipt_fraction": float(df.received.notna().mean()) if len(df) else None,
             "has_last_image_fraction": float(df.last_image_time.notna().mean()) if len(df) else None, "decoder": "pybufrkit single-process"}
    return df, stats


# ---------------------------------------------------------------------------------------------- parallel
def message_offsets(data: bytes) -> list[dict]:
    """Every BUFR message: start, length, data category and number of subsets, read one message at a time with pybufrkit's
    ``info_only`` mode (section 0–3 only; ≈10 s for a 240 MiB / 25k-message file).  Padding bytes between messages are skipped.
    Table / template-definition messages (category 11, or category 5 with 0 subsets) recur before each producer block."""
    import logging; logging.disable(logging.WARNING)
    from pybufrkit.decoder import Decoder, generate_bufr_message
    dec = Decoder(fallback_or_ignore_missing_tables=True)
    out = []; pos = 0
    while pos < len(data):
        if data[pos:pos + 4] != b"BUFR":
            nxt = data.find(b"BUFR", pos)
            if nxt < 0:
                break
            pos = nxt
        for m in generate_bufr_message(dec, data[pos:pos + 3_000_000], info_only=True):
            out.append({"start": pos, "length": int(m.length.value), "category": int(m.data_category.value), "n_subsets": int(m.n_subsets.value)})
            pos += int(m.length.value)
            break
    return out


def _worker(args):
    """Decode one chunk after the definition prefix.  ``continue_on_error`` skips a message whose local sequences are undefined even
    with the prefix (reported as ``skipped`` so the loss is visible in the manifest)."""
    prefix, chunk, fname, mi0, nproc, wid, expected = args
    import logging; logging.disable(logging.WARNING)
    from pybufrkit.decoder import Decoder, generate_bufr_message
    dec = Decoder(fallback_or_ignore_missing_tables=True)
    rows = []; n_msg = 0; t0 = time.time(); errors = []
    for mi, m in enumerate(generate_bufr_message(dec, prefix + chunk, continue_on_error=True)):
        if _val(m, "data_category") != 5 or _val(m, "n_subsets") == 0:
            continue
        try:
            rows += _rows_from_message(m, fname, mi0 + mi)
        except Exception as e:  # noqa: BLE001  (never silent: the error type is reported in the manifest)
            errors.append(f"{type(e).__name__}: {str(e)[:60]}"); continue
        n_msg += 1
    return {"wid": wid, "rows": rows, "data_messages": n_msg, "expected_data_messages": expected, "skipped": expected - n_msg, "row_errors": sorted(set(errors))[:3],
            "seconds": round(time.time() - t0, 1)}


def decode_satwnd_parallel(path, nproc: int = 24, pool: str = "process") -> tuple[pd.DataFrame, dict]:
    """Split data messages into ``nproc`` contiguous chunks decoded in parallel processes; each worker first re-reads every table /
    template-definition message (category 11, or category 5 with 0 subsets — they recur throughout the file for new producers) that
    precedes its chunk, so the NCEP local sequences (e.g. 3-62-116) are defined.  Results are concatenated in message order."""
    import multiprocessing as mp
    path = Path(path); data = path.read_bytes(); t0 = time.time()
    offs = message_offsets(data)
    is_def = [o["category"] == 11 or (o["category"] == 5 and o["n_subsets"] == 0) for o in offs]
    body = [i for i, d in enumerate(is_def) if not d]
    ndef = int(sum(is_def))
    n = len(body); per = (n + nproc - 1) // nproc
    jobs = []
    for w in range(nproc):
        part = body[w * per:(w + 1) * per]
        if not part:
            continue
        first = part[0]
        pre = b"".join(data[offs[i]["start"]:offs[i]["start"] + offs[i]["length"]] for i in range(first) if is_def[i])   # every definition before the chunk
        chunk = b"".join(data[offs[i]["start"]:offs[i]["start"] + offs[i]["length"]] for i in part)
        n_in = sum(1 for i in part)
        jobs.append((pre, chunk, path.name, first, nproc, w, n_in))
    if pool == "process" and nproc > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(len(jobs)) as p:
            res = p.map(_worker, jobs)
    else:
        res = [_worker(j) for j in jobs]
    rows = []; n_msg = 0; wsec = []; skipped = 0; row_errors = []
    for r in res:
        rows += r["rows"]; n_msg += r["data_messages"]; wsec.append(r["seconds"]); skipped += r["skipped"]; row_errors += r["row_errors"]
    df = pd.DataFrame(rows).sort_values(["msg", "subset"]).reset_index(drop=True) if rows else pd.DataFrame()
    stats = {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "messages_total": len(offs), "definition_messages": ndef,
             "expected_subsets": int(sum(o["n_subsets"] for i, o in enumerate(offs) if not is_def[i])), "data_messages": n_msg, "skipped_messages": skipped, "row_errors": sorted(set(row_errors))[:3], "subsets": len(rows), "decode_seconds_wall": round(time.time() - t0, 1), "decode_seconds_cpu_sum": round(float(sum(wsec)), 1),
             "n_workers": len(jobs), "decoder": "pybufrkit parallel (fork)", "has_receipt_fraction": float(df.received.notna().mean()) if len(df) else None,
             "has_last_image_fraction": float(df.last_image_time.notna().mean()) if len(df) else None}
    return df, stats
