"""Five-year storage / compute budget from inventory (listing) × measured sample decode (plan §A1.3–A1.4).

Three storage layers per stream, each extrapolated to the 7,304-cycle cap (missing source cycles counted as gaps, never as zero bytes):
  raw            = listed bytes (5-year total; new download unless the files already exist locally for S3)
  decoded        = measured parquet bytes per cycle × 7,304 (pybufrkit flat tables, what the cache builder reads)
  compact cache  = effective records per cycle (phase-weighted median of the strict/effective group) × bytes per record (plan's 64 B
                   example and the measured 76 B float32 record of the independent branch) × 7,304, plus index/mask
CPU decode hours = measured decode seconds per byte × 7,304 cycles; download time = bytes / measured throughput.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, CYCLES_5Y, GIB, MIB, YEARS, STREAMS, atomic_json, timestamp, git_head, budget_ledger

INV = OUT / "inventory"
PHASES = (0, 6, 12, 18)


def _inv() -> dict:
    return json.loads((INV / "nnja_inventory_2018_2022.json").read_text())


def _decode_manifest(tag: str) -> dict | None:
    p = OUT / "decoded" / f"{tag}_manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def _per_file_decode(tag: str) -> pd.DataFrame:
    m = _decode_manifest(tag)
    if m is None and tag == "adpupa48":   # S3q reuses the adpupa parquet decoded in the 2026-12-13 audit
        p = OUT.parent / "obs_time_pilot/radiosonde/decoded/adpupa48_manifest.json"
        m = json.loads(p.read_text()) if p.exists() else None
        if m is not None:
            m["parquet_paths"] = [p.parent / f"adpupa48_{k}.parquet" for k in ("reports", "parts", "levels")]
    if m is None:
        return pd.DataFrame(columns=["file", "bytes", "decode_seconds", "subsets", "levels", "parquet_bytes"])
    rows = []
    pqs = m.get("parquet_paths") or [OUT / "decoded" / f"{tag}_reports.parquet", OUT / "decoded" / f"{tag}_levels.parquet"]
    total_pq = sum(pq.stat().st_size for pq in pqs if Path(pq).exists())
    n_files = len(m["files"])
    for f in m["files"]:
        sec = f.get("decode_seconds", f.get("decode_seconds_wall"))   # parallel SATWND decoder reports wall + cpu-sum
        rows.append({"file": f["file"], "bytes": f["bytes"], "decode_seconds": sec, "decode_seconds_cpu": f.get("decode_seconds_cpu_sum", sec), "subsets": f.get("subsets", f.get("reports", 0)),
                     "levels": f.get("levels", 0), "parquet_bytes": total_pq / n_files})
    return pd.DataFrame(rows)


def extrapolate_effective(per_cycle: pd.DataFrame, col: str) -> tuple[float, float, float]:
    """Phase-weighted median / mean / P95 over the sampled cycles, extrapolated to 7,304 cycles (1,826 per phase)."""
    vals = per_cycle.loc[per_cycle[col].notna(), ["hour", col]]
    if vals.empty:
        return 0.0, 0.0, 0.0
    med = vals.groupby("hour")[col].median(); mean = vals.groupby("hour")[col].mean(); p95 = vals.groupby("hour")[col].quantile(.95)
    # phases not sampled take the mean of sampled phases
    med = med.reindex(PHASES).fillna(med.mean()); mean = mean.reindex(PHASES).fillna(mean.mean()); p95 = p95.reindex(PHASES).fillna(p95.mean())
    return float(med.sum() * CYCLES_5Y / 4), float(mean.sum() * CYCLES_5Y / 4), float(p95.sum() * CYCLES_5Y / 4)


def run(per_cycle: pd.DataFrame, throughput_mib_s: float | None = None, local_free_gib: float | None = None) -> pd.DataFrame:
    inv = _inv(); led = budget_ledger()
    if throughput_mib_s is None:
        rates = [f["bytes"] / MIB / f["seconds"] for f in led["files"] if f["seconds"] > 0]
        throughput_mib_s = float(np.median(rates)) if rates else None
    if local_free_gib is None:
        import shutil
        local_free_gib = shutil.disk_usage(OUT).free / GIB
    rows = []
    decode_tags = {"S3q_adpupa": "adpupa48", "S4_aircar": "aircar_d15", "S4_aircft": "aircft_d15", "S4_acftprof": "acftprof_d15", "S5_ascatw": "ascatw_d15", "S5_ascatt": "ascatt_d15",
                   "S6_satwnd": "satwnd_d15", "S6_merged": None, "prepbufr": "prepbufr_d15t00"}
    eff_col = {"S4_aircar": "n_effective", "S4_aircft": "n_effective", "S5_ascatw": "n_effective_retrospective", "S6_satwnd": "n_effective", "S3q_adpupa": "n_strict"}
    for stream, sd in inv["streams"].items():
        tot_bytes = sum(y["bytes"] for y in sd["years"].values()); n_cycles = sum(y["cycles_present"] for y in sd["years"].values()); n_missing = sum(y["n_missing_cycles"] for y in sd["years"].values())
        mean_bytes = tot_bytes / n_cycles if n_cycles else 0.0
        already = sum(f["bytes"] for f in led["files"] if f["stream"] == stream)
        if stream == "S3q_adpupa":   # S3q reuses the S3 adpupa files downloaded in the 2026-12-13 audit (same objects, new bytes = 0)
            already = sum(f.stat().st_size for f in (OUT.parent / "obs_time_pilot/radiosonde/raw_nnja").glob("gdas.*.adpupa.bufr_d.nr"))
        tag = decode_tags.get(stream); dec = _per_file_decode(tag) if tag else pd.DataFrame()
        dec_mib_s = float((dec.bytes / MIB).sum() / dec.decode_seconds_cpu.sum()) if len(dec) else None
        dec_pq_per_cycle = float(dec.parquet_bytes.mean()) if len(dec) else None
        dec_s_per_cycle = float((dec.bytes * (dec.decode_seconds_cpu / dec.bytes).median()).median()) if len(dec) else None
        dec_wall_per_cycle = float((dec.bytes * (dec.decode_seconds / dec.bytes).median()).median()) if len(dec) else None
        eff_med = eff_mean = eff_p95 = None
        if stream in eff_col and len(per_cycle) and (per_cycle.source == stream).any():
            eff_med, eff_mean, eff_p95 = extrapolate_effective(per_cycle.loc[per_cycle.source == stream], eff_col[stream])
        raw_gib = tot_bytes / GIB
        rows.append({
            "stream": stream, "candidate": sd["candidate"], "years_covered": ",".join(y for y, d in sd["years"].items() if d["cycles_present"] > 0),
            "cycles_present": n_cycles, "cycles_expected": CYCLES_5Y, "cycles_missing_source": n_missing,
            "raw_5y_GiB_listed": round(raw_gib, 2), "raw_if_all_7304_cycles_GiB": round(mean_bytes * CYCLES_5Y / GIB, 2),
            "raw_already_downloaded_MiB": round(already / MIB, 1),
            "raw_new_download_GiB": 0.0 if stream == "S3q_adpupa" else round(raw_gib - already / GIB, 2),   # S3q shares S3's adpupa files: additional download = 0 when S3 is acquired
            "raw_if_S3_not_acquired_GiB": round(raw_gib, 2) if stream == "S3q_adpupa" else None,
            "sample_decoded_cycles": int(len(dec)), "decode_MiB_per_s": round(dec_mib_s, 3) if dec_mib_s else None,
            "decoded_parquet_MiB_per_cycle": round(dec_pq_per_cycle / MIB, 2) if dec_pq_per_cycle else None,
            "decoded_parquet_5y_GiB": round(dec_pq_per_cycle * CYCLES_5Y / GIB, 2) if dec_pq_per_cycle else None,
            "cpu_decode_hours_5y": round(dec_s_per_cycle * CYCLES_5Y / 3600, 1) if dec_s_per_cycle else None,
            "wall_decode_hours_5y_parallel": round(dec_wall_per_cycle * CYCLES_5Y / 3600, 1) if dec_wall_per_cycle is not None and (dec.decode_seconds_cpu.sum() > dec.decode_seconds.sum()) else None,
            "download_hours_at_measured_rate": round(raw_gib * 1024 / throughput_mib_s / 3600, 1) if throughput_mib_s else None,
            "effective_records_per_cycle_median": round(eff_med / CYCLES_5Y, 0) if eff_med else None, "effective_records_5y_total": round(eff_med, 0) if eff_med else None,
            "effective_records_5y_mean": round(eff_mean, 0) if eff_mean else None, "effective_records_5y_p95": round(eff_p95, 0) if eff_p95 else None,
            "compact_cache_64B_GiB": round(eff_med * 64 / GIB, 2) if eff_med else None, "compact_cache_76B_GiB": round(eff_med * 76 / GIB, 2) if eff_med else None,
            "peak_streaming_one_month_GiB": round((mean_bytes * 122 + (dec_pq_per_cycle or 0) * 122) / GIB, 2) if mean_bytes else None,
            "peak_keep_all_raw_GiB": round(raw_gib + (dec_pq_per_cycle or 0) * CYCLES_5Y / GIB, 2),
            "local_free_GiB": round(local_free_gib, 1), "measured_download_MiB_per_s": round(throughput_mib_s, 2) if throughput_mib_s else None,
        })
    df = pd.DataFrame(rows)
    df.to_csv(INV / "storage_budget.csv", index=False)
    return df
