"""D3 — resource cost: measured pilot numbers and at-scale historical rates (this host, 2026-12-11/12) vs extrapolations per batch.

Measured (this pilot): bytes per 0.25° shard, download throughput at ``workers`` CPU workers, zstd decode / regrid-in / inference /
regrid-out / write seconds per cycle (cold and warm page cache), model load, peak RSS / VRAM, GPU seconds.
Historical at scale (``outputs/data_rebuild_1p5``, same chain, same host, GPU 3, 12 download workers through the 30 MiB/s proxy):
background generation ≈ 870–999 outputs/h, input fetch ≈ 279 shards/h, ERA5 1.5° shards 13.9 GB per year.

Extrapolations: per batch (NC decade 2008–2017, 2023, 2024, 2025) → external traffic, HDD resident (keep / transient inputs),
staging peak per monthly batch, GPU·h, single-GPU wall clock, download wall, decode CPU·h, bottleneck interval.  Reused artefacts
(ERA5 2023 local, 2022-12-31 boundary shards, 2017-12-31 12/18 shards, 2022 inputs) are not charged again.  Only listings exist
for 2023–2025 observations and 2024–2025 ERA5: those rows are orders of magnitude with stated assumptions, not schedules.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .common import ROOT, RUN_DIR, ERA5_1P5_DIR, AIFS_INPUTS, read_json, atomic_json, timestamp, git_head, BUDGET

GiB = 2 ** 30
REBUILD = ROOT / "outputs/data_rebuild_1p5"


# ---------------------------------------------------------------------------------------------- measured inputs
def historical_rates() -> dict:
    """At-scale rates of the same chain on this host (data_rebuild_1p5 logs)."""
    out = {"bg_gen_outputs_per_h": {}, "fetch_shards_per_h": {}, "era5_1p5_bytes_per_year": {}}
    for y in (2018, 2019, 2020, 2021, 2022):
        p = REBUILD / f"bg_gen_{y}.log"
        if p.exists():
            rates = [float(m.group(1)) for m in re.finditer(r"\((\d+)/h\)", p.read_text(errors="replace"))]
            if rates:
                out["bg_gen_outputs_per_h"][str(y)] = {"n": len(rates), "first": rates[0], "last": rates[-1], "min": min(rates), "max": max(rates)}
        p = REBUILD / f"prepare_inputs_{y}.log"
        if p.exists():
            rates = [float(m.group(1)) for m in re.finditer(r"fetched, (\d+)/h", p.read_text(errors="replace"))]
            if rates:
                out["fetch_shards_per_h"][str(y)] = {"n": len(rates), "min": min(rates), "max": max(rates), "workers": 12, "proxy_cap_MiB_s": 30}
    for p in ERA5_1P5_DIR.glob("era5_240_*_0h.nc"):
        y = re.match(r"era5_240_(\d{4})_", p.name).group(1)
        out["era5_1p5_bytes_per_year"][y] = sum((ERA5_1P5_DIR / f"era5_240_{y}_{h}h.nc").stat().st_size for h in (0, 6, 12, 18) if (ERA5_1P5_DIR / f"era5_240_{y}_{h}h.nc").exists())
    v1 = read_json(ROOT / "outputs/dataset_v1/canonical/summary.json") if (ROOT / "outputs/dataset_v1/canonical/summary.json").exists() else {}
    out["v1_decode"] = {"objects": v1.get("objects"), "rows": v1.get("rows"), "decode_seconds_sum": v1.get("decode_seconds"), "canonical_bytes": v1.get("canonical_bytes"), "years": 5}
    if v1:
        out["v1_decode"]["cpu_hours_per_year"] = round(v1["decode_seconds"] / 3600 / 5, 1); out["v1_decode"]["canonical_GiB_per_year"] = round(v1["canonical_bytes"] / GiB / 5, 2); out["v1_decode"]["raw_GiB_per_year"] = round(v1.get("raw_bytes", 0) / GiB / 5, 2)
    out["source"] = str(REBUILD)
    return out


def measured(pilot_root: Path) -> dict:
    led = pilot_root / "pilot_ledger.jsonl"
    entries = [json.loads(l) for l in led.read_text().splitlines()] if led.exists() else []
    dl = [e for e in entries if e.get("stage") == "download" and e.get("status") == "ok"]
    ch = [e for e in entries if e.get("stage") == "chain" and e.get("status") == "ok"]
    shard_sizes = [p.stat().st_size for p in AIFS_INPUTS.glob("[0-9][0-9][0-9][0-9]/*.npy.zst")]
    out = {"download": dl, "chain": ch,
           "shard_bytes": {"n_local": len(shard_sizes), "mean": sum(shard_sizes) / len(shard_sizes) if shard_sizes else None, "min": min(shard_sizes) if shard_sizes else None, "max": max(shard_sizes) if shard_sizes else None},
           "stage_profile": read_json(pilot_root / "stage_profile.json") if (pilot_root / "stage_profile.json").exists() else None}
    if dl:
        out["download_MiB_per_s_at_workers"] = {str(e["workers"]): round(sum(e["bytes_new"] for e in dl if e.get("workers") == e["workers"]) / 2 ** 20 / max(sum(e["wall_s"] for e in dl if e.get("workers") == e["workers"]), 1e-9), 2) for e in dl}
        out["download_bytes_per_shard_measured"] = round(sum(e["bytes_new"] for e in dl) / max(sum(len(e["shards_new"]) for e in dl), 1), 0)
    if ch:
        out["seconds_per_output_measured"] = round(sum(e["wall_s"] for e in ch) / sum(e["n_outputs"] for e in ch), 2)
        out["outputs_per_h_measured"] = round(3600 * sum(e["n_outputs"] for e in ch) / sum(e["wall_s"] for e in ch), 0)
        out["peak_rss_GiB"] = max(e["peak_rss_GiB"] or 0 for e in ch); out["peak_vram_MiB"] = max(e["peak_vram_MiB"] for e in ch)
        out["model_overhead_s_first_run"] = ch[0]["wall_s"] - ch[0]["n_outputs"] * out["seconds_per_output_measured"] if len(ch) > 1 else None
    sp = out["stage_profile"]
    if sp:
        out["stage_seconds"] = {k: {kk: sp[k][kk] for kk in ("zstd_load_t-6h_s", "zstd_load_t_s", "regrid_in_s", "inference_s", "regrid_out_box_s", "write_s", "total_s")} for k in ("pass1_cold", "pass2_warm")}
        out["model_load_s"] = sp["model_load_s"]; out["write_bytes_per_output"] = sp["pass1_cold"]["write_bytes"]
    return out


# ---------------------------------------------------------------------------------------------- batches
def batch_specs(summary: dict) -> dict:
    """Cycle / shard counts per batch from the availability summary (registered evidence), NNJA bytes from the listings."""
    roles = summary["role_counts"]; rem = summary["remote"]
    nnja = rem.get("nnja", {})
    metar = rem.get("wb2_metar", {})

    def objs(s, y):
        return nnja.get(f"{s}/{y}", {}).get("bytes")
    return {
        "nc_decade_2008_2017": {"label": "NC ten years 2008–2017 (nc_train)", "years": list(range(2008, 2018)), "cycles": roles["nc_train"]["cycles"],
                                "new_shards": roles["nc_train"]["cycles"] + 2, "reused_shards": 0, "backgrounds": roles["nc_train"]["cycles"], "era5_years": 10, "era5_mode": "WB2 conservative zarr (…1959-2022) download", "obs": "none (no observations)"},
        "primary_test_2023": {"label": "Primary test 2023", "years": [2023], "cycles": roles["primary_test"]["cycles"], "new_shards": roles["primary_test"]["cycles"] + 2 - 2, "reused_shards": 2,
                              "backgrounds": roles["primary_test"]["cycles"], "era5_years": 0, "era5_mode": "local era5_240_2023 reused (ARCO regrid, validated 2026-12-12)", "obs": "aircar + sfcshp + METAR (WB2 layout covers 2023)",
                              "nnja_bytes": (objs("aircar", 2023) or 0) + (objs("sfcshp", 2023) or 0), "aircar_cycles_listed": roles["primary_test"]["aircar"].get("listed", 0), "metar_hours_listed": metar.get("head_2023", {}).get("200", 0)},
        "secondary_test_2024": {"label": "Secondary test 2024", "years": [2024], "cycles": roles["secondary_test"]["cycles"], "new_shards": roles["secondary_test"]["cycles"] + 2, "reused_shards": 0,
                                "backgrounds": roles["secondary_test"]["cycles"], "era5_years": 1, "era5_mode": "ARCO 0.25° present; WB2 conservative ends 2023-01-10 → first-order conservative regrid as for 2023 (validate) OR derive from the local 0.25° shards (0 extra traffic, needs equivalence check)",
                                "obs": "aircar + sfcshp listed; METAR UNKNOWN (WB2 layout ends 2024-01-01T00; no alternative assessed)", "nnja_bytes": (objs("aircar", 2024) or 0) + (objs("sfcshp", 2024) or 0),
                                "aircar_cycles_listed": roles["secondary_test"]["aircar"].get("listed", 0), "metar_hours_listed": metar.get("head_2024_2025", {}).get("200", 0)},
        "extended_test_2025": {"label": "Extended test 2025", "years": [2025], "cycles": roles["extended_test"]["cycles"], "new_shards": roles["extended_test"]["cycles"] + 2 - 2, "reused_shards": 2,
                               "backgrounds": roles["extended_test"]["cycles"], "era5_years": 1, "era5_mode": "as 2024", "obs": "aircar + sfcshp listed; METAR UNKNOWN (as 2024); 2024-12-31 12/18 shards assumed already fetched by the 2024 batch", "nnja_bytes": (objs("aircar", 2025) or 0) + (objs("sfcshp", 2025) or 0),
                               "aircar_cycles_listed": roles["extended_test"]["aircar"].get("listed", 0), "metar_hours_listed": metar.get("head_2024_2025", {}).get("200", 0)},
    }


def estimate(spec: dict, m: dict, hist: dict) -> dict:
    shard = (m.get("download_bytes_per_shard_measured") or m["shard_bytes"]["mean"] or 207 * 2 ** 20)
    s_out = m.get("seconds_per_output_measured") or 3600 / 900
    bg_rates = [v["last"] for v in hist["bg_gen_outputs_per_h"].values()] or [900]
    fetch_12 = max(v["max"] for v in hist["fetch_shards_per_h"].values()) if hist["fetch_shards_per_h"] else 279
    era5_year = sum(hist["era5_1p5_bytes_per_year"].values()) / max(len(hist["era5_1p5_bytes_per_year"]), 1)
    write_out = m.get("write_bytes_per_output") or 8.23 * 2 ** 20
    dl2 = (m.get("download_MiB_per_s_at_workers") or {}).get("2")
    new_bytes = spec["new_shards"] * shard
    era5_bytes = spec["era5_years"] * era5_year
    nnja = spec.get("nnja_bytes", 0); metar_h = spec.get("metar_hours_listed", 0); metar_bytes = metar_h * 0.282 * 2 ** 20 if metar_h else 0
    traffic = new_bytes + era5_bytes + nnja + metar_bytes
    gpu_h = spec["backgrounds"] * s_out / 3600
    months = max(len(spec["years"]) * 12, 1)
    monthly_shards = spec["new_shards"] / months; monthly_out = spec["backgrounds"] / months
    staging_peak = monthly_shards * shard + monthly_out * write_out + (era5_bytes / months if era5_bytes else 0)
    resident_keep = new_bytes + spec["backgrounds"] * write_out + era5_bytes + nnja * 1.2 + metar_bytes * 1.25   # canonical/views ≈ 1.2× raw NNJA, METAR views +25 %
    resident_transient = spec["backgrounds"] * write_out + era5_bytes + nnja * 1.2 + metar_bytes * 1.25
    dl_wall_h_2 = new_bytes / 2 ** 20 / dl2 / 3600 if dl2 else None
    dl_wall_h_12 = spec["new_shards"] / fetch_12
    v1_raw_per_year = (hist.get("v1_decode", {}).get("raw_bytes") or 125e9) / 5
    decode_cpu_h = hist["v1_decode"]["cpu_hours_per_year"] * (nnja / v1_raw_per_year) if nnja and hist.get("v1_decode") else 0     # V1: 872,383 s decode / 5 yr ≈ 48.5 CPU·h per year, scaled by raw bytes
    walls = {"download_2_workers": dl_wall_h_2, "download_12_workers_proxy30": dl_wall_h_12, "gpu_bg_gen_measured_small_batch": gpu_h, "gpu_bg_gen_historical_rate": spec["backgrounds"] / min(bg_rates), "nnja_decode_cpu_serial": decode_cpu_h, "nnja_decode_wall_8_workers": (decode_cpu_h / 8) if decode_cpu_h else 0}
    walls = {k: (round(v, 1) if v is not None else None) for k, v in walls.items()}
    known = {k: v for k, v in walls.items() if v is not None}
    bottleneck = max(known, key=known.get) if known else None
    return {"label": spec["label"], "cycles": spec["cycles"], "new_shards": spec["new_shards"], "reused_shards_not_charged": spec["reused_shards"], "backgrounds": spec["backgrounds"],
            "measured_inputs": {"shard_bytes_mean": shard, "seconds_per_output": s_out, "download_MiB_per_s_2_workers": dl2, "historical_bg_outputs_per_h": bg_rates, "historical_fetch_shards_per_h_12w": fetch_12,
                                "era5_1p5_bytes_per_year": era5_year, "v1_decode_cpu_h_per_year": hist.get("v1_decode", {}).get("cpu_hours_per_year")},
            "extrapolated": {"external_traffic_GiB": round(traffic / GiB, 1), "of_which": {"aifs_inputs_GiB": round(new_bytes / GiB, 1), "era5_1p5_GiB": round(era5_bytes / GiB, 1), "nnja_GiB": round(nnja / GiB, 1), "metar_GiB": round(metar_bytes / GiB, 1)},
                             "shard_bytes_measured_GiB": round(shard / GiB, 4), "seconds_per_output_measured": s_out, "uplink_MiB_per_s_measured_2w": dl2,
                             "hdd_resident_keep_inputs_TiB": round(resident_keep / 2 ** 40, 2), "hdd_resident_transient_inputs_TiB": round(resident_transient / 2 ** 40, 2), "staging_peak_per_month_GiB": round(staging_peak / GiB, 1),
                             "gpu_hours_bg_gen_measured_small_batch": round(gpu_h, 2), "gpu_hours_bg_gen_at_hist_rate": round(spec["backgrounds"] / min(bg_rates), 2), "download_wall_h": walls, "nnja_decode_cpu_h": round(decode_cpu_h, 1),
                             "bottleneck": bottleneck, "era5_mode": spec["era5_mode"], "obs_status": spec["obs"], "aircar_cycles_listed": spec.get("aircar_cycles_listed"), "metar_hours_listed": metar_h},
            "confidence": "measured-chain extrapolation (shard size, s/output, fetch rate measured on this host); 2024–2025 ERA5/METAR rows are order-of-magnitude with stated assumptions"}


def build(pilot_root: Path, availability_summary: dict, out_dir: Path) -> dict:
    m = measured(pilot_root); hist = historical_rates(); specs = batch_specs(availability_summary)
    rows = {k: estimate(v, m, hist) for k, v in specs.items()}
    # total NC decade + test years, and the recommended next batch (plan: "下一批推荐上限")
    tot_traffic = sum(r["extrapolated"]["external_traffic_GiB"] for r in rows.values()); tot_gpu = sum(r["extrapolated"]["gpu_hours_bg_gen_measured_small_batch"] for r in rows.values())
    table = pd.DataFrame([{ "batch": k, "cycles": r["cycles"], "new_shards": r["new_shards"], "backgrounds": r["backgrounds"], **{f"tr_{k2}": v for k2, v in r["extrapolated"]["of_which"].items()},
                            "traffic_GiB": r["extrapolated"]["external_traffic_GiB"], "resident_keep_TiB": r["extrapolated"]["hdd_resident_keep_inputs_TiB"], "resident_transient_TiB": r["extrapolated"]["hdd_resident_transient_inputs_TiB"],
                            "staging_peak_month_GiB": r["extrapolated"]["staging_peak_per_month_GiB"], "gpu_h_measured": r["extrapolated"]["gpu_hours_bg_gen_measured_small_batch"], "gpu_h_hist_rate": r["extrapolated"]["gpu_hours_bg_gen_at_hist_rate"],
                            "download_h_2w": r["extrapolated"]["download_wall_h"]["download_2_workers"], "download_h_12w": r["extrapolated"]["download_wall_h"]["download_12_workers_proxy30"], "decode_cpu_h": r["extrapolated"]["nnja_decode_cpu_h"], "decode_wall_h_8w": r["extrapolated"]["download_wall_h"]["nnja_decode_wall_8_workers"],
                            "bottleneck": r["extrapolated"]["bottleneck"]} for k, r in rows.items()])
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "cost_by_batch.csv", index=False)
    stage = m.get("stage_seconds")
    doc = {"generated": timestamp(), "git_head": git_head(), "measured": m, "historical_at_scale_this_host": hist, "extrapolated": rows,
           "totals": {"external_traffic_GiB": round(tot_traffic, 1), "gpu_hours_measured_small_batch": round(tot_gpu, 2), "gpu_hours_at_hist_rate": round(sum(r["extrapolated"]["gpu_hours_bg_gen_at_hist_rate"] for r in rows.values()), 2), "hdd_resident_transient_TiB": round(sum(r["extrapolated"]["hdd_resident_transient_inputs_TiB"] for r in rows.values()), 2),
                      "hdd_resident_keep_TiB": round(sum(r["extrapolated"]["hdd_resident_keep_inputs_TiB"] for r in rows.values()), 2)},
           "stage_breakdown_seconds": stage,
           "notes": ["measured = this pilot (2 download workers, GPU pinned by UUID, HDD read); extrapolated = per-batch arithmetic from measured unit sizes plus historical at-scale rates (12 workers through the 30 MiB/s proxy)",
                     "reused artefacts are not charged: ERA5 2023 (local), 2022-12-31 12/18 shards (2022 dir) for 2023 backgrounds, 2017-12-31 12/18 shards (2018 dir) for the last 2017 backgrounds, 2018–2022 inputs",
                     "AIFS inputs dominate: ≈ 0.2 GiB per 6-hourly frame; one frame serves two consecutive backgrounds (t−6 h of one, t−12 h of the next) — counted once",
                     "uplink-bound: 2 workers today (16.2 MiB/s) ≈ the 2026-12-11 12-worker proxy-capped run (279 shards/h ≈ 16.1 MiB/s) → the ≈130 Mbit/s uplink, not the worker count, sets the download wall time",
                     "GPU wall: measured small-batch 4.6–5.0 s/output (model load amortised over 4–5 outputs) vs 869–999 outputs/h at scale on 2026-12-11 → both columns given",
                     "NNJA decode: V1 measured 872,383 s for 14,436 objects (≈48.5 CPU·h per year, serial sum); wall time depends on the worker count (8 workers shown)",
                     "2024–2025 ERA5 1.5°: WB2 conservative ends 2023-01-10; the ARCO path either re-reads ≈ 60/90 of the shard bytes remotely or derives from the local shards (0 extra traffic, equivalence to be validated) — CONDITIONAL",
                     "2024–2025 METAR: no source in the WB2 layout (HEAD 404); cost UNKNOWN until an alternative (MADIS / Iowa State) is assessed",
                     "HDD array ≈ 50 MiB/s sequential: background writes (8.2 MB × cycles) are negligible; the staging peak assumes one monthly batch kept on disk before publication",
                     "this round's pilot used ≈ 1 GPU-minute; the 1 GPU·h cap was never approached"],
           "this_round": {"pilot_budget": read_json(pilot_root / "pilot_summary.json")["budget"] if (pilot_root / "pilot_summary.json").exists() else None, "budget_caps": BUDGET}}
    atomic_json(out_dir / "cost.json", doc)
    return doc
