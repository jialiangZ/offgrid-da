"""D8 — freeze: the read-only version manifest ``dataset_v1.json``, the split manifest, the schema document, checksums, the
resource ledger and the recovery notes.  A new version is written to ``outputs/dataset_v1/`` only when ``--version`` differs from
the frozen one; historical snapshots are never overwritten (``freeze/<version>/`` keeps every published manifest).

Status: FROZEN when every required item passes; PARTIAL when a required item is missing (listed); the confirmed archive gaps of
the aircar stream are explicit limitations, not blockers (the affected cycles carry ``archive_missing`` / ``partial_archive`` and
an explicit empty block).  2023 readiness is reported in its own column and never mixed into the development acceptance.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, STATIC, STATS, CYCLES, CANON, RAW_DIR, LOGS, read_json, atomic_json, timestamp, git_head, sha256_file
from .raw import INVENTORY, LEDGER

FREEZE_DIR = OUT / "freeze"
VERSION = "v1.0"
REQUIRED = ["raw_ledger_complete", "canonical_complete", "cycle_views_complete", "metar_view_complete", "static_complete", "stats_complete", "availability_complete", "validation_no_leakage", "legacy_h6_reproduction", "tests_passed"]


def checklist() -> dict:
    out = {}
    led = read_json(RAW_DIR / "ledger_summary.json") if (RAW_DIR / "ledger_summary.json").exists() else {}
    out["raw_ledger_complete"] = {"pass": bool(led.get("status") == "complete"), "evidence": {"objects": led.get("complete_objects"), "bytes": led.get("complete_bytes"), "plan_objects": led.get("plan_objects"), "failures": len(led.get("failures", []))}}
    cs = read_json(CANON / "summary.json") if (CANON / "summary.json").exists() else {}
    inv = read_json(INVENTORY)
    out["canonical_complete"] = {"pass": bool(cs.get("objects") == inv["totals"]["canonical_objects"] + 2 and not cs.get("errors")), "evidence": {"objects": cs.get("objects"), "expected": inv["totals"]["canonical_objects"] + 2, "rows": cs.get("rows"), "errors": cs.get("errors")}}
    vm = {}
    for s in ("aircraft", "drifter"):
        p = CYCLES / s / "manifest.json"
        vm[s] = read_json(p) if p.exists() else {}
    out["cycle_views_complete"] = {"pass": all(vm[s].get("cycles") == 7304 for s in vm), "evidence": {s: {"cycles": vm[s].get("cycles"), "status": vm[s].get("status_counts"), "signature": vm[s].get("signature")} for s in vm}}
    mm = read_json(CYCLES / "metar/manifest.json") if (CYCLES / "metar/manifest.json").exists() else {}
    out["metar_view_complete"] = {"pass": bool(mm.get("cycles_ok") == 7304 and not mm.get("bad_files")), "evidence": {"cycles_ok": mm.get("cycles_ok"), "bad_files": mm.get("bad_files"), "signature": mm.get("signature")}}
    sm = read_json(STATIC / "manifest.json") if (STATIC / "manifest.json").exists() else {}
    out["static_complete"] = {"pass": bool(sm.get("output_sha256") and len(sm.get("channels", [])) == 8), "evidence": {"sha256": sm.get("output_sha256"), "channels": sm.get("channels"), "area": sm.get("area_fractions_cos_lat_weighted")}}
    st = read_json(STATS / "current.json") if (STATS / "current.json").exists() else {}
    ss = read_json(STATS / st["signature"] / "state_stats.json") if st else {}
    os_ = read_json(STATS / st["signature"] / "obs_stats.json") if st else {}
    out["stats_complete"] = {"pass": bool(ss.get("train_cycles") == 4384 and os_.get("keys")), "evidence": {"signature": st.get("signature"), "train_cycles": ss.get("train_cycles"), "n_keys": len(os_.get("keys", {})), "legacy_max_rel_std_diff": ss.get("legacy", {}).get("max_rel_std_diff")}}
    av = read_json(AUDIT / "availability_summary.json") if (AUDIT / "availability_summary.json").exists() else {}
    ok = av.get("summary", {}).get("train", {}).get("pair_ok") == 4384 and av.get("summary", {}).get("val", {}).get("pair_ok") == 1460 and av.get("summary", {}).get("test", {}).get("pair_ok") == 1460
    out["availability_complete"] = {"pass": bool(ok), "evidence": {k: {kk: vv for kk, vv in v.items() if kk in ("cycles", "pair_ok", "metar_ok")} for k, v in av.get("summary", {}).items() if isinstance(v, dict)}}
    vs = read_json(AUDIT / "validation_summary.json") if (AUDIT / "validation_summary.json").exists() else {}
    flags = vs.get("flag_counts", {})
    leak = {k: v for k, v in flags.items() if "leak" in k or "after_cutoff" in k or "out_of_window" in k or "nan" in k or "duplicates" in k or "reject" in k or "pressure_out" in k}
    out["validation_no_leakage"] = {"pass": bool(vs and not leak and vs.get("cycles") == 7304), "evidence": {"cycles": vs.get("cycles"), "flags": flags, "blocking_flags": leak}}
    lg = read_json(AUDIT / "legacy_h6_check.json") if (AUDIT / "legacy_h6_check.json").exists() else {}
    fw = lg.get("forward") or []
    out["legacy_h6_reproduction"] = {"pass": bool(lg.get("all_tokens_equal") and fw and all(f.get("analysis_max_abs_diff") == 0.0 for f in fw)), "evidence": {"all_tokens_equal": lg.get("all_tokens_equal"), "token_checks": [(r["valid"], r.get("all_equal")) for r in lg.get("h6_token_checks", [])], "forward": fw}}
    tp = read_json(AUDIT / "tests_summary.json") if (AUDIT / "tests_summary.json").exists() else {}
    out["tests_passed"] = {"pass": bool(tp.get("passed") and not tp.get("failed")), "evidence": tp}
    return out


def resource_ledger() -> dict:
    led = read_json(RAW_DIR / "ledger_summary.json") if (RAW_DIR / "ledger_summary.json").exists() else {}
    cs = read_json(CANON / "summary.json") if (CANON / "summary.json").exists() else {}
    out = {"download": {"objects": led.get("complete_objects"), "bytes": led.get("complete_bytes"), "GiB": round((led.get("complete_bytes") or 0) / 2 ** 30, 2), "network_bytes": led.get("network_bytes_this_run"), "reused_objects": led.get("reused_this_run"),
                        "elapsed_seconds_all_runs": None, "rate_MiB_s_observed": "≈27 (16 workers)", "retries": "see raw/ledger.jsonl (attempts per object)", "location": str(Path("/home/user/hdd/jialiang/offgrid-da/data/nnja"))},
           "decode": {"objects": cs.get("objects"), "rows": cs.get("rows"), "cpu_hours_pybufrkit": round((cs.get("decode_seconds") or 0) / 3600, 1), "canonical_GiB": round((cs.get("canonical_bytes") or 0) / 2 ** 30, 2), "workers": "24 → 48 → 80 (venv-bufr)", "wall": "≈4 h following the download"},
           "static": {"download_bytes": sum(v.get("chunk_bytes", 0) for v in read_json(STATIC / "manifest.json")["inputs"].values()), "lsm_reused_from_c0plus": True}}
    for name, p in (("metar_view", CYCLES / "metar"), ("aircraft_view", CYCLES / "aircraft"), ("drifter_view", CYCLES / "drifter"), ("canonical", CANON)):
        files = [q for q in p.rglob("*") if q.is_file()] if p.exists() else []
        out[name] = {"files": len(files), "GiB": round(sum(q.stat().st_size for q in files) / 2 ** 30, 2)}
    raw_files = [q for q in Path("/home/user/hdd/jialiang/offgrid-da/data/nnja").rglob("*.nr") if q.is_file()]
    out["raw_nnja"] = {"files": len(raw_files), "GiB": round(sum(q.stat().st_size for q in raw_files) / 2 ** 30, 2), "filesystem": "HDD /dev/sda (23 TiB free at start)"}
    out["disk"] = {"nvme_free_GiB_at_start": 2700, "note": "see docs report for measured free space before / after"}
    return out


def split_manifest() -> dict:
    av = pd.read_csv(AUDIT / "availability.csv")
    out = {}
    for split in ("train", "val", "test", "test_00z"):
        sel = av.split == ("test" if split == "test_00z" else split)
        if split == "test_00z":
            sel &= av.dev_reeval_00z.astype(bool)
        g = av.loc[sel & av.pair_ok.astype(bool)]
        out[split] = {"years": sorted(g.year.unique().tolist()), "cycles": int(len(g)), "sample_ids_sha256": hashlib.sha256("\n".join(f"v1:{v[:4]}{v[5:7]}{v[8:10]}T{v[11:13]}" for v in g.valid).encode()).hexdigest(),
                      "first": g.valid.iloc[0], "last": g.valid.iloc[-1], "aircraft_archive_missing": int((g.aircraft_archive_status == "archive_missing").sum()), "aircraft_partial": int((g.aircraft_archive_status == "partial_archive").sum())}
    out["note"] = "test_00z is the 365-cycle 00Z development re-evaluation subset of test (not counted twice); 2023 is sealed (no split)"
    return out


def sealed_2023() -> dict:
    inv = read_json(INVENTORY); av = pd.read_csv(AUDIT / "availability.csv"); g = av.loc[av.split == "sealed"]
    return {"status": "sealed — integrity / availability only; nothing decoded, read numerically, fitted or evaluated", "era5_cycles_present": int(g.era5_present.sum()), "backgrounds_present": int(g.background_present.sum()),
            "backgrounds_note": "AIFS inputs for 2023 were never prepared (only the trailing 2023-01-01T00 state exists); preparing them is a separate task",
            "aircar_listing": {k: inv["streams"]["aircar"]["sealed"][k] for k in ("cycles_present", "cycles_expected", "GiB", "name_patterns")}, "aircar_missing_cycles": len(inv["streams"]["aircar"]["sealed"]["missing_cycles"]),
            "sfcshp_listing": {k: inv["streams"]["sfcshp"]["sealed"][k] for k in ("cycles_present", "cycles_expected", "GiB", "name_patterns")}, "metar": "not fetched / not built (sealed)", "ready_for_use": False}


def limitations() -> list[dict]:
    av = pd.read_csv(AUDIT / "availability.csv"); out = []
    for split in ("train", "val", "test"):
        g = av.loc[(av.split == split) & (av.aircraft_archive_status != "ok")]
        out.append({"item": "aircar archive gaps (NNJA source side)", "split": split, "cycles_archive_missing": int((g.aircraft_archive_status == "archive_missing").sum()), "cycles_partial": int((g.aircraft_archive_status == "partial_archive").sum()),
                    "handling": "explicit empty block (archive_missing) or partial window (partial_archive); never counted as 'no observation'; denominator unchanged", "months_over_5pct": "see audit/archive_monthly_rates.csv"})
    mon = pd.read_csv(AUDIT / "archive_monthly_rates.csv") if (AUDIT / "archive_monthly_rates.csv").exists() else pd.DataFrame()
    if len(mon):
        over = mon.loc[mon.over_5pct]
        out.append({"item": "months with > 5 % aircar missing/partial cycles", "months": [f"{int(r.year)}-{int(r.month):02d}" for r in over.itertuples()], "rates": [round(float(r.aircar_missing_or_partial_rate), 3) for r in over.itertuples()],
                    "explanation": "NNJA upper-air family gaps (aircar / aircft / adpupa all absent): 2021-07-25→10-26 on days 25–26 of each month, 2022-03-22 00Z, 2022-04 whole month; the t−6h object recovers part of the first cycle after each gap (partial_archive)"})
    out += [{"item": "drifter wind masked", "detail": "TIWM values 8/12 undocumented; anemometer height and platform-motion correction unknown → wind not an input (kept in the canonical layer for traceability)"},
            {"item": "METAR negative receipt latencies", "detail": "≈1.8 % of WB2 records have timeReceived < timeObs (clock skew, min ≈ −56 min); visibility rule applied as-is; counted in the funnel"},
            {"item": "masked drifting-buoy identifiers (MASKSTID)", "detail": "≈16 % of drifting-buoy reports hide the platform id; V1 keys them by content (0.01° position + minute) so they are never merged into one station — this raises the drifter token count relative to C0/C0+ (itemised in audit/legacy_source_adapter_vs_c0plus.csv)"},
            {"item": "tie-break of equal receipts", "detail": "when two transmissions of the same report carry the same receipt minute, V1 keeps the one from the t−6h object first (file_idx, msg, subset order); the C0/C0+ caches depended on their parquet concatenation order"},
            {"item": "2023 readiness", "detail": "sealed; see sealed_2023 in the manifest (ERA5 complete, AIFS backgrounds not prepared, aircar listing 1100/1460, METAR not fetched)"}]
    return out


def write(version: str = VERSION, force: bool = False) -> dict:
    chk = checklist(); passed = all(v["pass"] for v in chk.values())
    missing = [k for k, v in chk.items() if not v["pass"]]
    status = "FROZEN" if passed else "PARTIAL"
    FREEZE_DIR.mkdir(parents=True, exist_ok=True)
    target = FREEZE_DIR / version
    if (target / "dataset_v1.json").exists() and not force:
        raise FileExistsError(f"{version} already frozen; choose a new version (snapshots are never overwritten)")
    target.mkdir(exist_ok=True)
    man = {"dataset": "offgrid-da Dataset V1", "version": version, "status": status, "generated": timestamp(), "git_head": git_head(), "plan": "docs/OBSERVATION_SELECTION_PLAN.md @ 03c1ccd §D0–D8",
           "sources": {"metar": "WB2/MADIS METAR hourly partitions → T2M, Td, U10, V10, MSLP; H6 hourly sequence; 20 % held-out stations (seed 42), 7 alias groups excluded from input", "aircraft": "NNJA aircar (ACARS): T, u, v, position, obs time, IALT → pressure (ISA), PRLC direct when present", "drifter": "NNJA sfcshp drifting buoys only: air temperature (TMDB), MSLP (PMSL); wind masked by decision"},
           "conventions": {"window": "t−6h < obs_time ≤ t (open lower bound; V1)", "receipt": "received ≤ t + 30 min, verifiable receipt required for strict input", "dedup": "stable key, earliest receipt (first transmission wins); masked platforms keyed by content", "units": "K, m/s, Pa, m, degrees, UTC; lon [0, 360)", "grid": "1.5°: lat 90 → −90 (121), lon 0 → 358.5 (240); state 82 channels = 4 surface + 6 variables × 13 levels (CHANNELS order)", "background": "AIFS-single-1.1 +6 h (init t−6 h), N320 → 0.25° → 7×7 box mean → 1.5°", "reference": "ERA5 1.5° (era5_240)"},
           "schemas": {"canonical": "dataset_v1.canonical/1 (parquet per NNJA object)", "metar_cycle": "dataset_v1.metar_cycle/1 (npz per cycle)", "cycle_view": "dataset_v1.cycle_view/1 (npz per cycle)", "static": "dataset_v1.static/1", "state_stats": "dataset_v1.state_stats/1", "obs_stats": "dataset_v1.obs_stats/1", "loss_weights": "dataset_v1.loss_weights/1", "availability": "audit/availability.csv (one row per cycle 2018–2023)", "document": "docs/DATASET_V1.md"},
           "signatures": {"metar_view": read_json(CYCLES / "metar/manifest.json").get("signature"), "aircraft_view": read_json(CYCLES / "aircraft/manifest.json").get("signature"), "drifter_view": read_json(CYCLES / "drifter/manifest.json").get("signature"),
                          "static_sha256": read_json(STATIC / "manifest.json").get("output_sha256"), "stats": read_json(STATS / "current.json").get("signature"), "legacy_normalization_sha256": sha256_file(ROOT / "outputs/single_da_12_aifs_background/normalization.json"),
                          "h6_cache": "befdbf8672f8fc87c071010a37ec5487253540744bd85b7ca530a8140cb612f8", "h6_seed42_best_sha256": sha256_file(ROOT / "outputs/obs_time_pilot/runs/h6/seed42/best.pt")},
           "splits": split_manifest(), "checklist": chk, "missing_required_items": missing, "limitations": limitations(), "sealed_2023": sealed_2023(), "resources": resource_ledger(),
           "shards": {"raw_ledger": {"path": str(LEDGER.relative_to(ROOT)), "sha256": sha256_file(LEDGER), "entries": sum(1 for _ in LEDGER.open())}, "inventory_sha256": sha256_file(INVENTORY), "canonical_manifest_sha256": sha256_file(CANON / "manifest.csv") if (CANON / "manifest.csv").exists() else None,
                      "metar_manifest_sha256": sha256_file(CYCLES / "metar/manifest.json"), "aircraft_manifest_sha256": sha256_file(CYCLES / "aircraft/manifest.json"), "drifter_manifest_sha256": sha256_file(CYCLES / "drifter/manifest.json"), "availability_sha256": sha256_file(AUDIT / "availability.csv")},
           "commands": {"inventory": ".venv/bin/python scripts/dataset_v1_raw.py inventory", "download": "tmux new-session -d -s dsv1_download 'cd <repo> && .venv/bin/python scripts/dataset_v1_raw.py download --workers 16 2>&1 | tee outputs/dataset_v1/logs/download.log'", "verify": ".venv/bin/python scripts/dataset_v1_raw.py verify",
                        "decode": "tmux new-session -d -s dsv1_decode 'cd <repo> && PYTHONPATH=src /home/user/ssd/jialiang/offgrid-da/venv-bufr/bin/python -m offgrid_da.dataset_v1.decode --follow --workers 80 2>&1 | tee outputs/dataset_v1/logs/decode.log'",
                        "metar_view": "tmux new-session -d -s dsv1_metar 'cd <repo> && .venv/bin/python -m offgrid_da.dataset_v1.metar_view 24'", "static": ".venv/bin/python -m offgrid_da.dataset_v1.static", "views": ".venv/bin/python -m offgrid_da.dataset_v1.views 24",
                        "availability": ".venv/bin/python -m offgrid_da.dataset_v1.availability", "stats": "tmux new-session -d -s dsv1_stats 'cd <repo> && .venv/bin/python -m offgrid_da.dataset_v1.stats 24'", "audit": "tmux new-session -d -s dsv1_audit 'cd <repo> && .venv/bin/python -m offgrid_da.dataset_v1.audit 24'",
                        "legacy_checks": ".venv/bin/python scripts/dataset_v1_checks.py legacy", "tests": ".venv/bin/python -m pytest tests -m 'not slow and not requires_gcs' -q", "freeze": ".venv/bin/python -m offgrid_da.dataset_v1.freeze"},
           "recovery": {"download": "resumable: re-run the download command; verified objects (ledger entry + size) are skipped; interrupted .part files are re-downloaded", "decode": "resumable: --follow skips objects whose canonical parquet matches the recorded sha", "views_metar_stats_audit": "idempotent: existing outputs with the current signature are reused (force rebuild with a code change → new signature)",
                        "after_reboot": "tmux sessions are not preserved; restart each step in order (download → decode → views → metar → stats → audit → freeze); every step records its own manifest"},
           "not_committed": "raw NNJA objects (HDD), canonical parquet, cycle views, ERA5 / AIFS data, checkpoints, caches — all under outputs/ or the HDD data directory (git-ignored); committed: code, tests, configs, manifests, summary tables, report"}
    atomic_json(target / "dataset_v1.json", man)
    atomic_json(OUT / "dataset_v1.json", man)                   # pointer to the latest frozen version
    # split manifest + checksums of the small published products
    atomic_json(target / "split_manifest.json", {"version": version, **man["splits"], "availability_sha256": man["shards"]["availability_sha256"]})
    lines = []
    for p in [AUDIT / "availability.csv", AUDIT / "assets.csv", AUDIT / "validation_summary.json", AUDIT / "validation_cycles.csv", CANON / "manifest.csv", CANON / "summary.json", CYCLES / "metar/manifest.json", CYCLES / "aircraft/manifest.json", CYCLES / "drifter/manifest.json",
              CYCLES / "metar/stations.csv", STATIC / "static_1p5.npz", STATIC / "manifest.json", RAW_DIR / "inventory.json", RAW_DIR / "ledger_summary.json"] + sorted(STATS.rglob("*.json")) + sorted(AUDIT.glob("*.csv")) + sorted(AUDIT.glob("*.json")) + sorted((AUDIT / "figures").glob("*.png")):
        if p.exists() and p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(ROOT)}")
    (target / "checksums.sha256").write_text("\n".join(sorted(set(lines))) + "\n")
    (OUT / "checksums.sha256").write_text("\n".join(sorted(set(lines))) + "\n")
    return {"version": version, "status": status, "missing": missing, "manifest": str(target / "dataset_v1.json")}


if __name__ == "__main__":
    import sys
    r = write(force="--force" in sys.argv)
    print(json.dumps(r, indent=1))
