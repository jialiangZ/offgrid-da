"""P5 — the v1.0.1 patch manifest (``freeze/v1.0.1/dataset_v1_0_1.json``): references the unchanged v1.0 shards, itemises every change
(data values / statistics / code / physical location), carries the two reconciliations (semantic changes of the fixes vs the
zero-difference pure migration), the storage ledger (NVMe released, HDD added, items kept on NVMe and why), the acceptance checklist
and the rollback method.  The v1.0 manifest is read, never rewritten.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, STATS, CYCLES, CANON, STATIC, RAW_DIR, read_json, atomic_json, timestamp, git_head, sha256_file
from . import storage as S

FREEZE_DIR = OUT / "freeze"
V1_MANIFEST = FREEZE_DIR / "v1.0/dataset_v1.json"
V1_CHECKSUMS = FREEZE_DIR / "v1.0/checksums.sha256"
V101_DIR = FREEZE_DIR / "v1.0.1"


def _sha(p: Path) -> str | None:
    return sha256_file(p) if p.exists() else None


def shard_status() -> dict:
    """Compare every file listed in the v1.0 checksums with the current content: unchanged / changed / moved-to-_versions."""
    out = {}
    for line in V1_CHECKSUMS.read_text().splitlines():
        if not line.strip():
            continue
        sha, rel = line.split(maxsplit=1); rel = rel.strip()
        p = ROOT / rel; cur = _sha(p)
        entry = {"v1_0_sha256": sha, "current_sha256": cur, "status": "unchanged" if cur == sha else ("changed" if cur else "missing")}
        if entry["status"] != "unchanged":
            alt = OUT / "_versions/v1.0" / rel.split("outputs/dataset_v1/", 1)[-1] if "outputs/dataset_v1/" in rel else None
            if alt and alt.exists():
                entry["v1_0_copy_at"] = str(alt); entry["v1_0_copy_sha256"] = _sha(alt); entry["status"] = "changed (v1.0 copy kept)"
        out[rel] = entry
    return out


def reconciliation_semantic() -> dict:
    """Data-value changes caused by the fixes (not by the migration)."""
    rec = {}
    b = AUDIT / "buoy_v1_vs_v101.csv"
    if b.exists():
        df = pd.read_csv(b); rec["drifter_records_by_month_v1_vs_v101"] = df.to_dict("records")
        rec["drifter_summary"] = {"months": int(len(df)), "ratio_min": float(df.ratio.min()), "ratio_max": float(df.ratio.max()), "months_changed": int((df.ratio > 1.001).sum())}
    hs = {}
    for name in ("fixed_sample_hashes_v1_0_nvme.json", "fixed_sample_hashes_v101_nvme_views.json", "fixed_sample_hashes_v101_hdd.json", "fixed_sample_hashes_v101_nvme_views_metar_aircraft.json", "fixed_sample_hashes_v101_hdd_metar_aircraft.json"):
        p = AUDIT / name
        if p.exists():
            j = read_json(p); hs[name] = {"n": j["n"], "aggregate_sha256": j["aggregate_sha256"]}
    rec["fixed_sample_hashes"] = hs
    a = hs.get("fixed_sample_hashes_v101_nvme_views_metar_aircraft.json"); b = hs.get("fixed_sample_hashes_v101_hdd_metar_aircraft.json")
    rec["pure_migration_zero_diff"] = {"pass": bool(a and b and a["aggregate_sha256"] == b["aggregate_sha256"]), "scope": "256 fixed samples, same v1.0.1 code, METAR + ACARS views read from the NVMe originals vs the HDD copies (unchanged shards); the drifter views are a declared v1.0.1 rebuild whose migration copy was verified per file (SHA256) before the rebuild",
                                       "nvme": a, "hdd": b}
    # per-sample comparison v1.0 (v1.0 code, NVMe) vs v1.0.1 (HDD): which sources changed
    a_ = AUDIT / "fixed_sample_hashes_v1_0_nvme.json"; c_ = AUDIT / "fixed_sample_hashes_v101_hdd.json"
    if a_.exists() and c_.exists():
        A = {s["sample_id"]: s for s in read_json(a_)["samples"]}; C = {s["sample_id"]: s for s in read_json(c_)["samples"]}
        common = sorted(set(A) & set(C))
        rec["samples_compared"] = len(common)
        rec["samples_identical_all_sources"] = int(sum(1 for k in common if A[k]["sha256"] == C[k]["sha256"]))
        rec["note"] = "v1.0 vs v1.0.1 sample hashes differ for every sample that carries ACARS records (new flag tensors) and for drifter records after 2020-10-22 (rebuild); METAR tokens and all v1.0 numeric values are unchanged"
    st = read_json(STATS / "current.json"); v1_stats = OUT / "_versions/v1.0/stats"
    rec["statistics"] = {"v1_0_1_signature": st["signature"], "v1_0_signatures_preserved": sorted(p.name for p in v1_stats.iterdir()) if v1_stats.exists() else None}
    return rec


def storage_ledger() -> dict:
    led = {}
    for root in (S.HDD_V1_ROOT, S.HDD_COLD_ROOT):
        m = root / "_migration"
        if m.exists():
            for p in sorted(m.glob("*.json")):
                j = read_json(p)
                for key in ("sha256",):                                   # per-file maps stay in the ledger file itself (referenced by path + sha256)
                    if isinstance(j.get(key), dict):
                        j[key] = {"n_files": len(j[key]), "ledger_file": str(p), "ledger_sha256": _sha(p)}
                led[p.stem] = j
    sw = S._switch_ledger(); switches = read_json(sw)["switches"] if sw.exists() else []
    paths = pd.read_csv(AUDIT / "storage_paths.csv").to_dict("records") if (AUDIT / "storage_paths.csv").exists() else []
    reclaim = {}
    for p in AUDIT.glob("reclaim_*.json"):
        reclaim[p.stem] = read_json(p)
    free = {}
    import shutil
    for k, p in (("nvme_free_GiB", S.NVME_OUT), ("hdd_free_GiB", S.HDD_PROJECT)):
        free[k] = round(shutil.disk_usage(p).free / 2 ** 30, 1)
    return {"plan_copy_verify_publish": led, "switches": switches, "path_mapping": paths, "reclaim": reclaim, "free_now": free}


def checklist() -> dict:
    out = {}
    tp = read_json(AUDIT / "tests_summary_v101.json") if (AUDIT / "tests_summary_v101.json").exists() else {}
    out["regression_tests"] = {"pass": bool(tp.get("passed") and not tp.get("failed")), "evidence": tp}
    bs = read_json(AUDIT / "buoy_drop_summary.json") if (AUDIT / "buoy_drop_summary.json").exists() else {}
    rec = AUDIT / "buoy_v1_vs_v101.csv"
    out["buoy_root_cause_and_rebuild"] = {"pass": bool(bs.get("root_cause") and rec.exists() and CYCLES.joinpath("drifter/manifest.json").exists()), "evidence": {"summary": bs.get("root_cause", "")[:160], "breakpoint": bs.get("breakpoint"), "first_affected_cycle": bs.get("first_affected_cycle"), "v1_vs_v101_table": rec.exists()}}
    lat = read_json(AUDIT / "metar_negative_latency_summary.json") if (AUDIT / "metar_negative_latency_summary.json").exists() else {}
    out["negative_latency_audit"] = {"pass": bool(lat), "evidence": {k: lat.get(k) for k in ("negative_fraction_context", "buckets_negative_records", "cross_day_fraction")}}
    interp = read_json(AUDIT / "aircraft_interp_boundary_summary.json") if (AUDIT / "aircraft_interp_boundary_summary.json").exists() else {}
    out["interp_boundary_audit"] = {"pass": bool(interp), "evidence": {"cycles": interp.get("cycles")}}
    prov = read_json(AUDIT / "provenance_v101.json") if (AUDIT / "provenance_v101.json").exists() else {}
    out["provenance"] = {"pass": bool(prov), "evidence": {"v1_0_assessment": (prov.get("v1_0", {}).get("assessment") or "")[:120], "v1_0_1_head": prov.get("v1_0_1", {}).get("head")}}
    mig = {}
    for name in ("copy", "verify", "publish"):
        ok = all(v.get("ok", True) if name == "verify" else (not v.get("problems") if name == "copy" else bool(v.get("published"))) for k, v in storage_ledger()["plan_copy_verify_publish"].items() if k.startswith(name))
        mig[name] = ok
    sw = read_json(AUDIT / "storage_switch_verification.json") if (AUDIT / "storage_switch_verification.json").exists() else {}
    out["migration"] = {"pass": bool(mig.get("copy") and mig.get("verify") and mig.get("publish") and sw.get("ok")), "evidence": {"copy_all_ok": mig.get("copy"), "verify_all_ok": mig.get("verify"), "publish_all_ok": mig.get("publish"), "switch_verified": sw.get("ok"), "reclaim_ledgers": sorted(p.stem for p in AUDIT.glob("reclaim_*.json"))}}
    perf = read_json(AUDIT / "storage_perf/retention_decision.json") if (AUDIT / "storage_perf/retention_decision.json").exists() else {}
    out["layout_measurements"] = {"pass": bool(perf), "evidence": {k: perf.get(k) for k in ("rule", "kept_on_nvme", "all_hdd")}}
    h6 = read_json(AUDIT / "legacy_h6_check_v101.json") if (AUDIT / "legacy_h6_check_v101.json").exists() else {}
    fw = h6.get("forward") or []
    out["h6_compatibility_after_switch"] = {"pass": bool(h6.get("all_tokens_equal") and fw and all(f.get("analysis_max_abs_diff") == 0.0 for f in fw)), "evidence": {"tokens_equal": h6.get("all_tokens_equal"), "forward_max_abs_diff": [f.get("analysis_max_abs_diff") for f in fw]}}
    sem = reconciliation_semantic()
    out["pure_migration_zero_diff"] = {"pass": bool(sem.get("pure_migration_zero_diff", {}).get("pass")), "evidence": sem.get("pure_migration_zero_diff")}
    shards = shard_status()
    allowed_changed = ("canonical/sfcshp", "canonical/summary.json", "canonical/manifest.csv", "cycles/drifter", "cycles/aircraft/manifest.json", "stats/", "audit/", "freeze/", "checksums", "dataset_v1.json", "migration/", "cycles/metar/manifest.json")
    unexpected = [k for k, v in shards.items() if v["status"] != "unchanged" and not any(a in k for a in allowed_changed)]
    out["v1_0_shards_unchanged_except_declared"] = {"pass": not unexpected, "evidence": {"unexpected_changes": unexpected[:20], "n_changed_declared": sum(1 for v in shards.values() if v["status"] != "unchanged")}}
    return out


def write(version: str = "v1.0.1") -> dict:
    chk = checklist(); passed = all(v["pass"] for v in chk.values()); missing = [k for k, v in chk.items() if not v["pass"]]
    status = "FROZEN" if passed else "PARTIAL"
    V101_DIR.mkdir(parents=True, exist_ok=True)
    v1 = read_json(V1_MANIFEST)
    man = {"dataset": "offgrid-da Dataset V1", "version": version, "patch_of": "v1.0", "status": status, "generated": timestamp(), "git_head": git_head(),
           "plan": "docs/OBSERVATION_SELECTION_PLAN.md @ 882ebf1 §P0–P5", "fix_commit": "9cf4a01", "v1_0_manifest": {"path": str(V1_MANIFEST.relative_to(ROOT)), "sha256": _sha(V1_MANIFEST), "git_head": v1.get("git_head"), "status": v1.get("status")},
           "changes": {
               "data_values": ["canonical/sfcshp rebuilt with decode_surface reading 005001/006001 positions and IOB/IOW drifting-buoy classification (schema canonical/2); aircar canonical unchanged; rows before 2020-10-22 ≈ 06Z bit-identical",
                               "cycles/drifter rebuilt from the new canonical (records after 2020-10-22 ≈ 06Z increase ≈ ×4.5; monthly table in audit/buoy_v1_vs_v101.csv)", "stats refitted (drifter keys changed; new signature; v1.0 stats preserved under _versions/v1.0/stats)",
                               "derived records: new explicit flags interp_code / below_orography / p_gt_1000 for ACARS (no numeric value changed)", "METAR views, aircraft views, static fields, raw ledger/inventory, AIFS/ERA5: unchanged"],
               "code": {"fixes": "9cf4a01 (P1 cache isolation, P2 decoder/classification, P3 flags, storage tooling)", "acceptance_run_head": git_head(), "provenance": "audit/provenance_v101.json"},
               "physical_location": "see storage (HDD authoritative copy, NVMe links; audit/storage_paths.csv)"},
           "signatures": {"metar_view": read_json(CYCLES / "metar/manifest.json")["signature"], "aircraft_view": read_json(CYCLES / "aircraft/manifest.json")["signature"], "drifter_view": read_json(CYCLES / "drifter/manifest.json")["signature"],
                          "canonical_schema_sfcshp": "dataset_v1.canonical/2", "static_sha256": read_json(STATIC / "manifest.json")["output_sha256"], "stats": read_json(STATS / "current.json")["signature"]},
           "splits": v1.get("splits"), "checklist": chk, "missing_items": missing, "reconciliation": reconciliation_semantic(), "v1_0_shards": shard_status(), "storage": storage_ledger(),
           "limitations": (v1.get("limitations") or []) + [{"item": "v1.0 run-time code identity", "detail": "unknown (manifests record HEAD 03c1ccd while the implementation was uncommitted; implementation committed as 5084c66 after the run)"},
                                                             {"item": "drifter records 2021–2022", "detail": "v1.0 undercounted drifting-buoy reports by ≈ ×4.5 from 2020-10-22 (decoder position/classification); corrected in v1.0.1 — C0/C0+ caches and v1.0 drifter views carry the undercount and are kept only as frozen history"}],
           "sealed_2023": v1.get("sealed_2023"), "rollback": {"storage": "scripts/dataset_v1_storage.py rollback <stamp> [--items …] restores the NVMe copies kept under outputs/_rollback_<stamp>/ until reclaim; after reclaim, copy back from the verified HDD copy (copy/verify/publish ledgers)",
                                                              "data": "v1.0 shards under outputs/dataset_v1/_versions/v1.0/ (canonical/sfcshp, cycles/drifter, stats); the v1.0 manifest and checksums are untouched"}}
    atomic_json(V101_DIR / "dataset_v1_0_1.json", man)
    atomic_json(OUT / "dataset_v1_0_1.json", man)
    return {"version": version, "status": status, "missing": missing, "manifest": str(V101_DIR / "dataset_v1_0_1.json")}


if __name__ == "__main__":
    import sys
    r = write(); print(json.dumps(r, indent=1))
