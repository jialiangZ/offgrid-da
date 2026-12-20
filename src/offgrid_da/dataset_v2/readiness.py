"""D4 — readiness per batch (READY_FOR_PREP / CONDITIONAL / BLOCKED) and the batch execution list.

Rules (plan §D4): READY_FOR_PREP requires partition & permission tests passed, dependency & weight identity clear, listing coverage
explainable, the applicable chain pilot passed and a feasible resource budget.  Unmeasured sources or unexplained gaps → CONDITIONAL.
Permission bypass, data misalignment or an unverifiable source → BLOCKED for the affected batch.  Readiness is not a data freeze.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import RUN_DIR, read_json, atomic_json, timestamp, git_head, BUDGET, disk_free
from .split import ROLE_ORDER

VERDICT_ORDER = {"READY_FOR_PREP": 0, "CONDITIONAL": 1, "BLOCKED": 2}


def _worst(verdicts):
    return max(verdicts, key=lambda v: VERDICT_ORDER[v]) if verdicts else "CONDITIONAL"


def evaluate(audit_summary: dict, pilot_summary: dict | None, cost_doc: dict | None, tests: dict | None, env: dict | None, lineage_doc: dict | None) -> dict:
    tests_ok = bool(tests and tests.get("passed") and not tests.get("failed"))
    local = audit_summary["local"]; remote = audit_summary["remote"]; roles = audit_summary["role_counts"]; gaps = audit_summary["gaps"]
    identity = {"aifs_checkpoint_sha_matches_manifests": local["aifs_checkpoint_matches_manifests"], "static_sha_matches_manifest": local["static_sha256"] == local["static_manifest_sha256"],
                "arco_units_present": remote["arco"]["all_units_present"], "arco_validity_covers_2008_2025": remote["arco"].get("validity_covers_2008_2025", False)}
    identity_ok = all(identity.values())
    cmp = (pilot_summary or {}).get("comparisons", {})
    det = (pilot_summary or {}).get("determinism") or {}
    replay_n = cmp.get("replay_2019", {}).get("n_compared", 0)
    replay_ok = bool(cmp.get("replay_2019", {}).get("all_within_tolerance")) and replay_n >= 4        # bitwise target
    replay_explained = (not replay_ok) and replay_n >= 4 and bool(det.get("verdict", {}).get("replay_diff_within_run_to_run_noise"))
    replay_note = (f"chain replay on {replay_n} cycles is NOT bitwise (locked target): max|Δ| {det['replay_new_vs_old']['max_abs']:.3g}, rms {det['replay_new_vs_old']['rms']:.3g}; "
                   f"run-to-run noise of the same chain in one process: pairwise max {det['pairwise_bf16_default_max_abs']:.3g}, rms {det['pairwise_bf16_default_rms']:.3g} "
                   f"(ratio {det['verdict']['ratio_replay_max_over_max_pairwise']:.2f}); regrid weights unchanged; deterministic mode OOM — D5 acceptance must use a ratified noise-envelope tolerance + sha ledger") if replay_explained else None
    old_ok = all(cmp.get(n, {}).get("all_structural_ok") and cmp.get(n, {}).get("n_generated", 0) == 4 for n in ("y2008", "y2012", "y2017")) if cmp else False
    cost = (cost_doc or {}).get("extrapolated", {})
    free_tib = disk_free("/home/user/hdd")["free_GiB"] / 1024

    def budget_ok(batch):
        c = cost.get(batch, {}).get("extrapolated", {})
        return bool(c) and c["hdd_resident_keep_inputs_TiB"] < free_tib * 0.5 and c["external_traffic_GiB"] > 0

    def cov(batch_role, src):
        return roles[batch_role].get(src, {})

    out = {"generated": timestamp(), "git_head": git_head(), "tests": tests, "identity": identity, "pilot": {"replay_bitwise": replay_ok, "replay_deviation_explained_by_run_to_run_noise": replay_explained, "old_years_structural": old_ok, "determinism": det}, "batches": {}}

    # ---------------- NC decade 2008–2017
    r = "nc_train"; regs = cov(r, "aifs_input_t-6h")
    cond = []; block = []
    if not tests_ok: block.append("partition / permission tests not green")
    if not identity_ok: block.append("dependency identity not verified")
    if regs.get("listed", 0) != roles[r]["cycles"]: cond.append(f"ARCO frames registered {regs.get('listed', 0)}/{roles[r]['cycles']}")
    if not replay_ok:
        (cond.append(replay_note) if replay_explained else block.append("chain replay on 2019-01-15 not bitwise and not explained"))
    if not old_ok: cond.append("old-year pilot (2008/2012/2017) not fully structural-OK: " + json.dumps({n: {k: cmp.get(n, {}).get(k) for k in ("n_generated", "all_structural_ok")} for n in ("y2008", "y2012", "y2017")}))
    if not budget_ok("nc_decade_2008_2017"): cond.append("resource budget not shown feasible")
    wb = remote["wb2_era5"]["2008"]; era5_ok = wb["first"] <= "2008-01-01" and wb["last"] >= "2017-12-31T18:00"
    if not era5_ok: cond.append("WB2 conservative ERA5 1.5° does not cover 2008–2017")
    cond.append("ERA5 1.5° 2008–2017 not downloaded yet (WB2 …1959-2022 vintage covers them; 13.9 GB/year); 2008–2017 inputs only sampled by the pilot (3 days), not yet fetched")
    verdict = _worst(["BLOCKED" if block else "READY_FOR_PREP", "CONDITIONAL" if cond else "READY_FOR_PREP"])
    out["batches"]["nc_decade_2008_2017"] = {"overall": verdict, "components": {"tests": tests_ok, "identity": identity_ok, "coverage_listed": regs.get("listed", 0), "pilot": {"replay": replay_ok, "old_years": old_ok}, "budget": budget_ok("nc_decade_2008_2017"), "era5_source_covers": era5_ok},
                                              "blockers": block, "conditions": cond, "observations": "not required (NC role)"}

    # ---------------- 2023
    r = "primary_test"; cond = []; block = []
    if not tests_ok: block.append("partition / permission tests not green")
    if not identity_ok: block.append("dependency identity not verified")
    if not replay_ok:
        (cond.append(replay_note) if replay_explained else block.append("chain replay not bitwise and not explained"))
    air = cov(r, "aircar"); sfc = cov(r, "sfcshp"); met = cov(r, "metar"); bg = cov(r, "aifs_background"); e5 = cov(r, "era5_1p5")
    if air.get("listed", 0) != roles[r]["cycles"]:
        cond.append(f"aircar archive gaps: {roles[r]['cycles'] - air.get('listed', 0)} cycles lack a window object in the S3 listing (source gap; cause not decidable from metadata; V1 inventory agrees: 1100/1460 objects)")
    if sfc.get("listed", 0) != roles[r]["cycles"]: cond.append("sfcshp listing incomplete")
    if met.get("listed", 0) != roles[r]["cycles"]: cond.append("METAR 2023 hourly partitions not fully listed")
    else: cond.append("METAR 2023: all 8,760 hourly partitions HEAD 200, but nothing decoded — WB2/MADIS 2023 content unmeasured (report family, receipt field, product changes to be verified after unsealing)")
    if bg.get("ok", 0) + bg.get("local", 0) != roles[r]["cycles"]: cond.append(f"2023 backgrounds not generated ({bg.get('ok', 0) + bg.get('local', 0)}/{roles[r]['cycles']} present: the 2023-01-01T00 trailing state only)")
    if e5.get("reused", 0) != roles[r]["cycles"]: block.append("ERA5 1.5° 2023 local files incomplete")
    if not budget_ok("primary_test_2023"): cond.append("resource budget not shown feasible")
    verdict = _worst(["BLOCKED" if block else "READY_FOR_PREP", "CONDITIONAL" if cond else "READY_FOR_PREP"])
    out["batches"]["primary_test_2023"] = {"overall": verdict, "components": {"tests": tests_ok, "identity": identity_ok, "coverage": {"aircar_listed": air.get("listed", 0), "sfcshp_listed": sfc.get("listed", 0), "metar_listed": met.get("listed", 0), "era5_reused": e5.get("reused", 0), "backgrounds_present": bg.get("ok", 0) + bg.get("local", 0)},
                                                   "pilot": replay_ok, "budget": budget_ok("primary_test_2023")}, "blockers": block, "conditions": cond,
                                            "observations": "aircar/sfcshp/METAR listed; none downloaded/decoded (sealed) — unseal method: download → canonical decode → V1.0.1 views → availability vs listing; archive gaps stay explicit"}

    # ---------------- 2024 / 2025
    for key, r, yr in (("secondary_test_2024", "secondary_test", 2024), ("extended_test_2025", "extended_test", 2025)):
        cond = []; block = []
        if not tests_ok: block.append("partition / permission tests not green")
        if not identity_ok: block.append("dependency identity not verified")
        if not replay_ok:
            (cond.append(replay_note) if replay_explained else block.append("chain replay not bitwise and not explained"))
        air = cov(r, "aircar"); sfc = cov(r, "sfcshp"); met = cov(r, "metar"); bg = cov(r, "aifs_background"); e5 = cov(r, "era5_1p5")
        if air.get("listed", 0) != roles[r]["cycles"]: cond.append(f"aircar archive gaps: {roles[r]['cycles'] - air.get('listed', 0)} cycles lack a window object in the S3 listing")
        if sfc.get("listed", 0) != roles[r]["cycles"]: cond.append("sfcshp listing incomplete")
        if met.get("remote_missing", 0) == roles[r]["cycles"]:
            block.append(f"METAR {yr}: WB2/MADIS hourly layout ends 2024-01-01T00 (HEAD 404 on all probes); bucket listing not permitted → no verifiable source → DA evaluation on {yr} blocked until an alternative source (MADIS direct / Iowa State) is identified and assessed")
        if bg.get("ok", 0) + bg.get("local", 0) != roles[r]["cycles"]: cond.append(f"{yr} backgrounds not generated")
        if e5.get("listed_regrid_required", 0) == roles[r]["cycles"]:
            cond.append(f"ERA5 1.5° {yr}: only ARCO 0.25° listed; the 2023 first-order conservative regrid must be validated for {yr} (or equivalence of deriving from the local 0.25° shards) — unmeasured")
        if not budget_ok(key): cond.append("resource budget not shown feasible")
        verdict = _worst(["BLOCKED" if block else "READY_FOR_PREP", "CONDITIONAL" if cond else "READY_FOR_PREP"])
        out["batches"][key] = {"overall": verdict, "components": {"tests": tests_ok, "identity": identity_ok, "coverage": {"aircar_listed": air.get("listed", 0), "sfcshp_listed": sfc.get("listed", 0), "metar_listed": met.get("listed", 0), "era5_regrid_required": e5.get("listed_regrid_required", 0), "backgrounds_present": bg.get("ok", 0) + bg.get("local", 0)},
                                         "pilot": replay_ok, "budget": budget_ok(key)}, "blockers": block, "conditions": cond,
                              "background_side": "BLOCKED" if (not tests_ok or not identity_ok or (not replay_ok and not replay_explained)) else "CONDITIONAL", "observation_side": "BLOCKED" if block else "CONDITIONAL"}

    out["overall"] = {k: v["overall"] for k, v in out["batches"].items()}
    out["note"] = "readiness ≠ data freeze; sealed years were never read numerically in this round"
    return out


def batch_list(readiness: dict, cost_doc: dict | None) -> list[dict]:
    """Batch execution list for D5 (not executed here): scope, prerequisites, budget cap, steps, stop conditions."""
    c = (cost_doc or {}).get("extrapolated", {})
    caps = {"external_transfer_GiB": 16.0, "new_data_peak_GiB": 32.0, "gpu_hours": 1.0}
    rows = [
        {"batch": "nc_2008_2017_inputs_monthly", "scope": "ARCO 0.25° frames for 2008–2017 (14,614 unique shards), monthly batches; inputs transient or kept (decision)", "prereq": "research end confirms READY_FOR_PREP; disk ≥ staging peak", "steps": ["prepare_aifs_inputs.py --year Y --start/--end per month (idempotent)", "shard sha ledger", "verify finiteness + channel order on a sample per month"],
         "budget_cap_per_month": {"external_transfer_GiB": round(14614 / 120 * 0.202, 1), "staging_GiB": c.get("nc_decade_2008_2017", {}).get("extrapolated", {}).get("staging_peak_per_month_GiB")}, "stop": "any shard non-finite / sha mismatch / transfer cap hit"},
        {"batch": "nc_2008_2017_era5_monthly", "scope": "WB2 conservative 1.5° 2008–2017 (era5_240_<Y>_<h>h.nc), 13.9 GB/year", "prereq": "WB2 …1959-2022 vintage listed 1959→2021-12-31T18", "steps": ["prepare_era5 scripts (existing) with --years", "validate time axis + grid vs 2018 shards"], "budget_cap_per_year_GiB": 13.9, "stop": "grid/time mismatch vs existing shards"},
        {"batch": "nc_2008_2017_backgrounds_monthly", "scope": "+6 h AIFS backgrounds 14,612; run_aifs_background.py unmodified, GPU 2/3 pinned", "prereq": "inputs batch verified", "steps": ["chain per month", "structural checks (lat/lon/pressure/poles/seam)", "sha ledger → assembled manifest"], "budget_cap": {"gpu_hours_total": c.get("nc_decade_2008_2017", {}).get("extrapolated", {}).get("gpu_hours_bg_gen"), "gpu_hours_per_month": round((c.get("nc_decade_2008_2017", {}).get("extrapolated", {}).get("gpu_hours_bg_gen") or 16) / 120, 2)}, "stop": "structural check fails; > 2 GPUs; HDD not mounted"},
        {"batch": "test_2023_prep", "scope": "inputs 1460 new shards + backgrounds 1460 + NNJA 2023 (aircar 14.0 GiB / sfcshp 13.6 GiB) + METAR 2023 (8,760 partitions ≈ 2.4 GiB)", "prereq": "research end accepts aircar archive gaps (355 cycles) handling; sealed-year protocol for decode", "steps": ["inputs + chain", "NNJA download → canonical → views (V1.0.1 code)", "METAR partitions → hourly view"], "budget_cap": {"external_transfer_GiB": c.get("primary_test_2023", {}).get("extrapolated", {}).get("external_traffic_GiB"), "gpu_hours": c.get("primary_test_2023", {}).get("extrapolated", {}).get("gpu_hours_bg_gen")}, "stop": "decode errors > 0; receipt field missing; product family change"},
        {"batch": "test_2024_2025_background_prep", "scope": "inputs + backgrounds for 2024/2025 (background side only)", "prereq": "ERA5 1.5° regrid path validated for 2024 ( CONDITIONAL )", "steps": ["inputs + chain", "ERA5 1.5° via prepare_era5_2023_arco method, validated on 2023 first"], "budget_cap": {"external_transfer_GiB": round((c.get("secondary_test_2024", {}).get("extrapolated", {}).get("external_traffic_GiB") or 0) + (c.get("extended_test_2025", {}).get("extrapolated", {}).get("external_traffic_GiB") or 0), 1)}, "stop": "regrid validation fails"},
        {"batch": "test_2024_2025_obs_source_assessment", "scope": "identify an alternative METAR source for 2024–2025 (MADIS direct / Iowa State) — BLOCKED until then", "prereq": "research end decision", "steps": ["metadata assessment of candidate sources (receipt field, report family, station IDs)"], "budget_cap": {"external_transfer_GiB": 2.0}, "stop": "no source with verifiable receipt time"},
    ]
    return rows


def write(readiness: dict, batches: list[dict], out_dir: Path) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "readiness.json", readiness); atomic_json(out_dir / "batches.json", {"generated": timestamp(), "git_head": git_head(), "note": "D5 execution list — not executed in this round", "batches": batches})
    return {"readiness": str(out_dir / "readiness.json"), "batches": str(out_dir / "batches.json"), "overall": readiness["overall"]}
