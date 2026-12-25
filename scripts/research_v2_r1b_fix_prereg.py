#!/usr/bin/env python3
"""Research V2 · R1b-fix · F0 — pre-registration, hard gates and the pinned references (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md
§1–§2).  Metadata only (numeric openers guarded).

    export OFFGRID_DA_R1B_RUN_ID=<new UTC run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/research_v2_r1b_fix_prereg.py            # protocol.json → F0_PREREGISTERED
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_prereg.py close     # GPU regression → F0 done (f0_close.json)

Checks: D5.3b / 2023 seal chain (R0.0 audit, read-only), plan commit / content sha / ancestor, baseline ancestor, the pinned
originals (A0 s42 EMA best, old META s42 / REAL s42 best.pt — REAL diagnostic only, never warm-started; s42 observation statistics and
their 288 ids; stations.csv), the seed-42 initial-value SHA of the fixed branch == the original REAL s42 init SHA (same init, same
structure; the fix adds no parameter), the R1b purpose gate on the real root with an opener spy (2022 / 2023 / 2024+ / 2008–2017 / old
purposes refused before any path / IO), resources / devices.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

REAL_CAL = C.active_calendar()


class _Guard:
    def __init__(self): self.calls: list[str] = []
    def __call__(self, path, **kw):
        self.calls.append(str(path)); raise AssertionError(f"NUMERIC OPENER REACHED during F0: {path}")


@contextlib.contextmanager
def guards():
    import xarray as xr
    g = _Guard(); real_load, real_open, real_rb = np.load, xr.open_dataset, Path.read_bytes

    def guarded_rb(self):
        if self.suffix in XB.NUMERIC_SUFFIXES or self.name.endswith(XB.NUMERIC_SUFFIXES):
            return g(self)
        return real_rb(self)
    np.load = g; xr.open_dataset = g; Path.read_bytes = guarded_rb
    try:
        yield g
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def gate_matrix() -> dict:
    """R1b purpose gate on the real root: every refusal precedes any path / IO (opener spy never reached)."""
    rows = []
    with guards() as g:
        def rec(purpose, kind, sid, expected, fn):
            n0 = len(g.calls)
            try:
                fn(); actual = "ALLOWED"
            except (XB.SealedYearError, XB.RoleError, XB.PathError, XB.StaleCacheError, XB.PurposeError, XB.ContentError, XB.EvalOnlyError, XB.BindingError, PermissionError, RB.AccessError) as e:
                actual = type(e).__name__
            except AssertionError as e:
                actual = f"OPENER REACHED: {e}"
            rows.append({"purpose": purpose, "kind": kind, "cycle": sid, "expected": expected, "actual": actual, "opener_calls": len(g.calls) - n0, "pass": (actual == expected) and len(g.calls) == n0})
        for p in XB.REFUSED_OLD_PURPOSES:
            rec(p, "(any)", "-", "PurposeError", lambda p=p: XB.R1bBinding(p, calendar=REAL_CAL, era5_shas=_shas()))
        for p in ("nc_fit", "prep2023", "loader_test", "research_da"):
            rec(p, "(any)", "-", "PurposeError", lambda p=p: XB.R1bBinding(p, calendar=REAL_CAL, era5_shas=_shas()))
        fit = XB.R1bBinding("r1b_fit", calendar=REAL_CAL, era5_shas=_shas()); val = XB.R1bBinding("r1b_eval_context", calendar=REAL_CAL, era5_shas=_shas()); held = XB.R1bBinding("r1b_eval_heldout", calendar=REAL_CAL, era5_shas=_shas())
        for sid in ("20220101T00Z", "20221231T18Z", "20230101T00Z", "20231231T18Z", "20240101T00Z", "20250715T12Z", "20300101T00Z"):
            for kind in ("background", "era5", "metar_view", "aircraft_view", "drifter_view"):
                for name, b in (("r1b_fit", fit), ("r1b_eval_context", val), ("r1b_eval_heldout", held)):
                    rec(name, kind, sid, "SealedYearError", lambda b=b, sid=sid, kind=kind: b.bind(sid, kind))
        for sid in ("20080105T00Z", "20120715T12Z", "20171231T18Z"):
            for name, b in (("r1b_fit", fit), ("r1b_eval_context", val), ("r1b_eval_heldout", held)):
                rec(name, "background", sid, "RoleError", lambda b=b, sid=sid: b.bind(sid, "background"))
                rec(name, "era5", sid, "RoleError", lambda b=b, sid=sid: b.bind(sid, "era5"))
        rec("r1b_fit", "background", "20210105T00Z", "RoleError", lambda: fit.bind("20210105T00Z", "background"))
        rec("r1b_eval_context", "background", "20180105T00Z", "RoleError", lambda: val.bind("20180105T00Z", "background"))
        rec("r1b_eval_heldout", "background", "20210105T00Z", "RoleError", lambda: held.bind("20210105T00Z", "background"))
        for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint", "derived"):
            rec("r1b_fit", kind, "20180105T00Z", "RoleError", lambda kind=kind: fit.bind("20180105T00Z", kind))
    df = pd.DataFrame(rows)
    return {"checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()), "opener_calls_total": len(g.calls), "by_expected": {k: int(v) for k, v in df["expected"].value_counts().items()}, "rows": rows}


_SHAS = None


def _shas():
    """A throw-away ERA5 shard ledger (nothing numeric is opened in F0): never the old R1b ledger."""
    global _SHAS
    if _SHAS is None:
        d = Path("/tmp/opencode") / "r1b_fix_f0_ledger.json"; d.unlink(missing_ok=True)
        _SHAS = RB.Era5ShardShas(research_ledger=d, d5_sha_path=Path("/tmp/opencode/r1b_fix_f0_nod5.json"))
    return _SHAS


def prereg() -> int:
    if not X.RUN_ID or "research_v2_r1b_fix" not in str(X.HDD_RESEARCH_ROOT):
        raise SystemExit("set OFFGRID_DA_R1B_RUN_ID=<new UTC run id> and OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix")
    if X.RUN_ID == X.R1BFIX["old_r1b_run_id"]:
        raise SystemExit("a NEW run id is required (the original R1b run id is read-only)")
    root = X.ensure_run_root(); out = X.RUN_DIR / "f0"; out.mkdir(parents=True, exist_ok=True)
    from research_v2_r0_prereg import version_audit
    F = X.R1BFIX; old = X.OLD_R1B_RUN_DIR
    with guards() as g:
        va, _ = version_audit()
        head = R.git_head(); origin = subprocess.run(["git", "rev-parse", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.splitlines(); tracked_dirty = [l for l in status if not l.startswith("??")]
        plan_p = ROOT / F["plan_path"]; plan_sha = R.sha256_file(plan_p) if plan_p.exists() else None
        anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=ROOT).returncode == 0  # noqa: E731
        refs = {"a0_s42_best": {"path": str(X.A0_BEST[42]["path"]), "sha256": R.sha256_file(X.A0_BEST[42]["path"]), "expected": X.A0_BEST[42]["sha256"]},
                "old_meta_s42_best": {"path": str(old / "b3/META_s42/best.pt"), "sha256": R.sha256_file(old / "b3/META_s42/best.pt"), "expected": F["old_meta_s42_best_sha256"]},
                "old_real_s42_best_diagnostic_only": {"path": str(old / "b3/REAL_s42/best.pt"), "sha256": R.sha256_file(old / "b3/REAL_s42/best.pt"), "expected": F["old_real_s42_best_sha256"]},
                "obs_stats_s42": {"path": str(old / "b1/obs_stats_s42.json"), "file_sha256": R.sha256_file(old / "b1/obs_stats_s42.json"), "sha256": json.loads((old / "b1/obs_stats_s42.json").read_text())["sha256"],
                                  "expected": F["obs_stats_s42_sha256"], "note": "expected = the record's internal content sha (B1 lock), not the file sha"},
                "stations_csv": {"path": str(ROOT / "outputs/dataset_v1/cycles/metar/stations.csv"), "sha256": R.sha256_file(ROOT / "outputs/dataset_v1/cycles/metar/stations.csv"), "expected": F["stations_csv_sha256"]}}
        for v in refs.values():
            v["ok"] = v["sha256"] == v["expected"]
        old_real_res = json.loads((old / "b3/REAL_s42/result.json").read_text()); old_meta_res = json.loads((old / "b3/META_s42/result.json").read_text())
        obs = json.loads((old / "b1/obs_stats_s42.json").read_text())
        stats = ST.decade_stats()                                                                               # the static npz is numeric: F0 never opens it; the init SHA covers parameters only
        dummy_static = np.zeros((8, 121, 240), np.float32)
        u_new = M.ObsIncrement(dummy_static, obs, 42, stats["mean"], stats["std"]); u_old = fixref.load_pinned_model_module().ObsIncrement(dummy_static, obs, 42, stats["mean"], stats["std"])
        init_new, init_old = TR.param_sha(u_new), TR.param_sha(u_old)
        keys_same = list(u_new.state_dict().keys()) == list(u_old.state_dict().keys()); n_par = sum(p.numel() for p in u_new.parameters())
        gm = gate_matrix()
        tbl = OB.load_station_table()
        old_sel = old / "b3/META_s42/per_cycle_val_selected.jsonl"
        gpus = R.gpu_snapshot(); load = os.getloadavg()
    plan_ok = bool(plan_sha == F["plan_content_sha256"] and anc(F["plan_commit"]) and anc(F["plan_index_commit"]) and anc(F["baseline"]))
    init_ok = bool(init_new == init_old == old_real_res["u_init_sha256"] == old_meta_res["u_init_sha256"] and keys_same and n_par == 385204)
    ok = bool(va["ok"] and plan_ok and init_ok and all(v["ok"] for v in refs.values()) and gm["failed"] == 0 and gm["opener_calls_total"] == 0 and obs["sha256"] == F["obs_stats_s42_sha256"]
              and obs["ids_sha256"] == F["obs_stats_ids_sha256"] and tbl["n_heldout"] == F["n_heldout_list"] and head == origin and not tracked_dirty)
    proto = {"experiment_id": F["exp_id"], "stage": "F0", "registered_at": R.timestamp(), "git_head": head, "origin_main": origin, "run_id": X.RUN_ID, "run_root": root,
             "old_r1b_run_dir_read_only": str(old), "plan": {**{k: F[k] for k in ("plan_path", "plan_commit", "plan_index_commit", "plan_content_sha256", "baseline")}, "content_sha256_now": plan_sha,
             "commit_is_ancestor": anc(F["plan_commit"]), "index_commit_is_ancestor": anc(F["plan_index_commit"]), "baseline_is_ancestor": anc(F["baseline"])},
             "version_audit": {k: va[k] for k in ("release", "nc_freeze", "stats_files", "seal_2023", "processes", "ok")}, "pinned_refs": refs,
             "branch_identity": {"init_sha256_new": init_new, "init_sha256_pinned_old": init_old, "init_sha256_old_REAL_s42_result": old_real_res["u_init_sha256"], "init_sha256_old_META_s42_result": old_meta_res["u_init_sha256"],
                                 "state_dict_keys_identical": keys_same, "parameters": n_par, "innovation_contract": u_new.config["innovation_contract"], "pinned_model_source_sha256": fixref.pinned_model_sha()},
             "old_results_for_reference": {"META_s42": {k: old_meta_res[k] for k in ("best_score", "best_step", "steps", "best_pt_sha256", "last_pt_sha256", "u_init_sha256")},
                                           "REAL_s42_old_buggy_diagnostic_only": {k: old_real_res[k] for k in ("best_score", "best_step", "steps", "best_pt_sha256", "u_init_sha256")}, "per_cycle_selected_meta": str(old_sel), "per_cycle_selected_meta_sha256": R.sha256_file(old_sel)},
             "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total", "by_expected")}, "gate_matrix_rows": gm["rows"],
             "access_scope": {"numeric": "r1b_fit 2018–2020 4,384 (U training, statistics replay, sensitivity) / r1b_eval_context 2021 1,460 (validation, META replay) / r1b_eval_heldout 2021 (identity audit + scoring only)",
                              "2008_2017": "0 numeric (NC-year gate refuses before any path / IO)", "2022_2023": "0 numeric — metadata / negative tests only", "2024_plus": "not accessed",
                              "old_r1b_run_root": "read-only (old checkpoints, statistics, per-cycle records); never written, never used as a warm start", "aifs": "no forecast call, no cycling, no R2"},
             "repair_scope": {"F0_1": "d_norm = (y_phys − H(xc_phys) − μ_d)/σ_d (support-masked); h_norm = H(xc_norm) kept bitwise as the background-condition feature; dims 25/30/18, parameters, init, state_dict unchanged",
                              "F0_2": "held-out evaluator carries the real station name + a stable gid from the frozen stations.csv (sorted names); aggregation by (gid, variable, arm); names never enter the model path",
                              "unchanged": "A0, 385,204-param DA branch, KNN (K80/48/24 @1000 km), data / loader / position rule, loss, optimizer, epoch order (seed 42), selection rule, Td zero"},
             "recipe_F2": {"mode": "REAL", "seed": 42, "max_updates": 43840, "epochs": 10, "validate_every": 4384, "batch_size": 1, "lr": 3e-4, "wd": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "clip": 1.0, "warmup": 500, "lr_floor": 0.05, "ema": 0.999,
                           "init": "the original seed-42 initial values (sha verified above); NO warm start from the old REAL", "selection": "min EMA composite on the full 1,460 (ties → earlier)"},
             "thresholds": {"main_gain_min_pct": F["main_gain_min_pct"], "boot": F["boot"], "protection_surface_pct": 0.5, "protection_ocean_06_18_wind_pct": 1.0, "group_review_pct": 1.0, "adjacent_levels": 3, "last_vs_best_pct": 0.3, "last_interval_improvement_pct": 0.1},
             "budget": {**F["budget_gpu_h"], "gpu_hours_total_new": F["budget_gpu_h"]["total"], "hdd_peak_GiB": F["hdd_peak_GiB"], "gpu_snapshot_at_prereg": gpus, "loadavg": list(load),
                        "gpu_indices_allowed": [2, 3], "cpu_workers_per_task": 4, "cpu_workers_total": 8, "nvme_new_GiB": 0, "external_downloads": 0},
             "recovery": {"interrupt": "exact resume with the same configuration / order / optimizer / EMA / RNG / step (signature-bound; the signature carries the innovation contract → old checkpoints are refused)", "stop": "touch <run>/STOP; BLOCKED_* needs a human",
                          "engineering_fixes_before_formal_gate": "≤ 2 per stage, science unchanged, accounted; beyond → stop and hand to the research side"},
             "code_sha256": X.research_code_sha256(), "tests": {"tests/test_research_v2_r1b_fix.py": "F0.3 synthetic operator / encoder inputs / worked example / META bitwise reuse vs pinned / REAL sensitivity / identity & contract / held-out identity",
                                                               "GPU regression (F0 close)": "tests/test_research_v2_r1b_fix.py (incl. the trainer signature / resume test) + R1b / R1a.4 / R0 / Phase 1A / Dataset V1 / D5 suites"},
             "ok": ok, "wall_s": None}
    # ERA5 shard ledger: seed the new root's b1/era5_shard_shas.json from the original R1b ledger (16 shards, sha + (bytes, mtime_ns) bound;
    # byte-identical shards → the stat-bound verification holds and no 3.5 GB shard is re-hashed on every fresh run)
    seed = {"source": str(old / "b1/era5_shard_shas.json"), "sha256": R.sha256_file(old / "b1/era5_shard_shas.json"), "n_entries": len(json.loads((old / "b1/era5_shard_shas.json").read_text()))}
    (X.RUN_DIR / "b1").mkdir(exist_ok=True)
    if not (X.RUN_DIR / "b1/era5_shard_shas.json").exists():
        (X.RUN_DIR / "b1/era5_shard_shas.json").write_bytes((old / "b1/era5_shard_shas.json").read_bytes())
    seed["copied_sha256"] = R.sha256_file(X.RUN_DIR / "b1/era5_shard_shas.json"); seed["ok"] = seed["copied_sha256"] == seed["sha256"]
    seed["note"] = "if a partial ledger (shards hashed during a test run) existed it is kept as b1/era5_shard_shas_*_from_first_regression.json and the complete original ledger is restored"
    proto["era5_shard_ledger_seeded"] = seed
    # ---- budget accounting of the F0 stage (ledgered; failures / retries included) — recorded as a deviation if the stage cap is exceeded
    f0_used = X.gpu_hours_used("F0"); f0_cap = X.R1BFIX["budget_gpu_h"]["F0"]
    proto["f0_budget_accounting"] = {"f0_gpu_hours_ledgered": round(f0_used, 4), "f0_stage_cap": f0_cap, "stage_cap_exceeded": bool(f0_used > f0_cap), "f0_f1_combined_cap": 0.5, "f1_remaining_allowance": round(0.5 - f0_used, 4),
                                    "events": [{"stage": e.get("stage"), "gpu_seconds": e.get("gpu_seconds")} for e in X.ledger_events() if e.get("phase") == "F0"],
                                    "deviation_note": "F0 stage cap exceeded by the first regression attempt (GPU idle while four ERA5 shards were re-hashed because the fresh root had no shard ledger; harness failures, no numeric run). §3 of the plan makes the F0+F1 combined cap (≤ 0.5 h) the readiness gate; F1 is restricted to the remaining allowance and the overage is reported to the research side for adjudication." if f0_used > f0_cap else None}
    R.atomic_json(out / "protocol.json", proto)
    X.set_state("F0_PREREGISTERED" if ok else "F0_BLOCKED", protocol_sha256=R.sha256_file(out / "protocol.json"))
    if not ok:
        X.mark_blocked("BLOCKED_F0", "F0 pre-registration checks failed — see f0/protocol.json")
    X.ai_assist_log(R.timestamp()[:10], head, "F0 pre-registration of the R1b-fix executed by the AI agent from the research-side plan", "opener-spy gate matrix; SHA / init / contract checks; research-side independent review before F2")
    print(json.dumps({"ok": ok, "version_audit": va["ok"], "plan_ok": plan_ok, "init_ok": init_ok, "refs": {k: v["ok"] for k, v in refs.items()}, "gate_matrix": {k: gm[k] for k in ("checks", "passed", "failed", "opener_calls_total")},
                      "init_sha": init_new[:16], "params": n_par, "protocol_sha256": R.sha256_file(out / "protocol.json")}, indent=1, default=str))
    return 0 if ok else 1


def close(stage_budget_h: float = None) -> int:
    """F0 close: the GPU regression on a pinned GPU 2/3 (the F0.3 suite incl. the trainer-level test + the existing R1b / R0 / R1a.4 /
    Phase 1A / Dataset V1 / D5 suites), ledgered, then f0_close.json → F0 done (the F1 entry accepts F0_PREREGISTERED with f0_close ok)."""
    dev = R.device_guard(); out = X.RUN_DIR / "f0"; out.mkdir(exist_ok=True)
    t0 = time.time()
    suites = ["tests/test_research_v2_r1b_fix.py", "tests/test_research_v2_r1b.py", "tests/test_research_v2_r1b_model.py", "tests/test_research_v2.py", "tests/test_research_v2_r1a4.py", "tests/test_phase1a_nc.py",
              "tests/test_dataset_v1.py", "tests/test_dataset_v1_cache.py", "tests/test_dataset_v2_plan_e_v2.py", "tests/test_dataset_v2_plan_e_d53b.py", "tests/test_dataset_v2_cplus.py"]
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", *suites, "-q", "-m", "not slow and not requires_gcs", "-p", "no:cacheprovider", "--junitxml", str(X.RUN_DIR / "logs/f0_pytest.xml"), "-rA"]
    (X.RUN_DIR / "logs").mkdir(exist_ok=True)
    with (X.RUN_DIR / "logs/f0_pytest.log").open("w") as f:
        f.write(f"# {R.timestamp()} HEAD {R.git_head()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}\n# {' '.join(cmd[1:])}\n"); f.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
    import re, xml.etree.ElementTree as ET
    from collections import Counter
    txt = (X.RUN_DIR / "logs/f0_pytest.log").read_text(errors="replace"); g = lambda pat: int(re.search(pat, txt).group(1)) if re.search(pat, txt) else 0  # noqa: E731
    cases = list(ET.parse(X.RUN_DIR / "logs/f0_pytest.xml").getroot().iter("testcase")) if (X.RUN_DIR / "logs/f0_pytest.xml").exists() else []
    skips = [(f"{tc.get('classname')}::{tc.get('name')}", (tc.find("skipped").get("message") or "")[:160]) for tc in cases if tc.find("skipped") is not None]
    fails = [f"{tc.get('classname')}::{tc.get('name')}" for tc in cases if tc.find("failure") is not None or tc.find("error") is not None]
    gpu_s = time.time() - t0; X.ledger_add("inference", phase="F0", stage="F0-regression", gpu_seconds=gpu_s)
    used = X.gpu_hours_used("F0"); budget = X.R1BFIX["budget_gpu_h"]["F0"]
    doc = {"at": R.timestamp(), "git_head": R.git_head(), "device": dev, "cmd": " ".join(cmd[1:]), "n_passed": g(r"(\d+) passed"), "failed": g(r"(\d+) failed"), "n_skipped": g(r"(\d+) skipped"), "deselected": g(r"(\d+) deselected"),
           "skipped": skips, "failed_names": fails, "per_module": dict(Counter(tc.get("classname", "?") for tc in cases)), "wall_s": round(gpu_s, 1), "f0_gpu_hours_used": round(used, 4), "f0_budget_gpu_h": budget,
           "scope": "R1b-fix F0.3 suite (synthetic operator / encoder inputs vs V1 reference, worked example, META bitwise reuse vs the pinned implementation, REAL sensitivity, identity & contract, held-out identity; trainer signature test on GPU) + R1b / R0 / R1a.4 / Phase 1A NC / Dataset V1 (+cache) / D5 plan E (v2 + D5.3b) / V2 C+; 'not slow and not requires_gcs'",
           "passed": rc == 0 and not fails and g(r"(\d+) passed") > 0 and used <= budget}
    R.atomic_json(out / "f0_close.json", doc)
    print("F0_CLOSE", json.dumps({k: doc[k] for k in ("n_passed", "failed", "n_skipped", "deselected", "wall_s", "f0_gpu_hours_used", "passed")}), "FAILED:", fails[:10])
    if not doc["passed"]:
        X.mark_blocked("BLOCKED_F0", "F0 regression failed or F0 budget exceeded — see f0/f0_close.json")
    return 0 if doc["passed"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("prereg", "close")); a = ap.parse_args()
    X.require_run_id()
    return prereg() if a.phase == "prereg" else close()


if __name__ == "__main__":
    sys.exit(main())
