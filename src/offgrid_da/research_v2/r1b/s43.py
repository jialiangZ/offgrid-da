"""Research V2 · R1b-fix · S43_CONFIRMATION — the seed-aware sub-stage of the paired seed-43 confirmation (plan
docs/RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md; sub-stages P0 preregistration → P1 GPU path verification + META_s43 reuse → P2 REAL_s43_fix
training → P3 two-seed full evaluation with the real WS10 and the joint decision).

Design (plan §2.3): the existing ``research_v2_r1b_fix_{train,score}.py`` / ``common.py`` entries stay hard-wired to seed 42 and to the historical
resume authorisations of the run ``20261225T072101Z`` (read-only, fail-closed for anything new).  This module is the INDEPENDENT seed-aware
entry: it shares the verified ``Trainer`` / ``System`` / ``evaluate`` / physical-innovation / model / ``wb2`` code and binds a NEW run root
(``OFFGRID_DA_R1B_RUN_ID`` of the new run, same HDD root), a NEW authorisation (this plan, the committed tree, the anchors below, the budget
and the phases) and its own state file ``s43/state.json`` — nothing of the old state machine or authorisation is reused or extended.

Pure functions (device-independent, contract-tested in tests/test_research_v2_r1b_fix_s43.py): anchor verification, seed binding refusals, the
two-seed alignment (common cycles / arms / denominators), the shared-block joint gain series and the dual verdict.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import common as X
from .. import common as R
from .. import metrics as MT
from .. import wb2 as W

EXP_ID = "research_v2_r1b_fix"; SUBSTAGE = "S43_CONFIRMATION"
S43 = {
    "plan_path": "docs/RESEARCH_V2_R1BFix_S43_CONFIRMATION_PLAN.md", "plan_commit": "78b92db6ac52401d9243dc0e7cd9332e71a060c9",
    "plan_index_commit": "f3e0277712c08e23d7d56c0774f6e805dcb584fd", "plan_content_sha256": "8240a84e75396385464576f70cc3e335f9558f137164e500b0a6efacc2fd1733",
    "baseline": "dd92fa6e22b3cd4bf692ca55573a1cdc0ad7141b", "user_authorisation": "2026-12-26: 仅验证复用 META_s43 并完整训练 REAL_s43_fix；对 s42/s43 全量评分，补齐真实 WS10、七类物理 RMSE、留出站与联合配对 CI；新增总预算 ≤ 6 GPU·h；保持原科学合同、模型、数据及历史成果不变；禁止 R2 / AIFS 预报 / 重训 NC / 解封 2023",
    "old_fix_run_id": "20261225T072101Z",                                                                   # the rev6 run (R1BFIX_PASS_S42) — READ-ONLY
    "seeds": (42, 43), "n_cycles": 1460, "n_days": 365, "year": 2021,
    "budget_gpu_seconds_total": 21600.0, "historical_gpu_seconds": 15200.7, "cumulative_cap_gpu_seconds": 36800.7,      # 15,200.7 + 21,600
    "reserve_seconds": {"train_safe_exit": 300.0, "validation_reserve": 760.0},                           # kept free for checkpoint / evidence writes before a budget stop
    "boot": {"n": 5000, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)},                 # == X.R1B["boot"] (verified at run time)
    "phases": ("prereg", "stats-xc", "stats-cpu", "sens", "replay", "smoke", "close-p1", "train", "score", "decide", "status"),
    "gpu_phases": ("stats-xc", "sens", "replay", "smoke", "train", "score"),
    "formal_phases": ("stats-xc", "sens", "replay", "train", "score", "decide"),                           # need a PASS consistency record of this tree (diagnostic: smoke)
    "states": ("S43_PREREGISTERED", "S43_P1_RUNNING", "S43_P1_BLOCKED", "S43_READY_FOR_TRAINING", "S43_TRAINING", "S43_TRAINING_BLOCKED", "S43_TRAINED",
               "S43_SCORING", "S43_SCORED", "S43_DECIDED", "S43_BLOCKED"),
    "verdicts": ("R1BFIX_DUAL_DEV_PASS", "R1BFIX_DUAL_INCONCLUSIVE", "R1BFIX_DUAL_MANUAL_REVIEW", "R1BFIX_DUAL_FAIL", "R1BFIX_DUAL_BLOCKED"),
    "not_authorised": ["R2 / any AIFS rollout / forecast / cycling", "NC (A0) retraining or reselection", "retraining META_s43 (reuse only) or REAL_s42",
                       "model / loss / KNN / statistics / sample / threshold / formula change", "reading 2008–2017 / 2022 / 2023 numerics (re-hash included), 2024+",
                       "warm start from the old buggy REAL_s43 or any diagnostic weights", "a second REAL_s43_fix training", "changing or extending the old resume / rev6 authorisations"],
}
ARMS = ("bg", "nc", "META_ema", "META_raw", "REAL_ema", "REAL_raw")
PAIRS = {"REAL_vs_META": ("REAL_ema", "META_ema"), "REAL_vs_NC": ("REAL_ema", "nc"), "META_vs_NC": ("META_ema", "nc"), "REAL_vs_BG": ("REAL_ema", "bg"), "NC_vs_BG": ("nc", "bg")}
MAIN = ("REAL_vs_META", "REAL_vs_NC")
A0_ROOT = R.HDD_RESEARCH_ROOT / "20261223T144428Z" / "r1a"                                                   # R0 / R1a root (A0 bases) — read-only
OLD_R1B_RUN_DIR = X.OLD_R1B_RUN_DIR                                                                             # the original R1b run — read-only
OLD_FIX_RUN_DIR = X.HDD_RESEARCH_ROOT / S43["old_fix_run_id"]                                                  # the rev6 run — read-only
WB2_TABLES = R.ROOT / "docs/experiment_logs/research_v2_r1b_fix_tables/wb2_metrics"

# ---------------------------------------------------------------------------------------------- anchors (full SHA256 — the plan's short forms are never used for verification)
ANCHORS = {
    "frozen": {"stations_csv": (R.ROOT / "outputs/dataset_v1/cycles/metar/stations.csv", "74ae9963d276e49bab4a24bba73f7d01191a6b933e239c5e1f80bbcc5825cc87")},
    42: {"a0_best": (A0_ROOT / "A0_s42/best.pt", "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3"),
         "a0_selected": (A0_ROOT / "A0_s42/per_cycle_val_selected.jsonl", None),
         "meta_best": (OLD_R1B_RUN_DIR / "b3/META_s42/best.pt", "d10edc7bb7882187b9f0193af2642b276676c0379ffcbf6680cb6fbec984a922"),
         "meta_last": (OLD_R1B_RUN_DIR / "b3/META_s42/last.pt", None), "meta_selected": (OLD_R1B_RUN_DIR / "b3/META_s42/per_cycle_val_selected.jsonl", None), "meta_result": (OLD_R1B_RUN_DIR / "b3/META_s42/result.json", None),
         "real_best": (OLD_FIX_RUN_DIR / "f2/REAL_s42_fix/best.pt", "37be17c8ac96945bf036fa1e9c50b5cd4626434c1071d2c145c7f6405a1c3c61"),
         "real_last": (OLD_FIX_RUN_DIR / "f2/REAL_s42_fix/last.pt", "a555fe75f5e751ea648e016b8e2d9387786eae6e4926f8867c535865d4499f75"),
         "real_selected": (OLD_FIX_RUN_DIR / "f2/REAL_s42_fix/per_cycle_val_selected.jsonl", "01cc529abdbb68603232423a7fb48a4a60b199c710a58fcd2e163c3272cbdd61"),
         "final_jsonl": (OLD_FIX_RUN_DIR / "f3/final_s42.jsonl", "3e748c285bc5a93178a998ecd8aa2dd5f516ac708ce5e4d10e4cc22aaef1974f"),
         "final_json": (OLD_FIX_RUN_DIR / "f3/final_s42.json", "bf58e01430edfb9250f0425aa5fcc41fee5176883c91973d14af2884393eba41"),
         "decision": (OLD_FIX_RUN_DIR / "f3/decision.json", "a438409725e5f842dc1f45c107cd8b26bf740d6625f3c1f8c7956babf27af19e"),
         "heldout": (OLD_FIX_RUN_DIR / "f3/heldout_s42.json", "7c1d90aea36d3f33f616d73e73a3aff9aa9638f5c8a6320e5bce113f67079f75"),
         "obs_stats_file": (OLD_R1B_RUN_DIR / "b1/obs_stats_s42.json", None), "obs_stats_content": (None, "f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2"),
         "obs_stats_ids": (None, "b2cb39d87de381bccb592b08e825917a267858ea12a10aecf0374cc0391ed9f7"),
         "wb2_summary": (WB2_TABLES / "wb2_summary.json", "17aaeb38a8024e05b6e3d915cb5d09df9cc24c2f2a678537b28ed7dddf5fd452"),
         "wb2_rmse_csv": (WB2_TABLES / "headline_rmse_by_arm.csv", "40a1ac61ffcbd2aa02efa049cc6fc01defc4ef461147ec6b859577bead4a1e23"),
         "wb2_manifest": (WB2_TABLES / "MANIFEST.json", "f14f53f639827452d31fb977614e311a64cc9038f4847eb1418ed4c3f1901c1d")},
    43: {"a0_best": (A0_ROOT / "A0_s43/best.pt", "5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990"),
         "a0_selected": (A0_ROOT / "A0_s43/per_cycle_val_selected.jsonl", None),
         "meta_best": (OLD_R1B_RUN_DIR / "b3/META_s43/best.pt", "d0ee72adef4aadadde7dddd33fd9a245d067cca88de890066ee57533a4c20cb2"),
         "meta_last": (OLD_R1B_RUN_DIR / "b3/META_s43/last.pt", "0721c73b93cbbae59dbf34c3115217d243c0164e539ab154ae75e60e3d7570ce"),
         "meta_selected": (OLD_R1B_RUN_DIR / "b3/META_s43/per_cycle_val_selected.jsonl", "42564a6e67cd1c40290e7e3e54fd48b9e200b6045016bb5641b8cfa6c5bdc62c"),
         "meta_result": (OLD_R1B_RUN_DIR / "b3/META_s43/result.json", "3fe558f45f0a557473dfda1e21696b6bfdfbf78c1d203ca0ad4785fc6fcc22ee"),
         "meta_epochs": (OLD_R1B_RUN_DIR / "b3/META_s43/epochs.jsonl", "1b7c24eda02ac931ba0ba776c6d6f1cc63f40859f270c8595eca8630552da6f6"),
         "old_final_jsonl": (OLD_R1B_RUN_DIR / "b4/final_s43.jsonl", "90edd3d530b391b6753ddb5babced3a8549ec808451b874f93e468c290a603b5"),      # NC / META rows = reference; old REAL rows = INVALIDATED (unit bug), never a reference
         "old_heldout": (OLD_R1B_RUN_DIR / "b4/heldout_s43.json", "94c3510b1cce79a6b931a0cf21d732010cef791d22ccd15988d5ce07c2161d84"),
         "obs_stats_file": (OLD_R1B_RUN_DIR / "b1/obs_stats_s43.json", None), "obs_stats_content": (None, "6e33609d350dfd62138074503ee2a0b56f01293791c6e1cbde39b7571246e17b"),
         "obs_stats_ids": (None, "b2cb39d87de381bccb592b08e825917a267858ea12a10aecf0374cc0391ed9f7")},
}
INIT_SHA = {42: None, 43: "0dcc6b9dc975af36f7479e15b21e0d824b3220665c9797c20e61432a63cba01b"}                   # the s43 initial values of the U branch (old META_s43 / REAL_s43 result.json)
NC_SCORE_2021 = {42: 0.91462924255695, 43: 0.9144394647229878}                                                     # A0 best.pt recorded best (plan §2.2), display precision of the plan; the per-cycle SSE are the real anchor


# ---------------------------------------------------------------------------------------------- run dir / state / ledger (this run's own)
def run_dir() -> Path:
    X.require_run_id(); return Path(X.RUN_DIR)


def s43_dir(create: bool = True) -> Path:
    d = run_dir() / "s43"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def state_path() -> Path:
    return s43_dir() / "state.json"


def read_state() -> dict:
    p = state_path(); return json.loads(p.read_text()) if p.exists() else {"state": "S43_PREREGISTERED", "history": []}


def set_state(new: str, **kw) -> dict:
    if new not in S43["states"]:
        raise ValueError(f"unknown S43 state {new!r}")
    st = read_state(); st["history"].append({"state": st.get("state"), "at": R.timestamp(), "git_head": R.git_head()})
    st.update(state=new, at=R.timestamp(), git_head=R.git_head(), **kw); R.atomic_json(state_path(), st)
    X.ledger_add("note", stage="S43-state", state=new)
    return st


def blocked() -> str | None:
    return X.blocked()


def mark_blocked(name: str, reason: str) -> None:
    X.mark_blocked(name, reason); set_state("S43_BLOCKED" if "TRAINING" not in read_state().get("state", "") else "S43_TRAINING_BLOCKED", reason=reason[:500])


# ---------------------------------------------------------------------------------------------- ledger / budget (exact seconds, whole-process wall)
def ledger_events() -> list[dict]:
    return X.ledger_events()


def gpu_seconds_used(phase: str | None = None) -> float:
    ev = ledger_events()
    if phase:
        ev = [e for e in ev if str(e.get("stage", "")).startswith(f"S43-{phase}")]
    return float(sum(float(e.get("gpu_seconds", 0) or 0) for e in ev))


def budget_snapshot() -> dict:
    used = gpu_seconds_used(); on_disk = R.on_disk_bytes(run_dir()) if run_dir().exists() else 0
    return {"gpu_seconds_used": round(used, 1), "gpu_seconds_cap": S43["budget_gpu_seconds_total"], "remaining": round(S43["budget_gpu_seconds_total"] - used, 1),
            "historical_gpu_seconds": S43["historical_gpu_seconds"], "cumulative_used": round(S43["historical_gpu_seconds"] + used, 1), "cumulative_cap": S43["cumulative_cap_gpu_seconds"],
            "hdd_on_disk_GiB": round(on_disk / 2 ** 30, 3), "hdd_peak_limit_GiB": 5, "n_events": len(ledger_events()), "within_budget": used <= S43["budget_gpu_seconds_total"] + 1e-9}


def check_budget(planned_seconds: float, reserve: float = 0.0, running_unledgered: float = 0.0) -> dict:
    b = budget_snapshot(); live = S43["budget_gpu_seconds_total"] - gpu_seconds_used() - running_unledgered
    if planned_seconds + reserve > live + 1e-9:
        raise PermissionError(f"S43 budget stop: planned {planned_seconds:.1f} s + reserve {reserve:.1f} s > live remaining {live:.1f} s (used {b['gpu_seconds_used']} s of {S43['budget_gpu_seconds_total']})")
    return b


# ---------------------------------------------------------------------------------------------- plan / code binding
def plan_checks() -> dict:
    p = R.ROOT / S43["plan_path"]; sha = R.sha256_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=R.ROOT).returncode == 0  # noqa: E731
    return {"path": S43["plan_path"], "content_sha256": sha, "content_sha256_ok": sha == S43["plan_content_sha256"], "plan_commit": S43["plan_commit"], "plan_commit_is_ancestor": anc(S43["plan_commit"]),
            "plan_index_commit_is_ancestor": anc(S43["plan_index_commit"]), "baseline": S43["baseline"], "baseline_is_ancestor": anc(S43["baseline"]), "git_head": R.git_head(),
            "ok": bool(sha == S43["plan_content_sha256"] and anc(S43["plan_commit"]) and anc(S43["plan_index_commit"]) and anc(S43["baseline"]))}


def s43_code_files() -> list[Path]:
    return [R.ROOT / "src/offgrid_da/research_v2/r1b/s43.py", R.ROOT / "src/offgrid_da/research_v2/wb2.py", R.ROOT / "scripts/research_v2_r1b_fix_s43.py", R.ROOT / "src/offgrid_da/research_v2/r1b/train.py",
            R.ROOT / "src/offgrid_da/research_v2/r1b/model.py", R.ROOT / "src/offgrid_da/research_v2/r1b/obs.py", R.ROOT / "src/offgrid_da/research_v2/r1b/data.py", R.ROOT / "src/offgrid_da/research_v2/r1b/base.py",
            R.ROOT / "src/offgrid_da/research_v2/r1b/binding.py", R.ROOT / "src/offgrid_da/research_v2/metrics.py", R.ROOT / "src/offgrid_da/research_v2/stats.py", R.ROOT / "scripts/research_v2_r1b_fix_audit.py",
            R.ROOT / "scripts/research_v2_r1b_audit.py", R.ROOT / "scripts/research_v2_r1b_prereg.py"]


def code_sha256() -> dict:
    files = {str(p.relative_to(R.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in s43_code_files() if p.exists()}
    return {"files": files, "sha256": hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest(), "research_code_sha256": X.research_code_sha256()["sha256"]}


def code_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", *[str(p.relative_to(R.ROOT)) for p in s43_code_files()], "src/offgrid_da/research_v2/r1b", "scripts"], cwd=R.ROOT, text=True)
    except Exception:  # noqa: BLE001
        return True
    return bool(out.strip())


# ---------------------------------------------------------------------------------------------- anchors
def verify_anchors(seed: int, loaders: dict | None = None) -> dict:
    """Every anchor of ``seed`` (and the frozen ones): the file exists and its sha256 equals the pinned value (``None`` = record the sha only).
    The content / ids sha of the locked observation statistics come from the loader the Trainer uses (``data.load_obs_stats(path, seed)``) unless
    ``loaders`` supplies {'obs_stats_content': fn, 'obs_stats_ids': fn}.  A missing / mismatched anchor is a BLOCKED condition, never a warning."""
    loaders = dict(loaders or {})
    if "obs_stats_content" not in loaders:
        from . import data as _D
        _stats = lambda: _D.load_obs_stats(Path(ANCHORS[seed]["obs_stats_file"][0]), seed)  # noqa: E731
        loaders["obs_stats_content"] = lambda: _stats()["sha256"]
        loaders["obs_stats_ids"] = lambda: _stats()["ids_sha256"]
    out = {}
    for key, (path, sha) in {**ANCHORS["frozen"], **ANCHORS[seed]}.items():
        if path is None:
            val = loaders[key]() if key in loaders else None
            out[key] = {"expected": sha, "actual": val, "ok": bool(val is not None and val == sha), "source": "loader"}
            continue
        actual = R.sha256_file(path) if Path(path).exists() else None
        out[key] = {"path": str(path), "expected": sha, "actual": actual, "ok": bool(actual is not None and (sha is None or actual == sha)), "recorded_only": sha is None}
    out["ok"] = all(v["ok"] for v in out.values() if not v.get("recorded_only"))
    return out


def seed_binding_refusal(seed: int, checkpoint_seed: int | None, stats_sha: str, order_sha: str | None, expected: dict) -> dict:
    """The seed-binding contract (plan P1: s42 checkpoint / statistics / order used for s43 must be REFUSED): the A0 checkpoint carries its seed, the observation
    statistics carry the seed's content sha and the epoch order carries the seed's digest.  Returns the individual checks; ``ok`` is True only when every item
    belongs to ``seed``."""
    chk = {"checkpoint_seed_matches": checkpoint_seed == seed, "obs_stats_content_sha_matches_seed": stats_sha == expected["obs_stats_content"],
           "order_sha256_matches_seed": order_sha == expected["order_sha256"] if expected.get("order_sha256") is not None else True, "seed": seed}
    chk["ok"] = bool(chk["checkpoint_seed_matches"] and chk["obs_stats_content_sha_matches_seed"] and chk["order_sha256_matches_seed"])
    return chk


# ---------------------------------------------------------------------------------------------- authorisation (new; never an extension of the old ones)
def authorization_path() -> Path:
    return s43_dir() / "authorization.json"


def write_authorization(consistency: dict | None) -> dict:
    a = {"experiment_id": EXP_ID, "substage": SUBSTAGE, "run_id": X.RUN_ID, "authorized_at": R.timestamp(), "user_authorisation": S43["user_authorisation"],
         "plan": plan_checks(), "code": {"git_head": R.git_head(), "code_sha256": code_sha256(), "committed": not code_dirty()},
         "anchors": {str(s): {k: (v["actual"] if v["ok"] else None) for k, v in verify_anchors(s).items() if k != "ok"} for s in S43["seeds"]},
         "budget": {"gpu_seconds_total": S43["budget_gpu_seconds_total"], "historical_gpu_seconds": S43["historical_gpu_seconds"], "cumulative_cap_gpu_seconds": S43["cumulative_cap_gpu_seconds"]},
         "phases": list(S43["phases"]), "formal_phases": list(S43["formal_phases"]), "consistency": consistency or None, "scope": "S43_CONFIRMATION (plan §1–§4 only)",
         "not_authorised": list(S43["not_authorised"])}
    R.atomic_json(authorization_path(), a); return a


def require_authorization(phase: str, formal: bool | None = None) -> dict:
    """Fail-closed entry check: the authorisation exists, is bound to THIS run / plan / committed tree, its anchors are still intact on disk and the phase is
    allowed; a formal phase additionally needs a PASS consistency record valid for this tree (``enforce_formal_launch``) and a clean committed tree."""
    if X.RUN_DIR is None:
        raise PermissionError("OFFGRID_DA_R1B_RUN_ID is not set")
    p = authorization_path()
    if not p.exists():
        raise PermissionError(f"no S43 authorisation ({p}): run `prereg` first (P0)")
    a = json.loads(p.read_text()); formal = (phase in S43["formal_phases"]) if formal is None else formal
    chk = {"run_id": a.get("run_id") == X.RUN_ID, "substage": a.get("substage") == SUBSTAGE, "plan": plan_checks()["ok"], "phase_allowed": phase in a.get("phases", []) and phase in S43["phases"]}
    chk["code_committed"] = not code_dirty()
    chk["code_sha256_unchanged"] = a.get("code", {}).get("code_sha256", {}).get("sha256") == code_sha256()["sha256"]
    chk["git_head_descends_from_authorisation"] = bool(a.get("code", {}).get("git_head")) and subprocess.run(["git", "merge-base", "--is-ancestor", a["code"]["git_head"], "HEAD"], cwd=R.ROOT).returncode == 0
    chk["run_root_is_not_an_old_run"] = X.RUN_ID not in (S43["old_fix_run_id"], X.R1BFIX["old_r1b_run_id"]) and X.RUN_DIR != OLD_FIX_RUN_DIR and X.RUN_DIR != OLD_R1B_RUN_DIR
    anc = verify_anchors(42); anc43 = verify_anchors(43)
    chk["anchors_42_intact"] = anc["ok"]; chk["anchors_43_intact"] = anc43["ok"]
    chk["budget_not_exceeded"] = budget_snapshot()["within_budget"]
    chk["old_resume_authorisation_absent"] = not (X.RUN_DIR / "resume_authorization.json").exists()                    # the old run-scoped mechanism is never used here
    if formal:
        from offgrid_da.consistency.guard import enforce_formal_launch
        rec = enforce_formal_launch(a.get("consistency", {}).get("record"), repo_root=R.ROOT, what=f"S43 {phase}", require_gpu_evidence=phase in S43["gpu_phases"])
        chk["consistency_record_pass"] = True; a["_record"] = {k: rec.get(k) for k in ("_record_path", "_record_sha256", "code_fingerprint", "git_head", "gpu_evidence")}
    else:
        chk["diagnostic_call_records_no_pass_claim"] = True                                              # a diagnostic (pre-gate) GPU run: no consistency record is claimed; formal launches still need it
        a["_diagnostic"] = True
    a["_checks"] = chk; a["ok"] = all(v is True for v in chk.values()); a["_bad"] = [k for k, v in chk.items() if v is not True]
    if not a["ok"]:
        raise PermissionError(f"S43 authorisation failed verification for {phase}: {a['_bad']}")
    return a


def bind_consistency(record: dict) -> dict:
    """Bind the PASS record (path + sha256 + git head) of the committed tree into the authorisation (done once after the diagnostic GPU smoke and the gate)."""
    a = json.loads(authorization_path().read_text()); a["consistency"] = {k: record.get(k) for k in ("record", "sha256", "git_head", "status")}
    R.atomic_json(authorization_path(), a); return a


# ---------------------------------------------------------------------------------------------- two-seed alignment (pure)
def align_two_seeds(per_by_seed: dict, arms=ARMS, n_cycles: int = 1460, den_unit: float | None = None, year: int = 2021) -> dict:
    """Both seeds' per-cycle records must describe the SAME cycles (sorted unique ids of ``year``), the same arms and the same per-cycle denominator;
    returns {seed: sse[arm] → (cycles, 82)}, the common ids and the day indices.  Any divergence is refused (counter-examples in the tests)."""
    den_unit = MT.DEN_UNIT if den_unit is None else den_unit; ids_ref = None; days_ref = None; out = {}
    for seed, per in per_by_seed.items():
        ids, sse, days = W.align_records(per, arms, n_cycles, den_unit, year)
        if ids_ref is None:
            ids_ref, days_ref = ids, days
        elif ids != ids_ref or not np.array_equal(days, days_ref):
            raise ValueError(f"seed {seed}: cycles differ from the other seed (common dates / phases required)")
        ws = [r.get("sse_extra", {}).get("ws10") for r in sorted(per, key=lambda r: r["sample_id"])]
        if any(w is None or any(k not in w for k in arms) for w in ws):
            raise ValueError(f"seed {seed}: the per-point speed-modulus SSE (sse_extra.ws10) is missing for at least one cycle / arm — WS10 is not computable")
        out[seed] = {"sse": sse, "ws10": {k: np.asarray([float(r["sse_extra"]["ws10"][k]) for r in sorted(per, key=lambda r: r["sample_id"])], np.float64) for k in arms}}
    return {"ids": ids_ref, "days": days_ref, "by_seed": out}


def joint_gain_series(gain_by_seed: dict, idx_sets, den_unit: float, chs=None, weights=None, std=None) -> tuple[dict, np.ndarray]:
    """Per resample: each seed's gain is recomputed from ITS OWN pooled SSE over the SAME selected cycles and denominator (J via metrics.score_from_sse when
    ``weights`` / ``std`` are given; else the headline metric ``chs`` — channel names, or ``"ws10"`` for 1-D per-cycle speed-modulus SSE arrays), then the
    arithmetic mean over the seeds — never a concatenation of the two seeds' cycles.  Returns ({seed: series}, joint series)."""
    series = {}
    for seed, (sse_new, sse_ref) in gain_by_seed.items():
        if weights is not None:
            series[seed] = W.j_gain_series(sse_new, sse_ref, idx_sets, den_unit, weights, std)
        else:
            series[seed] = W.metric_gain_series(sse_new, sse_ref, idx_sets, den_unit, chs)
    joint = np.mean(np.stack([series[s] for s in sorted(series)]), axis=0)
    return series, joint


# ---------------------------------------------------------------------------------------------- the dual verdict (pure)
def dual_verdict(*, engineering_ok: bool, meta_reuse_ok: bool, ws10_complete: bool, fidelity_ok: bool, per_seed: dict, joint: dict, protections_hard_ok: bool,
                 stability_ok: bool, strata_ok: bool, heldout_dir_ok: bool, heldout_support_ok: bool, s43_main_gate_ok: bool | None = None) -> tuple[str, dict]:
    """P3.2 verdict table (mirrors the original R1b §5 close() order).  ``per_seed``: {seed: {"REAL_vs_META": gain, "REAL_vs_NC": gain, "pass_s51": bool}} (s42 = the
    historical rev6 PASS kept, s43 = the new §5.1 result); ``joint``: {comparison: {"mean": m, "lo": lo}} of the two-seed mean on the shared blocks.
    BLOCKED = engineering / reuse / WS10 / fidelity incomplete; FAIL = a seed clearly negative (< −0.05 %) or a joint mean ≤ 0 in a main comparison, or a hard
    protection failing; INCONCLUSIVE = means positive but a joint CI crosses 0 / a seed not positive / a seed's §5.1 not passed / unstable; MANUAL_REVIEW =
    main + hard pass with a group-layer or held-out risk; DEV_PASS only when everything is complete and passes."""
    crit = {}
    for k in MAIN:
        g = {s: float(per_seed[s][k]) for s in per_seed}
        crit[k] = {"per_seed_gain_pct": g, "per_seed_all_positive": all(v > 0 for v in g.values()), "any_clearly_negative": any(v < -0.05 for v in g.values()),
                   "joint_mean_pct": joint[k]["mean"], "joint_ci_lo": joint[k]["lo"], "joint_ci_lo_positive": joint[k]["lo"] > 0}
    means_positive = all(c["joint_mean_pct"] > 0 for c in crit.values()); any_neg = any(c["any_clearly_negative"] for c in crit.values())
    intersection = all(c["per_seed_all_positive"] and c["joint_ci_lo_positive"] for c in crit.values())
    main_gate = bool(intersection and (s43_main_gate_ok is True if s43_main_gate_ok is not None else all(per_seed[s]["pass_s51"] for s in per_seed)))
    if not (engineering_ok and meta_reuse_ok and ws10_complete and fidelity_ok):
        v = "R1BFIX_DUAL_BLOCKED"
    elif not means_positive or any_neg or not protections_hard_ok:
        v = "R1BFIX_DUAL_FAIL"
    elif not main_gate or not stability_ok:
        v = "R1BFIX_DUAL_INCONCLUSIVE"
    elif not (strata_ok and heldout_dir_ok and heldout_support_ok):
        v = "R1BFIX_DUAL_MANUAL_REVIEW"
    else:
        v = "R1BFIX_DUAL_DEV_PASS"
    return v, {"main_comparisons": crit, "two_seed_means_positive": means_positive, "any_clearly_negative_seed": any_neg, "intersection_success": intersection, "protections_hard_ok": protections_hard_ok,
               "stability_ok": stability_ok, "strata_ok": strata_ok, "heldout_dir_ok": heldout_dir_ok, "heldout_support_ok": heldout_support_ok, "engineering_ok": engineering_ok, "meta_reuse_ok": meta_reuse_ok,
               "ws10_complete": ws10_complete, "fidelity_ok": fidelity_ok, "s43_main_gate_ok": main_gate, "per_seed_pass_s51": {s: per_seed[s]["pass_s51"] for s in per_seed}}


# ---------------------------------------------------------------------------------------------- single-seed §5.1 (pure; the rev6 decide() logic, parametrised)
def single_seed_verdict(*, eng_ok: bool, real_vs_meta_gain: float, real_vs_meta_ci_lo: float, real_vs_nc_gain: float, real_vs_nc_ci_lo: float, clearly_negative: bool, hard_ok: bool,
                        heldout_ok: bool, heldout_no_clear_reverse: bool, stability_ok: bool, review_flags: list, main_gain_min_pct: float) -> tuple[str, dict]:
    """The fix protocol §5.1 quick-check gate applied unchanged to one seed (rev6 decide(): PASS / INCONCLUSIVE / FAIL / BLOCKED)."""
    if not eng_ok:
        v = "R1BFIX_BLOCKED"
    elif clearly_negative or not hard_ok:
        v = "R1BFIX_FAIL"
    elif (real_vs_meta_gain >= main_gain_min_pct and real_vs_meta_ci_lo > 0 and real_vs_nc_gain > 0 and real_vs_nc_ci_lo > 0 and heldout_ok and heldout_no_clear_reverse and hard_ok
          and stability_ok and not review_flags):
        v = "R1BFIX_PASS"
    else:
        v = "R1BFIX_INCONCLUSIVE"
    return v, {"REAL_vs_META_gain_ge_min": real_vs_meta_gain >= main_gain_min_pct, "REAL_vs_META_ci_lo_positive": real_vs_meta_ci_lo > 0, "REAL_vs_NC_positive": real_vs_nc_gain > 0,
               "REAL_vs_NC_ci_lo_positive": real_vs_nc_ci_lo > 0, "clearly_negative": clearly_negative, "hard_ok": hard_ok, "heldout_ok": heldout_ok, "heldout_no_clear_reverse": heldout_no_clear_reverse,
               "stability_ok": stability_ok, "review_flags": review_flags}


def days_of(ids: list[str], year: int = 2021) -> np.ndarray:
    return np.asarray([(dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])) - dt.date(year, 1, 1)).days for s in ids], dtype=np.int64)


# ---------------------------------------------------------------------------------------------- two-seed decision core (pure; full-chain tested)
def _ci_from_series(series_by_seed: dict, joint: bool = True) -> dict:
    out = {"per_seed": {s: W.summarize(v) for s, v in series_by_seed.items()}}
    if joint:
        out["joint"] = W.summarize(np.mean(np.stack([series_by_seed[s] for s in sorted(series_by_seed)]), axis=0))
    return out


def _bidx(sse_by: dict, arm: str, idx: np.ndarray) -> int:
    return int(sum(len(i) for i in idx))


def protections_one(sse: dict, physical_rmse: dict, per_sorted: list[dict], arm: str, thresholds: dict, ocean_den_unit: float) -> dict:
    """REAL (or META) vs the same-seed NC: surface degradation (≤ 0.5 %), ocean 06/18 wind (≤ 1 %), 10 groups / adjacent 3 levels > 1 % review flags,
    all-82-channel degradation (incl. the w_1000 value reported explicitly)."""
    r, c = physical_rmse[arm], physical_rmse["nc"]; deg = {ch: 100.0 * (r[ch] - c[ch]) / c[ch] for ch in r}; surf = {ch: deg[ch] for ch in ("2t", "10u", "10v", "msl")}
    hours = np.asarray([p["hour"] for p in per_sorted]); m_ = np.isin(hours, (6, 18))
    oc = np.asarray([p["strata"]["ocean"][arm] for p in per_sorted], np.float64); oc_c = np.asarray([p["strata"]["ocean"]["nc"] for p in per_sorted], np.float64)
    doc = ocean_den_unit * int(m_.sum())
    ocean_wind = {ch: 100.0 * (math.sqrt(oc[m_, i].sum() / doc) - math.sqrt(oc_c[m_, i].sum() / doc)) / math.sqrt(oc_c[m_, i].sum() / doc) for ch, i in (("10u", 0), ("10v", 1))}
    den = sum(float(p["den"]) for p in per_sorted); sd = np.asarray(thresholds["_sd"], np.float64); w = np.asarray(thresholds["_w"], np.float64)
    gt_a = MT.group_table(sse[arm].sum(0) / den / sd ** 2, w); gt_c = MT.group_table(sse["nc"].sum(0) / den / sd ** 2, w); groups = {g: 100.0 * (gt_a[g] / gt_c[g] - 1.0) for g in gt_a}
    from ...dataset_v2.plan_e import common as _C
    adj = []
    for v_ in ("z", "t", "q", "w", "u", "v"):
        run = 0
        for p_ in _C.PRESSURES:
            run = run + 1 if deg[f"{v_}_{p_}"] > thresholds["adjacent_level_review"]["pct"] else 0
            if run >= thresholds["adjacent_level_review"]["n_levels"]:
                adj.append(f"{v_}_{p_}")
    out = {"surface_degradation_pct": surf, "surface_cap_ok": all(v <= thresholds["real_vs_nc_surface_pct"] for v in surf.values()), "ocean_06_18_u10_v10_degradation_pct": ocean_wind,
           "ocean_wind_cap_ok": all(v <= thresholds["real_vs_nc_ocean_06_18_wind_pct"] for v in ocean_wind.values()), "group_degradation_pct": groups, "groups_over_1pct": [g for g, v in groups.items() if v > thresholds["group_vs_nc_review_pct"]],
           "adjacent_3_levels_over_1pct": adj, "all_channel_degradation_pct": deg, "channels_over_1pct": sorted([ch for ch, v in deg.items() if v > 1.0]), "w_1000_degradation_pct": deg.get("w_1000"),
           "worst_channel": max(deg, key=deg.get), "worst_channel_degradation_pct": max(deg.values()), "best_channel": min(deg, key=deg.get), "best_channel_degradation_pct": min(deg.values())}
    out["hard_ok"] = bool(out["surface_cap_ok"] and out["ocean_wind_cap_ok"])
    out["review_flags"] = [f"group {g} > 1 %" for g in out["groups_over_1pct"]] + ([f"adjacent 3 levels > 1 %: {adj}"] if adj else [])
    return out


def decide_core(*, fin: dict, per: dict, held: dict, train_val: dict, train_epochs: dict, weights, std, thresholds: dict, boot: dict, meta_reuse_ok: bool = True, ws10_complete: bool = True,
                engineering_ok: bool = True, s42_expected: dict | None = None, s42_old_verdict: str | None = None, main_gain_min_pct: float = 0.01, ocean_den_unit: float | None = None, n_cycles: int | None = None, n_days: int | None = None) -> dict:
    """Full-chain pure decision: J + seven headline metrics for each seed and jointly (arithmetic mean of the per-seed gains on the SHARED day blocks),
    3 / 14-day and Bonferroni-97.5 % sensitivity, Holm p, protections, stability, held-out direction + paired CIs, single-seed §5.1 verdicts and the dual verdict."""
    seeds = sorted(int(s) for s in fin); assert seeds == list(S43["seeds"]), f"both seeds required: {seeds}"
    n_c = S43["n_cycles"] if n_cycles is None else int(n_cycles); n_d = S43["n_days"] if n_days is None else int(n_days)
    A = align_two_seeds(per, ARMS, n_c, MT.DEN_UNIT, 2021); ids, days = A["ids"], A["days"]; sse_by = {s: A["by_seed"][s]["sse"] for s in seeds}; ws10_by = {s: A["by_seed"][s]["ws10"] for s in seeds}
    den = n_c * float(MT.DEN_UNIT); w, sd = np.asarray(weights, np.float64), np.asarray(std, np.float64)
    J = {s: {k: MT.score_from_sse(sse_by[s][k].sum(0), den, w, sd) for k in ARMS} for s in seeds}
    gp = {s: {"REAL_vs_META": W.gain_pct(J[s]["REAL_ema"], J[s]["META_ema"]), "REAL_vs_NC": W.gain_pct(J[s]["REAL_ema"], J[s]["nc"]), "META_vs_NC": W.gain_pct(J[s]["META_ema"], J[s]["nc"]),
              "REAL_vs_BG": W.gain_pct(J[s]["REAL_ema"], J[s]["bg"]), "NC_vs_BG": W.gain_pct(J[s]["nc"], J[s]["bg"])} for s in seeds}
    joint_pt = {p: float(np.mean([gp[s][p] for s in seeds])) for p in gp[seeds[0]]}
    res = {L: W.circular_block_resamples(n_d, L, np.random.default_rng(boot["seed"]), boot["n"]) for L in (boot["block_days"], *boot["sensitivity_blocks"])}
    idxs = {L: W.index_sets(days, n_d, res[L]) for L in res}
    # ---- J bootstrap (per seed and joint = mean over the seeds on the same blocks)
    bootj = {}
    for L in idxs:
        ps = {}
        for p, (a_, b_) in PAIRS.items():
            per_seed_series = {s: W.j_gain_series(sse_by[s][a_], sse_by[s][b_], idxs[L], MT.DEN_UNIT, w, sd) for s in seeds}
            ps[p] = _ci_from_series(per_seed_series, joint=True)
        bootj[f"block_{L}d"] = ps
    L0 = boot["block_days"]
    bonf_j = {}
    for p in MAIN:
        per_seed_series = {s: W.j_gain_series(sse_by[s][PAIRS[p][0]], sse_by[s][PAIRS[p][1]], idxs[L0], MT.DEN_UNIT, w, sd) for s in seeds}
        bonf_j[p] = {"per_seed": {s: W.summarize(v, 1.25, 98.75) for s, v in per_seed_series.items()}, "joint": W.summarize(np.mean(np.stack([per_seed_series[s] for s in seeds]), axis=0), 1.25, 98.75)}
    main7 = bootj[f"block_{L0}d"]
    frac = {p: main7[p]["joint"]["frac_le_0"] for p in MAIN}; order = sorted(frac, key=frac.get); holm = {}; prev = 0.0
    for i, p in enumerate(order):
        prev = max(prev, min(1.0, (len(frac) - i) * frac[p])); holm[p] = prev
    # ---- seven headline metrics (two-path checked in W.headline_from_records)
    head = {s: W.headline_from_records(fin[s], per[s], ARMS, n_c, MT.DEN_UNIT, 2021) for s in seeds}
    if any(head[s]["table"]["WS10"]["status"] != "COMPUTED" for s in seeds):
        ws10_complete = False
    head_gains, hrows = {}, []
    for m in W.SEVEN:
        if any(head[s]["table"][m]["status"] != "COMPUTED" for s in seeds):
            continue
        chs = "ws10" if m == "WS10" else head[seeds[0]]["table"][m]["channels"]
        src = {s: (ws10_by[s] if m == "WS10" else sse_by[s]) for s in seeds}
        mg = {"per_seed": {}, "joint": {}}
        for p, (a_, b_) in PAIRS.items():
            per_seed_series = {s: W.metric_gain_series(src[s][a_], src[s][b_], idxs[L0], MT.DEN_UNIT, chs) for s in seeds}
            joint_series = np.mean(np.stack([per_seed_series[s] for s in seeds]), axis=0)
            pt_seed = {s: W.gain_pct(head[s]["table"][m]["rmse"][a_], head[s]["table"][m]["rmse"][b_]) for s in seeds}
            r_ = {"metric": m, "comparison": p, "unit": head[seeds[0]]["table"][m]["unit"], "joint_gain_pct": float(np.mean(list(pt_seed.values()))), "joint_ci95_lo": W.summarize(joint_series)["lo"], "joint_ci95_hi": W.summarize(joint_series)["hi"],
                  "joint_boot_mean": W.summarize(joint_series)["mean"], "joint_frac_le_0": W.summarize(joint_series)["frac_le_0"], "n_boot": int(len(joint_series))}
            for s in seeds:
                r_.update({f"s{s}_gain_pct": pt_seed[s], f"s{s}_ci95_lo": W.summarize(per_seed_series[s])["lo"], f"s{s}_ci95_hi": W.summarize(per_seed_series[s])["hi"]})
            for L in boot["sensitivity_blocks"]:
                ps_ = {s: W.metric_gain_series(src[s][a_], src[s][b_], idxs[L], MT.DEN_UNIT, chs) for s in seeds}
                r_[f"joint_ci95_lo_{L}d"] = W.summarize(np.mean(np.stack([ps_[s] for s in seeds]), axis=0))["lo"]; r_[f"joint_ci95_hi_{L}d"] = W.summarize(np.mean(np.stack([ps_[s] for s in seeds]), axis=0))["hi"]
            if p in MAIN:
                bj = W.summarize(joint_series, 1.25, 98.75); r_["joint_ci_bonferroni_lo"] = bj["lo"]; r_["joint_ci_bonferroni_hi"] = bj["hi"]; r_["joint_ci_bonferroni_level"] = "97.5%"
            hrows.append(r_)
            mg["joint"][p] = {"gain_pct": r_["joint_gain_pct"], "ci95": {"lo": r_["joint_ci95_lo"], "hi": r_["joint_ci95_hi"], "mean": r_["joint_boot_mean"], "frac_le_0": r_["joint_frac_le_0"]},
                              "per_seed": {str(s): {"gain_pct": pt_seed[s], "ci95": W.summarize(per_seed_series[s])} for s in seeds}}
        head_gains[m] = mg
    # ---- protections / stability
    den_ocean_unit = float(MT.den_of_mask(__import__("offgrid_da.research_v2.stats", fromlist=["StaticFields"]).StaticFields().ocean, MT.lat_weights())) if ocean_den_unit is None else float(ocean_den_unit)
    thr = dict(thresholds); thr["_w"] = list(np.asarray(w).tolist()); thr["_sd"] = list(np.asarray(sd).tolist())
    prot = {}
    per_sorted = {s: sorted(per[s], key=lambda r_: r_["sample_id"]) for s in seeds}
    for s in seeds:
        for arm, k_ in (("REAL", "REAL_ema"), ("META", "META_ema")):
            prot[f"{arm}_s{s}"] = protections_one(sse_by[s], fin[s]["physical_rmse_by_channel"], per_sorted[s], k_, thr, den_ocean_unit)
    stab = {}
    for s in seeds:
        hist = [h for h in train_val[s] if h.get("label") != "step0"]
        scores = [h["score"] for h in hist]; best = min(scores); last = scores[-1]; last2 = scores[-2]
        ck_step = fin[s]["checkpoints"]["REAL_ema"].get("best_step", fin[s]["checkpoints"]["REAL_ema"].get("step"))
        d_ = {"best_step": ck_step, "best_score": best, "last_score": last, "last_vs_best_pct": 100.0 * (last - best) / best, "last_interval_improvement_pct": 100.0 * (last2 - last) / last2,
              "raw_final_score": fin[s]["score"]["REAL_raw"], "ema_final_score": last, "raw_vs_ema_final_pct": 100.0 * (fin[s]["score"]["REAL_raw"] - last) / last, "best_is_final": ck_step == X.R1B["max_updates"],
              "history_scores": scores, "history_nc": [h["score_nc"] for h in hist], "train_loss_per_epoch": [e["train_loss_mean"] for e in train_epochs[s]]}
        d_["unstable_flag"] = d_["last_vs_best_pct"] > thresholds["last_vs_best_pct"]; d_["still_improving_flag"] = d_["last_interval_improvement_pct"] >= thresholds["unstable_improvement_pct"]
        stab[f"REAL_s{s}"] = d_
    # ---- held-out (true gid): direction + paired bootstrap (per seed and joint) on the same day blocks
    def _held_boot_series(hd: dict, vname: str, a_: str, b_: str, L: int) -> np.ndarray:
        out = np.empty(len(idxs[L]), dtype=np.float64); res_ = res[L]
        for i, dsel in enumerate(res_):
            sums = {arm: [0.0, 0] for arm in (a_, b_)}
            for d in dsel:
                for arm in sums:
                    r__ = hd["per_day"].get(f"{int(d)}:{vname}:{arm}")
                    if r__:
                        sums[arm][0] += r__["se"]; sums[arm][1] += r__["n"]
            if any(v[1] == 0 for v in sums.values()):
                out[i] = np.nan
            else:
                rm = {arm: math.sqrt(v[0] / v[1]) for arm, v in sums.items()}; out[i] = W.gain_pct(rm[a_], rm[b_])
        return out
    held_out = {}
    for s in seeds:
        hd = held[s]; direc = {}
        for v in ("T2M", "U10", "V10", "MSLP"):
            for lab, key in (("report", "all"), ("station", "station_equal")):
                if lab == "report":
                    rm = {arm: hd["all"][f"{v}:{arm}"]["rmse"] for arm in ("nc", "META_ema", "REAL_ema")}
                else:
                    rm = {arm: hd["station_equal"][f"{v}:{arm}"]["rmse"] for arm in ("nc", "META_ema", "REAL_ema")}
                direc[f"{v}_{lab}_REAL_vs_META_pct"] = W.gain_pct(rm["REAL_ema"], rm["META_ema"]) if all(rm.values()) else None
                direc[f"{v}_{lab}_REAL_vs_NC_pct"] = W.gain_pct(rm["REAL_ema"], rm["nc"]) if all(rm.values()) else None
        hb = {}
        for v in ("T2M", "U10", "V10", "MSLP"):
            hb[v] = {}
            for p, (a_, b_) in (("REAL_vs_META", ("REAL_ema", "META_ema")), ("REAL_vs_NC", ("REAL_ema", "nc"))):
                ser = _held_boot_series(hd, v, a_, b_, L0); ser = ser[np.isfinite(ser)]
                hb[v][p] = W.summarize(ser) if len(ser) else None
        held_out[s] = {"direction": direc, "bootstrap": hb, "n_T2M_records": hd["all"]["T2M:REAL_ema"]["n"], "n_stations_T2M": hd["station_equal"]["T2M:REAL_ema"]["stations"],
                       "n_stations_with_reports": hd.get("n_stations_with_reports"), "roster": hd["roster"], "identity": hd.get("identity", {})}
    held_joint = {}
    for v in ("T2M", "U10", "V10", "MSLP"):
        held_joint[v] = {}
        for p, (a_, b_) in (("REAL_vs_META", ("REAL_ema", "META_ema")), ("REAL_vs_NC", ("REAL_ema", "nc"))):
            ser = np.mean(np.stack([_held_boot_series(held[s], v, a_, b_, L0) for s in seeds]), axis=0); ser = ser[np.isfinite(ser)]
            held_joint[v][p] = W.summarize(ser) if len(ser) else None
    # ---- verdicts
    s42 = 42; s43 = 43
    def _single(s: int) -> tuple[str, dict]:
        d_ = held_out[s]; hb = d_["bootstrap"]
        hdir = d_["direction"]
        s51_h_ok = bool((hdir["T2M_report_REAL_vs_NC_pct"] or 0) >= 0 and (hdir["T2M_station_REAL_vs_NC_pct"] or 0) >= 0)
        s51_h_rev = bool((hb.get("T2M", {}).get("REAL_vs_NC") or {"hi": 0.0})["hi"] >= 0 and (hb.get("T2M", {}).get("REAL_vs_META") or {"hi": 0.0})["hi"] >= 0)
        st_ = stab[f"REAL_s{s}"]; stab_ok = not (st_["unstable_flag"] or st_["still_improving_flag"]); flags = prot[f"REAL_s{s}"]["review_flags"]; hard = prot[f"REAL_s{s}"]["hard_ok"]
        m7 = main7
        return single_seed_verdict(eng_ok=bool(engineering_ok), real_vs_meta_gain=gp[s]["REAL_vs_META"], real_vs_meta_ci_lo=m7["REAL_vs_META"]["per_seed"][s]["lo"], real_vs_nc_gain=gp[s]["REAL_vs_NC"],
                                   real_vs_nc_ci_lo=m7["REAL_vs_NC"]["per_seed"][s]["lo"], clearly_negative=bool(m7["REAL_vs_META"]["per_seed"][s]["hi"] < 0 or m7["REAL_vs_NC"]["per_seed"][s]["hi"] < 0),
                                   hard_ok=hard, heldout_ok=s51_h_ok, heldout_no_clear_reverse=s51_h_rev, stability_ok=stab_ok, review_flags=flags, main_gain_min_pct=main_gain_min_pct)
    v43, d43 = _single(s43); v42, d42 = _single(s42)
    fidelity_ok = bool(all(all(v_ is True for v_ in (fin[s]["selected_records_reproduced_bitwise"] or {}).values() if v_ is not None) and fin[s]["selected_records_reproduced_bitwise"] for s in seeds))
    pass_s51 = {s42: bool(s42_old_verdict == "R1BFIX_PASS_S42"), s43: bool(v43 == "R1BFIX_PASS")}
    per_seed_v = {s: {"REAL_vs_META": gp[s]["REAL_vs_META"], "REAL_vs_NC": gp[s]["REAL_vs_NC"], "pass_s51": pass_s51[s]} for s in seeds}
    joint_v = {p: {"mean": joint_pt[p], "lo": main7[p]["joint"]["lo"]} for p in MAIN}
    stab_ok_all = all(not (v["unstable_flag"] or v["still_improving_flag"]) for k, v in stab.items() if k.startswith("REAL_")); hard_all = all(v["hard_ok"] for k, v in prot.items() if k.startswith("REAL_"))
    strata_ok = not any(v["review_flags"] for k, v in prot.items() if k.startswith("REAL_"))
    held_dir_ok = all(((held_out[s]["direction"]["T2M_report_REAL_vs_META_pct"] or 0) > 0 and (held_out[s]["direction"]["T2M_report_REAL_vs_NC_pct"] or 0) > 0) for s in seeds)
    held_support_ok = all(held_out[s]["n_T2M_records"] > 1000 and held_out[s]["n_stations_T2M"] > 100 for s in seeds)
    s43_main_ok = bool(d43["REAL_vs_META_gain_ge_min"] and d43["REAL_vs_META_ci_lo_positive"] and d43["REAL_vs_NC_positive"] and d43["REAL_vs_NC_ci_lo_positive"] and not d43["clearly_negative"])
    vd, dd = dual_verdict(engineering_ok=bool(engineering_ok), meta_reuse_ok=bool(meta_reuse_ok), ws10_complete=bool(ws10_complete), fidelity_ok=fidelity_ok, per_seed=per_seed_v, joint=joint_v,
                          protections_hard_ok=hard_all, stability_ok=stab_ok_all, strata_ok=strata_ok, heldout_dir_ok=held_dir_ok, heldout_support_ok=held_support_ok, s43_main_gate_ok=s43_main_ok)
    s42_repro = None
    if s42_expected is not None:
        m7e = s42_expected["bootstrap"]["block_7d"]; d_ = {}
        for p in MAIN + ("META_vs_NC", "REAL_vs_BG"):
            if p in m7e:
                for f in ("mean", "lo", "hi", "frac_le_0"):
                    d_[f"{p}:{f}"] = abs(main7[p]["per_seed"][s42][f] - m7e[p][f])
        if "J" in s42_expected:
            for k in ARMS:
                d_[f"J:{k}"] = abs(J[s42][k] - s42_expected["J"][k])
        s42_repro = {"max_abs_diff": 0.0 if not d_ else max(d_.values()), "detail": d_, "ok": bool(not d_ or max(d_.values()) <= 1e-12)}
    return {"ids": ids, "days": days, "J": J, "gains_pct": gp, "joint_gains_pct": joint_pt, "bootstrap": bootj, "bonferroni_97p5": bonf_j, "holm_p": holm, "bootstrap_main": main7,
            "headline": {s: head[s]["table"] for s in seeds}, "headline_gains": head_gains, "headline_rows": hrows, "protections": prot, "stability": stab, "heldout": held_out, "heldout_joint": held_joint,
            "single_seed_s42_recomputed": {"verdict": v42, "criteria": d42}, "single_seed_s43": {"verdict": v43, "criteria": d43}, "dual": {"verdict": vd, "detail": dd},
            "criteria": {"fidelity_ok": fidelity_ok, "final_effects_recorded": True}, "s42_anchor_reproduction": s42_repro}
