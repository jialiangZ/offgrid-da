"""Research V2 · R1b — run root, frozen references, states, budget (plan ``docs/RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md`` §1).

Everything new lives under ``outputs/research_v2_r1b/<UTC-run-id>/`` which physically sits on the HDD array in its own research root
(``/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b``), never inside the D5 data root or the previous ``research_v2_r0_r1a`` root.
The D5 pipeline, the V1.0.1 artefacts, the R0 / R1a / R1a.4 run roots, every published signature and the A0 checkpoints are read-only.

Hard limits (plan §1.3): GPU 2 / 3 only (one card per process, UUID verified, ``cuda:0`` inside the process), ≤ 36 GPU·h for R1b
(B0/B1/B2 audits, smoke, profile, validation and failed retries included), ≤ 4 CPU data workers per task (≤ 8 heavy total),
MemoryHigh ≤ 48 GiB, HDD new concurrent peak ≤ 35 GiB (LRU research cache ≤ 12 GiB counted), NVMe new 0, external downloads 0,
HDD shared baseline ≈ 50 MiB/s (25 MiB/s per process when two run in parallel; measured from actual storage-layer reads).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common as R                     # noqa: F401  (shared helpers: sha256, atomic_json, device_guard, gpu_snapshot, …)

ROOT = R.ROOT
EXP_ID = "research_v2_r1b"
PLAN_PATH = "docs/RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md"
PLAN = {"commit": "94ed52b67bdb85b8fefbc8419f8f0ae580491420", "index_commit": "a1d839ec43aa885f2e2f286ef7d598ffc8479fe2",
        "content_sha256": "ec4f0795cf7315f79b4b4af09b89df085f1310d99984db5059e72ac857f5b108", "research_baseline": "a19391559a82809972fc54d4b67029c68aab6d28",
        "delivery_sha": "a1d839ec43aa885f2e2f286ef7d598ffc8479fe2"}
PREVIOUS_RUN_ID = "20261223T144428Z"                                                                 # R0 / R1a root (A0 bases) — read-only
PREVIOUS_RUN_DIR = R.HDD_RESEARCH_ROOT / PREVIOUS_RUN_ID
R1A4_RUN_DIR = R.HDD_RESEARCH_ROOT / "20261224T131854Z"                                              # R1a.4 root — read-only (era5 shard ledger of 2021)

# ---------------------------------------------------------------------------------------------- the one fixed NC base (plan §1.1)
A0_BEST = {42: {"path": PREVIOUS_RUN_DIR / "r1a/A0_s42/best.pt", "sha256": "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3",
                "score_2021": 0.91462924255695, "t2m_2021": 0.374904055, "per_cycle": PREVIOUS_RUN_DIR / "r1a/A0_s42/per_cycle_val_selected.jsonl"},
           43: {"path": PREVIOUS_RUN_DIR / "r1a/A0_s43/best.pt", "sha256": "5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990",
                "score_2021": 0.91443946472299, "t2m_2021": 0.374877218, "per_cycle": PREVIOUS_RUN_DIR / "r1a/A0_s43/per_cycle_val_selected.jsonl"}}
A0_PARAMS = 4_209_880; A0_TENSORS = 255; A0_STEP = 73060
BG_SCORE_2021 = 1.0048160898638465                                                                     # R1a step-0 record (BG = AIFS +6h background)

# ---------------------------------------------------------------------------------------------- V1.0.1 three-source views (plan §2.2)
V1_FREEZE = R.ROOT / "outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json"
V1_SIGNATURES = {"metar_view": "52f9c8347528604b9394db58215ac79df23ef3edabbc9710a2d429f7160cf196",
                 "aircraft_view": "7c9ddd2304e5d6734f46ca8c851f0ad4338d28be6c74ad79d4a177bf6d297b9b", "drifter_view": "7c9ddd2304e5d6734f46ca8c851f0ad4338d28be6c74ad79d4a177bf6d297b9b",
                 "static_sha256": "42db637869a95a0624867f30b077a5bb8a69ea5d9fbf7489da80a689a43922c9", "split_train_ids": "19d3426333b0bf278726dfff7eb350f243440c591d015dab8dfca18d8fe27496",
                 "split_val_ids": "bc7d361f8b16a2a5357397eebfebe09c1abaada68c4eeecd1e40ff34f8c99744"}
V1_SPLIT_COUNTS = {"train": 4384, "val": 1460}
METAR_HELDOUT_STATIONS = 1137; METAR_CONTEXT_STATIONS = 4748
METAR_ALIAS_EXCLUDED = ["CVRA", "CWZT", "CYGH", "CYIO", "CYVT", "CZCY", "PTPN"]
V1_AIRCRAFT_2021 = {"ok": 1424, "archive_missing": 28, "partial_archive": 8}
SOURCES = ("metar", "aircraft", "drifter")
SOURCE_STATUS = ("ok", "partial_archive", "archive_missing", "empty", "decode_failed")
ACARS_THIN = {"name": "c0_track_10min_50hpa_cap24", "track_minutes": 10, "pband_hpa": 50, "max_per_platform": 24}

# ---------------------------------------------------------------------------------------------- frozen recipe (plan §2.3 / §3.1 / §4)
R1B = {
    "seeds": (42, 43), "modes": ("META", "REAL"),
    "train_cycles": 4384, "val_cycles": 1460, "epochs": 10, "updates_per_epoch": 4384, "max_updates": 43840, "batch_size": 1,
    "lr": 3e-4, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False, "grad_clip": 1.0, "warmup_steps": 500, "lr_floor_fraction": 0.05,
    "ema_decay": 0.999, "validate_every": 4384, "n_validations": 10,
    "model": {"d": 96, "heads": 4, "mlp_hidden": 192, "patch": 2, "radius_km": 1000.0, "K": {"metar": 80, "aircraft": 48, "drifter": 24}, "knn_query_chunk": 256,
              "surface_clamp_hpa": 1050.0, "metar_slots": 6},
    "stats_cycles": {"years": (2018, 2019, 2020), "days": (5, 20), "n": 288},
    "boot": {"n": 5000, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)},
    "heldout_window": {"hours": 1, "latency_min": 30, "age_sensitivity_min": 30},
}
THRESHOLDS = {"real_vs_nc_surface_pct": 0.5, "real_vs_nc_ocean_06_18_wind_pct": 1.0, "group_vs_nc_review_pct": 1.0, "adjacent_level_review": {"n_levels": 3, "pct": 1.0},
              "last_vs_best_pct": 0.3, "unstable_improvement_pct": 0.1, "ci_level": 0.95, "holm_m": 2}
BUDGET = {"gpu_hours_total": 36.0, "cpu_workers": 4, "cpu_workers_total": 8, "memory_high_GiB": 48, "hdd_peak_GiB": 35, "lru_cache_GiB": 12, "nvme_new_GiB": 0,
          "hdd_io_MiB_s": 50, "hdd_io_MiB_s_per_parallel_process": 25, "gpu_indices_allowed": (2, 3), "external_downloads": 0}
STATES = ["B0_PREREGISTERED", "B0_BLOCKED", "B1_DATA_PASS", "B1_BLOCKED", "B2_READY_FOR_TRAINING", "B2_BLOCKED", "B3_META+REAL_s42", "B3_PAIR_s42_VERIFIED", "B3_META+REAL_s43", "B3_PAIR_s43_VERIFIED",
          "B4_H1_DEV_PASS", "B4_MANUAL_REVIEW", "B4_H1_FAIL", "B4_INCONCLUSIVE", "B4_BLOCKED",
          "R1B_H1_DEV_PASS", "R1B_MANUAL_REVIEW", "R1B_H1_FAIL", "R1B_INCONCLUSIVE", "R1B_BLOCKED", "STOPPED",   # §5.2 verdict names (final states)
          "F0_PREREGISTERED", "F0_BLOCKED", "F1_READY_FOR_S42", "F1_BLOCKED", "F1_RESUMED", "F2_REAL_S42_FIX_RUNNING", "F2_REAL_S42_FIX_DONE", "F2_BLOCKED",
          "R1BFIX_PASS_S42", "R1BFIX_INCONCLUSIVE", "R1BFIX_FAIL", "R1BFIX_BLOCKED"]                               # R1b-fix states (plan RESEARCH_V2_R1BFix §1/§5.1; F1_RESUMED: RESUME_PLAN §2.2)
STATES_BEFORE_RESUME = ("PREREGISTERED", "B0_PREREGISTERED", "B0_BLOCKED", "F0_PREREGISTERED", "F0_BLOCKED", "F1_BLOCKED")  # a resumed run never sits in these

# ---------------------------------------------------------------------------------------------- run root (HDD, device-guarded)
HDD_MOUNT = R.HDD_MOUNT
# independent R1b research HDD root; R1b-fix (2026-12-25) sets OFFGRID_DA_R1B_HDD_ROOT to its own root ``…/research_v2_r1b_fix`` so the ledger /
# state / run dir of the repair never touch the original R1b run root (read-only in the fix)
HDD_RESEARCH_ROOT = Path(os.environ["OFFGRID_DA_R1B_HDD_ROOT"]) if os.environ.get("OFFGRID_DA_R1B_HDD_ROOT") else (HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r1b")
RUN_ID = os.environ.get("OFFGRID_DA_R1B_RUN_ID")                                                        # UTC run id fixed at pre-registration (required)
RUN_DIR = HDD_RESEARCH_ROOT / RUN_ID if RUN_ID else None
LOGICAL_ROOT = R.ROOT / "outputs" / HDD_RESEARCH_ROOT.name
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID if RUN_ID else None

# ---------------------------------------------------------------------------------------------- R1b-fix (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md)
R1BFIX = {
    "exp_id": "research_v2_r1b_fix", "plan_path": "docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md", "plan_commit": "d91a6e26464af5faa6f991ace7829b0c3cb1f7c3",
    "plan_content_sha256": "0503b6f4f1e859b1a67dbc283d72ccf4c96df7f193dbb322836b70fb9e2db87d", "plan_index_commit": "852d9847fb3ef5f56b5aa7c188efc82e13982332",
    "baseline": "3870194932b279ab68bbbcbe9ed8f2ff831f641f", "old_r1b_run_id": "20261225T182136Z", "pinned_old_model_commit": "f5a4d4ccb45cf7816225c6a91829d950eb9cd1c9",
    "old_meta_s42_best_sha256": "d10edc7bb7882187b9f0193af2642b276676c0379ffcbf6680cb6fbec984a922", "old_real_s42_best_sha256": "adcd9e5ed881f5568e54279d96d7563094a3a7517bcbde4ce7bc5b563fb32e98",
    "old_meta_s42_score": 0.9130958890252976, "old_real_s42_score": 0.9131365758981561,
    "obs_stats_s42_sha256": "f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2", "obs_stats_ids_sha256": "b2cb39d87de381bccb592b08e825917a267858ea12a10aecf0374cc0391ed9f7",
    "stations_csv_sha256": "74ae9963d276e49bab4a24bba73f7d01191a6b933e239c5e1f80bbcc5825cc87", "n_heldout_list": 1137, "n_context_list": 4748,
    "main_gain_min_pct": 0.01, "boot": {"n": 5000, "seed": 20261223, "block_days": 7, "sensitivity_blocks": (3, 14)},
    "budget_gpu_h": {"F0": 0.2, "F1": 0.3, "F2": 5.0, "F3": 0.5, "total": 6.0}, "hdd_peak_GiB": 5,
    "innovation_contract": "unit_correct_v1",   # d_norm = (y_phys − H(xc_phys) − μ_d)/σ_d; h_norm kept bitwise as the background-condition feature
}
OLD_R1B_HDD_ROOT = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r1b"
OLD_R1B_RUN_DIR = OLD_R1B_HDD_ROOT / R1BFIX["old_r1b_run_id"]                                                  # the original R1b run root — READ-ONLY in the fix

timestamp, utc_stamp, sha256_file, sha256_text, sha256_bytes, sha256_array = R.timestamp, R.utc_stamp, R.sha256_file, R.sha256_text, R.sha256_bytes, R.sha256_array
read_json, atomic_json, git_head, git_dirty = R.read_json, R.atomic_json, R.git_head, R.git_dirty
gpu_snapshot, device_guard, pick_idle_gpu, shared_load_snapshot = R.gpu_snapshot, R.device_guard, R.pick_idle_gpu, R.shared_load_snapshot


def require_run_id() -> str:
    if not RUN_ID:
        raise RuntimeError("OFFGRID_DA_R1B_RUN_ID is not set: every R1b entry needs the UTC run id fixed at pre-registration")
    return RUN_ID


def plan_checks() -> dict:
    """The plan file is the one at ``PLAN.commit`` (content sha) and that commit is an ancestor of HEAD; the delivery SHA is HEAD or an ancestor."""
    p = R.ROOT / PLAN_PATH; sha = R.sha256_file(p) if p.exists() else None
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", PLAN["commit"], "HEAD"], cwd=R.ROOT).returncode == 0
    head = git_head()
    return {"path": PLAN_PATH, "content_sha256": sha, "content_sha256_ok": sha == PLAN["content_sha256"], "plan_commit": PLAN["commit"], "commit_is_ancestor_of_HEAD": anc,
            "git_head": head, "delivery_sha": PLAN["delivery_sha"], "head_is_delivery_or_descendant": head is not None and (
                head == PLAN["delivery_sha"] or subprocess.run(["git", "merge-base", "--is-ancestor", PLAN["delivery_sha"], "HEAD"], cwd=R.ROOT).returncode == 0),
            "ok": bool(p.exists() and sha == PLAN["content_sha256"] and anc)}


def ensure_run_root(create: bool = True) -> dict:
    """Create (once) the independent HDD research root and the logical ``outputs/research_v2_r1b`` symlink; refuse any path that is not
    on the HDD device or that would land inside the D5 data root or the previous research root."""
    from ...dataset_v1.storage import assert_hdd_mounted, StorageError
    assert_hdd_mounted(); require_run_id()
    for forbidden in ("dataset_v2_plan_e", "research_v2_r0_r1a"):
        if forbidden in str(HDD_RESEARCH_ROOT):
            raise StorageError(f"the R1b research root must not live inside {forbidden}")
    if create:
        HDD_RESEARCH_ROOT.mkdir(parents=True, exist_ok=True)
        for d in ("prereg", "b1", "b2", "b3", "b4", "ledger", "logs", "tables", "cache"):
            (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
        if not LOGICAL_ROOT.exists() and not LOGICAL_ROOT.is_symlink():
            os.symlink(HDD_RESEARCH_ROOT, LOGICAL_ROOT)
    if LOGICAL_ROOT.resolve() != HDD_RESEARCH_ROOT.resolve():
        raise StorageError(f"{LOGICAL_ROOT} resolves to {LOGICAL_ROOT.resolve()} — expected {HDD_RESEARCH_ROOT}")
    marker = HDD_RESEARCH_ROOT / ".storage_device"; d = R.device_of(HDD_RESEARCH_ROOT)
    if create and not marker.exists():
        atomic_json(marker, {"root": str(HDD_RESEARCH_ROOT), **d, "written": timestamp(), "git_head": git_head(), "plan": PLAN_PATH, "plan_commit": PLAN["commit"]})
    m = read_json(marker) if marker.exists() else None
    if m and m.get("st_dev") != d.get("st_dev"):
        raise StorageError(f"R1b research root device {d.get('st_dev')} != marker {m.get('st_dev')}")
    st = os.statvfs(str(HDD_RESEARCH_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "resolved": str(RUN_DIR.resolve()), "device": d,
            "hdd_free_TiB": round(st.f_bavail * st.f_frsize / 2 ** 40, 3), "mode": oct(RUN_DIR.stat().st_mode & 0o777) if RUN_DIR.exists() else None}


# ---------------------------------------------------------------------------------------------- ledger (GPU·h, bytes, notes) — R1b's own, never the D5 / R0 ledgers
def ledger_add(event: str, **kw) -> dict:
    require_run_id(); e = {"at": timestamp(), "event": event, "git_head": git_head(), "pid": os.getpid(), **kw}
    (RUN_DIR / "ledger").mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "ledger/events.jsonl").open("a") as f:
        f.write(json.dumps(e, default=R._json_default, ensure_ascii=False) + "\n")
    return e


def ledger_events() -> list[dict]:
    p = RUN_DIR / "ledger/events.jsonl" if RUN_DIR else None
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p and p.exists() else []


def gpu_hours_used(stage: str | None = None) -> float:
    ev = ledger_events()
    if stage:
        ev = [e for e in ev if str(e.get("stage", "")).startswith(stage)]
    return sum(float(e.get("gpu_seconds", 0) or 0) for e in ev) / 3600


def budget_snapshot() -> dict:
    used = gpu_hours_used()
    on_disk = R.on_disk_bytes(RUN_DIR) if RUN_DIR and RUN_DIR.exists() else 0
    cache = R.on_disk_bytes(RUN_DIR / "cache") if RUN_DIR and (RUN_DIR / "cache").exists() else 0
    return {"gpu_hours_used": round(used, 4), "gpu_limit_hours": BUDGET["gpu_hours_total"], "hdd_on_disk_GiB": round(on_disk / 2 ** 30, 3), "hdd_peak_limit_GiB": BUDGET["hdd_peak_GiB"],
            "lru_cache_GiB": round(cache / 2 ** 30, 3), "lru_cache_limit_GiB": BUDGET["lru_cache_GiB"], "nvme_new_GiB": 0.0, "n_events": len(ledger_events())}


def check_gpu_budget(planned_gpu_seconds: float) -> dict:
    b = budget_snapshot()
    if (b["gpu_hours_used"] * 3600 + planned_gpu_seconds) / 3600 > b["gpu_limit_hours"]:
        raise PermissionError(f"GPU budget stop (R1b): {b['gpu_hours_used']} h used + {planned_gpu_seconds / 3600:.2f} h planned > {b['gpu_limit_hours']} h")
    return b


def ai_assist_log(date: str, artifact: str, assistance: str, verification: str) -> dict:
    rec = {"date": date, "artifact_or_commit": artifact, "assistance": assistance, "independent_or_manual_verification": verification}
    with (RUN_DIR / "ledger/ai_assist.jsonl").open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------------------------------------- research code signature (bound into every run / checkpoint)
R1B_CODE_FILES = sorted((R.ROOT / "src/offgrid_da/research_v2/r1b").glob("*.py")) + sorted((R.ROOT / "scripts").glob("research_v2_r1b_*.py"))


def research_code_sha256() -> dict:
    files = {str(p.relative_to(R.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in R1B_CODE_FILES if p.exists()}
    h = hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest()
    return {"files": files, "sha256": h}


# ---------------------------------------------------------------------------------------------- STOP / BLOCKED (R1b run dir only)
def stop_requested() -> bool:
    return RUN_DIR is not None and (RUN_DIR / "STOP").exists()


def blocked() -> str | None:
    if RUN_DIR is None:
        return None
    for p in sorted(RUN_DIR.glob("BLOCKED*")):
        if p.is_file():
            return p.name
    return None


def mark_blocked(name: str, reason: str) -> None:
    (RUN_DIR / name).write_text(f"{timestamp()} {reason}\n"); ledger_add("note", stage="blocked", name=name, reason=reason[:500])


def state_file() -> Path:
    return RUN_DIR / "state.json"


def read_state() -> dict:
    return read_json(state_file()) if state_file().exists() else {"state": "PREREGISTERED", "history": []}


def set_state(new: str, **kw) -> dict:
    if new not in STATES:
        raise ValueError(f"unknown state {new!r}")
    st = read_state(); st["history"].append({"state": st.get("state"), "at": timestamp(), "git_head": git_head()})
    st.update(state=new, at=timestamp(), git_head=git_head(), **kw); atomic_json(state_file(), st)
    ledger_add("note", stage="state", state=new)
    return st


def ids_sha(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def disk_read_bytes() -> int:
    """Bytes this process actually fetched from the storage layer (``/proc/self/io`` read_bytes) — cache hits are not counted."""
    try:
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


# ---------------------------------------------------------------------------------------------- R1b-fix resume (docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md §1–§2)
# Run-scoped supplement: the ORIGINAL F1 resource gate (F0+F1 ≤ 0.5 h) was exhausted by harness crashes and is NOT relaxed retroactively
# (the historical state F1_BLOCKED / BLOCKED_RESOURCE stays in the history).  The resume adds ONE bounded allowance per stage, re-verified
# fail-closed by every entry (audit / train / score), and never changes any scientific gate, threshold or frozen reference.
RESUME = {
    "plan_path": "docs/RESEARCH_V2_R1BFix_RESUME_PLAN.md", "plan_commit": "a752e968c1423305d731936d5c669cba32c1e928",
    "plan_content_sha256": "5b1469362d2af4177178826d385e7b59c2c665492c3550c4665e0fc7a6a8c0b1", "baseline": "26361ed2d3f29fbc84e25bd130f3afa155a6cc01",
    "delivery_sha": "e9c710e1affa09b71e86ceb67ca137f8e136ded0", "research_decision_at": "2026-12-25 19:00 HKT",
    "budget_gpu_seconds": {"F1": 720.0, "F2": 17100.0, "F3": 1800.0, "total": 21600.0},                     # new F1 ≤ 0.20 h, F2 ≤ 4.75 h, F3 ≤ 0.50 h, cumulative ≤ 6 h
    "reserve_seconds": {"F2_safe_exit": 300.0, "F3_safe_exit": 120.0},                                         # kept free for checkpoint / evidence writes before a budget stop
    "state_resumed": "F1_RESUMED", "allowed_from_state": "F1_BLOCKED", "allowed_block": "BLOCKED_RESOURCE", "dir": "resume_01", "authorization_file": "resume_authorization.json",
    "max_engineering_fixes_before_F1_gate": 2, "accounting": "GPU seconds = whole GPU-process wall clock (launch → exit), one ledger event per process (stage F1-/F2-/F3- prefixed); CPU-only processes ledger gpu_seconds 0",
}


# ---------------------------------------------------------------------------------------------- final resume (docs/RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md — resume_02)
# The LAST authorised continuation: finishes the remaining F1 acceptance, then REAL s42 + F3.  Only the resource allocation, the recovery
# authorisation and the minimal CUDA-hang fix change; every scientific / data / reuse / scoring / stopping condition is inherited.
RESUME2 = {
    "resume_id": "resume_02", "plan_path": "docs/RESEARCH_V2_R1BFix_FINAL_RESUME_PLAN.md", "plan_commit": "d84f505a4b3ffa1a011c3584fe788d48e2befabf",
    "plan_content_sha256": "f3cc4eac93cc67e81f15ac75122cefcd63f130e50ce8d77a7de91bd0ae8e1cad", "baseline": "d4e40924816e5a9e41e7543186565e39431c849a", "user_approval_at": "2026-12-25 22:57 HKT",
    "f1_remaining_from_authorization": 900.0, "f2_cap": 16200.0, "f3_cap": 1800.0, "total_cap": 21600.0,       # F1: cumulative resumed cap = resume_01 exact used + 900 (never reset); F2 ≤ 4.5 h; F3 ≤ 0.5 h
    "dir": "resume_02", "allowed_from_state": "F1_BLOCKED", "allowed_block": "BLOCKED_RESOURCE", "block_text_marker": "resumed F1 stopped",
    "engineering_fixes_authorised": 1, "engineering_fix_record": "engineering_fix_3.json",                                      # the third fix: the CUDA hang only
    "not_authorised": ["a fourth engineering fix", "another continuation", "A0 retraining", "model / loss / data / KNN change", "seed 43", "R2", "sealed-year numerics", "2024+", "relaxing any gate"],
}


# ---------------------------------------------------------------------------------------------- GPU-only closeout (docs/RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md — resume_03)
# The authorised minimal closeout of the F1 gate: the standalone bench's two missing cost inputs (engineering fix #4), the F1 evidence that
# already passed re-used, then REAL s42 from the original init + F3 in one go.  Only the recovery authorisation changes: the caps are
# INHERITED from the rev4 authorisation verbatim (F1 = resume_01 used + 900 s counted from the FIRST authorisation — never reset; F2 16,200 /
# F3 1,800 / total 21,600 s); every scientific / data / reuse / scoring / stopping condition is inherited.  One rev5 authorisation, two states:
# ``diagnostic`` (the F1 bench only, on the pinned GPU, before the formal consistency gate of the changed tree — no PASS claim, no ready
# certificate, no F2 / F3) and ``formal`` (the PASS record with the pinned-GPU bench evidence bound in; close / F2 / F3 require it).
RESUME3 = {
    "resume_id": "resume_03", "plan_path": "docs/RESEARCH_V2_R1BFix_GPU_FINAL_EXECUTION_PLAN.md", "plan_commit": "be5b53a03bacbdde2870e9bfa5c95a7e560cb6b1",
    "plan_content_sha256": "bae48de5e41d74d282aa291bb5ef15c5f105ee7da159177ba82b53a35d99333c", "plan_index_commit": "fbf4fb0f3bcea5f0187d79060f12a3e4e524778a",
    "stop_baseline": "d08d147fda108326844bad3a8856027d8a687d2c", "rules_baseline": "c01b80cf584ece7746a1731e8b222b79db63c306", "user_approval_at": "2026-12-26 02:04 HKT",
    "dir": "resume_03", "allowed_from_state": "F1_BLOCKED", "allowed_block": "BLOCKED_F1", "block_text_marker": "projection has no F3 per-cycle cost input",
    "engineering_fix_record": "engineering_fix_4.json", "modes": ("diagnostic", "formal"),
    "not_authorised": ["any engineering fix beyond #4 (the bench cost inputs + this wiring)", "a new acceptance / preflight / smoke layer", "model / loss / data / scoring / gate / Skill change",
                       "seed 43", "R2", "AIFS forecast / cycling", "reading 2008–2017 / 2022 / 2023 numerics", "2024+", "resetting or raising any counter / cap", "relaxing any scientific gate"],
}


# ---------------------------------------------------------------------------------------------- rev6 — decision-only closeout (docs/RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md)
# The LAST step of the single-seed quick-check: the pre-registered verdict (``research_v2_r1b_fix_score.py decide``) on the EXISTING F3 scoring.
# Authorised: the one stratum-index repair inside ``decide()`` (the resume_03 stop) and the rev6 binding wiring.  Nothing else changes: zero GPU
# seconds, no re-training, no re-scoring, no model / loss / sample / KNN / statistics / seed / formula / threshold change, no new experiment.
# The rev5 authorisation, the original F1 certificate, the F2 weights / history and the F3 final records stay the historical facts they are
# (SHA-bound, read-only); rev6 only INHERITS them for the CPU statistics and binds the new PASS record of the repaired tree.
RESUME6 = {
    "resume_id": "resume_06", "plan_path": "docs/RESEARCH_V2_R1BFix_REV6_DECISION_CLOSEOUT_PLAN.md", "plan_commit": "d7b072f6d966c0b2980d91c2e83e290616a2ba6d",
    "plan_content_sha256": "cfb37ed4d9351f3a8eccf206819964c1ed90ef5792bc14abe902a36b0b2661bb", "plan_index_commit": "4a58306521019d3195848861c822230b156ce612",
    "stop_baseline": "2ed18f09770c2fae89e4df98dafb58a84a0e3a99", "executing_commit_rev5": "1fe549abe516ae0b6a1bf4f581bbfc8058def298", "user_approval_at": "2026-12-26 09:21 HKT",
    "dir": "resume_06", "allowed_from_state": "F2_REAL_S42_FIX_DONE", "allowed_block": "BLOCKED_F3", "block_text_markers": ("line 272", "IndexError"),
    "scope": "decision_only", "allowed_entry": "scripts/research_v2_r1b_fix_score.py decide (CPU; CUDA hidden)", "fix_record": "engineering_fix_5.json",
    "manifest_expectations": {"f2/REAL_s42_fix/best.pt": "37be17c8ac96945bf036fa1e9c50b5cd4626434c1071d2c145c7f6405a1c3c61",
                              "f3/final_s42.jsonl": "3e748c285bc5a93178a998ecd8aa2dd5f516ac708ce5e4d10e4cc22aaef1974f"},   # the plan's §3 SHA anchors (MANIFEST of resume_03)
    "not_authorised": ["any GPU work (final / train / bench / smoke / replay / GPU debugging)", "re-training or re-scoring", "model / loss / sample / KNN / statistics / seed change",
                       "scoring-formula / denominator / bootstrap / threshold change", "another fix beyond the L272 index", "a new experiment", "seed 43", "R2", "AIFS forecast / cycling",
                       "reading 2008–2017 / 2022 / 2023 numerics", "2024+", "unsealing", "resetting or raising any counter / cap"],
}


def gpu_seconds_used(stage: str | None = None, since: str | None = None) -> float:
    """Exact sum of the ledgered GPU seconds (never rounded).  ``stage``: stage prefix; ``since``: only events stamped after this ISO time (= the resumed run)."""
    ev = ledger_events()
    if stage:
        ev = [e for e in ev if str(e.get("stage", "")).startswith(stage)]
    if since:
        ev = [e for e in ev if str(e.get("at", "")) > since]
    return float(sum(float(e.get("gpu_seconds", 0) or 0) for e in ev))


def resume_plan_checks() -> dict:
    """The resume plan file is the one at ``RESUME.plan_commit`` (content sha) and that commit and the baseline are ancestors of HEAD."""
    p = R.ROOT / RESUME["plan_path"]; sha = R.sha256_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=R.ROOT).returncode == 0  # noqa: E731
    return {"path": RESUME["plan_path"], "content_sha256": sha, "content_sha256_ok": sha == RESUME["plan_content_sha256"], "plan_commit": RESUME["plan_commit"],
            "plan_commit_is_ancestor": anc(RESUME["plan_commit"]), "baseline": RESUME["baseline"], "baseline_is_ancestor": anc(RESUME["baseline"]), "git_head": git_head(),
            "ok": bool(sha == RESUME["plan_content_sha256"] and anc(RESUME["plan_commit"]) and anc(RESUME["baseline"]))}


def research_code_dirty() -> bool:
    """True when any file the resumed run EXECUTES (the r1b package + the r1b scripts = exactly ``research_code_sha256``'s file set) has
    uncommitted or untracked changes — a resumed run only executes a committed, authorized tree.  Unrelated in-progress edits elsewhere in the
    shared clone (other scripts, the consistency tooling) are not part of the executed tree and are bound by their own records."""
    files = sorted(str(p.relative_to(R.ROOT)) for p in R1B_CODE_FILES)
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--", *files], cwd=R.ROOT, text=True)
    except Exception:  # noqa: BLE001
        return True
    return bool(out.strip())


def resume2_plan_checks() -> dict:
    """The final-resume plan file is the one at ``RESUME2.plan_commit`` (content sha) and that commit and the baseline are ancestors of HEAD."""
    p = R.ROOT / RESUME2["plan_path"]; sha = R.sha256_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=R.ROOT).returncode == 0  # noqa: E731
    return {"path": RESUME2["plan_path"], "content_sha256": sha, "content_sha256_ok": sha == RESUME2["plan_content_sha256"], "plan_commit": RESUME2["plan_commit"],
            "plan_commit_is_ancestor": anc(RESUME2["plan_commit"]), "baseline": RESUME2["baseline"], "baseline_is_ancestor": anc(RESUME2["baseline"]),
            "ok": bool(sha == RESUME2["plan_content_sha256"] and anc(RESUME2["plan_commit"]) and anc(RESUME2["baseline"]))}


def resume_authorization_path() -> Path:
    return RUN_DIR / RESUME["authorization_file"]


def resume3_plan_checks() -> dict:
    """The resume_03 plan file is the one at ``RESUME3.plan_commit`` (content sha); the plan, its index commit, the stop baseline and the rules baseline are ancestors of HEAD."""
    p = R.ROOT / RESUME3["plan_path"]; sha = R.sha256_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=R.ROOT).returncode == 0  # noqa: E731
    return {"path": RESUME3["plan_path"], "content_sha256": sha, "content_sha256_ok": sha == RESUME3["plan_content_sha256"], "plan_commit": RESUME3["plan_commit"],
            "plan_commit_is_ancestor": anc(RESUME3["plan_commit"]), "plan_index_commit_is_ancestor": anc(RESUME3["plan_index_commit"]), "stop_baseline": RESUME3["stop_baseline"],
            "stop_baseline_is_ancestor": anc(RESUME3["stop_baseline"]), "rules_baseline": RESUME3["rules_baseline"], "rules_baseline_is_ancestor": anc(RESUME3["rules_baseline"]),
            "ok": bool(sha == RESUME3["plan_content_sha256"] and anc(RESUME3["plan_commit"]) and anc(RESUME3["plan_index_commit"]) and anc(RESUME3["stop_baseline"]) and anc(RESUME3["rules_baseline"]))}


def resume3_checks(a: dict, used_f1_since: float, cons: dict, run_dir: Path) -> dict:
    """resume_03 (GPU_FINAL_EXECUTION_PLAN §2.1): the caps are the rev4 caps verbatim (the F1 counter is never reset — used since the FIRST
    authorisation ≥ resume_02's exact used at its stop, F1 cap = resume_01 used + 900, F2 / F3 / total unchanged), the resume_02 block + evidence are
    archived (not deleted), engineering fix #4's record is bound by sha, the state is one of the two known modes, and ``diagnostic`` never carries
    a consistency PASS claim (the formal gate has not run on the changed tree yet)."""
    r3 = a.get("resume_03", {}); caps = a.get("caps", {}); rev4 = r3.get("rev4_caps", {}); mode = a.get("mode", "formal")
    try:
        f1_cap = float(caps.get("F1")); r1_used = float(a.get("resume_02", {}).get("resume_01_used_seconds_at_stop"))
        inherited = abs(f1_cap - float(rev4.get("F1"))) <= 1e-6 and all(abs(float(caps.get(k)) - float(rev4.get(k))) <= 1e-6 and abs(float(caps.get(k)) - RESUME2[v]) <= 1e-6 for k, v in (("F2", "f2_cap"), ("F3", "f3_cap"), ("total", "total_cap")))
        counter = r3.get("resume_02_used_seconds_at_stop") is not None and used_f1_since >= float(r3["resume_02_used_seconds_at_stop"]) - 1e-6 and abs(f1_cap - r1_used - RESUME2["f1_remaining_from_authorization"]) <= 1e-6
    except (TypeError, ValueError, KeyError):
        inherited = False; counter = False
    archived = run_dir / RESUME3["dir"]
    return {"resume3_plan": resume3_plan_checks()["ok"],
            "resume3_caps_inherited_from_rev4": inherited,
            "resume3_f1_counter_inherited_never_reset": bool(inherited and counter),
            "resume3_resume_02_block_archived_not_deleted": (archived / "BLOCKED_F1.archived").exists() and not (run_dir / RESUME3["allowed_block"]).exists() and (archived / "resume_02_evidence.json").exists(),
            "resume3_engineering_fix_4_record_bound": bool(r3.get("engineering_fix_4_sha256")) and (archived / RESUME3["engineering_fix_record"]).exists() and R.sha256_file(archived / RESUME3["engineering_fix_record"]) == r3.get("engineering_fix_4_sha256"),
            "resume3_authorization_mode_known": mode in ("formal",) + RESUME3["modes"],
            "resume3_diagnostic_makes_no_pass_claim": (mode != "diagnostic") or not cons}


def require_formal_authorization(auth: dict, what: str) -> None:
    """resume_03: a ``diagnostic`` authorisation (the F1 bench on the pinned GPU before the formal gate) never authorises close / F2 / F3."""
    if auth.get("mode", "formal") != "formal":
        raise PermissionError(f"{what} requires the formal authorisation mode — found {auth.get('mode')!r} (diagnostic = the F1 bench only: no PASS claim, no ready certificate)")


def resume6_plan_checks() -> dict:
    """The rev6 plan file is the one at ``RESUME6.plan_commit`` (content sha); the plan, its index commit and the stop baseline are ancestors of HEAD."""
    p = R.ROOT / RESUME6["plan_path"]; sha = R.sha256_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=R.ROOT).returncode == 0  # noqa: E731
    return {"path": RESUME6["plan_path"], "content_sha256": sha, "content_sha256_ok": sha == RESUME6["plan_content_sha256"], "plan_commit": RESUME6["plan_commit"],
            "plan_commit_is_ancestor": anc(RESUME6["plan_commit"]), "plan_index_commit_is_ancestor": anc(RESUME6["plan_index_commit"]), "stop_baseline": RESUME6["stop_baseline"],
            "stop_baseline_is_ancestor": anc(RESUME6["stop_baseline"]),
            "ok": bool(sha == RESUME6["plan_content_sha256"] and anc(RESUME6["plan_commit"]) and anc(RESUME6["plan_index_commit"]) and anc(RESUME6["stop_baseline"]))}


def resume6_checks(a: dict, run_dir: Path, used_total_now: float | None = None) -> dict:
    """rev6 (REV6_DECISION_CLOSEOUT_PLAN §3): the caps are rev5's verbatim (F1 cap = resume_01 used + 900; F2 / F3 / total unchanged), the scope is
    decision-only under the formal mode, the BLOCKED_F3 of the L272 stop is archived (not deleted) and carries that exact error, the rev5
    authorisation and the ORIGINAL F1 certificate are preserved byte-for-byte, and NOT ONE GPU SECOND was added after the authorisation
    (the ledgered total must still equal the total recorded at rev6)."""
    r6 = a.get("resume_06", {}); d6 = run_dir / RESUME6["dir"]; caps = a.get("caps", {}); inh = r6.get("caps_inherited", {}); blk = d6 / "BLOCKED_F3.archived"
    try:
        caps_ok = bool(inh) and all(abs(float(caps.get(k)) - float(inh.get(k))) <= 1e-6 for k in ("F1", "F2", "F3", "total")) \
            and abs(float(caps.get("F1")) - float(a.get("resume_02", {}).get("resume_01_used_seconds_at_stop")) - RESUME2["f1_remaining_from_authorization"]) <= 1e-6
    except (TypeError, ValueError, KeyError):
        caps_ok = False
    spent = r6.get("spent_seconds_at_rev6", {})
    try:
        no_gpu = float(r6.get("gpu_seconds_added_by_rev6", -1.0)) == 0.0 and spent and abs(float(spent.get("total")) - (gpu_seconds_used() if used_total_now is None else used_total_now)) <= 1e-6
    except (TypeError, ValueError):
        no_gpu = False
    return {"resume6_plan": resume6_plan_checks()["ok"],
            "resume6_caps_inherited_from_rev5": caps_ok,
            "resume6_scope_decision_only_formal": a.get("scope") == RESUME6["scope"] and a.get("mode") == "formal",
            "resume6_block_f3_archived_not_deleted": blk.exists() and not (run_dir / RESUME6["allowed_block"]).exists() and all(m in blk.read_text() for m in RESUME6["block_text_markers"]),
            "resume6_rev5_authorisation_archived": bool(r6.get("rev5_authorization_sha256")) and (d6 / "authorization_resume_03_rev5_formal.json").exists() and R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json") == r6.get("rev5_authorization_sha256"),
            "resume6_original_ready_preserved": bool(r6.get("rev5_ready_sha256")) and (d6 / "ready_rev5_original.json").exists() and (run_dir / "f1/ready.json").exists()
                                            and R.sha256_file(d6 / "ready_rev5_original.json") == r6.get("rev5_ready_sha256") == R.sha256_file(run_dir / "f1/ready.json"),
            "resume6_no_gpu_seconds_added": no_gpu,
            "resume6_fix_5_record_bound": bool(r6.get("fix_5_sha256")) and (d6 / RESUME6["fix_record"]).exists() and R.sha256_file(d6 / RESUME6["fix_record"]) == r6.get("fix_5_sha256")}


def refuse_decision_scope(auth: dict, what: str) -> None:
    """rev6 (decision-only closeout): the authorisation never allows GPU work — ``final`` / train / bench / smoke / replay are refused here, fail-closed."""
    if auth.get("scope") == RESUME6["scope"] or auth.get("resume_id") == RESUME6["resume_id"]:
        raise PermissionError(f"{what} is not authorised under {auth.get('resume_id')} (decision-only closeout: CPU statistics on the EXISTING F3 scoring; zero GPU seconds)")


def ready_binding_rev6(auth: dict) -> tuple[bool, dict]:
    """rev6 successor binding of the F1 certificate (REV6_DECISION_CLOSEOUT_PLAN §3): the ORIGINAL ``f1/ready.json`` stays the rev5 certificate —
    it is verified against the archived rev5 authorisation (sha) and its evidence SHAs against the files on disk; then rev6 is verified against the
    same evidence (its ``historical_evidence.files``) and against this very authorisation file.  Nothing is re-run or re-bound as a new fact: the
    returned flag is a verification result, never an assignment."""
    d6 = RUN_DIR / RESUME6["dir"]; r6 = auth.get("resume_06", {}); rp = RUN_DIR / "f1/ready.json"
    orig = read_json(rp) if rp.exists() else {}; orig_sha = R.sha256_file(rp) if rp.exists() else None
    ev_ok = bool(orig.get("ok")) and bool(orig.get("evidence_sha256")) and all((RUN_DIR / "f1" / n).exists() and R.sha256_file(RUN_DIR / "f1" / n) == s for n, s in orig["evidence_sha256"].items())
    rev5_ok = bool(orig_sha) and orig.get("resume_authorization_sha256") == r6.get("rev5_authorization_sha256") == R.sha256_file(d6 / "authorization_resume_03_rev5_formal.json") and r6.get("rev5_ready_sha256") == orig_sha
    files = auth.get("historical_evidence", {}).get("files", {})
    rev6_ok = bool(files) and all((RUN_DIR / rel).exists() and R.sha256_file(RUN_DIR / rel) == s for rel, s in files.items() if rel.startswith(("f1/", "f2/", "f3/")))
    bound = bool(rev5_ok and ev_ok and rev6_ok and auth.get("resume_id") == RESUME6["resume_id"] and auth.get("mode") == "formal" and auth.get("scope") == RESUME6["scope"])
    return bound, {"original_ready_sha256": orig_sha, "original_ready_bound_to_rev5_authorisation": rev5_ok, "original_evidence_files_unchanged": ev_ok, "rev6_bound_to_the_same_evidence": rev6_ok,
                   "inherited_not_rerun": True, "note": "F1 was closed under rev5 (18/18); rev6 verifies that certificate and its evidence, it does not re-issue them"}


def resume_authorization(require: bool = True) -> dict | None:
    """Load and verify the run-scoped resume authorization (RESUME_PLAN §2.2) — fail-closed.  It binds: the run id, the experiment id, both plans
    (original + supplement: path, commit, content sha), the baseline, the executing research code (sha of the committed tree), every historical
    evidence file (sha) and the append-only ledger prefix (event count + sha), the exact historical GPU seconds, the per-stage remaining seconds,
    the user approval and the ONE allowed recovery (F1_BLOCKED / BLOCKED_RESOURCE → F1_RESUMED).  Any mismatch → PermissionError."""
    if RUN_DIR is None:
        raise PermissionError("OFFGRID_DA_R1B_RUN_ID is not set")
    p = resume_authorization_path()
    if not p.exists():
        if require:
            raise PermissionError(f"no resume authorization ({p}): the F1 resource block is still in force")
        return None
    a = read_json(p); chk = {}
    chk["run_id"] = a.get("run_id") == RUN_ID
    chk["experiment_id"] = a.get("experiment_id") == R1BFIX["exp_id"]
    pc = resume_plan_checks(); chk["resume_plan"] = pc["ok"]; chk["original_plan"] = plan_checks()["ok"]
    chk["git_head_descends_from_authorization"] = bool(a.get("code", {}).get("git_head")) and subprocess.run(["git", "merge-base", "--is-ancestor", a["code"]["git_head"], "HEAD"], cwd=R.ROOT).returncode == 0
    chk["research_code_sha256"] = a.get("code", {}).get("research_code_sha256") == research_code_sha256()["sha256"]
    chk["research_code_committed"] = not research_code_dirty()
    hist = a.get("historical_evidence", {}); bad = []
    for rel, sha in hist.get("files", {}).items():
        q = RUN_DIR / rel
        if not q.exists() or R.sha256_file(q) != sha:
            bad.append(rel)
    chk["historical_evidence_files_unchanged"] = not bad
    lines = (RUN_DIR / "ledger/events.jsonl").read_text().splitlines() if (RUN_DIR / "ledger/events.jsonl").exists() else []
    n = hist.get("ledger_n_events")
    chk["ledger_prefix_unchanged"] = isinstance(n, int) and len(lines) >= n and R.sha256_text("\n".join(lines[:n])) == hist.get("ledger_prefix_sha256")
    chk["historical_block_archived_not_deleted"] = (RUN_DIR / RESUME["dir"] / "BLOCKED_RESOURCE.archived").exists() and not (RUN_DIR / RESUME["allowed_block"]).exists()
    chk["state_after_resume"] = read_state().get("state") not in STATES_BEFORE_RESUME
    cons = a.get("consistency") or {}; rp = R.ROOT / cons.get("record", "__none__") if cons.get("record") else None
    chk["accounting_boundary_at_first_authorization"] = bool(isinstance(a.get("accounting_since"), str)) and (int(a.get("revision", 1)) == 1 or a.get("accounting_since") == a.get("authorized_at") or a.get("accounting_since") < a.get("authorized_at"))
    if a.get("resume_id") == RESUME2["resume_id"]:
        # resume_02 (FINAL_RESUME_PLAN §1): the F1 counter is NEVER reset — the cap is resume_01's exact used + 900 s counted from the FIRST
        # authorization's boundary; the resume_01 authorisations / block / evidence are archived, not rewritten; the v3 record is bound.
        r2 = a.get("resume_02", {}); caps = a.get("caps", {})
        used_f1_since_r1 = gpu_seconds_used("F1", since=a.get("accounting_since"))
        chk["resume2_plan"] = resume2_plan_checks()["ok"]
        chk["resume2_f1_counter_continuity"] = bool(r2.get("resume_01_used_seconds_at_stop") is not None and used_f1_since_r1 >= float(r2["resume_01_used_seconds_at_stop"]) - 1e-6
                                                    and abs(float(caps.get("F1", 0)) - float(r2["resume_01_used_seconds_at_stop"]) - RESUME2["f1_remaining_from_authorization"]) <= 1e-6)
        chk["resume2_caps"] = bool(abs(float(caps.get("F2", 0)) - RESUME2["f2_cap"]) <= 1e-6 and abs(float(caps.get("F3", 0)) - RESUME2["f3_cap"]) <= 1e-6 and abs(float(caps.get("total", 0)) - RESUME2["total_cap"]) <= 1e-6)
        chk["resume2_resume_01_archived"] = (RUN_DIR / RESUME2["dir"] / "BLOCKED_RESOURCE.archived").exists() and (RUN_DIR / RESUME2["dir"] / "resume_01_evidence.json").exists()
        chk["resume2_engineering_fix_3_record_bound"] = bool(r2.get("engineering_fix_3_sha256")) and (RUN_DIR / RESUME2["dir"] / RESUME2["engineering_fix_record"]).exists() \
            and R.sha256_file(RUN_DIR / RESUME2["dir"] / RESUME2["engineering_fix_record"]) == r2.get("engineering_fix_3_sha256")
    if a.get("resume_id") == RESUME3["resume_id"]:
        # resume_03 (GPU_FINAL_EXECUTION_PLAN §2.1): caps inherited from rev4 verbatim, F1 counter never reset, resume_02 archived, fix #4 bound,
        # two states of the one rev5 authorisation — diagnostic (F1 bench only, no PASS claim) and formal (the gate's PASS record bound).
        chk.update(resume3_checks(a, gpu_seconds_used("F1", since=a.get("accounting_since")), cons, RUN_DIR))
    if a.get("resume_id") == RESUME6["resume_id"]:
        # rev6 (REV6_DECISION_CLOSEOUT_PLAN §3): decision-only closeout — caps inherited from rev5 verbatim, the L272 block archived, rev5 + the
        # original F1 certificate preserved, the one-line fix record bound, and ZERO GPU seconds added after the authorisation.
        chk.update(resume6_checks(a, RUN_DIR))
    if a.get("mode", "formal") == "diagnostic":
        chk["diagnostic_mode_bench_only_no_formal_launch"] = a.get("resume_id") == RESUME3["resume_id"] and not cons          # no PASS claim while diagnostic: formal launches stay refused
    else:
        chk["consistency_record_pass"] = bool(cons.get("status") == "PASS" and rp is not None and rp.exists() and R.sha256_file(rp) == cons.get("sha256")
                                              and json.loads(rp.read_text()).get("status") == "PASS"
                                              and subprocess.run(["git", "merge-base", "--is-ancestor", cons.get("git_head", "__none__"), "HEAD"], cwd=R.ROOT).returncode == 0)
    chk["frozen_references"] = (R.sha256_file(A0_BEST[42]["path"]) == A0_BEST[42]["sha256"] and R.sha256_file(OLD_R1B_RUN_DIR / "b3/META_s42/best.pt") == R1BFIX["old_meta_s42_best_sha256"]
                                      and R.sha256_file(ROOT / "outputs/dataset_v1/cycles/metar/stations.csv") == R1BFIX["stations_csv_sha256"]
                                      and D_load_obs_stats_sha(OLD_R1B_RUN_DIR / "b1/obs_stats_s42.json") == R1BFIX["obs_stats_s42_sha256"]
                                      and ST_decade_stats_sha() == R.FROZEN["state_stats_sha256"])
    a["_checks"] = chk; a["ok"] = bool(all(v is True for v in chk.values())); a["_bad"] = [k for k, v in chk.items() if v is not True]
    if require and not a["ok"]:
        raise PermissionError(f"resume authorization failed verification: {a['_bad']}")
    return a


def D_load_obs_stats_sha(path) -> str | None:
    from . import data as _D
    return _D.load_obs_stats(Path(path), 42)["sha256"]


def ST_decade_stats_sha() -> str | None:
    from .. import stats as _ST
    return _ST.decade_stats()["files_sha256"]["state_stats"]


def resume_budget(running: dict | None = None) -> dict:
    """Exact seconds: used since the authorization per stage, used in total (historical + new), the per-stage caps and the remaining allowance
    min(cap − used, 6 h − used − reserved later stages) — the F3 allowance can never be borrowed by F1 / F2.  ``running`` adds not-yet-ledgered
    seconds of live processes (e.g. the current training segment) so the check includes the actual occupancy."""
    a = resume_authorization(); since = a.get("accounting_since") or a["authorized_at"]; caps = a.get("caps") or RESUME["budget_gpu_seconds"]; running = running or {}   # caps come from the authorization (resume_02: F1 = resume_01 used + 900 s), the boundary never moves
    used = {s: gpu_seconds_used(s, since) + float(running.get(s, 0.0)) for s in ("F1", "F2", "F3")}
    used_all = gpu_seconds_used() + sum(float(v) for v in running.values())
    later = {"F1": caps["F2"] + caps["F3"], "F2": caps["F3"], "F3": 0.0}
    remaining = {s: min(caps[s] - used[s], caps["total"] - used_all - later[s]) for s in used}
    return {"authorized_at": since, "used_seconds": used, "used_total_seconds": used_all, "historical_seconds": a["historical_gpu_seconds"]["total"],
            "caps": caps, "remaining": remaining, "remaining_total": caps["total"] - used_all, "running": running, "ok": all(v >= 0 for v in remaining.values())}


def check_resume_budget(stage: str, planned_seconds: float, reserve: float = 0.0, running: dict | None = None) -> dict:
    """Before reserving a GPU for ``stage``: the planned occupancy (+ reserve) must fit the stage's remaining allowance (fail-closed)."""
    b = resume_budget(running)
    if planned_seconds + reserve > b["remaining"][stage] + 1e-9:
        raise PermissionError(f"resume budget stop ({stage}): planned {planned_seconds:.1f} s + reserve {reserve:.1f} s > remaining {b['remaining'][stage]:.1f} s "
                              f"(used {json.dumps({k: round(v, 1) for k, v in b['used_seconds'].items()})}, total {b['used_total_seconds']:.1f} / {b['caps']['total']} s)")
    return b


def resume_guard(stage: str, running_unledgered: float = 0.0, reserve: float = 0.0) -> dict:
    """In-run guard at part / segment boundaries: the ledgered + not-yet-ledgered seconds of the stage must leave ``reserve`` seconds; otherwise the
    pre-registered resource gate fires (BLOCKED_RESOURCE, state unchanged otherwise) and the process stops."""
    b = resume_budget({stage: running_unledgered}); live = b["remaining"][stage]
    if live < reserve:
        mark_blocked("BLOCKED_RESOURCE", f"{stage} allowance exhausted in the resumed run: live remaining {live:.1f} s < reserve {reserve:.1f} s "
                    f"(ledgered {json.dumps({k: round(v, 1) for k, v in b['used_seconds'].items()})}, total {b['used_total_seconds']:.1f} s)")
        raise SystemExit("BLOCKED_RESOURCE")
    return {**b, "live_remaining": live}
