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
          "F0_PREREGISTERED", "F0_BLOCKED", "F1_READY_FOR_S42", "F1_BLOCKED", "F2_REAL_S42_FIX_RUNNING", "F2_REAL_S42_FIX_DONE", "F2_BLOCKED",
          "R1BFIX_PASS_S42", "R1BFIX_INCONCLUSIVE", "R1BFIX_FAIL", "R1BFIX_BLOCKED"]                               # R1b-fix states (plan RESEARCH_V2_R1BFix §1/§5.1)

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
