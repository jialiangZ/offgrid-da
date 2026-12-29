"""Research V2 · R2.5 common constants, independent run root, ledger, budget and state machine.

Plan docs/RESEARCH_V2_R2_5_INCREMENT_DECISION_PLAN.md (main@6e4b1fa).  New experiment id and independent run root;
read-only reuse of frozen R2/R2-ext inputs and (only after engineering verification) old-arm score records.
No training, no cycling, no 2022/2023 numerics, no target leads beyond +24 h, new GPU cap 6.0 GPU-h.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common as R
from .. import metrics as MT
from .. import stats as ST
from ..r2 import common as R2
from ...dataset_v2.plan_e import common as C

ROOT = R.ROOT
EXP_ID = "research_v2_r2_5"
PLAN_PATH = "docs/RESEARCH_V2_R2_5_INCREMENT_DECISION_PLAN.md"
PLAN_COMMIT = "6e4b1fa8ee63db857c91202c2ee0cb60479d6377"
PLAN_INDEX_COMMIT = "6e4b1fa8ee63db857c91202c2ee0cb60479d6377"
PLAN_CONTENT_SHA256 = "90e58df92fdb88a53e6a980edf76b56636a6b445f6c9f9e3de975eb74aee648b"
BASELINE = "6e4b1fa8ee63db857c91202c2ee0cb60479d6377"
CANDIDATE_MANIFEST = R2.CANDIDATE_MANIFEST
CANDIDATE_MANIFEST_SHA256 = R2.CANDIDATE_MANIFEST_SHA256
CANDIDATE_COMMIT = R2.CANDIDATE_COMMIT
DECISION_SHA256 = R2.DECISION_SHA256

# read-only predecessor roots
R2_RUN_ID = "20261227T075200Z"
R2_RUN_DIR = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r2_forecast_value" / R2_RUN_ID
R2EXT_RUN_ID = "20261227T145320Z"
R2EXT_RUN_DIR = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r2_ext" / R2EXT_RUN_ID
R2EXT_SCORE_RECORDS = R2EXT_RUN_DIR / "formal/score/records.jsonl"
R2EXT_SCORE_SUMMARY = R2EXT_RUN_DIR / "formal/score/score_summary.json"
R2EXT_LEAD0_RECORDS = R2EXT_RUN_DIR / "formal/score/lead0_records.jsonl"
R2EXT_RUN_MANIFEST = R2EXT_RUN_DIR / "formal/run_manifest.json"
R2EXT_DIAG_RECORDS = R2EXT_RUN_DIR / "diag/score/records_diag.jsonl"
R2EXT_DIAG_SUMMARY = R2EXT_RUN_DIR / "diag/score/score_summary.json"

# independent run root
HDD_RESEARCH_ROOT = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r2_5"
LOGICAL_ROOT = ROOT / "outputs/research_v2_r2_5"
RUN_ID = os.environ.get("OFFGRID_DA_R25_RUN_ID")
RUN_DIR = HDD_RESEARCH_ROOT / RUN_ID if RUN_ID else None
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID if RUN_ID else None
BUDGET_GPU_SECONDS = 6 * 3600.0                  # new independent 6.0 GPU-h hard cap
DEVICE_INDICES = (2, 3)
CPU_WORKERS = 4
MEMORY_HIGH_GIB = 48
HDD_PEAK_GIB = 20

# fixed cohort / leads (R2.5 only authorises targets 0..24 h)
LEADS_TARGET = (0, 6, 12, 18, 24)
LEADS_FORECAST = (6, 12, 18, 24)
N_FORECAST_LEADS = len(LEADS_FORECAST)
LEAD_STR = {l: str(l) for l in LEADS_FORECAST}
MAX_TARGET_UTC = "2021-12-06T18:00:00Z"


def season_of(month: int) -> str:
    return "DJF" if month in (12, 1, 2) else "MAM" if month in (3, 4, 5) else "JJA" if month in (6, 7, 8) else "SON"


def fixed_cycles() -> list[dict]:
    rows = []
    for month in range(1, 13):
        for hour in (0, 6, 12, 18):
            t = pd.Timestamp(f"2021-{month:02d}-05 {hour:02d}:00")
            rows.append({
                "sample_id": t.strftime("%Y%m%dT%HZ"), "valid_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "init_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "t_minus_12": (t - pd.Timedelta(hours=12)).strftime("%Y%m%d%H"), "t_minus_6": (t - pd.Timedelta(hours=6)).strftime("%Y%m%d%H"),
                "frame_dependency_utc": (t - pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ"), "frame_utc": (t - pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_t_plus_6_utc": (t + pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "target_stamp_t": t.strftime("%Y%m%dT%H"), "target_stamp_t6": (t + pd.Timedelta(hours=6)).strftime("%Y%m%dT%H"),
                "month": month, "day": 5, "hour": hour, "phase_index": (0, 6, 12, 18).index(hour), "season": season_of(month),
                "cluster": month - 1, "cluster_date": t.strftime("%Y-%m-%d"), "role": "validation", "year": 2021,
            })
    return rows


CYCLES = fixed_cycles()
FIXED_IDS = tuple(r["sample_id"] for r in CYCLES)
DIAG_IDS = ("20210105T00Z", "20210405T00Z", "20210705T00Z", "20211005T00Z")
SEASONS = ("DJF", "MAM", "JJA", "SON")
N_CLUSTERS = 12
if tuple(c["sample_id"] for c in CYCLES) != tuple(R2.FIXED_IDS):
    raise AssertionError("R2.5 cohort differs from frozen R2 calendar")


def cycle_by_id(sid: str) -> dict:
    for c in CYCLES:
        if c["sample_id"] == sid:
            return c
    raise KeyError(sid)


def lead_valid_utc(sid: str, lead: int) -> pd.Timestamp:
    if lead not in LEADS_TARGET:
        raise PermissionError(f"lead {lead!r} is not in the R2.5 authorised 0/6/12/18/24 h grid")
    return pd.Timestamp(cycle_by_id(sid)["valid_utc"].replace("Z", "")) + pd.Timedelta(hours=int(lead))


def lead_target_meta(sid: str, lead: int) -> dict:
    t = lead_valid_utc(sid, lead)
    if t.year != 2021 or t > pd.Timestamp(MAX_TARGET_UTC.replace("Z", "")):
        raise PermissionError(f"target {t} outside authorised 2021 R2.5 window up to {MAX_TARGET_UTC}")
    return {"sample_id": sid, "lead_h": int(lead), "target_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "target_stamp": t.strftime("%Y%m%dT%H"),
            "era5_hour": int(t.hour), "era5_shard": f"era5_240_{t.year}_{t.hour}h.nc"}


# ---------------------------------------------------------------------------------------------- actions
SEEDS = (42, 43)
ACTION_ORDER = ("E1", "E2", "E4", "E5", "E6", "E7", "E8", "E9", "P3")
ACTION_ALPHA = {
    "E1": (0.0, 0.0, 0.0), "E2": (1.0, 1.0, 1.0), "E4": (0.5, 0.5, 0.5), "E5": (2.0, 2.0, 2.0),
    "E6": (1.0, 0.0, 0.0), "E7": (0.0, 1.0, 1.0), "E8": (0.0, 1.0, 0.0), "E9": (0.0, 0.0, 1.0),
    "P3": (1.0, 1.0, 0.0),
}
ACTION_ROLE = {
    "E1": "NC zero action", "E2": "full REAL", "E4": "half amplitude", "E5": "double amplitude (physical check)",
    "E6": "surface only", "E7": "all pressure levels", "E8": "low levels >=850 hPa", "E9": "remaining upper levels", "P3": "surface + low levels",
}
NEW_ACTIONS = ("E4", "E5", "E6", "E7", "E8", "E9", "P3")
V2_ACTIONS = tuple(a for a in ACTION_ORDER if a != "P3")
OLD_KIND_ACTION = {"NC": "E1", "META": "META", "REAL": "E2", "BG": "BG"}
OLD_ARMS = ("BG", "NC42", "NC43", "META42", "META43", "REAL42", "REAL43")
OLD_ARM_INFO = {**R2.ARM_INFO}


def action_arm(action: str, seed: int) -> str:
    if action in ("E1", "E2"):
        return ("NC" if action == "E1" else "REAL") + str(seed)
    if action == "META":
        return f"META{seed}"
    if action == "BG":
        return "BG"
    return f"{action}_{seed}"


def action_of_arm(arm: str) -> tuple[str, int, bool]:
    """Return (action, seed, is_old_arm)."""
    if arm == "BG":
        return "BG", 0, True
    if arm in OLD_ARM_INFO:
        return OLD_KIND_ACTION[arm[:2] if arm.startswith("N") else arm[:4]], int(OLD_ARM_INFO[arm]["seed"]), True
    if "_" in arm:
        a, s = arm.rsplit("_", 1)
        if a in ACTION_ORDER and s.isdigit():
            return a, int(s), False
    raise KeyError(arm)


def new_arms() -> list[str]:
    return [action_arm(a, s) for a in NEW_ACTIONS for s in SEEDS]


def all_action_arms() -> list[str]:
    return ["BG"] + [action_arm("META", s) for s in SEEDS] + [action_arm(a, s) for a in ACTION_ORDER for s in SEEDS]


# primary forecast errors / metrics
MAIN_METRIC = "T2M"
SEVEN = R2.SEVEN
ALL_METRICS = tuple(SEVEN) + ("J",)
CONTROL_ARMS = ("BG_zero", "BG_restart")
# same-seed NC protection thresholds (inherited R2 frozen values)
PROTECT = {"surface_pct": 0.5, "metric_pct": 1.0, "group_pct": 1.0, "adjacent_pct": 1.0, "ocean_wind_pct": 1.0, "w1000_pct": 1.0}

# anchor / engineering contracts
ANCHOR_E2_MAIN_MAX = 8
ANCHOR_CAUCHY_ABS_REL = 1e-9
OLD_REPLAY_MAX_REL_RMSE_PCT = 0.10     # preregistered old-arm replay contract vs old R2-ext formal records
REPLAY_LEAD6_ANCHOR = "R2-ext v3 Cauchy field-difference contract against old R2 lead6 field and old R2 +6 record"
CAUCHY = {"abs_rel_tol": 1e-9, "max_main": 8}
BOOT = {"n": 5000, "seed": 20261223, "per_season": 3, "n_clusters": 12, "keep_phases": (0, 6, 12, 18)}

AIFS_VENV_PY = C.AIFS_VENV_PY
REPO_PY = C.REPO_PY
AIFS_INPUTS_2021 = C.AIFS_INPUTS / "2021"
AIFS_CONSTANTS = C.CONSTANTS
AIFS_CKPT = C.AIFS_CKPT
AIFS_CONTRACT = ROOT / "configs/forecast/aifs_single_1_1_6h_contract.json"
ERA5_INHERITED_LEDGER = R2.ERA5_INHERITED_LEDGER
ERA5_DIR = C.ERA5_ARCHES_DIR
STATIC_NPZ = C.STATIC_NPZ
# frozen R2 references (reuse definitions from R2 read-only)
CANDIDATES = R2.CANDIDATES
CANDIDATE_OBS_STATS_FILE_SHA = R2.CANDIDATE_OBS_STATS_FILE_SHA
FROZEN_REF = R2.FROZEN_REF
THRESHOLDS_E2 = R2.FROZEN_REF["thresholds_e2"]
S43_RECORDS = R2.S43_RECORDS


# ---------------------------------------------------------------------------------------------- helpers
def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def sha_file(path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha_array(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if bool(o == o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(type(o).__name__)


def atomic_json(path, value) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=1, default=_json_default, ensure_ascii=False); f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def append_jsonl(path, rec: dict) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, default=_json_default, ensure_ascii=False) + "\n")


def git_head() -> str | None:
    return R.git_head()


def require_run_id() -> str:
    if not RUN_ID:
        raise RuntimeError("OFFGRID_DA_R25_RUN_ID is not set (pre-registration fixes the UTC run id)")
    return RUN_ID


def ensure_run_root(create: bool = True) -> dict:
    from ...dataset_v1.storage import assert_hdd_mounted, device_of, StorageError
    assert_hdd_mounted(); require_run_id()
    if "dataset_v2_plan_e" in str(HDD_RESEARCH_ROOT) or "research_v2_r2_ext" in str(HDD_RESEARCH_ROOT):
        raise StorageError("the R2.5 root must be independent of the D5 / R2-ext roots")
    if create:
        HDD_RESEARCH_ROOT.mkdir(parents=True, exist_ok=True)
        for d in ("prereg", "ledger", "logs", "diag", "formal", "tables"):
            (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
        if not LOGICAL_ROOT.exists() and not LOGICAL_ROOT.is_symlink():
            os.symlink(HDD_RESEARCH_ROOT, LOGICAL_ROOT)
    if LOGICAL_ROOT.resolve() != HDD_RESEARCH_ROOT.resolve():
        raise StorageError(f"{LOGICAL_ROOT} resolves to {LOGICAL_ROOT.resolve()} — expected {HDD_RESEARCH_ROOT}")
    marker = HDD_RESEARCH_ROOT / ".storage_device"; d = device_of(HDD_RESEARCH_ROOT)
    if create and not marker.exists():
        atomic_json(marker, {"root": str(HDD_RESEARCH_ROOT), **d, "written": timestamp(), "git_head": git_head(), "plan": PLAN_PATH, "plan_commit": PLAN_COMMIT})
    if marker.exists():
        m = read_json(marker)
        if m.get("st_dev") != d.get("st_dev"):
            raise StorageError(f"R2.5 root device {d.get('st_dev')} != marker {m.get('st_dev')}")
    st = os.statvfs(str(HDD_RESEARCH_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "resolved": str(RUN_DIR.resolve()), "device": d,
            "hdd_free_GiB": round(st.f_bavail * st.f_frsize / 2 ** 30, 1)}


def on_disk_bytes(root: Path) -> int:
    return R.on_disk_bytes(Path(root))


def ledger_add(event: str, **kw) -> dict:
    require_run_id(); e = {"at": timestamp(), "event": event, "git_head": git_head(), "pid": os.getpid(), **kw}
    p = RUN_DIR / "ledger/events.jsonl"; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(e, default=_json_default, ensure_ascii=False) + "\n")
    return e


def ledger_events() -> list[dict]:
    p = RUN_DIR / "ledger/events.jsonl" if RUN_DIR else None
    return read_jsonl(p) if p and p.exists() else []


def gpu_seconds_used(stage_prefix: str | None = None) -> float:
    ev = ledger_events()
    if stage_prefix:
        ev = [e for e in ev if str(e.get("stage", "")).startswith(stage_prefix)]
    return float(sum(float(e.get("gpu_seconds", 0) or 0) for e in ev))


def budget_snapshot() -> dict:
    used = gpu_seconds_used(); disk = on_disk_bytes(RUN_DIR) if RUN_DIR and RUN_DIR.exists() else 0
    return {"gpu_seconds_used": round(used, 1), "gpu_seconds_cap": BUDGET_GPU_SECONDS, "remaining_seconds": round(BUDGET_GPU_SECONDS - used, 1),
            "hdd_on_disk_GiB": round(disk / 2 ** 30, 3), "hdd_peak_GiB": HDD_PEAK_GIB, "n_events": len(ledger_events())}


def check_budget(planned_seconds: float, reserve: float = 0.0) -> dict:
    b = budget_snapshot()
    if b["gpu_seconds_used"] + planned_seconds + reserve > BUDGET_GPU_SECONDS + 1e-9:
        raise PermissionError(f"R2.5 GPU budget stop: used {b['gpu_seconds_used']} s + planned {planned_seconds:.1f} s + reserve {reserve:.1f} s > {BUDGET_GPU_SECONDS} s")
    return b


# state machine
STATES = ("R25_PREREGISTERED", "R25_DIAG_PASSED", "R25_FORMAL_READY", "R25_FORMAL_COMPLETE", "R25_COMPLETE",
          "R25_BLOCKED", "R25_BLOCKED_RESOURCE")


def state_file() -> Path:
    return RUN_DIR / "state.json"


def read_state() -> dict:
    return read_json(state_file()) if state_file().exists() else {"state": None, "history": []}


def set_state(new: str, **kw) -> dict:
    if new not in STATES:
        raise ValueError(f"unknown R2.5 state {new!r}")
    st = read_state(); st["history"].append({"state": st.get("state"), "at": timestamp(), "git_head": git_head()})
    st.update(state=new, at=timestamp(), git_head=git_head(), **kw); atomic_json(state_file(), st)
    ledger_add("note", stage="state", state=new)
    return st


def stop_requested() -> bool:
    return RUN_DIR is not None and (RUN_DIR / "STOP").exists()


def blocked_marker() -> str | None:
    if RUN_DIR is None:
        return None
    for p in sorted(RUN_DIR.glob("BLOCKED*")):
        if p.is_file():
            return p.name
    return None


def mark_blocked(name: str, reason: str, *, resource: bool = False) -> None:
    (RUN_DIR / name).write_text(f"{timestamp()} {reason}\n")
    ledger_add("note", stage="blocked", name=name, reason=reason[:1200])
    try:
        set_state("R25_BLOCKED_RESOURCE" if resource else "R25_BLOCKED", blocked=name, reason=reason[:1200])
    except Exception:
        pass


# plan / frozen checks
def plan_checks() -> dict:
    p = ROOT / PLAN_PATH; sha = sha_file(p) if p.exists() else None
    def anc(c):
        return subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=ROOT).returncode == 0
    return {"path": PLAN_PATH, "content_sha256": sha, "content_sha256_ok": sha == PLAN_CONTENT_SHA256, "plan_commit": PLAN_COMMIT,
            "plan_commit_is_ancestor": anc(PLAN_COMMIT), "plan_index_commit": PLAN_INDEX_COMMIT,
            "plan_index_commit_is_ancestor": anc(PLAN_INDEX_COMMIT), "baseline": BASELINE, "baseline_is_ancestor": anc(BASELINE),
            "git_head": git_head(), "ok": bool(sha == PLAN_CONTENT_SHA256 and anc(PLAN_COMMIT) and anc(PLAN_INDEX_COMMIT) and anc(BASELINE))}


def candidate_manifest_check() -> dict:
    return R2.candidate_manifest_check()


def verify_candidate(seed: int, kind: str) -> dict:
    return R2.verify_candidate(seed, kind)


def frozen_ref_checks(include_hashes: bool = True) -> dict:
    return R2.frozen_ref_checks(include_hashes=include_hashes)


def device_guard() -> dict:
    return R.device_guard(allowed=DEVICE_INDICES)


def gpu_snapshot() -> list[dict]:
    return R.gpu_snapshot()


def env_snapshot() -> dict:
    return R2.env_snapshot()


def r2_5_code_files() -> list[Path]:
    return (sorted((ROOT / "src/offgrid_da/research_v2/r2_5").glob("*.py")) + sorted((ROOT / "scripts").glob("research_v2_r2_5*.py"))
            + [ROOT / "tests/test_research_v2_r2_5.py"])


def code_sha256() -> dict:
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in r2_5_code_files() if p.exists()}
    return {"files": files, "sha256": hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest()}


def code_dirty() -> bool:
    files = [str(p.relative_to(ROOT)) for p in r2_5_code_files() if p.exists()]
    if not files:
        return True
    out = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT, capture_output=True, text=True).stdout
    return bool(out.strip())


def arm_binding_ok(arm: str, seed: int) -> bool:
    try:
        action, s, old = action_of_arm(arm)
    except Exception:
        return False
    if old:
        if arm == "BG":
            return int(seed) == 0
        return int(seed) == int(OLD_ARM_INFO[arm]["seed"])
    return int(seed) == int(s) and action in ACTION_ORDER


def record_time_semantics_ok(rec: dict, cfg: dict) -> bool:
    lead = rec.get("lead")
    if lead in ("0_archived", "0_native"):
        return (rec.get("valid_utc") == cfg["valid_utc"] and rec.get("target_valid_utc") == cfg["valid_utc"]
                and int(rec.get("replicate", 1)) == 1 and int(rec.get("lead_h", 0)) == 0)
    try:
        lh = int(lead)
    except Exception:
        return False
    if lh not in LEADS_FORECAST:
        return False
    expect = (pd.Timestamp(cfg["valid_utc"].replace("Z", "")) + pd.Timedelta(hours=lh)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return rec.get("lead_h") == lh and rec.get("valid_utc") == expect and rec.get("target_valid_utc") == expect
