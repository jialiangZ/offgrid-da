"""Research V2 · R3.0 — offline forecast-value predictability pilot.

Plan docs/RESEARCH_V2_R3_0_FORECAST_VALUE_PREDICTABILITY_PLAN.md (main@5eaa0b5).  Zero new GPU.  Read-only reuse of the R2.5 run
``20261229T160106Z`` derived artefacts — the per-cycle candidate delta npz (feature role) and ``formal/score/records.jsonl`` (label role)
— plus frozen static metadata.  No AIFS rerun, no DA training, no B8 / DIO / cycling / year expansion / unsealing.  Independent run
root ``data/research_v2_r3_0/<run_id>/``; the old run is read-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ...dataset_v2.plan_e import common as C
from .. import common as R
from ..r2_5 import common as R25

ROOT = R.ROOT
EXP_ID = "research_v2_r3_0"
PLAN_PATH = "docs/RESEARCH_V2_R3_0_FORECAST_VALUE_PREDICTABILITY_PLAN.md"
PLAN_COMMIT = "5eaa0b5"  # resolved to the full sha at import (keeps the published short id readable)
BASELINE = "b2f8ec865703ecd66e9885d3a0cb9758c2883da1"
HDD_MOUNT = R.HDD_MOUNT

# ---------------------------------------------------------------------------------------------- read-only R2.5 predecessor (never written)
R25_RUN_ID = "20261229T160106Z"
R25_RUN_DIR = HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r2_5" / R25_RUN_ID
R25_RECORDS = R25_RUN_DIR / "formal/score/records.jsonl"
R25_RECORDS_SHA256 = "4d0ad39f152325727772d5b811b7741e997a4d6faf7d0bbb1db0bbc4867dd5f0"
R25_LEAD0_SHA256 = "1b01230f6bd6659bdccf40381e35a13ed53acbb3899a9530061980f5f5209bd3"      # recorded, not read by R3.0
R25_PROTOCOL_SHA256 = "b33ad1f4772e9fec2d6da5fe30086aec21b9f9a7d84b43700914f98beedb86a3"
R25_INPUT_LOCK_SHA256 = "7ddb5990fe9ae99f4577af9aa014081e952eae94614f47a88a9554d68368a455"
R25_THRESHOLDS_SHA256 = "9f4f7c380ac77f44d6eb9ea838b8fb7f5d69c3787f5919d54f5dc16962f622f6"
R25_RUN_MANIFEST_SHA256 = "c8fbae58a135502e2152e08dae418ebc4628a54cba55b7fbf5ee9c81502deca9a"
R25_SCORE_SUMMARY_SHA256 = "3b149834adcc7e56c2cd1d1d38216fa0a8748f86c8cd69c77ab7c56f922a4788"
R25_DECISION_SHA256 = "3f4ef086287c5a2123c84cdf904836796f4eb4b283480acd26bc81745a53735b"
R25_PATHS = {
    "records": R25_RUN_DIR / "formal/score/records.jsonl",
    "lead0_records": R25_RUN_DIR / "formal/score/lead0_records.jsonl",
    "fidelity": R25_RUN_DIR / "formal/score/fidelity.csv",
    "score_summary": R25_RUN_DIR / "formal/score/score_summary.json",
    "run_manifest": R25_RUN_DIR / "formal/run_manifest.json",
    "decision": R25_RUN_DIR / "formal/analysis/decision.json",
    "state": R25_RUN_DIR / "state.json",
    "protocol": R25_RUN_DIR / "prereg/protocol.json",
    "input_lock": R25_RUN_DIR / "prereg/input_lock.json",
    "thresholds": R25_RUN_DIR / "prereg/decision_thresholds.json",
    "da_dir": R25_RUN_DIR / "formal/da",
    "r2ext_fidelity": R25.R2EXT_RUN_DIR / "formal/score/fidelity.csv",      # old-arm native fidelity merged by the R2.5 protection check
}
R25_TABLES = ROOT / "docs/experiment_logs/research_v2_r2_5_tables"
R25_PUBLISHED = {
    "folds": R25_TABLES / "prereg/folds.csv",
    "channel_groups": R25_TABLES / "prereg/channel_groups.csv",
    "thresholds": R25_TABLES / "prereg/decision_thresholds.json",
    "per_cycle_labels_folds": R25_TABLES / "formal/per_cycle_labels_folds.csv",
    "lomo_cv_by_lead": R25_TABLES / "formal/lomo_cv_by_lead.csv",
    "oracle_gap_by_lead": R25_TABLES / "formal/oracle_gap_by_lead.csv",
    "comparisons_by_lead": R25_TABLES / "formal/comparisons_by_lead.csv",
    "protections_by_lead": R25_TABLES / "formal/protections_by_lead.csv",
}

# ---------------------------------------------------------------------------------------------- independent run root
HDD_RESEARCH_ROOT = HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r3_0"
LOGICAL_ROOT = ROOT / "outputs/research_v2_r3_0"
RUN_ID = os.environ.get("OFFGRID_DA_R30_RUN_ID")
RUN_DIR = HDD_RESEARCH_ROOT / RUN_ID if RUN_ID else None
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID if RUN_ID else None

# ---------------------------------------------------------------------------------------------- frozen cohort / actions (R2.5 read-only)
CYCLES = R25.CYCLES
FIXED_IDS = tuple(c["sample_id"] for c in CYCLES)
SEEDS = (42, 43)
ACTION_ORDER = R25.ACTION_ORDER                      # E1 E2 E4 E5 E6 E7 E8 E9 P3
ACTION_ALPHA = R25.ACTION_ALPHA
NON_E1_ACTIONS = tuple(a for a in ACTION_ORDER if a != "E1")
PRIMARY_ACTION = "E6"
LEADS_FORECAST = (6, 12, 18, 24)
PRIMARY_LEAD = 6
PRIMARY_LEAD_INDEX = LEADS_FORECAST.index(PRIMARY_LEAD)
CLUSTERS = np.repeat(np.arange(12), 4)                # month−1 per cycle index
MONTHS = np.array([c["month"] for c in CYCLES]); HOURS = np.array([c["hour"] for c in CYCLES])
N_CLUSTERS = 12; N_CYCLES = 48
NPZ_KEYS = ("NC", "META", "REAL", "E4", "E5", "E6", "E7", "E8", "E9", "P3")
KEY_OF_ACTION = {"E1": "NC", "E2": "REAL", "E4": "E4", "E5": "E5", "E6": "E6", "E7": "E7", "E8": "E8", "E9": "E9", "P3": "P3"}
ARMS = tuple(R25.all_action_arms())                   # BG, META42, META43, NC42, NC43, REAL42, REAL43, E4_42, E4_43, ..., P3_43
assert len(ARMS) == 21 and len(set(ARMS)) == 21
N_CH = 82; N_LAT = 121; N_LON = 240

# ---------------------------------------------------------------------------------------------- frozen features / models / statistics
RIDGE_LAMBDA = 0.1                                   # objective: mean squared error + 0.1·||w||², intercept unpenalised
TIME_NAMES = ("sin_month", "cos_month", "sin_hour", "cos_hour")
DIFF_FIELDS = ("d", "m", "r")                        # d = REAL−NC, m = META−NC, r = REAL−META
GROUPS = (("u1", "surface"), ("u2", "low"), ("u3", "upper"))
FEATURE_SETS = {"T": tuple(TIME_NAMES),
                "Td": TIME_NAMES + tuple(f"{f}_{g}" for f in ("d",) for g, _ in GROUPS),                   # META-free ablation (7)
                "TD": TIME_NAMES + tuple(f"{f}_{g}" for f in DIFF_FIELDS for g, _ in GROUPS)}              # main (13)
STRATEGIES = ("E1", "E2", "E6", "fc-fixed", "Calendar", "FVL-Ridge", "FVL-Ridge-Td", "Pairwise")
LEARNED = ("Calendar", "FVL-Ridge", "FVL-Ridge-Td", "Pairwise")
BOOT = {"n": 5000, "seed": 20261223, "per_season": 3, "n_clusters": 12}
SEVEN = R25.SEVEN
ALL_METRICS = tuple(SEVEN) + ("J",)
REGIONS = ("global", "land", "ocean")
STRATA = ("land", "ocean", "high_terrain", "low_terrain")
MAIN_METRIC = "T2M"
PROTECT = dict(R25.PROTECT)                          # same-seed NC protection thresholds inherited from R2 (frozen)
VERDICT = {"practical_gain_pct": 0.02, "eta_rule": "max(practical_gain_pct, 2·eta) with eta from the frozen R2.5 thresholds file (full precision)",
           "rules": {
               "R31_REVIEW": "joint G(FVL-Ridge vs E6) at +6h ≥ max(0.02%, 2η); 95% lower bound > 0; both seed point estimates > 0; all 12 leave-one-cluster-out point estimates > 0; "
                             "joint point estimates vs Calendar and vs fc-fixed > 0; no new protection trigger; ocean T2M vs E6 CI not entirely negative",
               "FIXED_BASELINE": "no new protection issue and the upper bound of G(FVL-Ridge vs E6) is below the practical threshold → keep E6; conclusion limited to this feature/model",
               "REVIEW_INCONCLUSIVE": "none of the above (seed reversal, protection anomaly, dependence on individual dates, CI crossing) → list reasons; only ranking/ablation wins generate hypotheses",
               "BLOCKED": "engineering / permission / budget / leakage failure → preserve the scene, no scientific verdict"}}
RESOURCE = {"cpu_threads": 4, "wall_seconds": 2 * 3600.0, "disk_gib": 5.0, "gpu_seconds": 0.0}
TOL = {"den_rel": 1e-12, "strata_partition_rel": 1e-9, "f32_identity_rel": 1e-6, "f64_rel": 1e-12, "oracle_capture_tol": 1e-6}

STATES = ("R30_PREREGISTERED", "R30_FEATURES_DONE", "R30_LABELS_DONE", "R30_RECONCILED", "R30_PREDICTED", "R30_SCORED", "R30_COMPLETE", "R30_BLOCKED")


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


def sha_ids(ids) -> str:
    return sha_text("\n".join(sorted(str(x) for x in ids)))


def read_json(path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o) if bool(o == o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o).__name__)


def atomic_json(path, value) -> str:
    import tempfile
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=1, default=_json_default, ensure_ascii=False); f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return sha_file(path)


def atomic_npz(path, **arrays) -> str:
    import tempfile
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".npz.tmp", dir=path.parent); os.close(fd)
    try:
        with open(name, "wb") as f:
            np.savez(f, **arrays)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return sha_file(path)


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def git_is_ancestor(commit: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT).returncode == 0


def git_full_sha(commit: str) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", commit], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def cycle_by_id(sid: str) -> dict:
    for c in CYCLES:
        if c["sample_id"] == sid:
            return c
    raise KeyError(sid)


def cycle_index() -> dict[str, int]:
    return {sid: i for i, sid in enumerate(FIXED_IDS)}


def fold_table() -> list[dict]:
    """12 leave-one-month-out folds; train = other 11 date clusters (44 cycles), held-out = the month's four phases."""
    rows = []
    for m in range(12):
        te = [c["sample_id"] for c in CYCLES if c["cluster"] == m]
        tr = [c["sample_id"] for c in CYCLES if c["cluster"] != m]
        rows.append({"fold": m, "month": m + 1, "cluster_date": f"2021-{m + 1:02d}-05", "heldout_ids": te, "train_ids": tr,
                     "n_train_clusters": 11, "n_train_cycles": len(tr), "n_test_cycles": len(te)})
    return rows


def plan_checks() -> dict:
    p = ROOT / PLAN_PATH; sha = sha_file(p) if p.exists() else None
    full = git_full_sha(PLAN_COMMIT)
    return {"path": PLAN_PATH, "content_sha256": sha, "plan_commit_short": PLAN_COMMIT, "plan_commit": full,
            "plan_commit_is_ancestor": git_is_ancestor(PLAN_COMMIT) if full else False,
            "baseline": BASELINE, "baseline_is_ancestor": git_is_ancestor(BASELINE),
            "git_head": git_head(), "ok": bool(sha is not None and full and git_is_ancestor(PLAN_COMMIT) and git_is_ancestor(BASELINE))}


def r3_0_code_files() -> list[Path]:
    return (sorted((ROOT / "src/offgrid_da/research_v2/r3_0").glob("*.py")) + sorted((ROOT / "scripts").glob("research_v2_r3_0*.py"))
            + [ROOT / "tests/test_research_v2_r3_0.py"])


def code_sha256() -> dict:
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in r3_0_code_files() if p.exists()}
    return {"files": files, "sha256": hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest()}


def code_dirty() -> bool:
    files = [str(p.relative_to(ROOT)) for p in r3_0_code_files() if p.exists()]
    out = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT, capture_output=True, text=True).stdout
    return bool(out.strip())


# ---------------------------------------------------------------------------------------------- run root / ledger / state / budget
def require_run_id() -> str:
    if not RUN_ID:
        raise RuntimeError("OFFGRID_DA_R30_RUN_ID is not set (pre-registration fixes the UTC run id)")
    return RUN_ID


def ensure_run_root(create: bool = True) -> dict:
    require_run_id()
    if create:
        HDD_RESEARCH_ROOT.mkdir(parents=True, exist_ok=True)
        for d in ("prereg", "ledger", "logs", "features", "labels", "models", "score", "tables"):
            (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
        if not LOGICAL_ROOT.exists() and not LOGICAL_ROOT.is_symlink():
            os.symlink(HDD_RESEARCH_ROOT, LOGICAL_ROOT)
    if LOGICAL_ROOT.resolve() != HDD_RESEARCH_ROOT.resolve():
        raise RuntimeError(f"{LOGICAL_ROOT} resolves to {LOGICAL_ROOT.resolve()} — expected {HDD_RESEARCH_ROOT}")
    if create and not (HDD_RESEARCH_ROOT / ".storage_device").exists():
        atomic_json(HDD_RESEARCH_ROOT / ".storage_device", {"root": str(HDD_RESEARCH_ROOT), "written": timestamp(), "git_head": git_head(),
                                                            "plan": PLAN_PATH, "plan_commit": PLAN_COMMIT, "device": os.stat(str(HDD_RESEARCH_ROOT)).st_dev})
    st = os.statvfs(str(HDD_RESEARCH_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "device": os.stat(str(HDD_RESEARCH_ROOT)).st_dev,
            "hdd_free_GiB": round(st.f_bavail * st.f_frsize / 2 ** 30, 1)}


def ledger_add(event: str, **kw) -> dict:
    require_run_id(); e = {"at": timestamp(), "event": event, "git_head": git_head(), "pid": os.getpid(), **kw}
    p = RUN_DIR / "ledger/events.jsonl"; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(e, default=_json_default, ensure_ascii=False) + "\n")
    return e


def ledger_events() -> list[dict]:
    p = RUN_DIR / "ledger/events.jsonl" if RUN_DIR else None
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p and p.exists() else []


def on_disk_bytes(root: Path) -> int:
    return sum(f.stat().st_size for f in Path(root).rglob("*") if f.is_file()) if Path(root).exists() else 0


def budget_snapshot() -> dict:
    ev = ledger_events()
    cpu_s = float(sum(float(e.get("cpu_seconds", 0) or 0) for e in ev))
    disk = on_disk_bytes(RUN_DIR) if RUN_DIR and RUN_DIR.exists() else 0
    return {"cpu_seconds_used": round(cpu_s, 1), "wall_seconds_cap": RESOURCE["wall_seconds"], "n_events": len(ev),
            "hdd_on_disk_GiB": round(disk / 2 ** 30, 4), "hdd_cap_GiB": RESOURCE["disk_gib"], "gpu_seconds_cap": RESOURCE["gpu_seconds"], "gpu_seconds_used": 0.0,
            "cpu_threads": RESOURCE["cpu_threads"]}


def check_budget(planned_seconds: float = 0.0) -> dict:
    b = budget_snapshot()
    if b["cpu_seconds_used"] + planned_seconds > RESOURCE["wall_seconds"]:
        raise PermissionError(f"R3.0 CPU budget stop: used {b['cpu_seconds_used']} s + planned {planned_seconds:.1f} s > {RESOURCE['wall_seconds']} s")
    if b["hdd_on_disk_GiB"] + 0.05 > RESOURCE["disk_gib"]:
        raise PermissionError(f"R3.0 disk budget stop: {b['hdd_on_disk_GiB']} GiB on disk near cap {RESOURCE['disk_gib']} GiB")
    return b


def state_file() -> Path:
    return RUN_DIR / "state.json"


def read_state() -> dict:
    return read_json(state_file()) if state_file().exists() else {"state": None, "history": []}


def set_state(new: str, **kw) -> dict:
    if new not in STATES:
        raise ValueError(f"unknown R3.0 state {new!r}")
    st = read_state(); st["history"].append({"state": st.get("state"), "at": timestamp(), "git_head": git_head()})
    st.update(state=new, at=timestamp(), git_head=git_head(), **kw); atomic_json(state_file(), st)
    ledger_add("note", stage="state", state=new)
    return st


def mark_blocked(name: str, reason: str) -> None:
    (RUN_DIR / name).write_text(f"{timestamp()} {reason}\n")
    ledger_add("note", stage="blocked", name=name, reason=reason[:1500])
    try:
        set_state("R30_BLOCKED", blocked=name, reason=reason[:1500])
    except Exception:  # noqa: BLE001
        pass


def blocked_marker() -> str | None:
    if RUN_DIR is None:
        return None
    for p in sorted(RUN_DIR.glob("BLOCKED*")):
        if p.is_file():
            return p.name
    return None


def stage_manifest(stage: str) -> Path:
    return RUN_DIR / stage / "manifest.json"


def stage_sha(stage: str, name: str) -> str:
    m = read_json(stage_manifest(stage))
    return m["artefacts"][name]["sha256"]


def set_threads(n: int = RESOURCE["cpu_threads"]) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)
