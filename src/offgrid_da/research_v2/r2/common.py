"""Research V2 · R2 — 48-cycle AIFS +6 h forecast-value pilot (plan docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md).

Independent experiment id / run root / ledger / state machine / budget.  No training, no cycling, no 2022/2023 numerics.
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

from .. import common as R
from ...dataset_v2.plan_e import common as C

ROOT = R.ROOT
EXP_ID = "research_v2_r2_forecast_value"
PLAN_PATH = "docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md"
PLAN_COMMIT = "d9dbce366be9efa241e4c68e29d892ff18356072"
PLAN_INDEX_COMMIT = "a2a72a17a8dc38c500619698d3c95a1fc04ba734"
PLAN_CONTENT_SHA256 = "0a3b4458e36c47e223cf11c0e45dcfa0121c6547097fdcbbb01d331362f054cb"
BASELINE = "b495a19f8b691413dfd205f4b56d189900f2024a"
CANDIDATE_MANIFEST = "docs/experiment_logs/research_v2_r1b_fix_tables/s43_confirmation/p3/candidate_manifest.json"
CANDIDATE_MANIFEST_SHA256 = "c5085ad38712734e08ad984d1769057c5d2190da3af8a44cc6b4991803fca8fc"
CANDIDATE_COMMIT = "27407e70e224314b0e305b4f8ebd4a778e41d7e2"
DECISION_SHA256 = "a5a3c280448c5cb3e0d7e6b5d2d5e3214f0e95580815f05e21907e20ac297823"

# ---------------------------------------------------------------------------------------------- root / run id / ledger
HDD_RESEARCH_ROOT = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r2_forecast_value"
LOGICAL_ROOT = ROOT / "outputs/research_v2_r2_forecast_value"
RUN_ID = os.environ.get("OFFGRID_DA_R2_RUN_ID")
RUN_DIR = HDD_RESEARCH_ROOT / RUN_ID if RUN_ID else None
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID if RUN_ID else None
BUDGET_GPU_SECONDS = 4 * 3600.0                  # 14,400 GPU s for the whole R2 round (new ledger, no old reuse)
DEVICE_INDICES = (2, 3)
CPU_WORKERS = 4
MEMORY_HIGH_GIB = 48
HDD_PEAK_GIB = 20

# ---------------------------------------------------------------------------------------------- fixed cohort (plan §1.1)
def fixed_cycles() -> list[dict]:
    rows = []
    for month in range(1, 13):
        for hour in (0, 6, 12, 18):
            t = pd.Timestamp(f"2021-{month:02d}-05 {hour:02d}:00")
            phase_idx = (0, 6, 12, 18).index(hour)
            rows.append({
                "sample_id": t.strftime("%Y%m%dT%HZ"), "valid_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "init_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "t_minus_12": (t - pd.Timedelta(hours=12)).strftime("%Y%m%d%H"), "t_minus_6": (t - pd.Timedelta(hours=6)).strftime("%Y%m%d%H"),
                "frame_dependency_utc": (t - pd.Timedelta(hours=12)).strftime("%Y-%m-%dT%H:%M:%SZ"), "frame_utc": (t - pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_t_plus_6_utc": (t + pd.Timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ"), "target_stamp_t": t.strftime("%Y%m%dT%H"),
                "target_stamp_t6": (t + pd.Timedelta(hours=6)).strftime("%Y%m%dT%H"),
                "month": month, "day": 5, "hour": hour, "phase_index": phase_idx, "season": season_of(month),
                "cluster": month - 1, "cluster_date": t.strftime("%Y-%m-%d"), "role": "validation", "year": 2021,
            })
    return rows


def season_of(month: int) -> str:
    return "DJF" if month in (12, 1, 2) else "MAM" if month in (3, 4, 5) else "JJA" if month in (6, 7, 8) else "SON"


CYCLES = fixed_cycles()
FIXED_IDS = tuple(r["sample_id"] for r in CYCLES)
DIAG_IDS = ("20210105T00Z", "20210405T00Z", "20210705T00Z", "20211005T00Z")
SEASONS = ("DJF", "MAM", "JJA", "SON")
N_CLUSTERS = 12

# arms: BG shared + 2 seeds × 3 frozen candidate arms
ARMS = ("BG", "NC42", "NC43", "META42", "META43", "REAL42", "REAL43")
ARM_INFO = {
    "BG": {"seed": 0, "kind": "bg"},
    "NC42": {"seed": 42, "kind": "NC"}, "NC43": {"seed": 43, "kind": "NC"},
    "META42": {"seed": 42, "kind": "META"}, "META43": {"seed": 43, "kind": "META"},
    "REAL42": {"seed": 42, "kind": "REAL"}, "REAL43": {"seed": 43, "kind": "REAL"},
}
SEEDS = (42, 43)
KIND_OF_ARM = {"NC42": "NC", "NC43": "NC", "META42": "META", "META43": "META", "REAL42": "REAL", "REAL43": "REAL"}
PAIRS = {
    "REAL_vs_META": {"ref": "META", "new": "REAL"},
    "REAL_vs_NC": {"ref": "NC", "new": "REAL"},
    "META_vs_NC": {"ref": "NC", "new": "META"},
    "REAL_vs_BG": {"ref": "BG", "new": "REAL"},
    "NC_vs_BG": {"ref": "BG", "new": "NC"},
    "META_vs_BG": {"ref": "BG", "new": "META"},
}
PRIMARY_PAIRS = ("REAL_vs_META", "REAL_vs_NC")
MAIN_METRIC = "T2M"
SEVEN = ("Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850")
SCREEN_MIN_PCT = 0.10

# bootstrap: season-stratified clusters (3 months/seasons, sample 3 with replacement per season, keep all 4 phases)
BOOT = {"n": 5000, "seed": 20261223, "per_season": 3, "n_clusters": N_CLUSTERS, "keep_phases": (0, 6, 12, 18)}

# ---------------------------------------------------------------------------------------------- candidate anchors (candidate manifest @ 27407e7)
A0_ROOT = R.HDD_RESEARCH_ROOT / "20261223T144428Z"                   # old R0/R1a root (read-only)
OLD_R1B_RUN_DIR = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r1b/20261225T182136Z"
OLD_FIX_RUN_DIR = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r1b_fix/20261225T072101Z"
NEW_FIX_RUN_DIR = R.HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r1b_fix/20261227T021518Z"

CANDIDATES = {
    42: {
        "A0": {"path": A0_ROOT / "r1a/A0_s42/best.pt", "sha256": "8bfdb03ac601b859bd949fca350db28e2680343c05863856e5894f9e20d8dbb3", "score_J": 0.9146292425569511},
        "META": {"path": OLD_R1B_RUN_DIR / "b3/META_s42/best.pt", "sha256": "d10edc7bb7882187b9f0193af2642b276676c0379ffcbf6680cb6fbec984a922", "score_J": 0.9130958890253001},
        "REAL": {"path": OLD_FIX_RUN_DIR / "f2/REAL_s42_fix/best.pt", "sha256": "37be17c8ac96945bf036fa1e9c50b5cd4626434c1071d2c145c7f6405a1c3c61", "score_J": 0.9111819305801576},
        "obs_stats": {"path": OLD_R1B_RUN_DIR / "b1/obs_stats_s42.json", "content_sha256": "f17ca2d67040a1139deb91faf9b4ec93f1911cf5d866cfdf75b41ce8fb89f7f2"},
    },
    43: {
        "A0": {"path": A0_ROOT / "r1a/A0_s43/best.pt", "sha256": "5aa38cd5af0db883e7a09b81b16a83e165cc4dc993738ad76bc0ccd347df3990", "score_J": 0.9144394647229902},
        "META": {"path": OLD_R1B_RUN_DIR / "b3/META_s43/best.pt", "sha256": "d0ee72adef4aadadde7dddd33fd9a245d067cca88de890066ee57533a4c20cb2", "score_J": 0.9131270535797411},
        "REAL": {"path": NEW_FIX_RUN_DIR / "s43/f2/REAL_s43_fix/best.pt", "sha256": "36100b80ec94cdaf1563c68931e9c16c29e544634a8b308cf424a862ab4d1006", "score_J": 0.9108717804039149},
        "obs_stats": {"path": OLD_R1B_RUN_DIR / "b1/obs_stats_s43.json", "content_sha256": "6e33609d350dfd62138074503ee2a0b56f01293791c6e1cbde39b7571246e17b"},
    },
}
CANDIDATE_OBS_STATS_FILE_SHA = {
    str(OLD_R1B_RUN_DIR / "b1/obs_stats_s42.json"): "fa52463542455cce228ca7b06e03638480d14b5929e2062122bebe281f37ef11",
    str(OLD_R1B_RUN_DIR / "b1/obs_stats_s43.json"): "55860c3c795400b1c4b360893bbfac87590e40b382f9d5cf96963b84a615bd5f",
}
# S43 full scoring records (READ-ONLY reference for the archived-xb lead0 reproduction check on the 48 cycles)
S43_RECORDS = {
    42: {"jsonl": NEW_FIX_RUN_DIR / "s43/p3/s42/final_s42.jsonl", "json": NEW_FIX_RUN_DIR / "s43/p3/s42/final_s42.json"},
    43: {"jsonl": NEW_FIX_RUN_DIR / "s43/p3/s43/final_s43.jsonl", "json": NEW_FIX_RUN_DIR / "s43/p3/s43/final_s43.json"},
}

# frozen references (read-only)
FROZEN_REF = {
    "thresholds_e2": {"path": C.RUN_DIR / "calibration/thresholds_e2.json", "sha256": "3cb5335943bd11c463756f64c8ac0d8523837fd461dd1f9d7395126455b031e8",
                      "content_sha256": R.FROZEN["thresholds_e2_sha256"]},
    "state_stats": {"path": C.RUN_DIR / "stats/state_stats.json", "sha256": R.FROZEN["state_stats_sha256"]},
    "loss_weights": {"path": C.RUN_DIR / "stats/loss_weights.json", "sha256": R.FROZEN["loss_weights_sha256"]},
    "static_npz": {"path": ROOT / "outputs/dataset_v1/static/static_1p5.npz", "sha256": R.FROZEN["static_npz_sha256"]},
    "static_manifest": {"path": ROOT / "outputs/dataset_v1/static/manifest.json", "sha256": "e899f932a08e00fceb5318e87bdb5e480dd3695ce2f58fd2ac7a47c3535acb43"},
    "static_standardization": {"path": ROOT / "outputs/phase1a_nc_selection/20261219/preflight/static_standardization.json", "sha256": "c27c61c33fe1eef29da2a84fb530662475b3af6f01e487f5cd79402b66c95cbc"},
    "v1_freeze": {"path": ROOT / "outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json", "sha256": "25dbc8f785dda6b04e5d7420ce233df45d594d1b8a2cffa3634b27b91c6f57b3"},
    "v1_backgrounds_manifest": {"path": ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json", "sha256": None},
    "v1_metar_manifest": {"path": ROOT / "outputs/dataset_v1/cycles/metar/manifest.json", "sha256": None},
    "v1_aircraft_manifest": {"path": ROOT / "outputs/dataset_v1/cycles/aircraft/manifest.json", "sha256": None},
    "v1_drifter_manifest": {"path": ROOT / "outputs/dataset_v1/cycles/drifter/manifest.json", "sha256": None},
    "v1_metar_stations": {"path": ROOT / "outputs/dataset_v1/cycles/metar/stations.csv", "sha256": "74ae9963d276e49bab4a24bba73f7d01191a6b933e239c5e1f80bbcc5825cc87"},
    "aifs_contract": {"path": ROOT / "configs/forecast/aifs_single_1_1_6h_contract.json", "sha256": None},
    "aifs_checkpoint": {"path": C.AIFS_CKPT, "sha256": C.CKPT_SHA},
    "aifs_constants": {"path": C.CONSTANTS, "sha256": None},
    "aifs_inputs_2021_meta": {"path": ROOT / "experiments/aifs-background/data_manifests/aifs_inputs_2021_meta.json", "sha256": None},
    "plan": {"path": ROOT / PLAN_PATH, "sha256": PLAN_CONTENT_SHA256},
    "candidate_manifest": {"path": ROOT / CANDIDATE_MANIFEST, "sha256": CANDIDATE_MANIFEST_SHA256},
}
# 2021 ERA5 shard SHAs inherited read-only from the R1b-fix run ledger (stat-bound; no re-hash of 3.5 GB shards at prereg)
ERA5_INHERITED_LEDGER = NEW_FIX_RUN_DIR / "b1/era5_shard_shas.json"
ERA5_DIR = C.ERA5_ARCHES_DIR
STATIC_NPZ = C.STATIC_NPZ
AIFS_INPUTS_2021 = C.AIFS_INPUTS / "2021"
AIFS_CONSTANTS = C.CONSTANTS
AIFS_CKPT = C.AIFS_CKPT
AIFS_CONTRACT = ROOT / "configs/forecast/aifs_single_1_1_6h_contract.json"
AIFS_VENV_PY = C.AIFS_VENV_PY
REPO_PY = C.REPO_PY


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
        raise RuntimeError("OFFGRID_DA_R2_RUN_ID is not set (pre-registration fixes the UTC run id)")
    return RUN_ID


def ensure_run_root(create: bool = True) -> dict:
    from ...dataset_v1.storage import assert_hdd_mounted, device_of, StorageError
    assert_hdd_mounted(); require_run_id()
    if "dataset_v2_plan_e" in str(HDD_RESEARCH_ROOT) or "research_v2_r1b" in str(HDD_RESEARCH_ROOT):
        raise StorageError("the R2 root must be independent of the D5 / R1b roots")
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
            raise StorageError(f"R2 root device {d.get('st_dev')} != marker {m.get('st_dev')}")
    st = os.statvfs(str(HDD_RESEARCH_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "resolved": str(RUN_DIR.resolve()), "device": d,
            "hdd_free_GiB": round(st.f_bavail * st.f_frsize / 2 ** 30, 1)}


def on_disk_bytes(root: Path) -> int:
    return R.on_disk_bytes(Path(root))


# ---------------------------------------------------------------------------------------------- ledger / budget (only R2 root)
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
        raise PermissionError(f"R2 GPU budget stop: used {b['gpu_seconds_used']} s + planned {planned_seconds:.1f} s + reserve {reserve:.1f} s > {BUDGET_GPU_SECONDS} s")
    return b


# ---------------------------------------------------------------------------------------------- state machine
STATES = ("R2_PREREGISTERED", "R2_READY_FOR_FORECAST", "R2_FORECAST_COMPLETE", "R2_PILOT_POSITIVE", "R2_PILOT_NEGATIVE",
          "R2_PILOT_INCONCLUSIVE", "R2_BLOCKED")


def state_file() -> Path:
    return RUN_DIR / "state.json"


def read_state() -> dict:
    return read_json(state_file()) if state_file().exists() else {"state": None, "history": []}


def set_state(new: str, **kw) -> dict:
    if new not in STATES:
        raise ValueError(f"unknown R2 state {new!r}")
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


def mark_blocked(name: str, reason: str) -> None:
    (RUN_DIR / name).write_text(f"{timestamp()} {reason}\n")
    ledger_add("note", stage="blocked", name=name, reason=reason[:800])
    try:
        set_state("R2_BLOCKED", blocked=name, reason=reason[:800])
    except Exception:
        pass


# ---------------------------------------------------------------------------------------------- plan / candidate checks
def plan_checks() -> dict:
    p = ROOT / PLAN_PATH; sha = sha_file(p) if p.exists() else None
    anc = lambda c: subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=ROOT).returncode == 0  # noqa: E731
    return {"path": PLAN_PATH, "content_sha256": sha, "content_sha256_ok": sha == PLAN_CONTENT_SHA256, "plan_commit": PLAN_COMMIT,
            "plan_commit_is_ancestor": anc(PLAN_COMMIT), "plan_index_commit": PLAN_INDEX_COMMIT, "plan_index_commit_is_ancestor": anc(PLAN_INDEX_COMMIT),
            "baseline": BASELINE, "baseline_is_ancestor": anc(BASELINE), "git_head": git_head(),
            "ok": bool(sha == PLAN_CONTENT_SHA256 and anc(PLAN_COMMIT) and anc(PLAN_INDEX_COMMIT) and anc(BASELINE))}


def candidate_manifest_check() -> dict:
    p = ROOT / CANDIDATE_MANIFEST; sha = sha_file(p) if p.exists() else None
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", CANDIDATE_COMMIT, "HEAD"], cwd=ROOT).returncode == 0
    doc = read_json(p) if p.exists() else {}
    recomputed = {}
    if doc:
        for seed in SEEDS:
            for key, cand_key in (("A0", "a0_best_pt_sha256"), ("META", "best_pt_sha256"), ("REAL", "best_pt_sha256")):
                info = CANDIDATES[seed][key]
                recomputed[f"{seed}_{key}_present"] = Path(info["path"]).exists()
                recomputed[f"{seed}_{key}_sha256"] = sha_file(info["path"]) if Path(info["path"]).exists() else None
                recomputed[f"{seed}_{key}_ok"] = recomputed[f"{seed}_{key}_sha256"] == info["sha256"]
            # manifest key layout differs for A0 (a0_best_pt_sha256) and META/REAL (best_pt_sha256 under blocks)
            ck = doc.get("NC", {}).get(f"A0_s{seed}", {})
            recomputed[f"{seed}_manifest_NC_sha_ok"] = ck.get("best_pt_sha256") == CANDIDATES[seed]["A0"]["sha256"]
            mk = doc.get("matched_META", {}).get(f"META_s{seed}", {})
            recomputed[f"{seed}_manifest_META_sha_ok"] = mk.get("best_pt_sha256") == CANDIDATES[seed]["META"]["sha256"]
            rk = doc.get("REAL", {}).get(f"REAL_s{seed}", {})
            recomputed[f"{seed}_manifest_REAL_sha_ok"] = rk.get("best_pt_sha256") == CANDIDATES[seed]["REAL"]["sha256"]
            recomputed[f"{seed}_manifest_obs_ok"] = rk.get("obs_stats_sha256") == CANDIDATES[seed]["obs_stats"]["content_sha256"]
            for kk, vv in recomputed.items():
                if kk.startswith(f"{seed}_") and kk.endswith("_ok") and not vv and kk not in ("",):
                    pass
    return {"path": CANDIDATE_MANIFEST, "content_sha256": sha, "content_sha256_ok": sha == CANDIDATE_MANIFEST_SHA256,
            "commit": CANDIDATE_COMMIT, "commit_is_ancestor": anc, "decision_sha256_expected": DECISION_SHA256,
            "anchors": recomputed, "ok": bool(sha == CANDIDATE_MANIFEST_SHA256 and anc and all(v for k, v in recomputed.items() if k.endswith("_ok")))}


def verify_candidate(seed: int, kind: str) -> dict:
    """Seed/kind binding guard for a frozen candidate checkpoint or obs stats (pure metadata check)."""
    if seed not in SEEDS or kind not in ("A0", "META", "REAL", "obs_stats"):
        raise PermissionError(f"candidate binding refused: seed {seed!r} kind {kind!r}")
    info = CANDIDATES[seed][kind]
    p = Path(info["path"])
    if not p.is_file():
        raise PermissionError(f"candidate file missing: {p}")
    actual = sha_file(p)
    if kind == "obs_stats":
        from ..r1b import data as _D
        st = _D.load_obs_stats(p, seed)
        if st["sha256"] != info["content_sha256"]:
            raise PermissionError(f"obs stats content sha mismatch for seed {seed}")
        expected_file_sha = CANDIDATE_OBS_STATS_FILE_SHA.get(str(p))
        if expected_file_sha and actual != expected_file_sha:
            raise PermissionError(f"obs stats file sha mismatch for seed {seed}")
        return {"kind": kind, "seed": seed, "path": str(p), "file_sha256": actual, "content_sha256": st["sha256"], "ok": True}
    if actual != info["sha256"]:
        raise PermissionError(f"candidate {kind} seed {seed} sha {actual} != expected {info['sha256']}")
    return {"kind": kind, "seed": seed, "path": str(p), "file_sha256": actual, "ok": True}


def frozen_ref_checks(include_hashes: bool = True) -> dict:
    out = {}
    for name, info in FROZEN_REF.items():
        p = Path(info["path"]); exists = p.is_file()
        sha = sha_file(p) if (exists and include_hashes) else None
        expected = info["sha256"]
        ok = bool(exists and (expected is None or sha == expected))
        out[name] = {"path": str(p), "exists": exists, "sha256": sha, "expected": expected, "ok": ok if expected is not None else exists}
        if name == "v1_backgrounds_manifest" and exists:
            doc = read_json(p); out[name]["checkpoint_sha256"] = doc.get("checkpoint_sha256")
            out[name]["ok"] = bool(out[name]["ok"] and doc.get("checkpoint_sha256") == C.CKPT_SHA and doc.get("complete") is True and doc.get("n_samples") == 5844)
        if name == "aifs_contract" and exists:
            doc = read_json(p); out[name]["contract_checkpoint_sha256"] = doc["checkpoint"]["sha256"]
            out[name]["ok"] = bool(out[name]["ok"] and doc["checkpoint"]["sha256"] == C.CKPT_SHA)
        if name in ("v1_metar_manifest", "v1_aircraft_manifest", "v1_drifter_manifest") and exists:
            out[name]["ok"] = bool(out[name]["ok"] and p.stat().st_size > 0)
    out["all_ok"] = all(v["ok"] for v in out.values())
    return out


def device_guard() -> dict:
    return R.device_guard(allowed=DEVICE_INDICES)


def pick_idle_gpu(preferred: int = 3) -> dict:
    return R.pick_idle_gpu(preferred=preferred)


def env_snapshot() -> dict:
    """Actual runtime versions (AIFS venv via its interpreter + repo env); metadata only."""
    code = ("import json,torch,anemoi.inference,anemoi.models,earthkit.regrid,numpy,platform;"
            "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'anemoi_inference':anemoi.inference.__version__,"
            "'anemoi_models':anemoi.models.__version__,'earthkit_regrid':earthkit.regrid.__version__,'numpy':numpy.__version__,"
            "'python':platform.python_version(),'allow_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'allow_tf32_cudnn':torch.backends.cudnn.allow_tf32}))")
    try:
        aifs = json.loads(subprocess.check_output([str(AIFS_VENV_PY), "-c", code], text=True, stderr=subprocess.PIPE, timeout=300))
    except Exception as e:  # noqa: BLE001
        aifs = {"error": repr(e)}
    try:
        repo_code = ("import json,torch,numpy,pandas,sys;"
                     "print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':numpy.__version__,'pandas':pandas.__version__,'python':sys.version.split()[0]}))")
        repo = json.loads(subprocess.check_output([str(REPO_PY), "-c", repo_code], text=True, stderr=subprocess.PIPE, timeout=180))
    except Exception as e:  # noqa: BLE001
        repo = {"error": repr(e)}
    return {"repo_env": repo, "aifs_venv": aifs, "aifs_venv_python": str(AIFS_VENV_PY), "repo_python": str(REPO_PY)}


def r2_code_files() -> list[Path]:
    return sorted((ROOT / "src/offgrid_da/research_v2/r2").glob("*.py")) + sorted((ROOT / "scripts").glob("research_v2_r2*.py")) + [ROOT / "tests/test_research_v2_r2.py"]


def code_sha256() -> dict:
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in r2_code_files() if p.exists()}
    return {"files": files, "sha256": hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest()}


def arm_binding_ok(arm: str, seed: int) -> bool:
    """A record's (arm, seed) pair must be one of the frozen 7 arms: BG seed 0; NC/META/REAL seed 42/43."""
    info = ARM_INFO.get(arm)
    if info is None:
        return False
    return int(seed) == int(info["seed"])


def record_time_semantics_ok(rec: dict, cfg: dict) -> bool:
    """Wrong lead / valid / target valid time is refused: lead0 targets t and is valid at t; +6h is valid at t+6 and targets ERA5(t+6)."""
    lead = rec.get("lead")
    if lead in ("0_archived", "0_native"):
        return rec.get("valid_utc") == cfg["valid_utc"] and rec.get("target_valid_utc") == cfg["valid_utc"] and int(rec.get("replicate", 1)) == 1
    if lead == "6":
        return rec.get("valid_utc") == cfg["valid_t_plus_6_utc"] and rec.get("target_valid_utc") == cfg["valid_t_plus_6_utc"] and int(rec.get("replicate", 0)) in (1, 2)
    return False


def code_dirty() -> bool:
    files = [str(p.relative_to(ROOT)) for p in r2_code_files() if p.exists()]
    if not files:
        return True
    out = subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT, capture_output=True, text=True).stdout
    return bool(out.strip())
