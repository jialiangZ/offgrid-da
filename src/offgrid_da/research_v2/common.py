"""Research V2 · R0 + R1a (Arches-only decade NC) — shared paths, frozen references, ledger and guards.

Plan: ``docs/RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md`` @ ``de7163b`` (indexed at ``4603c90``); experiment ID ``research_v2_r0_r1a``.
Everything new lives under ``outputs/research_v2_r0_r1a/<UTC-run-id>/`` which physically sits on the HDD array in its own research
root (never inside the D5 data root).  The D5 pipeline (``offgrid_da.dataset_v2.plan_e``) is reused read-only: trusted calendar,
role resolution, canonical paths, published manifests and the terminal NC loader.  Nothing here modifies D5 code, signatures,
``PURPOSES``, the 2023 seal or any old artefact.

Hard limits (plan §1): GPU 2 / 3 only (one card per process, UUID verified, ``cuda:0`` inside the process), ≤ 36 GPU·h in total
(R0 ≤ 2, R1a ≤ 34), ≤ 4 CPU workers, MemoryHigh ≤ 48 GiB, HDD new peak ≤ 20 GiB, NVMe new 0, HDD I/O ≤ ~50 MiB/s shared share.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EXP_ID = "research_v2_r0_r1a"
PLAN_PATH = "docs/RESEARCH_V2_R0_R1A_ARCHES_ONLY_PLAN.md"
PLAN_COMMIT = "de7163bf8865b443a5cee74e4651160450e72835"
PLAN_INDEX_COMMIT = "4603c90a121c410d730ed12c65b606b45e9a03fe"
PLAN_SHA256 = "349b75db6728021944f412ae4f7c5942886bcfd58737e1fcd4f5ab9b71e5b48e"          # content sha of the plan file at de7163b
RESEARCH_BASELINE = "9c3b772944906ff0c10d3bd1cd1f446f40f1c3bf"                           # research-side designated baseline (D5.3b final main)
D5_RUN_ID = "20261221b"                                                                   # the frozen D5 run root (read-only)

RUN_ID = os.environ.get("OFFGRID_DA_RESEARCH_V2_RUN_ID", "20261223T144428Z")              # UTC run id fixed at pre-registration

HDD_MOUNT = Path("/home/user/hdd")
HDD_RESEARCH_ROOT = HDD_MOUNT / "jialiang/offgrid-da/data/research_v2_r0_r1a"              # independent research HDD root
RUN_DIR = HDD_RESEARCH_ROOT / RUN_ID
LOGICAL_ROOT = ROOT / "outputs/research_v2_r0_r1a"
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID

# ---------------------------------------------------------------------------------------------- frozen references (R0.0.1)
FROZEN = {
    "ready_for_d5_signature": "1b6ffde3be94e34fbcb1db8dd51e069d987c1c740e7acf52738dd1c27068d026",
    "pipeline_code_sha256": "772b4ae07e0051b1fe284be5c78fffb13cc048b355f56adb0db3bc9945de39b3",
    "nc_freeze_release_signature": "c46743745f7461a13d476e1f10ccb84c65a13a461e3085535006bac8641a027f",   # release signature bound into freeze/NC_status.json
    "state_stats_sha256": "f5c5902a4397dd10327a01a9ad98ce5dc460d662d2aca99b1b7bcfcdecafad9f",
    "loss_weights_sha256": "78468c70dad0c07cc0b17c4d21b5a3836a85b15f978ea89e25957bc883d55aaa",
    "sealed_2023_sha256": "bbdf609cb159cf72bcef4daf1594ce23f45b78629518fbfa917d97453e69b113",
    "sealed_superseded_sha256": "bde3d1f4fbecb4e4f9fcf2261624609e66a39b764ff7da4579ee8e1bc06e09e4",
    "seal_successor_sha256": "c6e501d673c3c39a0eba5a5b17629c9931641be81b8b855b977ee2dc22018872",
    "aifs_checkpoint_sha256": "6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c",
    "calendar_signature": "ab543db6723d97eb687224420475cbb80268e6ab0fef08286d4d21e3bb6a229b",
    "active_calendar_signature": "8467e924",                                                # prefix recorded in DATASET_V2.md; full value compared at audit time
    "thresholds_e2_sha256": "1422a6bcad6552da859829be958322168d56eafa854c74d0ec626a258ed25a7e",
    "v1_0_1_manifest": "outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json",
    "static_npz_sha256": "42db637869a95a0624867f30b077a5bb8a69ea5d9fbf7489da80a689a43922c9",
    "phase1a_static_standardization": "outputs/phase1a_nc_selection/20261219/preflight/static_standardization.json",
    "old_a_runs": "outputs/phase1a_nc_selection/20261219/runs/A",                         # s42 / s43 best.pt — read-only historical anchors
    "old_a_normalization": "outputs/single_da_12_aifs_background/normalization.json",      # legacy (2018–2020) moments: ONLY to drive the old-A reference
    "aifs_contract": "configs/forecast/aifs_single_1_1_6h_contract.json",
    "era5_arches_dir": "experiments/archesweather-reproduction/data/era5_240/full",        # 2017–2023 WB2 1.5° shards (read-only)
    "aifs_inputs_2020": "experiments/aifs-background/data/aifs_inputs/2020",
    "aifs_constants": "experiments/aifs-background/data/aifs_inputs/constants_0p25.npy.zst",
}

# ---------------------------------------------------------------------------------------------- R0.2 fixed cycles (plan §4)
R0_TABLE_A = ["20200105T00Z", "20200105T06Z", "20200105T12Z", "20200105T18Z", "20200705T00Z", "20200705T06Z", "20200705T12Z", "20200705T18Z"]
R0_TABLE_B = ["20200105T00Z", "20200120T06Z", "20200405T12Z", "20200420T18Z", "20200705T00Z", "20200720T06Z", "20201005T12Z", "20201020T18Z"]

# ---------------------------------------------------------------------------------------------- R1a frozen recipe (plan §6)
R1A = {
    "seeds": {"A0": 42, "A1": 42, "A_star": 43},
    "model_config": {"d": 96, "heads": 4, "n_enc": 3, "n_coarse": 3, "n_dec": 3, "mlp_ratio": 4, "window_fine": (6, 8), "window_coarse": (6, 10)},
    "expected_parameters": 4209880,
    "batch_size": 1, "lr": 3e-4, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "amsgrad": False, "grad_clip": 1.0,
    "warmup_steps": 500, "max_updates": 73060, "updates_per_epoch": 14612, "max_epochs": 5, "lr_floor_fraction": 0.05,
    "validate_every": 7306, "max_validations": 10, "ema_decay": 0.999, "early_stop_patience": 3, "min_delta": 0.0,
    "droppath_max": 0.10, "n_arches_pairs": 9,
    "train_fit_cycles": 192,
    "boot_n": 5000, "boot_seed": 20261223, "boot_block_days": 7, "boot_sensitivity": (3, 7, 14),
}
THRESHOLDS = {"vs_bg_pct": 0.1, "vs_old_a_pct": 0.1, "wind_vs_old_a_pct": 0.5, "t2m_mslp_vs_old_a_pct": 0.5, "ocean_06_18_wind_vs_old_a_pct": 1.0,
              "group_vs_old_a_review_pct": 1.0, "adjacent_level_review": {"n_levels": 3, "pct": 1.0}, "last_vs_best_pct": 0.3, "unstable_improvement_pct": 0.1}
BUDGET = {"gpu_hours_total": 36.0, "gpu_hours_r0": 2.0, "gpu_hours_r1a": 34.0, "cpu_workers": 4, "memory_high_GiB": 48, "hdd_peak_GiB": 20, "nvme_new_GiB": 0,
          "hdd_io_MiB_s": 50, "gpu_indices_allowed": (2, 3), "lru_cache_GiB": 12}
STATES = ["PREREGISTERED", "R0_PASS/READY_FOR_R1A", "R1a.0_PASS", "A0_s42", "optional_A1_s42", "A*_s43", "R1A_CANDIDATE_PASS", "R1A_FAIL", "MANUAL_REVIEW", "INCONCLUSIVE", "BLOCKED",
          "R1A4_PREREGISTERED", "R1A4_D1_DONE", "R1A4_D2_S42", "R1A4_D2_DONE", "R1A4_D3_S42", "R1A4_D3_DONE", "R1A4_CANDIDATE_PASS", "R1A4_MANUAL_REVIEW", "R1A4_FAIL", "R1A4_INCONCLUSIVE", "R1A4_BLOCKED"]

# ---------------------------------------------------------------------------------------------- helpers (same conventions as plan_e.common)
def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def sha256_file(path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    import numpy as np
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if bool(o == o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple, frozenset)):
        return sorted(o) if isinstance(o, (set, frozenset)) else list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def atomic_json(path, value) -> None:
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


def git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except Exception:  # noqa: BLE001
        return True


def git_file_last_commit(path: str) -> str | None:
    try:
        return subprocess.check_output(["git", "log", "-1", "--format=%H", "--", path], cwd=ROOT, text=True).strip() or None
    except Exception:  # noqa: BLE001
        return None


def plan_checks() -> dict:
    """The plan file is the one at ``PLAN_COMMIT`` (content sha) and the commit is an ancestor of HEAD."""
    p = ROOT / PLAN_PATH
    sha = sha256_file(p) if p.exists() else None
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", PLAN_COMMIT, "HEAD"], cwd=ROOT).returncode == 0
    return {"path": PLAN_PATH, "exists": p.exists(), "content_sha256": sha, "content_sha256_ok": sha == PLAN_SHA256, "commit": PLAN_COMMIT,
            "commit_is_ancestor_of_HEAD": anc, "last_commit_touching_plan": git_file_last_commit(PLAN_PATH), "ok": bool(p.exists() and sha == PLAN_SHA256 and anc)}


# ---------------------------------------------------------------------------------------------- research run root (HDD, device-guarded)
def device_of(path) -> dict:
    from ..dataset_v1.storage import device_of as _d
    return _d(Path(path))


def ensure_run_root(create: bool = True) -> dict:
    """Create (once) the independent HDD research root and the logical ``outputs/research_v2_r0_r1a`` symlink; refuse any path that is not
    on the HDD device or that would land inside the D5 data root."""
    from ..dataset_v1.storage import assert_hdd_mounted, StorageError
    assert_hdd_mounted()
    if "dataset_v2_plan_e" in str(HDD_RESEARCH_ROOT):
        raise StorageError("the research root must not live inside the D5 data root")
    if create:
        HDD_RESEARCH_ROOT.mkdir(parents=True, exist_ok=True)
        for d in ("prereg", "r0", "r0/writeback", "r1a", "ledger", "logs", "tables"):
            (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
        if not LOGICAL_ROOT.exists() and not LOGICAL_ROOT.is_symlink():
            os.symlink(HDD_RESEARCH_ROOT, LOGICAL_ROOT)
    if LOGICAL_ROOT.resolve() != HDD_RESEARCH_ROOT.resolve():
        raise StorageError(f"{LOGICAL_ROOT} resolves to {LOGICAL_ROOT.resolve()} — expected {HDD_RESEARCH_ROOT}")
    marker = HDD_RESEARCH_ROOT / ".storage_device"
    d = device_of(HDD_RESEARCH_ROOT)
    if create and not marker.exists():
        atomic_json(marker, {"root": str(HDD_RESEARCH_ROOT), **d, "written": timestamp(), "git_head": git_head(), "plan": PLAN_PATH, "plan_commit": PLAN_COMMIT})
    m = read_json(marker) if marker.exists() else None
    if m and m.get("st_dev") != d.get("st_dev"):
        raise StorageError(f"research root device {d.get('st_dev')} != marker {m.get('st_dev')}")
    st = os.statvfs(str(HDD_RESEARCH_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "resolved": str(RUN_DIR.resolve()), "device": d, "hdd_free_TiB": round(st.f_bavail * st.f_frsize / 2 ** 40, 3),
            "mode": oct(RUN_DIR.stat().st_mode & 0o777) if RUN_DIR.exists() else None}


def on_disk_bytes(root: Path) -> int:
    """Bytes of regular files under ``root`` that are not hard-link duplicates of the same inode (HDD peak accounting)."""
    seen = set(); total = 0
    for dp, dn, fn in os.walk(root, followlinks=False):
        for f in fn:
            p = Path(dp) / f
            try:
                st = p.lstat()
            except OSError:
                continue
            if p.is_symlink() or not p.is_file():
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key); total += st.st_size
    return total


# ---------------------------------------------------------------------------------------------- research code signature (bound into every run / checkpoint)
RESEARCH_CODE_FILES = sorted((ROOT / "src/offgrid_da/research_v2").glob("*.py")) + [ROOT / "scripts/research_v2_r1a_train.py", ROOT / "scripts/research_v2_r1a_smoke.py"]


def research_code_sha256() -> dict:
    import hashlib
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in RESEARCH_CODE_FILES if p.exists()}
    h = hashlib.sha256("".join(files[k] for k in sorted(files)).encode()).hexdigest()
    return {"files": files, "sha256": h}


# ---------------------------------------------------------------------------------------------- ledger (GPU·h, bytes, notes) — the D5 ledger is not touched
def ledger_add(event: str, **kw) -> dict:
    e = {"at": timestamp(), "event": event, "git_head": git_head(), "pid": os.getpid(), **kw}
    (RUN_DIR / "ledger").mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "ledger/events.jsonl").open("a") as f:
        f.write(json.dumps(e, default=_json_default, ensure_ascii=False) + "\n")
    return e


def ledger_events() -> list[dict]:
    p = RUN_DIR / "ledger/events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def gpu_hours_used(phase: str | None = None) -> float:
    ev = ledger_events()
    if phase:
        ev = [e for e in ev if e.get("phase") == phase]
    return sum(float(e.get("gpu_seconds", 0) or 0) for e in ev) / 3600


def budget_snapshot(phase: str | None = None) -> dict:
    used = gpu_hours_used(phase)
    return {"gpu_hours_used": round(used, 4), "gpu_limit_hours": BUDGET["gpu_hours_r0"] if phase == "R0" else (BUDGET["gpu_hours_r1a"] if phase == "R1a" else BUDGET["gpu_hours_total"]),
            "hdd_on_disk_bytes": on_disk_bytes(RUN_DIR) if RUN_DIR.exists() else 0, "hdd_on_disk_GiB": round(on_disk_bytes(RUN_DIR) / 2 ** 30, 3) if RUN_DIR.exists() else 0.0,
            "hdd_peak_limit_GiB": BUDGET["hdd_peak_GiB"], "nvme_new_GiB": 0.0, "n_events": len(ledger_events())}


def check_gpu_budget(phase: str, planned_gpu_seconds: float) -> dict:
    b = budget_snapshot(phase)
    if (b["gpu_hours_used"] * 3600 + planned_gpu_seconds) / 3600 > b["gpu_limit_hours"]:
        raise PermissionError(f"GPU budget stop ({phase}): {b['gpu_hours_used']} h used + {planned_gpu_seconds / 3600:.2f} h planned > {b['gpu_limit_hours']} h")
    return b


def ai_assist_log(date: str, artifact: str, assistance: str, verification: str) -> dict:
    """Four-field disclosure record for AI-assisted work (plan §2.4)."""
    rec = {"date": date, "artifact_or_commit": artifact, "assistance": assistance, "independent_or_manual_verification": verification}
    with (RUN_DIR / "ledger/ai_assist.jsonl").open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# ---------------------------------------------------------------------------------------------- GPU guard (AGENTS.md + plan §1)
def gpu_snapshot() -> list[dict]:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    out = []
    for line in r.stdout.strip().splitlines():
        idx, uuid, name, used, util = [x.strip() for x in line.split(",")]
        out.append({"index": int(idx), "uuid": uuid, "name": name, "memory_used_MiB": int(used.split()[0]), "utilization_pct": int(util.split()[0])})
    return out


def device_guard(allowed=(2, 3), max_used_mib: int = 2000) -> dict:
    """Refuse to run unless ``CUDA_VISIBLE_DEVICES`` pins exactly one allowed physical GPU (index or UUID); the visible ``cuda:0`` must carry
    that card's UUID and the card must be (nearly) empty.  Only ``cuda:0`` is ever used inside the process."""
    import torch
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES is not set: pin exactly one physical GPU (allowed: 2, 3)")
    cvd = cvd.strip()
    if not cvd or "," in cvd or cvd.lower() == "all":
        raise RuntimeError(f"refusing CUDA_VISIBLE_DEVICES={cvd!r}: exactly one physical index or UUID is required (allowed: {allowed})")
    gpus = {g["index"]: g for g in gpu_snapshot()}
    by_uuid = {g["uuid"].lower(): g for g in gpus.values()}
    phys = None
    if cvd.isdigit():
        phys = int(cvd)
    else:
        u = cvd.lower(); u = u[4:] if u.startswith("gpu-") else u
        hit = [g for g in gpus.values() if g["uuid"].lower().endswith(u) or u in g["uuid"].lower()]
        phys = hit[0]["index"] if len(hit) == 1 else None
    if phys is None or phys not in allowed:
        raise RuntimeError(f"physical GPU {cvd!r} is not allowed (allowed {allowed}; GPU 0/1 are reserved for other users)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    uuid_torch = str(props.uuid).lower(); uuid_torch = uuid_torch[4:] if uuid_torch.startswith("gpu-") else uuid_torch
    g = gpus[phys]; uuid_smi = g["uuid"].lower(); uuid_smi = uuid_smi[4:] if uuid_smi.startswith("gpu-") else uuid_smi
    if uuid_smi != uuid_torch:
        raise RuntimeError(f"device mismatch: CUDA_VISIBLE_DEVICES={cvd} is nvidia-smi UUID {uuid_smi} but cuda:0 is {uuid_torch}")
    if g["memory_used_MiB"] > max_used_mib:
        raise RuntimeError(f"physical GPU {phys} already has {g['memory_used_MiB']} MiB in use (> {max_used_mib}); refusing to share a busy card")
    return {"physical_index": phys, "uuid": uuid_torch, "name": props.name, "cuda_visible_devices": cvd, "memory_used_MiB_at_start": g["memory_used_MiB"],
            "memory_total_MiB": int(props.total_memory / 2 ** 20), "utilization_percent_at_start": g["utilization_pct"], "torch_cuda_version": torch.version.cuda,
            "total_memory_GiB": round(props.total_memory / 2 ** 30, 2), "torch_version": torch.__version__, "inside_process_device": "cuda:0"}


def pick_idle_gpu(preferred: int = 3) -> dict:
    gpus = {g["index"]: g for g in gpu_snapshot()}
    for idx in (preferred, 2 if preferred == 3 else 3):
        g = gpus.get(idx)
        if g and idx in BUDGET["gpu_indices_allowed"] and g["memory_used_MiB"] < 1024 and g["utilization_pct"] < 10:
            return g
    raise RuntimeError(f"no idle allowed GPU (2/3): {gpus}")


def shared_load_snapshot() -> dict:
    """CPU load, memory, HDD throughput peers (other users' heavy processes) — recorded before every evaluation point (plan §1)."""
    import re
    la = os.getloadavg()
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
            mem[k] = int(v.split()[0]) / 2 ** 20
    procs = subprocess.run(["ps", "-eo", "user,pcpu,rss,args", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[:8]
    return {"at": timestamp(), "loadavg_1_5_15": list(la), "n_cpu": os.cpu_count(), "mem_GiB": mem, "gpus": gpu_snapshot(), "top_cpu_processes": procs}


# ---------------------------------------------------------------------------------------------- STOP / BLOCKED (research run dir only)
def stop_requested() -> bool:
    return (RUN_DIR / "STOP").exists()


def blocked() -> str | None:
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
