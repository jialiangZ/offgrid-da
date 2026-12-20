"""Plan E (``docs/DATASET_V2_PLAN_E.md`` @ b4eb73b, E-v1): ten-year NC training data (2008–2017) and sealed 2023 preparation.

Execution scope: D4.1 (R1–R7 fixes + 32-cycle calibration) → D5.0 (2008-01 month pilot) → D5.1 (119 months) → D5.2 (statistics,
freeze, reload) → D5.3 (2023 preparation, scoring sealed).  Output root ``outputs/dataset_v2_plan_e/<run_id>/`` on the HDD array,
versioned separately from the C+ audit (``outputs/dataset_v2_cplus/``).  The signed 26,300-cycle calendar of C+ is reused read-only;
the active calendar (2008–2023, 23,376 cycles) is a filtered view with its own signature.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

PLAN_VERSION = "E-v2"                                                # D4.2 / D5 execution rules (docs/DATASET_V2_PLAN_E_D42_D53.md); E-v1 sections 1, 3–6 and R1, R3–R7 still apply
PLAN_PATH = "docs/DATASET_V2_PLAN_E.md"
PLAN_SHA = "b4eb73bb1add065691be60fda43879bde368f004"
E2_PLAN_PATH = "docs/DATASET_V2_PLAN_E_D42_D53.md"
E2_PLAN_SHA = "216bb6b41347ffd23be3b09b72e54f33405c5079"            # method authorisation for the D4.2 calibration / validation rules
EXP_ID = "dataset_v2_cplus"
RUN_ID = os.environ.get("OFFGRID_DA_PLAN_E_RUN_ID", "20261221b")   # new run root; the E-v1 run 20261221 is read-only
READ_ONLY_RUN_IDS = ("20261221",)

HDD_MOUNT = Path("/home/user/hdd")
HDD_ROOT = HDD_MOUNT / "jialiang/offgrid-da/data/dataset_v2_plan_e"
OLD_RUN = HDD_ROOT / "20261221"                                       # E-v1 run (D4.1): read-only, reused for the 2019 calibration artefacts and the carried-over budget
LOGICAL_ROOT = ROOT / "outputs/dataset_v2_plan_e"
RUN_DIR = HDD_ROOT / RUN_ID
LOGICAL_RUN_DIR = LOGICAL_ROOT / RUN_ID

# read-only inputs (never modified)
AIFS_EXP = ROOT / "experiments/aifs-background"
OLD_CHAIN = AIFS_EXP / "run_aifs_background.py"
PREPARE_SCRIPT = AIFS_EXP / "prepare_aifs_inputs.py"
AIFS_INPUTS = AIFS_EXP / "data/aifs_inputs"
CONSTANTS = AIFS_INPUTS / "constants_0p25.npy.zst"
AIFS_CKPT = AIFS_EXP / "v1.1/aifs-single-mse-1.1.ckpt"
AIFS_VENV_PY = Path("/home/user/ssd/jialiang/offgrid-da/venv-aifs-v1.1/bin/python")
BUFR_VENV_PY = Path("/home/user/ssd/jialiang/offgrid-da/venv-bufr/bin/python")
REPO_PY = ROOT / ".venv/bin/python"
CKPT_SHA = "6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c"
CPLUS_RUN = ROOT / "outputs/dataset_v2_cplus/20261220"                 # C+ audit (calendar, remote evidence)
ERA5_ARCHES_DIR = ROOT / "experiments/archesweather-reproduction/data/era5_240/full"   # 2017–2023 local WB2/ARCO shards (read-only)
ERA5_SCRIPT = ROOT / "experiments/archesweather-reproduction/scripts/prepare_era5_1998_2020.py"
STATIC_NPZ = ROOT / "outputs/dataset_v1/static/static_1p5.npz"
DATASET_V1_INVENTORY = ROOT / "outputs/dataset_v1/raw/inventory.json"

NC_YEARS = tuple(range(2008, 2018))
DA_YEARS = (2018, 2019, 2020)
VALIDATION_YEAR = 2021
HISTORICAL_YEAR = 2022
TEST_YEAR = 2023
ACTIVE_YEARS = tuple(range(2008, 2024))
THEORETICAL_ACTIVE = {**{y: (1464 if y in (2008, 2012, 2016, 2020) else 1460) for y in ACTIVE_YEARS}}
assert sum(THEORETICAL_ACTIVE.values()) == 23376
NC_MONTHS = [(y, m) for y in NC_YEARS for m in range(1, 13)]
assert len(NC_MONTHS) == 120

BUDGET = {"external_transfer_TiB": 4.0, "gpu_hours": 36.0, "hdd_peak_TiB": 1.0, "nvme_temp_GiB": 32.0, "heavy_io_pipelines": 1, "cpu_workers": 4, "gpus": 1, "gpu_indices_allowed": (2, 3)}
BUDGET_TiB = 2 ** 40

# roles (C+ calendar) → Plan E purposes (R7).  Numeric access is only ever granted through a purpose whitelist.
ROLE_OF_YEAR = {**{y: "nc_train" for y in NC_YEARS}, **{y: "da_train" for y in DA_YEARS}, VALIDATION_YEAR: "validation", HISTORICAL_YEAR: "historical", TEST_YEAR: "primary_test"}
ROLE_FIT_YEARS = {"nc": NC_YEARS, "da": DA_YEARS, "selection": (VALIDATION_YEAR,)}
SEALED_NUMERIC_ROLES = ("validation", "historical", "primary_test")       # numeric reads of these need an explicit purpose

SURFACE_ORDER = ["10u", "10v", "2t", "msl"]
LEVEL_ORDER = ["z", "u", "v", "t", "q", "w"]
PRESSURES = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
CHANNELS_SHORT = SURFACE_ORDER + [f"{b}_{p}" for b in LEVEL_ORDER for p in PRESSURES]
ERA5_SURFACE = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
ERA5_LEVEL = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"]
CHANNEL_UNITS = {**{c: u for c, u in zip(SURFACE_ORDER, ["m/s", "m/s", "K", "Pa"])}, **{f"{b}_{p}": u for b, u in zip(LEVEL_ORDER, ["m2/s2", "m/s", "m/s", "K", "kg/kg", "Pa/s"]) for p in PRESSURES}}
assert len(CHANNELS_SHORT) == 82 and len(CHANNEL_UNITS) == 82

# statistic names of the per-channel comparison (R1) — all in the channel's physical unit
STATS = ("bias", "rmse", "abs_p99", "abs_p999", "abs_max")


# ---------------------------------------------------------------------------------------------- time helpers
def stamp_of(valid) -> str:
    v = pd.Timestamp(valid); return f"{v:%Y%m%d}T{v.hour:02d}"


def sample_id(valid) -> str:
    v = pd.Timestamp(valid); return f"{v:%Y%m%d}T{v.hour:02d}Z"


def frame_stamp(valid) -> str:
    v = pd.Timestamp(valid); return f"{v:%Y%m%d}{v.hour:02d}"


def month_cycles(year: int, month: int) -> list[pd.Timestamp]:
    return list(pd.date_range(f"{year}-{month:02d}-01 00:00", f"{year}-{month:02d}-{pd.Period(f'{year}-{month:02d}').days_in_month:02d} 18:00", freq="6h"))


def month_frames(year: int, month: int) -> list[str]:
    """Unique 0.25° frame stamps needed by the month's cycles (t−12 h and t−6 h), sorted ascending — contiguous at 6 h."""
    cyc = month_cycles(year, month); s = {frame_stamp(t - pd.Timedelta(hours=h)) for t in cyc for h in (12, 6)}
    return sorted(s)


def month_key(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------- json / sha / time
def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path, chunk: int = 8 << 20) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    import numpy as np
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if bool(o == o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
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


def env_versions() -> dict:
    out = {"repo_python": sys.version.split()[0]}
    try:
        import numpy, pandas, xarray, torch, zarr  # noqa
        out.update({"numpy": numpy.__version__, "pandas": pandas.__version__, "xarray": xarray.__version__, "torch": torch.__version__, "zarr": zarr.__version__})
    except Exception as e:  # noqa: BLE001
        out["repo_error"] = repr(e)
    try:
        code = ("import json,torch,anemoi.inference,earthkit.regrid,numpy,zstandard;"
                "print(json.dumps({'torch':torch.__version__,'anemoi_inference':anemoi.inference.__version__,'earthkit_regrid':earthkit.regrid.__version__,"
                "'numpy':numpy.__version__,'zstandard':zstandard.__version__,'cuda':torch.version.cuda,'bf16':torch.cuda.is_bf16_supported(),"
                "'allow_tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'allow_tf32_cudnn':torch.backends.cudnn.allow_tf32}))")
        out["aifs_venv"] = json.loads(subprocess.check_output([str(AIFS_VENV_PY), "-c", code], text=True, stderr=subprocess.DEVNULL, timeout=180))
    except Exception as e:  # noqa: BLE001
        out["aifs_venv_error"] = repr(e)
    return out


# ---------------------------------------------------------------------------------------------- run root (HDD-first) + GPU
def ensure_run_root(create: bool = True) -> dict:
    from ...dataset_v1.storage import assert_hdd_mounted, StorageError
    assert_hdd_mounted()
    if RUN_ID in READ_ONLY_RUN_IDS:
        raise StorageError(f"run {RUN_ID} is the read-only E-v1 run — new work must use a new run id (OFFGRID_DA_PLAN_E_RUN_ID)")
    if create:
        for d in ("calibration", "frames", "months", "era5", "stats", "freeze", "prep2023", "logs", "ledger", "quarantine", "d42a", "d42b", "release", "supervisor"):
            (RUN_DIR / d).mkdir(parents=True, exist_ok=True)
        HDD_ROOT.mkdir(parents=True, exist_ok=True)
    if create and not LOGICAL_ROOT.exists() and not LOGICAL_ROOT.is_symlink():
        os.symlink(HDD_ROOT, LOGICAL_ROOT)
    if LOGICAL_ROOT.resolve() != HDD_ROOT.resolve():
        raise StorageError(f"{LOGICAL_ROOT} resolves to {LOGICAL_ROOT.resolve()} — expected {HDD_ROOT}")
    marker = HDD_ROOT / ".storage_device"
    from ...dataset_v1.storage import device_of
    if create and not marker.exists():
        d = device_of(HDD_ROOT); atomic_json(marker, {"root": str(HDD_ROOT), "resolved": d["resolved"], "st_dev": d["st_dev"], "source": d["source"], "mount": d["mount"], "written": timestamp(), "git_head": git_head(), "plan": PLAN_PATH, "plan_sha": PLAN_SHA})
    d = device_of(RUN_DIR if RUN_DIR.exists() else HDD_ROOT)
    m = read_json(marker) if marker.exists() else None
    if m and m.get("st_dev") != d["st_dev"]:
        raise StorageError(f"run root device {d['st_dev']} != marker {m.get('st_dev')}")
    st = os.statvfs(str(HDD_ROOT))
    return {"run_dir": str(RUN_DIR), "logical": str(LOGICAL_RUN_DIR), "resolved": str(RUN_DIR.resolve()), "device": d, "hdd_free_TiB": round(st.f_bavail * st.f_frsize / BUDGET_TiB, 3)}


def gpu_snapshot() -> list[dict]:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    out = []
    for line in r.stdout.strip().splitlines():
        idx, uuid, name, used, util = [x.strip() for x in line.split(",")]
        out.append({"index": int(idx), "uuid": uuid, "name": name, "memory_used_MiB": int(used.split()[0]), "utilization_pct": int(util.split()[0])})
    return out


def pick_idle_gpu(preferred: int = 3) -> dict:
    """Physical GPU 2 or 3 (never 0/1), idle (< 1 GiB used, < 10 % util); returns index + uuid."""
    gpus = {g["index"]: g for g in gpu_snapshot()}
    for idx in (preferred, 2 if preferred == 3 else 3):
        g = gpus.get(idx)
        if g and idx in BUDGET["gpu_indices_allowed"] and g["memory_used_MiB"] < 1024 and g["utilization_pct"] < 10:
            return g
    raise RuntimeError(f"no idle allowed GPU (2/3): {gpus}")


# ---------------------------------------------------------------------------------------------- ledger (R6)
def ledger_add(event: str, **kw) -> dict:
    """Append a resource / progress event: ``event`` ∈ download | regrid | inference | verify | storage | publish | prune | note.
    Resource fields: bytes, wall_s, gpu_seconds, cache (cold|warm), parallelism (serial|N workers), retries, objects, month, kind."""
    from ..pilot import C_default
    e = {"at": timestamp(), "event": event, "git_head": git_head(), "pid": os.getpid(), **kw}
    (RUN_DIR / "ledger").mkdir(parents=True, exist_ok=True)
    with (RUN_DIR / "ledger/events.jsonl").open("a") as f:
        f.write(json.dumps(e, default=C_default, ensure_ascii=False) + "\n")
    return e


def ledger_events() -> list[dict]:
    p = RUN_DIR / "ledger/events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def on_disk_bytes(root: Path) -> int:
    """Bytes of regular files under ``root`` that are not hardlink duplicates of the same inode (HDD peak accounting)."""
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


def old_run_events() -> list[dict]:
    p = OLD_RUN / "ledger/events.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def budget_snapshot(measure_disk: bool = True) -> dict:
    """Real consumption: transfer bytes (download events, incl. retries), GPU seconds (inference / replay / calibration events),
    HDD peak (max of on-disk measurements recorded at checkpoints), NVMe temp (always 0 by design).  The E-v1 total is not reset:
    the read-only run's events are carried over (``carried_over``)."""
    ev = ledger_events() + old_run_events()
    transfer = sum(int(e.get("bytes", 0)) for e in ev if e.get("event") == "download" and e.get("direction", "in") == "in")
    transfer_retries = sum(int(e.get("bytes", 0)) for e in ev if e.get("event") == "download" and int(e.get("retries", 0) or 0) > 0)
    gpu = sum(float(e.get("gpu_seconds", 0) or 0) for e in ev if e.get("event") in ("inference", "replay", "calibration"))
    peaks = [float(e.get("on_disk_bytes", 0)) for e in ev if e.get("event") == "storage"]
    cur = on_disk_bytes(RUN_DIR) if (measure_disk and RUN_DIR.exists()) else 0
    hdd_peak = max(peaks + [cur])
    by_event = {}
    for e in ev:
        by_event.setdefault(e["event"], {"n": 0, "bytes": 0, "wall_s": 0.0, "gpu_seconds": 0.0})
        by_event[e["event"]]["n"] += 1; by_event[e["event"]]["bytes"] += int(e.get("bytes", 0) or 0); by_event[e["event"]]["wall_s"] += float(e.get("wall_s", 0) or 0); by_event[e["event"]]["gpu_seconds"] += float(e.get("gpu_seconds", 0) or 0)
    return {"transfer_TiB": round(transfer / BUDGET_TiB, 4), "transfer_GiB": round(transfer / 2 ** 30, 2), "transfer_limit_TiB": BUDGET["external_transfer_TiB"],
            "transfer_bytes_incl_retries": transfer, "transfer_retry_bytes": transfer_retries, "gpu_hours": round(gpu / 3600, 3), "gpu_limit_hours": BUDGET["gpu_hours"],
            "hdd_on_disk_TiB": round(cur / BUDGET_TiB, 4), "hdd_peak_TiB": round(hdd_peak / BUDGET_TiB, 4), "hdd_peak_limit_TiB": BUDGET["hdd_peak_TiB"], "nvme_temp_GiB": 0.0, "hdd_on_disk_bytes": int(cur), "hdd_peak_bytes": int(hdd_peak),
            "carried_over_e_v1": {"gpu_hours": round(sum(float(e.get("gpu_seconds", 0) or 0) for e in old_run_events()) / 3600, 4), "transfer_bytes": sum(int(e.get("bytes", 0) or 0) for e in old_run_events() if e.get("event") == "download"), "run": str(OLD_RUN)},
            "by_event": by_event, "n_events": len(ev)}


def check_budget(planned_transfer_bytes: int = 0, planned_gpu_seconds: float = 0) -> dict:
    b = budget_snapshot()
    problems = []
    if (b["transfer_bytes_incl_retries"] + planned_transfer_bytes) / BUDGET_TiB > BUDGET["external_transfer_TiB"]:
        problems.append(f"external transfer budget: {b['transfer_TiB']} TiB used + {planned_transfer_bytes / BUDGET_TiB:.3f} TiB planned > {BUDGET['external_transfer_TiB']} TiB")
    if (b["gpu_hours"] * 3600 + planned_gpu_seconds) / 3600 > BUDGET["gpu_hours"]:
        problems.append(f"GPU budget: {b['gpu_hours']} h used + {planned_gpu_seconds / 3600:.2f} h planned > {BUDGET['gpu_hours']} h")
    if (b["hdd_on_disk_TiB"] * BUDGET_TiB + planned_transfer_bytes) / BUDGET_TiB > BUDGET["hdd_peak_TiB"]:
        problems.append(f"HDD peak budget: {b['hdd_on_disk_TiB']} TiB on disk + {planned_transfer_bytes / BUDGET_TiB:.3f} TiB planned > {BUDGET['hdd_peak_TiB']} TiB")
    if problems:
        raise PermissionError("budget stop: " + "; ".join(problems))
    return b


def storage_checkpoint(**kw) -> dict:
    b = budget_snapshot()
    e = ledger_add("storage", on_disk_bytes=int(b["hdd_on_disk_TiB"] * BUDGET_TiB), transfer_TiB=b["transfer_TiB"], gpu_hours=b["gpu_hours"], **kw)
    atomic_json(RUN_DIR / "ledger/budget.json", {**b, "at": timestamp(), "last_event": e})
    return b


# ---------------------------------------------------------------------------------------------- active calendar (2008–2023) from the signed C+ calendar
def load_calendar() -> dict:
    """The trusted C+ calendar (signature verified on load) — single source of truth for ID → UTC → role."""
    from ..manifest import load_document
    p = CPLUS_RUN / "split_calendar.json"
    return load_document(p, "split_calendar")


def active_calendar(cal: dict | None = None) -> dict:
    """Filtered view 2008–2023 (23,376 cycles) with its own signature; references the parent calendar signature."""
    cal = cal or load_calendar()
    cyc = [c for c in cal["cycles"] if int(c["year"]) in ACTIVE_YEARS]
    rows = sorted((f"{c['sample_id']}|{c['role']}|{c['aifs_frames'][0]}|{c['aifs_frames'][1]}|{c['receipt_deadline_utc']}" for c in cyc))
    sig = sha256_text("\n".join([f"{PLAN_VERSION}:active", cal["signature"], *rows]))
    counts = {}
    for c in cyc:
        counts[c["role"]] = counts.get(c["role"], 0) + 1
    return {"version": f"{PLAN_VERSION}.active", "parent_calendar_signature": cal["signature"], "signature": sig, "n_cycles": len(cyc), "role_counts": counts,
            "per_phase": {str(h): sum(1 for c in cyc if c["hour"] == h) for h in (0, 6, 12, 18)}, "cycles": cyc}


# ---------------------------------------------------------------------------------------------- E-v2: STOP / BLOCKED / code signature
def stop_requested() -> bool:
    return (RUN_DIR / "STOP").exists()


def blocked() -> str | None:
    for name in ("BLOCKED", "BLOCKED_DOWNLOAD", "BLOCKED_PROCESS", "BLOCKED_D50", "BLOCKED_SUPERVISOR"):
        if (RUN_DIR / name).exists():
            return name
    return None


def wait_while_stopped(poll_s: int = 60, what: str = "") -> None:
    """Pause at a safe boundary while a STOP file exists (paused tasks stay paused until the user removes it)."""
    t0 = time.time(); announced = False
    while stop_requested():
        if not announced:
            ledger_add("note", stage="paused", what=what); announced = True; print(f"STOP present — paused ({what})", flush=True)
        time.sleep(poll_s)
    if announced:
        ledger_add("note", stage="resumed", what=what, paused_s=round(time.time() - t0, 1))


def mark_blocked(name: str, reason: str) -> None:
    (RUN_DIR / name).write_text(f"{timestamp()} {reason}\n"); ledger_add("note", stage="blocked", name=name, reason=reason[:500])


PIPELINE_CODE_FILES = [ROOT / "src/offgrid_da/dataset_v2/plan_e" / f"{n}.py" for n in ("common", "binding", "compare", "verify", "coverage", "era5", "months", "calibration_v2", "release", "loader", "stats_freeze", "prep2023", "supervisor", "recompute_d41")] + \
                      [ROOT / "scripts/dataset_v2_plan_e.py", ROOT / "scripts/dataset_v2_plan_e_forward.py", ROOT / "scripts/dataset_v2_plan_e_supervisor.sh"]


def pipeline_code_sha256() -> dict:
    """Signature of the pipeline implementation (every module the D5 pipeline executes); bound into the release record so that any later
    code change (签名漂移) invalidates READY_FOR_D5 until a new D4.2 verdict is issued."""
    import hashlib
    files = {}
    h = hashlib.sha256()
    for p in sorted(PIPELINE_CODE_FILES):
        if p.exists():
            d = hashlib.sha256(p.read_bytes()).hexdigest(); files[str(p.relative_to(ROOT))] = d; h.update(d.encode())
    return {"files": files, "sha256": h.hexdigest()}


def require_not_blocked() -> None:
    b = blocked()
    if b:
        raise PermissionError(f"{b} present — the affected chain stays stopped until the user clears it ({(RUN_DIR / b).read_text()[:200]})")
