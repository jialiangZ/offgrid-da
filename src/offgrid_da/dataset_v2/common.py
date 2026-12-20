"""Dataset V2 (plan ``docs/DATASET_V2_CPLUS_PLAN.md`` @ ffb17d8, D0–D4): C+ year-isolated partitions, availability audit, pilot, cost.

Experiment ID ``dataset_v2_cplus``.  Nothing here changes the Dataset V1 loaders, the frozen V1.0.1 artefacts, the old AIFS / DA weights or
any default configuration.  New artefacts go to an independent HDD-backed run directory (``outputs/dataset_v2_cplus/<run_id>/``); the
logical entry is a verified link onto the HDD array, guarded the same way as ``outputs/dataset_v1``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:  # allow ``python scripts/...`` without installation
    sys.path.insert(0, str(ROOT / "src"))

EXP_ID = "dataset_v2_cplus"
PLAN_PATH = "docs/DATASET_V2_CPLUS_PLAN.md"
PLAN_SHA = "ffb17d84ff26bdad86f62e7145d90e0a1e11a956"
RUN_ID = os.environ.get("OFFGRID_DA_DATASET_V2_RUN_ID", "20261220")

HDD_MOUNT = Path("/home/user/hdd")
HDD_PROJECT = HDD_MOUNT / "jialiang/offgrid-da/data"
HDD_OUT = HDD_PROJECT / EXP_ID                       # physical run root on the HDD array
LOGICAL_OUT = ROOT / "outputs" / EXP_ID              # logical entry (link onto HDD_OUT)
RUN_DIR = LOGICAL_OUT / RUN_ID

# read-only inputs of the audit (never modified)
AIFS_DIR = ROOT / "experiments/aifs-background/data"                 # symlink → HDD /aifs
AIFS_INPUTS = AIFS_DIR / "aifs_inputs"
AIFS_CKPT = ROOT / "experiments/aifs-background/v1.1/aifs-single-mse-1.1.ckpt"
AIFS_VENV_PY = Path("/home/user/ssd/jialiang/offgrid-da/venv-aifs-v1.1/bin/python")
ASSEMBLED_BG_MANIFEST = ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json"
ERA5_1P5_DIR = ROOT / "experiments/archesweather-reproduction/data/era5_240/full"
DATASET_V1_AUDIT = ROOT / "outputs/dataset_v1/audit"
DATASET_V1_INVENTORY = ROOT / "outputs/dataset_v1/raw/inventory.json"
METAR_CACHE = ROOT / "outputs/cache"
STATIC_NPZ = ROOT / "outputs/dataset_v1/static/static_1p5.npz"

# hard budget of this round (plan §D0)
BUDGET = {"external_transfer_GiB": 16.0, "new_data_peak_GiB": 32.0, "gpu_hours": 1.0, "gpus": 1, "heavy_io_jobs": 1, "cpu_workers": 4}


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


def timestamp() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256_file(path, chunk: int = 8 * 2 ** 20) -> str:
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
    import json
    return json.loads(Path(path).read_text())


def _json_default(o):
    import numpy as np
    import pandas as pd
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def atomic_json(path, value):
    import json
    import os
    import tempfile
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, default=_json_default, ensure_ascii=False); f.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def disk_free(path) -> dict:
    st = os.statvfs(str(path))
    return {"free_bytes": st.f_bavail * st.f_frsize, "free_GiB": round(st.f_bavail * st.f_frsize / 2 ** 30, 1)}


# ---------------------------------------------------------------------------------------------- storage (HDD-first)
def device_of(path: Path) -> dict:
    """Device / mount of ``path`` (reuses the V1.0.1 mount table so both datasets report devices the same way)."""
    from ..dataset_v1.storage import device_of as _d
    return _d(Path(path))


def ensure_run_root(create: bool = True) -> dict:
    """Create / verify the HDD run root and the logical link.  Refuses when the HDD is not mounted or the logical entry resolves
    somewhere else than ``HDD_OUT`` (no writing into old directories, no silent fallback to the NVMe)."""
    from ..dataset_v1.storage import assert_hdd_mounted, StorageError
    assert_hdd_mounted()
    if create:
        HDD_OUT.mkdir(parents=True, exist_ok=True)
        (HDD_OUT / RUN_ID).mkdir(parents=True, exist_ok=True)
    if not LOGICAL_OUT.exists() and not LOGICAL_OUT.is_symlink() and create:
        os.symlink(HDD_OUT, LOGICAL_OUT)
    resolved = LOGICAL_OUT.resolve()
    if resolved != HDD_OUT.resolve():
        raise StorageError(f"{LOGICAL_OUT} resolves to {resolved}, expected {HDD_OUT} — refusing to use a different location")
    marker = HDD_OUT / ".storage_device"
    if create and not marker.exists():
        d = device_of(HDD_OUT)
        atomic_json(marker, {"root": str(HDD_OUT), "resolved": d["resolved"], "st_dev": d["st_dev"], "source": d["source"], "mount": d["mount"], "written": timestamp(), "git_head": git_head()})
    d = device_of(RUN_DIR if RUN_DIR.exists() else HDD_OUT)
    if marker.exists():
        m = read_json(marker)
        if m.get("st_dev") != d["st_dev"]:
            raise StorageError(f"run root is on device {d['st_dev']} ({d.get('source')}) but the marker records {m.get('st_dev')} — refusing")
    return {"logical": str(LOGICAL_OUT), "resolved": str(resolved), "run_dir": str(RUN_DIR), "device": d, "free": disk_free(HDD_OUT), "marker": read_json(marker) if marker.exists() else None}


def env_snapshot() -> dict:
    """Dependency versions of the two interpreters involved (repo venv for this code, AIFS venv for the background chain)."""
    import json
    out = {"python": sys.version.split()[0]}
    try:
        import numpy, pandas, xarray  # noqa
        out.update({"numpy": numpy.__version__, "pandas": pandas.__version__, "xarray": xarray.__version__, "zarr": __import__("zarr").__version__, "torch": __import__("torch").__version__})
    except Exception as e:  # noqa: BLE001
        out["repo_venv_error"] = repr(e)
    if AIFS_VENV_PY.exists():
        try:
            code = ("import json,torch,anemoi.inference,earthkit.regrid,numpy,zstandard;"
                    "print(json.dumps({'torch':torch.__version__,'anemoi_inference':anemoi.inference.__version__,"
                    "'earthkit_regrid':earthkit.regrid.__version__,'numpy':numpy.__version__,'zstandard':zstandard.__version__,"
                    "'cuda':torch.version.cuda,'bf16':torch.cuda.is_bf16_supported()}))")
            out["aifs_venv"] = json.loads(subprocess.check_output([str(AIFS_VENV_PY), "-c", code], text=True, stderr=subprocess.DEVNULL, timeout=120))
        except Exception as e:  # noqa: BLE001
            out["aifs_venv_error"] = repr(e)
    return out


def gpu_snapshot() -> list[dict]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        rows = []
        for line in r.stdout.strip().splitlines():
            idx, uuid, name, used, total, util = [x.strip() for x in line.split(",")]
            rows.append({"index": int(idx), "uuid": uuid, "name": name, "memory_used_MiB": int(used.split()[0]), "memory_total_MiB": int(total.split()[0]), "utilization_pct": int(util.split()[0])})
        return rows
    except Exception:  # noqa: BLE001
        return []


def tmux_sessions() -> list[str]:
    try:
        r = subprocess.run(["tmux", "ls"], capture_output=True, text=True, timeout=10)
        return [l.split(":")[0] for l in r.stdout.splitlines() if ":" in l]
    except Exception:  # noqa: BLE001
        return []
