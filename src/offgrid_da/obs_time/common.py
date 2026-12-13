"""Multi-source / temporal-window pilot (experiment ID ``obs_time_pilot``) — shared constants and IO.

Everything here is additive: frozen protocols, historical scripts and checkpoints are not modified.
Outputs live under ``outputs/obs_time_pilot/``; raw reports are never committed to git.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

EXP_ID = "obs_time_pilot"
OUT = ROOT / "outputs/obs_time_pilot"
AIFS_EXP = ROOT / "outputs/single_da_12_aifs_background"
STEP85 = ROOT / "outputs/step8_5_scaling_da12"
STEP7 = ROOT / "outputs/step7_nc_gain_da12"
LOSS_STATS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"

# Plan §A.2: 2021-01/04/07/10, days 15-16, 00/06/12/18 UTC -> 32 cycles (fixed before looking).
PILOT_DAYS = [(2021, 1, 15), (2021, 1, 16), (2021, 4, 15), (2021, 4, 16),
              (2021, 7, 15), (2021, 7, 16), (2021, 10, 15), (2021, 10, 16)]
PILOT_HOURS = (0, 6, 12, 18)
WINDOWS_H = (1, 3, 6, 12, 24)
# Plan §A.4 strict main line: t-W < obs_time <= t and verifiable receipt <= t + 30 min.
LATENCY_MIN = 30
RADIOSONDE_WINDOW_H = 6
RADIOSONDE_BANDS = ((850.0, 1100.0), (500.0, 850.0), (0.0, 500.0))  # hPa: >=850, 500-<850, <500


def pilot_cycles():
    import pandas as pd
    return [pd.Timestamp(f"{y:04d}-{m:02d}-{d:02d}T{h:02d}:00") for y, m, d in PILOT_DAYS for h in PILOT_HOURS]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
        return bool(out.strip())
    except Exception:  # noqa: BLE001
        return True


def _json_default(o):
    import pandas as pd
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def atomic_json(path, value):
    """Atomic JSON write (same file protocol as arches_training.atomic_json) with numpy/pandas-safe defaults."""
    import json as _json
    import tempfile, os
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            _json.dump(value, stream, indent=2, default=_json_default); stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def loss_statistics() -> dict:
    stats = json.loads(LOSS_STATS.read_text())
    if not stats["complete"] or stats["cycles"] != 4384:
        raise ValueError("loss_statistics.json incomplete")
    return stats


def input_std() -> np.ndarray:
    """Actual normalisation scales of the da_12 / Step 8.5 inputs (normalization.json input_std)."""
    stats = json.loads((AIFS_EXP / "normalization.json").read_text())
    return np.asarray(stats["input_std"], dtype=np.float64)


def channel_names():
    from offgrid_da.data.full_state_data import CHANNELS
    return list(CHANNELS)


def rmse_from_per_cycle(records, group, std):
    """sqrt(sum_t sse_n / sum_t den) * std per channel, sequential float64 sum in valid_utc order."""
    recs = sorted(records, key=lambda r: r["valid_utc"])
    sse = np.zeros(82); den = 0.0
    for r in recs:
        sse += np.asarray(r["sse_n"][group], dtype=np.float64); den += float(r["den"])
    return np.sqrt(sse / den) * std


def score_from_mse_n(mse_n, weights):
    return float(np.sqrt((np.asarray(mse_n) * np.asarray(weights)).sum()))


def file_manifest(paths) -> dict:
    return {str(Path(p).relative_to(ROOT)) if Path(p).is_relative_to(ROOT) else str(p): sha256_file(p) for p in paths}


def device_info():
    import torch
    info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info.update(device=torch.cuda.get_device_name(0), cuda_visible_devices=__import__("os").environ.get("CUDA_VISIBLE_DEVICES"))
    return info


def timestamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S")
