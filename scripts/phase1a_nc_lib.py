"""Shared pieces for Phase 1A (four-model static NC baseline selection, experiment ID ``phase1a_nc_selection``).

Plan: docs/PHASE1A_NC_SELECTION_PLAN.md (main 2a3af4b).  Everything here is additive; historical scripts, frozen protocols and
checkpoints are not modified.  The optimisation recipe mirrors ``scripts/train_step8_5_scaling.py`` step by step (same seeding,
``randperm(seed + epoch)`` sample order, AdamW / warmup-cosine schedule, da_09 frozen loss weights, same 82-channel validation
metric), so the Tiny NC30 anchor of Step 8.5 can be evaluated through this data path as a self-check.

Data path (read-only thin adapter, plan §2): cycles from Dataset V1 ``availability.csv`` (``pair_ok`` = background + ERA5 present;
never filtered by any observation-source status, no observation cache is scanned), backgrounds / references through
``dataset_v1.io.read_background`` / ``read_target`` (AIFS-single-1.1 +6 h, ERA5 1.5°, flat 82-channel ``CHANNELS`` order),
``legacy_state`` normalisation (da_12 moments, bitwise equal to ``dataset_v1.stats.legacy_moments``), static fields through
``dataset_v1.operator.StaticFields``.  An optional compact float32 cache of the normalised background / target pairs (built from the
same read functions, verified bitwise) removes the HDD bottleneck for the formal runs; the direct path stays available.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.data.full_state_data import CHANNELS, SURFACE, LEVEL, PRESSURE  # noqa: E402
from offgrid_da.models import nc_static as models  # noqa: E402
from offgrid_da.dataset_v1.common import storage_guard, sha256_file, atomic_json, timestamp, git_head, git_dirty  # noqa: E402

EXP_ID = "phase1a_nc_selection"
RUN_ID = "20261219"
OUT = ROOT / "outputs/phase1a_nc_selection" / RUN_ID
PREFLIGHT = OUT / "preflight"
RUNS = OUT / "runs"
SMOKE = OUT / "smoke"
PROFILE = OUT / "profile"
EVAL = OUT / "evaluation"
SUMMARY = OUT / "summary"
LOGS = OUT / "logs"
CACHE = OUT / "cache"

# --- frozen data / protocol paths --------------------------------------------------------------------------
LOSS_STATS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"
NORMALIZATION = ROOT / "outputs/single_da_12_aifs_background/normalization.json"
AVAILABILITY = ROOT / "outputs/dataset_v1/audit/availability.csv"
FREEZE_V101 = ROOT / "outputs/dataset_v1/freeze/v1.0.1/dataset_v1_0_1.json"
STATIC_NPZ = ROOT / "outputs/dataset_v1/static/static_1p5.npz"
STATIC_MANIFEST = ROOT / "outputs/dataset_v1/static/manifest.json"
LEGACY_TINY_NC30_S42 = ROOT / "outputs/step8_5_scaling_da12/runs/tiny/nc/seed42"
LEGACY_TINY_NC30_S43 = ROOT / "outputs/step8_5_scaling_da12/runs/tiny/nc/seed43"
LEGACY_ANCHOR = {"score": 0.811382, "t2m": 0.374729, "tolerance": 1e-5, "path": str(LEGACY_TINY_NC30_S42 / "best.pt")}

# --- frozen protocol constants (plan §2) -----------------------------------------------------------------
ARMS = ("T", "S", "A", "P")
ARM_LABEL = {"T": "Tiny CNN + Static (128×4)", "S": "Small CNN + Static (192×6)", "A": "ArchesWeather-style NC", "P": "Aurora-style NC"}
SEED_SCREEN, SEED_CONFIRM = 42, 43
EPOCHS = 30
TRAIN_CYCLES, VAL_CYCLES = 4384, 1460
BATCH_SIZE = 1
LR, WEIGHT_DECAY, WARMUP_STEPS, GRADIENT_CLIP = 3e-4, 0.01, 200, 1.0
COSINE_FLOOR = 0.05
TRAIN_YEARS, VAL_YEAR = (2018, 2019, 2020), 2021
STATIC_FIELDS = ["land_fraction", "orography_m", "orography_std_m", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "coast_distance_km"]
HIGH_TERRAIN_M = 1500.0
LAND_FRACTION_THRESHOLD = 0.5
BUDGET_GPU_H = 120.0
TOLERANCE_REL = 0.001          # 0.10 % engineering tolerance of the selection rule (plan §4)
COST_LATENCY_TIE = 0.05        # < 5 % latency difference → compare peak memory, then parameters, then ID
GROUP_DEGRADATION = 0.01       # any group degrading > 1 % vs the other finalist → manual review
TREND_REL = 0.001              # best at the last epoch and still improving ≥ 0.10 % from epoch 27 → manual review
BOOT_N, BOOT_SEED, BOOT_BLOCK = 5000, 20261219, 7
BOOT_BLOCKS_SENSITIVITY = (3, 7, 14)
LATENCY_WARMUP, LATENCY_RUNS = 20, 200
PARAM_MATCH_TOLERANCE = 0.10   # A / P within ±10 % of S's measured trainable parameters
from error_balanced import GROUPS  # noqa: E402  (10 groups: 4 surface + 6 level variables)

# model hyper-parameters frozen in the pre-registration record (see PREFLIGHT/parameter_match.json); defaults = the plan's suggestions
ARM_CONFIG = {
    "T": {"dim": 128, "depth": 4},
    "S": {"dim": 192, "depth": 6},
    "A": {"d": 96, "heads": 4, "n_enc": 3, "n_coarse": 3, "n_dec": 3, "mlp_ratio": 4, "window_fine": (6, 8), "window_coarse": (6, 10)},
    "P": {"d": 128, "heads": 4, "n_enc": 3, "n_coarse": 3, "n_dec": 3, "mlp_ratio": 4, "n_latent": 3, "window_fine": (2, 6, 8), "window_coarse": (2, 6, 10)},
}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(msg: str) -> None:
    print(now(), msg, flush=True)


# ---------------------------------------------------------------------------------------------
# device guard (AGENTS.md: only physical GPU 2 / 3, one card per process, UUID verified)
# ---------------------------------------------------------------------------------------------
def device_guard(allowed=(2, 3), max_used_mib: int = 2000) -> dict:
    """Refuse to run unless ``CUDA_VISIBLE_DEVICES`` pins exactly one allowed physical GPU, the visible ``cuda:0`` has that card's
    UUID, and the card is (nearly) empty.  Returns the device record for the run ledger."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES is not set: pin exactly one physical GPU (allowed: 2, 3)")
    cvd = cvd.strip()
    if not cvd or "," in cvd or cvd.lower() == "all":
        raise RuntimeError(f"refusing CUDA_VISIBLE_DEVICES={cvd!r}: exactly one physical index is required (allowed: {allowed})")
    phys = int(cvd)
    if phys not in allowed:
        raise RuntimeError(f"physical GPU {phys} is not allowed (allowed {allowed}; GPU 0/1 are reserved for other users)")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    uuid_torch = str(props.uuid).lower()
    out = subprocess.check_output(["nvidia-smi", f"--id={phys}", "--query-gpu=uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    uuid_smi = out[0].strip().lower()
    uuid_smi = uuid_smi[4:] if uuid_smi.startswith("gpu-") else uuid_smi
    if uuid_smi != uuid_torch:
        raise RuntimeError(f"device mismatch: CUDA_VISIBLE_DEVICES={phys} is nvidia-smi UUID {uuid_smi} but cuda:0 is {uuid_torch}")
    used = int(out[1].strip())
    rec = {"physical_index": phys, "uuid": uuid_torch, "name": props.name, "memory_used_MiB_at_start": used, "memory_total_MiB": int(out[2].strip()),
           "utilization_percent_at_start": int(out[3].strip()), "torch_cuda_version": torch.version.cuda, "total_memory_GiB": round(props.total_memory / 2**30, 2)}
    if used > max_used_mib:
        raise RuntimeError(f"physical GPU {phys} already has {used} MiB in use (> {max_used_mib}); refusing to share a busy card")
    return rec


# ---------------------------------------------------------------------------------------------
# static fields: order / unit checks and the one-off standardisation shared by the four arms
# ---------------------------------------------------------------------------------------------
STATIC_STD_PATH = PREFLIGHT / "static_standardization.json"


def static_raw() -> tuple[np.ndarray, dict]:
    from offgrid_da.dataset_v1.operator import StaticFields
    from offgrid_da.dataset_v1.static import CHANNELS as STATIC_CHANNEL_ORDER
    if STATIC_CHANNEL_ORDER != STATIC_FIELDS:
        raise ValueError("static channel order differs from the plan")
    man = json.loads(STATIC_MANIFEST.read_text())
    if man["output_sha256"] != sha256_file(STATIC_NPZ):
        raise ValueError("static_1p5.npz differs from its manifest sha")
    sf = StaticFields(STATIC_NPZ)
    stack = sf.stack()                                                   # [8, 121, 240] float32 in STATIC_FIELDS order
    if stack.shape != (8, 121, 240) or not np.isfinite(stack).all():
        raise ValueError("static fields: unexpected shape or non-finite values")
    checks = {k: {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())} for k, v in zip(STATIC_FIELDS, stack)}
    if not (0. <= stack[0].min() and stack[0].max() <= 1.):
        raise ValueError("land_fraction outside [0, 1]")
    glat = np.deg2rad(np.linspace(90, -90, 121))
    for arr_, ref in ((stack[3], np.sin(glat)), (stack[4], np.cos(glat))):            # constant along longitude
        np.testing.assert_allclose(arr_[:, 0], ref, atol=1e-6)
        np.testing.assert_allclose(arr_, np.repeat(arr_[:, :1], 240, axis=1), atol=1e-6)
    np.testing.assert_allclose(stack[4][:, 0], np.cos(np.deg2rad(np.linspace(90, -90, 121))), atol=1e-6)
    lon = np.arange(240) * 1.5
    np.testing.assert_allclose(stack[5][0], np.sin(np.deg2rad(lon)), atol=1e-6)
    np.testing.assert_allclose(stack[6][0], np.cos(np.deg2rad(lon)), atol=1e-6)
    seam = float(np.abs(np.diff(stack[7][:, [0, -1]], axis=1)).max())
    masks = {k: m for k, m in sf.masks.items()}
    return stack, {"npz_sha256": man["output_sha256"], "channels": STATIC_FIELDS, "units": {"land_fraction": "0-1", "orography_m": "m (ERA5 geopotential height / g0)", "orography_std_m": "m (sub-grid std over the 7x7 box)",
                   "sin_lat": "radian", "cos_lat": "radian", "sin_lon": "radian", "cos_lon": "radian", "coast_distance_km": "km (great circle)"},
           "per_field": checks, "nan_count": int(np.isnan(stack).sum()), "coast_distance_max_abs_diff_across_dateline_km": seam, "masks": {k: int(m.sum()) for k, m in masks.items()},
           "land_fraction_threshold_cells": int((stack[0] >= LAND_FRACTION_THRESHOLD).sum()), "high_terrain_cells": int((stack[1] >= HIGH_TERRAIN_M).sum())}, masks


def static_standardization(force: bool = False) -> tuple[dict, np.ndarray, dict]:
    """One-off per-field mean / standard deviation over the constant 121×240 grid (unweighted; the grid is fixed, no label is
    involved).  Persisted once under PREFLIGHT and never changed; the four arms share the resulting tensor and its sha."""
    stack, info, masks = static_raw()
    if STATIC_STD_PATH.exists() and not force:
        rec = json.loads(STATIC_STD_PATH.read_text())
        mean, std = np.asarray(rec["mean"], np.float32), np.asarray(rec["std"], np.float32)
    else:
        mean = stack.mean(axis=(1, 2), dtype=np.float64).astype(np.float32)
        std = np.maximum(stack.std(axis=(1, 2), dtype=np.float64).astype(np.float32), 1e-6)
        std_t = ((stack - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
        rec = {"fields": STATIC_FIELDS, "mean": mean.tolist(), "std": std.tolist(), "rule": "x_std = (x - mean_field) / std_field; mean and population std over all 121x240 cells of the constant grid, computed once; no label used",
               "npz_sha256": info["npz_sha256"], "standardized_sha256": hashlib.sha256(std_t.tobytes()).hexdigest(), "standardized_dtype": "float32",
               "standardized_per_field": {k: {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std())} for k, v in zip(STATIC_FIELDS, std_t)},
               "generated": timestamp(), "git_head": git_head()}
        atomic_json(STATIC_STD_PATH, rec)
    std_t = ((stack - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
    if hashlib.sha256(std_t.tobytes()).hexdigest() != rec["standardized_sha256"]:
        raise ValueError("static standardisation tensor changed")
    return rec, std_t, masks


_STATIC_TENSOR: dict = {}


def static_tensor() -> torch.Tensor:
    """Standardised static fields [8, 121, 240] (shared by all arms; cached in-process)."""
    if "t" not in _STATIC_TENSOR:
        rec, arr, _ = static_standardization()
        _STATIC_TENSOR["t"] = torch.from_numpy(np.ascontiguousarray(arr))
        _STATIC_TENSOR["sha"] = rec["standardized_sha256"]
    return _STATIC_TENSOR["t"]


def static_sha() -> str:
    static_tensor()
    return _STATIC_TENSOR["sha"]


# ---------------------------------------------------------------------------------------------
# data adapter
# ---------------------------------------------------------------------------------------------
def availability_rows(split: str) -> pd.DataFrame:
    av = pd.read_csv(AVAILABILITY)
    sel = av.split == split
    sel &= av.pair_ok.astype(bool)
    rows = av.loc[sel].sort_values("valid").reset_index(drop=True)
    if rows.valid.duplicated().any():
        raise ValueError("duplicate cycles in the split")
    years = set(pd.to_datetime(rows.valid).dt.year)
    want = set(TRAIN_YEARS) if split == "train" else {VAL_YEAR}
    if years != want:
        raise ValueError(f"split {split} years {years} != {want}")
    return rows


def split_checks() -> dict:
    tr, va = availability_rows("train"), availability_rows("val")
    tr_t, va_t = set(pd.to_datetime(tr.valid)), set(pd.to_datetime(va.valid))
    out = {"train": {"n": len(tr), "first": str(tr.valid.iloc[0]), "last": str(tr.valid.iloc[-1]), "unique": len(tr_t)},
           "val": {"n": len(va), "first": str(va.valid.iloc[0]), "last": str(va.valid.iloc[-1]), "unique": len(va_t)},
           "intersection": len(tr_t & va_t), "expected": {"train": TRAIN_CYCLES, "val": VAL_CYCLES}, "filter": "pair_ok only (background + ERA5 present); no observation-source status used",
           "phases_val": {str(h): int((pd.to_datetime(va.valid).dt.hour == h).sum()) for h in (0, 6, 12, 18)},
           "metar_gap_cycles_train_not_excluded": int((tr.metar_status.astype(str) != "ok").sum()) if "metar_status" in tr else None,
           "aircraft_gap_cycles_train_not_excluded": int((tr.aircraft_view_status.astype(str) != "ok").sum()) if "aircraft_view_status" in tr else None}
    if out["train"]["n"] != TRAIN_CYCLES or out["val"]["n"] != VAL_CYCLES or out["intersection"] != 0:
        raise ValueError(f"split check failed: {out}")
    return out


def loss_statistics() -> dict:
    stats = json.loads(LOSS_STATS.read_text())
    if not stats["complete"] or stats["cycles"] != TRAIN_CYCLES or stats["channel_names"] != CHANNELS or stats["test_2022_used"]:
        raise ValueError("loss_statistics.json incomplete / unexpected")
    return stats


def state_normalization() -> tuple[np.ndarray, np.ndarray, str]:
    norm = json.loads(NORMALIZATION.read_text())
    if norm["train_cycles"] != TRAIN_CYCLES or norm["channel_names"] != CHANNELS or norm.get("validation_or_test_used"):
        raise ValueError("normalization.json incomplete / unexpected")
    from offgrid_da.dataset_v1.stats import legacy_moments
    lm = legacy_moments()
    mean = np.asarray(norm["input_mean"], np.float32)[:, None, None]
    std = np.asarray(norm["input_std"], np.float32)[:, None, None]
    if not (np.array_equal(mean[:, 0, 0], np.array([lm[c][0] for c in CHANNELS], np.float32)) and np.array_equal(std[:, 0, 0], np.array([lm[c][1] for c in CHANNELS], np.float32))):
        raise ValueError("normalization.json differs from dataset_v1 legacy moments")
    if not (np.isfinite(std).all() and (std > 0).all()):
        raise ValueError("invalid input scales")
    return mean, std, sha256_file(NORMALIZATION)


def _dataset_signature(split: str, mean: np.ndarray, std: np.ndarray, norm_sha: str) -> dict:
    from offgrid_da.dataset_v1 import io as dio
    from offgrid_da.dataset_v1 import availability as dav
    manifests = sorted(str(p) for p in dav.AIFS_MANIFESTS.values() if p.exists())
    return {"exp": EXP_ID, "split": split, "n": len(availability_rows(split)), "valid_times_sha256": hashlib.sha256("\n".join(availability_rows(split).valid).encode()).hexdigest(),
            "background_manifests": {m: sha256_file(Path(m)) for m in manifests}, "normalization_sha256": norm_sha, "static_npz_sha256": sha256_file(STATIC_NPZ),
            "static_standardized_sha256": static_sha(), "loss_statistics_sha256": sha256_file(LOSS_STATS), "io_source_sha256": hashlib.sha256(Path(dio.__file__).read_bytes()).hexdigest(),
            "normalization": "legacy_state", "state_layout": "flat", "channels": CHANNELS, "read_path": "dataset_v1.io.read_background / read_target"}


class NCStateDataset(Dataset):
    """Per cycle: normalised AIFS background, normalised ERA5 target (both [82, 121, 240] float32, CHANNELS order), valid time and
    phase.  No observation is read.  ``cache_dir`` (optional) holds the same pairs as float32 ``.npy`` built from the direct path."""

    def __init__(self, split: str, cache_dir: Path | None = None):
        storage_guard()
        if split not in ("train", "val"):
            raise ValueError("2022 / 2023 are not read in Phase 1A")
        self.split = split
        rows = availability_rows(split)
        self.valid_times = [pd.Timestamp(v) for v in rows.valid]
        self.hours = [t.hour for t in self.valid_times]
        self.mean, self.std, norm_sha = state_normalization()
        self.signature_dict = _dataset_signature(split, self.mean, self.std, norm_sha)
        self.signature = hashlib.sha256(json.dumps(self.signature_dict, sort_keys=True).encode()).hexdigest()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_manifest = None
        if self.cache_dir is not None:
            mp = self.cache_dir / f"manifest_{split}.json"
            if not mp.exists():
                raise FileNotFoundError(f"compact cache manifest missing: {mp}")
            man = json.loads(mp.read_text())
            if man["signature"] != self.signature or not man.get("complete") or man["n"] != len(self):
                raise ValueError("compact cache signature / completeness mismatch")
            self.cache_manifest = man

    def __len__(self):
        return len(self.valid_times)

    def direct(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        from offgrid_da.dataset_v1.io import read_background, read_target
        v = self.valid_times[index]
        bg, tg = read_background(v), read_target(v)
        bgn = ((bg - self.mean) / self.std).astype(np.float32)
        tgn = ((tg - self.mean) / self.std).astype(np.float32)
        if not (np.isfinite(bgn).all() and np.isfinite(tgn).all()):
            raise ValueError(f"non-finite normalised state at {v}")
        return bgn, tgn

    def cache_path(self, index: int) -> Path:
        return self.cache_dir / self.split / (self.valid_times[index].strftime("%Y%m%dT%H") + ".npy")

    def __getitem__(self, index: int) -> dict:
        if self.cache_dir is not None:
            arr = np.load(self.cache_path(index))
            if arr.shape != (2, 82, 121, 240) or arr.dtype != np.float32:
                raise ValueError("corrupt compact cache file")
            t = torch.from_numpy(arr)
            bgn, tgn = t[0], t[1]
        else:
            bgn, tgn = (torch.from_numpy(a) for a in self.direct(index))
        return {"background_normalized": bgn, "target_normalized": tgn, "valid_time": self.valid_times[index].isoformat(), "hour": self.hours[index], "index": index}


def nc_collate(samples: list[dict]) -> dict:
    return {"background_normalized": torch.stack([s["background_normalized"] for s in samples]), "target_normalized": torch.stack([s["target_normalized"] for s in samples]),
            "valid_time": [s["valid_time"] for s in samples], "hour": torch.tensor([s["hour"] for s in samples]), "index": torch.tensor([s["index"] for s in samples])}


_CACHE_DS: dict = {}


def _cache_init(split: str):
    """Pool initializer: one dataset per worker process (signature computed once per worker)."""
    _CACHE_DS["ds"] = NCStateDataset(split)


def _cache_task(a):
    i, cache_dir, split = a
    ds = _CACHE_DS["ds"]
    p = Path(cache_dir) / split / (ds.valid_times[i].strftime("%Y%m%dT%H") + ".npy")
    if p.exists():
        return i, p.stat().st_size, sha256_file(p)
    bgn, tgn = ds.direct(i)
    tmp = p.with_suffix(f".{os.getpid()}.tmp.npy")
    np.save(tmp, np.stack([bgn, tgn]))
    os.replace(tmp, p)
    return i, p.stat().st_size, sha256_file(p)


def build_cache(split: str, cache_dir: Path, workers: int = 8) -> dict:
    """Build the compact float32 cache for a split from the direct path (multiprocess, one dataset per worker); per-file sha256 recorded.
    Existing files are only re-hashed, so an interrupted build resumes."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as _mp
    ds = NCStateDataset(split)
    target = cache_dir / split
    target.mkdir(parents=True, exist_ok=True)
    args = [(i, str(cache_dir), split) for i in range(len(ds))]
    t0 = time.time()
    done = [0]
    files = {}
    ctx = _mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_cache_init, initargs=(split,)) as ex:
        for i, size, sha in ex.map(_cache_task, args, chunksize=8):
            files[ds.valid_times[i].strftime("%Y%m%dT%H")] = {"sha256": sha, "bytes": size}
            done[0] += 1
            if done[0] % 250 == 0:
                log(f"cache {split}: {done[0]}/{len(ds)} ({done[0] / (time.time() - t0):.1f} files/s)")
    man = {"split": split, "signature": ds.signature, "signature_dict": ds.signature_dict, "n": len(ds), "complete": len(files) == len(ds), "files": files,
           "format": "float32 .npy [2, 82, 121, 240] = (background_normalized, target_normalized); legacy_state normalisation", "built": timestamp(), "seconds": time.time() - t0, "git_head": git_head()}
    atomic_json(cache_dir / f"manifest_{split}.json", man)
    return man


def verify_cache(split: str, cache_dir: Path, n_sample: int = 64, seed: int = 20261219) -> dict:
    """Bitwise comparison of cached pairs against the direct path on a fixed random sample + first / last cycle of the split."""
    ds = NCStateDataset(split, cache_dir=cache_dir)
    rng = np.random.default_rng(seed)
    idx = sorted(set([0, len(ds) - 1] + rng.choice(len(ds), min(n_sample, len(ds) - 2), replace=False).tolist()))
    rows = []
    for i in idx:
        bgn, tgn = ds.direct(i)
        arr = np.load(ds.cache_path(i))
        ok = np.array_equal(arr[0], bgn) and np.array_equal(arr[1], tgn)
        rows.append({"index": int(i), "valid": ds.valid_times[i].isoformat(), "bitwise_equal": bool(ok), "direct_sha256": hashlib.sha256(np.stack([bgn, tgn]).tobytes()).hexdigest(), "cache_sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
    man = json.loads((cache_dir / f"manifest_{split}.json").read_text())
    out = {"split": split, "n_checked": len(rows), "all_bitwise_equal": all(r["bitwise_equal"] for r in rows), "rows": rows, "cache_signature": man["signature"], "direct_signature": ds.signature,
           "cache_manifest_sha256": sha256_file(cache_dir / f"manifest_{split}.json"), "checked": timestamp()}
    if not out["all_bitwise_equal"]:
        raise ValueError(f"compact cache differs from the direct path: {out}")
    return out


# ---------------------------------------------------------------------------------------------
# official metric (cos-lat SSE per channel and denominator summed over cycles, then sqrt; never a mean of daily RMSEs)
# ---------------------------------------------------------------------------------------------
def latitude_weights(x: torch.Tensor) -> torch.Tensor:
    return torch.cos(torch.deg2rad(torch.linspace(90, -90, x.shape[-2], device=x.device))).clamp_min(0)[None, None, :, None]


def stratum_masks(masks: dict) -> dict:
    """Diagnostic strata as [121, 240] boolean masks: land / ocean (land_fraction ≥ 0.5) and high / low terrain (orography ≥ 1500 m)."""
    land = masks.get("land_ge0.5")
    rec, _, _ = static_standardization()
    from offgrid_da.dataset_v1.operator import StaticFields
    sf = StaticFields(STATIC_NPZ)
    high = sf.channels["orography_m"] >= HIGH_TERRAIN_M
    land = sf.channels["land_fraction"] >= LAND_FRACTION_THRESHOLD
    return {"land": land, "ocean": ~land, "high_terrain": high, "low_terrain": ~high}


def evaluate(model, loader, device, stats: dict, per_cycle: list | None = None, strata: dict | None = None) -> dict:
    """Verbatim sufficient statistics of ``train_step8_5_scaling.evaluate``: per-channel cos-lat SSE and the cos-lat denominator are
    summed over all cycles before the single square root (``error_balanced.metrics``).  Physical units use the actual AIFS state
    scale (``input_std`` of normalization.json), not the da_09 ``physical_std`` (the score itself does not depend on it)."""
    from error_balanced import metrics
    if model is not None:
        model.eval()
    sse = np.zeros(82); baseline = np.zeros(82); den = 0.; cycles = 0
    input_std = np.asarray(json.loads(NORMALIZATION.read_text())["input_std"])
    g = static_tensor().to(device)
    strat_w = strat_den = None
    if strata is not None:
        first = next(iter(loader))                                # shapes only; the real loop re-iterates from the start
        lat = latitude_weights(first["background_normalized"].to(device)).double()
        strat_w = {k: (lat * torch.from_numpy(np.asarray(m, dtype=np.float32)).to(device)[None, None]) for k, m in strata.items()}
        strat_den = {k: float(w.sum()) for k, w in strat_w.items()}
    with torch.inference_mode():
        for batch in loader:
            x = batch["background_normalized"].to(device, non_blocking=True)
            y = batch["target_normalized"].to(device, non_blocking=True)
            pred = x if model is None else model(x, g.expand(x.shape[0], -1, -1, -1))["analysis"]
            if not torch.isfinite(pred).all():
                raise ValueError("Nonfinite evaluation")
            lat = latitude_weights(x).double()
            err = (pred.double() - y.double()).square() * lat
            base = (x.double() - y.double()).square() * lat
            sse_b = err.sum((0, 2, 3)).cpu().numpy(); base_b = base.sum((0, 2, 3)).cpu().numpy()
            den_b = float(lat.expand(len(x), 1, *x.shape[-2:]).sum())
            sse += sse_b; baseline += base_b; den += den_b; cycles += len(x)
            if per_cycle is not None:
                rec = {"valid_time": batch["valid_time"][0], "hour": int(batch["hour"][0]), "den": den_b, "sse": sse_b.tolist(), "baseline_sse": base_b.tolist()}
                if strat_w is not None:
                    rec["strata"] = {k: {"den": strat_den[k], "sse": (base * 0 + err * (w > 0)).sum((0, 2, 3)).cpu().numpy().tolist()} for k, w in strat_w.items()}
                    rec["strata_baseline"] = {k: (base * (w > 0)).sum((0, 2, 3)).cpu().numpy().tolist() for k, w in strat_w.items()}
                per_cycle.append(rec)
    result = metrics(sse, den, stats["loss_weights"], input_std, CHANNELS)
    bg = metrics(baseline, den, stats["loss_weights"], input_std, CHANNELS)
    return {**result, "baseline0_score": bg["score"], "baseline": bg, "cycles": cycles, "denominator": den, "selection_metric": "dimensionless training-error-balanced RMSE (da_09 frozen loss weights, cos-lat SSE pooled over cycles, single sqrt)",
            "physical_unit_note": "physical_rmse_by_channel = normalised RMSE x input_std (actual AIFS state scale of normalization.json), not da_09 physical_std"}


def group_diagnostics(sse: np.ndarray, den: float, weights: np.ndarray) -> dict:
    """Ten groups: sqrt of the frozen-weight-normalised MSE averaged within the group (``sqrt(sum_ch w_ch mse_ch)``), separately from
    the share of score²."""
    mse = np.asarray(sse, np.float64) / den
    total = float((mse * weights).sum())
    out = {}
    for name, ix in GROUPS:
        g = float((mse[ix] * weights[ix]).sum())
        out[CHANNELS[ix[0]].split("@")[0]] = {"group_rmse_normalized": math.sqrt(g), "share_of_score2": g / max(total, 1e-30)}
    return out


# ---------------------------------------------------------------------------------------------
# sample order (identical to Step 8.5: randperm(seed + epoch)), config, model
# ---------------------------------------------------------------------------------------------
def sample_order(seed: int, epoch: int, n: int = TRAIN_CYCLES) -> list[int]:
    return torch.randperm(n, generator=torch.Generator().manual_seed(int(seed) + int(epoch))).tolist()


def sample_order_hash(seed: int, epoch: int, n: int = TRAIN_CYCLES) -> str:
    return hashlib.sha256(np.asarray(sample_order(seed, epoch, n), dtype=np.int64).tobytes()).hexdigest()


def arm_config_path() -> Path:
    return PREFLIGHT / "parameter_match.json"


def frozen_arm_config(arm: str) -> dict:
    """Model hyper-parameters frozen in the pre-registration record (falls back to the plan's suggestions before the record exists)."""
    p = arm_config_path()
    if p.exists():
        rec = json.loads(p.read_text())
        return dict(rec["chosen"][arm]["config"])
    return dict(ARM_CONFIG[arm])


def make_model(arm: str, seed: int, checkpoint_blocks: bool = False, **overrides):
    cfg = dict(frozen_arm_config(arm))
    cfg.update(overrides)
    if arm in ("A", "P"):
        cfg["checkpoint"] = bool(checkpoint_blocks)
    return models.make_arm(arm, seed, **cfg)


def parameter_match(force: bool = False) -> dict:
    """Integer block counts and MLP ratio are matched to S's measured trainable parameters **before any validation result is
    seen**, at the plan's suggested widths (A: 96/192, P: 128/256); the record under PREFLIGHT is frozen and reused.  Parameter counts
    are linear in the integer block counts, so each (ratio) is measured by instantiating four models and the integer grid is
    enumerated analytically; the chosen configuration is instantiated and its count verified.

    Rule (pre-registered): among configurations within ±10 % of S with the plan's width / heads and mlp_ratio 4, require a balanced
    U-Net (n_enc == n_dec ≥ 1, n_coarse ≥ 1) and choose the most uniform stage allocation (smallest |n_enc − n_coarse|), then the
    smallest |gap|; if none exists, repeat with mlp_ratio 2, then with the other widths.  No idle parameters are added."""
    p = arm_config_path()
    if p.exists() and not force:
        return json.loads(p.read_text())
    s_count = models.parameter_count(make_model("S", 0))
    lo, hi = s_count * (1 - PARAM_MATCH_TOLERANCE), s_count * (1 + PARAM_MATCH_TOLERANCE)
    out = {"target": {"arm": "S", "trainable_parameters": s_count, "tolerance": PARAM_MATCH_TOLERANCE, "window": [int(lo), int(hi)]}, "arms": {}, "chosen": {},
           "rule": "plan width/heads + mlp_ratio 4; n_enc == n_dec ≥ 1, n_coarse ≥ 1; within ±10 % of S: most uniform allocation (min |n_enc − n_coarse|), then min |gap|; fallback ratio 2, then other widths; no idle parameters"}
    widths = {"A": ((96, 4), (64, 4), (128, 8)), "P": ((128, 4), (96, 4), (160, 8))}
    for arm in ("A", "P"):
        base_cfg = dict(ARM_CONFIG[arm])
        rows = []
        for d, h in widths[arm]:
            for r in (4, 2):
                def count(ne, nc, nd):
                    return models.parameter_count(models.make_arm(arm, 0, **dict(base_cfg, d=d, heads=h, n_enc=ne, n_coarse=nc, n_dec=nd, mlp_ratio=r)))
                c0 = count(0, 0, 0); ce = count(1, 0, 0) - c0; cc = count(0, 1, 0) - c0; cd = count(0, 0, 1) - c0
                if not (ce == cd):
                    raise ValueError("fine encoder / decoder pair counts differ")
                for ne in range(0, 8):
                    for nd in range(0, 8):
                        for nc in range(0, 10):
                            n = c0 + ne * ce + nc * cc + nd * cd
                            rows.append({"config": dict(base_cfg, d=d, heads=h, n_enc=ne, n_coarse=nc, n_dec=nd, mlp_ratio=r), "trainable_parameters": int(n), "gap_fraction": (n - s_count) / s_count, "analytic": True,
                                         "base": c0, "fine_pair": ce, "coarse_pair": cc})
        def serial(c):
            return {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}
        for r_ in rows:
            r_["config"] = serial(r_["config"])
        def pick(cands):
            cands = [r_ for r_ in cands if lo <= r_["trainable_parameters"] <= hi and r_["config"]["n_enc"] == r_["config"]["n_dec"] >= 1 and r_["config"]["n_coarse"] >= 1]
            cands.sort(key=lambda r_: (abs(r_["config"]["n_enc"] - r_["config"]["n_coarse"]), abs(r_["gap_fraction"]), r_["config"]["n_enc"] + r_["config"]["n_dec"] + r_["config"]["n_coarse"]))
            return cands
        d0, h0 = widths[arm][0]
        chosen = None
        for label, cands in (("plan width, mlp 4", [r_ for r_ in rows if r_["config"]["d"] == d0 and r_["config"]["mlp_ratio"] == 4]), ("plan width, mlp 2", [r_ for r_ in rows if r_["config"]["d"] == d0 and r_["config"]["mlp_ratio"] == 2]),
                             ("any width, mlp 4", [r_ for r_ in rows if r_["config"]["mlp_ratio"] == 4]), ("any width, any ratio", rows)):
            c = pick(cands)
            if c:
                chosen = c[0]; chosen["rule_tier"] = label; break
        if chosen is None:
            chosen = min(rows, key=lambda r_: abs(r_["gap_fraction"])); chosen["rule_tier"] = "outside tolerance (report)"
        actual = models.parameter_count(models.make_arm(arm, 0, **{k: (tuple(v) if isinstance(v, list) else v) for k, v in chosen["config"].items()}))
        if actual != chosen["trainable_parameters"]:
            raise ValueError(f"analytic parameter count {chosen['trainable_parameters']} != instantiated {actual}")
        chosen["instantiated_parameters"] = actual; chosen["within_tolerance"] = bool(lo <= actual <= hi)
        out["arms"][arm] = {"n_configs": len(rows), "n_within_any": int(sum(lo <= r_["trainable_parameters"] <= hi for r_ in rows)),
                            "balanced_within_plan_width_ratio4": [ {k: r_[k] for k in ("config", "trainable_parameters", "gap_fraction")} for r_ in pick([r_ for r_ in rows if r_["config"]["d"] == d0 and r_["config"]["mlp_ratio"] == 4])][:6],
                            "closest_any": min(rows, key=lambda r_: abs(r_["gap_fraction"]))["config"] | {"trainable_parameters": min(rows, key=lambda r_: abs(r_["gap_fraction"]))["trainable_parameters"]}}
        out["chosen"][arm] = chosen
    out["chosen"]["T"] = {"config": dict(ARM_CONFIG["T"]), "trainable_parameters": models.parameter_count(models.make_arm("T", 0)), "gap_fraction": None}
    out["chosen"]["S"] = {"config": dict(ARM_CONFIG["S"]), "trainable_parameters": s_count, "gap_fraction": 0.0}
    out.update(generated=timestamp(), git_head=git_head(), note="frozen before any training / validation of A and P; parameter match is not a FLOPs match")
    atomic_json(p, out)
    return out


def build_config(arm: str, seed: int, loader_workers: int = 4, save_every_steps: int = 2000, log_every_steps: int = 20) -> dict:
    pm = parameter_match()
    stats = loss_statistics()
    return {"name": f"{EXP_ID}_{arm}_s{seed}", "experiment_id": EXP_ID, "run_id": RUN_ID, "arm": arm, "arm_label": ARM_LABEL[arm], "seed": int(seed),
            "model": dict(pm["chosen"][arm]["config"]), "model_trainable_parameters": int(pm["chosen"][arm]["trainable_parameters"]),
            "batch_size": BATCH_SIZE, "optimizer": {"lr": LR, "weight_decay": WEIGHT_DECAY, "betas": [0.9, 0.999], "eps": 1e-8, "amsgrad": False},
            "epochs": EPOCHS, "warmup_steps": WARMUP_STEPS, "cosine_floor": COSINE_FLOOR, "gradient_clip": GRADIENT_CLIP, "patience_epochs": EPOCHS + 1,
            "save_every_steps": int(save_every_steps), "log_every_steps": int(log_every_steps), "loader_workers": int(loader_workers), "pin_memory": True,
            "trial_steps": 256, "trial_validate_every": 64, "trial_validation_cycles": 64,
            "precision": "float32", "tf32": False, "precision_note": "torch.backends.cuda.matmul.allow_tf32 = cudnn.allow_tf32 = False",
            "selection_metric": "dimensionless training-error-balanced RMSE (da_09 frozen loss weights) on 2021, lowest checkpoint, ties → earliest",
            "loss_statistics_sha256": sha256_file(LOSS_STATS), "loss_weights_sha256": hashlib.sha256(json.dumps(stats["loss_weights"]).encode()).hexdigest(),
            "normalization_sha256": sha256_file(NORMALIZATION), "static_standardized_sha256": static_sha(), "static_npz_sha256": sha256_file(STATIC_NPZ),
            "input_normalization": "outputs/single_da_12_aifs_background/normalization.json (train-only 82ch moments = dataset_v1 legacy_state)",
            "background_source": "aifs-single-1.1 6h, N320->0.25->7x7 boxavg->1.5deg (dataset_v1.io.read_background; manifests in signature)",
            "reference": "ERA5 1.5deg (dataset_v1.io.read_target)",
            "observations": "none (static NC; no observation cache is read)",
            "budget": "30 epochs x 4384 updates = 131520 steps, batch 1, full 2021 validation each epoch, no early stop",
            "sample_order": "torch.randperm(4384, generator=manual_seed(seed + epoch)) per epoch (identical to Step 8.5); sha per epoch in epochs.jsonl"}


def lr_schedule(step: int, warmup: int, max_steps: int) -> float:
    if warmup and step < warmup:
        return max(1, step) / warmup
    phase = min(1., max(0., (step - warmup) / max(1, max_steps - warmup)))
    return COSINE_FLOOR + (1 - COSINE_FLOOR) * .5 * (1 + math.cos(math.pi * phase))


# ---------------------------------------------------------------------------------------------
# selection rule (plan §4) — pure functions on a results table so they can be self-tested
# -----------------------------------------------------------------------------
def rank_screen(rows: list[dict]) -> list[dict]:
    """Stage 1: ascending s42 score; exact ties → lower inference latency, fewer parameters, ID alphabetical order."""
    def key(r):
        return (r["score"], r.get("latency_p50_ms", float("inf")), r.get("parameters", 10**12), r["arm"])
    return sorted(rows, key=key)


def circular_block_indices(n_days: int, L: int, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng([seed, L])
    n_blocks = -(-n_days // L)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n_days
    return idx.reshape(n_boot, -1)[:, :n_days]


def scores_from_sse(sse: np.ndarray, den: float, weights: np.ndarray) -> float:
    return float(np.sqrt((sse / den * weights).sum()))


def bootstrap_relative(sse_by_model: dict, den_by_day: np.ndarray, day_of_cycle: np.ndarray, weights: np.ndarray, seeds: tuple, L: int, n_boot: int = BOOT_N) -> dict:
    """Circular block bootstrap by day of r = 100 × (score_H − score_L) / score_H with seeds averaged after recomputing from SSE.
    ``sse_by_model[model][seed]``: [n_cycles, 82]; ``den_by_day``: cos-lat denominator per day (sum of its 4 cycles);
    ``day_of_cycle``: day index per cycle.  Both models and both seeds share the resampled day indices."""
    n_days = len(den_by_day)
    models_ = list(sse_by_model)
    if len(models_) != 2:
        raise ValueError("bootstrap_relative compares exactly two models")
    # per-day SSE per model / seed
    day_sse = {m: {s: np.zeros((n_days, 82)) for s in seeds} for m in models_}
    for m in models_:
        for s in seeds:
            np.add.at(day_sse[m][s], day_of_cycle, sse_by_model[m][s])
    point = {m: {str(s): scores_from_sse(sse_by_model[m][s].sum(0), den_by_day.sum(), weights) for s in seeds} for m in models_}
    mean = {m: float(np.mean(list(point[m].values()))) for m in models_}
    Lm = min(models_, key=lambda m: mean[m]); Hm = [m for m in models_ if m != Lm][0]      # L = lower 2-seed mean score (plan §4.2)
    idx = circular_block_indices(n_days, L, n_boot)
    w_idx_den = den_by_day[idx].sum(1)                                   # [n_boot]
    boot = {m: {s: np.sqrt(((day_sse[m][s][idx].sum(1)) / w_idx_den[:, None] * weights).sum(1)) for s in seeds} for m in models_}
    per_seed = {str(s): 100 * (boot[Hm][s] - boot[Lm][s]) / boot[Hm][s] for s in seeds}          # per-seed r of every resample
    boot_mean = {m: np.mean([boot[m][s] for s in seeds], axis=0) for m in models_}                 # resampled 2-seed mean scores
    r = 100 * (boot_mean[Hm] - boot_mean[Lm]) / boot_mean[Hm]                                       # r on the seed-averaged scores (plan §4.2 definition)
    r_mean_of_per_seed = np.mean([per_seed[str(s)] for s in seeds], axis=0)
    r_point = 100 * (mean[Hm] - mean[Lm]) / mean[Hm]
    r_seeds = {str(s): 100 * (point[Hm][str(s)] - point[Lm][str(s)]) / point[Hm][str(s)] for s in seeds}
    return {"L": Lm, "H": Hm, "block_days": L, "n_boot": int(len(r)), "r_point": r_point, "r_per_seed": r_seeds, "mean_score": mean, "score": point,
            "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], "fraction_r_le_0": float((r <= 0).mean()),
            "ci95_mean_of_per_seed_r": [float(np.percentile(r_mean_of_per_seed, 2.5)), float(np.percentile(r_mean_of_per_seed, 97.5))],
            "ci95_per_seed": {str(s): [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for s, v in per_seed.items()},
            "definition": "per resample: scores recomputed from the resampled per-cycle SSE (cos-lat denominator resampled identically), averaged over the two seeds, then r = 100 (H − L) / H on the seed-averaged scores; per-seed r intervals reported separately"}


def decide(finalists: dict, costs: dict, bootstrap: dict, trend: dict, groups: dict) -> dict:
    """Stage 2 (plan §4.2–4.4).  ``finalists``: {arm: {seed: score}}; ``costs``: {arm: {latency_p50_ms, peak_memory_MiB, parameters}};
    ``bootstrap``: output of ``bootstrap_relative`` (7-day); ``trend`` / ``groups``: review flags."""
    arms = sorted(finalists, key=lambda a: np.mean(list(finalists[a].values())))
    L_, H_ = arms
    r = bootstrap["r_point"]
    same_direction = all(v > 0 for v in bootstrap["r_per_seed"].values())
    lower_above_zero = bootstrap["ci95"][0] > 0
    out = {"L": L_, "H": H_, "r_percent": r, "tolerance_percent": TOLERANCE_REL * 100, "same_direction_both_seeds": same_direction, "ci95_7day": bootstrap["ci95"], "ci_lower_above_zero": lower_above_zero}
    if r >= TOLERANCE_REL * 100 and same_direction and lower_above_zero:
        out.update(status="recommend",recommended=L_, reason="r ≥ 0.10 %, both seeds favour L, 7-day circular-block 95 % lower bound > 0")
    elif r < TOLERANCE_REL * 100:
        la, lb = costs[L_]["latency_p50_ms"], costs[H_]["latency_p50_ms"]
        faster = L_ if la < lb else H_
        other = H_ if faster == L_ else L_
        rel = abs(la - lb) / min(la, lb)
        if rel >= COST_LATENCY_TIE:
            out.update(status="recommend", recommended=faster, cost_rule=f"latency difference {rel:.3%} ≥ 5 % → lower latency", reason="r < 0.10 %: engineering trade-off on inference cost (NOT statistical equivalence)")
        else:
            for key, label in (("peak_memory_MiB", "lower peak memory"), ("parameters", "fewer parameters"), ("arm", "ID alphabetical order")):
                va, vb = costs[L_][key], costs[H_][key]
                if va != vb:
                    win = L_ if va < vb else H_
                    out.update(status="recommend", recommended=win, cost_rule=f"latency within 5 % ({rel:.3%}) → {label}", reason="r < 0.10 %: engineering trade-off on inference cost (NOT statistical equivalence)")
                    break
    else:
        out.update(status="unresolved", recommended=None, reason="r ≥ 0.10 % but the seed direction or the 7-day interval does not support L; no automatic extra runs")
    out["review_flags"] = {"trend": trend.get("flags", []), "groups": groups.get("flags", [])}
    out["needs_manual_review"] = bool(out["review_flags"]["trend"] or out["review_flags"]["groups"])
    out["frozen"] = False
    if out.get("recommended") is not None:
        out["decision"] = f"candidate: {out['recommended']} (both seeds kept); manual review required before any freeze" if out["needs_manual_review"] else f"candidate: {out['recommended']} (both seeds kept); no automatic review flag"
    else:
        out["decision"] = "unresolved — see reason"
    return out


def trend_review(history: dict, n_epochs: int = EPOCHS) -> dict:
    """Flag when, for any seed of the recommended arm, the best checkpoint is the last epoch AND the score still fell ≥ 0.10 % from
    epoch 27 to 30 (1-based).  ``history``: {seed: [ledger rows]} where ``epoch`` is the 0-based ledger index (0..n_epochs−1); reported
    epochs are 1-based.  Also records the train/val gap sqrt(mean balanced train loss) − validation score of the last epoch (same
    dimensionless units)."""
    flags, detail = [], {}
    last = n_epochs - 1                                   # 0-based index of the last epoch
    for seed, rows in history.items():
        by = {int(r["epoch"]): r for r in rows}
        if len(by) != n_epochs:
            flags.append(f"seed {seed}: ledger has {len(by)} epochs, expected {n_epochs}")
        best_epoch = min(by, key=lambda e: (by[e]["validation_score"], e))
        e27, e30 = by.get(last - 3), by.get(last)
        rel = (e27["validation_score"] - e30["validation_score"]) / e27["validation_score"] if e27 and e30 else None
        gap = math.sqrt(e30["train_loss_mean"]) - e30["validation_score"] if e30 else None
        detail[str(seed)] = {"best_epoch": best_epoch + 1, "best_at_last_epoch": best_epoch == last, "rel_change_e27_e30": rel, "train_val_gap_sqrt_loss_minus_score_e30": gap,
                             "last_epoch_score": e30["validation_score"] if e30 else None, "last_epoch_train_loss_mean": e30["train_loss_mean"] if e30 else None}
        if best_epoch == last and rel is not None and rel >= TREND_REL:
            flags.append(f"seed {seed}: best at epoch {n_epochs} and score still falling ≥ 0.10 % from epoch {n_epochs - 3} ({rel:.3%})")
    return {"flags": flags, "detail": detail}


def group_review(groups_by_arm: dict, recommended: str, other: str) -> dict:
    """Flag any of the 10 groups whose 2-seed mean group RMSE (normalised, frozen weights) is > 1 % worse for the recommended arm."""
    flags, detail = [], {}
    for g in groups_by_arm[recommended]:
        a, b = groups_by_arm[recommended][g]["mean"], groups_by_arm[other][g]["mean"]
        rel = (a - b) / b
        detail[g] = {"recommended": a, "other": b, "relative_degradation": rel}
        if rel > GROUP_DEGRADATION:
            flags.append(f"group {g}: {recommended} worse than {other} by {rel:.2%} (2-seed mean)")
    return {"flags": flags, "detail": detail}


# ---------------------------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------------------------
def run_dir(arm: str, seed: int) -> Path:
    return RUNS / arm / f"seed{seed}"


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def result_summary(arm: str, seed: int) -> dict | None:
    p = run_dir(arm, seed) / "result.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    sv = r["selected_validation"]
    return {"arm": arm, "seed": seed, "score": sv["score"], "t2m_K": sv["physical_rmse_by_channel"]["2m_temperature"], "parameters": r["parameters"], "best_step": r["best_step"], "best_epoch": (r["best_epoch"] + 1) if r.get("best_epoch") is not None else None,   # 1-based for reporting (ledger is 0-based)
            "steps": r["steps"], "last_epoch": r["steps"] // TRAIN_CYCLES, "wall_seconds": r["wall_seconds"], "gpu_hours": r["wall_seconds"] / 3600, "peak_memory_MiB": r["peak_memory_MiB"],
            "training_compute_seconds": r["training_compute_seconds"], "data_wait_seconds": r["data_wait_seconds"], "ms_per_step_compute": 1000 * r["training_compute_seconds"] / r["steps"],
            "ms_per_step_wall": 1000 * r["wall_seconds"] / r["steps"],
            "best_pt_sha256": sha256_file(run_dir(arm, seed) / "best.pt") if (run_dir(arm, seed) / "best.pt").exists() else None,
            "result_path": str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def write_json(path: Path, value) -> None:
    atomic_json(path, value)


def gpu_state() -> list[dict]:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    rows = []
    for line in out:
        i, u, mu, mt, ut = [x.strip() for x in line.split(",")]
        rows.append({"index": int(i), "uuid": u, "memory_used_MiB": int(mu), "memory_total_MiB": int(mt), "utilization_percent": int(ut)})
    return rows


def gpu_free(gpu: int) -> tuple[int, int]:
    out = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).split(",")
    return int(out[0]), int(out[1])
