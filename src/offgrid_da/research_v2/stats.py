"""R0.1 — physical boundary of Research V2: the decade statistics (the ONLY normalisation / weighting of the new training and selection
flow), the frozen static fields, and the guard that keeps the old 2018–2020 normalisation and the da_09 loss statistics out of it.

* ``decade_stats()``: terminal NC freeze only (``loader.load_nc_stats``); 82 channels in ``plan_e.common.CHANNELS_SHORT`` order;
  ``raw_train_mean / raw_train_std`` over 2008–2017 used for BOTH background and target; loss weights = 10 groups × 0.1 (reconciled).
* ``static_fields()``: the existing frozen geographic tensor (``outputs/dataset_v1/static/static_1p5.npz``, sha-checked against its manifest)
  with the per-field standardisation frozen in Phase 1A (``static_standardization.json``); standardised tensor sha must reproduce.
* ``old_a_normalization()``: the legacy (2018–2020) moments — READ-ONLY, for the old-A reference forward only; every other use is refused by
  ``forbidden_reference_scan``.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import common as R
from ..dataset_v2.plan_e import common as C
from ..dataset_v2.plan_e import loader as L

FORBIDDEN_REFERENCE_PATTERNS = (
    re.compile(r"phase1a_nc_lib"), re.compile(r"LOSS_STATS"), re.compile(r"single_da_09"), re.compile(r"loss_statistics\.json"),
    re.compile(r"single_da_12_aifs_background/normalization"), re.compile(r"legacy_state"), re.compile(r"da_09"), re.compile(r"legacy_moments"),
)
STATIC_FIELDS = ("land_fraction", "orography_m", "orography_std_m", "sin_lat", "cos_lat", "sin_lon", "cos_lon", "coast_distance_km")
HIGH_TERRAIN_M = 1500.0; LAND_FRACTION_THRESHOLD = 0.5
N_GROUPS = 10; GROUP_SIZE = {"surface": 1, "level": 13}


# ---------------------------------------------------------------------------------------------- decade statistics
def decade_stats() -> dict:
    """Terminal freeze only; returns float64 arrays ``mean`` / ``std`` [82] and ``weights`` [82] plus the signature."""
    st = L.load_nc_stats(); ss, lw = st["state"], st["loss"]
    if ss["channel_names"] != C.CHANNELS_SHORT or lw["channel_names"] != C.CHANNELS_SHORT:
        raise PermissionError("decade statistics channel order differs from the frozen contract")
    if ss["fit_years"] != list(range(2008, 2018)) or lw["fit_years"] != list(range(2008, 2018)) or ss["train_cycles"] != 14612 or lw["cycles"] != 14612:
        raise PermissionError("decade statistics are not fitted on 2008–2017 / 14,612 cycles")
    mean = np.asarray(ss["raw_train_mean"], dtype=np.float64); std = np.asarray(ss["raw_train_std"], dtype=np.float64); w = np.asarray(lw["loss_weights"], dtype=np.float64)
    if mean.shape != (82,) or std.shape != (82,) or w.shape != (82,) or not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all() and np.isfinite(w).all() and (w > 0).all()):
        raise PermissionError("decade statistics malformed")
    recon = lw.get("reconciliation") or {}
    groups = _group_contributions(w, np.asarray(lw["normalized_background_mse"], dtype=np.float64))   # equal 0.1 training-background loss contribution per group
    if not (recon.get("groups_equal_0p1") and all(abs(g - 0.1) < 1e-8 for g in groups)):
        raise PermissionError(f"loss weights are not 10 equal groups × 0.1: {groups}")
    files = {"state_stats": R.sha256_file(C.RUN_DIR / "stats/state_stats.json"), "loss_weights": R.sha256_file(C.RUN_DIR / "stats/loss_weights.json")}
    if files["state_stats"] != R.FROZEN["state_stats_sha256"] or files["loss_weights"] != R.FROZEN["loss_weights_sha256"]:
        raise PermissionError("decade statistics files differ from the frozen SHAs of the plan")
    code = C.pipeline_code_sha256()["sha256"]
    if code != R.FROZEN["pipeline_code_sha256"]:
        raise PermissionError("D5 pipeline code changed since READY_FOR_D5 was issued (签名漂移) — the decade loader refuses")
    return {"mean": mean, "std": std, "weights": w, "channel_names": list(C.CHANNELS_SHORT), "channel_units": dict(C.CHANNEL_UNITS), "fit_years": ss["fit_years"], "train_cycles": ss["train_cycles"],
            "state_stats_sha256": ss["sha256"], "loss_weights_sha256": lw["sha256"], "files_sha256": files, "loader_signature": st["freeze"]["loader"]["signature"], "d5_pipeline_code_sha256": code,
            "group_contributions": groups, "denominator_cos_lat_sum": lw["denominator_cos_lat_sum"], "baseline_score_training_background": (lw.get("training_baseline") or {}).get("score")}


GROUPS = [(i, [i]) for i in range(4)] + [(4 + 13 * k, list(range(4 + 13 * k, 4 + 13 * (k + 1)))) for k in range(6)]   # 10 groups: 4 surface + 6 level variables


def _group_contributions(w: np.ndarray, mse_n: np.ndarray) -> list[float]:
    """Σ_c w_c · mse_n,c per group over the training-background normalised MSE (the ``fit_weights`` invariant: 0.1 per group)."""
    return [float((w[ix] * mse_n[ix]).sum()) for _, ix in GROUPS]


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x.astype(np.float64) - mean[:, None, None]) / std[:, None, None]).astype(np.float32)


def denormalize(xn: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (xn.astype(np.float64) * std[:, None, None] + mean[:, None, None]).astype(np.float32)


def round_trip(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict:
    """Reversibility of the float32 normalised representation: ``denormalize(normalize(x))`` must return ``x`` within one float32 ULP of the
    *normalised* value (the physical resolution of the representation is ULP(xn)·σ per channel — e.g. ≈ 6e-5 m²/s² for z_1000 whose mean is
    736 and σ 1080 while physical values near 0 exist; that is a property of float32 normalisation, not a data defect)."""
    xn = normalize(x, mean, std).astype(np.float64); back = denormalize(xn.astype(np.float32), mean, std).astype(np.float64)
    err_n = np.abs(back - x.astype(np.float64)) / std[:, None, None]
    ulp = np.spacing(np.abs(xn.astype(np.float32))).astype(np.float64); ulp = np.where(ulp == 0, np.finfo(np.float32).tiny, ulp)
    return {"max_err_in_normalized_ulp": float((err_n / ulp).max()), "max_abs_err_physical": float(np.abs(back - x.astype(np.float64)).max()), "worst_channel": C.CHANNELS_SHORT[int(np.unravel_index(np.argmax(err_n / ulp), err_n.shape)[0])]}


def round_trip_ok(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> bool:
    return round_trip(x, mean, std)["max_err_in_normalized_ulp"] <= 1.0


# ---------------------------------------------------------------------------------------------- old (reference-only) statistics
def old_a_normalization(allow_reference: bool = False) -> dict:
    """Legacy (2018–2020) moments of the old A checkpoints.  Allowed ONLY when ``allow_reference`` is set by the old-A reference forward."""
    if not allow_reference:
        raise PermissionError("the legacy 2018–2020 normalisation is reference-only (old A forward); it may not enter the new training / selection flow")
    p = C.ROOT / R.FROZEN["old_a_normalization"]; doc = json.loads(p.read_text())
    if doc["train_cycles"] != 4384 or doc.get("validation_or_test_used"):
        raise PermissionError("legacy normalisation is not the 2018–2020 train-only record")
    from ..data.full_state_data import CHANNELS
    if doc["channel_names"] != list(CHANNELS):
        raise PermissionError("legacy normalisation channel order differs from full_state_data.CHANNELS")
    return {"mean": np.asarray(doc["input_mean"], dtype=np.float64), "std": np.asarray(doc["input_std"], dtype=np.float64), "sha256": R.sha256_file(p), "path": str(p), "reference_only": True}


def forbidden_reference_scan(obj, where: str = "config") -> list[str]:
    """Recursively scan strings of a config / module path for references to the old statistics; returns the offending strings."""
    hits: list[str] = []

    def walk(o, path_):
        if isinstance(o, str):
            if any(p.search(o) for p in FORBIDDEN_REFERENCE_PATTERNS):
                hits.append(f"{path_}: {o}")
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k, f"{path_}.{k}"); walk(v, f"{path_}.{k}")
        elif isinstance(o, (list, tuple, set)):
            for i, v in enumerate(o):
                walk(v, f"{path_}[{i}]")
    walk(obj, where)
    return hits


def assert_no_old_statistics(config: dict, where: str = "training config") -> None:
    hits = forbidden_reference_scan(config, where)
    if hits:
        raise PermissionError(f"old statistics referenced in the new flow: {hits}")


# ---------------------------------------------------------------------------------------------- static fields (frozen geographic tensor)
class StaticFields:
    """Raw [8,121,240] float32 fields in ``STATIC_FIELDS`` order, the Phase-1A per-field standardisation, the standardised tensor and the strata masks."""

    def __init__(self, npz: Path | None = None, manifest: Path | None = None, standardization: Path | None = None):
        from ..dataset_v1.operator import StaticFields as SF
        from ..dataset_v1.static import CHANNELS as ORDER
        if tuple(ORDER) != STATIC_FIELDS:
            raise ValueError("static channel order differs from the plan")
        self.npz = Path(npz or C.STATIC_NPZ); self.manifest_p = Path(manifest or (C.ROOT / "outputs/dataset_v1/static/manifest.json")); self.std_p = Path(standardization or (C.ROOT / R.FROZEN["phase1a_static_standardization"]))
        man = json.loads(self.manifest_p.read_text()); self.npz_sha256 = R.sha256_file(self.npz)
        if self.npz_sha256 != man["output_sha256"]:
            raise ValueError("static_1p5.npz differs from its manifest sha")
        sf = SF(self.npz); stack = sf.stack().astype(np.float32)
        if stack.shape != (8, 121, 240) or not np.isfinite(stack).all():
            raise ValueError("static fields: unexpected shape or non-finite values")
        if not (0. <= stack[0].min() and stack[0].max() <= 1.):
            raise ValueError("land_fraction outside [0, 1]")
        glat = np.deg2rad(np.linspace(90, -90, 121)); lon = np.deg2rad(np.arange(240) * 1.5)
        np.testing.assert_allclose(stack[3], np.repeat(np.sin(glat)[:, None], 240, axis=1), atol=1e-6); np.testing.assert_allclose(stack[4], np.repeat(np.cos(glat)[:, None], 240, axis=1), atol=1e-6)
        np.testing.assert_allclose(stack[5], np.repeat(np.sin(lon)[None, :], 121, axis=0), atol=1e-6); np.testing.assert_allclose(stack[6], np.repeat(np.cos(lon)[None, :], 121, axis=0), atol=1e-6)
        rec = json.loads(self.std_p.read_text())
        if rec["fields"] != list(STATIC_FIELDS) or rec["npz_sha256"] != self.npz_sha256:
            raise ValueError("static standardisation record does not match the frozen fields / npz")
        self.mean = np.asarray(rec["mean"], np.float32); self.std = np.asarray(rec["std"], np.float32)
        std_t = ((stack - self.mean[:, None, None]) / self.std[:, None, None]).astype(np.float32)
        self.standardized_sha256 = hashlib.sha256(std_t.tobytes()).hexdigest()
        if self.standardized_sha256 != rec["standardized_sha256"]:
            raise ValueError("static standardisation tensor changed")
        self.raw = stack; self.standardized = std_t; self.record = rec
        self.land = stack[0] >= LAND_FRACTION_THRESHOLD; self.ocean = ~self.land; self.high = stack[1] >= HIGH_TERRAIN_M; self.low = ~self.high
        self.units = rec.get("units") or {"land_fraction": "0-1", "orography_m": "m", "orography_std_m": "m", "sin_lat": "radian", "cos_lat": "radian", "sin_lon": "radian", "cos_lon": "radian", "coast_distance_km": "km"}

    def tensor(self):
        import torch
        return torch.from_numpy(np.ascontiguousarray(self.standardized))

    def strata(self) -> dict[str, np.ndarray]:
        return {"land": self.land, "ocean": self.ocean, "high_terrain": self.high, "low_terrain": self.low}

    def describe(self) -> dict:
        return {"npz": str(self.npz), "npz_sha256": self.npz_sha256, "standardization_record": str(self.std_p), "standardized_sha256": self.standardized_sha256, "fields": list(STATIC_FIELDS),
                "units": self.units, "mean": self.mean.tolist(), "std": self.std.tolist(), "cells": {"land": int(self.land.sum()), "ocean": int(self.ocean.sum()), "high_terrain": int(self.high.sum()), "total": int(self.land.size)}}
