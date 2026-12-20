"""R1 — per-channel acceptance in physical units.  For every channel (82) and every statistic the comparison is done in that channel's
own unit with cos-lat area weights: signed bias, RMSE, |Δ| P99 / P99.9 / max.  Mixed-unit maxima or RMS are never a pass criterion
(they are reported only for orientation, grouped by unit).  Identity items (expected valid time, input frames, checkpoint, regrid weight
matrices, coordinates, channel order, units, shapes, finiteness) are strict: no tolerance can waive them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

LAT = np.linspace(90, -90, 121); LON = np.arange(240) * 1.5; P = np.array(C.PRESSURES)


def load_state(path) -> tuple[np.ndarray, dict]:
    """[82,121,240] float64 (+ the grid arrays) from a ``state_*.npz`` / ``background_*.npz``; layout surface[4,1,121,240] + level[6,13,121,240]."""
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if not {"surface", "level", "latitude", "longitude", "pressure_hpa"} <= keys:
            raise ValueError(f"{path}: keys {sorted(keys)}")
        s, l = z["surface"], z["level"]
        if s.shape != (4, 1, 121, 240) or l.shape != (6, 13, 121, 240):
            raise ValueError(f"{path}: shapes {s.shape} {l.shape}")
        arr = np.concatenate([s[:, 0], l.reshape(78, 121, 240)]).astype(np.float64)
        meta = {"lat": np.array(z["latitude"]), "lon": np.array(z["longitude"]), "pressure": np.array(z["pressure_hpa"]), "dtype": str(s.dtype)}
    return arr, meta


def area_weights(lat=LAT) -> np.ndarray:
    """[121] normalised cos-lat weights (clamped ≥ 0, sum 1); each grid point of row i has weight w[i] / n_lon (sums to 1 over the field)."""
    w = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64))).clip(min=0.0)
    return w / w.sum()


def _weighted_percentiles(d: np.ndarray, w_row: np.ndarray, qs=(0.99, 0.999)) -> list[float]:
    """Area-weighted quantiles of |Δ| over all grid points (weights w_row per latitude row, uniform along longitude)."""
    wpt = np.repeat(w_row[:, None], d.shape[1], axis=1).ravel(); flat = d.ravel()
    order = np.argsort(flat, kind="stable"); cw = np.cumsum(wpt[order]); cw /= cw[-1]
    return [float(flat[order][np.searchsorted(cw, q, side="left").clip(0, len(flat) - 1)]) for q in qs]


def channel_stats(a: np.ndarray, b: np.ndarray, lat=LAT) -> list[dict]:
    """Per channel: bias = Σw(a−b), rmse = sqrt(Σw(a−b)²), |Δ| weighted P99 / P99.9 / max; ``a`` is the new field, ``b`` the reference."""
    w = area_weights(lat)
    rows = []
    for i, ch in enumerate(C.CHANNELS_SHORT):
        d = a[i] - b[i]; ad = np.abs(d)
        p99, p999 = _weighted_percentiles(ad, w)
        wg = w[:, None] / d.shape[1]                                     # per grid point: w(lat) / n_lon, sums to 1 over the field
        rows.append({"channel": ch, "unit": C.CHANNEL_UNITS[ch], "bias": float((d * wg).sum()), "rmse": float(np.sqrt((d ** 2 * wg).sum())),
                     "abs_p99": p99, "abs_p999": p999, "abs_max": float(ad.max()), "n": int(d.size)})
    return rows


def identity_checks(new_path, ref_path, expected: dict, forward_record: dict | None) -> dict:
    """Strict identity: everything must match exactly.  ``expected``: sample_id, valid_utc, aifs_frames, checkpoint_sha256,
    weight_matrices (dict name → sha), channel_order (list), units (dict), shapes.  ``forward_record``: JSON written by the AIFS-venv
    forward (frames used + their sha, checkpoint sha, weight-matrix shas, venv versions, GPU uuid)."""
    a, ma = load_state(new_path); b, mb = load_state(ref_path) if ref_path else (None, None)
    chk = {}
    chk["shapes"] = a.shape == (82, 121, 240) and (b is None or b.shape == a.shape)
    chk["dtype_float32_contract"] = ma["dtype"] == "float32" and (mb is None or mb["dtype"] == "float32")
    chk["finite_new"] = bool(np.isfinite(a).all()); chk["finite_ref"] = bool(b is None or np.isfinite(b).all())
    chk["lat_90_to_minus90"] = bool(np.array_equal(ma["lat"], LAT)); chk["lon_0_to_358_5"] = bool(np.array_equal(ma["lon"], LON)); chk["pressure_order"] = bool(ma["pressure"].tolist() == C.PRESSURES)
    chk["grid_equal_ref"] = bool(b is None or (np.array_equal(ma["lat"], mb["lat"]) and np.array_equal(ma["lon"], mb["lon"]) and np.array_equal(ma["pressure"], mb["pressure"])))
    if forward_record:
        chk["forward_frames_match_expected"] = forward_record.get("stamps") == list(expected["aifs_frames"])
        chk["forward_frame_sha_recorded"] = all(len(str(s)) == 64 for s in forward_record.get("frame_sha256", []))
        chk["forward_checkpoint_sha"] = forward_record.get("checkpoint_sha256") == expected["checkpoint_sha256"] == C.CKPT_SHA
        wm = forward_record.get("weight_matrices") or {}
        exp_wm = expected.get("weight_matrices") or {}
        chk["forward_weight_matrices_match"] = bool(wm) and (not exp_wm or wm == exp_wm)
        chk["forward_valid_time"] = forward_record.get("valid_utc") == expected["valid_utc"]
    else:
        chk["forward_frames_match_expected"] = chk["forward_frame_sha_recorded"] = chk["forward_checkpoint_sha"] = chk["forward_weight_matrices_match"] = chk["forward_valid_time"] = False
    chk["channel_order"] = expected["channel_order"] == C.CHANNELS_SHORT
    chk["units_declared"] = expected["units"] == C.CHANNEL_UNITS
    chk["all"] = all(chk.values())
    return chk


def compare_states(new_path, ref_path, expected: dict, forward_record: dict | None = None) -> dict:
    """Full comparison of a new background against a reference (R1).  ``per_channel`` rows + unit-grouped maxima (reporting only)."""
    ident = identity_checks(new_path, ref_path, expected, forward_record)
    a, _ = load_state(new_path); b, _ = load_state(ref_path)
    rows = channel_stats(a, b)
    by_unit = {}
    for r in rows:
        u = by_unit.setdefault(r["unit"], {"abs_max": 0.0, "abs_p999": 0.0, "bias_abs": 0.0, "rmse": 0.0, "channels": 0})
        u["abs_max"] = max(u["abs_max"], r["abs_max"]); u["abs_p999"] = max(u["abs_p999"], r["abs_p999"]); u["bias_abs"] = max(u["bias_abs"], abs(r["bias"])); u["rmse"] = max(u["rmse"], r["rmse"]); u["channels"] += 1
    return {"sample_id": expected["sample_id"], "valid_utc": expected["valid_utc"], "identity": ident, "identity_all": ident["all"],
            "per_channel": rows, "by_unit_reporting_only": by_unit, "new_path": str(new_path), "ref_path": str(ref_path),
            "note": "per-channel statistics in physical units; mixed-unit aggregates are for orientation only and never a criterion"}


def stats_matrix(comp: dict) -> pd.DataFrame:
    return pd.DataFrame(comp["per_channel"])


def exceedances(comp: dict, thresholds: dict) -> list[dict]:
    """Channels/statistics outside the locked thresholds (threshold = calibration new-new upper bound × 1.5; zero bound → strict equality)."""
    out = []
    for r in comp["per_channel"]:
        th = thresholds["channels"].get(r["channel"], {})
        for st in C.STATS:
            if st == "bias":
                v = abs(r["bias"])
            else:
                v = r[st]
            bound = th.get(st)
            if bound is None:
                out.append({"channel": r["channel"], "stat": st, "value": v, "bound": None, "reason": "no threshold"}); continue
            if bound == 0.0:
                ok = v == 0.0
            else:
                ok = v <= bound
            if not ok:
                out.append({"channel": r["channel"], "stat": st, "value": v, "bound": bound, "reason": "strict equality required" if bound == 0.0 else "above bound"})
    return out


def within(comp: dict, thresholds: dict) -> bool:
    return comp["identity_all"] and not exceedances(comp, thresholds)


def upper_bounds(comps: list[dict]) -> dict:
    """Per channel / statistic: max |value| over a set of comparisons (calibration new-new)."""
    ch = {}
    for c in comps:
        for r in c["per_channel"]:
            d = ch.setdefault(r["channel"], {"bias": 0.0, "rmse": 0.0, "abs_p99": 0.0, "abs_p999": 0.0, "abs_max": 0.0})
            for st in C.STATS:
                v = abs(r[st]); d[st] = max(d[st], v)
    return {"channels": ch, "n_comparisons": len(comps)}


def lock_thresholds(cal: dict, factor: float = 1.5) -> dict:
    ch = {c: {st: (0.0 if v == 0.0 else v * factor) for st, v in d.items()} for c, d in cal["channels"].items()}
    th = {"version": "E-v1", "rule": "per channel × statistic: calibration new-new max |value| × 1.5; zero upper bound → strict equality", "factor": factor, "channels": ch,
          "n_calibration_comparisons": cal["n_comparisons"], "stats": list(C.STATS), "scope": "new-new comparisons only (old references are listed separately, never mixed into calibration)"}
    th["sha256"] = hashlib.sha256(json.dumps(ch, sort_keys=True).encode()).hexdigest()
    return th
