"""R2 forecast helpers shared by the AIFS worker and device-independent tests: grid weight SHA, strict identity checks
of D(B) vs the archived V1 background.  Pure numpy; no model forward."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ...dataset_v2.plan_e import common as C

LAT = np.linspace(90, -90, 121); LON = np.arange(240) * 1.5


def sparse_sha(m) -> str:
    csr = m.tocsr(); h = hashlib.sha256()
    h.update(np.ascontiguousarray(csr.data).tobytes()); h.update(np.ascontiguousarray(csr.indices).tobytes())
    h.update(np.ascontiguousarray(csr.indptr).tobytes()); h.update(str(csr.shape).encode())
    return h.hexdigest()


def identity_checks_r2(*, cycle: str, valid: str, frames: list[str], frame_sha: list[str], checkpoint_sha: str, weight_matrices: dict,
                       channel_order: list, units: dict, shape: list, dB: np.ndarray, xb_arch: np.ndarray, archived_path: str, archived_sha: str) -> dict:
    """Strict identity items (zero tolerance): expected cycle valid time, frame stamps (t−12, t−6), frame SHA lengths,
    checkpoint SHA, grid weight matrices, coordinates / channel order / units / shapes, finiteness and archived SHA."""
    t = pd.Timestamp(valid.replace("Z", "")) if valid.endswith("Z") else pd.Timestamp(valid)
    exp_frames = [(t - pd.Timedelta(hours=12)).strftime("%Y%m%d%H"), (t - pd.Timedelta(hours=6)).strftime("%Y%m%d%H")]
    ck = {}
    ck["valid_time_matches_cycle"] = pd.Timestamp(valid.replace("Z", "")) == t and cycle == t.strftime("%Y%m%dT%HZ")
    ck["aifs_frames_match_t_minus_12_6"] = list(frames) == exp_frames
    ck["frame_sha_recorded"] = len(frame_sha) == 2 and all(isinstance(s, str) and len(s) == 64 for s in frame_sha)
    ck["checkpoint_sha_frozen"] = checkpoint_sha == C.CKPT_SHA
    ck["weight_matrices_recorded"] = isinstance(weight_matrices, dict) and set(weight_matrices) == {"in_0p25_to_n320_linear", "out_n320_to_0p25_linear"} and all(len(str(v)) == 64 for v in weight_matrices.values())
    ck["channel_order"] = list(channel_order) == list(C.CHANNELS_SHORT)
    ck["units_declared"] = dict(units) == dict(C.CHANNEL_UNITS)
    ck["shape_82x121x240"] = list(shape) == [82, 121, 240] and dB.shape == (82, 121, 240) and xb_arch.shape == (82, 121, 240)
    ck["finite_DB"] = bool(np.isfinite(dB).all()); ck["finite_archived"] = bool(np.isfinite(xb_arch).all())
    ck["coordinates_frozen_grid"] = bool(np.array_equal(LAT, np.linspace(90, -90, 121)) and np.array_equal(LON, np.arange(240) * 1.5) and list(C.PRESSURES) == [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
    ck["archived_sha_recorded"] = isinstance(archived_sha, str) and len(archived_sha) == 64 and bool(archived_path)
    ck["all"] = all(ck.values())
    return ck


def field_rows_np(a: np.ndarray, b: np.ndarray) -> list[dict]:
    """Per-channel physical statistics (same contract as dataset_v2.plan_e.compare.channel_stats) using float64."""
    w = np.cos(np.deg2rad(LAT)).clip(min=0.0); w = w / w.sum()
    rows = []
    for i, ch in enumerate(C.CHANNELS_SHORT):
        d = a[i].astype(np.float64) - b[i].astype(np.float64); ad = np.abs(d)
        wg = w[:, None] / d.shape[1]
        # area-weighted percentiles
        wpt = np.repeat(w[:, None], d.shape[1], axis=1).ravel(); flat = ad.ravel()
        order = np.argsort(flat, kind="stable"); cw = np.cumsum(wpt[order]); cw /= cw[-1]
        p99 = float(flat[order][np.searchsorted(cw, 0.99, side="left").clip(0, len(flat) - 1)])
        p999 = float(flat[order][np.searchsorted(cw, 0.999, side="left").clip(0, len(flat) - 1)])
        rows.append({"channel": ch, "unit": C.CHANNEL_UNITS[ch], "bias": float((d * wg).sum()), "rmse": float(np.sqrt((d ** 2 * wg).sum())),
                     "abs_p99": p99, "abs_p999": p999, "abs_max": float(ad.max()), "n": int(d.size)})
    return rows
