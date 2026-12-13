"""Cheap information-content diagnostic for plan task 5 (what can hour-bin history add beyond the latest report?).

For every context token of the pilot samples with >= 2 valid hour slots, bilinearly sample the ERA5 reference at
the station and compare the pooled linear explanatory power (R^2, over all 32 samples) of
  latest slot only                vs   latest + previous 1 / 2 / 3 / 5 slots (plus their ages),
per METAR variable.  This is a linear, station-vs-1.5deg-grid proxy (representativeness error ~2.5 K dominates
the residual); it measures whether earlier slots carry information about the state at t that the latest report
does not, NOT what the network will achieve.  Also reports the age of the previous slots.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import OUT, atomic_json, timestamp, git_head
from .sample_builder import SAMPLES, _state_scales
from ..data.alignment import sample_background_at_obs


def _r2(X, y):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ beta
    return float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()), beta


def run() -> dict:
    index = json.loads((SAMPLES / "index.json").read_text())["samples"]
    rows = [r for r in index if r.get("path")]
    scales = _state_scales()
    latg, lon = np.linspace(90, -90, 121), np.arange(240) * 1.5
    from ..data.full_state_data import CHANNELS
    ch = CHANNELS  # state channel order: u10, v10, T2M, MSLP, geopotential@..., ...
    var_names = {0: "2m_temperature", 1: "10m_u_component_of_wind", 2: "10m_v_component_of_wind", 3: "2m_dewpoint_temperature", 4: "mean_sea_level_pressure"}
    obs_scale = {v: scales[n] for v, n in var_names.items() if n in scales}   # dewpoint has no ERA5 channel: skipped
    cols = {v: {"latest": [], "prev": [], "age": [], "ref": [], "age_latest": []} for v in var_names}
    for r in rows:
        s = torch.load(r["path"], weights_only=False)
        ref = s["reference_normalized"].numpy(); mean = np.array(json.loads((OUT.parent / "single_da_12_aifs_background/normalization.json").read_text())["input_mean"]); std = np.array(json.loads((OUT.parent / "single_da_12_aifs_background/normalization.json").read_text())["input_std"])
        l6 = s["L6"]; h6 = s["H6"]
        locs = l6["obs_locations"].numpy(); vars_ = l6["obs_variables"].numpy(); mask = h6["history_mask"].numpy(); vals = h6["history_values"].numpy(); age = h6["history_age_hours"].numpy()
        for v, name in var_names.items():
            if v not in obs_scale or name not in ch:
                continue
            sel = (vars_ == v) & mask[:, 0] & mask[:, 1]
            if not sel.any():
                continue
            ci = ch.index(name)
            la = locs[sel, 0]; lo = locs[sel, 1] % 360
            refv = sample_background_at_obs(ref[ci] * std[ci] + mean[ci], latg, lon, la, lo)
            ok = np.isfinite(refv)
            m, sd = obs_scale[v]
            cols[v]["latest"].append(vals[sel, 0][ok] * sd + m); cols[v]["prev"].append(vals[sel, 1][ok] * sd + m)
            cols[v]["age"].append(age[sel, 1][ok]); cols[v]["ref"].append(refv[ok]); cols[v]["age_latest"].append(age[sel, 0][ok])
    out = {"generated": timestamp(), "git_head": git_head(), "samples": len(rows), "variables": {}}
    for v, d in cols.items():
        if not d["latest"]:
            continue
        latest = np.concatenate(d["latest"]); prev = np.concatenate(d["prev"]); ref = np.concatenate(d["ref"]); age = np.concatenate(d["age"]); age_l = np.concatenate(d["age_latest"])
        r2_l, _ = _r2(latest[:, None], ref); r2_lp, _ = _r2(np.stack([latest, prev], 1), ref)
        r2_lpa, _ = _r2(np.stack([latest, prev, age_l, age], 1), ref)
        # how much of the residual after the latest report is explained by the previous slot
        resid = ref - np.polyval(np.polyfit(latest, ref, 1), latest)
        r2_prev_on_resid, _ = _r2(prev[:, None], resid)
        out["variables"][var_names[v]] = {"n_tokens_with_2_slots": int(len(latest)), "r2_latest_only": r2_l, "r2_latest_plus_prev": r2_lp, "r2_latest_prev_ages": r2_lpa,
                                          "r2_prev_on_residual_after_latest": r2_prev_on_resid, "prev_slot_age_h_p50": float(np.median(age)), "prev_slot_age_h_p95": float(np.percentile(age, 95)),
                                          "latest_age_h_p50": float(np.median(age_l)), "corr_latest_ref": float(np.corrcoef(latest, ref)[0, 1]), "corr_prev_ref": float(np.corrcoef(prev, ref)[0, 1]),
                                          "rmse_ref_minus_latest": float(np.sqrt(((ref - latest) ** 2).mean())), "rmse_ref_minus_prev": float(np.sqrt(((ref - prev) ** 2).mean()))}
    atomic_json(OUT / "metar_history/history_information.json", out)
    return out


def markdown(res: dict) -> str:
    L = ["### 历史槽的线性信息量（32 样本合并；参考 = 站点处双线性 ERA5；仅取 ≥2 个有效槽的 token）", "",
         "| METAR 变量 | token 数 | 最新槽年龄 p50 (h) | 上一槽年龄 p50 / p95 (h) | corr(最新, ERA5) | corr(上一槽, ERA5) | RMSE ERA5−最新 / ERA5−上一槽 | R² 最新 | R² 最新+上一槽 | R² +年龄 | 上一槽对最新残差的 R² |", "|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|"]
    for v, d in res["variables"].items():
        L.append(f"| {v} | {d['n_tokens_with_2_slots']:,} | {d['latest_age_h_p50']:.2f} | {d['prev_slot_age_h_p50']:.2f} / {d['prev_slot_age_h_p95']:.2f} | {d['corr_latest_ref']:.4f} | {d['corr_prev_ref']:.4f} | {d['rmse_ref_minus_latest']:.3f} / {d['rmse_ref_minus_prev']:.3f} | {d['r2_latest_only']:.4f} | {d['r2_latest_plus_prev']:.4f} | {d['r2_latest_prev_ages']:.4f} | {d['r2_prev_on_residual_after_latest']:.5f} |")
    return "\n".join(L)
