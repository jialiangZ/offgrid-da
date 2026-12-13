"""Build L6 / H6 (+ radiosonde) pilot samples for the 32 pilot cycles (plan B1/B2 data side).

Sample file ``outputs/obs_time_pilot/samples/<valid>.pt`` (raw reports never committed):
  * ``M1``: the existing one-hour tokens, loaded from the frozen per-cycle cache (``metar_multivar_cache``), so the
    M1 arm is literally the production input;
  * ``L6``: tokens of the latest qualifying report per (station, variable) within 6 h (same QC chain, same
    normalisation, same spatial selection), ``L6_consistent_with_M1`` = True iff the W=1 records reproduce the cache;
  * ``H6``: for every L6 token the hour-bin sequence ``values [N, 6] / mask / age_hours / variables`` (bin k = 1..6);
  * ``R``: radiosonde segment features (strict or in-window group), ``features [R, 13] / mask / locations / meta``.
  * grid inputs (background_normalized / reference_normalized 82 ch) come from the AIFS test-year dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.metar_multivar import SPECS, normalization as metar_normalization
from .common import OUT, ROOT, AIFS_EXP, RADIOSONDE_BANDS, RADIOSONDE_WINDOW_H, LATENCY_MIN, atomic_json, timestamp, git_head
from . import metar_timeline as mt
from . import radiosonde as rs

SAMPLES = OUT / "samples"


def _scales():
    return metar_normalization(json.loads((AIFS_EXP / "normalization.json").read_text()))


def _state_scales():
    stats = json.loads((AIFS_EXP / "normalization.json").read_text())
    names = stats["channel_names"]; mean = np.array(stats["input_mean"]); std = np.array(stats["input_std"])
    return {n: (float(mean[i]), float(std[i])) for i, n in enumerate(names)}


def pack_context(records: pd.DataFrame, valid, scales) -> dict:
    """Same arrays as ``metar_multivar.pack_records`` (context role) for an arbitrary set of latest records."""
    ids = records.variable.to_numpy(dtype=np.int64)
    values = records.value.to_numpy(dtype=np.float32)
    means = np.array([scales[int(v)][0] for v in ids], dtype=np.float32); std = np.array([scales[int(v)][1] for v in ids], dtype=np.float32)
    instrument = np.array([SPECS[int(v)]["instrument"] for v in ids], dtype=np.float32)
    rep = np.array([SPECS[int(v)]["representativeness"] for v in ids], dtype=np.float32)
    err = np.hypot(instrument, rep)
    arrays = {"values": values, "values_normalized": (values - means) / std, "variables": ids,
              "locations": records[["latitude", "longitude", "elevation"]].to_numpy(dtype=np.float32),
              "time_offsets": ((pd.to_datetime(records.timeObs) - pd.Timestamp(valid)).dt.total_seconds() / 60).to_numpy(dtype=np.float32),
              "sources": np.zeros(len(records), dtype=np.int64), "quality": records.quality.to_numpy(dtype=np.int64),
              "error": err, "error_normalized": err / std, "error_instrument": instrument, "error_representativeness": rep,
              "station_role": np.zeros(len(records), dtype=np.int64)}
    out = {"obs_" + k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}
    out["observation_mask"] = torch.ones(len(records), dtype=torch.bool)
    out["context_station_ids"] = records.stationName.astype(str).tolist()
    return out


def history_tensors(latest: pd.DataFrame, per_bin: pd.DataFrame, window_h: int, scales) -> dict:
    """Sequences aligned with ``latest`` rows: values [N, W] (normalised), mask, age_hours, variables [N]."""
    n = len(latest); W = window_h
    values = np.zeros((n, W), dtype=np.float32); mask = np.zeros((n, W), dtype=bool); age = np.zeros((n, W), dtype=np.float32)
    key = {(s, int(v)): i for i, (s, v) in enumerate(zip(latest.stationName, latest.variable))}
    for s, v, b, val, a in zip(per_bin.stationName, per_bin.variable, per_bin.bin, per_bin.value, per_bin.age_min):
        i = key.get((s, int(v)))
        if i is None or b < 1 or b > W:
            continue
        values[i, b - 1] = (val - scales[int(v)][0]) / scales[int(v)][1]
        age[i, b - 1] = a / 60.0
        mask[i, b - 1] = True
    return {"history_values": torch.from_numpy(values), "history_mask": torch.from_numpy(mask), "history_age_hours": torch.from_numpy(age),
            "history_variables": torch.from_numpy(latest.variable.to_numpy(dtype=np.int64))}


def radiosonde_tensors(sel: pd.DataFrame, lev: pd.DataFrame, valid, state_scales, group: str) -> dict:
    """Segment features per (profile, band), 15 dims: [logp, xyz(3), elev/1000, age_h/6, T_n, u_n, v_n, n_lev/20, valid_T, valid_uv, band one-hot(3)]."""
    tmean, tstd = state_scales["temperature@500hPa"]; umean, ustd = state_scales["u_component_of_wind@500hPa"]; vmean, vstd = state_scales["v_component_of_wind@500hPa"]
    bands = rs.band_table(sel, lev)
    lat = sel.set_index("profile_id").lat; lon = sel.set_index("profile_id").lon; el = sel.set_index("profile_id").elev_m
    feats, locs, meta = [], [], []
    t = pd.Timestamp(valid)
    for _, b in bands.iterrows():
        pid = b.profile_id
        if pid not in lat.index:
            continue
        la, lo = float(lat[pid]), float(lon[pid]) % 360.0
        age_h = (t - sel.loc[sel.profile_id == pid, "launch_time"].iloc[0]).total_seconds() / 3600.0 if pd.notna(sel.loc[sel.profile_id == pid, "launch_time"].iloc[0]) else (t - sel.loc[sel.profile_id == pid, "nominal_time"].iloc[0]).total_seconds() / 3600.0
        band_id = {"850-1100": 0, "500-850": 1, "0-500": 2}[b.band]
        f = [float((b.logp_mean - np.log(500.0)) / np.log(2.0)),  # mean log-p of the band, normalised at 500 hPa
             np.cos(np.deg2rad(la)) * np.cos(np.deg2rad(lo)), np.cos(np.deg2rad(la)) * np.sin(np.deg2rad(lo)), np.sin(np.deg2rad(la)),
             (float(el[pid]) if pd.notna(el[pid]) else 0.0) / 1000.0, age_h / 6.0,
             (b.t_mean - tmean) / tstd if np.isfinite(b.t_mean) else 0.0, (b.u_mean - umean) / ustd if np.isfinite(b.u_mean) else 0.0, (b.v_mean - vmean) / vstd if np.isfinite(b.v_mean) else 0.0,
             b.n_levels / 20.0, float(b.n_t > 0), float(b.n_uv > 0), float(band_id == 0), float(band_id == 1), float(band_id == 2)]
        feats.append(f); locs.append([la, lo, float(el[pid]) if pd.notna(el[pid]) else 0.0])
        meta.append({"profile_id": pid, "station_id": str(sel.loc[sel.profile_id == pid, "station_id"].iloc[0]), "band": b.band, "n_levels": int(b.n_levels), "n_t": int(b.n_t), "n_uv": int(b.n_uv),
                     "age_h": age_h, "strict": bool(sel.loc[sel.profile_id == pid, "strict"].iloc[0]), "launch_time": str(sel.loc[sel.profile_id == pid, "launch_time"].iloc[0]),
                     "received": str(sel.loc[sel.profile_id == pid, "received"].iloc[0])})
    F = np.array(feats, dtype=np.float32).reshape(-1, 15)
    return {"sonde_features": torch.from_numpy(F), "sonde_mask": torch.ones(len(F), dtype=torch.bool) if len(F) else torch.zeros(0, dtype=torch.bool),
            "sonde_locations": torch.tensor(np.array(locs, dtype=np.float32).reshape(-1, 3)), "sonde_meta": meta, "sonde_group": group}


def build(cycles, window_h: int = 6, with_radiosonde: bool = True, allow_download: bool = False, decoded_dir: Path | None = None, sonde_groups=("strict", "time_ok")) -> dict:
    sys_path = ROOT / "scripts"
    import sys
    if str(sys_path) not in sys.path:
        sys.path.insert(0, str(sys_path))
    from eval_independent_2022_da12 import AIFSTestYearDataset
    from offgrid_da.data.multivar_dataset import MultivarMetarDataset
    ds = AIFSTestYearDataset(2021)
    index = {pd.Timestamp(r["valid_utc"]).tz_convert("UTC").tz_localize(None): i for i, r in enumerate(ds.rows)}
    mm = MultivarMetarDataset(ROOT, "val", experiment=AIFS_EXP)
    scales = _scales(); state_scales = _state_scales()
    hist = mt.MetarHistory(allow_download=allow_download, download_budget_bytes=int(256 * 2**20) if allow_download else None)
    rep = parts = lev = None
    if with_radiosonde:
        rep, parts, lev = rs.read_decoded(decoded_dir or (OUT / "radiosonde/decoded"))
    SAMPLES.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for valid in cycles:
        valid = pd.Timestamp(valid)
        raw = hist.read(valid, max(window_h, 1))
        if raw is None:
            index_rows.append({"valid": valid.isoformat(), "status": "missing partitions"}); continue
        per_bin, funnel = mt.hourly_latest(raw, valid, window_h, LATENCY_MIN)
        l6 = mt.latest_within(per_bin, window_h); l6 = l6.loc[l6.role == "context"].reset_index(drop=True)
        m1 = per_bin.loc[(per_bin.bin == 1) & (per_bin.role == "context")]
        sample = {"valid_time": valid, "L6": pack_context(l6, valid, scales), "H6": history_tensors(l6, per_bin.loc[per_bin.role == "context"], window_h, scales),
                  "funnel": funnel, "window_h": window_h}
        # M1 tokens from the production cache + consistency check with our W=1 records
        i = index.get(valid)
        if i is not None:
            cached = mm.observation_sample(i)
            m1c = {k: v for k, v in cached.items() if k.startswith("obs_") or k == "observation_mask" or k == "context_station_ids"}
            sample["M1"] = m1c
            ours = pack_context(m1.sort_values(["variable", "stationName"]).reset_index(drop=True), valid, scales)
            same_set = set(zip(ours["context_station_ids"], ours["obs_variables"].tolist())) == set(zip(m1c["context_station_ids"], m1c["obs_variables"].tolist()))
            ours_vals = sorted(zip(ours["context_station_ids"], ours["obs_variables"].tolist(), np.round(ours["obs_values"].numpy(), 4)))
            cache_vals = sorted(zip(m1c["context_station_ids"], m1c["obs_variables"].tolist(), np.round(m1c["obs_values"].numpy(), 4)))
            sample["M1_consistency"] = {"same_station_variable_set": bool(same_set), "same_values_rounded_1e-4": bool(ours_vals == cache_vals),
                                        "n_cached": int(len(m1c["context_station_ids"])), "n_ours": int(len(ours["context_station_ids"]))}
            grid = ds[i]
            sample["grid_state"] = grid["grid_state"]; sample["reference_normalized"] = grid["reference_normalized"]
        if with_radiosonde and rep is not None:
            fname = [x for x in rep.file.unique() if valid.strftime("%Y%m%d") in x and f"t{valid.hour:02d}z" in x]
            if fname:
                sub_rep = rep.loc[rep.file == fname[0]]; sub_parts = parts.loc[parts.file == fname[0]]
                for group in sonde_groups:
                    sel = rs.select_profiles(sub_rep, sub_parts, valid, RADIOSONDE_WINDOW_H, LATENCY_MIN)
                    sel = sel.loc[sel.strict] if group == "strict" else sel.loc[sel.time_ok]
                    sample[f"R_{group}"] = radiosonde_tensors(sel, lev.loc[lev.file == fname[0]], valid, state_scales, group)
                    sample[f"R_{group}"]["n_profiles"] = int(sel.shape[0])
        path = SAMPLES / (valid.strftime("%Y%m%dT%H") + ".pt")
        torch.save(sample, path)
        index_rows.append({"valid": valid.isoformat(), "path": str(path.relative_to(ROOT)), "n_L6": int(len(sample["L6"]["context_station_ids"])),
                           "n_M1": sample.get("M1_consistency", {}).get("n_cached"), "M1_consistent": sample.get("M1_consistency", {}).get("same_values_rounded_1e-4"),
                           "H6_slots_filled_fraction": float(sample["H6"]["history_mask"].float().mean()),
                           "n_sonde_strict": sample.get("R_strict", {}).get("n_profiles"), "n_sonde_time_ok": sample.get("R_time_ok", {}).get("n_profiles"),
                           "sonde_segments_strict": int(sample.get("R_strict", {}).get("sonde_mask", torch.zeros(0)).sum()), "sonde_segments_time_ok": int(sample.get("R_time_ok", {}).get("sonde_mask", torch.zeros(0)).sum())})
        print(index_rows[-1], flush=True)
    atomic_json(SAMPLES / "index.json", {"generated": timestamp(), "git_head": git_head(), "window_h": window_h, "samples": index_rows, "downloaded_bytes": hist.downloaded_bytes})
    return {"n": len(index_rows), "missing": sum(1 for r in index_rows if r.get("status")), "index": str((SAMPLES / "index.json").relative_to(ROOT))}
