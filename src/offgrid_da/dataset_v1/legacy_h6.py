"""D6 — legacy H6 compatibility view: the production H6 token block (M1/L6/H6 arms of obs_time_pilot) rebuilt from Dataset V1.

The frozen production cache (``outputs/obs_time_pilot/metar_cache/befdbf86…/<cycle>.pt``, 7,304 cycles) stores METAR tokens normalised
with the da_12 state moments, ordered by (variable, station name), plus the 6-slot hourly history.  ``legacy_h6_tokens`` rebuilds
exactly that block from the V1 METAR view (same QC chain, same split, same alias list) so that

  * ``compare_with_cache`` checks every tensor bit-for-bit against the frozen cache, and
  * ``forward_check`` runs the frozen H6 checkpoint (``obs_time_pilot/runs/h6/seed42/best.pt``) on the same background with the
    V1-built tokens and with the cached tokens and compares the analysis fields (max |Δ|).

Reference adapters for the C0+ additional sources (1000 km, METAR K80, A K48, D K24 nearest-neighbour policies) live in
``legacy_sources.py``; the window / de-duplication differences between V1 and C0+ are itemised there.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, read_json, stamp_of
from .features import metar_records, derive_metar_tokens
from .stats import legacy_moments, METAR_VARS
from ..data.metar_multivar import SPECS

H6_RUN = ROOT / "outputs/obs_time_pilot/runs/h6/seed42"
H6_CACHE = ROOT / "outputs/obs_time_pilot/metar_cache/befdbf8672f8fc87c071010a37ec5487253540744bd85b7ca530a8140cb612f8"
LEGACY_CHANNEL = {"T2M": "2m_temperature", "U10": "10m_u_component_of_wind", "V10": "10m_v_component_of_wind", "Td": "2m_temperature", "MSLP": "mean_sea_level_pressure"}


def legacy_h6_tokens(valid, static=None) -> dict:
    """Production token block (L6 arrays + H6 history) in the frozen ordering, built from the V1 METAR view.  Torch tensors."""
    import torch
    toks, _ = metar_records(valid, static, None, None, "legacy_state", 6, include_history=True)
    if not toks.get("n"):
        raise ValueError(f"empty METAR view for {valid}")
    var = toks["variable"].astype(np.int64); sid = np.array([str(toks["station_table"][i]) for i in toks["station_idx"]], dtype=object)
    order = np.lexsort((np.array([str(s) for s in sid]), var))          # frozen production ordering: (variable, stationName)
    var = var[order]; values = toks["value"][order].astype(np.float32)
    legacy = legacy_moments()
    means = np.array([legacy[LEGACY_CHANNEL[METAR_VARS[int(v)]]][0] for v in var], np.float32); stds = np.array([legacy[LEGACY_CHANNEL[METAR_VARS[int(v)]]][1] for v in var], np.float32)
    instrument = np.array([SPECS[int(v)]["instrument"] for v in var], np.float32); rep = np.array([SPECS[int(v)]["representativeness"] for v in var], np.float32); err = np.hypot(instrument, rep)
    n = len(var)
    out = {"obs_values": torch.from_numpy(values.copy()), "obs_values_normalized": torch.from_numpy(((values - means) / stds).copy()),
           "obs_variables": torch.from_numpy(var.astype(np.int64)), "obs_locations": torch.from_numpy(np.stack((toks["lat"][order], toks["lon"][order], toks["elev_m"][order]), -1).astype(np.float32)),
           "obs_time_offsets": torch.from_numpy(toks["time_offset_min"][order].copy()), "obs_sources": torch.zeros(n, dtype=torch.int64), "obs_quality": torch.from_numpy(toks["quality"][order].astype(np.int64)),
           "obs_error": torch.from_numpy(err), "obs_error_normalized": torch.from_numpy(err / stds), "obs_error_instrument": torch.from_numpy(instrument), "obs_error_representativeness": torch.from_numpy(rep),
           "obs_station_role": torch.zeros(n, dtype=torch.int64), "observation_mask": torch.ones(n, dtype=torch.bool), "context_station_ids": [str(s) for s in sid[order]]}
    hv = toks["history_values"][order]; hm = toks["history_mask"][order]
    hist_norm = np.zeros_like(hv, dtype=np.float32)
    for vid, name in METAR_VARS.items():
        m = var == vid
        if m.any():
            mean, std = legacy[LEGACY_CHANNEL[name]]
            hist_norm[m] = ((hv[m].astype(np.float64) - mean) / std).astype(np.float32)       # float64 arithmetic then cast, as the production builder
    out.update({"history_values": torch.from_numpy(np.where(hm, hist_norm, 0.0).astype(np.float32)), "history_mask": torch.from_numpy(hm.copy()), "history_age_hours": torch.from_numpy(np.where(hm, toks["history_age_h"][order], 0.0).astype(np.float32)),
                "history_variables": torch.from_numpy(var)})
    return out


def compare_with_cache(valid, static=None) -> dict:
    """Bitwise comparison of the V1-built block with the frozen production cache file."""
    import torch
    mine = legacy_h6_tokens(valid, static)
    cached = torch.load(H6_CACHE / (stamp_of(valid) + ".pt"), weights_only=False)
    out = {"valid": stamp_of(valid), "n_tokens_mine": int(len(mine["obs_values"])), "n_tokens_cache": int(len(cached["L6"]["obs_values"])), "equal": {}}
    for k, v in cached["L6"].items():
        mv = mine.get(k)
        if isinstance(v, torch.Tensor):
            out["equal"][k] = bool(mv is not None and mv.shape == v.shape and torch.equal(mv, v))
        else:
            out["equal"][k] = bool(mv == v)
    for k, v in cached["H6"].items():
        mv = mine.get(k)
        out["equal"]["H6." + k] = bool(mv.shape == v.shape and torch.equal(mv, v))
    out["all_equal"] = all(out["equal"].values())
    return out


def _model(device):
    import torch
    from ..models.multisource_analysis import MultisourceAnalysisModel
    cfg = read_json(H6_RUN / "config.json")["model"]
    ck = torch.load(H6_RUN / "best.pt", map_location="cpu", weights_only=False)
    m = MultisourceAnalysisModel(channels=82, dim=cfg["dim"], heads=cfg["heads"], depth=cfg["depth"], injection=cfg["injection"], radius_km=cfg["radius_km"], max_neighbors=cfg["max_neighbors"],
                                 query_chunk=int(cfg["query_chunk"]), temporal=True, radiosonde=False, max_steps=int(cfg["max_steps"]))
    m.load_state_dict(ck["model"], strict=True); m.to(device).eval()
    return m, ck


def forward_check(valid, device="cuda:0", static=None) -> dict:
    """H6 checkpoint forward on the frozen cache tokens vs on the V1-built tokens (same background, same device)."""
    import torch
    from .io import read_background
    from .stats import legacy_moments
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device); model, ck = _model(dev)
    cached = torch.load(H6_CACHE / (stamp_of(valid) + ".pt"), weights_only=False)
    mine = legacy_h6_tokens(valid, static)
    stats = read_json(ROOT / "outputs/single_da_12_aifs_background/normalization.json")
    mean = torch.tensor(stats["input_mean"], dtype=torch.float32)[:, None, None]; std = torch.tensor(stats["input_std"], dtype=torch.float32)[:, None, None]
    x = ((torch.from_numpy(read_background(valid)) - mean) / std).unsqueeze(0).to(dev)

    def run(tok):
        obs = {k: tok[k].unsqueeze(0).to(dev) for k in ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask")}
        hist = {"values": tok["history_values"].unsqueeze(0).to(dev), "mask": tok["history_mask"].unsqueeze(0).to(dev), "age_hours": tok["history_age_hours"].unsqueeze(0).to(dev), "variables": tok["history_variables"].unsqueeze(0).to(dev)}
        with torch.inference_mode():
            return model(x, obs, history=hist)["analysis"]

    a = run(cached["L6"] | {k: cached["H6"][k] for k in ("history_values", "history_mask", "history_age_hours", "history_variables")})
    b = run(mine)
    return {"valid": stamp_of(valid), "n_tokens": int(len(mine["obs_values"])), "checkpoint_step": int(ck["step"]), "checkpoint_best": float(ck["best"]), "device": str(dev),
            "analysis_max_abs_diff": float((a - b).abs().max()), "analysis_bitwise_equal": bool(torch.equal(a, b)), "analysis_abs_max": float(a.abs().max())}
