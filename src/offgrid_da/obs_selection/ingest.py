"""Ingest profile (plan §A1.5): single-step cost of H6 vs H6 + one extra source on a real pilot cycle, keeping the H6
neighbours unchanged.  The extra source is fed through the existing *independent* branch of ``MultisourceAnalysisModel``
(``RadiosondeEncoder`` + own cross-attention, radius 1000 km, ≤12 tokens per grid query) — the same parameterisation used for
the pilot's radiosonde branch — as a cost stand-in for a point-wind/temperature branch.  Nothing is trained or saved.

Reported per arm: forward+backward step time (median of N), peak CUDA memory, fraction of grid queries with a non-zero update,
token count; and CPU-side candidate retrieval: KD-tree query of the 29,040 grid cells against the source tokens, number of
tokens within 1000 km per query (median / p95), truncation rate at 12 (branch cap) and 80 (METAR cap).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, atomic_json, timestamp, git_head
from .audit import h6_locations, _xyz, cycle_of_file, col

DECODED = OUT / "decoded"
OBS_KEYS = ("obs_values_normalized", "obs_locations", "obs_time_offsets", "obs_variables", "obs_sources", "obs_quality", "observation_mask",
            "obs_error", "obs_error_normalized", "obs_error_instrument", "obs_error_representativeness", "obs_station_role")
STATE_SCALES = {}


def state_scales() -> dict:
    if not STATE_SCALES:
        stats = json.loads((OUT.parent / "single_da_12_aifs_background/normalization.json").read_text())
        for n, m, s in zip(stats["channel_names"], stats["input_mean"], stats["input_std"]):
            STATE_SCALES[n] = (float(m), float(s))
    return STATE_SCALES


def std_atm_pressure_hpa(height_m: float) -> float:
    h = max(0.0, min(float(height_m), 20000.0))
    return 1013.25 * (1 - 2.25577e-5 * h) ** 5.25588


def band_onehot(p_hpa: float) -> list[int]:
    return [int(p_hpa >= 850), int(500 <= p_hpa < 850), int(p_hpa < 500)]


def point_tokens(lat, lon, p_hpa, age_h, t_k, u, v, elev=None) -> tuple[np.ndarray, np.ndarray]:
    """15-dim features in the ``radiosonde_tensors`` layout: [logp_n, xyz(3), elev/1000, age_h/6, T_n, u_n, v_n, n_lev/20, valid_T, valid_uv, band(3)]."""
    sc = state_scales(); tm, ts = sc["temperature@500hPa"]; um, us = sc["u_component_of_wind@500hPa"]; vm, vs = sc["v_component_of_wind@500hPa"]
    la = np.deg2rad(np.asarray(lat, float)); lo = np.deg2rad(np.asarray(lon, float) % 360.0)
    n = len(lat); F = np.zeros((n, 15), dtype=np.float32)
    F[:, 0] = (np.log(np.asarray(p_hpa, float)) - np.log(500.0)) / np.log(2.0)
    F[:, 1] = np.cos(la) * np.cos(lo); F[:, 2] = np.cos(la) * np.sin(lo); F[:, 3] = np.sin(la)
    F[:, 4] = (np.asarray(elev if elev is not None else np.zeros(n), float)) / 1000.0
    F[:, 5] = np.asarray(age_h, float) / 6.0
    T = np.asarray(t_k, float); U = np.asarray(u, float); V = np.asarray(v, float)
    F[:, 6] = np.where(np.isfinite(T), (T - tm) / ts, 0.0); F[:, 7] = np.where(np.isfinite(U), (U - um) / us, 0.0); F[:, 8] = np.where(np.isfinite(V), (V - vm) / vs, 0.0)
    F[:, 9] = 1.0 / 20.0; F[:, 10] = np.isfinite(T).astype(float); F[:, 11] = (np.isfinite(U) & np.isfinite(V)).astype(float)
    for i, p in enumerate(np.asarray(p_hpa, float)):
        F[i, 12:15] = band_onehot(p)
    locs = np.stack((np.asarray(lat, float), np.asarray(lon, float) % 360.0, np.asarray(elev if elev is not None else np.zeros(n), float)), -1).astype(np.float32)
    return F, locs


def load_source(stream: str, valid) -> tuple[np.ndarray, np.ndarray, dict]:
    """Effective-group tokens of one stream for one cycle (strict for aircraft/AMV, retrospective in-window for ASCAT)."""
    from offgrid_da.obs_time.radiosonde import wind_uv
    t = pd.Timestamp(valid); tag = {"S4_aircar": "aircar_d15", "S4_aircft": "aircft_d15", "S5_ascatw": "ascatw_d15", "S6_satwnd": "satwnd_d15"}[stream]
    df = pd.read_parquet(DECODED / f"{tag}_reports.parquet")
    f = [x for x in df.file.unique() if t.strftime("%Y%m%d") in x and f"t{t.hour:02d}z" in x][0]
    g = df.loc[(df.file == f) & df.obs_time.notna() & df.lat.notna()].copy()
    age = (t - g.obs_time).dt.total_seconds() / 3600
    g = g.loc[(age >= 0) & (age <= 6)]
    if "received" in g and g.received.notna().any():
        g = g.loc[g.received <= t + pd.Timedelta(minutes=30)]
    n_before = len(g)
    if stream.startswith("S4"):
        key = g.assign(minute=g.obs_time.dt.floor("min"), lat3=g.lat.round(3), lon3=g.lon.round(3))
        g = g.loc[~key.duplicated(subset=["platform_id", "minute", "lat3", "lon3"]).to_numpy()] if "platform_id" in g else g
        height = col(g, "flvl_m").fillna(col(g, "height_m")).fillna(col(g, "ialt_m")).fillna(col(g, "psal_m"))
        p = col(g, "prlc_pa") / 100.0
        p = p.fillna(height.map(std_atm_pressure_hpa)).fillna(500.0)
        u, v = wind_uv(col(g, "wdir").fillna(0).to_numpy(), col(g, "wspd").to_numpy())
        u = np.where(col(g, "u_ms").notna(), col(g, "u_ms"), u); v = np.where(col(g, "v_ms").notna(), col(g, "v_ms"), v)
        T = g.t_k.to_numpy() if "t_k" in g else np.full(len(g), np.nan)
        F, L = point_tokens(g.lat.to_numpy(), g.lon.to_numpy(), p.to_numpy(), age[g.index].to_numpy(), T, u, v)
        info = {"n_in_window": int(n_before), "n_tokens": int(len(g)), "n_platforms": int(g.platform_id.nunique()) if "platform_id" in g else None,
                "p_hpa_p10_p50_p90": [float(p.quantile(.1)), float(p.quantile(.5)), float(p.quantile(.9))]}
    elif stream == "S5_ascatw":
        sub = g.sample(n=min(len(g), 20000), random_state=0) if len(g) > 20000 else g   # cost probe: cap at 20k cells (full file = 117k-150k)
        u, v = wind_uv(sub.wd10.to_numpy(), sub.ws10.to_numpy())
        F, L = point_tokens(sub.lat.to_numpy(), sub.lon.to_numpy(), np.full(len(sub), 1013.25), age[sub.index].to_numpy(), np.full(len(sub), np.nan), u, v)
        info = {"n_in_window": int(n_before), "n_tokens": int(len(sub)), "n_platforms": int(sub.said.nunique()), "capped_at_20000": bool(n_before > 20000)}
    else:  # S6_satwnd
        sub = g.sample(n=min(len(g), 20000), random_state=0) if len(g) > 20000 else g   # cost probe: cap at 20k vectors (full strict group = 300k-426k/cycle)
        u, v = wind_uv(sub.wdir.to_numpy(), sub.wspd.to_numpy())
        F, L = point_tokens(sub.lat.to_numpy(), sub.lon.to_numpy(), (sub.prlc_pa / 100.0).to_numpy(), age[sub.index].to_numpy(), np.full(len(sub), np.nan), u, v)
        info = {"n_in_window": int(n_before), "n_tokens": int(len(sub)), "n_platforms": int(sub.said.nunique()), "capped_at_20000": bool(n_before > 20000)}
    return F, L.astype(np.float32), info


def retrieval_profile(L: np.ndarray, radius_km: float = 1000.0) -> dict:
    """CPU candidate retrieval cost and neighbour statistics of the extra source over the 29,040 grid cells."""
    from scipy.spatial import cKDTree
    latg = np.linspace(90, -90, 121); lon_ = np.arange(240) * 1.5
    gla, glo = np.meshgrid(latg, lon_, indexing="ij")
    t0 = time.time()
    counts = cKDTree(_xyz(L[:, 0], L[:, 1])).query_ball_point(_xyz(gla.ravel(), glo.ravel()), r=2 * np.sin(np.deg2rad(radius_km / 6371.0 / 2) * 2 / 2) if False else 2 * np.sin(radius_km / 6371.0 / 2), return_length=True)
    secs = time.time() - t0
    return {"retrieval_seconds": round(secs, 3), "n_tokens": int(len(L)), "neighbours_within_1000km_p50": int(np.median(counts)), "neighbours_p95": int(np.percentile(counts, 95)),
            "frac_queries_with_any": float((counts > 0).mean()), "truncation_rate_cap12": float((counts > 12).mean()), "truncation_rate_cap80": float((counts > 80).mean())}


def run(valid="2021-01-15T00", streams=("S4_aircar", "S4_aircft", "S5_ascatw", "S6_satwnd"), gpu: int = 1, reps: int = 5) -> pd.DataFrame:
    import torch
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    from ..models.multisource_analysis import MultisourceAnalysisModel
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    model = MultisourceAnalysisModel(channels=82, dim=128, heads=8, depth=4, injection="layered", radius_km=1000., max_neighbors=80, query_chunk=1024, temporal=True, radiosonde=True).to(device).eval()
    cache = torch.load(next((OUT.parent / "obs_time_pilot/metar_cache").glob("befdbf86*")) / f"{pd.Timestamp(valid).strftime('%Y%m%dT%H')}.pt", weights_only=False)
    obs = {k: cache["L6"][k].unsqueeze(0).to(device) for k in OBS_KEYS if k in cache["L6"]}
    hist = {"values": cache["H6"]["history_values"].unsqueeze(0).to(device), "mask": cache["H6"]["history_mask"].unsqueeze(0).to(device),
            "age_hours": cache["H6"]["history_age_hours"].unsqueeze(0).to(device), "variables": cache["H6"]["history_variables"].unsqueeze(0).to(device)}
    bg = torch.randn(1, 82, 121, 240, device=device); ref = torch.randn(1, 82, 121, 240, device=device)
    h6loc = (cache["L6"]["obs_locations"][:, :2].numpy(),)

    def step(extra=None):
        if extra is not None:
            F, L = extra
            sonde = {"features": torch.from_numpy(F).unsqueeze(0).to(device), "mask": torch.ones(1, len(F), dtype=torch.bool, device=device), "locations": torch.from_numpy(L).unsqueeze(0).to(device)}
        else:
            sonde = None
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        out = model(bg, obs, history=hist, radiosonde=sonde)
        loss = ((out["analysis"] - ref) ** 2).mean(); loss.backward(); model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); return time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 20, out.get("sonde_active_queries_fraction", 0.0)

    rows = []
    for _ in range(2):
        step()
    base = [step() for _ in range(reps)]
    rows.append({"arm": "H6", "source": "-", "step_ms_median": round(1000 * np.median([b[0] for b in base]), 1), "step_ms_min": round(1000 * min(b[0] for b in base), 1),
                 "peak_MiB": round(max(b[1] for b in base), 0), "active_query_fraction": 0.0, "n_extra_tokens": 0, "n_H6_tokens": int(obs["observation_mask"].sum().item())})
    for s in streams:
        try:
            F, L, info = load_source(s, valid)
        except Exception as e:  # noqa: BLE001
            rows.append({"arm": f"H6+{s}", "source": s, "error": f"{type(e).__name__}: {str(e)[:80]}"}); continue
        ret = retrieval_profile(L)
        for _ in range(2):
            step((F, L))
        res = [step((F, L)) for _ in range(reps)]
        rows.append({"arm": f"H6+{s}", "source": s, "step_ms_median": round(1000 * np.median([r[0] for r in res]), 1), "step_ms_min": round(1000 * min(r[0] for r in res), 1),
                     "peak_MiB": round(max(r[1] for r in res), 0), "active_query_fraction": round(float(np.mean([r[2] for r in res])), 4),
                     "n_extra_tokens": info["n_tokens"], "n_in_window": info["n_in_window"], "n_platforms": info.get("n_platforms"), "p_hpa_p10_p50_p90": info.get("p_hpa_p10_p50_p90"),
                     "step_ms_vs_H6_pct": round(100 * (np.median([r[0] for r in res]) / np.median([b[0] for b in base]) - 1), 1), "peak_MiB_vs_H6": round(max(r[1] for r in res) - max(b[1] for b in base), 0),
                     "n_H6_tokens": int(obs["observation_mask"].sum().item()), **ret})
        print(s, info, ret, rows[-1]["step_ms_median"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "inventory/ingest_profile.csv", index=False)
    atomic_json(OUT / "inventory/ingest_profile.json", {"generated": timestamp(), "git_head": git_head(), "cycle": valid, "model": "MultisourceAnalysisModel tiny 128x4 temporal+radiosonde branch (cost stand-in for an independent point-source branch)",
                                                        "branch": "RadiosondeEncoder + own cross-attention, radius 1000 km, <=12 tokens/query", "device": torch.cuda.get_device_name(0), "rows": rows})
    return df
