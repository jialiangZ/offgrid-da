"""D5.3 — versioned statistics: state normalisation, observation normalisation and innovation statistics.

Everything is fitted on **train-only input-eligible records** (2018–2020, split == train, pair_ok): METAR context stations with the
alias-excluded names removed (held-out stations never enter), ACARS / drifter strict records of the cycle views.  Validation and
test years are never touched.  Products (``stats/<signature>/``):

  state_stats.json     per-channel mean / std of the 82 background channels over all train grid points (float64 streaming), compared
                       with the legacy ``single_da_12_aifs_background/normalization.json`` (the da_12 / H6 input normalisation)
  obs_stats.json       per source × variable (× pressure band for ACARS): count, mean, std, quantiles of the observed value, of the
                       background equivalent at the report point (operator; same-time t background, so an asynchronous difference for
                       age > 0), of the innovation (value − background equivalent), of the observation age and of the receipt latency;
                       plus the legacy state-moment normalisation of each key so the H6 tokens can be reproduced
  loss_weights.json    reference (path + sha256) to the frozen da_09 error-balanced loss statistics; physical RMSE = normalised RMSE ×
                       state std (tested in ``tests/test_dataset_v1.py``)

The signature covers the inputs (METAR view signature, static manifest sha, legacy normalisation sha, number of train cycles) and
the operator / stats code, so a change of any input produces a new version instead of overwriting an old one.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, STATS, AUDIT, atomic_json, timestamp, git_head, read_json, sha256_file
from .operator import state_equiv, StaticFields
from .io import read_background

LEGACY_NORMALIZATION = ROOT / "outputs/single_da_12_aifs_background/normalization.json"
LOSS_STATS = ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json"
PRESS_LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
BAND_NAMES = ("p<300", "300-500", "500-700", "700-850", ">=850")
QS = (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
METAR_VARS = {0: "T2M", 1: "U10", 2: "V10", 3: "Td", 4: "MSLP"}
LEGACY_METAR_CHANNEL = {"T2M": "2m_temperature", "U10": "10m_u_component_of_wind", "V10": "10m_v_component_of_wind", "Td": "2m_temperature", "MSLP": "mean_sea_level_pressure"}
LEGACY_ACARS_VAR = {"T": "temperature", "U": "u_component_of_wind", "V": "v_component_of_wind"}
V_T, V_UV, V_PMSL = 1, 2, 4
SUBSAMPLE = {"metar": 1, "aircraft": 16, "drifter": 1}      # deterministic 1-in-k cycle subsample for quantiles


def params() -> dict:
    return {"train_years": [2018, 2019, 2020], "metar_tokens": "latest per (station, variable) within 6 h, context role, alias excluded", "aircraft_drifter": "strict cycle-view records (no thinning)",
            "background_equivalent": "operator.state_equiv, mode logp, surface clamp 1050 hPa, background valid at t (asynchronous difference for age > 0)",
            "bands_hpa": list(BAND_NAMES), "quantiles": QS, "subsample": SUBSAMPLE, "drifter_wind": "masked by decision (TIWM undocumented); not fitted"}


def signature(inputs: dict) -> str:
    srcs = [Path(__file__), Path(__file__).with_name("operator.py")]
    return hashlib.sha256(json.dumps({"params": params(), "inputs": inputs, "sources": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in srcs}}, sort_keys=True).encode()).hexdigest()


class Acc:
    """Streaming mean / std / count + a deterministic subsample (every ``every``-th call) for quantiles."""

    def __init__(self, every: int = 1):
        self.n = 0; self.s = 0.0; self.s2 = 0.0; self.every = every; self.sample = []; self.k = 0

    def add(self, x):
        x = np.asarray(x, dtype=np.float64); x = x[np.isfinite(x)]
        if not len(x):
            return
        self.n += len(x); self.s += float(x.sum()); self.s2 += float((x * x).sum())
        self.k += 1
        if self.every <= 1 or self.k % self.every == 0:
            self.sample.append(x.astype(np.float32))

    def merge(self, other: "Acc"):
        self.n += other.n; self.s += other.s; self.s2 += other.s2; self.sample.extend(other.sample)

    def out(self) -> dict:
        if not self.n:
            return {"n": 0}
        mean = self.s / self.n; var = max(self.s2 / self.n - mean * mean, 0.0)
        smp = np.concatenate(self.sample) if self.sample else np.array([])
        q = {f"p{str(p).replace('0.', '')}": float(np.percentile(smp, 100 * p)) for p in QS} if len(smp) else {}
        return {"n": int(self.n), "mean": mean, "std": float(np.sqrt(var)), "min": float(smp.min()) if len(smp) else None, "max": float(smp.max()) if len(smp) else None, "quantiles": q, "n_sampled": int(len(smp))}


def band_of(p_hpa) -> np.ndarray:
    p = np.asarray(p_hpa, float)
    return np.select([p < 300, (p >= 300) & (p < 500), (p >= 500) & (p < 700), (p >= 700) & (p < 850), p >= 850], [0, 1, 2, 3, 4], default=-1)


def metar_tokens(z) -> dict:
    """L6 tokens of a METAR view: latest bin per (station, variable) among the context input records (sorted by station, variable)."""
    role = z["role"]; alias = z["alias_excluded"]; ctx = (role == 0) & (alias == 0)
    idx = np.flatnonzero(ctx)
    order = np.lexsort((z["bin"][idx], z["variable"][idx], z["station_idx"][idx]))
    idx = idx[order]
    key = z["station_idx"][idx].astype(np.int64) * 8 + z["variable"][idx]
    first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]
    idx = idx[first]
    t0 = (pd.Timestamp(str(z["valid_time"])) - pd.Timestamp("2018-01-01T00:00:00")).total_seconds()
    return {"idx": idx, "variable": z["variable"][idx], "value": z["value"][idx].astype(np.float64), "lat": z["lat"][idx].astype(np.float64), "lon": z["lon"][idx].astype(np.float64), "elev": z["elev"][idx].astype(np.float64),
            "age_h": (t0 - z["obs_s"][idx].astype(np.float64)) / 3600.0, "latency_min": (z["recv_s"][idx].astype(np.float64) - z["obs_s"][idx].astype(np.float64)) / 60.0}


def legacy_moments() -> dict:
    lg = read_json(LEGACY_NORMALIZATION)
    return {n: (float(m), float(s)) for n, m, s in zip(lg["channel_names"], lg["input_mean"], lg["input_std"])}


def _new(key, every):
    return {"value": Acc(every), "bg": Acc(every), "innov": Acc(every), "age": Acc(every), "latency": Acc(every), "extra": {}}


def cycle_contributions(valid, static: StaticFields | None, legacy: dict, mode: str = "logp", surface_clamp_hpa: float | None = 1050.0, bg: np.ndarray | None = None) -> dict:
    """Accumulators of one train cycle: {key: {value, bg, innov, age, latency, extra}}."""
    from .views import view_path
    from .metar_view import view_path as metar_path
    bg = read_background(valid) if bg is None else bg
    out = {}
    z = np.load(metar_path(valid), allow_pickle=True)
    m = metar_tokens(z)
    if len(m["idx"]):
        eq = state_equiv(bg, "metar", m["lat"], m["lon"], mode=mode)
        orog = static.orography_at(m["lat"], m["lon"])[0] if static else np.full(len(m["lat"]), np.nan)
        for var_id, var in METAR_VARS.items():
            sel = m["variable"] == var_id
            if not sel.any():
                continue
            a = out.setdefault(f"metar/{var}", _new(var, SUBSAMPLE["metar"])); v = m["value"][sel]
            a["value"].add(v); a["age"].add(m["age_h"][sel]); a["latency"].add(m["latency_min"][sel])
            e = eq[var]
            a["extra"]["background_supported"] = bool(e["supported"]); a["extra"]["interp"] = e["interp"]
            if e["supported"]:
                a["bg"].add(e["value"][sel]); a["innov"].add(v - e["value"][sel]); a["extra"]["bg_valid_fraction"] = float(e["valid"][sel].mean())
            if var == "T2M":
                h = out.setdefault("metar/T2M/height", _new("metar/T2M/height", SUBSAMPLE["metar"])); h["value"].add(m["elev"][sel] - orog[sel]); h["extra"]["definition"] = "station elevation − interpolated 1.5° ERA5 orography (m)"
            a["extra"]["legacy_state_moment"] = legacy[LEGACY_METAR_CHANNEL[var]]
    for source in ("aircraft", "drifter"):
        p = view_path(source, valid)
        if not p.exists():
            continue
        zz = np.load(p, allow_pickle=True)
        if "lat" not in zz:
            continue
        lat = zz["lat"].astype(np.float64); lon = zz["lon"].astype(np.float64); vo = zz["var_ok"]
        t0 = (pd.Timestamp(str(zz["valid_time"])) - pd.Timestamp("2018-01-01T00:00:00Z")).total_seconds()
        age_h = (t0 - zz["obs_s"].astype(np.float64)) / 3600.0
        lat_min = (zz["recv_s"].astype(np.float64) - zz["obs_s"].astype(np.float64)) / 60.0
        p_hpa = zz["p_hpa"].astype(np.float64) if source == "aircraft" else None
        varmap = ({"T": ("T_k", V_T), "U": ("u_ms", V_UV), "V": ("v_ms", V_UV)} if source == "aircraft" else {"T2M": ("T_k", V_T), "MSLP": ("pmsl_pa", V_PMSL)})
        eq = state_equiv(bg, source, lat, lon, p_hpa, mode=mode, surface_clamp_hpa=surface_clamp_hpa)
        bands = band_of(p_hpa) if source == "aircraft" else np.zeros(len(lat), int)
        for var, (col, bit) in varmap.items():
            sel = (vo & bit) > 0
            for b in (range(5) if source == "aircraft" else [None]):
                sb = sel if b is None else sel & (bands == b)
                if not sb.any():
                    continue
                key = f"{source}/{var}" + (f"/{BAND_NAMES[b]}" if b is not None else "")
                a = out.setdefault(key, _new(key, SUBSAMPLE[source])); v = zz[col][sb].astype(np.float64)
                a["value"].add(v); a["age"].add(age_h[sb]); a["latency"].add(lat_min[sb])
                e = eq[var]
                a["extra"]["background_supported"] = bool(e["supported"]); a["extra"]["interp"] = e["interp"]
                if e["supported"]:
                    okm = sb & e["valid"]
                    a["bg"].add(e["value"][okm]); a["innov"].add(zz[col][okm].astype(np.float64) - e["value"][okm])
                    a["extra"]["bg_valid_fraction"] = float(e["valid"][sb].mean())
                    if "clamped" in e:
                        a["extra"]["surface_clamped_fraction"] = float(e["clamped"][sb].mean())
                if source == "aircar" or source == "aircraft":
                    a["extra"]["p_hpa_median"] = float(np.median(p_hpa[sb]))
                    lvl = int(PRESS_LEVELS[np.argmin(np.abs(PRESS_LEVELS - a["extra"]["p_hpa_median"]))])
                    a["extra"]["legacy_state_moment"] = legacy[f"{LEGACY_ACARS_VAR[var]}@{lvl}hPa"]
                else:
                    a["extra"]["legacy_state_moment"] = legacy[LEGACY_METAR_CHANNEL[var]]
    return out


def merge_accs(total: dict, part: dict):
    for key, a in part.items():
        t = total.setdefault(key, _new(key, 1))
        for k in ("value", "bg", "innov", "age", "latency"):
            t[k].merge(a[k])
        t["extra"].update(a["extra"])


def _worker(args):
    valid, static_path = args
    static = StaticFields(static_path)
    bg = read_background(valid)
    part = cycle_contributions(valid, static, legacy_moments(), bg=bg)
    b64 = bg.astype(np.float64)
    return valid, part, b64.sum((1, 2)), (b64 ** 2).sum((1, 2)), bg.shape[1] * bg.shape[2]


def run(workers: int = 24, limit: int | None = None) -> dict:
    import multiprocessing as mp
    from .common import storage_guard; storage_guard()
    from ..data.full_state_data import CHANNELS
    av = pd.read_csv(AUDIT / "availability.csv")
    train = av.loc[(av.split == "train") & av.pair_ok.astype(bool)].sort_values("valid")
    cycles = train["valid"].tolist()[:limit]
    static_path = ROOT / "outputs/dataset_v1/static/static_1p5.npz"
    inputs = {"metar_view_signature": read_json(ROOT / "outputs/dataset_v1/cycles/metar/manifest.json")["signature"], "static_sha256": read_json(ROOT / "outputs/dataset_v1/static/manifest.json")["output_sha256"],
              "legacy_normalization_sha256": sha256_file(LEGACY_NORMALIZATION), "train_cycles": len(cycles),
              "cycle_view_signatures": {s: read_json(ROOT / f"outputs/dataset_v1/cycles/{s}/manifest.json")["signature"] for s in ("aircraft", "drifter")}}
    sig = signature(inputs); t0 = time.time()
    print(f"stats: {len(cycles)} train cycles, signature {sig[:12]}", flush=True)
    total = {}; state_n = 0; state_s = np.zeros(82); state_s2 = np.zeros(82)
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (valid, part, s, s2, npts) in enumerate(pool.imap_unordered(_worker, [(c, static_path) for c in cycles], chunksize=2)):
            merge_accs(total, part); state_s += s; state_s2 += s2; state_n += npts
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(cycles)} cycles {time.time() - t0:.0f}s", flush=True)
    mean = state_s / state_n; var = np.maximum(state_s2 / state_n - mean ** 2, 0); std = np.sqrt(var)
    lg = read_json(LEGACY_NORMALIZATION); lmean = np.array(lg["input_mean"]); lstd = np.array(lg["input_std"])
    state = {"schema": "dataset_v1.state_stats/1", "train_cycles": len(cycles), "grid_points_per_channel": int(state_n), "channel_names": list(CHANNELS), "input_mean": mean.tolist(), "input_std": std.tolist(),
             "computed_over": "AIFS +6h backgrounds, train 2018–2020, all 1.5-deg grid points (cos-lat unweighted), float64 streaming",
             "legacy": {"path": str(LEGACY_NORMALIZATION.relative_to(ROOT)), "sha256": sha256_file(LEGACY_NORMALIZATION), "max_abs_mean_diff": float(np.abs(mean - lmean).max()), "max_rel_std_diff": float(np.max(np.abs(std - lstd) / lstd))}}
    obs = {"schema": "dataset_v1.obs_stats/1", "keys": {}}
    for key in sorted(total):
        a = total[key]
        obs["keys"][key] = {k: (a[k].out() if isinstance(a[k], Acc) else a[k]) for k in a}
    out_dir = STATS / sig; out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "state_stats.json", {**state, "generated": timestamp(), "git_head": git_head(), "signature": sig})
    atomic_json(out_dir / "obs_stats.json", {**obs, "generated": timestamp(), "git_head": git_head(), "signature": sig, "params": params(), "inputs": inputs})
    atomic_json(out_dir / "loss_weights.json", {"schema": "dataset_v1.loss_weights/1", "legacy_da09": {"path": str(LOSS_STATS.relative_to(ROOT)), "sha256": sha256_file(LOSS_STATS), "exists": LOSS_STATS.exists()},
                                               "rule": "physical RMSE of a channel = normalised RMSE × state std of that channel; wind-vector RMSE = sqrt(mean(u², v²)) after pooling the SSE of u and v, never the mean of two RMSEs",
                                               "generated": timestamp(), "git_head": git_head(), "signature": sig})
    atomic_json(STATS / "current.json", {"signature": sig, "dir": str(out_dir.relative_to(ROOT)), "generated": timestamp(), "git_head": git_head()})
    print(json.dumps({"signature": sig, "state_legacy_max_rel_std_diff": state["legacy"]["max_rel_std_diff"], "n_keys": len(obs["keys"]), "elapsed_s": round(time.time() - t0, 1)}))
    return {"signature": sig, "dir": out_dir, "state": state, "obs": obs}


if __name__ == "__main__":
    import sys
    run(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 24)
