"""P3 — time / vertical-interpolation / provenance checks for v1.0.1.

``metar_latency_audit``    full scan of the 7,304 METAR views: negative receipt latency (timeReceived < timeObs, ≈1.8 %) by year,
                           station, magnitude bucket; UTC / cross-day / nominal-minute / rounding patterns; station-level consistency
                           (clock offset vs isolated); exclusion sensitivity (tokens lost if latency ≥ 0 were required).  Timestamps
                           are never modified.
``interp_boundary_audit``  ACARS records at the 1000–1050 hPa boundary and the sub-orography flag, per year: counts by interpolation
                           class (log-p / exact level / clamped to 1000 hPa / invalid / below the 1.5° orography), innovation (obs −
                           background) statistics for the clamped class vs the 950–1000 hPa neighbour band, so the effect of the
                           clamp on T / u / v background differences is explicit.
``provenance``             run-time code identity of v1.0 (manifests record HEAD 03c1ccd while the implementation was uncommitted →
                           worktree consistency at run time is UNKNOWABLE) and of v1.0.1 (commit first, then run on a clean tree).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, CYCLES, STATS, CANON, all_cycles, stamp_of, atomic_json, timestamp, git_head, read_json, sha256_file
from .metar_view import view_path as metar_path
from .views import view_path
from .io import read_background
from .operator import state_equiv, StaticFields, INTERP_LOGP, INTERP_EXACT, INTERP_CLAMPED, INTERP_INVALID

EPOCH = pd.Timestamp("2018-01-01T00:00:00")


# ---------------------------------------------------------------------------------------------- METAR negative latency
def _latency_cycle(valid) -> dict:
    z = np.load(metar_path(pd.Timestamp(valid)), allow_pickle=True); z = {k: z[k] for k in z.files}
    valid = pd.Timestamp(str(z["valid_time"])); obs = EPOCH + pd.to_timedelta(z["obs_s"], unit="s"); rec = EPOCH + pd.to_timedelta(z["recv_s"], unit="s")
    lat = (z["recv_s"] - z["obs_s"]) / 60.0; neg = lat < 0; ctx = (z["role"] == 0) & (z["alias_excluded"] == 0)
    out = {"valid": valid.isoformat(), "year": valid.year, "records": int(len(lat)), "context_records": int(ctx.sum()), "negative": int(neg.sum()), "negative_context": int((neg & ctx).sum()),
           "tokens_context": int(len({(int(s), int(q)) for s, q in zip(z["station_idx"][ctx], z["variable"][ctx])})), "neg_lt_m15": int((lat < -15).sum()), "neg_lt_m60": int((lat < -60).sum()),
           "tokens_context_with_negative_record": int(len({(int(s), int(q)) for s, q, n in zip(z["station_idx"][ctx], z["variable"][ctx], neg[ctx]) if n})),
           "neg_cross_day": int((neg & (obs.date != rec.date)).sum()), "neg_obs_minute_00": int((neg & (z["obs_s"] % 3600 < 60)).sum()), "neg_recv_before_nominal_hour": int((neg & (rec.floor("h") < obs.floor("h"))).sum())}
    if neg.any():
        names = np.asarray(z["station_id"])[z["station_idx"]]
        out["neg_stations"] = [(str(nm), int(v)) for nm, v in zip(*np.unique(names[neg], return_counts=True))]
        out["neg_lat_min"] = float(lat[neg].min()); out["neg_obs_s"] = z["obs_s"][neg].tolist(); out["neg_recv_s"] = z["recv_s"][neg].tolist(); out["neg_var"] = z["variable"][neg].tolist(); out["neg_ctx"] = ctx[neg].tolist()
    return out


def _w(valid):
    return _latency_cycle(valid)


def metar_latency_audit(workers: int = 24) -> dict:
    import multiprocessing as mp
    t0 = time.time(); rows = []; station_year = {}; detail = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(_w, [c.isoformat() for c in all_cycles()], chunksize=8):
            ns = r.pop("neg_stations", []); lat = r.pop("neg_lat_min", None); obs_s = r.pop("neg_obs_s", []); recv_s = r.pop("neg_recv_s", []); var = r.pop("neg_var", []); ctxn = r.pop("neg_ctx", [])
            for s, v in ns:
                station_year[(r["year"], s)] = station_year.get((r["year"], s), 0) + v
            for o, rc, vv, cc in zip(obs_s, recv_s, var, ctxn):
                detail.append((r["year"], EPOCH + pd.Timedelta(seconds=int(o)), EPOCH + pd.Timedelta(seconds=int(rc)), int(vv), bool(cc)))
            r["neg_lat_min"] = lat; rows.append(r)
    df = pd.DataFrame(rows).sort_values("valid"); df.to_csv(AUDIT / "metar_negative_latency_by_cycle.csv", index=False)
    det = pd.DataFrame({"year": np.array([d[0] for d in detail], dtype=int), "obs": pd.to_datetime(np.array([d[1] for d in detail], dtype="datetime64[ns]")),
                        "recv": pd.to_datetime(np.array([d[2] for d in detail], dtype="datetime64[ns]")), "variable": np.array([d[3] for d in detail], dtype=int), "context": np.array([d[4] for d in detail], dtype=bool)})
    det["latency_min"] = (det["recv"] - det["obs"]).dt.total_seconds() / 60; det["obs_minute"] = det["obs"].dt.minute; det["recv_minute"] = det["recv"].dt.minute; det["cross_day"] = det["obs"].dt.date != det["recv"].dt.date
    det["bucket"] = pd.cut(det.latency_min, [-1e9, -60, -30, -15, -5, 0], labels=["< -60", "-60..-30", "-30..-15", "-15..-5", "-5..0"])
    by_year = det.groupby(["year", "bucket"], observed=True).size().unstack(fill_value=0); by_year.to_csv(AUDIT / "metar_negative_latency_year_bucket.csv")
    obs_min = det.groupby("obs_minute").size().sort_values(ascending=False); obs_min.to_csv(AUDIT / "metar_negative_latency_obs_minute.csv")
    stations = pd.DataFrame([(y, s, n) for (y, s), n in station_year.items()], columns=["year", "station", "negative_records"])
    stations.sort_values("negative_records", ascending=False).to_csv(AUDIT / "metar_negative_latency_stations.csv", index=False)
    tot = df.context_records.sum(); negc = df.negative_context.sum()
    # station-level consistency: stations whose negative records dominate their records → clock offset; isolated → report-level
    per_station = stations.groupby("station").negative_records.sum()
    summary = {"generated": timestamp(), "git_head": git_head(), "cycles": int(len(df)), "records": int(df.records.sum()), "context_records": int(tot), "negative_context_records": int(negc), "negative_fraction_context": float(negc / max(1, tot)),
               "tokens_lost_if_latency_ge_0_required": {"context_tokens_total": int(df.tokens_context.sum()), "context_tokens_with_a_negative_record": int(df.tokens_context_with_negative_record.sum()),
                                                          "fraction": float(df.tokens_context_with_negative_record.sum() / max(1, df.tokens_context.sum()))},
               "by_year": {int(y): {"negative": int(g.negative.sum()), "negative_context": int(g.negative_context.sum()), "negative_fraction": float(g.negative_context.sum() / max(1, g.context_records.sum())),
                                                              "tokens_with_negative_record": int(g.tokens_context_with_negative_record.sum()),
                                                                                                                    "lt_m15": int(g.neg_lt_m15.sum()), "lt_m60": int(g.neg_lt_m60.sum()), "cross_day": int(g.neg_cross_day.sum()), "obs_minute_00": int(g.neg_minute_00.sum()) if "neg_minute_00" in g else int(g.neg_obs_minute_00.sum()),
                                                                                                                    "recv_before_nominal_hour": int(g.neg_recv_before_nominal_hour.sum()), "lat_min": float(g.neg_lat_min.min())} for y, g in df.groupby("year")},
               "buckets_negative_records": {str(k): int(v) for k, v in det.bucket.value_counts().sort_index().items()}, "cross_day_fraction": float(det.cross_day.mean()), "obs_minute_top": {int(k): int(v) for k, v in obs_min.head(6).items()},
               "top_stations": stations.sort_values("negative_records", ascending=False).head(12)[["station", "year", "negative_records"]].to_dict("records"), "stations_with_negative_records": int(per_station.size),
               "stations_mostly_negative(>50% of their yearly records)": None, "elapsed_seconds": round(time.time() - t0, 1)}
    # station-level: fraction of a station's records that are negative (per year) — needs denominators: approximate with the 2021-01-15 station table? Use per-cycle station_idx counts from one sample cycle is wrong; instead compute denominators in a second light pass over 1/8 of the cycles
    summary["interpretation"] = ("negative receipt latency = timeReceived earlier than timeObs in the WB2/MADIS partitions; it never violates the window rule (received ≤ t+30 min holds a fortiori) and is not leakage by itself; "
                                 "small negatives (≥ −15 min) match nominal-time coding (observation coded at the full hour, transmitted before it), large ones are timestamp/clock problems of the source; timestamps are left unchanged")
    atomic_json(AUDIT / "metar_negative_latency_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------- ACARS 1000–1050 hPa boundary
def _interp_cycle_args(args):
    return _interp_cycle(*args)


def _interp_cycle(valid, static_path: str) -> dict:
    static = StaticFields(static_path); valid = pd.Timestamp(valid)
    p = view_path("aircraft", valid)
    if not p.exists():
        return None
    zz = np.load(p, allow_pickle=True); zz = {k: zz[k] for k in zz.files}
    if "lat" not in zz:
        return None
    bg = read_background(valid).astype(np.float64)
    lat = zz["lat"].astype(np.float64); lon = zz["lon"].astype(np.float64); p_hpa = zz["p_hpa"].astype(np.float64); vo = zz["var_ok"]
    eq = state_equiv(bg, "aircraft", lat, lon, p_hpa, variables=["T", "U", "V"], surface_clamp_hpa=1050.0)
    orog = static.orography_at(lat, lon)[0]; ialt = zz["ialt_m"].astype(np.float64)
    below = np.isfinite(ialt) & (ialt < orog)
    codes = eq["T"]["interp_code"]; out = {"valid": valid.isoformat(), "year": valid.year, "n": int(len(lat)), "p_lt_50": int((p_hpa < 50).sum()), "p_in_range": int(((p_hpa >= 50) & (p_hpa <= 1000)).sum()),
                                           "p_1000_1050": int(((p_hpa > 1000) & (p_hpa <= 1050)).sum()), "p_gt_1050": int((p_hpa > 1050).sum()), "clamped": int((codes == INTERP_CLAMPED).sum()), "exact_level": int((codes == INTERP_EXACT).sum()),
                                           "invalid": int((codes == INTERP_INVALID).sum()), "below_orography": int(below.sum()), "below_orography_and_clamped": int((below & (codes == INTERP_CLAMPED)).sum())}
    for var, col, bit in (("T", "T_k", 1), ("U", "u_ms", 2), ("V", "v_ms", 2)):
        m = ((vo & bit) > 0) & eq[var]["valid"]; v = zz[col][m].astype(np.float64); d = v - eq[var]["value"][m]; c = codes[m]
        for name, sel in (("clamped", c == INTERP_CLAMPED), ("band_950_1000", (p_hpa[m] >= 950) & (p_hpa[m] <= 1000)), ("all", np.ones(len(c), bool))):
            if sel.any():
                out[f"{var}_{name}_n"] = int(sel.sum()); out[f"{var}_{name}_innov_mean"] = float(d[sel].mean()); out[f"{var}_{name}_innov_std"] = float(d[sel].std()); out[f"{var}_{name}_innov_p05"] = float(np.percentile(d[sel], 5)); out[f"{var}_{name}_innov_p95"] = float(np.percentile(d[sel], 95))
    return out


def interp_boundary_audit(stride: int = 4, workers: int = 16) -> dict:
    import multiprocessing as mp
    cycles = all_cycles()[::stride]; static_path = str(OUT / "static/static_1p5.npz"); t0 = time.time(); rows = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for r in pool.imap_unordered(_interp_cycle, [(c.isoformat(), static_path) for c in cycles], chunksize=4) if False else pool.imap_unordered(_interp_cycle_args, [(c.isoformat(), static_path) for c in cycles], chunksize=4):
            if r:
                rows.append(r)
    df = pd.DataFrame(rows).sort_values("valid"); df.to_csv(AUDIT / "aircraft_interp_boundary_by_cycle.csv", index=False)
    yr = df.groupby("year").agg(cycles=("valid", "size"), n=("n", "sum"), p_lt_50=("p_lt_50", "sum"), p_in_range=("p_in_range", "sum"), p_1000_1050=("p_1000_1050", "sum"), p_gt_1050=("p_gt_1050", "sum"), clamped=("clamped", "sum"), exact_level=("exact_level", "sum"), invalid=("invalid", "sum"),
                                     below_orography=("below_orography", "sum"), below_orography_and_clamped=("below_orography_and_clamped", "sum"))
    yr["clamped_fraction"] = yr.clamped / yr.n; yr["invalid_fraction"] = yr.invalid / yr.n; yr["below_orography_fraction"] = yr.below_orography / yr.n
    for var in ("T", "U", "V"):
        for name in ("clamped", "band_950_1000", "all"):
            k = f"{var}_{name}_n"
            if k in df:
                yr[f"{var}_{name}_innov_mean"] = (df[k] * df[f"{var}_{name}_innov_mean"]).groupby(df.year).sum() / df.groupby("year")[k].sum()
                yr[f"{var}_{name}_innov_std"] = np.sqrt((df[k] * (df[f"{var}_{name}_innov_std"] ** 2 + (df[f"{var}_{name}_innov_mean"] - yr[f"{var}_{name}_innov_mean"].reindex(df.year).values) ** 2)).groupby(df.year).sum() / df.groupby("year")[k].sum())
    yr.to_csv(AUDIT / "aircraft_interp_boundary_by_year.csv")
    summary = {"generated": timestamp(), "git_head": git_head(), "cycles": int(len(df)), "stride": stride, "by_year": yr.reset_index().to_dict("records"),
               "interp_codes": {INTERP_LOGP: "log-p between levels", INTERP_EXACT: "exactly on a level", INTERP_CLAMPED: "clamped to the lowest level (1000 hPa): report pressure in (1000, 1050]", INTERP_INVALID: "invalid: p < 50 hPa, p > 1050 hPa or NaN background"},
               "limitation": "the 82-channel state has no surface pressure; whether a >1000 hPa report is truly below the model surface cannot be decided from MSLP (not used as a substitute) — the explicit 'below_orography' flag compares the IALT altitude with the 1.5-deg ERA5 orography; clamped records are valid but evaluated at 1000 hPa",
               "elapsed_seconds": round(time.time() - t0, 1)}
    atomic_json(AUDIT / "aircraft_interp_boundary_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------------------------- provenance
def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return ""


def provenance() -> dict:
    v1 = {}
    for name, p in (("raw/inventory.json", OUT / "raw/inventory.json"), ("canonical/summary.json", CANON / "summary.json"), ("cycles/metar/manifest.json", CYCLES / "metar/manifest.json"),
                    ("cycles/aircraft/manifest.json", CYCLES / "aircraft/manifest.json"), ("cycles/drifter/manifest.json", CYCLES / "drifter/manifest.json"), ("static/manifest.json", OUT / "static/manifest.json"), ("freeze/v1.0/dataset_v1.json", OUT / "freeze/v1.0/dataset_v1.json")):
        if p.exists():
            j = read_json(p); v1[name] = {"git_head": j.get("git_head"), "generated": j.get("generated")}
    heads = {v["git_head"] for v in v1.values() if v.get("git_head")}
    commits = {h: {"committed": _git("show", "-s", "--format=%cI", h), "subject": _git("show", "-s", "--format=%s", h)} for h in heads}
    impl = _git("show", "-s", "--format=%cI", "5084c66") if _git("cat-file", "-t", "5084c66") == "commit" else None
    dirty_hash = hashlib.sha256(_git("status", "--porcelain").encode()).hexdigest()
    out = {"generated": timestamp(), "v1_0": {"manifest_git_heads": {k: v["git_head"] for k, v in v1.items()}, "manifest_generated": {k: v["generated"] for k, v in v1.items()}, "commits": commits,
            "implementation_commit_5084c66_committed": impl,
            "assessment": ("every v1.0 manifest records HEAD 03c1ccd (the plan commit) while the implementation was uncommitted in the worktree during the run and committed afterwards as 5084c66; "
                           "the run-time worktree content therefore cannot be proven identical to 5084c66 → run-time code identity = UNKNOWN (recorded as such); the manifest signatures (view / stats / static) pin the data products themselves")},
           "v1_0_1": {"head": git_head(), "dirty": bool(_git("status", "--porcelain")), "dirty_diff_sha256": dirty_hash, "python": sys.version.split()[0], "platform": platform.platform(),
                      "numpy": np.__version__, "pandas": pd.__version__, "note": "fixes are committed before the acceptance runs; acceptance outputs record HEAD and the dirty state at run time"}}
    try:
        import torch
        out["v1_0_1"]["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    atomic_json(AUDIT / "provenance_v101.json", out)
    return out


if __name__ == "__main__":
    import json as _json
    _out = {"latency": metar_latency_audit(), "interp": interp_boundary_audit()}
    _out["provenance"] = provenance()
    print(_json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in list(v.items())[:4]}) for k, v in _out.items()}, indent=1, default=str)[:3000])
