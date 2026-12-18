"""P0.4 / P4.3 — fixed sample list, content hashes and the load-performance harness used for the storage-layout comparison.

Fixed samples (seed 20261218): one cycle per year × month × UTC phase (240) plus the designated special cycles — cross-year,
leap day, METAR source-gap cycles, ACARS partial / archive-missing cycles, buoy drop before / after, sparse / dense — 252 cycles in
a fixed (chronological) order.

Harness (``measure_layout``): per-component single-process timings (background npz, ERA5 NetCDF, the three views incl. npz
decompression, CPU feature derivation, tensor conversion, collate) and DataLoader throughput for 1 and 4 workers × repeats, each
as "cold" (``posix_fadvise(DONTNEED)`` on every file of the samples before the pass — approximate cold read: only our own files'
clean pages are dropped, the shared page cache is never emptied) and "hot". P50 / P95, samples/s, bytes read, RSS.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, OUT, AUDIT, CYCLES, all_cycles, stamp_of, atomic_json, timestamp, git_head, read_json
from .metar_view import view_path as metar_path
from .views import view_path
from .availability import background_index, ERA5_DIR
from . import storage

SEED = 20261218
SPECIAL = ["2018-01-01T00", "2020-02-29T12", "2018-02-21T00", "2018-08-21T12", "2018-11-15T06", "2021-07-25T00", "2020-05-15T06", "2022-04-01T06", "2022-03-22T00",
           "2020-10-15T00", "2020-11-15T00", "2020-01-25T12", "2020-01-05T00", "2021-01-15T00", "2019-06-15T18", "2022-12-31T18"]


def fixed_samples(seed: int = SEED) -> list[pd.Timestamp]:
    rng = np.random.default_rng(seed); out = {}
    av = pd.read_csv(AUDIT / "availability.csv")
    for (y, m, h), g in av.loc[av.split != "sealed"].groupby(["year", "month", "hour"]):
        g = g.sort_values("valid"); out[(int(y), int(m), int(h))] = pd.Timestamp(g.iloc[rng.integers(len(g))].valid)
    cyc = sorted(out.values()) + [pd.Timestamp(s) for s in SPECIAL]
    return sorted(set(cyc))


def _fadvise_dontneed(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def sample_files(valid: pd.Timestamp) -> list[Path]:
    files = []
    b = background_index().get(valid)
    if b:
        files.append(Path(b["path"]))
    files.append(ERA5_DIR / f"era5_240_{valid.year}_{valid.hour}h.nc")
    for p in (metar_path(valid), view_path("aircraft", valid), view_path("drifter", valid)):
        if p.exists():
            files.append(p)
    return files


def drop_pages(cycles) -> int:
    n = 0
    for c in cycles:
        for p in sample_files(pd.Timestamp(c)):
            _fadvise_dontneed(p); n += 1
    return n


def sample_hash(d: dict) -> dict:
    """Content hash of a dataset sample: background / target / static tensors and every observation tensor (NaN-aware canonical form)."""
    import torch
    m = hashlib.sha256(); parts = {}

    def upd(name, t):
        a = t.numpy() if torch.is_tensor(t) else np.asarray(t)
        a = np.ascontiguousarray(a)
        if a.dtype.kind == "f":
            b = a.copy(); b[np.isnan(b)] = 0.0; m.update(np.isnan(a).tobytes()); m.update(b.tobytes())
        else:
            m.update(a.tobytes())
        parts[name] = [int(a.shape[0]) if a.ndim else 0]
    for k in ("background", "target", "background_normalized", "static"):
        if k in d:
            v = d[k]
            if isinstance(v, (tuple, list)):
                for i, x in enumerate(v):
                    upd(f"{k}[{i}]", x)
            else:
                upd(k, v)
    for s in sorted(d["observations"]):
        r = d["observations"][s]
        for k in sorted(r):
            v = r[k]
            if torch.is_tensor(v):
                upd(f"{s}.{k}", v)
            elif isinstance(v, dict):
                for kk in sorted(v):
                    if torch.is_tensor(v[kk]):
                        upd(f"{s}.{k}.{kk}", v[kk])
    if "evaluation" in d and d["evaluation"].get("metar_heldout"):
        r = d["evaluation"]["metar_heldout"]
        for k in sorted(r):
            if torch.is_tensor(r[k]):
                upd(f"heldout.{k}", r[k])
    return {"sha256": m.hexdigest(), "n": {s: int(d["observations"][s]["n"]) for s in d["observations"]}, "status": {s: d["observations"][s].get("status", "ok") for s in d["observations"]}}


def baseline_hashes(cycles=None, sources=("metar", "aircraft", "drifter")) -> dict:
    from .dataset import OffgridDataset
    cycles = cycles or fixed_samples()
    av = pd.read_csv(AUDIT / "availability.csv"); rows = []
    by_split = {}
    for c in cycles:
        r = av.loc[av.valid == c.isoformat()].iloc[0]; by_split.setdefault(r.split, []).append(c)
    out = []
    for split, cs in by_split.items():
        ds = OffgridDataset(split=split, sources=sources)
        idx = {v: i for i, v in enumerate(ds.valid_times)}
        for c in cs:
            d = ds[idx[c]]; h = sample_hash(d)
            out.append({"valid": c.isoformat(), "sample_id": d["sample_id"], "split": split, **h})
    res = {"generated": timestamp(), "git_head": git_head(), "seed": SEED, "n": len(out), "samples": out,
           "aggregate_sha256": hashlib.sha256("\n".join(f"{o['sample_id']}:{o['sha256']}" for o in out).encode()).hexdigest()}
    atomic_json(AUDIT / "fixed_sample_hashes.json", res)
    return res


# ---------------------------------------------------------------------------------------------- timing
def _t(fn):
    t0 = time.perf_counter(); r = fn(); return time.perf_counter() - t0, r


def component_timing(cycles, cold: bool, include_heldout: bool = False) -> pd.DataFrame:
    """Single-process per-component timings for the fixed cycles (seconds)."""
    from .io import read_background, read_target
    from .features import metar_records, derive_metar_tokens, derive_source_records
    from .stats import legacy_moments
    from .operator import StaticFields
    from .dataset import _to_torch, collate_offgrid
    legacy = legacy_moments(); static = StaticFields(OUT / "static/static_1p5.npz")
    rows = []
    for c in cycles:
        c = pd.Timestamp(c)
        if cold:
            drop_pages([c])
        t_bg, bg = _t(lambda: read_background(c))
        t_tg, tg = _t(lambda: read_target(c))
        t_mv, z = _t(lambda: np.load(metar_path(c), allow_pickle=True)); z = {k: z[k] for k in z.files}
        t_av, za = _t(lambda: np.load(view_path("aircraft", c), allow_pickle=True)); za = {k: za[k] for k in za.files} if "lat" in za.files else za
        t_dv, zd = _t(lambda: np.load(view_path("drifter", c), allow_pickle=True)); zd = {k: zd[k] for k in zd.files}
        t_fm, (toks, held) = _t(lambda: metar_records(c, static, legacy, None, "legacy_state", 6))
        t_dm, toks = _t(lambda: derive_metar_tokens(toks, bg, static, legacy, None, "legacy_state"))
        t_da, ra = _t(lambda: derive_source_records("aircraft", c, bg, static, legacy, None, "legacy_state"))
        t_dd, rd = _t(lambda: derive_source_records("drifter", c, bg, static, legacy, None, "legacy_state"))
        t_torch, s = _t(lambda: {"observations": _to_torch({"metar": toks, "aircraft": ra, "drifter": rd}), "background": _to_torch(bg), "target": _to_torch(tg)})
        t_col, _ = _t(lambda: collate_offgrid([{**s, "sample_id": "x", "valid_time": "y", "metadata": {}}]))
        rows.append({"valid": c.isoformat(), "cold": cold, "background_s": t_bg, "era5_s": t_tg, "metar_view_load_s": t_mv, "aircraft_view_load_s": t_av, "drifter_view_load_s": t_dv,
                     "metar_records_s": t_fm, "metar_derive_s": t_dm, "aircraft_derive_s": t_da, "drifter_derive_s": t_dd, "to_torch_s": t_torch, "collate_s": t_col,
                     "n_aircraft": ra.get("n", 0), "n_drifter": rd.get("n", 0), "n_metar": toks.get("n", 0)})
    df = pd.DataFrame(rows)
    df["io_s"] = df[["background_s", "era5_s", "metar_view_load_s", "aircraft_view_load_s", "drifter_view_load_s"]].sum(1)
    df["cpu_s"] = df[["metar_records_s", "metar_derive_s", "aircraft_derive_s", "drifter_derive_s", "to_torch_s", "collate_s"]].sum(1)
    df["total_s"] = df["io_s"] + df["cpu_s"]
    return df


def _collate_single(x):
    return x[0] if len(x) == 1 else x          # module-level: picklable for spawn workers


def dataloader_throughput(cycles, workers: int, repeats: int, cold: bool, batch: int = 1) -> dict:
    """DataLoader over the fixed cycles in fixed order; per repeat: fresh processes, optional page drop, samples/s and P50/P95 inter-batch time."""
    import torch
    from torch.utils.data import DataLoader
    from .dataset import OffgridDataset
    av = pd.read_csv(AUDIT / "availability.csv"); res = []
    by_split = {}
    for c in cycles:
        r = av.loc[av.valid == pd.Timestamp(c).isoformat()].iloc[0]; by_split.setdefault(r.split, []).append(pd.Timestamp(c))
    for rep in range(repeats):
        t_all = 0.0; n_all = 0; gaps = []; rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        for split, cs in by_split.items():
            ds = OffgridDataset(split=split, sources=("metar", "aircraft", "drifter"), include_heldout=False)
            idx = [ds.valid_times.index(c) for c in cs if c in ds.valid_times]
            order = [idx[i] for i in np.argsort([cs.index(ds.valid_times[i]) for i in idx])]
            if cold:
                drop_pages([ds.valid_times[i] for i in order])
            dl = DataLoader(ds, batch_size=batch, sampler=order, num_workers=workers, collate_fn=_collate_single, persistent_workers=False,
                            multiprocessing_context="spawn" if workers else None)
            it = iter(dl); last = time.perf_counter(); t_start = last
            for s in it:
                now = time.perf_counter(); gaps.append(now - last); last = now; n_all += len(s) if isinstance(s, list) else 1
            t_all += time.perf_counter() - t_start
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        res.append({"repeat": rep, "workers": workers, "cold": cold, "batch": batch, "samples": n_all, "elapsed_s": t_all, "samples_per_s": n_all / t_all, "p50_s": float(np.percentile(gaps, 50)),
                    "p95_s": float(np.percentile(gaps, 95)), "max_rss_MiB": round(rss1, 1), "rss_delta_MiB": round(rss1 - rss0, 1)})
    return res


def io_bytes_per_sample(cycles) -> dict:
    b = {"background": 0, "era5_file": 0, "metar_view": 0, "aircraft_view": 0, "drifter_view": 0}
    for c in cycles:
        c = pd.Timestamp(c)
        for p in sample_files(c):
            if p.name.startswith("background_") or p.name.startswith("state_"):
                b["background"] += p.stat().st_size
            elif p.name.endswith(".nc"):
                b["era5_file"] += p.stat().st_size      # file size, not bytes actually read (one time step ≈ 8.4 MiB of 3.4 GiB)
            elif "/metar/" in str(p):
                b["metar_view"] += p.stat().st_size
            elif "/aircraft/" in str(p):
                b["aircraft_view"] += p.stat().st_size
            elif "/drifter/" in str(p):
                b["drifter_view"] += p.stat().st_size
    n = len(cycles)
    return {"per_sample_MiB": {k: round(v / n / 2 ** 20, 3) for k, v in b.items()}, "n_cycles": n}


def measure_layout(name: str, cycles, repeats: int = 3, workers=(1, 4), out_dir: Path | None = None) -> dict:
    """Full measurement of one storage layout: component timings (cold / hot) + DataLoader (cold / hot, 1 and 4 workers)."""
    out_dir = out_dir or AUDIT / "storage_perf"; out_dir.mkdir(parents=True, exist_ok=True)
    res = {"layout": name, "generated": timestamp(), "git_head": git_head(), "n_cycles": len(cycles), "env": {k: v for k, v in os.environ.items() if k.startswith("OFFGRID_DA_")},
           "device": {name: dev.get("source") for name, dev in (("root", storage.device_of(OUT)), ("metar_views", storage.device_of(metar_path(cycles[0]).parent.parent)), ("aircraft_views", storage.device_of(view_path("aircraft", cycles[0]).parent.parent)), ("drifter_views", storage.device_of(view_path("drifter", cycles[0]).parent.parent)))}}
    comp = pd.concat([component_timing(cycles, cold=True), component_timing(cycles, cold=False)]); comp.to_csv(out_dir / f"{name}_components.csv", index=False)
    res["components"] = {cold: {k: {"p50": float(g[k].median()), "p95": float(g[k].quantile(.95)), "mean": float(g[k].mean())} for k in ("background_s", "era5_s", "metar_view_load_s", "aircraft_view_load_s", "drifter_view_load_s", "io_s", "cpu_s", "total_s")}
                         for cold, g in comp.groupby("cold")}
    dl = []
    for w in workers:
        for cold in (True, False):
            dl.extend(dataloader_throughput(cycles, w, repeats, cold))
    ddf = pd.DataFrame(dl); ddf.to_csv(out_dir / f"{name}_dataloader.csv", index=False)
    res["dataloader"] = {f"workers_{w}_{c}": {"samples_per_s_median": float(g.samples_per_s.median()), "p50_s_median": float(g.p50_s.median()), "p95_s_median": float(g.p95_s.median()), "max_rss_MiB": float(g.max_rss_MiB.max())}
                         for (w, c), g in ddf.groupby(["workers", "cold"])}
    res["io_per_sample"] = io_bytes_per_sample(cycles)
    atomic_json(out_dir / f"{name}.json", res)
    return res


# ---------------------------------------------------------------------------------------------- retention decision (plan §P4.4)
def compare_layouts(baseline: str = "A_original_nvme", all_hdd: str = "B_all_hdd", candidates: dict | None = None, out_dir: Path | None = None) -> dict:
    """Apply the pre-registered retention rule.  ``candidates`` = {item: layout_name} where the layout is all-HDD plus that single item on NVMe.
    Rule: keep an item on NVMe only if (1) its cold read time ranks among the top I/O components in the all-HDD layout, (2) in the
    repeated 4-worker runs ≥ 2/3 of the repeats improve in the same direction (throughput ↑ or end-to-end P95 ↓), and (3) the median
    4-worker throughput improves by ≥ 10 % or the end-to-end P95 drops by ≥ 15 % versus all-HDD.  Ties → smaller footprint.
    No candidate measured / unstable → nothing is kept on NVMe."""
    out_dir = out_dir or AUDIT / "storage_perf"
    base = read_json(out_dir / f"{baseline}.json"); hdd = read_json(out_dir / f"{all_hdd}.json")
    hdf = pd.read_csv(out_dir / f"{all_hdd}_dataloader.csv")
    rows = []; kept = []
    comp_cols = ("background_s", "era5_s", "metar_view_load_s", "aircraft_view_load_s", "drifter_view_load_s")
    def _comp(L, cold):
        c = L["components"]; return c.get("True") or c.get("true") if cold else (c.get("False") or c.get("false"))
    cold_comp = _comp(hdd, True); rank = sorted(comp_cols, key=lambda k: -cold_comp[k]["p50"])
    for item, layout in (candidates or {}).items():
        p = out_dir / f"{layout}.json"
        if not p.exists():
            rows.append({"item": item, "layout": layout, "status": "not measured"}); continue
        L = read_json(p); Ldf = pd.read_csv(out_dir / f"{layout}_dataloader.csv")
        col = {"metar_view": "metar_view_load_s", "aircraft_view": "aircraft_view_load_s", "drifter_view": "drifter_view_load_s"}.get(item)
        g_h = hdf[(hdf.workers == 4) & hdf.cold]; g_l = Ldf[(Ldf.workers == 4) & Ldf.cold]
        thr_h, thr_l = g_h.samples_per_s.median(), g_l.samples_per_s.median(); p95_h, p95_l = g_h.p95_s.median(), g_l.p95_s.median()
        same_dir = int(((g_l.samples_per_s.values[:, None] > g_h.samples_per_s.values[None, :]).sum() + (g_l.p95_s.values[:, None] < g_h.p95_s.values[None, :]).sum()) > 0)
        repeats_improved = int(sum(1 for a, b in zip(g_l.samples_per_s.sort_index().values, g_h.samples_per_s.sort_index().values) if a > b))
        repeats_p95_improved = int(sum(1 for a, b in zip(g_l.p95_s.sort_index().values, g_h.p95_s.sort_index().values) if a < b))
        n_rep = min(len(g_l), len(g_h))
        cond1 = (col in rank[:2]) if col else False
        cond2 = repeats_improved >= np.ceil(2 * n_rep / 3) or repeats_p95_improved >= np.ceil(2 * n_rep / 3)
        cond3 = (thr_l >= 1.10 * thr_h) or (p95_l <= 0.85 * p95_h)
        row = {"item": item, "layout": layout, "read_time_rank_all_hdd": (rank.index(col) + 1) if col else None, "read_time_p50_cold_all_hdd_s": cold_comp[col]["p50"] if col else None,
               "read_time_p50_cold_candidate_s": _comp(L, True)[col]["p50"] if col else None,
               "throughput_4w_cold_median_all_hdd": thr_h, "throughput_4w_cold_median_candidate": thr_l, "throughput_ratio": thr_l / thr_h,
               "p95_4w_cold_median_all_hdd_s": p95_h, "p95_4w_cold_median_candidate_s": p95_l, "p95_ratio": p95_l / p95_h,
               "repeats_improved_throughput": repeats_improved, "repeats_improved_p95": repeats_p95_improved, "repeats": n_rep,
               "cond1_top_read_time": bool(cond1), "cond2_two_thirds_same_direction": bool(cond2), "cond3_10pct_or_15pct": bool(cond3), "keep_on_nvme": bool(cond1 and cond2 and cond3)}
        rows.append(row)
        if row["keep_on_nvme"]:
            kept.append(item)
    table = pd.DataFrame(rows); table.to_csv(out_dir / "retention_candidates.csv", index=False)
    # component decomposition across layouts for the report
    summ = {}
    for name in [baseline, all_hdd] + list((candidates or {}).values()):
        p = out_dir / f"{name}.json"
        if p.exists():
            L = read_json(p); d = pd.read_csv(out_dir / f"{name}_dataloader.csv")
            summ[name] = {"device": L["device"], "components_cold": {k: round(v["p50"], 4) for k, v in _comp(L, True).items()}, "components_hot": {k: round(v["p50"], 4) for k, v in _comp(L, False).items()},
                          "dataloader": {f"w{w}_{'cold' if c else 'hot'}": {"samples_per_s_median": round(float(g.samples_per_s.median()), 3), "p95_s_median": round(float(g.p95_s.median()), 3), "repeats": int(len(g))}
                                         for (w, c), g in d.groupby(["workers", "cold"])}, "max_rss_MiB": float(d.max_rss_MiB.max())}
    decision = {"generated": timestamp(), "git_head": git_head(), "rule": "all-HDD default; keep only items with top read time in all-HDD, ≥2/3 repeats same direction, 4-worker throughput median +≥10 % or end-to-end P95 −≥15 %; ties → smaller footprint; unmeasured/unstable → not kept",
                "baseline": baseline, "all_hdd": all_hdd, "candidates": rows, "kept_on_nvme": kept, "all_hdd": not kept, "layouts": summ,
                "note": "cold = posix_fadvise(DONTNEED) on the sample files before each pass (approximate cold read; the shared page cache is never emptied); v1.0 4-worker ≈ 9.4 samples/s is a reference only (different sample list / includes no held-out)"}
    atomic_json(out_dir / "retention_decision.json", decision)
    return decision
