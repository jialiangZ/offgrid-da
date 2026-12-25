#!/usr/bin/env python3
"""Research V2 · R1b · B4 — matched single-cycle analysis scoring, H1 verdict and candidate registration (plan §5).

    OFFGRID_DA_R1B_RUN_ID=<run id> CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_score.py final --seed 42   # GPU: locked checkpoints on all 1,460 cycles
    OFFGRID_DA_R1B_RUN_ID=<run id> .venv/bin/python scripts/research_v2_r1b_score.py paired                                           # CPU: paired metrics, bootstrap, protections, strata
    OFFGRID_DA_R1B_RUN_ID=<run id> .venv/bin/python scripts/research_v2_r1b_score.py close                                            # CPU: verdict, manifest, seal check

``final`` (per seed): the frozen A0 and the four locked U weights (META / REAL; EMA best and RAW final) on the common 1,460 cycles
through the signed ``EvalPairs``; the EMA per-cycle SSE must reproduce the training-time selected records bitwise; RAW-final
scores; neighbourhood diagnostics (SSE inside vs outside patches with METAR / ACARS / drifter neighbours); the independent held-out
METAR evaluator (original 20 % stations, aliases excluded; latest report per station × variable with t−1h < obs ≤ t and receipt
≤ t+30 min; V1 bilinear model equivalents at the station at t; report-equal and station-equal RMSE; age ≤ 30 min sensitivity;
per-day sums for the paired block interval).  Held-out records never enter a forward, a normalisation or a selection.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
from offgrid_da.dataset_v1.operator import bilinear  # noqa: E402
from research_v2_r1b_audit import EVAL_SMOKE  # noqa: E402

ARMS = ("META", "REAL"); SEEDS = (42, 43); BOOT = X.R1B["boot"]; N_CYCLES = 1460
FIELDS = ("bg", "nc", "META_ema", "REAL_ema", "META_raw", "REAL_raw")
HELDOUT_VARS = {0: ("T2M", 2), 1: ("U10", 0), 2: ("V10", 1), 4: ("MSLP", 3)}                          # METAR variable id → (name, surface channel); Td (3) has no channel → not scored
UPPER_T = [MT.IDX[f"t_{p}"] for p in (100, 150, 200, 250, 300)]; UPPER_U = [MT.IDX[f"u_{p}"] for p in (100, 150, 200, 250, 300)]; UPPER_V = [MT.IDX[f"v_{p}"] for p in (100, 150, 200, 250, 300)]


def b4_dir() -> Path:
    d = X.RUN_DIR / "b4"; d.mkdir(parents=True, exist_ok=True); return d


def unit(ch: str) -> str:
    return C.CHANNEL_UNITS[ch]


def _acc():
    return {"n": 0, "se": 0.0}


# ---------------------------------------------------------------------------------------------- GPU: final passes of one seed
def final(seed: int, workers: int, limit: int | None = None) -> dict:
    torch = __import__("torch"); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    R.device_guard(); device = torch.device("cuda:0"); t0 = time.time()
    static = ST.StaticFields(); obs_stats = D.load_obs_stats(X.RUN_DIR / "b1" / f"obs_stats_s{seed}.json", seed); strata = static.strata()
    base, base_info = B.load_a0_ema(seed, device); stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]
    g = static.tensor().to(device); mean_t = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[None, :, None, None]; std_t = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[None, :, None, None]
    latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}
    wgrid = latw[0, 0, :, 0][:, None].expand(121, 240)[None, None]; cell_coslat = latw[0, 0, :, 0][:, None].expand(121, 240)   # [1,1,121,240] cos-lat weights; [121,240] per-cell
    us, ck_info = {}, {}
    for mode in ARMS:
        out = X.RUN_DIR / "b3" / f"{mode}_s{seed}"; best = torch.load(out / "best.pt", map_location="cpu", weights_only=False); last = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        for tag, sd_ in (("ema", best["ema"]["shadow"]), ("raw", last["u"])):
            u = M.ObsIncrement(static.raw, obs_stats, seed, stats["mean"], stats["std"]).to(device); u.load_state_dict({k: v.clone() for k, v in sd_.items()}, strict=True); u.eval(); us[f"{mode}_{tag}"] = u
        ck_info[mode] = {"best_step": int(best["best_step"]), "best_score_recorded": float(best["best"]), "last_step": int(last["step"]), "best_pt_sha256": R.sha256_file(out / "best.pt"), "last_pt_sha256": R.sha256_file(out / "last.pt"),
                         "result_best_step": json.loads((out / "result.json").read_text())["best_step"]}
    val = D.EvalPairs(ids=(EVAL_SMOKE[:limit] if limit else None)); TR.set_eval_binding(val.binding)                  # limit: engineering smoke on the locked eval smoke ids only
    held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"), ids=(EVAL_SMOKE[:limit] if limit else None))
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if workers else {}
    vloader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
    acc = {k: np.zeros(82) for k in FIELDS}; den = 0.0; n = 0
    s_acc = {sk: {k: np.zeros(82) for k in FIELDS} for sk in strata}; s_den = {sk: 0.0 for sk in strata}
    nbhd = {src: {(lab, k): {"cells_coslat": 0.0, "sse": np.zeros(82), "cells": 0} for lab in ("with", "without") for k in ("nc", "META_ema", "REAL_ema")} for src in X.SOURCES}
    inc = {k: {"se": np.zeros(82), "bias": np.zeros(82), "n": 0} for k in FIELDS[2:]}
    held_acc = {"all": defaultdict(_acc), "age_le_30": defaultdict(_acc)}; station_acc = defaultdict(_acc); day_acc = defaultdict(_acc)
    n_held = 0; n_cycles_no_heldout = 0; n_stations_with = set()
    sel_match = {m: True for m in ARMS}; sel_max = {m: 0.0 for m in ARMS}
    sel = {m: {r["sample_id"]: r for r in _read_jsonl(X.RUN_DIR / "b3" / f"{m}_s{seed}" / "per_cycle_val_selected.jsonl")} for m in ARMS}
    per = []; gpu_s = 0.0; status_count = defaultdict(int)
    with torch.inference_mode():
        for vi, batch in enumerate(vloader):
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); sid = batch["sample_id"][0]
            torch.cuda.synchronize(); t1 = time.time()
            a0 = B.a0_forward(base, x, g); xc = a0["xc_norm"]; xc_phys = xc * std_t + mean_t
            prep = M.prepare_batch(batch["observations"], device, us["META_ema"].static_raw, us["META_ema"].q_unit)
            outs = {f"{m}_ema": us[f"{m}_ema"](a0["features"], xc, xc_phys, prep, m) for m in ARMS}
            outs.update({f"{m}_raw": us[f"{m}_raw"](a0["features"], xc, xc_phys, prep, m) for m in ARMS})
            torch.cuda.synchronize(); gpu_s += time.time() - t1
            for k_, o in outs.items():
                if not torch.isfinite(o["analysis"]).all():
                    raise ValueError(f"non-finite analysis output of {k_} at {sid}")
            phys = lambda t_: t_ * std_t + mean_t  # noqa: E731
            fields = {"bg": phys(x), "nc": phys(xc), **{k_: phys(o["analysis"]) for k_, o in outs.items()}}; yp = phys(y)
            d_b = float(MT.DEN_UNIT); den += d_b; n += 1
            rec = {"sample_id": sid, "hour": int(batch["hour"][0]), "month": int(batch["month"][0]), "den": d_b, "sse": {}, "strata": {}, "status": dict(batch["source_status"]),
                   "n_tokens": {s: int(prep[s].n) for s in X.SOURCES}, "coverage": {s: (float(prep[s].has_any.float().mean()) if prep[s].n else 0.0) for s in X.SOURCES}}
            for k_ in ("archive_missing", "partial_archive"):
                status_count[f"aircraft:{k_}"] += int(batch["source_status"]["aircraft"] == k_)
            for k_, f in fields.items():
                s_ = MT.sse_channels(f, yp, latw).cpu().numpy(); acc[k_] += s_; rec["sse"][k_] = s_.tolist()
                for sk, m_ in strat_t.items():
                    ss = MT.sse_masked(f, yp, m_, latw).cpu().numpy(); s_acc[sk][k_] += ss; rec["strata"].setdefault(sk, {})[k_] = ss.tolist()
            for sk in strata:
                s_den[sk] += MT.den_of_mask(strata[sk], MT.lat_weights())                                              # cos-lat denominator of the stratum (numpy mask), accumulated per cycle
            for m in ARMS:                                                                                       # EMA reproduces the training-time selected records bitwise
                mx = float(np.max(np.abs(np.asarray(rec["sse"][f"{m}_ema"]) - np.asarray(sel[m][sid]["sse"])) / np.maximum(np.abs(np.asarray(sel[m][sid]["sse"])), 1e-30)))
                sel_max[m] = max(sel_max[m], mx); sel_match[m] &= mx == 0.0
            for k_ in inc:                                                                                        # increment diagnostics (physical, cos-lat): RMS of (arm − NC), bias change vs NC
                d_phys = fields[k_] - fields["nc"]
                inc[k_]["se"] += ((d_phys.double() ** 2) * wgrid).sum((2, 3))[0].cpu().numpy()
                inc[k_]["bias"] += (((fields[k_].double() - yp.double()) * wgrid).sum((2, 3))[0] - ((fields["nc"].double() - yp.double()) * wgrid).sum((2, 3))[0]).cpu().numpy(); inc[k_]["n"] += 1
            for src in X.SOURCES:                                                                                 # SSE inside / outside patches with a neighbour of that source
                ha = prep[src].has_any.view(61, 120) if prep[src].n else torch.zeros(61, 120, dtype=torch.bool, device=device)
                cells = ha[:, None, :, None].expand(61, 2, 120, 2).reshape(122, 240)[:121]
                for lab, cm in (("with", cells), ("without", ~cells)):
                    nbhd[src][(lab, "nc")]["cells_coslat"] += float(cell_coslat[cm].sum()); nbhd[src][(lab, "nc")]["cells"] += int(cm.sum())
                    for k_ in ("nc", "META_ema", "REAL_ema"):
                        nbhd[src][(lab, k_)]["sse"] += MT.sse_masked(fields[k_], yp, cm, latw).cpu().numpy()
            h = held[vi]                                                                                          # held-out stations: V1 bilinear model equivalents at the station at t
            if h["heldout"]["n"] == 0:
                n_cycles_no_heldout += 1
            else:
                lat = h["heldout"]["lat"].astype(np.float64); lon = h["heldout"]["lon"].astype(np.float64); var = h["heldout"]["variable"]; val_ = h["heldout"]["value"]; age = h["heldout"]["age_h"]; stn = h["heldout"]["station_idx"]
                day = (_dt.date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - _dt.date(2021, 1, 1)).days
                for vid, (vname, ch) in HELDOUT_VARS.items():
                    sv = var == vid
                    if not sv.any():
                        continue
                    for k_, f in fields.items():
                        mv, ok = bilinear(f[0, ch].cpu().numpy().astype(np.float64), lat[sv], lon[sv])
                        se = (mv - val_[sv]) ** 2; good = ok & np.isfinite(se)
                        for lab, m_ in (("all", good), ("age_le_30", good & (age[sv] <= 0.5))):
                            held_acc[lab][f"{vname}:{k_}"]["n"] += int(m_.sum()); held_acc[lab][f"{vname}:{k_}"]["se"] += float(se[m_].sum())
                        for s_i, e_ in zip(stn[sv][good], se[good]):
                            station_acc[f"{s_i}:{vname}:{k_}"]["n"] += 1; station_acc[f"{s_i}:{vname}:{k_}"]["se"] += float(e_); n_stations_with.add(int(s_i))
                        day_acc[f"{day}:{vname}:{k_}"]["n"] += int(good.sum()); day_acc[f"{day}:{vname}:{k_}"]["se"] += float(se[good].sum())
                    n_held += int(sv.sum())
            per.append(rec)
    score = {k: MT.score_from_sse(acc[k], den, w, sd) for k in FIELDS}
    rmse = {k: {c: float(np.sqrt(acc[k][i] / den)) for i, c in enumerate(MT.IDX)} for k in FIELDS}
    tag = f"_smoke{limit}" if limit else ""
    with (b4_dir() / f"final_s{seed}{tag}.jsonl").open("w") as f:
        for r_ in per:
            f.write(json.dumps(r_) + "\n")
    held_summary = {lab: {k: {"n": v["n"], "rmse": math.sqrt(v["se"] / v["n"]) if v["n"] else None} for k, v in sorted(held_acc[lab].items())} for lab in held_acc}
    station_eq = defaultdict(lambda: {"stations": 0, "s": 0.0})
    for k, v in station_acc.items():                                                                             # k = "<station>:<var>:<arm>": mean SE of that station, then equal weight per station
        _, vname, arm = k.split(":"); station_eq[f"{vname}:{arm}"]["stations"] += 1; station_eq[f"{vname}:{arm}"]["s"] += v["se"] / v["n"]
    held_summary["station_equal"] = {k: {"stations": v["stations"], "rmse": math.sqrt(v["s"] / v["stations"]) if v["stations"] else None} for k, v in sorted(station_eq.items())}
    held_summary["per_day"] = {k: dict(v) for k, v in sorted(day_acc.items())}; held_summary["n_records"] = n_held; held_summary["n_cycles_without_heldout"] = n_cycles_no_heldout; held_summary["n_stations_with_reports"] = len(n_stations_with)
    R.atomic_json(b4_dir() / f"heldout_s{seed}{tag}.json", held_summary)
    nbhd_out = {src: {f"{lab}:{k}": {"cells": v["cells"], "cos_lat_den": nbhd[src][(lab, "nc")]["cells_coslat"], "sse": v["sse"].tolist()} for (lab, k), v in nbhd[src].items()} for src in X.SOURCES}   # the patch class shares its cos-lat denominator (accumulated on the NC entry); per-arm SSE kept
    out = {"seed": seed, "cycles": n, "den": den, "score": score, "t2m_rmse": {k: rmse[k]["2t"] for k in FIELDS}, "physical_rmse_by_channel": rmse,
           "strata_score": {sk: {k: MT.score_from_sse(s_acc[sk][k], s_den[sk], w, sd) for k in FIELDS} for sk in strata},                  # s_den already accumulated over the 1,460 cycles
           "strata_rmse": {sk: {c: {k: float(np.sqrt(s_acc[sk][k][i] / s_den[sk])) for k in FIELDS} for i, c in enumerate(MT.IDX) if c in ("2t", "10u", "10v", "msl")} for sk in strata},
           "neighbourhood": nbhd_out,
           "increment": {k: {"rms": np.sqrt(inc[k]["se"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "bias_change_vs_nc": (inc[k]["bias"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "n": inc[k]["n"]} for k in inc},
           "selected_records_reproduced_bitwise": sel_match, "selected_max_rel_diff": sel_max, "checkpoints": ck_info, "base": base_info, "status_counts_2021": dict(status_count),
           "gpu_seconds": round(gpu_s, 1), "seconds": round(time.time() - t0, 1)}
    R.atomic_json(b4_dir() / f"final_s{seed}{tag}.json", out)
    if not limit:
        X.ledger_add("inference", phase="B4", stage=f"B4-final-s{seed}", gpu_seconds=out["seconds"], score_ema={m: score[f"{m}_ema"] for m in ARMS}, score_raw={m: score[f"{m}_raw"] for m in ARMS}, score_nc=score["nc"], score_bg=score["bg"])
    return out


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------------------------- CPU: paired metrics, bootstrap, protections, strata
def _resamples(n_days: int, L: int, rng: np.random.Generator, n_boot: int) -> list[np.ndarray]:
    n_blocks = math.ceil(n_days / L); starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    return [((row[:, None] + np.arange(L)[None, :]) % n_days).ravel() for row in starts]


def _ci(a, lo=2.5, hi=97.5) -> dict:
    a = np.asarray(a, np.float64); return {"mean": float(a.mean()), "lo": float(np.percentile(a, lo)), "hi": float(np.percentile(a, hi)), "frac_le_0": float((a <= 0).mean()), "n": int(len(a))}


def paired() -> dict:
    fin = {s: json.loads((b4_dir() / f"final_s{s}.json").read_text()) for s in SEEDS}; held = {s: json.loads((b4_dir() / f"heldout_s{s}.json").read_text()) for s in SEEDS}
    per = {s: {r["sample_id"]: r for r in _read_jsonl(b4_dir() / f"final_s{s}.jsonl")} for s in SEEDS}
    stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]
    ids = sorted(per[42]); assert len(ids) == N_CYCLES and ids == sorted(per[43]), "the two seeds must score the same 1,460 cycles"
    days = np.array([(_dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])) - _dt.date(2021, 1, 1)).days for s in ids]); n_days = int(days.max()) + 1; assert n_days == 365
    sse = {s: {k: np.asarray([per[s][i]["sse"][k] for i in ids], np.float64) for k in FIELDS} for s in SEEDS}; den = N_CYCLES * MT.DEN_UNIT
    J = {s: {k: MT.score_from_sse(sse[s][k].sum(0), den, w, sd) for k in FIELDS} for s in SEEDS}
    assert all(abs(J[s]["META_ema"] - fin[s]["score"]["META_ema"]) < 1e-12 for s in SEEDS)
    def gain(a, b, s): return 100.0 * (J[s][b] - J[s][a]) / J[s][b]
    gains = {"REAL_vs_META": {s: gain("REAL_ema", "META_ema", s) for s in SEEDS}, "REAL_vs_NC": {s: gain("REAL_ema", "nc", s) for s in SEEDS}, "META_vs_NC": {s: gain("META_ema", "nc", s) for s in SEEDS},
             "REAL_vs_BG": {s: gain("REAL_ema", "bg", s) for s in SEEDS}, "META_vs_BG": {s: gain("META_ema", "bg", s) for s in SEEDS}, "NC_vs_BG": {s: gain("nc", "bg", s) for s in SEEDS}, "REAL_raw_vs_NC": {s: gain("REAL_raw", "nc", s) for s in SEEDS}, "META_raw_vs_NC": {s: gain("META_raw", "nc", s) for s in SEEDS}}
    mean_gain = {k: float(np.mean(list(v.values()))) for k, v in gains.items()}
    # ---- bootstrap: shared circular blocks over the 365 days (the four phases of a day are one block unit); pooled SSE → score → per-seed gain → two-seed mean
    day_idx = [np.flatnonzero(days == d) for d in range(n_days)]; boot = {}
    for L in (BOOT["block_days"], *BOOT["sensitivity_blocks"]):
        res = _resamples(n_days, L, np.random.default_rng(BOOT["seed"]), BOOT["n"]); g = {k: [] for k in ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC", "REAL_vs_BG")}   # RNG fixed by the plan for every block length
        for dsel in res:
            idx = np.concatenate([day_idx[d] for d in dsel]); den_ = len(idx) * MT.DEN_UNIT
            Js = {s: {k: MT.score_from_sse(sse[s][k][idx].sum(0), den_, w, sd) for k in ("bg", "nc", "META_ema", "REAL_ema")} for s in SEEDS}
            for k, (a, b) in {"REAL_vs_META": ("REAL_ema", "META_ema"), "REAL_vs_NC": ("REAL_ema", "nc"), "META_vs_NC": ("META_ema", "nc"), "REAL_vs_BG": ("REAL_ema", "bg")}.items():
                g[k].append(float(np.mean([100 * (Js[s][b] - Js[s][a]) / Js[s][b] for s in SEEDS])))
        boot[f"block_{L}d"] = {k: _ci(v) for k, v in g.items()}
    main = boot[f"block_{BOOT['block_days']}d"]
    # Bonferroni 97.5 % CI per comparison (two comparisons → 1.25 / 98.75 percentiles) recomputed from the same resamples
    res7 = _resamples(n_days, BOOT["block_days"], np.random.default_rng(BOOT["seed"]), BOOT["n"])                                           # the same resamples as the main 7-day interval
    def _gain_series(a, b):
        out = []
        for dsel in res7:
            idx = np.concatenate([day_idx[d] for d in dsel]); den_ = len(idx) * MT.DEN_UNIT
            out.append(float(np.mean([100 * (MT.score_from_sse(sse[s][b][idx].sum(0), den_, w, sd) - MT.score_from_sse(sse[s][a][idx].sum(0), den_, w, sd)) / MT.score_from_sse(sse[s][b][idx].sum(0), den_, w, sd) for s in SEEDS])))
        return np.asarray(out)
    series = {"REAL_vs_META": _gain_series("REAL_ema", "META_ema"), "REAL_vs_NC": _gain_series("REAL_ema", "nc")}
    bonf = {k: _ci(v, 1.25, 98.75) for k, v in series.items()}
    p = {k: main[k]["frac_le_0"] for k in ("REAL_vs_META", "REAL_vs_NC")}; order = sorted(p, key=p.get); holm = {}; prev = 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - i) * p[k])); holm[k] = prev
    # ---- protections of REAL (and META, diagnostic) vs the same-seed NC (§5.1)
    static = ST.StaticFields(); prot = {}
    for s in SEEDS:
        hrs = np.asarray([per[s][i]["hour"] for i in ids]); m_ = np.isin(hrs, (6, 18)); doc = MT.den_of_mask(static.ocean, MT.lat_weights()) * int(m_.sum())
        for arm in ("REAL", "META"):
            k_ = f"{arm}_ema"; r, c = fin[s]["physical_rmse_by_channel"][k_], fin[s]["physical_rmse_by_channel"]["nc"]
            deg = {ch: 100 * (r[ch] - c[ch]) / c[ch] for ch in r}; surf = {ch: deg[ch] for ch in ("2t", "10u", "10v", "msl")}
            oc = np.asarray([per[s][i]["strata"]["ocean"][k_] for i in ids]); oc_c = np.asarray([per[s][i]["strata"]["ocean"]["nc"] for i in ids])
            ocean_wind = {ch: 100 * (math.sqrt(oc[m_, i].sum() / doc) - math.sqrt(oc_c[m_, i].sum() / doc)) / math.sqrt(oc_c[m_, i].sum() / doc) for ch, i in (("10u", 0), ("10v", 1))}
            gt_a = MT.group_table(sse[s][k_].sum(0) / den / sd ** 2, w); gt_c = MT.group_table(sse[s]["nc"].sum(0) / den / sd ** 2, w)
            groups = {g: 100 * (gt_a[g] / gt_c[g] - 1) for g in gt_a}
            run = 0; adj = []
            for p_ in C.PRESSURES:
                run = run + 1 if deg[f"z_{p_}"] > X.THRESHOLDS["adjacent_level_review"]["pct"] else 0
                if run >= X.THRESHOLDS["adjacent_level_review"]["n_levels"]:
                    adj.append(f"z_{p_}")
            other_adj = []
            for v_ in ("t", "q", "w", "u", "v"):
                run = 0
                for p_ in C.PRESSURES:
                    run = run + 1 if deg[f"{v_}_{p_}"] > X.THRESHOLDS["adjacent_level_review"]["pct"] else 0
                    if run >= X.THRESHOLDS["adjacent_level_review"]["n_levels"]:
                        other_adj.append(f"{v_}_{p_}")
            prot[f"{arm}_s{s}"] = {"surface_degradation_pct": surf, "surface_cap_ok": all(v <= X.THRESHOLDS["real_vs_nc_surface_pct"] for v in surf.values()),
                                   "ocean_06_18_u10_v10_degradation_pct": ocean_wind, "ocean_wind_cap_ok": all(v <= X.THRESHOLDS["real_vs_nc_ocean_06_18_wind_pct"] for v in ocean_wind.values()),
                                   "group_degradation_pct": groups, "groups_over_1pct": [g for g, v in groups.items() if v > X.THRESHOLDS["group_vs_nc_review_pct"]],
                                   "adjacent_3_levels_over_1pct": {"z": adj, "other": other_adj}, "all_channel_degradation_pct": deg}
            prot[f"{arm}_s{s}"]["hard_ok"] = bool(prot[f"{arm}_s{s}"]["surface_cap_ok"] and prot[f"{arm}_s{s}"]["ocean_wind_cap_ok"])
            prot[f"{arm}_s{s}"]["review_flags"] = [f"group {g} > 1 %" for g in prot[f"{arm}_s{s}"]["groups_over_1pct"]] + (["z adjacent levels"] if adj else []) + ([f"other adjacent levels {other_adj}"] if other_adj else [])
    # ---- stability per arm (best / last, RAW / EMA, last interval)
    stab = {}
    for s in SEEDS:
        for mode in ARMS:
            hist = [json.loads(l) for l in (X.RUN_DIR / "b3" / f"{mode}_s{s}" / "validation.jsonl").read_text().splitlines() if l.strip()][1:]
            best = min(h["score"] for h in hist); last = hist[-1]["score"]; last2 = hist[-2]["score"]; ck = fin[s]["checkpoints"][mode]
            d_ = {"best_step": ck["best_step"], "best_score": best, "last_score": last, "last_vs_best_pct": 100 * (last - best) / best, "last_interval_improvement_pct": 100 * (last2 - last) / last2,
                  "raw_final_score": fin[s]["score"][f"{mode}_raw"], "ema_final_score": last, "raw_vs_ema_final_pct": 100 * (fin[s]["score"][f"{mode}_raw"] - last) / last, "best_is_final": ck["best_step"] == X.R1B["max_updates"],
                  "history_scores": [h["score"] for h in hist], "history_nc": [h["score_nc"] for h in hist], "train_loss_per_epoch": [json.loads(l)["train_loss_mean"] for l in (X.RUN_DIR / "b3" / f"{mode}_s{s}" / "epochs.jsonl").read_text().splitlines() if l.strip()]}
            d_["unstable_flag"] = d_["last_vs_best_pct"] > X.THRESHOLDS["last_vs_best_pct"]; d_["still_improving_flag"] = d_["last_interval_improvement_pct"] >= X.THRESHOLDS["unstable_improvement_pct"]
            stab[f"{mode}_s{s}"] = d_
    # ---- tables: channels, strata (season / phase / ACARS status / coverage), neighbourhood, held-out
    channel_rows = [{"seed": s, "arm": k, "channel": ch, "group": MT.GROUP_NAME[next(g for g, ix in MT.GROUPS if i in ix)], "rmse_physical": fin[s]["physical_rmse_by_channel"][k][ch], "unit": unit(ch), "sse": float(sse[s][k][:, i].sum())}
                    for s in SEEDS for k in ("nc", "META_ema", "REAL_ema", "META_raw", "REAL_raw") for i, ch in enumerate(MT.IDX)]
    pd.DataFrame(channel_rows).to_csv(b4_dir() / "metrics_by_channel.csv", index=False)
    strata_rows = [{"seed": s, "stratum": sk, "arm": k, "score": v[k], "t2m_rmse": fin[s]["strata_rmse"][sk]["2t"][k], "u10_rmse": fin[s]["strata_rmse"][sk]["10u"][k], "v10_rmse": fin[s]["strata_rmse"][sk]["10v"][k], "mslp_rmse": fin[s]["strata_rmse"][sk]["msl"][k]}
                   for s in SEEDS for sk, v in fin[s]["strata_score"].items() for k in ("bg", "nc", "META_ema", "REAL_ema")]
    for s in SEEDS:
        for lab, fn in (("season", lambda r: MT.season_of(r["month"])), ("phase", lambda r: f"{r['hour']:02d}Z"), ("acars_status", lambda r: r.get("status", {}).get("aircraft", "?")),
                        ("metar_cov_quartile", lambda r: _cov_bucket(per, "metar", r)), ("aircraft_cov_quartile", lambda r: _cov_bucket(per, "aircraft", r)), ("drifter_cov_quartile", lambda r: _cov_bucket(per, "drifter", r))):
            groups = defaultdict(list)
            for i, sid in enumerate(ids):
                groups[fn(per[s][sid])].append(i)
            for gl, idx in sorted(groups.items()):
                den_ = len(idx) * MT.DEN_UNIT
                for k in ("bg", "nc", "META_ema", "REAL_ema"):
                    s_ = sse[s][k][idx].sum(0); strata_rows.append({"seed": s, "stratum": f"{lab}:{gl}", "arm": k, "score": MT.score_from_sse(s_, den_, w, sd), "t2m_rmse": float(np.sqrt(s_[2] / den_)), "cycles": len(idx)})
    pd.DataFrame(strata_rows).to_csv(b4_dir() / "strata.csv", index=False)
    def _nbdrmse(v, den):                                                                                    # the cos-lat denominator of a patch class is shared by every arm (accumulated on the NC entry)
        if not den:
            return {"t2m_rmse": None, "mslp_rmse": None, "u10_rmse": None, "v10_rmse": None, "t_100_300_rmse": None, "u_100_300_rmse": None, "v_100_300_rmse": None}
        se = np.asarray(v["sse"], np.float64) if "sse" in v else None
        rm = {c: math.sqrt(se[i] / den) for i, c in enumerate(MT.IDX)} if se is not None else v["rmse"]
        out = {"t2m_rmse": rm["2t"], "mslp_rmse": rm["msl"], "u10_rmse": rm["10u"], "v10_rmse": rm["10v"]}
        if se is not None:
            out.update({"t_100_300_rmse": math.sqrt(se[UPPER_T].sum() / (5 * den)), "u_100_300_rmse": math.sqrt(se[UPPER_U].sum() / (5 * den)), "v_100_300_rmse": math.sqrt(se[UPPER_V].sum() / (5 * den))})
        else:
            out.update({k: v.get(k) for k in ("rmse_t_100_300", "rmse_u_100_300", "rmse_v_100_300")})
        return out
    nbhd_rows = []
    for s in SEEDS:
        for src in X.SOURCES:
            for lab in ("with", "without"):
                den = fin[s]["neighbourhood"][src][f"{lab}:nc"]["cos_lat_den"]
                for k in ("nc", "META_ema", "REAL_ema"):
                    v = fin[s]["neighbourhood"][src][f"{lab}:{k}"]
                    nbhd_rows.append({"seed": s, "source": src, "patches": lab, "arm": k, "cells": v["cells"], **_nbdrmse(v, den)})
    pd.DataFrame(nbhd_rows).to_csv(b4_dir() / "neighbourhood.csv", index=False)
    def _station_equal(h):                                                                                       # per (var, arm); accepts per-station entries of the first writer (station first)
        agg = defaultdict(lambda: {"stations": 0, "s": 0.0})
        for k, v in h["station_equal"].items():
            parts = k.split(":")
            if len(parts) == 3 and parts[1] in ("T2M", "U10", "V10", "MSLP") and parts[0].isdigit():              # per-station entry: station, var, arm
                vname, arm = parts[1], parts[2]; agg[f"{vname}:{arm}"]["stations"] += 1; agg[f"{vname}:{arm}"]["s"] += (v["rmse"] ** 2) if v.get("rmse") is not None else 0.0
            else:
                vname, arm = parts[0], parts[1]; agg[k] = dict(v)
        return {k: ({"stations": v["stations"], "rmse": (math.sqrt(v["s"] / v["stations"]) if v["stations"] and "s" in v else v.get("rmse"))}) for k, v in agg.items()}
    held_station = {s: _station_equal(held[s]) for s in SEEDS}
    for s in SEEDS:
        held[s]["station_equal"] = held_station[s]
    held_rows = [{"seed": s, "weighting": "station", "subset": "all", "variable": k.split(":")[0], "arm": k.split(":")[1], "n": v["stations"], "rmse": v["rmse"], "unit": unit({"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k.split(":")[0]])} for s in SEEDS for k, v in held[s]["station_equal"].items()]
    held_rows += [{"seed": s, "weighting": "report", "subset": lab, "variable": k.split(":")[0], "arm": k.split(":")[1], "n": v["n"], "rmse": v["rmse"], "unit": unit({"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k.split(":")[0]])} for s in SEEDS for lab in ("all", "age_le_30") for k, v in held[s][lab].items()]
    pd.DataFrame(held_rows).to_csv(b4_dir() / "heldout_metrics.csv", index=False)
    # ---- held-out paired 7-day block interval (pooled SE per day → RMSE → per-seed relative gain → two-seed mean)
    held_boot = {}
    for vname in [n for n, _ in HELDOUT_VARS.values()]:
        acc_ = {k: [] for k in ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC")}
        for dsel in res7:
            ps = {k: [] for k in acc_}
            for s in SEEDS:
                sums = {arm: [0.0, 0] for arm in ("nc", "META_ema", "REAL_ema")}
                for d in dsel:
                    for arm in sums:
                        r_ = held[s]["per_day"].get(f"{d}:{vname}:{arm}")
                        if r_:
                            sums[arm][0] += r_["se"]; sums[arm][1] += r_["n"]
                if any(v[1] == 0 for v in sums.values()):
                    continue
                rm = {arm: math.sqrt(v[0] / v[1]) for arm, v in sums.items()}
                ps["REAL_vs_META"].append(100 * (rm["META_ema"] - rm["REAL_ema"]) / rm["META_ema"]); ps["REAL_vs_NC"].append(100 * (rm["nc"] - rm["REAL_ema"]) / rm["nc"]); ps["META_vs_NC"].append(100 * (rm["nc"] - rm["META_ema"]) / rm["nc"])
            for k in acc_:
                if ps[k]:
                    acc_[k].append(float(np.mean(ps[k])))
        held_boot[vname] = {k: (_ci(v) if len(v) else {"mean": None, "lo": None, "hi": None, "frac_le_0": None, "n": 0}) for k, v in acc_.items()}
    out = {"J": {str(s): J[s] for s in SEEDS}, "gains_pct": {k: {str(s): v for s, v in g.items()} for k, g in gains.items()}, "mean_gain_pct": mean_gain, "bootstrap": boot, "bootstrap_main": main, "bonferroni_97p5": bonf,
           "holm_p": holm, "bootstrap_p_one_sided": p, "protections": prot, "stability": stab, "heldout_bootstrap": held_boot,
           "t2m_mslp_rmse": {str(s): {k: {c: fin[s]["physical_rmse_by_channel"][k][c] for c in ("2t", "10u", "10v", "msl")} for k in FIELDS} for s in SEEDS},
           "denominator": {"cycles": N_CYCLES, "phases": {str(h): sum(1 for i in ids if per[42][i]["hour"] == h) for h in (0, 6, 12, 18)}, "den_unit_cos_lat": MT.DEN_UNIT, "score_unit": "dimensionless (decade-normalised, 10-group weighted RMSE)", "bootstrap": {"block_days": BOOT["block_days"], "n": BOOT["n"], "seed": BOOT["seed"], "circular": True, "day_block": "4 phases of one day"}},
           "tables": {k: str(b4_dir() / f"{k}.csv") for k in ("metrics_by_channel", "strata", "neighbourhood", "heldout_metrics")},
           "final": {str(s): {k: fin[s][k] for k in ("score", "t2m_rmse", "checkpoints", "selected_records_reproduced_bitwise", "selected_max_rel_diff", "status_counts_2021", "increment")} for s in SEEDS},
           "neighbourhood_summary": {str(s): fin[s]["neighbourhood"] for s in SEEDS},
           "heldout_summary": {str(s): {k: held[s][k] for k in ("all", "age_le_30", "station_equal", "n_records", "n_cycles_without_heldout", "n_stations_with_reports")} for s in SEEDS}}
    R.atomic_json(b4_dir() / "paired.json", out); R.atomic_json(b4_dir() / "bootstrap_summary.json", {"bootstrap": boot, "bonferroni_97p5": bonf, "holm_p": holm, "p_one_sided": p, "heldout": held_boot, "gains_pct": out["gains_pct"], "mean_gain_pct": mean_gain, "J": out["J"]})
    return out


_COV_BUCKETS = None


def _cov_bucket(per: dict, src: str, r: dict) -> str:
    """Train-only fixed coverage buckets: the quartiles of the per-patch neighbour coverage of the B2 smoke cycles (locked), applied to 2021."""
    global _COV_BUCKETS
    if _COV_BUCKETS is None:
        inv = json.loads((X.RUN_DIR / "b2" / "invariants_s42.json").read_text())
        vals = sorted(row["knn"][src]["coverage_fraction"] for row in inv["rows"] if row["role"] == "da_train" and row["knn"][src]["n_tokens"] > 0)
        q = np.quantile(vals, [0.25, 0.5, 0.75]) if vals else np.array([1 / 3, 2 / 3, 1.0]); _COV_BUCKETS = {s: q for s in X.SOURCES}
    c = r.get("coverage", {}).get(src, 0.0); q = _COV_BUCKETS[src]
    return "none" if r.get("n_tokens", {}).get(src, 0) == 0 else ("q1" if c <= q[0] else "q2" if c <= q[1] else "q3" if c <= q[2] else "q4")


# ---------------------------------------------------------------------------------------------- CPU: verdict + manifest + seal check
def close() -> dict:
    from research_v2_r0_prereg import version_audit
    p = json.loads((b4_dir() / "paired.json").read_text()); main = p["bootstrap_main"]; S = [str(s) for s in SEEDS]
    crit = {}
    for k in ("REAL_vs_META", "REAL_vs_NC"):
        crit[k] = {"per_seed_gain_pct": p["gains_pct"][k], "per_seed_all_positive": all(p["gains_pct"][k][s] > 0 for s in S), "any_clearly_negative": any(p["gains_pct"][k][s] < -0.05 for s in S),
                   "two_seed_mean_pct": p["mean_gain_pct"][k], "ci95": main[k], "ci_lo_positive": main[k]["lo"] > 0, "bonferroni_97p5": p["bonferroni_97p5"][k], "holm_p": p["holm_p"][k],
                   "sensitivity": {f"block_{L}d": p["bootstrap"][f"block_{L}d"][k] for L in BOOT["sensitivity_blocks"]}}
    prot_real = {f"REAL_s{s}": p["protections"][f"REAL_s{s}"] for s in S}; hard_ok = all(v["hard_ok"] for v in prot_real.values()); review_flags = {k: v["review_flags"] for k, v in prot_real.items()}
    stab_flags = {k: {"unstable": v["unstable_flag"], "still_improving": v["still_improving_flag"], "last_vs_best_pct": v["last_vs_best_pct"]} for k, v in p["stability"].items()}
    held = {}
    for s in S:
        a = p["heldout_summary"][s]["all"]
        held[s] = {"T2M_REAL_vs_META_pct": 100 * (a["T2M:META_ema"]["rmse"] - a["T2M:REAL_ema"]["rmse"]) / a["T2M:META_ema"]["rmse"] if a["T2M:META_ema"]["rmse"] and a["T2M:REAL_ema"]["rmse"] else None,
                   "T2M_REAL_vs_NC_pct": 100 * (a["T2M:nc"]["rmse"] - a["T2M:REAL_ema"]["rmse"]) / a["T2M:nc"]["rmse"] if a["T2M:nc"]["rmse"] and a["T2M:REAL_ema"]["rmse"] else None,
                   "MSLP_REAL_vs_NC_pct": 100 * (a["MSLP:nc"]["rmse"] - a["MSLP:REAL_ema"]["rmse"]) / a["MSLP:nc"]["rmse"] if a["MSLP:nc"]["rmse"] and a["MSLP:REAL_ema"]["rmse"] else None,
                   "n_T2M_records": a["T2M:REAL_ema"]["n"], "n_stations": p["heldout_summary"][s]["n_stations_with_reports"]}
    held_dir_ok = all((h["T2M_REAL_vs_META_pct"] or 0) > 0 and (h["T2M_REAL_vs_NC_pct"] or 0) > 0 for h in held.values()); held_support_ok = all((h["n_T2M_records"] or 0) > 1000 and (h["n_stations"] or 0) > 100 for h in held.values())
    fidelity_ok = all(p["final"][s]["selected_records_reproduced_bitwise"][m] for s in S for m in ARMS)
    va, _ = version_audit()
    seal_ok = bool(va["ok"]) and all(R.sha256_file(X.A0_BEST[s]["path"]) == X.A0_BEST[s]["sha256"] for s in SEEDS) and ST.StaticFields().npz_sha256 == X.V1_SIGNATURES["static_sha256"] and ST.decade_stats()["files_sha256"]["state_stats"] == R.FROZEN["state_stats_sha256"]
    pairs_ok = all(json.loads((X.RUN_DIR / "b3" / f"pair_s{s}.json").read_text())["ok"] for s in SEEDS)
    # §5.2: DEV_PASS needs both main comparisons positive on BOTH seeds with the 7-day two-seed 95 % lower bound > 0, hard protections,
    # fidelity and stability all passing and no pending review; FAIL = REAL lacks a positive (mean) gain or is clearly negative in a
    # main comparison, or a hard protection fails; INCONCLUSIVE = means positive but a CI crosses 0 / a seed is not positive / unstable;
    # MANUAL_REVIEW = main + hard pass but held-out conflict or group / stability risks.
    means_positive = all(c["two_seed_mean_pct"] > 0 for c in crit.values()); any_clearly_negative = any(c["any_clearly_negative"] for c in crit.values())
    intersection = all(c["per_seed_all_positive"] and c["ci_lo_positive"] for c in crit.values())
    stability_ok = not any(v["unstable"] or v["still_improving"] for v in stab_flags.values()); strata_ok = not any(v for v in review_flags.values())
    if not (pairs_ok and fidelity_ok and seal_ok):
        verdict = "R1B_BLOCKED"
    elif not means_positive or any_clearly_negative or not hard_ok:
        verdict = "R1B_H1_FAIL"
    elif not intersection or not stability_ok:
        verdict = "R1B_INCONCLUSIVE"
    elif not (strata_ok and held_dir_ok and held_support_ok):
        verdict = "R1B_MANUAL_REVIEW"
    else:
        verdict = "R1B_H1_DEV_PASS"
    dec = {"experiment_id": X.EXP_ID, "stage": "B4", "verdict": verdict, "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": X.PLAN["commit"],
           "main_comparisons": crit, "META_vs_NC": {"gains_pct": p["gains_pct"]["META_vs_NC"], "mean_pct": p["mean_gain_pct"]["META_vs_NC"], "ci95": main["META_vs_NC"]},
           "vs_BG": {"REAL": p["gains_pct"]["REAL_vs_BG"], "META": p["gains_pct"]["META_vs_BG"], "NC": p["gains_pct"]["NC_vs_BG"]}, "raw_final_vs_NC": {"REAL": p["gains_pct"]["REAL_raw_vs_NC"], "META": p["gains_pct"]["META_raw_vs_NC"]},
           "scores_J": p["J"], "t2m_mslp_rmse": p["t2m_mslp_rmse"], "protections_real_vs_nc": prot_real, "protections_meta_vs_nc": {k: v for k, v in p["protections"].items() if k.startswith("META")}, "stability": p["stability"],
           "heldout": {"direction": held, "direction_consistent": held_dir_ok, "support_sufficient": held_support_ok, "bootstrap": p["heldout_bootstrap"], "summary": p["heldout_summary"]},
           "fidelity": {"pairs_ok": pairs_ok, "selected_records_reproduced_bitwise": {s: p["final"][s]["selected_records_reproduced_bitwise"] for s in S}, "seal_chain_and_bases_unchanged": seal_ok, "version_audit_ok": va["ok"]},
           "criteria": {"four_runs_complete_and_paired": pairs_ok, "two_seed_means_positive": means_positive, "any_clearly_negative_seed": any_clearly_negative, "intersection_success": intersection, "protections_hard_ok": hard_ok, "strata_review_flags": review_flags, "stability_flags": stab_flags, "stability_ok": stability_ok,
                        "heldout_direction_consistent": held_dir_ok, "heldout_support_sufficient": held_support_ok, "fidelity_ok": fidelity_ok},
           "budget": X.budget_snapshot(), "tables": p["tables"]}
    R.atomic_json(b4_dir() / "decision.json", dec)
    if verdict == "R1B_H1_DEV_PASS":
        inv = json.loads((X.RUN_DIR / "b2" / "invariants_s42.json").read_text())
        man = {"research_candidate": "R1b REAL observation-increment branch U on the frozen A0 EMA base", "created": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": X.PLAN["commit"], "decision_sha256": R.sha256_file(b4_dir() / "decision.json"),
               "REAL": {f"REAL_s{s}": {**p["final"][s]["checkpoints"]["REAL"], "score_J": p["J"][s]["REAL_ema"], "base_best_pt_sha256": X.A0_BEST[s]["sha256"], "obs_stats_sha256": json.loads((X.RUN_DIR / "b1" / f"obs_stats_s{s}.json").read_text())["sha256"]} for s in SEEDS},
               "matched_META": {f"META_s{s}": {**p["final"][s]["checkpoints"]["META"], "score_J": p["J"][s]["META_ema"]} for s in SEEDS},
               "structure": inv["params"], "config": inv["base"], "neighbour_contract": {"K": X.R1B["model"]["K"], "radius_km": X.R1B["model"]["radius_km"], "thinning": X.ACARS_THIN["name"]},
               "metric": "J = sqrt(Σ_c w_c SSE_c / (D σ_c²)), cos-lat area, decade scale, 10 groups × 0.1; 1,460 cycles 2021 (development validation)", "per_cycle_sse": {str(s): str(b4_dir() / f"final_s{s}.jsonl") for s in SEEDS},
               "code_sha256": X.research_code_sha256(), "note": "research candidate only — the default production NC is unchanged and the R1a verdicts are not revised; R2 (forecast transfer) needs separate authorisation"}
        R.atomic_json(b4_dir() / "candidate_manifest.json", man)
    X.set_state(verdict, decision_sha256=R.sha256_file(b4_dir() / "decision.json"))
    if verdict == "R1B_BLOCKED":
        X.mark_blocked("BLOCKED_B4", "B4 blocked — see b4/decision.json")
    return dec


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("final", "paired", "close")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"])
    ap.add_argument("--limit", type=int, default=None, help="engineering smoke: first N locked eval ids only (writes *_smokeN files, no ledger)"); a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    if a.phase == "final":
        st = X.read_state()
        # the final passes run once both seed pairs are verified; a deterministic re-scoring from a verdict state (diagnostic output fix) is
        # allowed and ledgered, after which paired / close are re-run so that decision.json is regenerated from the fresh passes
        if not (str(st.get("state", "")).startswith("B3_PAIR_s43") or str(st.get("state", "")).startswith("R1B_")):
            raise SystemExit(f"B4 final passes require both seed pairs verified (state B3_PAIR_s43_VERIFIED), found {st.get('state')!r}")
        if str(st.get("state", "")).startswith("R1B_"):
            X.ledger_add("note", stage="B4-final-rescoring", reason="deterministic re-scoring after a diagnostic-output fix (per-arm neighbourhood SSE kept); paired/close re-run afterwards", seed=a.seed, state=st.get("state"))
        if not a.limit:
            X.check_gpu_budget(1800)
        out = final(a.seed, a.workers, a.limit)
        print("FINAL", json.dumps({"seed": a.seed, "score": out["score"], "t2m": out["t2m_rmse"], "selected_reproduced": out["selected_records_reproduced_bitwise"], "gpu_seconds": out["gpu_seconds"]}), flush=True)
        return 0 if all(out["selected_records_reproduced_bitwise"].values()) else 1
    if a.phase == "paired":
        out = paired(); print("PAIRED", json.dumps({"J": out["J"], "gains": out["gains_pct"], "mean": out["mean_gain_pct"], "ci95": {k: out["bootstrap_main"][k] for k in ("REAL_vs_META", "REAL_vs_NC")}, "holm": out["holm_p"], "protections_hard": {k: v["hard_ok"] for k, v in out["protections"].items()}}, default=str)[:4000]); return 0
    d = close(); print("DECISION", json.dumps({"verdict": d["verdict"], "criteria": d["criteria"], "heldout": d["heldout"]["direction"]}, default=str)); return 0


if __name__ == "__main__":
    sys.exit(main())
