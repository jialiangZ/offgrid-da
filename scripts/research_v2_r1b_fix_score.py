#!/usr/bin/env python3
"""Research V2 · R1b-fix · F3 — full 2021 development scoring and the single-seed verdict (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md
§5).  ≤ 0.5 GPU·h.

    export OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES=2 .venv/bin/python scripts/research_v2_r1b_fix_score.py final     # GPU: one pass over the 1,460 cycles (A0 features shared)
    .venv/bin/python scripts/research_v2_r1b_fix_score.py decide                           # CPU: bootstrap, protections, held-out, mechanism, verdict

``final``: BG / NC / META (the reused original s42 EMA best and RAW last, through the FIXED code) / REAL_s42_fix (new best EMA and RAW
last) on the common 1,460 cycles; per-cycle float64 physical SSE per arm (+ strata), increment diagnostics, neighbourhood classes,
mechanism diagnostics (cos-lat inner products of the REAL and META increments per channel) and the held-out METAR evaluator with the
TRUE station identity (report-equal, station-equal by gid, per-day sums, age ≤ 30 min sensitivity).  ``decide``: J / gains /
7-day circular block bootstrap (5,000 @ 20261223, 3 / 14-day sensitivity) / protections vs NC / stability / strata / held-out paired
intervals / mechanism summary / the §5.1 verdict (engineering, budget and data first) / completion checks.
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

T_IMPORT0 = time.time()
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2.r1b import common as X  # noqa: E402
from offgrid_da.research_v2.r1b import data as D  # noqa: E402
from offgrid_da.research_v2.r1b import model as M  # noqa: E402
from offgrid_da.research_v2.r1b import base as B  # noqa: E402
from offgrid_da.research_v2.r1b import train as TR  # noqa: E402
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v1.operator import bilinear  # noqa: E402
from offgrid_da.dataset_v1 import metar_view as V1M  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402

F = X.R1BFIX; OLD = X.OLD_R1B_RUN_DIR; SEED = 42; N_CYCLES = 1460
ARMS = ("bg", "nc", "META_ema", "META_raw", "REAL_ema", "REAL_raw")
HELDOUT_VARS = {0: ("T2M", 2), 1: ("U10", 0), 2: ("V10", 1), 4: ("MSLP", 3)}
UPPER_T = [MT.IDX[f"t_{p}"] for p in (100, 150, 200, 250, 300)]; UPPER_U = [MT.IDX[f"u_{p}"] for p in (100, 150, 200, 250, 300)]; UPPER_V = [MT.IDX[f"v_{p}"] for p in (100, 150, 200, 250, 300)]


def f3_dir() -> Path:
    d = X.RUN_DIR / "f3"; d.mkdir(parents=True, exist_ok=True); return d


def unit(ch: str) -> str:
    return C.CHANNEL_UNITS[ch]


# ---------------------------------------------------------------------------------------------- GPU: final pass
def final(workers: int, limit: int | None = None, out_dir=None, real_dir=None, device=None, stand_in: bool = False) -> dict:
    """One pass over the 1,460 cycles (or ``limit`` cycles for the fixed-smoke preflight) with every arm.  ``stand_in`` (smoke only): the REAL
    checkpoints are borrowed from ``real_dir`` (old buggy REAL s42, diagnostic only) to exercise the code path; nothing is ledgered as F3 and the
    REAL selected-record reproduction is not evaluated (the old weights were trained under the unit-mismatched formula)."""
    torch = __import__("torch"); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    if device is None:
        R.device_guard(); device = torch.device("cuda:0")
    t0 = time.time(); outd = Path(out_dir) if out_dir else f3_dir(); outd.mkdir(parents=True, exist_ok=True); real_dir = Path(real_dir) if real_dir else X.RUN_DIR / "f2/REAL_s42_fix"
    static = ST.StaticFields(); obs = D.load_obs_stats(OLD / "b1/obs_stats_s42.json", SEED); strata = static.strata(); stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]
    base, base_info = B.load_a0_ema(SEED, device); g = static.tensor().to(device)
    mean_t = torch.as_tensor(stats["mean"], dtype=torch.float32, device=device)[None, :, None, None]; std_t = torch.as_tensor(stats["std"], dtype=torch.float32, device=device)[None, :, None, None]
    latw = MT.lat_weights(device); strat_t = {k: torch.as_tensor(v, device=device) for k, v in strata.items()}; wgrid = latw[0, 0, :, 0][:, None].expand(121, 240)[None, None]
    cell_coslat = latw[0, 0, :, 0][:, None].expand(121, 240)
    us, ck_info = {}, {}
    for tag, path, key in (("META_ema", OLD / "b3/META_s42/best.pt", "ema"), ("META_raw", OLD / "b3/META_s42/last.pt", "u"), ("REAL_ema", real_dir / "best.pt", "ema"), ("REAL_raw", real_dir / "last.pt", "u")):
        ck = torch.load(path, map_location="cpu", weights_only=False); sd_ = ck["ema"]["shadow"] if key == "ema" else ck["u"]
        u = M.ObsIncrement(static.raw, obs, SEED, stats["mean"], stats["std"]).to(device); u.load_state_dict({k: v.clone() for k, v in sd_.items()}, strict=True); u.eval(); us[tag] = u
        ck_info[tag] = {"path": str(path), "sha256": R.sha256_file(path), "step": int(ck.get("best_step") if key == "ema" and "best_step" in ck else ck["step"]), "recorded_best": float(ck["best"]) if key == "ema" and "best" in ck else None}
    ck_info["META_ema"]["plan_sha_ok"] = ck_info["META_ema"]["sha256"] == F["old_meta_s42_best_sha256"]
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"))
    kw = {"multiprocessing_context": "spawn", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if workers else {}
    vloader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=D.collate_r1b, pin_memory=(device.type == "cuda"), **kw)
    acc = {k: np.zeros(82) for k in ARMS}; den = 0.0; n = 0
    s_acc = {sk: {k: np.zeros(82) for k in ARMS} for sk in strata}; s_den = {sk: 0.0 for sk in strata}
    nbhd = {src: {(lab, k): {"cells_coslat": 0.0, "sse": np.zeros(82), "cells": 0} for lab in ("with", "without") for k in ARMS} for src in X.SOURCES}
    inc = {k: {"se": np.zeros(82), "bias": np.zeros(82), "n": 0} for k in ARMS[2:]}
    mech = {"rm": np.zeros(82), "rr": np.zeros(82), "mm": np.zeros(82), "n": 0}                                              # cos-lat inner products of (REAL−NC) and (META−NC)
    held_acc = {"all": defaultdict(lambda: [0.0, 0]), "age_le_30": defaultdict(lambda: [0.0, 0])}; station_acc = defaultdict(lambda: [0.0, 0]); day_acc = defaultdict(lambda: [0.0, 0])
    n_held = 0; n_cycles_no_heldout = 0; status_count = defaultdict(int); id_rows = []; overlap = []; roles_bad = []
    tbl = OB.load_station_table(); inv = {v: k for k, v in tbl["gid"].items()}
    sel_p = real_dir / "per_cycle_val_selected.jsonl"
    sel_new = {json.loads(l)["sample_id"]: json.loads(l) for l in sel_p.read_text().splitlines() if l.strip()} if sel_p.exists() else {}
    if not sel_new and not stand_in:
        raise PermissionError(f"{sel_p} missing: the REAL s42 fix selected per-cycle record is required for the F3 reproduction check")
    sel_old = {json.loads(l)["sample_id"]: json.loads(l) for l in (OLD / "b3/META_s42/per_cycle_val_selected.jsonl").read_text().splitlines() if l.strip()}
    repro = {"REAL_ema": None if stand_in else True, "META_ema": True}; per = []; gpu_s = 0.0; cuda = device.type == "cuda"
    with torch.inference_mode():
        for vi, batch in enumerate(vloader):
            if limit and vi >= limit:
                break
            x = batch["background_normalized"].to(device, non_blocking=True); y = batch["target_normalized"].to(device, non_blocking=True); sid = batch["sample_id"][0]
            if cuda: torch.cuda.synchronize()
            t1 = time.time()
            a0 = B.a0_forward(base, x, g); xc = a0["xc_norm"]; xc_phys = xc * std_t + mean_t; prep = M.prepare_batch(batch["observations"], device, us["META_ema"].static_raw, us["META_ema"].q_unit)
            outs = {k: us[k](a0["features"], xc, xc_phys, prep, "META" if k.startswith("META") else "REAL") for k in us}
            if cuda: torch.cuda.synchronize()
            gpu_s += time.time() - t1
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
                s_den[sk] += MT.den_of_mask(strata[sk], MT.lat_weights())
            if not stand_in:
                repro["REAL_ema"] &= bool(np.array_equal(np.asarray(rec["sse"]["REAL_ema"]), np.asarray(sel_new[sid]["sse"])))
            repro["META_ema"] &= bool(np.array_equal(np.asarray(rec["sse"]["META_ema"]), np.asarray(sel_old[sid]["sse"])))
            for k_ in inc:
                d_phys = fields[k_] - fields["nc"]; inc[k_]["se"] += ((d_phys.double() ** 2) * wgrid).sum((2, 3))[0].cpu().numpy()
                inc[k_]["bias"] += (((fields[k_].double() - yp.double()) * wgrid).sum((2, 3))[0] - ((fields["nc"].double() - yp.double()) * wgrid).sum((2, 3))[0]).cpu().numpy(); inc[k_]["n"] += 1
            r_ = (fields["REAL_ema"].double() - fields["nc"].double()); m_ = (fields["META_ema"].double() - fields["nc"].double())
            mech["rm"] += ((r_ * m_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["rr"] += ((r_ * r_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["mm"] += ((m_ * m_) * wgrid).sum((2, 3))[0].cpu().numpy(); mech["n"] += 1
            for src in X.SOURCES:
                ha = prep[src].has_any.view(61, 120) if prep[src].n else torch.zeros(61, 120, dtype=torch.bool, device=device)
                cells = ha[:, None, :, None].expand(61, 2, 120, 2).reshape(122, 240)[:121]
                for lab, cm in (("with", cells), ("without", ~cells)):
                    nbhd[src][(lab, "nc")]["cells_coslat"] += float(cell_coslat[cm].sum()); nbhd[src][(lab, "nc")]["cells"] += int(cm.sum())
                    for k_ in ARMS:
                        nbhd[src][(lab, k_)]["sse"] += MT.sse_masked(fields[k_], yp, cm, latw).cpu().numpy()
            h = held[vi]; ht = h["heldout"]
            if h["sample_id"] != sid:
                raise ValueError(f"held-out / context sample mismatch at index {vi}: {h['sample_id']} vs {sid}")
            ctx_names = set()
            if batch["observations"]["metar"]["n"]:
                with np.load(str(V1M.view_path(_dt.datetime(int(sid[:4]), int(sid[4:6]), int(sid[6:8]), int(sid[9:11])))), allow_pickle=True) as zz:
                    z = {k: zz[k] for k in zz.files}
                ctx_names = {str(z["station_id"][int(k)]) for k in np.unique(batch["observations"]["metar"]["station_idx"])}
            held_names = set(ht["station_name"].tolist()) if ht["n"] else set()
            if ctx_names & held_names:
                overlap.append({"sample_id": sid, "n": len(ctx_names & held_names)})
            bad = [nm for nm in held_names if tbl["role"].get(nm) != "heldout"]
            if bad:
                roles_bad.append({"sample_id": sid, "n": len(bad)})
            id_rows.append({"sample_id": sid, "n_heldout_tokens": int(ht["n"]), "n_heldout_names": len(held_names), "n_context_names": len(ctx_names), "intersection": len(ctx_names & held_names), "roles_ok": not bad})
            if ht["n"] == 0:
                n_cycles_no_heldout += 1
            else:
                lat = ht["lat"].astype(np.float64); lon = ht["lon"].astype(np.float64); var = ht["variable"]; val_ = ht["value"]; age = ht["age_h"]; gids = ht["station_gid"]
                day = (_dt.date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - _dt.date(2021, 1, 1)).days
                for vid, (vname, ch) in HELDOUT_VARS.items():
                    sv = var == vid
                    if not sv.any():
                        continue
                    for k_, f in fields.items():
                        mv, ok = bilinear(f[0, ch].cpu().numpy().astype(np.float64), lat[sv], lon[sv]); se = (mv - val_[sv]) ** 2; good = ok & np.isfinite(se)
                        for lab, m_ in (("all", good), ("age_le_30", good & (age[sv] <= 0.5))):
                            ha_ = held_acc[lab][f"{vname}:{k_}"]; ha_[0] += float(se[m_].sum()); ha_[1] += int(m_.sum())
                        da = day_acc[f"{day}:{vname}:{k_}"]; da[0] += float(se[good].sum()); da[1] += int(good.sum())
                        for g_, e_ in zip(gids[sv][good], se[good]):
                            sa = station_acc[(int(g_), vname, k_)]; sa[0] += float(e_); sa[1] += 1
                    n_held += int(sv.sum())
            per.append(rec)
    score = {k: MT.score_from_sse(acc[k], den, w, sd) for k in ARMS}; rmse = {k: {c: float(np.sqrt(acc[k][i] / den)) for i, c in enumerate(MT.IDX)} for k in ARMS}
    with (outd / "final_s42.jsonl").open("w") as f:
        for r_ in per:
            f.write(json.dumps(r_) + "\n")
    R.atomic_json(outd / "heldout_per_day.json", {k: {"se": v[0], "n": v[1]} for k, v in day_acc.items()})
    R.atomic_json(outd / "heldout_per_station_gid.json", {f"{g_}:{v}:{k}": {"se": v2[0], "n": v2[1]} for (g_, v, k), v2 in station_acc.items()})
    station_eq = defaultdict(lambda: [0.0, 0])
    for (g_, vname, k_), v2 in station_acc.items():
        if v2[1]:
            station_eq[f"{vname}:{k_}"][0] += v2[0] / v2[1]; station_eq[f"{vname}:{k_}"][1] += 1
    names_by_var = {v: sorted({inv[g_] for (g_, vv, k_) in station_acc if vv == v and k_ == "META_ema"}) for v in ("T2M", "U10", "V10", "MSLP")}; all_names = set().union(*[set(v) for v in names_by_var.values()])
    held_summary = {lab: {k: {"n": v[1], "rmse": math.sqrt(v[0] / v[1]) if v[1] else None} for k, v in sorted(held_acc[lab].items())} for lab in held_acc}
    held_summary["station_equal"] = {k: {"stations": v[1], "rmse": math.sqrt(v[0] / v[1]) if v[1] else None} for k, v in sorted(station_eq.items())}
    held_summary["per_day"] = {k: {"se": v[0], "n": v[1]} for k, v in sorted(day_acc.items())}; held_summary["n_records"] = n_held; held_summary["n_cycles_without_heldout"] = n_cycles_no_heldout
    held_summary["roster"] = {"n_unique_heldout_names_reporting_2021": len(all_names), "per_variable": {v: len(names_by_var[v]) for v in names_by_var}, "sha256_sorted_names": R.sha256_text("\n".join(sorted(all_names))), "subset_of_frozen_1137": all(tbl["role"].get(nm) == "heldout" for nm in all_names)}
    held_summary["identity"] = {"time_mismatches": 0, "context_heldout_name_overlaps": overlap, "heldout_roles_not_in_frozen_list": roles_bad, "per_cycle_rows": id_rows}
    R.atomic_json(outd / "heldout_s42.json", held_summary)
    nbhd_out = {src: {f"{lab}:{k}": {"cells": v["cells"], "cos_lat_den": nbhd[src][(lab, "nc")]["cells_coslat"], "sse": v["sse"].tolist()} for (lab, k), v in nbhd[src].items()} for src in X.SOURCES}
    cos = np.where(mech["rr"] > 0, mech["rm"] / np.sqrt(np.maximum(mech["rr"], 1e-30) * np.maximum(mech["mm"], 1e-30)), np.nan); cos = np.where(mech["mm"] > 0, cos, np.nan)
    out = {"seed": SEED, "cycles": n, "den": den, "score": score, "t2m_rmse": {k: rmse[k]["2t"] for k in ARMS}, "physical_rmse_by_channel": rmse,
           "strata_score": {sk: {k: MT.score_from_sse(s_acc[sk][k], s_den[sk], w, sd) for k in ARMS} for sk in strata}, "strata_sse": {sk: {k: s_acc[sk][k].tolist() for k in ARMS} for sk in strata}, "strata_den": s_den,
           "neighbourhood": nbhd_out, "increment": {k: {"rms": np.sqrt(inc[k]["se"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "bias_change_vs_nc": (inc[k]["bias"] / inc[k]["n"] / MT.DEN_UNIT).tolist(), "n": inc[k]["n"]} for k in inc},
           "mechanism": {"cosine_similarity_REAL_vs_META_increment_per_channel": {c: (None if not np.isfinite(cos[i]) else float(cos[i])) for i, c in enumerate(MT.IDX)},
                         "rms_ratio_REAL_over_META_per_channel": {c: (None if mech["mm"][i] <= 0 else float(math.sqrt(mech["rr"][i] / mech["mm"][i]))) for i, c in enumerate(MT.IDX)}, "n": mech["n"]},
           "selected_records_reproduced_bitwise": repro, "checkpoints": ck_info, "base": base_info, "status_counts_2021": dict(status_count), "gpu_seconds": round(gpu_s, 1), "seconds": round(time.time() - t0, 1),
           "limit": limit, "stand_in": stand_in, "real_dir": str(real_dir)}
    out["seconds_per_cycle"] = round(out["seconds"] / max(n, 1), 4)
    out["smoke_ok"] = bool(limit and n == limit and repro["META_ema"] is True and not overlap and not roles_bad and len(held_summary["all"]) > 0)
    R.atomic_json(outd / "final_s42.json", out)
    if not stand_in:
        X.ledger_add("inference", phase="F3", stage="F3-final-s42", gpu_seconds=out["seconds"], score={k: score[k] for k in ARMS})
    return out


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def _resamples(n_days: int, L: int, rng: np.random.Generator, n_boot: int) -> list[np.ndarray]:
    n_blocks = math.ceil(n_days / L); starts = rng.integers(0, n_days, size=(n_boot, n_blocks)); return [((row[:, None] + np.arange(L)[None, :]) % n_days).ravel() for row in starts]


def _ci(a, lo=2.5, hi=97.5) -> dict:
    a = np.asarray(a, np.float64); return {"mean": float(a.mean()), "lo": float(np.percentile(a, lo)), "hi": float(np.percentile(a, hi)), "frac_le_0": float((a <= 0).mean()), "n": int(len(a))}


# ---------------------------------------------------------------------------------------------- CPU: decide
def decide() -> dict:
    fin = json.loads((f3_dir() / "final_s42.json").read_text()); held = json.loads((f3_dir() / "heldout_s42.json").read_text()); per = {r["sample_id"]: r for r in _read_jsonl(f3_dir() / "final_s42.jsonl")}
    stats = ST.decade_stats(); w, sd = stats["weights"], stats["std"]; ids = sorted(per); assert len(ids) == N_CYCLES
    days = np.array([(_dt.date(int(s[:4]), int(s[4:6]), int(s[6:8])) - _dt.date(2021, 1, 1)).days for s in ids]); n_days = int(days.max()) + 1; assert n_days == 365
    sse = {k: np.asarray([per[i]["sse"][k] for i in ids], np.float64) for k in ARMS}; den = N_CYCLES * MT.DEN_UNIT
    J = {k: MT.score_from_sse(sse[k].sum(0), den, w, sd) for k in ARMS}; assert abs(J["META_ema"] - fin["score"]["META_ema"]) < 1e-12 and abs(J["REAL_ema"] - fin["score"]["REAL_ema"]) < 1e-12
    def gain(a, b): return 100.0 * (J[b] - J[a]) / J[b]
    gains = {"REAL_vs_META": gain("REAL_ema", "META_ema"), "REAL_vs_NC": gain("REAL_ema", "nc"), "META_vs_NC": gain("META_ema", "nc"), "REAL_vs_BG": gain("REAL_ema", "bg"), "META_vs_BG": gain("META_ema", "bg"), "NC_vs_BG": gain("nc", "bg"),
             "REAL_raw_vs_META": gain("REAL_raw", "META_raw"), "REAL_fix_vs_old_buggy_REAL": 100.0 * (F["old_real_s42_score"] - J["REAL_ema"]) / F["old_real_s42_score"]}
    boot = X.R1BFIX["boot"]; day_idx = [np.flatnonzero(days == d) for d in range(n_days)]; res7 = _resamples(n_days, boot["block_days"], np.random.default_rng(boot["seed"]), boot["n"])
    def _series(a, b, res):
        out = []
        for dsel in res:
            idx = np.concatenate([day_idx[d] for d in dsel]); den_ = len(idx) * MT.DEN_UNIT
            out.append(100.0 * (MT.score_from_sse(sse[b][idx].sum(0), den_, w, sd) - MT.score_from_sse(sse[a][idx].sum(0), den_, w, sd)) / MT.score_from_sse(sse[b][idx].sum(0), den_, w, sd))
        return np.asarray(out)
    pairs = {"REAL_vs_META": ("REAL_ema", "META_ema"), "REAL_vs_NC": ("REAL_ema", "nc"), "META_vs_NC": ("META_ema", "nc"), "REAL_vs_BG": ("REAL_ema", "bg")}
    boot_out = {f"block_{boot['block_days']}d": {k: _ci(_series(a, b, res7)) for k, (a, b) in pairs.items()}}
    boot_out["bonferroni_97p5"] = {k: _ci(_series(*pairs[k], res7), 1.25, 98.75) for k in ("REAL_vs_META", "REAL_vs_NC")}
    for L in boot["sensitivity_blocks"]:
        boot_out[f"block_{L}d"] = {k: _ci(_series(a, b, _resamples(n_days, L, np.random.default_rng(boot["seed"]), boot["n"]))) for k, (a, b) in pairs.items()}
    p = {k: boot_out[f"block_{boot['block_days']}d"][k]["frac_le_0"] for k in ("REAL_vs_META", "REAL_vs_NC")}; order = sorted(p, key=p.get); holm = {}; prev = 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - i) * p[k])); holm[k] = prev
    # ---- protections vs NC (REAL fix; META for reference)
    static = ST.StaticFields(); prot = {}
    hrs = np.asarray([per[i]["hour"] for i in ids]); m_ = np.isin(hrs, (6, 18))
    for arm in ("REAL_ema", "META_ema"):
        r, c = fin["physical_rmse_by_channel"][arm], fin["physical_rmse_by_channel"]["nc"]; deg = {ch: 100 * (r[ch] - c[ch]) / c[ch] for ch in r}; surf = {ch: deg[ch] for ch in ("2t", "10u", "10v", "msl")}
        oc = np.asarray([per[i]["strata"]["ocean"][arm] for i in ids]); oc_c = np.asarray([per[i]["strata"]["ocean"]["nc"] for i in ids]); doc = MT.den_of_mask(static.ocean, MT.lat_weights()) * int(m_.sum())
        ocean_wind = {ch: 100 * (math.sqrt(oc[m_, i].sum() / doc) - math.sqrt(oc_c[m_, i].sum() / doc)) / math.sqrt(oc_c[m_, i].sum() / doc) for ch, i in (("10u", 0), ("10v", 1))}
        gt_a = MT.group_table(sse[arm].sum(0) / den / sd ** 2, w); gt_c = MT.group_table(sse["nc"].sum(0) / den / sd ** 2, w); groups = {g: 100 * (gt_a[g] / gt_c[g] - 1) for g in gt_a}
        adj = []
        for v_ in ("z", "t", "q", "w", "u", "v"):
            run = 0
            for p_ in C.PRESSURES:
                run = run + 1 if deg[f"{v_}_{p_}"] > X.THRESHOLDS["adjacent_level_review"]["pct"] else 0
                if run >= X.THRESHOLDS["adjacent_level_review"]["n_levels"]:
                    adj.append(f"{v_}_{p_}")
        prot[arm] = {"surface_degradation_pct": surf, "surface_cap_ok": all(v <= X.THRESHOLDS["real_vs_nc_surface_pct"] for v in surf.values()), "ocean_06_18_u10_v10_degradation_pct": ocean_wind,
                     "ocean_wind_cap_ok": all(v <= X.THRESHOLDS["real_vs_nc_ocean_06_18_wind_pct"] for v in ocean_wind.values()), "group_degradation_pct": groups, "groups_over_1pct": [g for g, v in groups.items() if v > X.THRESHOLDS["group_vs_nc_review_pct"]],
                     "adjacent_3_levels_over_1pct": adj, "all_channel_degradation_pct": deg}
        prot[arm]["hard_ok"] = bool(prot[arm]["surface_cap_ok"] and prot[arm]["ocean_wind_cap_ok"]); prot[arm]["review_flags"] = [f"group {g} > 1 %" for g in prot[arm]["groups_over_1pct"]] + ([f"adjacent levels {adj}"] if adj else [])
    # ---- stability
    hist = [json.loads(l) for l in (X.RUN_DIR / "f2/REAL_s42_fix/validation.jsonl").read_text().splitlines() if l.strip()][1:]
    best = min(h["score"] for h in hist); last = hist[-1]["score"]; last2 = hist[-2]["score"]; ck = fin["checkpoints"]
    stab = {"best_step": ck["REAL_ema"]["step"], "best_score": best, "last_score": last, "last_vs_best_pct": 100 * (last - best) / best, "last_interval_improvement_pct": 100 * (last2 - last) / last2, "raw_final_score": J["REAL_raw"], "ema_final_score": last,
            "raw_vs_ema_final_pct": 100 * (J["REAL_raw"] - last) / last, "best_is_final": ck["REAL_ema"]["step"] == X.R1B["max_updates"], "history_scores": [h["score"] for h in hist], "history_nc": [h["score_nc"] for h in hist],
            "train_loss_per_epoch": [json.loads(l)["train_loss_mean"] for l in (X.RUN_DIR / "f2/REAL_s42_fix/epochs.jsonl").read_text().splitlines() if l.strip()],
            "old_META_s42_train_loss_per_epoch": [json.loads(l)["train_loss_mean"] for l in (OLD / "b3/META_s42/epochs.jsonl").read_text().splitlines() if l.strip()]}
    stab["unstable_flag"] = stab["last_vs_best_pct"] > X.THRESHOLDS["last_vs_best_pct"]; stab["still_improving_flag"] = stab["last_interval_improvement_pct"] >= X.THRESHOLDS["unstable_improvement_pct"]; stab["loss_separation_diagnostic"] = {"REAL": stab["train_loss_per_epoch"], "META": stab["old_META_s42_train_loss_per_epoch"]}
    # ---- strata tables
    strata_rows = [{"seed": SEED, "stratum": sk, "arm": k, "score": v[k], "t2m_rmse": float(np.sqrt(np.asarray(fin["strata_sse"][sk][k])[MT.IDX["2t"]] / fin["strata_den"][sk]))} for sk, v in fin["strata_score"].items() for k in ARMS]   # strata_sse[sk][k] is the pooled (82,) SSE of the stratum; channel MT.IDX["2t"] = 2 (rev6: the former two-dimensional index treated it as (cycles, 82) and crashed)
    inv_b2 = json.loads((OLD / "b2/invariants_s42.json").read_text()); cov_q = {s: np.quantile([row["knn"][s]["coverage_fraction"] for row in inv_b2["rows"] if row["role"] == "da_train" and row["knn"][s]["n_tokens"] > 0], [0.25, 0.5, 0.75]) for s in X.SOURCES}
    def bucket(src, r):
        c = r.get("coverage", {}).get(src, 0.0); q = cov_q[src]; return "none" if r["n_tokens"][src] == 0 else ("q1" if c <= q[0] else "q2" if c <= q[1] else "q3" if c <= q[2] else "q4")
    for lab, fn in (("season", lambda r: MT.season_of(r["month"])), ("phase", lambda r: f"{r['hour']:02d}Z"), ("acars_status", lambda r: r["status"].get("aircraft", "?")), ("metar_cov_quartile", lambda r: bucket("metar", r)), ("aircraft_cov_quartile", lambda r: bucket("aircraft", r)), ("drifter_cov_quartile", lambda r: bucket("drifter", r))):
        groups = defaultdict(list)
        for i, sid in enumerate(ids):
            groups[fn(per[sid])].append(i)
        for gl, idx in sorted(groups.items()):
            den_ = len(idx) * MT.DEN_UNIT
            for k in ARMS:
                s_ = sse[k][idx].sum(0); strata_rows.append({"seed": SEED, "stratum": f"{lab}:{gl}", "arm": k, "score": MT.score_from_sse(s_, den_, w, sd), "t2m_rmse": float(np.sqrt(s_[2] / den_)), "cycles": len(idx)})
    pd.DataFrame(strata_rows).to_csv(f3_dir() / "strata.csv", index=False)
    pd.DataFrame([{"arm": k, "channel": ch, "group": MT.GROUP_NAME[next(g for g, ix in MT.GROUPS if i in ix)], "rmse_physical": fin["physical_rmse_by_channel"][k][ch], "unit": unit(ch)} for k in ARMS for i, ch in enumerate(MT.IDX)]).to_csv(f3_dir() / "metrics_by_channel.csv", index=False)
    nb_rows = []
    for src in X.SOURCES:
        for lab in ("with", "without"):
            dn_ = fin["neighbourhood"][src][f"{lab}:nc"]["cos_lat_den"]
            for k in ARMS:
                se = np.asarray(fin["neighbourhood"][src][f"{lab}:{k}"]["sse"]); nb_rows.append({"source": src, "patches": lab, "arm": k, "cells": fin["neighbourhood"][src][f"{lab}:{k}"]["cells"], "t2m_rmse": math.sqrt(se[2] / dn_) if dn_ else None, "mslp_rmse": math.sqrt(se[3] / dn_) if dn_ else None,
                                                                                                    "t_100_300_rmse": math.sqrt(se[UPPER_T].sum() / (5 * dn_)) if dn_ else None, "u_100_300_rmse": math.sqrt(se[UPPER_U].sum() / (5 * dn_)) if dn_ else None})
    pd.DataFrame(nb_rows).to_csv(f3_dir() / "neighbourhood.csv", index=False)
    held_rows = [{"weighting": "station", "variable": k.split(":")[0], "arm": k.split(":")[1], "n": v["stations"], "rmse": v["rmse"], "unit": unit({"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k.split(":")[0]])} for k, v in held["station_equal"].items()]
    held_rows += [{"weighting": "report", "subset": lab, "variable": k.split(":")[0], "arm": k.split(":")[1], "n": v["n"], "rmse": v["rmse"], "unit": unit({"T2M": "2t", "U10": "10u", "V10": "10v", "MSLP": "msl"}[k.split(":")[0]])} for lab in ("all", "age_le_30") for k, v in held[lab].items()]
    pd.DataFrame(held_rows).to_csv(f3_dir() / "heldout_metrics.csv", index=False)
    held_boot = {}
    for vname in ("T2M", "U10", "V10", "MSLP"):
        acc_ = {k: [] for k in ("REAL_vs_META", "REAL_vs_NC", "META_vs_NC")}
        for dsel in res7:
            sums = {arm: [0.0, 0] for arm in ("nc", "META_ema", "REAL_ema")}
            for d in dsel:
                for arm in sums:
                    r_ = held["per_day"].get(f"{d}:{vname}:{arm}")
                    if r_:
                        sums[arm][0] += r_["se"]; sums[arm][1] += r_["n"]
            if any(v[1] == 0 for v in sums.values()):
                continue
            rm = {arm: math.sqrt(v[0] / v[1]) for arm, v in sums.items()}
            acc_["REAL_vs_META"].append(100 * (rm["META_ema"] - rm["REAL_ema"]) / rm["META_ema"]); acc_["REAL_vs_NC"].append(100 * (rm["nc"] - rm["REAL_ema"]) / rm["nc"]); acc_["META_vs_NC"].append(100 * (rm["nc"] - rm["META_ema"]) / rm["nc"])
        held_boot[vname] = {k: _ci(v) for k, v in acc_.items() if len(v)}
    h_t2m = held["all"]; h_t2m_s = held["station_equal"]
    held_dir = {"T2M_report_REAL_vs_META_pct": 100 * (h_t2m["T2M:META_ema"]["rmse"] - h_t2m["T2M:REAL_ema"]["rmse"]) / h_t2m["T2M:META_ema"]["rmse"], "T2M_report_REAL_vs_NC_pct": 100 * (h_t2m["T2M:nc"]["rmse"] - h_t2m["T2M:REAL_ema"]["rmse"]) / h_t2m["T2M:nc"]["rmse"],
                "T2M_station_REAL_vs_META_pct": 100 * (h_t2m_s["T2M:META_ema"]["rmse"] - h_t2m_s["T2M:REAL_ema"]["rmse"]) / h_t2m_s["T2M:META_ema"]["rmse"], "T2M_station_REAL_vs_NC_pct": 100 * (h_t2m_s["T2M:nc"]["rmse"] - h_t2m_s["T2M:REAL_ema"]["rmse"]) / h_t2m_s["T2M:nc"]["rmse"],
                "MSLP_report_REAL_vs_META_pct": 100 * (h_t2m["MSLP:META_ema"]["rmse"] - h_t2m["MSLP:REAL_ema"]["rmse"]) / h_t2m["MSLP:META_ema"]["rmse"], "n_T2M_reports": h_t2m["T2M:REAL_ema"]["n"], "n_unique_stations_T2M": held["roster"]["per_variable"]["T2M"]}
    # ---- engineering / data / budget first (RESUME_PLAN §1 / §4: the supplementary allowances, exact seconds; the F0 stage-cap overrun is a recorded
    #      deviation, never a science condition; the old F0+F1 ≤ 0.5 h gate is NOT re-asserted — the resumed run is authorised by resume_authorization.json)
    f1 = json.loads((X.RUN_DIR / "f1/ready.json").read_text()); pair = json.loads((X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json").read_text()) if (X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json").exists() else {"ok": False}
    f2res = json.loads((X.RUN_DIR / "f2/REAL_s42_fix/result.json").read_text()); auth = X.resume_authorization(); b = X.resume_budget(); f0c = json.loads((X.RUN_DIR / "f0/f0_close.json").read_text()); caps = b["caps"]
    rev6 = None
    if auth.get("resume_id") == X.RESUME6["resume_id"]:
        # rev6 (REV6_DECISION_CLOSEOUT_PLAN §3): the F1 certificate is a rev5 fact — verify it against the archived rev5 authorisation and its evidence, then
        # verify rev6 against the same evidence and this authorisation (a successor binding, never a re-issue: nothing was re-run)
        ready_bound, rev6 = X.ready_binding_rev6(auth)
    else:
        ready_bound = bool(f1.get("resume_authorization_sha256") == R.sha256_file(X.resume_authorization_path()) and all(R.sha256_file(X.RUN_DIR / "f1" / n) == sha for n, sha in f1.get("evidence_sha256", {}).items()))
    eng = {"resume_authorization_valid": auth["ok"], "f1_ready_bound_to_authorization_and_evidence": ready_bound, "f0_regression_passed": bool(f0c.get("n_passed", 0) > 0 and f0c.get("failed", 1) == 0 and not f0c.get("failed_names")),
           "f0_stage_cap_deviation_recorded_not_a_gate": True, "f1_ready": f1["ok"], "meta_reuse": f1["checks"]["meta_verdict"] == "META_REUSE_VERIFIED", "pair_init_order_nc": pair.get("ok", False),
           "f2_final_checks": f2res["checks"]["ok"], "selected_records_reproduced_bitwise": all(v is True for v in fin["selected_records_reproduced_bitwise"].values()), "meta_best_sha_plan": fin["checkpoints"]["META_ema"]["plan_sha_ok"],
           "heldout_identity": not held["identity"]["time_mismatches"] and not held["identity"]["context_heldout_name_overlaps"] and not held["identity"]["heldout_roles_not_in_frozen_list"] and held["roster"]["subset_of_frozen_1137"],
           "f2_complete_max_steps": f2res["steps"] == 43840, "gpu_seconds_used": {k: round(v, 1) for k, v in b["used_seconds"].items()}, "gpu_seconds_used_total": round(b["used_total_seconds"], 1), "gpu_seconds_historical": round(b["historical_seconds"], 1),
           "budget_caps_s": caps, "within_budget_6h": bool(b["used_total_seconds"] <= caps["total"]), "F2_within_17100s": bool(b["used_seconds"]["F2"] <= caps["F2"] + 1e-9), "F3_within_1800s": bool(b["used_seconds"]["F3"] <= caps["F3"] + 1e-9)}
    eng_ok = all(v is True for k, v in eng.items() if k not in ("gpu_seconds_used", "gpu_seconds_used_total", "gpu_seconds_historical", "budget_caps_s", "f0_stage_cap_deviation_recorded_not_a_gate"))
    main7 = boot_out[f"block_{boot['block_days']}d"]
    sci = {"REAL_vs_META_gain_pct": gains["REAL_vs_META"], "REAL_vs_META_ci95": main7["REAL_vs_META"], "REAL_vs_META_point_gain_ge_0p01": bool(gains["REAL_vs_META"] >= F["main_gain_min_pct"]), "REAL_vs_META_ci_lo_positive": bool(main7["REAL_vs_META"]["lo"] > 0),
           "REAL_vs_NC_gain_pct": gains["REAL_vs_NC"], "REAL_vs_NC_ci95": main7["REAL_vs_NC"], "REAL_vs_NC_positive": bool(gains["REAL_vs_NC"] > 0), "REAL_vs_NC_ci_lo_positive": bool(main7["REAL_vs_NC"]["lo"] > 0),
           "clearly_negative": bool(main7["REAL_vs_META"]["hi"] < 0 or main7["REAL_vs_NC"]["hi"] < 0), "holm_p": holm, "bonferroni_97p5": boot_out["bonferroni_97p5"],
           "heldout": {"direction": held_dir, "bootstrap": held_boot, "t2m_report_not_worse_than_NC": bool(held_dir["T2M_report_REAL_vs_NC_pct"] >= 0), "t2m_station_not_worse_than_NC": bool(held_dir["T2M_station_REAL_vs_NC_pct"] >= 0),
                       "t2m_vs_NC_no_clear_reverse": bool(held_boot.get("T2M", {}).get("REAL_vs_NC", {"hi": 0.0})["hi"] >= 0), "t2m_vs_META_no_clear_reverse": bool(held_boot.get("T2M", {}).get("REAL_vs_META", {"hi": 0.0})["hi"] >= 0)},
           "protections_REAL_vs_NC": prot["REAL_ema"], "stability": {k: stab[k] for k in ("best_step", "best_score", "last_score", "last_vs_best_pct", "last_interval_improvement_pct", "raw_vs_ema_final_pct", "best_is_final", "unstable_flag", "still_improving_flag")},
           "review_flags": prot["REAL_ema"]["review_flags"], "stability_ok": bool(not stab["unstable_flag"] and not stab["still_improving_flag"])}
    h_ = sci["heldout"]
    if not eng_ok:
        verdict = "R1BFIX_BLOCKED"
    elif sci["clearly_negative"] or not prot["REAL_ema"]["hard_ok"]:
        verdict = "R1BFIX_FAIL"
    elif (sci["REAL_vs_META_point_gain_ge_0p01"] and sci["REAL_vs_META_ci_lo_positive"] and sci["REAL_vs_NC_positive"] and sci["REAL_vs_NC_ci_lo_positive"] and h_["t2m_report_not_worse_than_NC"]
          and h_["t2m_station_not_worse_than_NC"] and h_["t2m_vs_NC_no_clear_reverse"] and h_["t2m_vs_META_no_clear_reverse"] and prot["REAL_ema"]["hard_ok"] and sci["stability_ok"] and not sci["review_flags"]):
        verdict = "R1BFIX_PASS_S42"
    else:
        verdict = "R1BFIX_INCONCLUSIVE"
    # ---- mechanism summary
    mech = fin["mechanism"]; cos_v = [v for v in mech["cosine_similarity_REAL_vs_META_increment_per_channel"].values() if v is not None]
    mech_summary = {"cosine_similarity_REAL_vs_META_increment": {"per_channel": mech["cosine_similarity_REAL_vs_META_increment_per_channel"], "median": float(np.median(cos_v)) if cos_v else None, "min": float(np.min(cos_v)) if cos_v else None, "max": float(np.max(cos_v)) if cos_v else None},
                    "rms_ratio_REAL_over_META": {"per_channel": mech["rms_ratio_REAL_over_META_per_channel"], "surface": {c: mech["rms_ratio_REAL_over_META_per_channel"][c] for c in ("10u", "10v", "2t", "msl")}},
                    "increment_rms": {k: {"2t_K": fin["increment"][k]["rms"][MT.IDX["2t"]], "msl_Pa": fin["increment"][k]["rms"][MT.IDX["msl"]], "10u": fin["increment"][k]["rms"][MT.IDX["10u"]], "z_500": fin["increment"][k]["rms"][MT.IDX["z_500"]], "t_100": fin["increment"][k]["rms"][MT.IDX["t_100"]], "bias_2t_K": fin["increment"][k]["bias_change_vs_nc"][MT.IDX["2t"]]} for k in ("META_ema", "REAL_ema", "REAL_raw")},
                    "d_norm_distribution_REAL_train_smoke": json.loads((X.RUN_DIR / "f1/physical_feature_equivalence.json").read_text())["d_norm_distribution_REAL"],
                    "note": "cosine similarity of the cos-lat-weighted physical increments (REAL−NC vs META−NC) pooled over the 1,460 cycles per channel; N/A where META's increment norm is 0; diagnostics only, no causal claim"}
    dec = {"experiment_id": F["exp_id"], "stage": "F3", "verdict": verdict, "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "plan_commit": F["plan_commit"],
           "engineering_data_budget": eng, "science": sci, "J": J, "gains_pct": gains, "bootstrap": boot_out, "t2m_mslp_rmse": {k: {c: fin["physical_rmse_by_channel"][k][c] for c in ("2t", "10u", "10v", "msl")} for k in ARMS},
           "protections_META_vs_NC": prot["META_ema"], "stability_full": stab, "mechanism": mech_summary, "heldout_summary": {k: held[k] for k in ("all", "age_le_30", "station_equal", "roster")}, "neighbourhood": fin["neighbourhood"], "strata_scores": fin["strata_score"],
           "checkpoints": fin["checkpoints"], "base": fin["base"], "old buggy REAL s42 (diagnostic only)": F["old_real_s42_score"], "tables": {k: str(f3_dir() / f"{k}.csv") for k in ("metrics_by_channel", "strata", "neighbourhood", "heldout_metrics")}, "budget_snapshot": X.budget_snapshot(),
           "rev6_decision_closeout": rev6,
           "authorization": {"resume_id": auth.get("resume_id"), "revision": auth.get("revision"), "authorization_sha256": R.sha256_file(X.resume_authorization_path()), "git_head": R.git_head(), "research_code_sha256": X.research_code_sha256()["sha256"],
                             "consistency": {k: (auth.get("consistency") or {}).get(k) for k in ("record", "sha256")}, "scope": auth.get("scope", "full")}}
    R.atomic_json(f3_dir() / "decision.json", dec); R.atomic_json(f3_dir() / "bootstrap_summary.json", {"bootstrap": boot_out, "holm_p": holm, "heldout": held_boot, "gains_pct": gains, "J": J})
    if verdict == "R1BFIX_PASS_S42":
        R.atomic_json(f3_dir() / "quickcheck_manifest.json", {"research_quickcheck": "R1b-fix REAL s42 (unit-correct innovation) — single-seed development quick-check weights; NOT a two-seed candidate, no R2", "created": R.timestamp(), "git_head": R.git_head(), "decision_sha256": R.sha256_file(f3_dir() / "decision.json"),
                                                              "REAL_s42_fix": fin["checkpoints"]["REAL_ema"], "matched_META_s42_reused": fin["checkpoints"]["META_ema"], "base": X.A0_BEST[SEED], "obs_stats_sha256": F["obs_stats_s42_sha256"], "innovation_contract": F["innovation_contract"]})
    X.set_state(verdict, decision_sha256=R.sha256_file(f3_dir() / "decision.json"))
    if verdict == "R1BFIX_BLOCKED":
        X.mark_blocked("BLOCKED_F3", "F3 blocked — see f3/decision.json")
    return dec


def f3_precheck() -> dict:
    """F3 entry (RESUME_PLAN §4): a valid authorization, F1 ready bound to it, F2 done + pair-verified, the state, and the planned F3 occupancy
    (bench estimate + safe-exit reserve) within the F3 allowance AND the cumulative 6 h (F3's allowance is never borrowed)."""
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    auth = X.resume_authorization(); st = X.read_state()
    X.require_formal_authorization(auth, "F3 final scoring"); X.refuse_decision_scope(auth, "F3 final scoring (GPU)")          # rev6: decision-only — no re-scoring
    if st.get("state") != "F2_REAL_S42_FIX_DONE":
        raise SystemExit(f"F3 requires F2_REAL_S42_FIX_DONE, found {st.get('state')!r}")
    ready = json.loads((X.RUN_DIR / "f1/ready.json").read_text())
    if not ready.get("ok") or ready.get("resume_authorization_sha256") != R.sha256_file(X.resume_authorization_path()) or not all(R.sha256_file(X.RUN_DIR / "f1" / n) == sha for n, sha in ready.get("evidence_sha256", {}).items()):
        raise SystemExit("F1 ready.json is not bound to the current authorization / evidence — F3 refused")
    pp = X.RUN_DIR / "f2/pair_s42_fix_vs_meta.json"
    if not pp.exists() or not json.loads(pp.read_text()).get("ok"):
        raise SystemExit("F3 requires the verified F2 pair (scripts/research_v2_r1b_fix_train.py pair)")
    from offgrid_da.consistency.guard import enforce_formal_launch
    enforce_formal_launch(auth.get("consistency", {}).get("record"), repo_root=R.ROOT, what="F3 final scoring")                  # formal evaluation: v3 record valid for THIS tree
    proj = ready["summary"]["resource"]; est = float(proj["F3_estimate_s"]); reserve = X.RESUME["reserve_seconds"]["F3_safe_exit"]
    b = X.check_resume_budget("F3", est + reserve)
    return {"authorization_sha256": R.sha256_file(X.resume_authorization_path()), "F3_estimate_s": est, "reserve_s": reserve, "remaining": {k: round(v, 1) for k, v in b["remaining"].items()}}


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("final", "decide")); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    if a.phase == "final":
        pre = f3_precheck(); X.ledger_add("note", stage="F3-start", git_head=R.git_head(), code_sha256=X.research_code_sha256()["sha256"], **pre)
        out = final(a.workers)
        X.ledger_add("inference", phase="F3", stage="F3-process-overhead", gpu_seconds=round(max(0.0, (time.time() - T_IMPORT0) - out["seconds"]), 1), note="process wall minus the ledgered final pass")
        print("FINAL", json.dumps({"score": out["score"], "t2m": out["t2m_rmse"], "reproduced": out["selected_records_reproduced_bitwise"], "gpu_seconds": out["gpu_seconds"], "heldout_roster": json.loads((f3_dir() / "heldout_s42.json").read_text())["roster"]["n_unique_heldout_names_reporting_2021"]}), flush=True)
        return 0 if all(v is True for v in out["selected_records_reproduced_bitwise"].values()) else 1
    auth = X.resume_authorization(); X.require_formal_authorization(auth, "F3 decision (CPU statistics on the existing scoring)")
    from offgrid_da.consistency.guard import enforce_formal_launch
    enforce_formal_launch(auth.get("consistency", {}).get("record"), repo_root=R.ROOT, what="F3 decision (CPU statistics on the existing scoring; no GPU)")   # formal CPU entry: the PASS record of THIS tree
    X.ledger_add("note", stage="F3-decide-start", git_head=R.git_head(), code_sha256=X.research_code_sha256()["sha256"], authorization_sha256=R.sha256_file(X.resume_authorization_path()), resume_id=auth.get("resume_id"), scope=auth.get("scope", "full"),
                 consistency=(auth.get("consistency") or {}).get("record"), inputs={rel: R.sha256_file(X.RUN_DIR / rel) for rel in ("f3/final_s42.json", "f3/final_s42.jsonl", "f3/heldout_s42.json", "f3/heldout_per_day.json", "f3/heldout_per_station_gid.json", "f2/REAL_s42_fix/result.json", "f2/REAL_s42_fix/validation.jsonl", "f2/REAL_s42_fix/epochs.jsonl", "f1/ready.json")})
    d = decide(); print("DECISION", json.dumps({"verdict": d["verdict"], "engineering": d["engineering_data_budget"], "science": {k: d["science"][k] for k in ("REAL_vs_META_gain_pct", "REAL_vs_META_ci95", "REAL_vs_NC_gain_pct", "REAL_vs_NC_ci95", "review_flags")}, "heldout": d["science"]["heldout"]["direction"]}, default=str)); return 0


if __name__ == "__main__":
    sys.exit(main())
