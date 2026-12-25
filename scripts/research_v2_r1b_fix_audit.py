#!/usr/bin/env python3
"""Research V2 · R1b-fix · F1 — statistics replay, physical-feature equivalence, sensitivity, META reuse, held-out identity audit and the
resource gate (plan docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md §3).  One process on one pinned GPU 2/3, in tmux.

    export OFFGRID_DA_R1B_RUN_ID=<run id> OFFGRID_DA_R1B_HDD_ROOT=/home/user/hdd/jialiang/offgrid-da/data/research_v2_r1b_fix
    CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/research_v2_r1b_fix_audit.py            # all parts → f1/*.json → R1BFIX_READY_FOR_S42 | F1_BLOCKED

Parts (each ledgers its GPU seconds): ``stats`` — the 288 fixed 2018–2020 cycles: the B1 numpy path must reproduce the locked
observation statistics (content sha f17ca2d6…) and an independent float64 accumulation through the model's physical operator must agree
(rtol/atol 1e-6); ``equiv`` — on the 16 locked smoke ids the ACTUAL encoder inputs (y_norm / d_norm / h_norm) against the V1 float64
``state_equiv`` on the physical state, with d_norm distribution diagnostics; ``sens`` — after 3 warm-up steps on the train smoke ids,
∂L/∂y_phys per source, REAL response to a unit measurement perturbation, META bitwise invariance, A0 untouched; ``reuse`` — the original
META s42 EMA best: SHA, pinned-vs-fixed bitwise forward / gradients / 3-step optimizer trajectory, and the full 1,460-cycle 2021 replay
through the FIXED code reproducing the old selected per-cycle SSE bitwise (NC anchor = plan score); ``heldout`` — in the same replay,
true station names / roles per cycle, roster size + sha, cross-check of the report-weighted denominators with the old record, and the
numerical reproduction of the 5,150 local-index error; ``bench`` — 128-step REAL timing and the F2/F3 projection.
"""
from __future__ import annotations

import argparse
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
from offgrid_da.research_v2.r1b import obs as OB  # noqa: E402
from offgrid_da.research_v2.r1b import binding as XB  # noqa: E402
from offgrid_da.research_v2.r1b import fixref  # noqa: E402
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import stats as ST  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.dataset_v1.operator import state_equiv, bilinear  # noqa: E402
from offgrid_da.dataset_v1 import metar_view as V1M  # noqa: E402
from research_v2_r1b_audit import TRAIN_SMOKE, EVAL_SMOKE  # noqa: E402
from research_v2_r1b_prereg import stats_cycle_ids  # noqa: E402

F = X.R1BFIX; OLD = X.OLD_R1B_RUN_DIR; SEED = 42
HELDOUT = {0: ("T2M", 2), 1: ("U10", 0), 2: ("V10", 1), 4: ("MSLP", 3)}                                      # METAR variable id → (name, surface channel); Td (3) unscored


def f1_dir() -> Path:
    d = X.RUN_DIR / "f1"; d.mkdir(parents=True, exist_ok=True); return d


def gpu_setup():
    torch = __import__("torch"); torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; TR.enable_deterministic()
    return R.device_guard(), torch.device("cuda:0")


def _first(items):
    """collate for single-item batches with spawn workers (a lambda is not picklable)."""
    return items[0]


def ledger(stage, t0, **kw):
    X.ledger_add("inference", phase="F1", stage=stage, gpu_seconds=round(time.time() - t0, 1), **kw)


# ---------------------------------------------------------------------------------------------- shared system
class Ctx:
    def __init__(self, device):
        self.device = device; self.stats = ST.decade_stats(); self.static = ST.StaticFields(); self.obs = D.load_obs_stats(OLD / "b1/obs_stats_s42.json", SEED)
        self.sys_real = TR.System(SEED, "REAL", device, self.obs, self.static); self.sys_meta = TR.System(SEED, "META", device, self.obs, self.static)
        self.g = self.static.tensor().to(device); self.w = torch.as_tensor(self.stats["weights"], dtype=torch.float32, device=device)
        self.mean64 = np.asarray(self.stats["mean"], np.float64); self.std64 = np.asarray(self.stats["std"], np.float64)


import torch  # noqa: E402


def a0(ctx, x):
    return B.a0_forward(ctx.sys_real.base, x, ctx.g)


# ---------------------------------------------------------------------------------------------- 1. statistics replay
def stats_replay(ctx, workers) -> dict:
    ids = stats_cycle_ids(); ds = D.StatsPairs(XB.R1bBinding("r1b_fit"), ids=ids); t0 = time.time()
    prior = [p for p in f1_dir().glob("obs_stats_replay*.json") if "b1_path_keys" in json.loads(p.read_text()) and json.loads(p.read_text()).get("b1_path_reproduces_locked_sha") is True and json.loads(p.read_text()).get("ok") is True]
    redo_b1 = not prior                                                                                                      # the B1 numpy path is repeated unless a completed, ok replay already carries its keys
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=_first, **({"multiprocessing_context": "spawn", "worker_init_fn": D.worker_init_fn} if workers else {}))
    acc_np: dict = {}; acc_t64: dict = {k: D._Acc() for k in ctx.obs["keys"]}; acc_y_t: dict = {k: D._Acc() for k in ctx.obs["keys"]}; n = 0
    mean_t = torch.as_tensor(ctx.stats["mean"], dtype=torch.float32, device=ctx.device)[None, :, None, None]; std_t = torch.as_tensor(ctx.stats["std"], dtype=torch.float32, device=ctx.device)[None, :, None, None]
    sysr = ctx.sys_real
    for it in loader:
        xb = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None]
        with torch.no_grad():
            xc_n = sysr.base(xb, ctx.g.expand(1, -1, -1, -1))["analysis"]
        xc64 = (xc_n[0] * std_t[0] + mean_t[0]).cpu().numpy().astype(np.float64)                                   # the exact B1 construction (float32 state → float64)
        if redo_b1:
            for src in X.SOURCES:                                                                                    # (a) the B1 numpy path (V1 state_equiv, float64)
                D._accumulate_source(acc_np, src, it["observations"][src], xc64)
        # (b) independent float64 path through the model's physical operator, on the CPU: CUDA contracts a·b+c into FMA and rounds float64
        #     differently from numpy (observed 1e-5 Pa on a 1e5 Pa field), the CPU kernels are IEEE and bitwise-equal to the V1 reference
        xc64_t = torch.as_tensor(xc64, dtype=torch.float64, device="cpu")[None]
        for src in X.SOURCES:
            toks = it["observations"][src]
            if not toks.get("n"):
                continue
            with torch.no_grad():
                u = sysr.u; fake = M.PreparedSource(src, toks, "cpu", u.static_raw.cpu(), u.q_unit.cpu(), knn=False)                 # interpolation points only: no CPU neighbour search
                hp = u._hxc_phys(xc64_t, fake)
            if src == "metar":
                lat = toks["lat"].astype(np.float64); lon = toks["lon"].astype(np.float64); var = toks["variable"]
                for vid, var_ in OB.METAR_VARS.items():
                    sel = var == vid
                    if not sel.any():
                        continue
                    vals = toks["slot_values"][sel]; acc_y_t[f"metar/{var_}"].add(vals[toks["slot_mask"][sel]])                  # y for every variable incl. Td
                    if not OB.SUPPORTED[(src, var_)]:
                        continue                                                                                          # Td: no operator → no innovation (locked statistics have d.n = 0)
                    h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy()
                    m = toks["slot_mask"][sel] & ok[sel][:, None]
                    acc_t64[f"metar/{var_}"].add((vals - h[sel][:, None])[m])
            else:
                p = toks["p_hpa"].astype(np.float64) if src == "aircraft" else None
                for var_ in (OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS):
                    m = toks["masks"][var_]
                    if not m.any():
                        continue
                    h, ok = hp[var_]; h = h[0].numpy(); ok = ok[0].numpy(); vals = toks["values"][var_]
                    acc_y_t[f"{src}/{var_}"].add(vals[m]); mm = m & ok; acc_t64[f"{src}/{var_}"].add((vals - h)[mm])
        n += 1
    assert n == 288
    # (a) the B1 path must reproduce the locked record (n / mean / std bitwise) and its content sha
    keys = {}
    if not redo_b1:
        prior_doc = json.loads(sorted(prior)[-1].read_text()); keys = prior_doc["b1_path_keys"]; acc_np = {k: None for k in keys}
    for k in sorted(acc_np):
        a = acc_np[k]; keys[k] = {"y": a["y"].out(), "d": a["d"].out(), "supported": OB.SUPPORTED[tuple(k.split("/"))], "innovation_valid": bool(OB.SUPPORTED[tuple(k.split("/"))] and a["d"].n > 0),
                                  "n_valid_records": a["n_valid"], "age_h_mean": a["age"].s / a["age"].n if a["age"].n else None, "latency_min_mean": a["latency"].s / a["latency"].n if a["latency"].n else None,
                                  "n_negative_latency": a["n_negative_latency"]}
    body = {k: ctx.obs[k] for k in ctx.obs if k not in ("sha256", "elapsed_s")}
    rep = dict(body); rep["keys"] = keys; rep_sha = D.obs_stats_sha(rep) if redo_b1 else prior_doc["b1_path_content_sha256_replayed"]
    locked = ctx.obs["keys"]; np_match = {k: {"n_y": keys[k]["y"]["n"] == locked[k]["y"]["n"], "n_d": keys[k]["d"]["n"] == locked[k]["d"]["n"], "mean_y_bitwise": keys[k]["y"]["mean"] == locked[k]["y"]["mean"],
                                             "std_y_bitwise": keys[k]["y"]["std"] == locked[k]["y"]["std"], "mean_d_bitwise": keys[k]["d"]["mean"] == locked[k]["d"]["mean"], "std_d_bitwise": keys[k]["d"]["std"] == locked[k]["d"]["std"]} for k in keys}
    # (b) independent float64 path vs the locked statistics (rtol / atol 1e-6 in each physical unit)
    ind = {}
    for k in sorted(acc_t64):
        a = acc_t64[k]; y = acc_y_t[k]; m_, s_ = (a.s / a.n, math.sqrt(max(a.s2 / a.n - (a.s / a.n) ** 2, 0.0))) if a.n else (0.0, 1.0)
        my_, sy_ = (y.s / y.n, math.sqrt(max(y.s2 / y.n - (y.s / y.n) ** 2, 0.0))) if y.n else (0.0, 1.0)
        ind[k] = {"n_d": a.n, "n_y": y.n, "mean_d": m_, "std_d": s_, "mean_y": my_, "std_y": sy_,
                  "abs_diff": {"mean_d": abs(m_ - locked[k]["d"]["mean"]), "std_d": abs(s_ - locked[k]["d"]["std"]), "mean_y": abs(my_ - locked[k]["y"]["mean"]), "std_y": abs(sy_ - locked[k]["y"]["std"])},
                  "rel_diff": {"mean_d": (abs(m_ - locked[k]["d"]["mean"]) / abs(locked[k]["d"]["mean"])) if locked[k]["d"]["mean"] else abs(m_ - locked[k]["d"]["mean"]), "std_d": abs(s_ - locked[k]["d"]["std"]) / locked[k]["d"]["std"],
                               "mean_y": (abs(my_ - locked[k]["y"]["mean"]) / abs(locked[k]["y"]["mean"])) if locked[k]["y"]["mean"] else abs(my_ - locked[k]["y"]["mean"]), "std_y": abs(sy_ - locked[k]["y"]["std"]) / locked[k]["y"]["std"]}}
        def _close(x, r):                                                                                                  # plan: rtol ≤ 1e-6, atol ≤ 1e-6 (each physical unit): |x−r| ≤ atol + rtol·|r|
            return abs(x - r) <= 1e-6 + 1e-6 * abs(r)
        ind[k]["allclose"] = {"mean_d": _close(m_, locked[k]["d"]["mean"]), "std_d": _close(s_, locked[k]["d"]["std"]), "mean_y": _close(my_, locked[k]["y"]["mean"]), "std_y": _close(sy_, locked[k]["y"]["std"])}
        ind[k]["ok"] = bool(a.n == locked[k]["d"]["n"] and y.n == locked[k]["y"]["n"] and all(ind[k]["allclose"].values()))
    out = {"n_cycles": n, "ids_sha256": X.ids_sha(ids), "locked_content_sha256": ctx.obs["sha256"], "b1_numpy_path_content_sha256": rep_sha, "b1_path_reproduces_locked_sha": rep_sha == ctx.obs["sha256"],
           "b1_path_bitwise": np_match, "independent_float64_operator_path": ind, "units": {"metar/T2M": "K", "metar/U10": "m/s", "metar/V10": "m/s", "metar/MSLP": "Pa", "aircraft/T": "K", "aircraft/U": "m/s", "aircraft/V": "m/s", "drifter/T2M": "K", "drifter/MSLP": "Pa"},
           "tolerance": {"b1_path": "bitwise (n / mean / std) + content sha", "independent_path": "rtol/atol 1e-6 per physical unit"}, "seconds": round(time.time() - t0, 1),
           "max_abs_diff": {k: max(v["abs_diff"].values()) for k, v in ind.values()}, "b1_path_keys": keys, "b1_path_content_sha256_replayed": rep_sha,
           "b1_path_carried_from": (str(sorted(prior)[-1]) if not redo_b1 else None)}
    out["ok"] = bool(out["b1_path_reproduces_locked_sha"] and all(all(vv for kk, vv in v.items()) for v in np_match.values()) and all(v["ok"] for v in ind.values()))
    R.atomic_json(f1_dir() / "obs_stats_replay.json", out); ledger("F1-stats-replay", t0, ok=out["ok"]); return out


# ---------------------------------------------------------------------------------------------- 2. physical feature equivalence on the smoke ids
def equivalence(ctx, workers) -> dict:
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE); val = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE); t0 = time.time(); u = ctx.sys_real.u
    mean64 = ctx.mean64; std64 = ctx.std64; rows = []; dn_all = defaultdict(list); hp_err = {"abs": 0.0, "rel": 0.0}; hn_err = {"abs": 0.0}; worst_d = {"abs": 0.0, "rel": 0.0}
    for ds, role in ((fit, "da_train"), (val, "validation")):
        for i in range(len(ds)):
            it = ds[i]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None]
            with torch.no_grad():
                a = a0(ctx, x); xc_n = a["xc_norm"]; xc_phys = xc_n * ctx.sys_real.std_t + ctx.sys_real.mean_t
            xc64 = xc_phys[0].cpu().numpy().astype(np.float64)
            for src in X.SOURCES:
                toks = it["observations"][src]
                if not toks.get("n"):
                    continue
                with torch.no_grad():
                    ps = M.PreparedSource(src, toks, ctx.device, u.static_raw, u.q_unit); hn = u._hxc(xc_phys, ps); hp = u._hxc_phys(xc_phys, ps)
                    x_in = u._metar_inputs(ps, hn, True, hp) if src == "metar" else (u._report_inputs(ps, hn, True, OB.ACARS_VARS, [ps.p_ratio[:, None], ps.p_source, ps.p_gt_1000, ps.below_orog, ps.ialt_orog, ps.ialt_ok], hp) if src == "aircraft" else u._report_inputs(ps, hn, True, OB.DRIFTER_VARS, [ps.elev[:, None], (ps.elev - ps.orog / 1000.0)[:, None], ps.elev_ok], hp))
                lat = toks["lat"].astype(np.float64); lon = toks["lon"].astype(np.float64); p = toks["p_hpa"].astype(np.float64) if src == "aircraft" else None
                ref = state_equiv(xc64, src, lat, lon, p, mode="logp", surface_clamp_hpa=1050.0)
                xcn = (xc64 - mean64[:, None, None]) / std64[:, None, None]; refn = state_equiv(xcn, src, lat, lon, p, mode="logp", surface_clamp_hpa=1050.0)
                if src == "metar":
                    for vid, var in OB.METAR_VARS.items():
                        sel = toks["variable"] == vid
                        if not sel.any() or var == "Td":
                            continue
                        hpv, ok = hp[var]; r = ref[var]; m = r["valid"][sel]
                        e_abs = float(np.abs(hpv[0].cpu().numpy()[sel][m] - r["value"][sel][m]).max()); e_rel = e_abs / max(1e-12, float(np.abs(r["value"][sel][m]).max()))
                        hp_err = {"abs": max(hp_err["abs"], e_abs), "rel": max(hp_err["rel"], e_rel)}
                        hn_val = hn[var][0][0].double().cpu().numpy()[sel]; e_n = float(np.abs(hn_val[m] - refn[var]["value"][sel][m]).max()); hn_err["abs"] = max(hn_err["abs"], e_n)
                        st = ctx.obs["keys"][f"metar/{var}"]; my, sy = st["y"]["mean"], st["y"]["std"]; md, sd = st["d"]["mean"], st["d"]["std"]
                        y_ref = (toks["slot_values"][sel] - my) / sy; d_ref = ((toks["slot_values"][sel] - np.nan_to_num(r["value"][sel], nan=0.0)[:, None] - md) / sd) * toks["slot_mask"][sel]
                        xn = x_in[sel].cpu().numpy(); da = float(np.abs(xn[:, :, 1] - d_ref).max()); dr = float((np.abs(xn[:, :, 1] - d_ref) / np.maximum(np.abs(d_ref), 1e-6)).max())
                        worst_d = {"abs": max(worst_d["abs"], da), "rel": max(worst_d["rel"], dr)}
                        ya = float(np.abs(xn[:, :, 0] - y_ref).max())
                        rows.append({"sample_id": it["sample_id"], "role": role, "source": src, "variable": var, "n": int(sel.sum()), "h_phys_max_abs_err": e_abs, "h_phys_max_rel_err": e_rel, "h_norm_max_abs_err": e_n, "y_norm_max_abs_err": ya, "d_norm_max_abs_err": da, "d_norm_max_rel_err": dr})
                        dn_all[f"metar/{var}"].append(xn[:, :, 1][toks["slot_mask"][sel]])
                else:
                    extras = [ps.p_ratio[:, None], ps.p_source, ps.p_gt_1000, ps.below_orog, ps.ialt_orog, ps.ialt_ok] if src == "aircraft" else [ps.elev[:, None], (ps.elev - ps.orog / 1000.0)[:, None], ps.elev_ok]
                    for j, var in enumerate((OB.ACARS_VARS if src == "aircraft" else OB.DRIFTER_VARS)):
                        m_ = toks["masks"][var]; r = ref[var]; mm = m_ & r["valid"]
                        hpv, ok = hp[var]; e_abs = float(np.abs(hpv[0].cpu().numpy()[mm] - r["value"][mm]).max()); e_rel = e_abs / max(1e-12, float(np.abs(r["value"][mm]).max()))
                        hp_err = {"abs": max(hp_err["abs"], e_abs), "rel": max(hp_err["rel"], e_rel)}
                        st = ctx.obs["keys"][f"{src}/{var}"]; my, sy = st["y"]["mean"], st["y"]["std"]; md, sd = st["d"]["mean"], st["d"]["std"]
                        d_ref = ((toks["values"][var] - np.nan_to_num(r["value"], nan=0.0) - md) / sd) * mm; y_ref = (toks["values"][var] - my) / sy * m_
                        xn = x_in.cpu().numpy(); da = float(np.abs(xn[:, 4 * j + 1] - d_ref).max()); dr = float((np.abs(xn[:, 4 * j + 1] - d_ref) / np.maximum(np.abs(d_ref), 1e-6)).max()); ya = float(np.abs(xn[:, 4 * j] - y_ref).max())
                        worst_d = {"abs": max(worst_d["abs"], da), "rel": max(worst_d["rel"], dr)}
                        rows.append({"sample_id": it["sample_id"], "role": role, "source": src, "variable": var, "n": int(mm.sum()), "h_phys_max_abs_err": e_abs, "h_phys_max_rel_err": e_rel, "h_norm_max_abs_err": None, "y_norm_max_abs_err": ya, "d_norm_max_abs_err": da, "d_norm_max_rel_err": dr})
                        dn_all[f"{src}/{var}"].append(xn[:, 4 * j + 1][mm])
    dist = {}
    for k, parts in dn_all.items():
        v = np.concatenate(parts) if parts else np.array([]); v = v[np.isfinite(v)]
        dist[k] = {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None, "std": float(v.std()) if len(v) else None, "q": {f"p{q}": float(np.percentile(v, q)) for q in (0.1, 1, 50, 99, 99.9)} if len(v) else {}, "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None,
                   "frac_abs_gt_10": float((np.abs(v) > 10).mean()) if len(v) else None, "frac_abs_gt_50": float((np.abs(v) > 50).mean()) if len(v) else None}
    out = {"ids": {"train": TRAIN_SMOKE, "eval": EVAL_SMOKE}, "rows": rows, "h_phys_vs_v1_float64": hp_err, "h_norm_vs_v1_float64": hn_err, "d_norm_vs_v1_float64": worst_d,
           "y_norm_max_abs_err": max(r["y_norm_max_abs_err"] for r in rows), "d_norm_distribution_REAL": dist, "tolerances": {"h_phys": "rtol 2e-6 / atol 1e-5", "d_norm": "rtol 1e-5 / atol 2e-3"},
           "old_formula_note": "the original R1b fed (y_phys − h_norm − μ_d)/σ_d; by construction that column is NOT produced any more (tests/test_research_v2_r1b_fix.py shows it fails the tolerance)",
           "seconds": round(time.time() - t0, 1)}
    out["ok"] = bool(hp_err["rel"] <= 2e-6 and worst_d["abs"] <= 2e-3 and out["y_norm_max_abs_err"] <= 2e-3)
    R.atomic_json(f1_dir() / "physical_feature_equivalence.json", out); ledger("F1-physical-feature-equivalence", t0, ok=out["ok"]); return out


# ---------------------------------------------------------------------------------------------- 3. sensitivity / gradients (train smoke ids only)
def sensitivity(ctx) -> dict:
    fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE); t0 = time.time(); sysr = ctx.sys_real; sysm = ctx.sys_meta; u = sysr.u
    items = [fit[i] for i in range(len(fit))]; xs = [torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(ctx.device)[None] for it in items]; ys = [torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(ctx.device)[None] for it in items]
    opt = torch.optim.AdamW(u.parameters(), lr=3e-4)                                                                     # warm-up weights are DISCARDED after this part
    for step in range(3):
        for x, y, it in zip(xs, ys, items):
            opt.zero_grad(); TR.balanced_loss(sysr.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); opt.step()
    assert float(u.head_surface[-1].weight.abs().max()) > 0
    rec = {"warmup_steps": 3, "head_moved": True, "per_cycle": []}
    for x, y, it in zip(xs, ys, items):
        prep = M.prepare_batch(it["observations"], ctx.device, u.static_raw, u.q_unit)
        for s in X.SOURCES:                                                                                             # measurement tensors become leaves
            if prep[s].n == 0:
                continue
            if s == "metar":
                prep[s].slot_values = prep[s].slot_values.clone().requires_grad_(True)
            else:
                for v in prep[s].values:
                    prep[s].values[v] = prep[s].values[v].clone().requires_grad_(True)
        with torch.no_grad():
            a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysr.std_t + sysr.mean_t
        u.zero_grad(); out = u(a["features"], xc, xc_phys, prep, "REAL"); loss = TR.balanced_loss(out["analysis"], y, ctx.w); loss.backward()
        gy = {}
        for s in X.SOURCES:
            if prep[s].n == 0:
                continue
            if s == "metar":
                g_ = prep["metar"].slot_values.grad; m_ = prep["metar"].slot_mask; g = g_[m_].abs()
            else:
                g = torch.cat([prep[s].values[v].grad[prep[s].masks[v]].abs() for v in prep[s].values])
            gy[s] = {"n": int(g.numel()), "q50": float(g.median()) if g.numel() else None, "q90": float(g.quantile(0.9)) if g.numel() else None, "q99": float(g.quantile(0.99)) if g.numel() else None, "max": float(g.max()) if g.numel() else None, "frac_zero": float((g == 0).float().mean()) if g.numel() else None}
        enc_grads = {name: sum(float(p.grad.abs().sum()) for p in u.get_submodule(name).parameters() if p.grad is not None) for name in ("metar_slot", "metar_attn", "acars_enc", "drifter_enc", "cross.metar", "cross.aircraft", "cross.drifter", "query", "fuse", "head_surface", "head_upper")}
        with torch.no_grad():                                                                                          # unit perturbation of every valid measurement: REAL must respond, META must not
            obs_p = {s: {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for s, t in it["observations"].items()}
            for s in obs_p:
                for k in ("values", "slot_values"):
                    if k in obs_p[s]:
                        if isinstance(obs_p[s][k], dict):
                            for v_ in obs_p[s][k]:
                                obs_p[s][k][v_] = np.where(obs_p[s][k][v_] != 0, obs_p[s][k][v_].astype(np.float64) + 1.0, obs_p[s][k][v_])
                        else:
                            a_ = obs_p[s][k]; obs_p[s][k] = np.where(a_ != 0, a_.astype(np.float64) + 1.0, a_)
            real0 = sysr.forward(x, it["observations"], want_diagnostics=True); meta0 = sysm.forward(x, it["observations"])
            real1 = sysr.forward(x, obs_p); meta1 = sysm.forward(x, obs_p)
            d_real = float((real1["analysis"] - real0["analysis"]).abs().max()); d_meta = float((meta1["analysis"] - meta0["analysis"]).abs().max()); d_real_rel = d_real / max(1e-12, float(real0["analysis"].abs().max()))
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, it["observations"])["analysis"], y, ctx.w).backward(); gm1 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        u.zero_grad(); TR.balanced_loss(sysm.forward(x, obs_p)["analysis"], y, ctx.w).backward(); gm2 = {k: p.grad.clone() for k, p in u.named_parameters() if p.grad is not None}
        meta_grads_bitwise = all(torch.equal(gm1[k], gm2[k]) for k in gm1) and gm1.keys() == gm2.keys()
        rec["per_cycle"].append({"sample_id": it["sample_id"], "dL_dy": gy, "encoder_grad_sums": enc_grads, "real_delta_max": d_real, "real_delta_rel": d_real_rel, "meta_delta_max": d_meta, "finite": bool(torch.isfinite(real1["analysis"]).all()),
                                 "meta_grads_bitwise_invariant": meta_grads_bitwise, "tokens": real0["diagnostics"]["n_tokens"], "inc_rms_norm": real0["diagnostics"]["increment_rms_norm"]})
    rec["base_untouched"] = bool(sysr.base_unchanged() and all(p.grad is None for p in sysr.base.parameters()))
    rec["all_real_respond"] = all(r["real_delta_max"] > 0 and r["finite"] for r in rec["per_cycle"]); rec["all_meta_invariant"] = all(r["meta_delta_max"] == 0.0 and r["meta_grads_bitwise_invariant"] for r in rec["per_cycle"])
    rec["all_dL_dy_nonzero"] = all(all(v["frac_zero"] is not None and v["frac_zero"] < 1.0 and v["max"] > 0 for v in r["dL_dy"].values()) for r in rec["per_cycle"])
    rec["all_encoder_grads_nonzero"] = all(all(v > 0 for v in r["encoder_grad_sums"].values()) for r in rec["per_cycle"])
    # discard the warm-up weights: fresh systems with the original seed init for everything that follows
    ctx.sys_real = TR.System(SEED, "REAL", ctx.device, ctx.obs, ctx.static); ctx.sys_meta = TR.System(SEED, "META", ctx.device, ctx.obs, ctx.static)
    rec["init_sha_after_reset"] = ctx.sys_real.u_init_sha256; rec["reset_ok"] = bool(ctx.sys_real.u_init_sha256 == ctx.sys_meta.u_init_sha256)
    rec["ok"] = bool(rec["base_untouched"] and rec["all_real_respond"] and rec["all_meta_invariant"] and rec["all_dL_dy_nonzero"] and rec["all_encoder_grads_nonzero"] and rec["reset_ok"])
    rec["seconds"] = round(time.time() - t0, 1)
    R.atomic_json(f1_dir() / "sensitivity_gradients.json", rec); ledger("F1-sensitivity-gradients", t0, ok=rec["ok"]); return rec


# ---------------------------------------------------------------------------------------------- 4+5. META reuse (full 2021 replay) + held-out identity audit
def meta_replay(ctx, workers) -> dict:
    t0 = time.time(); sysm = ctx.sys_meta; dev = ctx.device; u = sysm.u
    best_p = OLD / "b3/META_s42/best.pt"; sha = R.sha256_file(best_p); ok_sha = sha == F["old_meta_s42_best_sha256"]
    ck = torch.load(best_p, map_location="cpu", weights_only=False); shadow = ck["ema"]["shadow"]
    old_res = json.loads((OLD / "b3/META_s42/result.json").read_text())
    # (b) pinned-vs-fixed bitwise on the 16 smoke ids with the OLD EMA weights loaded into both (forward + h_norm features)
    old_mod = fixref.load_pinned_model_module(); u_pin = old_mod.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    u_fix = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    u_pin.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_fix.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_pin.eval(); u_fix.eval()
    ds_ctx = D.EvalPairs(binding=XB.R1bBinding("r1b_eval_context"), ids=EVAL_SMOKE); ds_fit = D.FitPairs(binding=XB.R1bBinding("r1b_fit"), ids=TRAIN_SMOKE)
    bitwise = {"forward": True, "h_norm_features": True, "n_samples": 0, "grads": None, "optimizer_trajectory_3_steps": None}
    for ds in (ds_ctx, ds_fit):
        for i in range(len(ds)):
            it = ds[i]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(dev)[None]
            with torch.no_grad():
                a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], dev, u_fix.static_raw, u_fix.q_unit)
                o_n = u_fix(a["features"], xc, xc_phys, prep, "META"); o_o = u_pin(a["features"], xc, xc_phys, prep, "META")
                bitwise["forward"] &= bool(torch.equal(o_n["analysis"], o_o["analysis"]) and torch.equal(o_n["obs_increment"], o_o["obs_increment"]))
                for src in X.SOURCES:
                    if prep[src].n:
                        hn = u_fix._hxc(xc_phys, prep[src]); hn_o = u_pin._hxc(xc_phys, prep[src])
                        for var in hn:
                            if hn[var][0].numel():
                                bitwise["h_norm_features"] &= bool(torch.equal(hn[var][0], hn_o[var][0]) and torch.equal(hn[var][1], hn_o[var][1]))
            bitwise["n_samples"] += 1
    # gradients and a 3-step AdamW trajectory on ONE smoke batch, both implementations from the ORIGINAL seed-42 init
    it = ds_ctx[0]; x = torch.from_numpy(np.ascontiguousarray(it["background_normalized"])).to(dev)[None]; y = torch.from_numpy(np.ascontiguousarray(it["target_normalized"])).to(dev)[None]
    u_pin_i = old_mod.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev); u_fix_i = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev)
    assert TR.param_sha(u_pin_i) == TR.param_sha(u_fix_i) == json.loads((OLD / "b3/META_s42/result.json").read_text())["u_init_sha256"]
    with torch.no_grad():
        a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(it["observations"], dev, u_fix_i.static_raw, u_fix_i.q_unit)
    u_fix_i.zero_grad(); u_pin_i.zero_grad(); TR.balanced_loss(u_fix_i(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward(); TR.balanced_loss(u_pin_i(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward()
    bitwise["grads"] = bool(all(torch.equal(pn.grad, po.grad) for (kn, pn), (ko, po) in zip(u_fix_i.named_parameters(), u_pin_i.named_parameters()) if pn.grad is not None) and any(p.grad is not None for p in u_fix_i.parameters()))
    of = torch.optim.AdamW(u_fix_i.parameters(), lr=3e-4); oo = torch.optim.AdamW(u_pin_i.parameters(), lr=3e-4)
    for _ in range(3):
        for o_, uu in ((of, u_fix_i), (oo, u_pin_i)):
            o_.zero_grad(); TR.balanced_loss(uu(a["features"], xc, xc_phys, prep, "META")["analysis"], y, ctx.w).backward(); o_.step()
    bitwise["optimizer_trajectory_3_steps"] = bool(TR.param_sha(u_fix_i) == TR.param_sha(u_pin_i))
    # (c) full 1,460-cycle replay through the FIXED code with the OLD META EMA best + (d) held-out identity audit in the same pass
    val = D.EvalPairs(); TR.set_eval_binding(val.binding); held = D.HeldoutMetar(XB.R1bBinding("r1b_eval_heldout"))
    # the four spawn workers of this replay aborted at start-up in the first F1 attempt (terminate ×4, no numeric result); the workers of this
    # loader only decode numpy / xarray and never touch CUDA → the fork context is used here (spawn is kept everywhere else)
    kw = {"multiprocessing_context": "fork", "prefetch_factor": 4, "worker_init_fn": D.worker_init_fn} if workers else {}
    loader = torch.utils.data.DataLoader(val, batch_size=1, shuffle=False, num_workers=workers, collate_fn=D.collate_r1b, pin_memory=True, **kw)
    strata = ctx.static.strata(); latw = MT.lat_weights(dev); strat_t = {k: torch.as_tensor(v, device=dev) for k, v in strata.items()}
    mean = torch.as_tensor(ctx.stats["mean"], dtype=torch.float32, device=dev)[:, None, None]; std = torch.as_tensor(ctx.stats["std"], dtype=torch.float32, device=dev)[:, None, None]
    old_sel = {}
    for l in (OLD / "b3/META_s42/per_cycle_val_selected.jsonl").read_text().splitlines():
        r = json.loads(l); old_sel[r["sample_id"]] = r
    old_held = json.loads((OLD / "b4/heldout_s42.json").read_text())
    tbl = OB.load_station_table(); held_list = {n for n, r_ in tbl["role"].items() if r_ == "heldout"}
    sse_m = np.zeros(82); sse_nc = np.zeros(82); sse_bg = np.zeros(82); den = 0.0; n = 0; max_rel = 0.0; strata_ok = True
    per = []; t1 = time.time(); gpu_s = 0.0
    id_rows = []; roster = defaultdict(set); roles_bad = []; overlap = []; time_mismatch = []; local_idx_count = set(); per_var_counts = defaultdict(int)
    per_day = defaultdict(lambda: [0.0, 0]); station_acc = defaultdict(lambda: [0.0, 0]); local_acc = defaultdict(lambda: [0.0, 0])
    u_eval = M.ObsIncrement(ctx.static.raw, ctx.obs, SEED, ctx.stats["mean"], ctx.stats["std"]).to(dev); u_eval.load_state_dict({k: v.clone() for k, v in shadow.items()}, strict=True); u_eval.eval()
    u_raw = None                                                                                                         # RAW last: F3 only
    with torch.inference_mode():
        for vi, batch in enumerate(loader):
            x = batch["background_normalized"].to(dev, non_blocking=True); y = batch["target_normalized"].to(dev, non_blocking=True); sid = batch["sample_id"][0]
            torch.cuda.synchronize(); ta = time.time()
            a = a0(ctx, x); xc = a["xc_norm"]; xc_phys = xc * sysm.std_t + sysm.mean_t; prep = M.prepare_batch(batch["observations"], dev, u_eval.static_raw, u_eval.q_unit)
            o_ema = u_eval(a["features"], xc, xc_phys, prep, "META"); o_raw = o_ema                                                 # F1 replays the EMA best (plan §3); RAW-last is scored in F3
            torch.cuda.synchronize(); gpu_s += time.time() - ta
            phys = lambda t_: t_ * std + mean  # noqa: E731
            xp, yp, ap, cp = phys(x), phys(y), phys(o_ema["analysis"]), phys(xc)
            s_m = MT.sse_channels(ap, yp, latw).cpu().numpy(); s_c = MT.sse_channels(cp, yp, latw).cpu().numpy(); s_b = MT.sse_channels(xp, yp, latw).cpu().numpy()
            ref = np.asarray(old_sel[sid]["sse"]); mx = float(np.max(np.abs(s_m - ref) / np.maximum(np.abs(ref), 1e-30))); max_rel = max(max_rel, mx)
            ref_nc = np.asarray(old_sel[sid]["sse_nc"]); max_rel_nc = float(np.max(np.abs(s_c - ref_nc) / np.maximum(np.abs(ref_nc), 1e-30)))
            for sk, m_ in strat_t.items():
                e = MT.sse_masked(ap, yp, m_, latw).cpu().numpy(); e_ref = np.asarray(old_sel[sid]["strata"][sk]["sse"]); strata_ok &= bool(np.array_equal(e, e_ref))
            d_b = float(MT.DEN_UNIT); sse_m += s_m; sse_nc += s_c; sse_bg += s_b; den += d_b; n += 1
            per.append({"sample_id": sid, "sse": s_m.tolist(), "sse_nc": s_c.tolist(), "sse_bg": s_b.tolist(), "den": d_b, "hour": int(batch["hour"][0]), "month": int(batch["month"][0])})
            # ---- held-out identity audit (names, roles, time) and the report-weighted / station-equal / per-day accumulations
            h = held[vi]; ht = h["heldout"]
            if h["sample_id"] != sid or h["hour"] != int(batch["hour"][0]) or h["month"] != int(batch["month"][0]):
                time_mismatch.append(sid)
            with np.load(str(V1M.view_path(pd.Timestamp(f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}T{sid[9:11]}:00"))), allow_pickle=True) as zz:
                z = {k: zz[k] for k in zz.files}
            ctx_names = {str(z["station_id"][int(k)]) for k in np.unique(batch["observations"]["metar"]["station_idx"])} if batch["observations"]["metar"]["n"] else set()
            held_names = set(ht["station_name"].tolist()) if ht["n"] else set()
            inter = ctx_names & held_names
            if inter:
                overlap.append({"sample_id": sid, "n": len(inter)})
            bad = [nm for nm in held_names if tbl["role"].get(nm) != "heldout"]
            if bad:
                roles_bad.append({"sample_id": sid, "n": len(bad)})
            local_idx_count |= set(ht["station_idx"].tolist())
            id_rows.append({"sample_id": sid, "n_heldout_tokens": int(ht["n"]), "n_heldout_names": len(held_names), "n_context_names": len(ctx_names), "intersection": len(inter), "roles_ok": not bad,
                            "roster_names_sha256_cycle": R.sha256_text("\n".join(sorted(held_names))), "status": h["source_status"]})
            # scoring (same records / masks for every arm): V1 bilinear at the station at t
            if ht["n"]:
                lat = ht["lat"].astype(np.float64); lon = ht["lon"].astype(np.float64); var = ht["variable"]; val_ = ht["value"]; age = ht["age_h"]; gids = ht["station_gid"]
                day = (__import__("datetime").date(int(sid[:4]), int(sid[4:6]), int(sid[6:8])) - __import__("datetime").date(2021, 1, 1)).days
                fields = {"bg": xp, "nc": cp, "META_ema": ap}
                for vid, (vname, ch) in HELDOUT.items():
                    sv = var == vid
                    if not sv.any():
                        continue
                    per_var_counts[vname] += int(sv.sum())
                    for k_, f in fields.items():
                        mv, ok = bilinear(f[0, ch].cpu().numpy().astype(np.float64), lat[sv], lon[sv])
                        se = (mv - val_[sv]) ** 2; good = ok & np.isfinite(se)
                        day_acc = per_day[f"{day}:{vname}:{k_}"]; day_acc[0] += float(se[good].sum()); day_acc[1] += int(good.sum())
                        for g_, e_ in zip(gids[sv][good], se[good]):
                            sa = station_acc[(int(g_), vname, k_)]; sa[0] += float(e_); sa[1] += 1
                        for li, e_ in zip(ht["station_idx"][sv][good], se[good]):
                            la_ = local_acc[(int(li), vname, k_)]; la_[0] += float(e_); la_[1] += 1
    w, sd = ctx.stats["weights"], ctx.stats["std"]
    score_m = MT.score_from_sse(sse_m, den, w, sd); score_nc = MT.score_from_sse(sse_nc, den, w, sd); score_bg = MT.score_from_sse(sse_bg, den, w, sd)
    rep_ok = bool(n == 1460 and max_rel == 0.0 and strata_ok and score_m == old_res["best_score"] and abs(score_nc - X.A0_BEST[SEED]["score_2021"]) < 1e-12 and abs(score_bg - X.BG_SCORE_2021) < 1e-12)
    # name roster from the gid accumulator (inverse table): unique held-out stations with ≥1 scored report per variable over 2021
    inv = {v: k for k, v in tbl["gid"].items()}
    names_by_var = {vname: sorted({inv[g_] for (g_, vv, k_) in station_acc if vv == vname and k_ == "META_ema"}) for vname in ("T2M", "U10", "V10", "MSLP")}
    all_names = set().union(*[set(v) for v in names_by_var.values()])
    n_local = len(local_idx_count)
    ARMS_H = ("bg", "nc", "META_ema")
    station_eq = {f"{vname}:{k_}": (math.sqrt(np.mean([sa[0] / sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_])) if any(True for (g_, vv, k2) in station_acc if vv == vname and k2 == k_) else None) for vname in ("T2M", "U10", "V10", "MSLP") for k_ in ARMS_H}
    report_eq = {f"{vname}:{k_}": (math.sqrt(sum(sa[0] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_) / sum(sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_)) if any(True for (g_, vv, k2) in station_acc if vv == vname and k2 == k_) else None) for vname in ("T2M", "U10", "V10", "MSLP") for k_ in ARMS_H}
    old_counts = {k_: v["n"] for k_, v in old_held["all"].items()}
    new_counts = {f"{vname}:{k_}": sum(sa[1] for (g_, vv, k2), sa in station_acc.items() if vv == vname and k2 == k_) for vname in ("T2M", "U10", "V10", "MSLP") for k_ in ("bg", "nc", "META_ema")}
    counts_match = all(new_counts[k_] == old_counts[k_] for k_ in new_counts if k_ in old_counts)
    old_rmse_match = all(abs(report_eq[k_] - old_held["all"][k_]["rmse"]) <= 1e-9 * max(1.0, old_held["all"][k_]["rmse"]) for k_ in report_eq if k_ in old_held["all"])
    R.atomic_json(f1_dir() / "meta_replay_per_cycle_2021.json", {"score": {"META_ema": score_m, "nc": score_nc, "bg": score_bg}, "cycles": n, "den": den, "per_cycle": per})
    R.atomic_json(f1_dir() / "heldout_per_day_2021.json", {k: {"se": v[0], "n": v[1]} for k, v in per_day.items()})
    out = {"old_best_pt_sha256": sha, "sha_ok": ok_sha, "old_best_step": int(ck["best_step"]), "old_result_best_step": old_res["best_step"], "pinned_commit": fixref.PINNED, "pinned_model_source_sha256": fixref.pinned_model_sha(),
           "bitwise_pinned_vs_fixed": bitwise, "full_replay_2021": {"cycles": n, "score_META_ema": score_m, "old_recorded_best": old_res["best_score"], "score_matches": score_m == old_res["best_score"], "score_nc": score_nc, "score_bg": score_bg, "score_META_raw_not_in_F1": "RAW-last scored in F3",
                                                                     "per_cycle_sse_max_rel_diff_vs_old_selected": max_rel, "per_cycle_nc_max_rel_diff": max_rel_nc, "strata_bitwise_vs_old_selected": bool(strata_ok), "seconds": round(time.time() - t1, 1), "gpu_seconds": round(gpu_s, 1),
                                                                     "seconds_per_cycle": round((time.time() - t1) / max(n, 1), 3)},
           "verdict": None, "seconds": round(time.time() - t0, 1)}
    out["verdict"] = "META_REUSE_VERIFIED" if (ok_sha and bitwise["forward"] and bitwise["features"] and bitwise["grads"] and bitwise["optimizer_trajectory_3_steps"] and rep_ok) else "META_REUSE_FAILED"
    out["ok"] = out["verdict"] == "META_REUSE_VERIFIED"
    R.atomic_json(f1_dir() / "meta_reuse.json", out)
    audit = {"stations_table": {k: tbl[k] for k in ("sha256", "path", "n", "n_heldout", "n_context")}, "cycles": len(id_rows), "time_mismatches": time_mismatch, "context_heldout_name_overlaps": overlap, "heldout_roles_not_in_frozen_list": roles_bad,
             "roster": {"n_unique_heldout_names_reporting_2021": len(all_names), "per_variable": {v: len(names_by_var[v]) for v in names_by_var}, "sha256_sorted_names": R.sha256_text("\n".join(sorted(all_names))), "per_variable_sha256": {v: R.sha256_text("\n".join(names_by_var[v])) for v in names_by_var},
                        "subset_of_frozen_1137": all(tbl["role"].get(nm) == "heldout" for nm in all_names), "frozen_list_sha256_sorted_heldout": R.sha256_text("\n".join(sorted(held_list)))},
             "local_index_error_reproduction": {"distinct_local_station_idx_across_2021": n_local, "true_unique_names": len(all_names), "old_report_claimed_stations": 5150, "note": "the original scorer aggregated by the per-cycle LOCAL station_idx: n_local counts distinct local positions, not stations"},
             "report_weighted_counts": {"new": new_counts, "old_record": old_counts, "match": counts_match}, "report_weighted_rmse_META_ema": report_eq, "old_report_weighted_rmse_match": old_rmse_match,
             "station_equal_rmse_by_gid": station_eq, "per_cycle_rows": id_rows, "window": "t−1h < obs ≤ t, receipt ≤ t+30 min, V1 bilinear at the station at t, same records for every arm", "seconds": round(time.time() - t0, 1)}
    audit["ok"] = bool(not time_mismatch and not overlap and not roles_bad and audit["roster"]["subset_of_frozen_1137"] and counts_match and old_rmse_match and len(all_names) <= F["n_heldout_list"])
    R.atomic_json(f1_dir() / "heldout_identity_audit.json", audit); ledger("F1-meta-reuse-replay-and-heldout-identity", t0, ok=out["ok"] and audit["ok"], replay=out["full_replay_2021"]["gpu_seconds"])
    return out, audit


# ---------------------------------------------------------------------------------------------- 6. resource bench
def bench(ctx, replay) -> dict:
    t0 = time.time(); order = TR.sample_order(SEED, 0); all_train = sorted(c["sample_id"] for c in XB.R1bBinding("r1b_metadata").calendar_rows(role="da_train"))
    ids = [all_train[i] for i in order[:32]] * 4
    out = X.RUN_DIR / "f1/bench_run"; import shutil; shutil.rmtree(out, ignore_errors=True)
    tr = TR.Trainer("REAL", SEED, out, guard=False, workers=4, trial=True, train_ids=ids, val_ids=EVAL_SMOKE[:1], verify_shards=False, obs_stats_path=OLD / "b1/obs_stats_s42.json")
    seg = tr.run(stop_after_steps=128); hist = [json.loads(l) for l in (out / "training.jsonl").read_text().splitlines() if l.strip()]
    rows = [h for h in hist if h["step"] > 1]; step_med = float(np.median([h["step_s"] for h in rows])); wait = float(np.mean([h["data_wait_s"] for h in rows]))
    cold = seg["data_seconds"] / max(seg["step"], 1)                                                                             # the first epoch is HDD-bound (cold cache): measured over the whole segment
    vpc = replay["full_replay_2021"]["seconds_per_cycle"]; f2_train = 43840 * (step_med + max(wait, cold)) / 3600; f2_val = 10 * 1460 * vpc / 3600
    used_before_f2 = X.gpu_hours_used(); budget = F["budget_gpu_h"]
    f3_est = 1460 * vpc * 2 / 3600 + 0.05                                                                                       # one A0+4-arm pass with held-out (~2× the META replay) + decide
    proj = {"step_s_median_128": step_med, "data_wait_s_mean": wait, "cold_data_s_per_step_segment": cold, "val_seconds_per_cycle_replay": vpc, "peak_MiB": seg["peak_MiB"],
            "F2_real_s42_estimate_h": round(f2_train + f2_val, 3), "F3_estimate_h": round(f3_est, 3), "gpu_hours_used_before_F2": round(used_before_f2, 3), "budget": budget,
            "F2_fits": bool(f2_train + f2_val <= budget["F2"]), "total_fits": bool(used_before_f2 + f2_train + f2_val + f3_est <= budget["total"]), "meta_retrain_needed": False,
            "note": "old s42 formal arms took 3.29 GPU·h each; the estimate uses the measured 128-step median + the cold-cache data wait of the whole segment + the replay validation cost"}
    proj["ok"] = bool(proj["F2_fits"] and proj["total_fits"]); R.atomic_json(f1_dir() / "resource_bench.json", proj); ledger("F1-resource-bench", t0, ok=proj["ok"], gpu_seconds=seg["gpu_hours_segment"] * 3600)
    shutil.rmtree(out, ignore_errors=True); return proj


def close() -> dict:
    parts = {}
    for name in ("obs_stats_replay.json", "physical_feature_equivalence.json", "sensitivity_gradients.json", "meta_reuse.json", "heldout_identity_audit.json", "resource_bench.json"):
        p = f1_dir() / name
        if not p.exists():
            raise SystemExit(f"F1 part missing: {p}")
        parts[name] = json.loads(p.read_text())
    f0 = json.loads((X.RUN_DIR / "f0/f0_close.json").read_text()) if (X.RUN_DIR / "f0/f0_close.json").exists() else {"passed": False}
    used = X.gpu_hours_used(); f0f1 = X.gpu_hours_used("F0") + X.gpu_hours_used("F1")
    checks = {"f0_regression_passed": bool(f0.get("n_passed", 0) > 0 and f0.get("failed", 1) == 0), "f0_stage_cap_exceeded_recorded": bool(f0.get("f0_gpu_hours_used", 0) > f0.get("f0_budget_gpu_h", 0.2)), "stats_replay": parts["obs_stats_replay.json"]["ok"], "physical_feature_equivalence": parts["physical_feature_equivalence.json"]["ok"], "sensitivity": parts["sensitivity_gradients.json"]["ok"],
              "meta_reuse": parts["meta_reuse.json"]["ok"], "meta_verdict": parts["meta_reuse.json"]["verdict"], "heldout_identity": parts["heldout_identity_audit.json"]["ok"], "resource": parts["resource_bench.json"]["ok"],
              "f0_f1_within_0p5h": bool(f0f1 <= 0.5 + 1e-9)}
    ready = {"experiment_id": F["exp_id"], "stage": "F1", "at": R.timestamp(), "git_head": R.git_head(), "run_id": X.RUN_ID, "checks": checks, "gpu_hours": {"F0": round(X.gpu_hours_used("F0"), 4), "F1": round(X.gpu_hours_used("F1"), 4), "f0_f1_total": round(f0f1, 4), "limit_f0_f1": 0.5, "used_total": round(used, 4)},
             "summary": {"stats_replay": {"b1_path_reproduces_locked_sha": parts["obs_stats_replay.json"]["b1_path_reproduces_locked_sha"], "max_abs_diff_independent": parts["obs_stats_replay.json"]["max_abs_diff"]},
                         "equivalence": {k: parts["physical_feature_equivalence.json"][k] for k in ("h_phys_vs_v1_float64", "h_norm_vs_v1_float64", "d_norm_vs_v1_float64", "y_norm_max_abs_err")},
                         "d_norm_REAL": parts["physical_feature_equivalence.json"]["d_norm_distribution_REAL"],
                         "sensitivity": {k: parts["sensitivity_gradients.json"][k] for k in ("base_untouched", "all_real_respond", "all_meta_invariant", "all_dL_dy_nonzero", "all_encoder_grads_nonzero", "reset_ok", "init_sha_after_reset")},
                         "meta_reuse": {k: parts["meta_reuse.json"][k] for k in ("verdict", "bitwise_pinned_vs_fixed", "full_replay_2021")},
                         "heldout": {k: parts["heldout_identity_audit.json"][k] for k in ("roster", "local_index_error_reproduction", "report_weighted_counts", "station_equal_rmse_by_gid")}, "resource": parts["resource_bench.json"]},
             "budget_snapshot": X.budget_snapshot()}
    ready["ok"] = bool(all(v is True or v == "META_REUSE_VERIFIED" for v in checks.values()))
    R.atomic_json(f1_dir() / "ready.json", ready); X.set_state("F1_READY_FOR_S42" if ready["ok"] else "F1_BLOCKED", ready_sha256=R.sha256_file(f1_dir() / "ready.json"))
    if not ready["ok"]:
        X.mark_blocked("BLOCKED_F1", "F1 gate failed — see f1/ready.json")
    return ready


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=("all", "close")); ap.add_argument("--workers", type=int, default=X.BUDGET["cpu_workers"]); a = ap.parse_args()
    X.require_run_id(); X.ensure_run_root()
    if X.blocked():
        raise SystemExit(f"BLOCKED: {X.blocked()}")
    if a.phase == "close":
        g = close(); print("F1_CLOSE", json.dumps({"ok": g["ok"], "checks": g["checks"], "gpu_hours": g["gpu_hours"]})); return 0 if g["ok"] else 1
    st = X.read_state()
    f0c = json.loads((X.RUN_DIR / "f0/f0_close.json").read_text()) if (X.RUN_DIR / "f0/f0_close.json").exists() else {}
    f0_reg_ok = bool(f0c.get("n_passed", 0) > 0 and f0c.get("failed", 1) == 0 and not f0c.get("failed_names"))
    # F0 entry: regression passed (tests) — the F0 STAGE cap (0.2 h) was exceeded by the first regression attempt (recorded in f0/protocol.json
    # f0_budget_accounting as a deviation); the §3 readiness gate is the F0+F1 COMBINED cap (≤ 0.5 h), enforced here and at F1 close.
    if st.get("state") != "F0_PREREGISTERED" or not f0_reg_ok:
        raise SystemExit(f"F1 requires F0_PREREGISTERED with a passed F0 regression (f0_close.json), found {st.get('state')!r}")
    if X.gpu_hours_used("F0") + X.gpu_hours_used("F1") > 0.5:
        X.mark_blocked("BLOCKED_RESOURCE", "F0+F1 combined cap (0.5 h) already exhausted before F1"); raise SystemExit("BLOCKED_RESOURCE")
    dev, device = gpu_setup(); X.ledger_add("note", stage="F1-start", device=dev, git_head=R.git_head(), code_sha256=X.research_code_sha256()["sha256"])
    ctx = Ctx(device); t_all = time.time()
    def guard():
        if X.gpu_hours_used("F0") + X.gpu_hours_used("F1") > 0.5 + 1e-9:
            X.mark_blocked("BLOCKED_RESOURCE", f"F0+F1 combined cap exceeded during F1: {X.gpu_hours_used('F0') + X.gpu_hours_used('F1'):.4f} h > 0.5"); raise SystemExit("BLOCKED_RESOURCE")
    def done(name):
        p_ = f1_dir() / name
        return p_.exists() and json.loads(p_.read_text()).get("ok") is True
    s1 = json.loads((f1_dir() / "obs_stats_replay.json").read_text()) if done("obs_stats_replay.json") else stats_replay(ctx, a.workers); guard(); print("STATS", json.dumps({"ok": s1["ok"], "sha_reproduced": s1["b1_path_reproduces_locked_sha"], "max_abs_diff": s1["max_abs_diff"]}), flush=True)
    s2 = json.loads((f1_dir() / "physical_feature_equivalence.json").read_text()) if done("physical_feature_equivalence.json") else equivalence(ctx, a.workers); guard(); print("EQUIV", json.dumps({"ok": s2["ok"], "h_phys": s2["h_phys_vs_v1_float64"], "d": s2["d_norm_vs_v1_float64"], "y": s2["y_norm_max_abs_err"]}), flush=True)
    s3 = json.loads((f1_dir() / "sensitivity_gradients.json").read_text()) if done("sensitivity_gradients.json") else sensitivity(ctx); guard(); print("SENS", json.dumps({k: s3[k] for k in ("ok", "base_untouched", "all_real_respond", "all_meta_invariant", "all_dL_dy_nonzero", "all_encoder_grads_nonzero", "reset_ok")}), flush=True)
    s4, s5 = meta_replay(ctx, a.workers); guard(); print("META_REUSE", json.dumps({"verdict": s4["verdict"], "bitwise": s4["bitwise_pinned_vs_fixed"], "replay": {k: s4["full_replay_2021"][k] for k in ("score_META_ema", "score_matches", "per_cycle_sse_max_rel_diff_vs_old_selected", "strata_bitwise_vs_old_selected", "seconds_per_cycle")}}), flush=True)
    print("HELDOUT", json.dumps({"ok": s5["ok"], "roster": s5["roster"], "local_vs_true": s5["local_index_error_reproduction"], "counts_match": s5["report_weighted_counts"]["match"], "old_rmse_match": s5["old_report_weighted_rmse_match"], "station_equal": s5["station_equal_rmse_by_gid"]}), flush=True)
    s6 = bench(ctx, s4); guard(); print("BENCH", json.dumps(s6), flush=True)
    g = close(); print("F1_CLOSE", json.dumps({"ok": g["ok"], "checks": g["checks"], "gpu_hours": g["gpu_hours"], "wall_s": round(time.time() - t_all, 1)})); return 0 if g["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
