#!/usr/bin/env python
"""Phase C0+ §1 (plan @ c8f69b1): what the 12 neighbours actually keep — ACARS nearest K12/24/48 vs pressure-stratified K12/24,
drifting buoys nearest K12/24/48, on the 36 real 2020 validation cycles at 1000 km.

Selection is the production code path (``MultisourceAnalysisModel._select`` via ``_selection``), so the audited indices are the ones the
attention uses.  For every grid cell with >= 1 in-radius candidate ("active cell") and every configuration we record: selected and
candidate counts, independent platforms among the selected tokens and the largest single-platform share, 1-hour slot retention
(slots represented among the selected / among the candidates), nearest and farthest selected distance; globally the fraction of
tokens never selected and the dropped share of in-radius token-cell pairs; A: pressure-layer retention on multi-layer cells and
200–300 hPa wind coverage; D: T2M and MSLP coverage.  Values are cos-lat area weighted (and unweighted) per cycle; the summary
reports median / P10 / P90 over cycles, by phase and by density tercile.  Output: ``c0plus/audit/neighbour_audit*.csv``.

  OMP_NUM_THREADS=32 python scripts/c0plus_neighbour_audit.py [--cycles 36]      # CPU only (run in tmux: ~tens of minutes)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_sources import cache as sc  # noqa: E402
from offgrid_da.obs_sources.common import SOURCES  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

RADIUS = 1000.0
CONFIGS = {"aircraft": [("nearest", 12), ("nearest", 24), ("nearest", 48), ("stratified", 12), ("stratified", 24), ("stratified", 48)],
           "drifter": [("nearest", 12), ("nearest", 24), ("nearest", 48)]}
BAND_EDGES = (300.0, 500.0, 700.0, 850.0)


def wsummary(w, mask, vals):
    """Area-weighted mean of per-active-cell values (vals [N]), unweighted mean, active count; NA when no active cell."""
    act = mask
    if not act.any():
        return float("nan"), float("nan"), 0
    ww = w[act]
    return float((vals[act] * ww).sum() / ww.sum()), float(vals[act].double().mean()), int(act.sum())


def audit_cycle(model, source, block, device, chunk=1024):
    feat = block["features"].to(device).float()[None]; mask = block["mask"].to(device)[None]; loc = block["locations"].to(device).float()[None]
    R = feat.shape[1]
    valid = mask & torch.isfinite(feat).all(-1) & torch.isfinite(loc).all(-1) & (loc[:, :, 0].abs() <= 90)
    plat = pd.factorize(pd.Series(block["platform_ids"]))[0]
    plat = torch.as_tensor(plat, device=device, dtype=torch.long)
    age_h = feat[0, :, 4 if source == "aircraft" else 3]; slot = torch.clamp((age_h * 6).floor(), 0, 5).long()   # age_h column: ACARS 4, drifter 3; 1-hour slots 0..5
    p_hpa = torch.exp2(feat[0, :, 0]) * 500.0
    bands = torch.zeros_like(p_hpa, dtype=torch.long)
    for e in BAND_EDGES:
        bands += (p_hpa >= e).long()
    if source == "aircraft":
        has_T, has_uv, has_MSLP = feat[0, :, 10], feat[0, :, 11], torch.zeros_like(feat[0, :, 10])
        wind200_300 = (p_hpa >= 200) & (p_hpa <= 300) & (has_uv > 0.5)
    else:
        has_T, has_uv, has_MSLP = feat[0, :, 4], feat[0, :, 5], feat[0, :, 6]
        wind200_300 = torch.zeros_like(has_T, dtype=torch.bool)
    lat = torch.linspace(90, -90, 121, device=device); lon = torch.arange(240, device=device) * 1.5
    glat, glon = torch.meshgrid(lat, lon, indexing="ij"); grid = model._xyz(glat.reshape(-1), glon.reshape(-1))
    w = torch.cos(torch.deg2rad(glat.reshape(-1))).clamp_min(0)
    safe = torch.where(valid.unsqueeze(-1), loc, torch.zeros_like(loc)); xyz = model._xyz(safe[:, :, 0], safe[:, :, 1])
    cosine = float(np.cos(RADIUS / 6371.0))
    cfgs = CONFIGS[source]; KMAX = 48
    sel_any = {(sel, k): torch.zeros(R, dtype=torch.bool, device=device) for sel, k in cfgs}
    acc = {c: {kk: torch.zeros(grid.shape[0], dtype=torch.float64, device=device) for kk in ("n_sel", "n_plat", "max_share", "slot_ret", "d_min", "d_max", "layer_ret", "cov200_300", "cov_T", "cov_MSLP")}
           for c in cfgs}
    n_cand = torch.zeros(grid.shape[0], dtype=torch.long, device=device)
    cand_bands = torch.zeros((grid.shape[0], 5), dtype=torch.bool, device=device); cand_slots = torch.zeros((grid.shape[0], 6), dtype=torch.bool, device=device)
    cand_cov = {kk: torch.zeros(grid.shape[0], dtype=torch.bool, device=device) for kk in ("cov200_300", "cov_T", "cov_MSLP")}
    for st in range(0, grid.shape[0], chunk):
        en = min(st + chunk, grid.shape[0])
        sim = torch.einsum("qd,bnd->bqn", grid[st:en], xyz)[0].masked_fill(~valid[0][None, :], -2.)
        inr = sim >= cosine
        n_cand[st:en] = inr.sum(-1)
        for b in range(5):
            cand_bands[st:en, b] = (inr & (bands == b)[None, :]).any(-1)
        for h in range(6):
            cand_slots[st:en, h] = (inr & (slot == h)[None, :]).any(-1)
        cand_cov["cov200_300"][st:en] = (inr & wind200_300[None, :]).any(-1); cand_cov["cov_T"][st:en] = (inr & (has_T > 0.5)[None, :]).any(-1); cand_cov["cov_MSLP"][st:en] = (inr & (has_MSLP > 0.5)[None, :]).any(-1)
        for sel, k in cfgs:
            idx, good = model._select(sim[None], valid, cosine, min(KMAX, R), sel, bands[None] if sel == "stratified" else None)
            idx, good = idx[0, :, :k], good[0, :, :k]                                            # K-k selection = prefix of the K48 ordering
            g = good
            n_sel = g.sum(-1)
            sel_any[(sel, k)][idx[g]] = True
            tok = idx.clamp_min(0)
            d = 6371.0 * torch.arccos(sim.gather(1, tok).clamp(-1, 1))
            d = torch.where(g, d, torch.full_like(d, float("nan")))
            d_min = d.nan_to_num(nan=float("inf")).min(-1).values; d_max = d.nan_to_num(nan=0.).max(-1).values
            pl = plat[tok]; nplat = int(plat.max().item()) + 1
            onehot = torch.zeros(en - st, k, nplat + 1, device=device); onehot.scatter_(2, torch.where(g, pl, nplat)[..., None], 1.)   # pad column nplat for non-selected slots
            n_plat = (onehot[..., :nplat].sum(1) > 0).sum(-1)                                                          # independent platforms among the selected tokens
            max_share = onehot[..., :nplat].sum(1).max(-1).values / n_sel.clamp_min(1)                                # largest single-platform share of the selection
            sel_slots = torch.zeros(en - st, 7, dtype=torch.bool, device=device); sel_slots.scatter_(1, torch.where(g, slot[tok], 6), True)
            slot_ret = sel_slots[:, :6].sum(-1) / cand_slots[st:en].sum(-1).clamp_min(1)
            sel_bands = torch.zeros(en - st, 6, dtype=torch.bool, device=device); sel_bands.scatter_(1, torch.where(g, bands[tok], 5), True)
            layer_ret = sel_bands[:, :5].sum(-1) / cand_bands[st:en].sum(-1).clamp_min(1)
            a = acc[(sel, k)]
            a["n_sel"][st:en] = n_sel; a["n_plat"][st:en] = n_plat; a["max_share"][st:en] = max_share; a["slot_ret"][st:en] = slot_ret
            a["d_min"][st:en] = d_min; a["d_max"][st:en] = d_max; a["layer_ret"][st:en] = layer_ret
            a["cov200_300"][st:en] = (g & wind200_300[tok]).any(-1)
            a["cov_T"][st:en] = (g & (has_T[tok] > 0.5)).any(-1); a["cov_MSLP"][st:en] = (g & (has_MSLP[tok] > 0.5)).any(-1)
    active = n_cand > 0
    rows = []
    base = {"source": source, "valid": str(pd.Timestamp(block["valid_time"])), "hour": pd.Timestamp(block["valid_time"]).hour, "tokens": int(valid.sum()), "n_tokens_raw": int(R),
            "active_area_frac": float((w * active).sum() / w.sum()), "active_cells": int(active.sum()),
            "cand_pairs": int(n_cand.sum()), "cand_p50": float(n_cand[active].float().median()) if active.any() else None, "cand_p95": float(n_cand[active].float().quantile(.95)) if active.any() else None,
            "truncated_cell_frac_area": float((w[active] * (n_cand[active] > 12)).sum() / w[active].sum()) if active.any() else None,
            "platforms_total": int(len(set(block["platform_ids"]))), "cand_layer_cells_frac_area": float((w[active] * (cand_bands.sum(-1)[active] >= 2)).sum() / w[active].sum()) if active.any() else None,
            "cand_slots_mean_area": float((w[active] * cand_slots.sum(-1)[active]).sum() / w[active].sum()) if active.any() else None}
    for kk in ("cov200_300", "cov_T", "cov_MSLP"):
        base[f"cand_{kk}_area"] = float((w[active] * cand_cov[kk][active]).sum() / w[active].sum()) if active.any() else None
    for sel, k in cfgs:
        a = acc[(sel, k)]; r = {**base, "selection": sel, "k": k, "config": f"{sel}_K{k}"}
        r["pairs_dropped_frac"] = 1 - float(a["n_sel"].sum() / n_cand.sum()) if active.any() else None
        r["tokens_never_selected_frac"] = 1 - float(sel_any[(sel, k)].sum() / valid.sum())
        for kk in ("n_plat", "max_share", "slot_ret", "d_min", "d_max", "layer_ret", "cov200_300", "cov_T", "cov_MSLP"):
            wm, um, _ = wsummary(w, active, a[kk]); r[f"{kk}_area"] = wm; r[f"{kk}_unw"] = um
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--threads", type=int, default=32); ap.add_argument("--limit", type=int, default=None); a = ap.parse_args()
    torch.set_num_threads(a.threads); device = torch.device("cpu")
    idx = json.loads((hlib.CONFIGS / "cycle_indices.json").read_text()); cycles = [pd.Timestamp(c) for c in idx["validation_cycles"]]
    if a.limit: cycles = cycles[:a.limit]
    cfg = hlib.build_config("ad_full", 42); model = hlib.make_model(cfg, 42)
    sigs = hlib.cache_signatures(); CP.AUDIT.mkdir(parents=True, exist_ok=True)
    rows = []; t0 = time.time()
    for c in cycles:
        for s in SOURCES:
            block = torch.load(sc.cache_path(s, sigs[s], c), weights_only=False)
            rows += audit_cycle(model, s, block, device)
        print(timestamp(), c, "done", f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(CP.AUDIT / "neighbour_audit_by_cycle.csv", index=False)
    # summary: median / P10 / P90 over cycles (per source × config), overall, by phase and by density tercile
    df["density_tercile"] = df.groupby("source")["tokens"].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
    metrics = [c for c in df.columns if c.endswith("_area") or c.endswith("_unw") or c in ("pairs_dropped_frac", "tokens_never_selected_frac", "tokens", "active_area_frac", "truncated_cell_frac_area")]
    out = []
    for (s, sel, k), g in df.groupby(["source", "selection", "k"]):
        for how, gg in [("all", g)] + [(f"phase{h:02d}", g[g.hour == h]) for h in (0, 6, 12, 18)] + [(f"density_{d}", g[g.density_tercile == d]) for d in ("low", "mid", "high")]:
            r = {"source": s, "selection": sel, "k": k, "config": f"{sel}_K{k}", "stratum": how, "n_cycles": len(gg)}
            for m in metrics:
                v = gg[m].astype(float); r[m + "_p50"] = float(v.median()) if v.notna().any() else None; r[m + "_p10"] = float(v.quantile(.1)) if v.notna().any() else None; r[m + "_p90"] = float(v.quantile(.9)) if v.notna().any() else None
            out.append(r)
    summ = pd.DataFrame(out); summ.to_csv(CP.AUDIT / "neighbour_audit.csv", index=False)
    atomic_json(CP.AUDIT / "neighbour_audit_manifest.json", {"generated": timestamp(), "git_head": git_head(), "cycles": len(cycles), "radius_km": RADIUS, "band_edges_hPa": BAND_EDGES,
                "configs": {k: [f"{s}_K{kk}" for s, kk in v] for k, v in CONFIGS.items()}, "selection_code": "MultisourceAnalysisModel._select (production path)",
                "definitions": {"active_cell": ">=1 in-radius (1000 km) candidate token", "pairs_dropped_frac": "1 - sum(selected)/sum(in-radius candidates)",
                                "tokens_never_selected_frac": "1 - |tokens selected by >=1 active cell| / tokens", "slot_ret": "|1-hour slots among selected| / |among candidates|",
                                "layer_ret": "|pressure bands among selected| / |among candidates| (A)", "cov200_300": "active cell with >=1 selected token 200-300 hPa with wind (A)",
                                "cov_T / cov_MSLP": "active cell with >=1 selected token with T2M / MSLP (D)", "area": "cos-lat weighted over active cells"}, "elapsed_seconds": time.time() - t0})
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)
    print(summ[summ.stratum == "all"][["config", "n_cycles", "tokens_p50", "active_area_frac_p50", "truncated_cell_frac_area_p50", "pairs_dropped_frac_p50", "tokens_never_selected_frac_p50", "n_plat_area_p50", "max_share_area_p50", "slot_ret_area_p50", "d_min_area_p50", "d_max_area_p50", "layer_ret_area_p50", "cov200_300_area_p50", "cov_T_area_p50", "cov_MSLP_area_p50"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
