#!/usr/bin/env python3
"""Summarise Step 8.5 (step8_5_scaling_da12): locked 2022 evaluation + training curves + selection.

  python scripts/summarize_step8_5_scaling.py [--split validation|locked] [--out outputs/step8_5_scaling_da12/summary]

Conventions (pre-registered, inherited from Step 7/8):
  * global T2M: cos-lat weighted SSE pooled over all selected cycles, then sqrt; per seed separately,
    seeds averaged arithmetically; never average daily RMSE;
  * 82-channel score: error_balanced.metrics with the da_09 frozen loss weights and physical_std;
    per-channel physical RMSE uses the actual input_std of the evaluated experiment;
  * moving block bootstrap over dates: 7-day blocks, 5000 replicates, rng default_rng([20261202, L]);
    3/14-day sensitivity; the same date indices for all arms/seeds; differences and differences-in-
    differences recomputed per replicate; 95% percentile intervals;
  * held-out stations: per-report pooled RMSE, per-station equal weight, distance strata (Step 8).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import step8_5_scaling_lib as lib  # noqa: E402
from error_balanced import metrics  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402

N_BOOT, BOOT_SEED, BLOCKS = 5000, 20261202, (7, 3, 14)
DIST_BINS = [0, 25, 50, 100, 300, 1000, np.inf]
CH = {"t2m": 2, "u10": 0, "v10": 1, "mslp": 3}


def mbb_indices(n, L, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng([seed, L])
    n_blocks = -(-n // L)
    starts = rng.integers(0, n - L + 1, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(n_boot, -1)[:, :n]


def mbb_weights(n, L, n_boot=N_BOOT, seed=BOOT_SEED):
    idx = mbb_indices(n, L, n_boot, seed)
    W = np.zeros((n_boot, n))
    for b in range(n_boot):
        W[b] = np.bincount(idx[b], minlength=n)
    return W


def rmse_rep(sse, w, idx):
    """sse (N,G), w (N,) -> (n_boot, G)."""
    return np.sqrt(sse[idx].sum(1) / w[idx].sum(1)[:, None])


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def load_per_cycle(path):
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    recs.sort(key=lambda r: r["valid_utc"])
    return recs


def groups_present(recs, pattern_fn):
    return [g for g in recs[0]["sse_n"] if pattern_fn(g)]


def summarise_locked(recs, out_dir, selection):
    names = list(recs[0]["sse_n"].keys())
    N = len(recs)
    sse_t2m = {g: np.array([r["t2m_sse"][g] for r in recs]) for g in names}
    sse_n = {g: np.array([r["sse_n"][g] for r in recs]) for g in names}           # (N, 82)
    w = np.array([r["den"] for r in recs])
    dist_sse = {g: np.array([r["dist_sse"][g] for r in recs]) for g in names}    # (N, 4, 3)
    dist_den = np.array([recs[0]["dist_den"]])                                     # (4, 3)
    st_sse = {g: np.array([r["st_sse"][g] for r in recs]) for g in names}         # (N, 2, 3)
    st_n = np.array([r["st_n"] for r in recs]).sum(0)                              # (2,)
    stats = lib.loss_statistics(); loss_w = stats["loss_weights"]; phys_std = np.array(stats["physical_std"])
    norm = json.loads((lib.AIFS_EXP / "normalization.json").read_text()); input_std = np.array(norm["input_std"])
    point = {g: float(np.sqrt(sse_t2m[g].sum() / w.sum())) for g in names}
    score82 = {g: float(metrics(sse_n[g].sum(0), w.sum(), loss_w, phys_std, CHANNELS)["score"]) for g in names}
    per_ch = {g: np.sqrt(sse_n[g].sum(0) / w.sum()) * input_std for g in names}  # physical units (actual std)
    dist_rmse = {g: np.sqrt(dist_sse[g].sum(0) / dist_den).tolist() for g in names}  # (4, 3) legacy da_09 std in dist_sse
    st_rmse = {g: np.sqrt(st_sse[g].sum(0) / np.maximum(st_n, 1)[:, None]).tolist() for g in names}
    # ---- bootstrap over dates (same idx for everything) ----
    boot = {}
    idx7 = mbb_indices(N, 7)
    rep = {g: rmse_rep(sse_t2m[g][:, None], w, idx7)[:, 0] for g in names}
    pairs = {}
    def add_pair(label, a, b):  # RMSE(a) - RMSE(b)
        pairs[label] = {"point": point[a] - point[b], "s42": None, "s43": None, "mean": None, "ci": ci(rep[a] - rep[b]), "boot_mean": float((rep[a] - rep[b]).mean())}
    seed_pairs = {}
    for scale in lib.SCALES:
        for s in lib.SEEDS:
            a, b = f"{scale}_nc_s{s}", f"{scale}_da_s{s}"
            if a in names and b in names:
                seed_pairs[f"{scale}_s{s}"] = (a, b)
    G = {}
    for scale in lib.SCALES:
        if all(f"{scale}_s{s}" in seed_pairs for s in lib.SEEDS):
            a42, b42 = seed_pairs[f"{scale}_s42"]; a43, b43 = seed_pairs[f"{scale}_s43"]
            d42, d43 = rep[a42] - rep[b42], rep[a43] - rep[b43]
            G[scale] = {"s42": point[a42] - point[b42], "s43": point[a43] - point[b43], "mean": 0.5 * (point[a42] - point[b42] + point[a43] - point[b43]),
                        "ci_mean": ci(0.5 * (d42 + d43)), "ci_s42": ci(d42), "ci_s43": ci(d43),
                        "rel_pct_mean": 100 * 0.5 * (point[a42] - point[b42] + point[a43] - point[b43]) / (0.5 * (point[a42] + point[a43]))}
    did = {}
    for s in ("small", "base"):
        if s in G and "tiny" in G:
            terms = []
            for sd in lib.SEEDS:
                a, b = seed_pairs[f"{s}_s{sd}"]; c, d = seed_pairs[f"tiny_s{sd}"]
                terms.append(rep[a] - rep[b] - rep[c] + rep[d])
            did[f"G({s})-G(tiny)"] = {"mean": G[s]["mean"] - G["tiny"]["mean"], "ci_mean": ci(0.5 * (terms[0] + terms[1])),
                                      "s42": G[s]["s42"] - G["tiny"]["s42"], "s43": G[s]["s43"] - G["tiny"]["s43"]}
    sel_scale = selection.get("selected_scale") if selection else None
    controls = {}
    if sel_scale:
        for s in lib.SEEDS:
            da, ncw, dam = f"{sel_scale}_da_s{s}", f"{sel_scale}_ncwide_s{s}", f"{sel_scale}_dameta_s{s}"
            if ncw in names and da in names:
                controls[f"NCwide_minus_DAraw_s{s}"] = {"point": point[ncw] - point[da], "ci": ci(rep[ncw] - rep[da])}
            if dam in names and da in names:
                controls[f"DAmeta_minus_DAraw_s{s}"] = {"point": point[dam] - point[da], "ci": ci(rep[dam] - rep[da])}
            if dam in names and f"{sel_scale}_nc_s{s}" in names:
                controls[f"NC_minus_DAmeta_s{s}"] = {"point": point[f"{sel_scale}_nc_s{s}"] - point[dam], "ci": ci(rep[f"{sel_scale}_nc_s{s}"] - rep[dam])}
        for key in ("NCwide_minus_DAraw", "DAmeta_minus_DAraw", "NC_minus_DAmeta"):
            if f"{key}_s42" in controls:
                k42, k43 = f"{key}_s42", f"{key}_s43"
                v = 0.5 * (controls[k42]["point"] + controls[k43]["point"])
                if k42 in controls and k43 in controls:
                    a, b = {"NCwide_minus_DAraw": (f"{sel_scale}_ncwide_s42", f"{sel_scale}_da_s42"),
                            "DAmeta_minus_DAraw": (f"{sel_scale}_dameta_s42", f"{sel_scale}_da_s42"),
                            "NC_minus_DAmeta": (f"{sel_scale}_nc_s42", f"{sel_scale}_dameta_s42")}[key]
                    a3, b3 = a.replace("s42", "s43"), b.replace("s42", "s43")
                    controls[key + "_mean"] = {"mean": v, "ci": ci(0.5 * (rep[a] - rep[b] + rep[a3] - rep[b3]))}
    anchors = {g: point[g] for g in ("background", "da12_s42", "da12_s43", "nc12_s42", "nc12_s43") if g in names}
    anchor_G = None
    if "da12_s42" in names and "nc12_s42" in names:
        anchor_G = {"s42": point["nc12_s42"] - point["da12_s42"], "s43": point["nc12_s43"] - point["da12_s43"],
                    "mean": 0.5 * (point["nc12_s42"] - point["da12_s42"] + point["nc12_s43"] - point["da12_s43"]),
                    "ci_mean": ci(0.5 * (rep["nc12_s42"] - rep["da12_s42"] + rep["nc12_s43"] - rep["da12_s43"])),
                    "ci_s42": ci(rep["nc12_s42"] - rep["da12_s42"]), "ci_s43": ci(rep["nc12_s43"] - rep["da12_s43"])}
    # fixed last-step (no selection) variants
    last = {g: point[g] for g in names if g.endswith("_last")}
    # sensitivity block lengths for the main G means
    sens = {}
    for L in (3, 14):
        idxL = mbb_indices(N, L); repL = {g: rmse_rep(sse_t2m[g][:, None], w, idxL)[:, 0] for g in names}
        sens[L] = {}
        for scale in lib.SCALES:
            if scale in G:
                a42, b42 = seed_pairs[f"{scale}_s42"]; a43, b43 = seed_pairs[f"{scale}_s43"]
                sens[L][scale] = ci(0.5 * (repL[a42] - repL[b42] + repL[a43] - repL[b43]))
        if anchor_G is not None:
            sens[L]["anchor"] = ci(0.5 * (repL["nc12_s42"] - repL["da12_s42"] + repL["nc12_s43"] - repL["da12_s43"]))
    # held-out station T2M (Step 8 conventions; only when the per-cycle file carries per-report values)
    held = heldout_summary(recs, names) if "heldout_t2m" in recs[0] else None
    summary = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "cycles": N, "first": recs[0]["valid_utc"], "last": recs[-1]["valid_utc"],
               "groups": names, "t2m_rmse_K": point, "score_82ch": score82, "anchors_2022": anchors, "anchor_G": anchor_G,
               "G_by_scale": G, "difference_in_differences": did, "controls_selected_scale": controls, "selected_scale": sel_scale,
               "last_step_t2m": last, "surface_rmse": {g: {k: float(per_ch[g][c]) for k, c in CH.items()} for g in names},
               "upper_air": {g: {ch: float(per_ch[g][i]) for ch, i in (("v@50", CHANNELS.index("v_component_of_wind@50hPa")), ("w@50", CHANNELS.index("vertical_velocity@50hPa")), ("w@100", CHANNELS.index("vertical_velocity@100hPa")))} for g in names},
               "dist_rmse_t2m_legacy_std": {g: dist_rmse[g] for g in names}, "station_role_rmse_t2m": {g: st_rmse[g] for g in names}, "station_n": st_n.tolist(),
               "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "block_sensitivity_G_mean": {str(L): sens[L] for L in sens}},
               "heldout_station_t2m": held}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary_locked.json").write_text(json.dumps(summary, indent=1))
    return summary


def heldout_summary(recs, names, arms=None):
    """Per-report pooled / per-station equal-weight RMSE vs held-out METAR T2M, with MBB."""
    arms = arms or [g for g in names if not g.endswith("_last")]
    h = [r["heldout_t2m"] for r in recs]
    n = len(recs)
    t_obs = [np.array(x["t_obs"]) for x in h]
    cnt = np.array([len(t) for t in t_obs])
    stations = [np.array(x["station"]) for x in h]
    all_st = sorted({s for x in stations for s in x}); s_index = {s: i for i, s in enumerate(all_st)}
    dist = np.array([x["dist_any_km"] for x in h], dtype=object)
    out = {"n_reports": int(cnt.sum()), "n_stations": len(all_st), "arms": arms, "rmse_pooled": {}, "station_equal": {}, "G_mean": None}
    W = mbb_weights(n, 7)
    E = {}
    for a in arms + ["era5"]:
        hv = [np.array(x["h"][a]) for x in h]
        e = np.concatenate([hv_ - t for hv_, t in zip(hv, t_obs)]) if all(len(x["h"].get(a, [])) == len(t) for x, t in zip(h, t_obs)) else None
        if e is None:
            continue
        sse_d = np.array([np.sum((np.array(x["h"][a]) - t) ** 2) for x, t in zip(h, t_obs)])
        out["rmse_pooled"][a] = float(np.sqrt(sse_d.sum() / cnt.sum()))
        E[a] = (sse_d, [np.array(x["h"][a]) - t for x, t in zip(h, t_obs)])
        sse_ds = np.zeros((n, len(all_st))); cnt_ds = np.zeros((n, len(all_st)))
        for d, (x, t) in enumerate(zip(h, t_obs)):
            if len(t) == 0:
                continue
            si = np.array([s_index[s] for s in x["station"]])
            np.add.at(sse_ds[d], si, (np.array(x["h"][a]) - t) ** 2); np.add.at(cnt_ds[d], si, 1)
        tot = cnt_ds.sum(0); mse_s = sse_ds.sum(0) / np.maximum(tot, 1)
        out["station_equal"][a] = float(np.sqrt(mse_s[tot > 0].mean()))
    rep = {a: np.sqrt(W @ E[a][0] / (W @ cnt)) for a in E}
    if all(f"nc12_s{s}" in E and f"da12_s{s}" in E for s in lib.SEEDS):
        out["anchor_G_mean"] = {"mean": 0.5 * sum(out["rmse_pooled"][f"nc12_s{s}"] - out["rmse_pooled"][f"da12_s{s}"] for s in lib.SEEDS), "ci": ci(0.5 * (rep["nc12_s42"] - rep["da12_s42"] + rep["nc12_s43"] - rep["da12_s43"]))}
    G = {}
    for scale in lib.SCALES:
        if all(f"{scale}_nc_s{s}" in E and f"{scale}_da_s{s}" in E for s in lib.SEEDS):
            G[scale] = {"s42": out["rmse_pooled"][f"{scale}_nc_s42"] - out["rmse_pooled"][f"{scale}_da_s42"],
                        "s43": out["rmse_pooled"][f"{scale}_nc_s43"] - out["rmse_pooled"][f"{scale}_da_s43"],
                        "mean": 0.5 * sum(out["rmse_pooled"][f"{scale}_nc_s{s}"] - out["rmse_pooled"][f"{scale}_da_s{s}"] for s in lib.SEEDS),
                        "ci_mean": ci(0.5 * (rep[f"{scale}_nc_s42"] - rep[f"{scale}_da_s42"] + rep[f"{scale}_nc_s43"] - rep[f"{scale}_da_s43"]))}
    out["G_by_scale"] = G
    # distance strata (per-report pooled, selected-scale + anchors)
    bins = np.array([np.array(x, dtype=float) for x in dist], dtype=object)
    strata = {}
    for a in arms:
        if a not in E:
            continue
        strata[a] = []
        for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
            s_ = 0.; c_ = 0
            for x, t in zip(h, t_obs):
                if len(t) == 0:
                    continue
                dd = np.array(x["dist_any_km"]); m = (dd >= lo) & (dd < hi)
                if m.any():
                    s_ += ((np.array(x["h"][a]) - t)[m] ** 2).sum(); c_ += int(m.sum())
            strata[a].append({"bin_km": [lo, hi], "n": c_, "rmse": float(np.sqrt(s_ / c_)) if c_ else None})
    out["distance_strata"] = strata
    return out


def training_curves(out_dir):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = []
    for p in sorted(lib.OUT.glob("runs/*/*/seed*/validation.jsonl")):
        cfg = json.loads((p.parent / "config.json").read_text())
        for l in p.read_text().splitlines():
            r = json.loads(l)
            rows.append({"scale": cfg["scale"], "arm": cfg["arm"], "seed": cfg["seed"], "step": r["step"], "epoch": r.get("epoch"),
                         "score": r["score"], "t2m": r["physical_rmse_by_channel"]["2m_temperature"], "lr": r["learning_rate"]})
        ep = p.parent / "epochs.jsonl"
        if ep.exists():
            for l in ep.read_text().splitlines():
                r = json.loads(l); rows.append({"scale": cfg["scale"], "arm": cfg["arm"], "seed": cfg["seed"], "step": r["step"], "epoch": r["epoch"],
                                                 "train_loss_mean": r["train_loss_mean"], "clip_fraction": r["clip_fraction"], "epoch_wall_seconds": r["epoch_wall_seconds"], "kind": "epoch"})
    (out_dir / "training_curves.json").write_text(json.dumps(rows, indent=0))
    val = [r for r in rows if "score" in r]
    if not val:
        return rows
    hist = json.loads((lib.OUT / "audit/historical_epochs.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for scale, mk in (("tiny", "o"), ("small", "s"), ("base", "^")):
        for arm, color in (("nc", "tab:blue"), ("da", "tab:red")):
            for seed, ls in ((42, "-"), (43, "--")):
                rr = [r for r in val if r["scale"] == scale and r["arm"] == arm and r["seed"] == seed]
                if rr:
                    axes[0].plot([r["step"] / lib.TRAIN_CYCLES for r in rr], [r["score"] for r in rr], ls, marker=mk, ms=3, color=color, alpha=.8, label=f"{scale} {arm} s{seed}")
                    axes[1].plot([r["step"] / lib.TRAIN_CYCLES for r in rr], [r["t2m"] for r in rr], ls, marker=mk, ms=3, color=color, alpha=.8)
    for arm, color in (("nc", "tab:blue"), ("da", "tab:red")):
        for seed, ls in ((42, "-"), (43, "--")):
            rr = [r for r in hist if r["arm"] == arm and r["seed"] == seed]
            axes[0].plot([r["epoch"] for r in rr], [r["val_score"] for r in rr], ls, color="k", alpha=.5, label=f"da_12 hist {arm} s{seed}")
            axes[1].plot([r["epoch"] for r in rr], [r["val_t2m_rmse_K"] for r in rr], ls, color="k", alpha=.5)
    axes[0].set_title("2021 full-validation 82-ch score"); axes[1].set_title("2021 full-validation T2M RMSE (K)")
    for ax in axes: ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(out_dir / "training_curves.png", dpi=130); plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=lib.OUT / "summary")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((lib.OUT / "selection.json").read_text()) if (lib.OUT / "selection.json").exists() else None
    rows = training_curves(a.out)
    pc = lib.OUT / "evaluation/per_cycle_2022_o0.jsonl"
    locked = None
    if pc.exists():
        recs = load_per_cycle(pc)
        locked = summarise_locked(recs, a.out, selection)
    # run ledger (training results, 2021 selection metrics)
    ledger = []
    for p in sorted(lib.OUT.glob("runs/*/*/seed*/result.json")):
        r = json.loads(p.read_text()); cfg = json.loads((p.parent / "config.json").read_text())
        ledger.append({"scale": r["scale"], "arm": r["kind"], "seed": r["seed"], "best_step": r["best_step"], "steps": r["steps"],
                       "val_score_best": r["selected_validation"]["score"], "val_t2m_best_K": r["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"],
                       "val_t2m_last_K": r["validation_history"][-1]["t2m_rmse_K"], "val_score_last": r["validation_history"][-1]["score"],
                       "val_t2m_epoch10_K": next((h["t2m_rmse_K"] for h in r["validation_history"] if h["step"] == 10 * lib.TRAIN_CYCLES), None),
                       "val_score_epoch10": next((h["score"] for h in r["validation_history"] if h["step"] == 10 * lib.TRAIN_CYCLES), None),
                       "parameters": r["parameters"], "peak_memory_MiB": r["peak_memory_MiB"], "wall_hours": r["wall_seconds"] / 3600,
                       "training_compute_hours": r["training_compute_seconds"] / 3600, "data_wait_hours": r["data_wait_seconds"] / 3600,
                       "convolution_sha256": r["convolution_sha256"], "checks": r["checks"], "nc_wide_dim": r.get("nc_wide_dim"),
                       "best_sha256": lib.sha256_file(p.parent / "best.pt"), "last_sha256": lib.sha256_file(p.parent / "last.pt") if (p.parent / "last.pt").exists() else None,
                       "epoch10_sha256": lib.sha256_file(p.parent / "epoch10.pt") if (p.parent / "epoch10.pt").exists() else None,
                       "clip_fraction_epochs_mean": float(np.mean([json.loads(l)["clip_fraction"] for l in (p.parent / "epochs.jsonl").read_text().splitlines()])) if (p.parent / "epochs.jsonl").exists() else None})
    (a.out / "run_ledger.json").write_text(json.dumps(ledger, indent=1))
    (a.out / "summary.json").write_text(json.dumps({"selection": selection, "run_ledger": ledger, "locked_2022": locked, "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print(json.dumps({"ledger": [(r["scale"], r["arm"], r["seed"], round(r["val_t2m_best_K"], 6), r["best_step"]) for r in ledger],
                      "locked_t2m": locked and {k: round(v, 6) for k, v in locked["t2m_rmse_K"].items()},
                      "G": locked and locked["G_by_scale"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
