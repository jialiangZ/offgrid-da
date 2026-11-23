#!/usr/bin/env python3
"""Figures for traditional DA v1 (from per-cycle records, no full fields stored).

Produces:
  fig1_surface_rmse.png      pooled surface RMSE by group (T2M/U10/V10/MSLP)
  fig2_distance_profile.png  T2M RMSE vs distance-to-nearest-observation
  fig3_seasonal.png          seasonal T2M RMSE
  fig4_bootstrap.png         paired T2M differences with 95% day-block CI
  fig5_increment_maps.png    example 3D-Var / LETKF / neural increments (one cycle)
  fig6_spread_error.png      LETKF spread/error ratio distribution
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]

COLORS = {"background": "#444444", "nc_s42": "#e87920", "nc_s43": "#f2a65a",
          "da09_s42": "#2563eb", "da09_s43": "#6b93f0",
          "da11_s42": "#0a7d32", "da11_s43": "#4fae6d",
          "var3d": "#b5179e", "letkf": "#7a1fa2", "clim": "#8d99ae",
          "var3d_clim": "#c77dff"}


def fig_surface(pooled, path):
    groups = list(pooled["groups"])
    vars_ = ["t2m", "u10", "v10", "mslp"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, v in zip(axes, vars_):
        vals = [pooled["surface_rmse"][g][v] for g in groups]
        base = pooled["surface_rmse"]["background"][v]
        ax.bar(range(len(groups)), vals, color=[COLORS.get(g, "#888") for g in groups])
        ax.axhline(base, color="k", ls="--", lw=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{v.upper()} RMSE")
        ax.set_ylabel("RMSE")
        for i, val in enumerate(vals):
            ax.text(i, val, f"{(val/base-1)*100:+.1f}%", ha="center", va="bottom", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_distance(pooled, path):
    groups = [g for g in pooled["groups"] if g in ("background", "da11_s42", "var3d", "letkf", "clim")]
    keys = list(pooled["dist_rmse"]["background"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(keys) - 1)  # bins with a finite upper edge are ascending
    labels = [k.replace(".0", "") for k in keys[:-1]] + ["1000+"]
    for g in groups:
        vals = [pooled["dist_rmse"][g][k]["t2m"] for k in keys]
        ax.plot(np.arange(len(keys)), vals, "o-", label=g, color=COLORS.get(g))
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("distance to nearest context observation (km)")
    ax.set_ylabel("T2M RMSE (K)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_seasonal(pooled, path):
    groups = pooled["groups"]
    seasons = ("DJF", "MAM", "JJA", "SON")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.8 / len(groups)
    for i, g in enumerate(groups):
        vals = [pooled["season_rmse"][g][s]["t2m"] for s in seasons]
        ax.bar(np.arange(4) + (i - len(groups) / 2 + 0.5) * width, vals, width,
               label=g, color=COLORS.get(g))
    ax.set_xticks(range(4))
    ax.set_xticklabels(seasons)
    ax.set_ylabel("T2M RMSE (K)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_bootstrap(boot, path, reference="background"):
    blocks = sorted({k.split("_block")[-1] for k in boot})
    fig, axes = plt.subplots(1, len(blocks), figsize=(5.2 * len(blocks), 4.4), squeeze=False)
    for ax, blk in zip(axes[0], blocks):
        key = [k for k in boot if k.endswith("_block" + blk)][0]
        data = boot[key]
        names, points, lo, hi = [], [], [], []
        for pair, v in data["paired"].items():
            names.append(pair.replace(reference + "-", ""))
            points.append(v["point"])
            lo.append(v["ci95"][0])
            hi.append(v["ci95"][1])
        y = np.arange(len(names))
        ax.errorbar(points, y, xerr=[np.array(points) - np.array(lo), np.array(hi) - np.array(points)],
                    fmt="o", color="#333")
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel(f"paired T2M RMSE difference (K), {blk}-day block bootstrap")
        ax.set_title(Path(key).name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_spread_error(diag_paths, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, p in diag_paths:
        ratios = []
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                if "spread_error_ratio_t2m" in d:
                    ratios.append(d["spread_error_ratio_t2m"])
        if ratios:
            ax.hist(ratios, bins=40, alpha=0.6, label=f"{name} (median {np.median(ratios):.2f})")
    ax.axvline(1.0, color="k", ls="--")
    ax.set_xlabel("T2M spread / error ratio")
    ax.set_ylabel("cycles")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap", default="")
    ap.add_argument("--diag", action="append", default=[], help="NAME=PATH")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pooled = json.loads(Path(args.pooled).read_text())
    fig_surface(pooled, out / "fig1_surface_rmse.png")
    fig_distance(pooled, out / "fig2_distance_profile.png")
    fig_seasonal(pooled, out / "fig3_seasonal.png")
    if args.bootstrap:
        fig_bootstrap(json.loads(Path(args.bootstrap).read_text()), out / "fig4_bootstrap.png")
    diags = [tuple(x.split("=", 1)) for x in args.diag]
    if diags:
        fig_spread_error(diags, out / "fig6_spread_error.png")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
