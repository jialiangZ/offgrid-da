#!/usr/bin/env python3
"""Report figures for obs_time_pilot Phase D-METAR from the summary tables (no recomputation of statistics).

  .venv/bin/python scripts/figures_obs_time.py            # writes outputs/obs_time_pilot/summary/fig_*.png (dpi 300)

Figures
  fig_heatmap_<contrast>_<year>.png  82-channel relative RMSE gain (%; seed mean) — surface panel (±1.5 %) and
                                     upper-air 6×13 panel (±0.5 %), blue = improvement, 7-day block bootstrap CI excluding
                                     zero marked with a dot; exploratory, no multiplicity correction.
  fig_window_gains_<year>.png        grouped bars: G_coverage / G_history / G_total per P0/P1 channel (relative %, seed mean)
  fig_phase_gains_<year>.png         the same three contrasts by UTC phase for T2M / U10 / V10 / MSLP / T@850 / Z500
  fig_G10_G30_<year>.png             G10 vs G30 (DA − NC at 10 vs 30 epochs) and dG per channel
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import obs_time_lib as olib  # noqa: E402

SUMMARY = olib.OUT / "summary"; TABLES = SUMMARY / "tables"
SURF = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
VARS = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"]
VAR_LABEL = {"geopotential": "Z", "u_component_of_wind": "U", "v_component_of_wind": "V", "temperature": "T", "specific_humidity": "q", "vertical_velocity": "w"}
P0 = SURFACE_ORDER = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
P1 = ["u_component_of_wind@850hPa", "v_component_of_wind@850hPa", "u_component_of_wind@500hPa", "v_component_of_wind@500hPa", "u_component_of_wind@250hPa", "v_component_of_wind@250hPa", "temperature@850hPa", "temperature@500hPa", "geopotential@500hPa"]
SHORT = {"10m_u_component_of_wind": "U10", "10m_v_component_of_wind": "V10", "2m_temperature": "T2M", "mean_sea_level_pressure": "MSLP", "u_component_of_wind@850hPa": "U850", "v_component_of_wind@850hPa": "V850", "u_component_of_wind@500hPa": "U500",
         "v_component_of_wind@500hPa": "V500", "u_component_of_wind@250hPa": "U250", "v_component_of_wind@250hPa": "V250", "temperature@850hPa": "T850", "temperature@500hPa": "T500", "geopotential@500hPa": "Z500"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "svg.fonttype": "none"})
CONTRAST_TITLE = {"G10": "G10 = R(NC10) − R(DA10)", "G30": "G30 = R(NC30) − R(DA30)", "dG": "ΔG = G30 − G10", "G_coverage": "G_coverage = R(M1) − R(L6)", "G_history": "G_history = R(L6) − R(H6)", "G_total": "G_total = R(M1) − R(H6)"}


def heatmap(year, sname, contrast, n_seeds):
    f = pd.read_csv(TABLES / f"contrasts82_{year}_{sname}.csv")
    s = f[f.contrast == contrast].set_index("channel")
    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 5, 0.25], wspace=0.08)
    ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1]); cax = fig.add_subplot(gs[2])
    surf = np.array([[s.loc[c, "rel_pct_mean"] for c in SURFACE_ORDER]]).T
    im0 = ax0.imshow(surf, cmap="RdBu", vmin=-1.5, vmax=1.5, aspect="auto")
    ax0.set_xticks([]); ax0.set_yticks(range(4), [SHORT[c] for c in SURFACE_ORDER]); ax0.set_title("surface (±1.5 %)")
    for i in range(4):
        if bool(s.loc[SURFACE_ORDER[i], "significant_ci_excludes_zero"]):
            ax0.text(0, i, "•", ha="center", va="center", fontsize=11, color="k")
    M = np.array([[s.loc[f"{v}@{p}hPa", "rel_pct_mean"] for p in LEVELS] for v in VARS])
    im1 = ax1.imshow(M, cmap="RdBu", vmin=-0.5, vmax=0.5, aspect="auto")
    ax1.set_xticks(range(len(LEVELS)), [str(p) for p in LEVELS]); ax1.set_yticks(range(len(VARS)), [VAR_LABEL[v] for v in VARS]); ax1.set_xlabel("hPa")
    ax1.set_title("upper air (±0.5 %)")
    for i, v in enumerate(VARS):
        for j, p in enumerate(LEVELS):
            if bool(s.loc[f"{v}@{p}hPa", "significant_ci_excludes_zero"]):
                ax1.text(j, i, "•", ha="center", va="center", fontsize=8, color="k")
    pos = s["gain_rmse_mean"] > 0
    fig.suptitle(f"{CONTRAST_TITLE[contrast]}  ·  {year} {sname if sname != 'all' else ''} · relative RMSE gain, seed mean (n_seeds={n_seeds})\n"
                 f"blue = improvement · dots: 7-day block bootstrap 95 % CI excludes zero · gain>0 in {int(pos.sum())}/82 channels · exploratory (no multiplicity correction)", fontsize=9)
    cb = fig.colorbar(im1, cax=cax); cb.set_label("upper-air rel. gain (%)")
    # surface panel uses the fixed ±1.5 % scale stated in its title (no separate colorbar, avoids overlapping labels)
    fig.savefig(SUMMARY / f"fig_heatmap_{contrast}_{year}_{sname}.png", bbox_inches="tight"); plt.close(fig)


def window_gains(year, sname):
    ch = P0 + P1
    d = pd.read_csv(TABLES / f"contrasts_{year}_{sname}.csv")
    piv = d.pivot_table(index="channel", columns="contrast", values="rel_pct_mean", dropna=False).reindex(ch)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(ch)); w = 0.27
    colors = {"G_coverage": "#0F4D92", "G_history": "#42949E", "G_total": "#B64342"}
    for j, k in enumerate(("G_coverage", "G_history", "G_total")):
        if k in piv.columns:
            ax.bar(x + (j - 1) * w, piv[k].values, width=w, label=CONTRAST_TITLE[k].split(" =")[0], color=colors[k])
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x, [SHORT[c] for c in ch]); ax.set_ylabel("relative RMSE gain (%)"); ax.set_title(f"Time-window gains, {year} {sname if sname != 'all' else ''} (seed mean; positive = improvement)")
    ax.legend(frameon=False, ncol=3, loc="upper right"); fig.tight_layout(); fig.savefig(SUMMARY / f"fig_window_gains_{year}_{sname}.png"); plt.close(fig)


def phase_gains(year="2021"):
    ch = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure", "temperature@850hPa", "geopotential@500hPa"]
    subsets = ["00Z", "06Z", "12Z", "18Z"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey=False)
    colors = {"G_coverage": "#0F4D92", "G_history": "#42949E", "G_total": "#B64342"}
    for ax, c in zip(axes.ravel(), ch):
        vals = {k: [] for k in colors}
        for sname in subsets:
            d = pd.read_csv(TABLES / f"contrasts_{year}_{sname}.csv")
            for k in colors:
                r = d[(d.contrast == k) & (d.channel == c)]
                vals[k].append(float(r.rel_pct_mean.iloc[0]) if len(r) else np.nan)
        x = np.arange(len(subsets)); w = 0.27
        for j, k in enumerate(colors):
            ax.bar(x + (j - 1) * w, vals[k], width=w, color=colors[k], label=k.split("_")[0].replace("G", "G_") if k == "G_coverage" else k)
        ax.set_xticks(x, subsets); ax.set_title(SHORT[c]); ax.axhline(0, color="k", lw=0.8)
    axes[0, 0].set_ylabel("rel. RMSE gain (%)"); axes[1, 0].set_ylabel("rel. RMSE gain (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    labels = ["G_coverage (M1→L6)", "G_history (L6→H6)", "G_total (M1→H6)"]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Gains by UTC phase, {year} (seed mean; positive = improvement)"); fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(SUMMARY / f"fig_phase_gains_{year}.png"); plt.close(fig)


def g10_g30(year, sname="all"):
    ch = P0 + P1
    d = pd.read_csv(TABLES / f"contrasts_{year}_{sname}.csv")
    piv = d.pivot_table(index="channel", columns="contrast", values="rel_pct_mean", dropna=False).reindex(ch).reindex(columns=["G10", "G30", "dG"])
    fig, ax = plt.subplots(figsize=(10, 4.2)); x = np.arange(len(ch)); w = 0.27
    for j, (k, col) in enumerate((("G10", "#3775BA"), ("G30", "#0F4D92"), ("dG", "#B64342"))):
        ax.bar(x + (j - 1) * w, piv[k].values, width=w, color=col, label=CONTRAST_TITLE[k].split(" =")[0])
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x, [SHORT[c] for c in ch]); ax.set_ylabel("relative RMSE gain (%)")
    ax.set_title(f"Observation marginal gain of DA over NC at 10 vs 30 epochs, {year} {sname if sname != 'all' else ''} (seed mean; ΔG = G30 − G10)")
    ax.legend(frameon=False, ncol=3); fig.tight_layout(); fig.savefig(SUMMARY / f"fig_G10_G30_{year}_{sname}.png"); plt.close(fig)


def main():
    for year in (2021, 2022):
        for sname in (["all", "00Z", "06Z", "12Z", "18Z"] if year == 2021 else ["all"]):
            p = TABLES / f"contrasts82_{year}_{sname}.csv"
            if not p.exists():
                continue
            f = pd.read_csv(p)
            for k in ("G10", "G30", "dG", "G_coverage", "G_history", "G_total"):
                s = f[f.contrast == k]
                if len(s):
                    heatmap(year, sname, k, int(s.n_seeds.max()))
            window_gains(year, sname)
        g10_g30(year)
    phase_gains(2021)
    print("figures written to", SUMMARY)


if __name__ == "__main__":
    main()
