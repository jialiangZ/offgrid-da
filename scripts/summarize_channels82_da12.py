#!/usr/bin/env python3
"""Step 7 supplement (2026-12-02): observation gain per channel, all 82 channels.

Pure post-processing of Step 7's per-cycle sufficient statistics
(outputs/step7_nc_gain_da12/per_cycle_<year>_o0.jsonl): every record holds the
cos-lat weighted squared error of background / nc12_s42 / nc12_s43 / da12_s42 /
da12_s43 for all 82 channels in NORMALISED units plus the common weight sum.
No new inference.

Physical conversion. The fields were normalised with the da_12 experiment
normalisation (outputs/single_da_12_aifs_background/normalization.json,
input_std); hence the physical error is  err_n * input_std  and the per-channel
RMSE is  sqrt(sum_t sse_n / sum_t W) * input_std.  loss_statistics.json's
physical_std is the da_09 (Arches) scale that the P3 protocol froze for the LOSS
weights; for T2M it equals input_std (legacy T2M scale kept) but for the other
81 channels the two differ (up to ~11 % for vertical velocity at 50 hPa). The
legacy physical_rmse_by_channel numbers therefore use the da_09 scale; this
script uses input_std and also reports the legacy conversion for reconciliation.

Per channel and seed: RMSE_g,c = sqrt(sum_t sse_n[g,t,c] / sum_t W_t) * std_c.
G_c = RMSE_NC_s,c - RMSE_DA_s,c (positive = DA better), then the two-seed mean;
relative gain = G / RMSE_NC (seed mean). Paired 7-day moving-block bootstrap over
dates (5000, fixed seed, all channels and groups share the resample).

Outputs (in <out>): summary.json, table82.md, heatmap_upper_air.png, surface.png,
run_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from offgrid_da.data.full_state_data import CHANNELS, LEVEL, PRESSURE, SURFACE  # noqa: E402

GROUPS = ["background", "nc12_s42", "nc12_s43", "da12_s42", "da12_s43"]
NC, DA = {42: "nc12_s42", 43: "nc12_s43"}, {42: "da12_s42", 43: "da12_s43"}
SURFACE_UNITS = ["m/s", "m/s", "K", "Pa"]
LEVEL_UNITS = {"geopotential": "m2/s2", "u_component_of_wind": "m/s", "v_component_of_wind": "m/s",
               "temperature": "K", "specific_humidity": "kg/kg", "vertical_velocity": "Pa/s"}
T2M = CHANNELS.index("2m_temperature")


def channel_units():
    units = list(SURFACE_UNITS)
    for v in LEVEL:
        units += [LEVEL_UNITS[v]] * len(PRESSURE)
    assert len(units) == len(CHANNELS) == 82
    return units


def load_sse(path: Path, year: int):
    """(n_days, 5, 82) normalised SSE per group/channel, (n_days,) weights, validated 365-day 00Z list."""
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    times = [pd.Timestamp(r["valid_utc"]) for r in recs]
    stamps = [r["valid_utc"] for r in recs]
    days = {t.strftime("%Y-%m-%d") for t in times}
    expected = {d.strftime("%Y-%m-%d") for d in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")}
    ok = (len(recs) == 365 and len(set(stamps)) == 365 and all(t.year == year and t.hour == 0 for t in times) and days == expected)
    if not ok:
        raise ValueError(f"{path}: not a 365-day 00Z record list")
    recs.sort(key=lambda r: r["valid_utc"])
    sse = np.array([[r["sse_n"][g] for g in GROUPS] for r in recs])  # (365, 5, 82)
    den = np.array([r["den"] for r in recs])
    if sse.shape != (365, 5, 82) or not np.isfinite(sse).all() or not np.allclose(den, den[0]):
        raise ValueError("unexpected sse_n shape / non-finite / inconsistent denominator")
    # internal consistency with the stored physical T2M SSE
    psd = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    worst = max(abs(r["t2m_sse"][g] - r["sse_n"][g][T2M] * psd["physical_std"][T2M] ** 2) / r["t2m_sse"][g]
                for r in recs for g in GROUPS)
    return sse, den, worst


def per_channel_rmse(sse, den, std, W=None):
    """sqrt(sum_t sse / sum_t W) * std per group and channel; with W (n_boot, n_days) -> (n_boot, 5, 82)."""
    if W is None:
        return np.sqrt(sse.sum(0) / den.sum()) * std  # (5, 82)
    tot = np.tensordot(W, sse.reshape(len(den), -1), axes=(1, 0)).reshape(W.shape[0], 5, 82)
    num = W @ den
    return np.sqrt(tot / num[:, None, None]) * std


def gains(r):
    """From RMSE (..., 5, 82): per-seed G, mean, relative, seed agreement, background-minus arms."""
    gi = {g: i for i, g in enumerate(GROUPS)}
    g42 = r[..., gi[NC[42]], :] - r[..., gi[DA[42]], :]
    g43 = r[..., gi[NC[43]], :] - r[..., gi[DA[43]], :]
    nc = 0.5 * (r[..., gi[NC[42]], :] + r[..., gi[NC[43]], :])
    da = 0.5 * (r[..., gi[DA[42]], :] + r[..., gi[DA[43]], :])
    bg = r[..., gi["background"], :]
    return {"G_s42": g42, "G_s43": g43, "G_mean": 0.5 * (g42 + g43), "rel_pct_mean": 100 * 0.5 * (g42 + g43) / nc,
            "bg_minus_NC": bg - nc, "bg_minus_DA": bg - da, "NC_mean": nc, "DA_mean": da, "bg": bg}


def mbb_weights(n, block_len, n_boot, seed):
    rng = np.random.default_rng([seed, block_len])
    n_blocks = -(-n // block_len)
    starts = rng.integers(0, n - block_len + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return np.array([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)


def longest_negative_run(mask):
    """Length of the longest run of True in a 1-D boolean array."""
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyse(sse, den, std, boot_cfg):
    gi = {g: i for i, g in enumerate(GROUPS)}
    r = per_channel_rmse(sse, den, std)
    G = gains(r)
    W = mbb_weights(len(den), boot_cfg["block_lengths"][0], boot_cfg["n_boot"], boot_cfg["seed"])
    rb = per_channel_rmse(sse, den, std, W)
    Gb = gains(rb)
    lo, hi = np.percentile(Gb["G_mean"], [2.5, 97.5], axis=0)
    lo42, hi42 = np.percentile(Gb["G_s42"], [2.5, 97.5], axis=0)
    lo43, hi43 = np.percentile(Gb["G_s43"], [2.5, 97.5], axis=0)
    out = {"rmse": {g: r[gi[g]].tolist() for g in GROUPS},
           "G_s42": G["G_s42"].tolist(), "G_s43": G["G_s43"].tolist(), "G_mean": G["G_mean"].tolist(),
           "rel_pct_mean": G["rel_pct_mean"].tolist(), "bg_minus_NC": G["bg_minus_NC"].tolist(), "bg_minus_DA": G["bg_minus_DA"].tolist(),
           "boot_main": {"block_days": boot_cfg["block_lengths"][0], "G_mean_ci95_lo": lo.tolist(), "G_mean_ci95_hi": hi.tolist(),
                         "G_s42_ci95_lo": lo42.tolist(), "G_s42_ci95_hi": hi42.tolist(),
                         "G_s43_ci95_lo": lo43.tolist(), "G_s43_ci95_hi": hi43.tolist(),
                         "share_replicates_G_mean_gt0": (Gb["G_mean"] > 0).mean(0).tolist()},
           "seeds_same_sign": ((G["G_s42"] > 0) == (G["G_s43"] > 0)).tolist(),
           "ci_above_zero": (lo > 0).tolist(), "ci_below_zero": (hi < 0).tolist()}
    # pressure-level structure per upper-air variable (both seeds negative = robust degradation)
    struct = {}
    for vi, v in enumerate(LEVEL):
        sl = slice(4 + vi * 13, 4 + (vi + 1) * 13)
        both_neg = (G["G_s42"][sl] < 0) & (G["G_s43"][sl] < 0)
        both_pos = (G["G_s42"][sl] > 0) & (G["G_s43"][sl] > 0)
        struct[v] = {"levels_improved_both_seeds": [PRESSURE[i] for i in np.where(both_pos)[0]],
                     "levels_degraded_both_seeds": [PRESSURE[i] for i in np.where(both_neg)[0]],
                     "longest_consecutive_degradation_both_seeds": longest_negative_run(both_neg),
                     "longest_consecutive_degradation_mean": longest_negative_run(G["G_mean"][sl] < 0),
                     "G_mean_by_level": G["G_mean"][sl].tolist(), "rel_pct_by_level": G["rel_pct_mean"][sl].tolist()}
    out["upper_air_structure"] = struct
    out["n_channels_G_mean_pos"] = int((G["G_mean"] > 0).sum())
    out["n_channels_both_seeds_pos"] = int(((G["G_s42"] > 0) & (G["G_s43"] > 0)).sum())
    out["n_channels_both_seeds_neg"] = int(((G["G_s42"] < 0) & (G["G_s43"] < 0)).sum())
    out["n_channels_seeds_disagree"] = int(((G["G_s42"] > 0) != (G["G_s43"] > 0)).sum())
    out["n_channels_ci_above_zero"] = int((lo > 0).sum())
    out["n_channels_ci_below_zero"] = int((hi < 0).sum())
    return out, G


def table(year_res, units, year):
    rows = ["| # | channel | unit | background | NC (seed mean) | DA (seed mean) | G s42 | G s43 | **G mean** | rel. to NC | 95% CI (7-day) | seeds agree | bg − NC |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|"]
    for c, name in enumerate(CHANNELS):
        nc = 0.5 * (year_res["rmse"][NC[42]][c] + year_res["rmse"][NC[43]][c])
        da = 0.5 * (year_res["rmse"][DA[42]][c] + year_res["rmse"][DA[43]][c])
        agree = "✓" if year_res["seeds_same_sign"][c] else "✗"
        rows.append(f"| {c} | {name} | {units[c]} | {year_res['rmse']['background'][c]:.5g} | {nc:.5g} | {da:.5g} | "
                    f"{year_res['G_s42'][c]:+.3e} | {year_res['G_s43'][c]:+.3e} | **{year_res['G_mean'][c]:+.3e}** | "
                    f"{year_res['rel_pct_mean'][c]:+.2f}% | [{year_res['boot_main']['G_mean_ci95_lo'][c]:+.2e}, {year_res['boot_main']['G_mean_ci95_hi'][c]:+.2e}] | {agree} | {year_res['bg_minus_NC'][c]:+.3e} |")
    head = [f"# Per-channel observation gain, {year} (365 daily-00Z cycles; ERA5 reference; physical units via da_12 input_std)", "",
            f"Positive G = RMSE(NC) − RMSE(DA) > 0 = DA better. Channels with G mean > 0: {year_res['n_channels_G_mean_pos']}/82; both seeds positive: "
            f"{year_res['n_channels_both_seeds_pos']}; both seeds negative: {year_res['n_channels_both_seeds_neg']}; seeds disagree: {year_res['n_channels_seeds_disagree']}; "
            f"7-day CI above zero: {year_res['n_channels_ci_above_zero']}; below zero: {year_res['n_channels_ci_below_zero']}.", ""]
    return "\n".join(head + rows)


def heatmap(year_res, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rel = np.full((len(LEVEL), len(PRESSURE)), np.nan)
    for vi in range(len(LEVEL)):
        rel[vi] = year_res["rel_pct_mean"][4 + vi * 13:4 + (vi + 1) * 13]
    agree = np.array([year_res["seeds_same_sign"][4 + vi * 13:4 + (vi + 1) * 13] for vi in range(len(LEVEL))])
    sig = np.array([(np.array(year_res["ci_above_zero"]) | np.array(year_res["ci_below_zero"]))[4 + vi * 13:4 + (vi + 1) * 13] for vi in range(len(LEVEL))])
    vmax = float(np.nanmax(np.abs(rel)))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    im = ax.imshow(rel, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(PRESSURE))); ax.set_xticklabels([f"{p}" for p in PRESSURE])
    ax.set_yticks(range(len(LEVEL))); ax.set_yticklabels(LEVEL)
    ax.set_xlabel("pressure (hPa)"); ax.set_ylabel("variable")
    for vi in range(len(LEVEL)):
        for pi in range(len(PRESSURE)):
            mark = "" if agree[vi, pi] else "?"
            star = "*" if sig[vi, pi] else ""
            ax.text(pi, vi, f"{rel[vi, pi]:+.2f}{star}{mark}", ha="center", va="center", fontsize=8,
                    color="white" if abs(rel[vi, pi]) > 0.55 * vmax else "black")
    ax.set_title(title + "\nrelative observation gain of DA vs NC, (RMSE_NC − RMSE_DA)/RMSE_NC, two-seed mean [%]\n"
                 "* = 7-day block 95% CI excludes zero;  ? = seeds disagree in sign;  blue = DA better", fontsize=9)
    fig.colorbar(im, ax=ax, label="%")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def surface_bar(year_res, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2))
    for i, (ax, name) in enumerate(zip(axes, SURFACE)):
        vals = [year_res["G_s42"][i], year_res["G_s43"][i], year_res["G_mean"][i]]
        ax.bar([0, 1, 2], vals, color=["#4c72b0", "#dd8452", "#55a868"])
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["s42", "s43", "mean"], fontsize=8)
        lo, hi = year_res["boot_main"]["G_mean_ci95_lo"][i], year_res["boot_main"]["G_mean_ci95_hi"][i]
        ax.errorbar(2, vals[2], yerr=[[max(vals[2] - lo, 0)], [max(hi - vals[2], 0)]], fmt="none", ecolor="k", capsize=3, lw=0.8)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{name}\n[{SURFACE_UNITS[i]}]  rel {year_res['rel_pct_mean'][i]:+.2f}%", fontsize=8)
        span = max(max(vals) - min(0, min(vals)), 1e-12)
        ax.set_ylim(min(0, min(vals)) - 0.08 * span, max(max(vals), hi) + 0.12 * span)
    axes[0].set_ylabel("G = RMSE(NC) − RMSE(DA)")
    fig.suptitle(title + " — surface variables: observation gain of DA vs NC by seed (positive = DA better; bar = 7-day 95% CI of the mean)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step7-dir", default="outputs/step7_nc_gain_da12")
    ap.add_argument("--out", default="outputs/step7_nc_gain_da12/channels82")
    ap.add_argument("--years", default="2022,2021")
    ap.add_argument("--block-length", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    step7 = ROOT / args.step7_dir
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    boot_cfg = {"block_lengths": [args.block_length], "n_boot": args.n_boot, "seed": args.seed}
    norm = json.loads((ROOT / "outputs/single_da_12_aifs_background/normalization.json").read_text())
    ls = json.loads((ROOT / "outputs/single_da_09_full82_loss_balanced/loss_statistics.json").read_text())
    assert norm["channel_names"] == CHANNELS == list(ls["channel_names"])
    std = np.array(norm["input_std"])  # the scale the evaluated fields were normalised with
    legacy = np.array(ls["physical_std"])  # da_09 scale frozen for the loss; legacy physical conversion
    units = channel_units()
    years = [int(y) for y in args.years.split(",")]
    results, consistency, cross_year = {}, {}, None
    for y in years:
        sse, den, worst = load_sse(step7 / f"per_cycle_{y}_o0.jsonl", y)
        consistency[str(y)] = worst
        res, G = analyse(sse, den, std, boot_cfg)
        r_leg = per_channel_rmse(sse, den, legacy)
        G_leg = gains(r_leg)
        res["legacy_conversion_physical_std_da09"] = {"G_mean": G_leg["G_mean"].tolist(), "note": "for reconciliation with result.json-style numbers"}
        res["t2m_anchor"] = {"G_mean": res["G_mean"][T2M], "rel_pct": res["rel_pct_mean"][T2M], "rmse": {g: res["rmse"][g][T2M] for g in GROUPS}}
        results[str(y)] = res
    # anchor check against Step 7's summary
    s7 = json.loads((step7 / "summary.json").read_text())
    for y in years:
        a = results[str(y)]["t2m_anchor"]["G_mean"]
        b = s7["years"][str(y)]["delta_K"]["mean"]
        results[str(y)]["t2m_anchor"]["step7_summary_G_mean"] = b
        results[str(y)]["t2m_anchor"]["abs_diff"] = abs(a - b)
        if abs(a - b) > 1e-9:
            raise SystemExit(f"T2M anchor mismatch for {y}: {a} vs {b}")
    # cross-year consistency
    if len(years) == 2:
        a, b = results[str(years[0])], results[str(years[1])]
        ga, gb = np.array(a["G_mean"]), np.array(b["G_mean"])
        cross_year = {"n_channels_same_sign_G_mean": int(((ga > 0) == (gb > 0)).sum()),
                                 "corr_G_mean": float(np.corrcoef(ga, gb)[0, 1]),
                                 "n_channels_both_seeds_pos_both_years": int(((np.array(a["G_s42"]) > 0) & (np.array(a["G_s43"]) > 0) & (np.array(b["G_s42"]) > 0) & (np.array(b["G_s43"]) > 0)).sum()),
                                 "n_channels_both_seeds_neg_both_years": int(((np.array(a["G_s42"]) < 0) & (np.array(a["G_s43"]) < 0) & (np.array(b["G_s42"]) < 0) & (np.array(b["G_s43"]) < 0)).sum())}
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),               "source": {str(y): {"file": str((step7 / f"per_cycle_{y}_o0.jsonl").relative_to(ROOT)), "sha256": sha(step7 / f"per_cycle_{y}_o0.jsonl")} for y in years},
               "physical_scale": {"used": "input_std of outputs/single_da_12_aifs_background/normalization.json (the normalisation applied to the evaluated fields)",
                                  "legacy": "physical_std of loss_statistics.json (da_09 scale frozen for the loss; equals input_std for T2M only)",
                                  "ratio_input_std_over_physical_std": (std / legacy).tolist(), "units": units},
               "protocol": {"cycles": "365 daily-00Z per year (Step 7 list)", "reference": "ERA5 1.5deg", "aggregation": "per seed: sqrt(sum_t sse / sum_t W) * std, then G = RMSE_NC - RMSE_DA, then two-seed mean",
                            "bootstrap": boot_cfg, "sign": "positive = DA better than NC"},
               "years": {k: v for k, v in results.items()}, "cross_year": cross_year if len(years) == 2 else None}
    summary["run_manifest"] = {"git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                               "script_sha256": sha(ROOT / "scripts/summarize_channels82_da12.py"),
                               "t2m_sse_consistency_max_rel": consistency,
                               "scope": "pure post-processing of Step 7 per-cycle statistics; no new inference"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "run_manifest.json").write_text(json.dumps(summary["run_manifest"], indent=1) + "\n")
    md = []
    for y in years:
        md.append(table(results[str(y)], units, y))
        md.append("")
    (out / "table82.md").write_text("\n".join(md))
    y0 = str(years[0])
    heatmap(results[y0], out / "heatmap_upper_air.png", f"{y0}, da_12, daily 00Z")
    surface_bar(results[y0], out / "surface.png", f"{y0}, da_12, daily 00Z")
    for y in years:
        r = results[str(y)]
        print(f"{y}: T2M anchor G = {r['t2m_anchor']['G_mean']:.6f} K (Step 7 {r['t2m_anchor']['step7_summary_G_mean']:.6f}); "
              f"channels G>0 {r['n_channels_G_mean_pos']}/82, both seeds + {r['n_channels_both_seeds_pos']}, both seeds − {r['n_channels_both_seeds_neg']}, "
              f"disagree {r['n_channels_seeds_disagree']}, CI>0 {r['n_channels_ci_above_zero']}, CI<0 {r['n_channels_ci_below_zero']}")
    if cross_year is not None:
        print("cross-year:", cross_year)


if __name__ == "__main__":
    main()
