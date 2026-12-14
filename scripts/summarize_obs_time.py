#!/usr/bin/env python3
"""Summarise obs_time_pilot Phase D-METAR evaluations from per-cycle sufficient statistics.

Inputs : outputs/obs_time_pilot/evaluation/per_cycle_2021_o0.jsonl (all 1,460 cycles) and per_cycle_2022_o0.jsonl (365 x 00Z)
Outputs: outputs/obs_time_pilot/summary/{tables/*.csv, summary_D.md, *.png}
Groups : NC10/DA10 (da_12), NC30/DA30 (Step 8.5 Tiny), M1/L6/H6 (obs_time); background; seeds separately and mean.
Statistics: paired moving-block bootstrap over time-ordered cycles (7-day blocks, 5,000 resamples, seed 20261213; 3/14-day
sensitivity), intervals reflect date sampling only.  Physical RMSE uses the actual input_std; the loss-weighted score is
reported separately.  82-channel contrasts are exploratory (no multiplicity correction; stated in the tables).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import obs_time_lib as olib  # noqa: E402
from offgrid_da.data.full_state_data import CHANNELS  # noqa: E402
from offgrid_da.obs_time.aliases import load_exclusion  # noqa: E402

EVAL = olib.OUT / "evaluation"; SUMMARY = olib.OUT / "summary"; TABLES = SUMMARY / "tables"
N_BOOT, BOOT_SEED = 5000, 20261213
FAMILY = {"NC10": ("nc10_s42", "nc10_s43"), "DA10": ("da10_s42", "da10_s43"), "NC30": ("nc30_s42", "nc30_s43"), "DA30": ("da30_s42", "da30_s43"),
          "M1": ("m1_s42", "m1_s43"), "L6": ("l6_s42", "l6_s43"), "H6": ("h6_s42", "h6_s43"), "BG": ("background",),
          "H6L": ("h6latest_s42", "h6latest_s43"), "H6S": ("h6shuffle_s42", "h6shuffle_s43"), "H6NW": ("h6nowind_s42", "h6nowind_s43"), "H6NT": ("h6notemp_s42", "h6notemp_s43")}
DIAG_CONTRASTS = [("H6_minus_Latest", "H6", "H6L"), ("H6_minus_Shuffle", "H6", "H6S"), ("H6_minus_NoWindHistory", "H6", "H6NW"), ("H6_minus_NoTempHistory", "H6", "H6NT")]
CONTRASTS = [("G10", "NC10", "DA10"), ("G30", "NC30", "DA30"), ("G_coverage", "M1", "L6"), ("G_history", "L6", "H6"), ("G_total", "M1", "H6"), ("M1_minus_DA30", "M1", "DA30")]
P0 = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]
P1 = ["u_component_of_wind@850hPa", "v_component_of_wind@850hPa", "u_component_of_wind@500hPa", "v_component_of_wind@500hPa", "u_component_of_wind@250hPa", "v_component_of_wind@250hPa", "temperature@850hPa", "temperature@500hPa", "geopotential@500hPa"]
RISK = ["v_component_of_wind@50hPa", "vertical_velocity@50hPa", "vertical_velocity@100hPa"]


def md(df, digits=6):
    """GitHub-flavoured markdown table without the tabulate dependency."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "NA" if not np.isfinite(v) else f"{v:.{digits}g}" if abs(v) < 1e-3 or abs(v) >= 1e5 else f"{v:.{digits}f}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row.values]) + " |")
    return "\n".join(lines)


def load_records(year: int):
    p = EVAL / f"per_cycle_{year}_o0.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return sorted(rows, key=lambda r: r["valid_utc"])


def groups_present(records):
    return [g for g in records[0]["sse_n"]] if records else []


def per_cycle_mse(records, group, istd):
    """[T, 82] normalised MSE contributions per cycle and [T] den; also physical wind vector MSE per cycle."""
    sse = np.array([r["sse_n"][group] for r in records], dtype=np.float64); den = np.array([r["den"] for r in records], dtype=np.float64)
    wind = np.array([r["wind_sse"][group] for r in records], dtype=np.float64)
    return sse, den, wind


def rmse(sse, den, istd):
    return np.sqrt(sse.sum(0) / den.sum()) * istd


def score(sse, den, w):
    return float(np.sqrt(((sse.sum(0) / den.sum()) * w).sum()))


_IDX_CACHE = {}


def block_indices(n, block, n_boot=N_BOOT, seed=BOOT_SEED):
    key = (n, block, n_boot, seed)
    if key in _IDX_CACHE:
        return _IDX_CACHE[key]
    rng = np.random.default_rng(seed); nb = int(np.ceil(n / block)); starts = np.arange(0, n, block)
    idx = np.empty((n_boot, nb * block), dtype=np.int64)
    for b in range(n_boot):
        pick = rng.integers(0, nb, nb)
        idx[b] = np.concatenate([(np.arange(s0, s0 + block) % n) for s0 in starts[pick]])   # circular moving-block bootstrap
    _IDX_CACHE[key] = idx
    return idx


def boot_ci_matrix(values, block, n_boot=N_BOOT, seed=BOOT_SEED):
    """values [T, C] per-cycle paired differences; returns (mean [C], lo [C], hi [C]) over the circular block bootstrap."""
    n = values.shape[0]; idx = block_indices(n, block, n_boot, seed)
    means = values[idx].mean(1)                     # [n_boot, C]
    return values.mean(0), np.percentile(means, 2.5, axis=0), np.percentile(means, 97.5, axis=0)


def boot_ci(values, block, n_boot=N_BOOT, seed=BOOT_SEED):
    """values [T] per-cycle paired differences; returns mean, ci95 over block bootstrap."""
    m, lo, hi = boot_ci_matrix(np.asarray(values)[:, None], block, n_boot, seed)
    return float(m[0]), float(lo[0]), float(hi[0])


def phase_of(records):
    return np.array([pd.Timestamp(r["valid_utc"]).hour for r in records])


def subset(records, hours=None, mask=None):
    out = records
    if hours is not None:
        out = [r for r in out if pd.Timestamp(r["valid_utc"]).hour in hours]
    if mask is not None:
        out = [r for r, m in zip(out, mask) if m]
    return out


def family_rmse(records, fam, istd, w):
    """RMSE [82] per seed and mean; score; wind vector; T2M.  Missing seeds -> NaN."""
    rows = {}
    for g in FAMILY[fam]:
        if g not in records[0]["sse_n"]:
            continue
        sse, den, wind = per_cycle_mse(records, g, istd)
        rows[g] = {"rmse": rmse(sse, den, istd), "score": score(sse, den, w), "wind_rmse": float(np.sqrt(wind.sum() / den.sum())), "t2m": float(rmse(sse, den, istd)[CHANNELS.index("2m_temperature")])}
    if not rows:
        return None
    seeds = sorted(rows)
    return {"per_seed": {k: {"score": v["score"], "wind_rmse": v["wind_rmse"], "t2m": v["t2m"], **{c: float(v["rmse"][i]) for i, c in enumerate(CHANNELS)}} for k, v in rows.items()},
            "mean": {"score": float(np.mean([v["score"] for v in rows.values()])), "wind_rmse": float(np.mean([v["wind_rmse"] for v in rows.values()])), "t2m": float(np.mean([v["t2m"] for v in rows.values()])),
                     **{c: float(np.mean([v["rmse"][i] for v in rows.values()])) for i, c in enumerate(CHANNELS)}}}


def contrast(records, a, b, istd, w, block_days, channels=None):
    """R(a) - R(b) per seed (positive = a better... a is the reference: G = R(NC) - R(DA) style), mean of seeds, bootstrap CI
    of the seed-mean per-cycle paired difference of normalised MSE -> converted to RMSE gain on the RMSE scale (sqrt of mean MSE
    ratio); the CI is computed on the gain in squared-error terms then reported as RMSE difference."""
    out = {}
    present = set(records[0]["sse_n"])
    name_of = {fam: {g.rsplit("_s", 1)[1]: g for g in FAMILY[fam]} for fam in (a, b)}
    seeds = sorted(s for s in name_of[a] if s in name_of[b] and name_of[a][s] in present and name_of[b][s] in present)
    per_seed = {}
    cycles_per_day = 4 if len({pd.Timestamp(r["valid_utc"]).normalize() for r in records}) * 4 == len(records) else 1
    block = block_days * cycles_per_day
    ch = channels if channels is not None else CHANNELS
    for s in seeds:
        ga, gb = name_of[a][s], name_of[b][s]
        sa, da_, _ = per_cycle_mse(records, ga, istd); sb, db, _ = per_cycle_mse(records, gb, istd)
        Ra, Rb = rmse(sa, da_, istd), rmse(sb, db, istd)
        cols = [CHANNELS.index(c) for c in ch]
        entry = {"gain_rmse": {c: float(Ra[i] - Rb[i]) for i, c in zip(cols, ch)}, "rel_pct": {c: float(100 * (Ra[i] - Rb[i]) / Rb[i]) for i, c in zip(cols, ch)},
                 "score_gain": score(sa, da_, w) - score(sb, db, w)}
        # bootstrap on the per-cycle difference of normalised MSE (sum sse_a - sse_b)/den per cycle, by channel -> gain in squared units
        entry["boot"] = {}
        gm, lo, hi = boot_gain_rmse(sa[:, cols], sb[:, cols], da_, block, istd[cols])
        for j, c in enumerate(ch):
            entry["boot"][c] = {"gain": float(gm[j]), "ci": [float(lo[j]), float(hi[j])]}
        per_seed[s] = entry
    if not per_seed:
        return None
    mean = {"gain_rmse": {c: float(np.mean([per_seed[s]["gain_rmse"][c] for s in per_seed])) for c in ch}, "rel_pct": {c: float(np.mean([per_seed[s]["rel_pct"][c] for s in per_seed])) for c in ch},
            "score_gain": float(np.mean([per_seed[s]["score_gain"] for s in per_seed]))}
    # seed-mean bootstrap: average the per-cycle normalised MSE gains over available seeds, then bootstrap
    se_a = []; se_b = []; den = None
    for s in per_seed:
        ga, gb = name_of[a][s], name_of[b][s]
        sa, da_, _ = per_cycle_mse(records, ga, istd); sb, db, _ = per_cycle_mse(records, gb, istd)
        se_a.append(sa); se_b.append(sb); den = da_
    se_a = np.mean(se_a, 0); se_b = np.mean(se_b, 0)                 # seed-mean per-cycle SSE (same den for all groups)
    mean["boot"] = {}
    cols = [CHANNELS.index(c) for c in ch]
    gm, lo, hi = boot_gain_rmse(se_a[:, cols], se_b[:, cols], den, block, istd[cols])
    for j, c in enumerate(ch):
        mean["boot"][c] = {"gain": float(gm[j]), "ci": [float(lo[j]), float(hi[j])]}
    return {"per_seed": per_seed, "mean": mean, "n_cycles": len(records), "block_cycles": block}


P1_CHANNELS = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure", "u_component_of_wind@850hPa", "v_component_of_wind@850hPa", "u_component_of_wind@500hPa", "v_component_of_wind@500hPa",
               "u_component_of_wind@250hPa", "v_component_of_wind@250hPa", "temperature@850hPa", "temperature@500hPa", "geopotential@500hPa"]


def strata_tables(records, istd):
    """RMSE by distance-to-nearest-production-token bin (all channels) and by L6-token density bin (P1 channels) for every group."""
    groups = groups_present(records); rows = []
    dist_bins = records[0]["dist_bin_km"]
    dd = np.array([r["dist_den"] for r in records]).sum(0)
    for g in groups:
        ds = np.array([r["dist_sse"][g] for r in records]).sum(0)
        for b in range(ds.shape[0]):
            r_ = np.sqrt(ds[b] / np.maximum(dd[b], 1e-12))            # dist_sse is physical squared error (no istd)
            rows.append({"group": g, "stratum": f"dist {dist_bins[b]:.0f}-{dist_bins[b+1]:.0f} km", "area_weight": float(dd[b].mean()), **{c: float(r_[i]) for i, c in enumerate(CHANNELS)}})
    out = pd.DataFrame(rows)
    if "dens_den" in records[0]:
        dens_rows = []; dn = np.array([r["dens_den"] for r in records]).sum(0); bins = records[0]["dens_bins"]
        for g in groups:
            xs = np.array([r["dens_sse"][g] for r in records]).sum(0)
            for b in range(xs.shape[0]):
                r_ = np.sqrt(xs[b] / np.maximum(dn[b], 1e-12))           # dens_sse is physical squared error
                dens_rows.append({"group": g, "stratum": f"tokens<1000km {bins[b]:.0f}-{bins[b+1]:.0f}", **{c: float(r_[j]) for j, c in enumerate(P1_CHANNELS)}})
        out = pd.concat([out, pd.DataFrame(dens_rows)], ignore_index=True)
    return out


def derived_dG(records, istd, w, block_days, channels):
    """dG = G30 - G10 = (NC30 - DA30) - (NC10 - DA10) per seed; bootstrap on the per-cycle difference of the four normalised MSEs."""
    per_seed = {}
    for s_ in ("42", "43"):
        gs = {k: f"{k.lower()}_s{s_}" for k in ("NC10", "DA10", "NC30", "DA30")}
        if any(g not in records[0]["sse_n"] for g in gs.values()):
            continue
        m = {k: per_cycle_mse(records, g, istd) for k, g in gs.items()}
        R = {k: rmse(v[0], v[1], istd) for k, v in m.items()}
        cols = [CHANNELS.index(c) for c in channels]
        gain = {c: float((R["NC30"][cols[j]] - R["DA30"][cols[j]]) - (R["NC10"][cols[j]] - R["DA10"][cols[j]])) for j, c in enumerate(channels)}
        mm = {k: v[0] / v[1][:, None] for k, v in m.items()}
        per_seed[s_] = {"gain": gain, "mse": mm, "den": m["NC10"][1]}
    if not per_seed:
        return None
    mean_mse = {k: np.mean([per_seed[s_]["mse"][k] for s_ in per_seed], 0) for k in ("NC10", "DA10", "NC30", "DA30")}
    boot = {}
    cols = [CHANNELS.index(c) for c in channels]
    se = {k: np.mean([per_seed[s_]["mse"][k][:, cols] for s_ in per_seed], 0) for k in ("NC10", "DA10", "NC30", "DA30")}   # seed-mean SSE
    den = np.mean([per_seed[s_]["mse"]["NC10"][:, cols] for s_ in per_seed], 0)  # placeholder, replaced below
    den = np.mean([per_seed[s_]["den"] for s_ in per_seed], 0)
    block = block_days * (4 if len(records) > 400 else 1)
    idx = block_indices(len(records), block); d = den[idx].sum(1)
    r = {k: np.sqrt(v[idx].sum(1) / d[:, None]) for k, v in se.items()}
    gains = ((r["NC30"] - r["DA30"]) - (r["NC10"] - r["DA10"])) * istd[cols][None, :]
    mm, lo, hi = gains.mean(0), np.percentile(gains, 2.5, axis=0), np.percentile(gains, 97.5, axis=0)
    for j, c in enumerate(channels):
        boot[c] = {"gain": float(mm[j]), "ci": [float(lo[j]), float(hi[j])]}
    return {"per_seed": {s_: v["gain"] for s_, v in per_seed.items()}, "mean": {c: float(np.mean([v["gain"][c] for v in per_seed.values()])) for c in channels}, "boot": boot}


def boot_gain_rmse(se_a, se_b, den, block, istd_cols):
    """Paired circular-block bootstrap of RMSE(a) - RMSE(b) on the RMSE scale.
    se_a/se_b: per-cycle weighted SSE per channel [T, C] (normalised units); den: per-cycle weight sum [T]."""
    n = se_a.shape[0]; idx = block_indices(n, block)
    d = den[idx].sum(1)                                              # [n_boot]
    ra = np.sqrt(se_a[idx].sum(1) / d[:, None])                      # [n_boot, C]
    rb = np.sqrt(se_b[idx].sum(1) / d[:, None])
    gains = (ra - rb) * istd_cols[None, :]
    return gains.mean(0), np.percentile(gains, 2.5, axis=0), np.percentile(gains, 97.5, axis=0)


def heldout_table(records, boot=True):
    excl = set(load_exclusion()[1]["exclude_from_input"]) | set(load_exclusion()[1]["heldout_twins"])
    groups = list(records[0]["heldout_t2m"]["h"].keys())
    rows = []
    for g in groups:
        for excl_alias in (False, True):
            se = 0.; n = 0; st_se = {}; st_n = {}
            for r in records:
                h = r["heldout_t2m"]; st = np.array(h["station"]); tobs = np.array(h["t_obs"]); hv = np.array(h["h"][g], dtype=np.float64); al = np.array(h["alias"], dtype=bool)
                keep = np.isfinite(hv) & np.isfinite(tobs)
                if excl_alias:
                    keep &= ~al
                d = hv[keep] - tobs[keep]; se += float((d ** 2).sum()); n += int(keep.sum())
                for s_, dd in zip(st[keep], d):
                    st_se[s_] = st_se.get(s_, 0.) + dd * dd; st_n[s_] = st_n.get(s_, 0) + 1
            rows.append({"group": g, "exclude_alias_stations": excl_alias, "rmse_pooled": (se / n) ** 0.5 if n else np.nan, "n_reports": n, "n_stations": len(st_se),
                         "rmse_station_equal": float(np.sqrt(np.mean([st_se[k] / st_n[k] for k in st_se]))) if st_se else np.nan})
    df = pd.DataFrame(rows)
    if boot:
        df.attrs["bootstrap"] = heldout_bootstrap(records, excl)
    return df


def heldout_bootstrap(records, excl, block_days=7):
    """Per-cycle held-out squared-error sums per group (with and without alias stations); paired circular block bootstrap of
    RMSE(a) - RMSE(b) on the pooled scale for the key contrasts."""
    groups = [g for g in records[0]["heldout_t2m"]["h"].keys() if g != "era5"]
    out = {}
    for excl_alias in (False, True):
        se = {g: np.zeros(len(records)) for g in groups}; n = np.zeros(len(records))
        for t, r in enumerate(records):
            h = r["heldout_t2m"]; tobs = np.array(h["t_obs"]); al = np.array(h["alias"], dtype=bool)
            keep = np.isfinite(tobs) & (~al if excl_alias else True)
            n[t] = keep.sum()
            for g in groups:
                hv = np.array(h["h"][g], dtype=np.float64); k = keep & np.isfinite(hv)
                se[g][t] = ((hv[k] - tobs[k]) ** 2).sum()
        block = block_days * (4 if len(records) > 400 else 1); idx = block_indices(len(records), block)
        d = n[idx].sum(1)
        rm = {g: np.sqrt(se[g][idx].sum(1) / d) for g in groups}
        fam = {"G10": (("nc10_s42", "nc10_s43"), ("da10_s42", "da10_s43")), "G30": (("nc30_s42", "nc30_s43"), ("da30_s42", "da30_s43"))}
        for name, (na, da_) in fam.items():
            seeds = [i for i in (0, 1) if na[i] in rm and da_[i] in rm]
            if not seeds:
                continue
            g0 = np.mean([(rm[na[i]] - rm[da_[i]]) for i in seeds], 0)
            out[f"{name}{'_excl_alias' if excl_alias else ''}"] = {"mean": float(g0.mean()), "ci": [float(np.percentile(g0, 2.5)), float(np.percentile(g0, 97.5))], "n_seeds": len(seeds),
                                                                        "per_seed": {na[i].split('_s')[1]: float((rm[na[i]] - rm[da_[i]]).mean()) for i in seeds}}
    return out


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
    TABLES.mkdir(parents=True, exist_ok=True)
    stats = olib.lib.loss_statistics(); w = np.array(stats["loss_weights"]); istd = np.array(json.loads((olib.lib.AIFS_EXP / "normalization.json").read_text())["input_std"])
    out_md = [f"# obs_time_pilot Phase D-METAR 汇总（生成 {pd.Timestamp.now().isoformat()}）", ""]
    all_tables = {}
    for year, label in ((2021, "2021 全年 1,460 周期"), (2022, "2022 每日 00Z 365 周期")):
        recs = load_records(year)
        if not recs:
            out_md.append(f"## {label}：尚无评估记录"); continue
        hrs = phase_of(recs)
        subsets = [("all", recs)] + ([(f"{h:02d}Z", [r for r, hh in zip(recs, hrs) if hh == h]) for h in (0, 6, 12, 18)] if year == 2021 else [])
        for sname, sub in subsets:
            fams = {fam: family_rmse(sub, fam, istd, w) for fam in FAMILY}
            tab = pd.DataFrame({fam: {"score": v["mean"]["score"], "wind_rmse": v["mean"]["wind_rmse"], "t2m": v["mean"]["t2m"], "score_s42": v["per_seed"].get(sorted(v["per_seed"])[0], {}).get("score") if v["per_seed"] else np.nan} for fam, v in fams.items() if v}).T
            tab["n_cycles"] = len(sub); tab.to_csv(TABLES / f"groups_{year}_{sname}.csv")
            all_tables[f"{year}_{sname}_groups"] = tab
            out_md += [f"## {label} ｜ {sname}（{len(sub)} 周期）", "", md(tab), ""]
            ch = P0 + P1 + RISK
            crows = []
            for name, a, b in CONTRASTS:
                c = contrast(sub, a, b, istd, w, 7, channels=ch)
                if c is None:
                    continue
                for cch in ch:
                    bt = c["mean"]["boot"][cch]
                    crows.append({"contrast": name, "channel": cch, "n_seeds": len(c["per_seed"]), "gain_rmse_mean": c["mean"]["gain_rmse"][cch], "rel_pct_mean": c["mean"]["rel_pct"][cch], "ci95_lo": bt["ci"][0], "ci95_hi": bt["ci"][1], "boot_mean": bt["gain"],
                                  **{f"gain_s{s}": c["per_seed"][s]["gain_rmse"][cch] for s in c["per_seed"]}, "score_gain_mean": c["mean"]["score_gain"], "block_cycles": c["block_cycles"]})
            dg = derived_dG(sub, istd, w, 7, ch)
            if dg is not None:
                for cch in ch:
                    bt = dg["boot"][cch]
                    crows.append({"contrast": "dG", "channel": cch, "n_seeds": len(dg["per_seed"]), "gain_rmse_mean": dg["mean"][cch], "rel_pct_mean": np.nan, "ci95_lo": bt["ci"][0], "ci95_hi": bt["ci"][1], "boot_mean": bt["gain"], **{f"gain_s{s}": dg["per_seed"][s][cch] for s in dg["per_seed"]}, "score_gain_mean": np.nan, "block_cycles": 7 * (4 if len(sub) > 400 else 1)})
            ctab = pd.DataFrame(crows); ctab.to_csv(TABLES / f"contrasts_{year}_{sname}.csv", index=False)
            drows = []
            for name, a, b in DIAG_CONTRASTS:
                c = contrast(sub, a, b, istd, w, 7, channels=ch)
                if c is None:
                    continue
                for cch in ch:
                    drows.append({"contrast": name, "channel": cch, "n_seeds": len(c["per_seed"]), "gain_rmse_mean": c["mean"]["gain_rmse"][cch], "rel_pct_mean": c["mean"]["rel_pct"][cch], "ci95_lo": c["mean"]["boot"][cch]["ci"][0], "ci95_hi": c["mean"]["boot"][cch]["ci"][1], **{f"gain_s{s}": c["per_seed"][s]["gain_rmse"][cch] for s in c["per_seed"]}})
            if drows:
                dt_ = pd.DataFrame(drows); dt_.to_csv(TABLES / f"h6_diagnostics_{year}_{sname}.csv", index=False)
                aff = {g: float(np.mean([r.get("diag_affected_fraction", {}).get(g, np.nan) for r in sub])) for fam in ("H6L", "H6S", "H6NW", "H6NT") for g in FAMILY[fam] if any(g in r.get("sse_n", {}) for r in sub)}
                out_md += [f"### H6 推理期诊断（{sname}；同一 H6 checkpoint，仅改推理输入；受影响 token 比例均值：{ {k: round(v, 3) for k, v in aff.items()} }）", "",
                           md(dt_.pivot(index="channel", columns="contrast", values="gain_rmse_mean").reindex(ch)), ""]
            if len(ctab):
                piv = ctab.pivot(index="channel", columns="contrast", values="gain_rmse_mean").reindex(ch)
                out_md += [f"### 增益（RMSE 差，正 = 改善；可用种子均值，n_seeds 见 CSV；{sname}）", "", md(piv), ""]
            # 82-channel full table for the three obs_time contrasts + G10/G30 (exploratory)
            full = []
            for name, a, b in CONTRASTS:
                c = contrast(sub, a, b, istd, w, 7, channels=CHANNELS)
                if c is None:
                    continue
                for cch in CHANNELS:
                    bt = c["mean"]["boot"][cch]
                    full.append({"contrast": name, "channel": cch, "n_seeds": len(c["per_seed"]), "gain_rmse_mean": c["mean"]["gain_rmse"][cch], "rel_pct_mean": c["mean"]["rel_pct"][cch], "ci95_lo": bt["ci"][0], "ci95_hi": bt["ci"][1],
                                 "significant_ci_excludes_zero": bool(bt["ci"][0] > 0 or bt["ci"][1] < 0), **{f"gain_s{s}": c["per_seed"][s]["gain_rmse"][cch] for s in c["per_seed"]}})
            dg = derived_dG(sub, istd, w, 7, CHANNELS)
            if dg is not None:
                for cch in CHANNELS:
                    bt = dg["boot"][cch]
                    full.append({"contrast": "dG", "channel": cch, "n_seeds": len(dg["per_seed"]), "gain_rmse_mean": dg["mean"][cch], "rel_pct_mean": np.nan, "ci95_lo": bt["ci"][0], "ci95_hi": bt["ci"][1], "significant_ci_excludes_zero": bool(bt["ci"][0] > 0 or bt["ci"][1] < 0),
                                 **{f"gain_s{s}": dg["per_seed"][s][cch] for s in dg["per_seed"]}})
            ftab = pd.DataFrame(full); ftab.to_csv(TABLES / f"contrasts82_{year}_{sname}.csv", index=False)
            all_tables[f"{year}_{sname}_contrasts82"] = ftab
            if len(ftab):
                out_md += ["82 通道逐通道表（探索性，无多重比较校正）：`tables/contrasts82_%d_%s.csv`" % (year, sname), ""]
        # block sensitivity for key channels (G10, G30, G_cov, G_hist) on 'all'
        sens = []
        for name, a, b in CONTRASTS:
            for bd in (3, 7, 14):
                c = contrast(recs, a, b, istd, w, bd, channels=P0 + ["temperature@500hPa", "geopotential@500hPa"])
                if c is None:
                    continue
                for cch in P0 + ["temperature@500hPa", "geopotential@500hPa"]:
                    sens.append({"contrast": name, "block_days": bd, "channel": cch, "ci_lo": c["mean"]["boot"][cch]["ci"][0], "ci_hi": c["mean"]["boot"][cch]["ci"][1], "gain_rmse": c["mean"]["gain_rmse"][cch]})
        pd.DataFrame(sens).to_csv(TABLES / f"bootstrap_sensitivity_{year}.csv", index=False)
        # heldout
        ht = heldout_table(recs); ht.to_csv(TABLES / f"heldout_{year}.csv", index=False)
        hb = ht.attrs.get("bootstrap", {})
        if hb:
            pd.DataFrame([{"contrast": k, **v} for k, v in hb.items()]).to_csv(TABLES / f"heldout_bootstrap_{year}.csv", index=False)
            out_md += ["留出站配对 bootstrap（7 日块，5,000 次；RMSE 差 K，正 = DA 优于 NC）：", "", md(pd.DataFrame([{"contrast": k, "gain_K": v["mean"], "ci_lo": v["ci"][0], "ci_hi": v["ci"][1], "n_seeds": v["n_seeds"], **{f"gain_s{s_}": g for s_, g in v["per_seed"].items()}} for k, v in hb.items()])), ""]
        out_md += [f"### 留出站实测 T2M（{label}；按报告池化 / 每站等权；含别名站剔除敏感性）", "", md(ht), ""]
        # distance / density strata
        st = strata_tables(recs, istd)
        st.to_csv(TABLES / f"dist_strata_{year}.csv", index=False)
        # history-length strata (tertiles of per-cycle mean_slots)
        if "hist_len" in recs[0]:
            ms = np.array([r["hist_len"]["mean_slots"] for r in recs]); q = np.quantile(ms, [1/3, 2/3])
            for name, lo, hi in (("short", -1, q[0]), ("mid", q[0], q[1]), ("long", q[1], 99)):
                sub = [r for r, m in zip(recs, ms) if lo < m <= hi]
                for cn, a, b in (("G_coverage", "M1", "L6"), ("G_history", "L6", "H6")):
                    c = contrast(sub, a, b, istd, w, 7, channels=P0)
                    if c is None:
                        continue
                    for cch in P0:
                        all_tables.setdefault("hist_len_rows", []).append({"year": year, "stratum": name, "contrast": cn, "channel": cch, "gain_rmse": c["mean"]["gain_rmse"][cch], "n_cycles": len(sub)})
        if "hist_len_rows" in all_tables:
            pd.DataFrame(all_tables["hist_len_rows"]).to_csv(TABLES / "hist_len_strata.csv", index=False)
            out_md += ["### 周期级历史有效长度分层（mean_slots 三分位；RMSE 增益）", "", md(pd.DataFrame(all_tables["hist_len_rows"])), ""]
    # figures: 82-channel heatmaps for the obs_time contrasts on 2021 all and 2022 00Z
    for year in (2021, 2022):
        for sname in ("all",):
            ftab = all_tables.get(f"{year}_{sname}_contrasts82")
            if ftab is None or ftab.empty:
                continue
            for name in ("G_coverage", "G_history", "G_total", "G10", "G30", "dG"):
                sub = ftab.loc[ftab.contrast == name]
                if sub.empty:
                    continue
                rel = sub.set_index("channel")["rel_pct_mean"]
                fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 5]})
                surf = [rel.get(c, np.nan) for c in ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature", "mean_sea_level_pressure"]]
                axes[0].imshow(np.array(surf)[:, None], cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto"); axes[0].set_xticks([]); axes[0].set_yticks(range(4), ["U10", "V10", "T2M", "MSLP"]); axes[0].set_title("surface (rel % gain)")
                levels = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]; vars_ = ["geopotential", "u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"]
                M = np.array([[rel.get(f"{v}@{p}hPa", np.nan) for p in levels] for v in vars_])
                im = axes[1].imshow(M, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto"); axes[1].set_xticks(range(len(levels)), [str(p) for p in levels]); axes[1].set_yticks(range(len(vars_)), ["Z", "U", "V", "T", "q", "w"])
                axes[1].set_xlabel("hPa"); axes[1].set_title(f"{name}: rel % RMSE gain (seed mean), {year} {sname}"); fig.colorbar(im, ax=axes[1], fraction=0.03)
                fig.suptitle("exploratory: 82 channels, no multiplicity correction; blue = improvement"); fig.tight_layout(); fig.savefig(SUMMARY / f"heatmap_{name}_{year}_{sname}.png", dpi=130); plt.close(fig)
    # time-window gain figure: G_coverage / G_history / G_total (seed mean, relative %) for P0/P1 channels, 2021 all + per phase, 2022 00Z
    rows_f = []
    for year in (2021, 2022):
        for sname in ("all", "00Z", "06Z", "12Z", "18Z"):
            f = TABLES / f"contrasts82_{year}_{sname}.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f); d = d[d.channel.isin(P0 + P1)]
            for name in ("G_coverage", "G_history", "G_total", "G10", "G30"):
                dd = d[d.contrast == name]
                for _, r_ in dd.iterrows():
                    rows_f.append({"year": year, "subset": sname, "contrast": name, "channel": r_["channel"], "rel_pct": r_["rel_pct_mean"]})
    if rows_f:
        ff = pd.DataFrame(rows_f); ff.to_csv(TABLES / "window_gains_long.csv", index=False)
        for year in (2021, 2022):
            for name in ("G_coverage", "G_history", "G_total", "G10", "G30"):
                d = ff[(ff.year == year) & (ff.contrast == name)]
                if d.empty:
                    continue
                piv = d.pivot_table(index="channel", columns="subset", values="rel_pct").reindex(P0 + P1)
                subsets = [c for c in ("all", "00Z", "06Z", "12Z", "18Z") if c in piv.columns]
                fig, ax = plt.subplots(figsize=(11, 5.5)); x = np.arange(len(piv)); wd = 0.8 / max(1, len(subsets))
                for j, c in enumerate(subsets):
                    ax.bar(x + j * wd - 0.4 + wd / 2, piv[c].values, width=wd, label=c)
                ax.set_xticks(x, [c.replace("_component_of_wind", "").replace("temperature", "T").replace("geopotential", "Z").replace("mean_sea_level_pressure", "MSLP").replace("@", "@") for c in piv.index], rotation=45, ha="right")
                ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("relative RMSE gain (%) — positive = improvement"); ax.set_title(f"{name} ({year}); seed mean; exploratory, no multiplicity correction"); ax.legend(title="subset")
                fig.tight_layout(); fig.savefig(SUMMARY / f"window_gains_{name}_{year}.png", dpi=130); plt.close(fig)
    (SUMMARY / "summary_D.md").write_text("\n".join(out_md) + "\n")
    print(SUMMARY / "summary_D.md")


if __name__ == "__main__":
    main()
