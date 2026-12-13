"""Phase A / §0.2 baseline audit: one table for NC10 / NC30 / DA10 / DA30 per seed x year x phase x channel.

Only existing statistics are reused.  DA30 is incomplete (Tiny s42 paused at epoch 26/30, no result.json) and
is reported as NA.  Nothing here trains, resumes or touches checkpoints; the only optional computation is a
read-only 2021 daily-00Z evaluation of the finished NC30 checkpoint so the 2021-00Z subset (frequency-aligned
with 2022) has the same per-cycle evidence as the Step 7 anchors.

Sources
  * 2021 all-phase (1,460 cycles): ``result.json::selected_validation.physical_rmse_by_channel`` of each arm
    (da_09 physical_std scale -> converted to the actual input_std by the fixed ratio of Step 7 channels82).
  * 2021 daily 00Z (365 cycles): ``step7_nc_gain_da12/per_cycle_2021_o0.jsonl`` (background/da12/nc12) and,
    if computed here, ``outputs/obs_time_pilot/baseline_audit/per_cycle_2021_o0_extra.jsonl`` (nc30).
  * 2022 daily 00Z (365 cycles): ``step8_5_scaling_da12/evaluation/per_cycle_2022_o0.jsonl`` (all groups).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (AIFS_EXP, STEP7, STEP85, OUT, channel_names, input_std, loss_statistics, read_jsonl, rmse_from_per_cycle,
                     sha256_file, timestamp, git_head)

GROUP_OF = {}
for _i, _n in enumerate(channel_names()):
    GROUP_OF[_n] = _n.split("@")[0] if "@" in _n else _n


def _units():
    names = channel_names()
    units = {}
    for n in names:
        base = n.split("@")[0]
        units[n] = {"10m_u_component_of_wind": "m/s", "10m_v_component_of_wind": "m/s", "2m_temperature": "K",
                    "mean_sea_level_pressure": "Pa", "geopotential": "m2/s2", "u_component_of_wind": "m/s",
                    "v_component_of_wind": "m/s", "temperature": "K", "specific_humidity": "kg/kg",
                    "vertical_velocity": "Pa/s"}[base]
    return units


def _ratio_input_over_physical():
    """input_std / physical_std per channel: the fixed scale used by Step 7 channels82 (summary.json)."""
    s = json.loads((STEP7 / "channels82/summary.json").read_text())
    ratio = np.asarray(s["physical_scale"]["ratio_input_std_over_physical_std"], dtype=np.float64)
    direct = input_std() / np.asarray(loss_statistics()["physical_std"], dtype=np.float64)
    if not np.allclose(ratio, direct, rtol=1e-6, atol=1e-8):
        raise ValueError("physical_scale ratio in Step 7 differs from normalization.json / loss_statistics.json")
    return direct


def mse_n_from_result(result: dict) -> np.ndarray:
    """Normalised per-channel MSE from result.json (rmse was scaled with da_09 physical_std)."""
    phys = np.asarray(loss_statistics()["physical_std"], dtype=np.float64)
    rmse = np.asarray([result["selected_validation"]["physical_rmse_by_channel"][c] for c in channel_names()])
    return (rmse / phys) ** 2


def arm_sources():
    """(arm label, seed, year, phase) -> source description."""
    rows = []
    for seed in (42, 43):
        rows.append(("NC10", seed, 2021, "all", "result", AIFS_EXP / f"seed{seed}/neural_correction/formal/result.json"))
        rows.append(("DA10", seed, 2021, "all", "result", AIFS_EXP / f"seed{seed}/da/formal/result.json"))
    rows.append(("NC30", 42, 2021, "all", "result", STEP85 / "runs/tiny/nc/seed42/result.json"))
    return rows


def per_cycle_source(year: int):
    if year == 2021:
        return STEP7 / "per_cycle_2021_o0.jsonl"
    return STEP85 / "evaluation/per_cycle_2022_o0.jsonl"


def extra_per_cycle_path(year: int) -> Path:
    return OUT / "baseline_audit" / f"per_cycle_{year}_o0_extra.jsonl"


GROUP_ALIAS = {"nc10": "NC10", "da10": "DA10", "nc12": "NC10", "da12": "DA10", "nc30": "NC30", "tiny_nc": "NC30", "da30": "DA30", "tiny_da": "DA30", "m1": "M1", "l6": "L6", "h6": "H6"}
RECHECKS: list = []
ARMS = ("NC10", "NC30", "DA10", "DA30", "M1", "L6", "H6", "BG")
PHASES_2021 = {"all": (0, 6, 12, 18), "00Z": (0,), "06Z": (6,), "12Z": (12,), "18Z": (18,)}


def group_to_arm(group: str):
    if group == "background":
        return "BG", 0
    for prefix, arm in GROUP_ALIAS.items():
        if group.startswith(prefix + "_s"):
            rest = group[len(prefix) + 2:]
            seed, _, suffix = rest.partition("_")
            return (arm, int(seed)) if seed.isdigit() else (None, None)
    return None, None


def _unified_eval_path(year: int) -> Path:
    return OUT / "evaluation" / f"per_cycle_{year}_o0.jsonl"


def _legacy_sources():
    """(arm, seed, year, phase, kind, path) of the pre-existing statistics (result.json / Step 7 / Step 8.5 per-cycle)."""
    rows = []
    for seed in (42, 43):
        rows.append(("NC10", seed, 2021, "all", "result", AIFS_EXP / f"seed{seed}/neural_correction/formal/result.json"))
        rows.append(("DA10", seed, 2021, "all", "result", AIFS_EXP / f"seed{seed}/da/formal/result.json"))
        rows.append(("NC10", seed, 2021, "00Z", "per_cycle", STEP7 / "per_cycle_2021_o0.jsonl", f"nc12_s{seed}"))
        rows.append(("DA10", seed, 2021, "00Z", "per_cycle", STEP7 / "per_cycle_2021_o0.jsonl", f"da12_s{seed}"))
        rows.append(("NC10", seed, 2022, "00Z", "per_cycle", STEP85 / "evaluation/per_cycle_2022_o0.jsonl", f"nc12_s{seed}"))
        rows.append(("DA10", seed, 2022, "00Z", "per_cycle", STEP85 / "evaluation/per_cycle_2022_o0.jsonl", f"da12_s{seed}"))
    rows.append(("NC30", 42, 2021, "all", "result", STEP85 / "runs/tiny/nc/seed42/result.json"))
    for seed in (42, 43):
        rows.append(("NC30", seed, 2022, "00Z", "per_cycle", STEP85 / "evaluation/per_cycle_2022_o0.jsonl", f"tiny_nc_s{seed}"))
        rows.append(("DA30", seed, 2022, "00Z", "per_cycle", STEP85 / "evaluation/per_cycle_2022_o0.jsonl", f"tiny_da_s{seed}"))
    for seed in (42, 43):
        for arm, kind in (("NC30", "nc"), ("DA30", "da")):
            r = STEP85 / f"runs/tiny/{kind}/seed{seed}/result.json"
            if r.exists():
                rows.append((arm, seed, 2021, "all", "result", r))
    p = extra_per_cycle_path(2021)
    if p.exists():
        rows.append(("NC30", 42, 2021, "00Z", "per_cycle", p, "tiny_nc_s42"))
    rows.append(("BG", 0, 2021, "00Z", "per_cycle", STEP7 / "per_cycle_2021_o0.jsonl", "background"))
    rows.append(("BG", 0, 2022, "00Z", "per_cycle", STEP85 / "evaluation/per_cycle_2022_o0.jsonl", "background"))
    return [r for r in rows if Path(r[5]).exists()]


def build(ev: dict | None = None) -> pd.DataFrame:
    """Assemble the long table: unified per-cycle evaluation (obs_time_pilot/evaluation) first, legacy statistics as
    fallback (and as anchors: duplicates are compared, never silently overwritten).  DA30 / arms not finished -> absent (NA)."""
    names = channel_names(); units = _units(); ratio = _ratio_input_over_physical(); istd = input_std()
    loss_w = np.asarray(loss_statistics()["loss_weights"], dtype=np.float64)
    table = {}; meta = {}

    def put(arm, seed, year, phase, mse_n, cycles, src):
        key = (arm, seed, year, phase)
        if key in table:
            ref = np.sqrt(table[key]) * istd; new = np.sqrt(np.asarray(mse_n)) * istd
            RECHECKS.append({"arm": arm, "seed": seed, "year": year, "phase": phase, "ours": src, "ref": meta[key]["source"], "cycles": cycles,
                             "max_abs_diff": float(np.abs(new - ref).max()), "t2m_abs_diff": float(abs(new[2] - ref[2])), "pass_1e-4_t2m": bool(abs(new[2] - ref[2]) < 1e-4)})
            return
        table[key] = np.asarray(mse_n, dtype=np.float64); meta[key] = {"cycles": int(cycles), "source": src}

    # 1) unified per-cycle evaluation (all arms present in it), 2021 by phase and all, 2022 00Z
    for year in (2021, 2022):
        p = _unified_eval_path(year)
        if not p.exists():
            continue
        recs = read_jsonl(p); src = str(p.relative_to(OUT.parent.parent))
        phases = PHASES_2021 if year == 2021 else {"00Z": (0,)}
        for phase, hours in phases.items():
            sub = [r for r in recs if pd.Timestamp(r["valid_utc"]).hour in hours]
            if len(sub) < (1400 if phase == "all" else 360):
                continue                                   # incomplete evaluation (still running) must not enter the table
            for g in sub[0]["sse_n"]:
                arm, seed = group_to_arm(g)
                if arm is None or (year == 2021 and phase == "all" and len(sub) < 1400):
                    continue
                put(arm, seed, year, phase, rmse_from_per_cycle(sub, g, np.ones(82)) ** 2, len(sub), src)
    # 2) legacy statistics for whatever is still missing
    for arm, seed, year, phase, kind, path, *g in _legacy_sources():
        if (arm, seed, year, phase) in table:
            continue
        if kind == "result":
            r = json.loads(Path(path).read_text())
            if r["selected_validation"]["cycles"] == (1460 if year == 2021 else 1460):
                put(arm, seed, year, "all", mse_n_from_result(r), r["selected_validation"]["cycles"], str(Path(path).relative_to(OUT.parent.parent)))
        else:
            recs = read_jsonl(path)
            if not recs or g[0] not in recs[0]["sse_n"]:
                continue                                   # group not (yet) evaluated in that file
            put(arm, seed, year, phase, rmse_from_per_cycle(recs, g[0], np.ones(82)) ** 2, len(recs), str(Path(path).relative_to(OUT.parent.parent)))
    if ev:
        for (arm, seed, yr, phase), mse_n in ev.items():
            if (arm, seed, yr, phase) not in table:
                put(arm, seed, yr, phase, mse_n, 365, "in-memory evaluation")
    rows = []
    keys = sorted(table, key=lambda k: (ARMS.index(k[0]) if k[0] in ARMS else 99, k[1], k[2], k[3]))
    for key in keys:
        mse_n = table[key]; rmse = np.sqrt(mse_n) * istd; score = float(np.sqrt((mse_n * loss_w).sum()))
        for i, c in enumerate(names):
            rows.append({"arm": key[0], "seed": key[1], "year": key[2], "phase": key[3], "cycles": meta[key]["cycles"], "channel": c, "group": GROUP_OF[c], "unit": units[c],
                         "rmse": float(rmse[i]), "mse_n": float(mse_n[i]), "score_82ch": score, "source": meta[key]["source"]})
    return pd.DataFrame(rows)


def pivot(long: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, year, phase, channel) with NC10/NC30/DA10/DA30/BG columns (NaN = NA).

    Only observed (seed, year, phase) combinations are emitted; ``cycles_<arm>`` carries each arm's denominator so
    numbers with different denominators are never silently merged.  DA30 is always NaN (not a finished arm).
    """
    long = long.copy()
    key = ["seed", "year", "phase", "channel"]
    combos = long[key].drop_duplicates()
    base = long.drop_duplicates(key)[key + ["group", "unit"]]
    w = base.merge(combos, on=key, how="right")
    for arm in ARMS:
        sub = long[long.arm == arm]
        w = w.merge(sub[key + ["rmse", "cycles"]].rename(columns={"rmse": arm, "cycles": f"cycles_{arm}"}), on=key, how="left")
        sc = sub[["seed", "year", "phase", "score_82ch"]].drop_duplicates().rename(columns={"score_82ch": f"score_{arm}"})
        w = w.merge(sc, on=["seed", "year", "phase"], how="left")
    for arm in ARMS:
        if arm not in w:
            w[arm] = np.nan
        w[f"cycles_{arm}"] = w[f"cycles_{arm}"] if f"cycles_{arm}" in w else pd.Series(np.nan, index=w.index)
    # same error R for all arms: positive gain = improvement (plan §0.2)
    w["gain_NC10_minus_NC30"] = w["NC10"] - w["NC30"]
    w["gain_DA10_minus_DA30"] = w["DA10"] - w["DA30"]
    w["G10"] = w["NC10"] - w["DA10"]
    w["G30"] = w["NC30"] - w["DA30"]
    w["G30_minus_G10"] = w["G30"] - w["G10"]
    w["DA10_minus_NC30"] = w["DA10"] - w["NC30"]
    w["BG_minus_NC10"] = w["BG"] - w["NC10"]
    w["BG_minus_NC30"] = w["BG"] - w["NC30"]
    w["G_coverage"] = w["M1"] - w["L6"]; w["G_history"] = w["L6"] - w["H6"]; w["G_total"] = w["M1"] - w["H6"]
    w["DA30_status"] = "NA"
    cols = ["seed", "year", "phase", "channel", "group", "unit"] + [c for arm in ARMS for c in (arm, f"cycles_{arm}", f"score_{arm}")] + \
           ["gain_NC10_minus_NC30", "gain_DA10_minus_DA30", "G10", "G30", "G30_minus_G10", "DA10_minus_NC30", "BG_minus_NC10", "BG_minus_NC30", "G_coverage", "G_history", "G_total", "DA30_status"]
    return w[cols].sort_values(["year", "phase", "seed", "channel"]).reset_index(drop=True)


def score_table(w: pd.DataFrame) -> pd.DataFrame:
    cols = ["seed", "year", "phase"] + [c for c in w.columns if c.startswith("score_") or c.startswith("cycles_")]
    return w[cols].drop_duplicates().sort_values(["year", "phase", "seed"]).reset_index(drop=True)


def group_improvement_formulas(mse10: np.ndarray, mse30: np.ndarray, ix) -> dict:
    """Two within-group aggregations of the NC10->NC30 improvement (percent), both reported.

    ``loss_weighted`` (A): 1 - sum(mse30*w)/sum(mse10*w) — the quantity the score^2 contributions are made of.
    ``mean_normalized_mse`` (C): 1 - mean(mse30)/mean(mse10) over the group's channels — the column used in the
    Step 8.5 report §7.1b; it is dominated by the channel with the largest normalised error and is NOT the
    loss-weighted group MSE.  ``mean_per_channel_rmse``: mean(1 - rmse30/rmse10) (the 13-level mean column).
    """
    loss_w = np.asarray(loss_statistics()["loss_weights"], dtype=np.float64)[ix]
    ix = np.asarray(ix)
    return {"loss_weighted_pct": float(100 * (1 - (mse30[ix] * loss_w).sum() / (mse10[ix] * loss_w).sum())),
            "mean_normalized_mse_pct": float(100 * (1 - mse30[ix].mean() / mse10[ix].mean())),
            "mean_per_channel_rmse_pct": float(100 * np.mean(1 - np.sqrt(mse30[ix] / mse10[ix]))),
            "mean_per_channel_mse_pct": float(100 * np.mean(1 - mse30[ix] / mse10[ix]))}


def group_contribution_check() -> dict:
    """Recompute §7.1b of d573f0b from result.json: group share of the score^2 drop (NC10 -> NC30, s42, 2021 all)."""
    loss_w = np.asarray(loss_statistics()["loss_weights"], dtype=np.float64)
    names = channel_names()
    r10 = json.loads((AIFS_EXP / "seed42/neural_correction/formal/result.json").read_text())
    r30 = json.loads((STEP85 / "runs/tiny/nc/seed42/result.json").read_text())
    m10, m30 = mse_n_from_result(r10), mse_n_from_result(r30)
    contrib10 = m10 * loss_w; contrib30 = m30 * loss_w
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(GROUP_OF[n], []).append(i)
    tot_drop = float((contrib10 - contrib30).sum())
    out = {"score_NC10": float(np.sqrt(contrib10.sum())), "score_NC30": float(np.sqrt(contrib30.sum())),
           "score_drop": float(np.sqrt(contrib10.sum()) - np.sqrt(contrib30.sum())),
           "recorded": {"score_NC10": 0.817031, "score_NC30": 0.811382}, "groups": {}}
    reported_share = {"10m_u_component_of_wind": 12.2, "10m_v_component_of_wind": 12.8, "2m_temperature": 13.0, "mean_sea_level_pressure": 13.8,
                      "geopotential": 11.2, "u_component_of_wind": 4.9, "v_component_of_wind": 4.3, "temperature": 5.6, "specific_humidity": 8.5, "vertical_velocity": 13.5}
    reported_group = {"10m_u_component_of_wind": 1.93, "10m_v_component_of_wind": 2.05, "2m_temperature": 1.57, "mean_sea_level_pressure": 2.27,
                      "geopotential": 1.90, "u_component_of_wind": 0.73, "v_component_of_wind": 0.52, "temperature": 0.52, "specific_humidity": 0.92, "vertical_velocity": 0.90}
    ok_share = True; ok_group = True
    for g, ix in groups.items():
        drop = float((contrib10[ix] - contrib30[ix]).sum())
        share = float(100 * drop / tot_drop)
        formulas = group_improvement_formulas(m10, m30, ix)
        ok_share &= abs(share - reported_share[g]) < 0.06
        ok_group &= abs(formulas["mean_normalized_mse_pct"] - reported_group[g]) < 0.06
        out["groups"][g] = {"weight_share_pct": float(100 * loss_w[ix].sum() / loss_w.sum()),
                            "score2_drop": drop, "share_of_total_drop_pct": share, "reported_share_pct": reported_share[g],
                            **formulas, "reported_group_column_pct": reported_group[g], "n_channels": len(ix)}
    out["share_of_drop_reproduced"] = bool(ok_share)
    out["group_column_formula_identified_as"] = "1 - mean_i(mse30_i)/mean_i(mse10_i) (unweighted mean of normalised MSE over the group's channels)"
    out["group_column_reproduced"] = bool(ok_group)
    out["note"] = ("The 'share of total drop' column is loss-weighted (score^2 contributions); the 'group normalised MSE improvement' column of "
                   "Step 8.5 report §7.1b is the unweighted mean of normalised MSE, dominated by the channel with the largest normalised error "
                   "(e.g. T@1000 / w@1000). The two columns therefore use different within-group aggregations; the loss-weighted values are "
                   "geopotential 1.57%, u 0.66%, v 0.60%, T 0.80%, q 1.04%, w 1.57% (vs the report's 1.90/0.73/0.52/0.52/0.92/0.90).")
    return out


def to_csv(w: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w.to_csv(path, index=False, float_format="%.10g")


def write_outputs(w: pd.DataFrame, long: pd.DataFrame, out: Path):
    to_csv(w, out / "baseline_audit.csv")
    to_csv(long, out / "baseline_audit_long.csv")
    st = score_table(w)
    to_csv(st, out / "baseline_audit_scores.csv")
    chk = group_contribution_check()
    manifest = {"generated": timestamp(), "git_head": git_head(), "experiment_id": "obs_time_pilot",
                "inputs": {str(p.relative_to(out.parent.parent.parent)): sha256_file(p) for p in [Path(r[5]) for r in _legacy_sources()] + [STEP7 / "channels82/summary.json"] + ([_unified_eval_path(y) for y in (2021, 2022) if _unified_eval_path(y).exists()])},
                "DA30_status": "NA (Tiny s42 paused at step 118000/131520, epoch 26/30, best 0.809468 @113984; no result.json; not used)",
                "NC30_seeds": "s42 only (s43 not started)",
                "scale": "per-channel physical RMSE in actual input_std units; score = sqrt(sum mse_n*loss_weights) (da_09 frozen)",
                "contribution_check": chk}
    p = extra_per_cycle_path(2021)
    if p.exists():
        manifest["extra_per_cycle_2021_o0"] = {"path": str(p.relative_to(out.parent.parent.parent)), "sha256": sha256_file(p)}
    manifest["rechecks"] = RECHECKS
    (out / "baseline_audit_manifest.json").write_text(json.dumps(manifest, indent=2, default=float) + "\n")
    return manifest
