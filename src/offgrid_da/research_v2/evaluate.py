"""R1a.3 — evaluation under the pre-registered decision rules (plan §7): single-seed gates, two-seed confirmation with the 7-day circular block
bootstrap, candidate freeze manifest.  Pure functions on the per-cycle SSE records written by the trainer / the old-A reference.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as R
from . import metrics as MT
from ..dataset_v2.plan_e import common as C

IDX = {c: i for i, c in enumerate(C.CHANNELS_SHORT)}
WIND = ("10u", "10v"); SURF_GUARD = ("2t", "msl")


# ---------------------------------------------------------------------------------------------- records
def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def pooled(rows: list[dict], key: str = "sse", stratum: str | None = None, hours: tuple | None = None, bg: bool = False) -> tuple[np.ndarray, int]:
    """Pooled cos-lat SSE per channel over the selected cycles (optionally a spatial stratum and a phase subset); the denominator comes from ``pooled_den``."""
    sel = [r for r in rows if hours is None or r["hour"] in hours]
    if not sel:
        return np.zeros(82), 0
    def pick(rec, sub):
        d_ = rec if sub is None else rec["strata"][sub]
        for k_ in (("sse_bg", "sse_bg_physical") if bg else (key, "sse_physical", "sse")):        # old-A records carry *_physical names, trainer records "sse"
            if k_ in d_:
                return d_[k_]
        raise KeyError(f"{key} not found in record")
    if stratum is None:
        sse = np.sum([pick(r, None) for r in sel], axis=0)
    else:
        sse = np.sum([pick(r, stratum) for r in sel], axis=0)
    return np.asarray(sse, dtype=np.float64), len(sel)


def pooled_den(rows: list[dict], stratum: str | None = None, hours: tuple | None = None) -> float:
    """Cos-lat denominator matching ``pooled``: per-cycle denominators summed (full grid) or the stratum's mask area × cycles."""
    sel = [r for r in rows if hours is None or r["hour"] in hours]
    if stratum is None:
        return float(sum(r["den"] for r in sel))
    return MT.den_of_mask(_mask(stratum)) * len(sel)


def _mask(name: str):
    if name not in _CACHE:
        from . import stats as ST
        _CACHE.update(ST.StaticFields().strata())
    return _CACHE[name]


def stratum_den(mask_den_one_cycle: float, n: int) -> float:
    return mask_den_one_cycle * n


def rmse(sse: np.ndarray, den: float, std: np.ndarray, ch: str) -> float:
    """Physical RMSE of a channel from PHYSICAL per-cycle SSE records (the records are physical; no further scaling)."""
    i = IDX[ch]; return float(math.sqrt(sse[i] / den))


def load_result(recipe: str, seed: int) -> dict:
    d = R.RUN_DIR / "r1a" / f"{recipe}_s{seed}"
    return {"dir": d, "result": json.loads((d / "result.json").read_text()), "per_cycle": read_jsonl(d / "per_cycle_val_selected.jsonl"), "validation": read_jsonl(d / "validation.jsonl"),
            "best_sha": R.sha256_file(d / "best.pt") if (d / "best.pt").exists() else None}


def old_a_reference() -> dict:
    d = R.RUN_DIR / "r1a/smoke_oldref"; rec = json.loads((d / "old_a_reference.json").read_text())
    out = {"record": rec}
    for s in (42, 43):
        out[s] = {"per_cycle": read_jsonl(d / f"old_A_s{s}_per_cycle_2021.jsonl")}
    return out


# ---------------------------------------------------------------------------------------------- single-seed gate
def single_seed_gate(new: dict, old_rows: list[dict], stats: dict, recipe: str, seed: int) -> dict:
    """``new``: load_result(recipe, seed) — EMA best weights (the only weights allowed to select); ``old_rows``: old A s``seed`` per-cycle records."""
    w, std = stats["weights"], stats["std"]; rows = new["per_cycle"]; res = new["result"]
    sse, n = pooled(rows); den = pooled_den(rows); sse_o, n_o = pooled(old_rows, key="sse_physical"); sse_bg_new, _ = pooled(rows, bg=True)
    J = MT.score_from_sse(sse, den, w, std); J_s = MT.score_from_sse(sse_o, den, w, std); B_new = MT.score_from_sse(sse_bg_new, den, w, std); B = B_new
    checks = {}
    checks["vs_bg"] = {"B": B_new, "J": J, "improvement_pct": MT.relative_pct(J, B_new), "ok": MT.relative_pct(J, B_new) >= R.THRESHOLDS["vs_bg_pct"]}
    checks["vs_old_a"] = {"J_old_a": J_s, "J": J, "improvement_pct": MT.relative_pct(J, J_s), "ok": MT.relative_pct(J, J_s) >= R.THRESHOLDS["vs_old_a_pct"]}
    checks["bg_denominators_equal_old_and_new"] = abs(B - B_new) <= 1e-9 * B and n == len(old_rows)
    # wind: each component not worse than BG; vs old-A each ≤ 0.5 %; T2M / MSLP ≤ 0.5 %
    wind = {}
    for ch in WIND + SURF_GUARD:
        r_new, r_old, r_bg = rmse(sse, den, std, ch), rmse(sse_o, den, std, ch), rmse(sse_bg_new, den, std, ch)
        wind[ch] = {"new": r_new, "old_a": r_old, "bg": r_bg, "degradation_vs_old_a_pct": 100 * (r_new - r_old) / r_old, "degradation_vs_bg_pct": 100 * (r_new - r_bg) / r_bg}
    for ch in WIND:
        wind[ch]["ok"] = bool(wind[ch]["degradation_vs_bg_pct"] <= 0 and wind[ch]["degradation_vs_old_a_pct"] <= R.THRESHOLDS["wind_vs_old_a_pct"])
    for ch in SURF_GUARD:
        wind[ch]["ok"] = bool(wind[ch]["degradation_vs_old_a_pct"] <= R.THRESHOLDS["t2m_mslp_vs_old_a_pct"])
    checks["wind_and_surface"] = wind
    # ocean × 06/18Z winds vs old-A ≤ 1.0 %
    ocean = {}
    for ch in WIND:
        s_n, k = pooled(rows, stratum="ocean", hours=(6, 18)); s_o, _ = pooled(old_rows, key="sse_physical", stratum="ocean", hours=(6, 18)); s_b, _ = pooled(old_rows, key="sse_physical", stratum="ocean", hours=(6, 18), bg=True)
        den_o = pooled_den(rows, stratum="ocean", hours=(6, 18))
        rn, ro, rb = rmse(s_n, den_o, std, ch), rmse(s_o, den_o, std, ch), rmse(s_b, den_o, std, ch)
        ocean[ch] = {"new": rn, "old_a": ro, "bg": rb, "degradation_vs_old_a_pct": 100 * (rn - ro) / ro, "degradation_vs_bg_pct": 100 * (rn - rb) / rb, "n_cycles": k, "ok": bool(100 * (rn - ro) / ro <= R.THRESHOLDS["ocean_06_18_wind_vs_old_a_pct"])}
    checks["ocean_06_18_wind"] = ocean
    # groups: any group > 1 % worse than old-A → manual review; ≥ 3 adjacent levels of one variable each > 1 % → manual review
    mse_n, mse_o = sse / den / std ** 2, sse_o / den / std ** 2
    g_new, g_old = MT.group_table(mse_n, w), MT.group_table(mse_o, w)
    groups = {k: {"new": g_new[k], "old_a": g_old[k], "degradation_pct": 100 * (g_new[k] - g_old[k]) / g_old[k]} for k in g_new}
    level_deg = {C.CHANNELS_SHORT[i]: 100 * (math.sqrt(mse_n[i]) - math.sqrt(mse_o[i])) / math.sqrt(mse_o[i]) for i in range(4, 82)}
    adjacent = []
    for v, base in enumerate(range(4, 82, 13)):
        run = 0
        for j in range(13):
            run = run + 1 if level_deg[C.CHANNELS_SHORT[base + j]] > R.THRESHOLDS["adjacent_level_review"]["pct"] else 0
            if run >= R.THRESHOLDS["adjacent_level_review"]["n_levels"]:
                adjacent.append(C.LEVEL_ORDER[v])
    flags = [k for k, g in groups.items() if g["degradation_pct"] > R.THRESHOLDS["group_vs_old_a_review_pct"]] + [f"adjacent_levels:{v}" for v in adjacent]
    checks["groups"] = {"by_group": groups, "level_degradation_pct": level_deg, "manual_review_flags": flags}
    # stability: last EMA score within 0.3 % of best; otherwise INCONCLUSIVE if still improving
    hist = [h for h in new["validation"] if h["step"] > 0]
    last = hist[-1]; best_rec = min(hist, key=lambda h: (h["score"], h["step"]))
    last_vs_best = 100 * (last["score"] - best_rec["score"]) / best_rec["score"]
    still_improving = False
    if len(hist) >= 3:
        still_improving = 100 * (hist[-3]["score"] - last["score"]) / hist[-3]["score"] >= R.THRESHOLDS["unstable_improvement_pct"]
    last_interval = 100 * (hist[-2]["score"] - last["score"]) / hist[-2]["score"] if len(hist) >= 2 else 0.0
    best_is_last = best_rec["step"] == last["step"]
    checks["stability"] = {"best_step": best_rec["step"], "last_step": last["step"], "last_vs_best_pct": last_vs_best, "stable": last_vs_best <= R.THRESHOLDS["last_vs_best_pct"],
                           "last_two_intervals_improvement_pct": 100 * (hist[-3]["score"] - last["score"]) / hist[-3]["score"] if len(hist) >= 3 else None, "last_interval_improvement_pct": last_interval, "best_is_last": best_is_last,
                           "inconclusive": (not last_vs_best <= R.THRESHOLDS["last_vs_best_pct"]) and bool(still_improving or (best_is_last and last_interval >= R.THRESHOLDS["unstable_improvement_pct"]))}
    checks["reload"] = {"ok": res["checks"]["ok"], "selected_full_val_score": res["checks"]["selected_full_val_score"], "recorded_best": res["best_score"], "best_step": res["best_step"], "early_stopped": res["early_stopped"], "steps": res["steps"]}
    hard = [k for k in ("vs_bg", "vs_old_a") if not checks[k]["ok"]] + [f"wind:{c}" for c in WIND + SURF_GUARD if not wind[c]["ok"]] + [f"ocean:{c}" for c in ocean if not ocean[c]["ok"]]
    if not checks["reload"]["ok"]:
        hard.append("reload")
    if not checks["bg_denominators_equal_old_and_new"]:
        hard.append("denominator mismatch")
    verdict = "FAIL" if hard else ("INCONCLUSIVE" if checks["stability"]["inconclusive"] else ("MANUAL_REVIEW" if flags else "PASS"))
    # historical S wind disadvantage (diagnostic only)
    return {"recipe": recipe, "seed": seed, "score": J, "score_old_a": J_s, "score_bg": B_new, "checks": checks, "hard_failures": hard, "manual_review_flags": flags, "verdict": verdict,
            "wind_disadvantage_note": "historical A vs S ≈ 1.08–1.09 % on U10 / V10 (Phase 1A); S is NOT rerun here — report whether the disadvantage persists vs BG / old-A only"}


_CACHE = {}


def _ocean_mask():
    if "ocean" not in _CACHE:
        from . import stats as ST
        _CACHE["ocean"] = ST.StaticFields().strata()["ocean"]
    return _CACHE["ocean"]


# ---------------------------------------------------------------------------------------------- bootstrap
def circular_block_indices(n_days: int, L: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, L]); n_blocks = -(-n_days // L)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks)); idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n_days
    return idx.reshape(n_boot, -1)[:, :n_days]


def bootstrap_two_seed(rows_by_seed: dict, ref_by_seed: dict, weights: np.ndarray, std: np.ndarray, L: int = R.R1A["boot_block_days"], n_boot: int = R.R1A["boot_n"], seed: int = R.R1A["boot_seed"]) -> dict:
    """7-day circular block bootstrap (days keep all four phases; models and seeds share the resampled indices).  Per resample: scores are
    recomputed from the resampled SSE, averaged over the two seeds, then r = 100 (J_oldA − J_new) / J_oldA.  Reference = old A (same seed);
    BG reported too."""
    seeds = sorted(rows_by_seed); out = {}
    day_sse = {}; day_den = {}
    for tag, by in (("new", rows_by_seed), ("old", ref_by_seed), ("bg", {s: ref_by_seed[s] for s in seeds})):
        for s in seeds:
            rows = by[s]; days = sorted({r["sample_id"][:8] for r in rows}); di = {d: i for i, d in enumerate(days)}
            key = "sse_physical" if tag == "old" else ("sse_bg_physical" if tag == "bg" else "sse")
            acc = np.zeros((len(days), 82)); dn = np.zeros(len(days))
            for r in rows:
                i = di[r["sample_id"][:8]]; acc[i] += np.asarray(r[key]); dn[i] += r["den"]
            day_sse[(tag, s)] = acc; day_den[(tag, s)] = dn
    n_days = len(days); idx = circular_block_indices(n_days, L, n_boot, seed)
    def score(tag, s, sel=None):
        a = day_sse[(tag, s)]; d = day_den[(tag, s)]
        if sel is None:
            return np.array([MT.score_from_sse(a.sum(0), d.sum(), weights, std)]), None
        S = a[sel].sum(1); D = d[sel].sum(1)                                                       # [n_boot, 82], [n_boot]
        return np.sqrt(((S / D[:, None] / std ** 2) * weights).sum(1)), None
    point = {tag: {s: float(score(tag, s)[0][0]) for s in seeds} for tag in ("new", "old", "bg")}
    boot = {tag: {s: score(tag, s, idx)[0] for s in seeds} for tag in ("new", "old", "bg")}
    mean_new = np.mean([boot["new"][s] for s in seeds], axis=0); mean_old = np.mean([boot["old"][s] for s in seeds], axis=0); mean_bg = np.mean([boot["bg"][s] for s in seeds], axis=0)
    r_old = 100 * (mean_old - mean_new) / mean_old; r_bg = 100 * (mean_bg - mean_new) / mean_bg
    per_seed_old = {str(s): 100 * (boot["old"][s] - boot["new"][s]) / boot["old"][s] for s in seeds}
    out["L"] = L; out["n_boot"] = n_boot; out["n_days"] = n_days; out["point"] = point
    out["point_mean_new"] = float(np.mean(list(point["new"].values()))); out["point_mean_old"] = float(np.mean(list(point["old"].values()))); out["point_mean_bg"] = float(np.mean(list(point["bg"].values())))
    out["r_point_vs_old_a"] = MT.relative_pct(out["point_mean_new"], out["point_mean_old"]); out["r_point_vs_bg"] = MT.relative_pct(out["point_mean_new"], out["point_mean_bg"])
    out["ci95_vs_old_a"] = [float(np.percentile(r_old, 2.5)), float(np.percentile(r_old, 97.5))]; out["lower_bound_vs_old_a"] = out["ci95_vs_old_a"][0]
    out["ci95_vs_bg"] = [float(np.percentile(r_bg, 2.5)), float(np.percentile(r_bg, 97.5))]
    out["ci95_per_seed_vs_old_a"] = {s: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for s, v in per_seed_old.items()}
    out["fraction_r_le_0_vs_old_a"] = float((r_old <= 0).mean())
    out["per_seed_point_r_vs_old_a"] = {str(s): 100 * (point["old"][s] - point["new"][s]) / point["old"][s] for s in seeds}
    out["pass"] = bool(out["lower_bound_vs_old_a"] > 0)
    # sensitivity 3 / 14 days
    sens = {}
    for L2 in R.R1A["boot_sensitivity"]:
        if L2 == L:
            sens[str(L2)] = out["ci95_vs_old_a"]; continue
        idx2 = circular_block_indices(n_days, L2, n_boot, seed)
        b_new = np.mean([score("new", s, idx2)[0] for s in seeds], axis=0); b_old = np.mean([score("old", s, idx2)[0] for s in seeds], axis=0)
        r2 = 100 * (b_old - b_new) / b_old; sens[str(L2)] = [float(np.percentile(r2, 2.5)), float(np.percentile(r2, 97.5))]
    out["sensitivity_by_block_days"] = sens
    return out


# ---------------------------------------------------------------------------------------------- candidate freeze
def candidate_freeze(recipe: str, decisions: dict, boot: dict, stats: dict, gates: dict) -> dict:
    """Immutable read-only copies of the two EMA best checkpoints + manifest.  Never touches any existing best / default NC / downstream config."""
    cand = R.RUN_DIR / "r1a/candidates"; cand.mkdir(parents=True, exist_ok=True)
    entries = {}
    for seed in (42, 43):
        new = load_result(recipe, seed); src = new["dir"] / "best.pt"; dst = cand / f"{recipe}_s{seed}_ema_best.pt"
        if dst.exists() and R.sha256_file(dst) != new["best_sha"]:
            raise PermissionError("candidate copy differs from best.pt — refusing to overwrite")
        if not dst.exists():
            import shutil; shutil.copy2(src, dst)
        sha = R.sha256_file(dst)
        if sha != new["best_sha"]:
            raise PermissionError("candidate copy sha mismatch")
        os.chmod(dst, 0o444)
        entries[str(seed)] = {"file": str(dst), "sha256": sha, "bytes": dst.stat().st_size, "step": new["result"]["best_step"], "score": new["result"]["best_score"], "recipe": recipe,
                              "model_config": new["result"]["signature"]["model_config"], "state_dict_contract": {"n_tensors": 255, "dtype": "float32", "keys_sha256": hashlib.sha256("\n".join(sorted(__import__("torch").load(dst, map_location="cpu", weights_only=False)["ema"]["shadow"].keys()))).hexdigest()},
                              "normalization": {"state_stats_sha256": stats["state_stats_sha256"], "loss_weights_sha256": stats["loss_weights_sha256"], "static_standardized_sha256": new["result"]["signature"]["static_sha256"]},
                              "training_data_signature": new["result"]["signature"]["train"], "reload_checks": new["result"]["checks"]["ok"], "selected_full_val_score": new["result"]["checks"]["selected_full_val_score"]}
    manifest = {"experiment_id": R.EXP_ID, "frozen_at": R.timestamp(), "git_head": R.git_head(), "verdict": "R1A_CANDIDATE_PASS", "recipe": recipe, "candidates": entries, "decision": decisions, "bootstrap": boot,
                "normalization_files": stats["files_sha256"], "gates": gates, "code": R.research_code_sha256(), "status": "CANDIDATE (not the default production NC; no downstream config changed; DA not started)"}
    R.atomic_json(cand / "candidate_manifest.json", manifest); os.chmod(cand / "candidate_manifest.json", 0o444)
    return manifest
