"""Pure functions of Phase 1A.2 (``phase1a_2_nc_fix_overfit``, plan docs/PHASE1A_2_NC_FIX_AND_OVERFITTING_PLAN.md @ e9c8985).

D2  curve / ledger checks of the six historical runs, fixed diagnostic sample selection (192 train + 192 val), Δtrain / Δval / Δgap, per-group /
    channel / phase / stratum deterioration identities, parameter norms per module from checkpoints.
D3  early-stopping replay on the recorded per-epoch validation scores (same LR sequence, same validation year; post-hoc).
D4  experiment-plan helpers (cost model from measured epoch times).

No training, no download, no 2022/2023 access: everything consumes existing ledgers, checkpoints and per-cycle files read-only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "phase1a_2_nc_fix_overfit"
RUN_ID = "20261220"
PHASES = (0, 6, 12, 18)
TRAIN_YEARS = (2018, 2019, 2020)
SEEDS = (42, 43)


# ---------------------------------------------------------------------------------------------
# D2: diagnostic sample selection (fixed, documented)
# ---------------------------------------------------------------------------------------------
def diagnostic_samples(val_times, train_times) -> dict:
    """192 validation cycles: every month × every phase × the days {1, 9, 17, 25} of 2021.  192 training cycles: every month × every phase × four
    cycles whose years rotate over 2018 / 2019 / 2020 (k = 0..3 → year 2018 + (k % 3), the fourth cycle takes the year that keeps the per-(month,
    phase) balance as even as possible: 2018 + ((month + phase_index) % 3)) and days {5, 15, 25, 10}.  The same samples are used for every weight
    (paired).  Returns the indices into the two split lists plus the full description."""
    val_idx = {t.isoformat(): i for i, t in enumerate(val_times)}; tr_idx = {t.isoformat(): i for i, t in enumerate(train_times)}
    val_sel, tr_sel, missing = [], [], []
    for m in range(1, 13):
        for pi, h in enumerate(PHASES):
            for d in (1, 9, 17, 25):
                t = pd.Timestamp(2021, m, d, h).isoformat()
                (val_sel.append(val_idx[t]) if t in val_idx else missing.append(t))
            for k, d in enumerate((5, 15, 25, 10)):
                y = 2018 + (k % 3) if k < 3 else 2018 + ((m + pi) % 3)
                t = pd.Timestamp(y, m, d, h).isoformat()
                (tr_sel.append(tr_idx[t]) if t in tr_idx else missing.append(t))
    return {"val": val_sel, "train": tr_sel, "missing": missing, "n_val": len(val_sel), "n_train": len(tr_sel),
            "rule": "val: 2021 month × phase × days {1, 9, 17, 25}; train: month × phase × days {5, 15, 25, 10} with years 2018/2019/2020 rotated (k % 3; fourth = 2018 + (month + phase_index) % 3); identical for every weight"}


# ---------------------------------------------------------------------------------------------
# D2: ledger / curve analysis of one run
# ---------------------------------------------------------------------------------------------
def analyse_run_ledger(config: dict, epochs: list[dict], validation: list[dict], result: dict, lr_schedule, batches_per_epoch: int) -> dict:
    """Consistency checks and curve summaries of one historical run from its own ledger files (no GPU):
    epoch indices, step counts, LR sequence vs ``lr_schedule``, baseline constancy (same validation data every epoch), best / last / near-best
    band / continuous-worsening start, oscillation vs sustained worsening, clip fraction and gradient norms, train-loss monotonicity."""
    E = len(epochs)
    checks = {}
    checks["epochs_rows"] = len(epochs) == config["epochs"]
    checks["epoch_index_sequential"] = [r["epoch"] for r in epochs] == list(range(E))
    checks["steps_multiple_of_epoch"] = all(r["step"] == (r["epoch"] + 1) * batches_per_epoch for r in epochs)
    vrows = [r for r in validation if r["epoch"] is not None and r["epoch"] >= 0]
    checks["validation_rows_31"] = len(validation) == E + 1 and validation[0]["epoch"] == -1 and validation[0]["step"] == 0
    checks["validation_epoch_matches_ledger"] = [r["epoch"] for r in vrows] == list(range(E)) and all(abs(v["score"] - e["validation_score"]) == 0 for v, e in zip(vrows, epochs))
    lr_expected = [lr_schedule((e + 1) * batches_per_epoch, config["warmup_steps"], config["epochs"] * batches_per_epoch) * config["optimizer"]["lr"] for e in range(E)]   # lr_schedule returns the multiplier; LambdaLR multiplies the base lr
    checks["lr_sequence_matches_schedule"] = all(abs(v["learning_rate"] - l) <= 1e-12 * max(l, 1e-30) for v, l in zip(vrows, lr_expected)) and all(abs(r["learning_rate_end"] - l) <= 1e-12 * max(l, 1e-30) for r, l in zip(epochs, lr_expected))
    b0 = {r["baseline0_score"] for r in validation}
    checks["baseline0_constant_over_epochs"] = len(b0) == 1                                   # the validation data / target do not change between epochs
    checks["identity_at_step0"] = validation[0]["score"] == validation[0]["baseline0_score"]
    best_i = min(range(E), key=lambda i: (epochs[i]["validation_score"], i))
    scores = [r["validation_score"] for r in epochs]; best = scores[best_i]
    after = scores[best_i + 1:]
    near_best = [i + 1 for i, s in enumerate(scores) if s <= best * 1.001]                     # 1-based epochs within 0.1 % of the best
    worse_after = [s > best for s in after]
    sustained_start = (best_i + 2) if (after and all(worse_after)) else None                    # 1-based epoch right after the best when every later epoch is worse than the best
    ups = sum(1 for i in range(1, len(after)) if after[i] > after[i - 1]); downs = sum(1 for i in range(1, len(after)) if after[i] < after[i - 1])
    curve = {"epoch_1based": list(range(1, E + 1)), "train_loss_mean": [r["train_loss_mean"] for r in epochs], "sqrt_train_loss": [math.sqrt(r["train_loss_mean"]) for r in epochs],
             "val_score": scores, "val_t2m_K": [r["validation_t2m_rmse_K"] for r in epochs], "lr": lr_expected, "grad_norm_mean": [r["gradient_norm_mean"] for r in epochs],
             "clip_fraction": [r["clip_fraction"] for r in epochs], "epoch_wall_s": [r["epoch_wall_seconds"] for r in epochs], "val_seconds": [r["validation_seconds"] for r in epochs]}
    train = curve["train_loss_mean"]
    mono_breaks = sum(1 for i in range(1, len(train)) if train[i] > train[i - 1])
    summary = {"best_epoch_1based": best_i + 1, "best_score": best, "best_t2m_K": epochs[best_i]["validation_t2m_rmse_K"], "last_score": scores[-1], "last_t2m_K": epochs[-1]["validation_t2m_rmse_K"],
               "last_relative_worsening": (scores[-1] - best) / best, "e27_e30_relative": (scores[-1] - scores[-4]) / scores[-4], "near_best_band_epochs_1based": near_best, "near_best_band_n": len(near_best),
               "sustained_worsening_start_1based": sustained_start, "epochs_after_best": len(after), "ups_after_best": ups, "downs_after_best": downs,
               "train_loss_first_last": [train[0], train[-1]], "train_loss_monotone_decreasing": mono_breaks == 0, "train_loss_increase_epochs": mono_breaks,
               "train_sqrt_loss_at_best": math.sqrt(train[best_i]), "train_sqrt_loss_last": math.sqrt(train[-1]), "online_train_val_gap_at_best": math.sqrt(train[best_i]) - best,
               "online_train_val_gap_last": math.sqrt(train[-1]) - scores[-1], "clip_fraction_first_best_last": [epochs[0]["clip_fraction"], epochs[best_i]["clip_fraction"], epochs[-1]["clip_fraction"]],
               "grad_norm_first_best_last": [epochs[0]["gradient_norm_mean"], epochs[best_i]["gradient_norm_mean"], epochs[-1]["gradient_norm_mean"]],
               "lr_at_best": lr_expected[best_i], "lr_at_best_fraction_of_peak": lr_expected[best_i] / config["optimizer"]["lr"],
               "online_loss_caveat": "train_loss_mean is an online average over an epoch whose weights change step by step and the weights differ between epochs; it is NOT the loss of one fixed checkpoint — the same-checkpoint train/val gap comes from the D2 replay",
               "result_json_best_matches_ledger": result["best_step"] == epochs[best_i]["step"] and result["best_epoch"] == best_i and result["selected_validation"]["score"] == best}
    return {"checks": checks, "summary": summary, "curve": curve}


def parameter_norms(state_dict: dict) -> dict:
    """Squared L2 norm per top-level module and total, plus the number of parameters (CPU, from a checkpoint state dict)."""
    out = {}; total = 0.0; n = 0
    for k, v in state_dict.items():
        m = k.split(".")[0]; v = np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, np.float64)
        out[m] = out.get(m, 0.0) + float((v ** 2).sum()); total += float((v ** 2).sum()); n += v.size
    return {"module_sq_norm": out, "total_sq_norm": total, "total_l2": math.sqrt(total), "n_parameters": int(n)}


# ---------------------------------------------------------------------------------------------
# D2: same-checkpoint train / val deltas and deterioration identities (operate on per-sample SSE arrays)
# ---------------------------------------------------------------------------------------------
def pooled_score2(sse: np.ndarray, weights, den: float = 1.0) -> float:
    """score² = Σ_c w_c · Σ_s SSE[s, c] / (n · den); SSE rows are cos-lat weighted sums, ``den`` the per-cycle cos-lat denominator."""
    w = np.asarray(weights, np.float64); sse = np.asarray(sse, np.float64)
    return float((sse.sum(0) / (len(sse) * den) * w).sum())


def deltas(train_best, train_last, val_best, val_last, weights, den: float = 1.0) -> dict:
    """Δtrain, Δval and Δgap = Δval − Δtrain on score² (main), score and per-group score², from per-sample SSE of the SAME samples."""
    out = {}
    p2 = lambda a: pooled_score2(a, weights, den)
    for key, fn in (("score2", lambda a, b: p2(a) - p2(b)), ("score", lambda a, b: math.sqrt(p2(a)) - math.sqrt(p2(b)))):
        dt, dv = fn(train_last, train_best), fn(val_last, val_best)
        out[key] = {"delta_train_last_minus_best": dt, "delta_val_last_minus_best": dv, "delta_gap": dv - dt, "val_best": (p2(val_best) if key == "score2" else math.sqrt(p2(val_best))),
                    "val_last": (p2(val_last) if key == "score2" else math.sqrt(p2(val_last))), "train_best": (p2(train_best) if key == "score2" else math.sqrt(p2(train_best))),
                    "train_last": (p2(train_last) if key == "score2" else math.sqrt(p2(train_last)))}
    return out


def group_channel_deterioration(sse_best: np.ndarray, sse_last: np.ndarray, weights, groups, names, den: float = 1.0) -> dict:
    """Per-group and per-channel change last − best in normalised MSE (mean over samples) and its share of the total score² change:
    Δscore² = Σ_c w_c ΔMSE_c = Σ_g Δ_g (exact).  Negative = last is better."""
    w = np.asarray(weights, np.float64); mse_b = np.asarray(sse_best, np.float64).mean(0) / den; mse_l = np.asarray(sse_last, np.float64).mean(0) / den
    d_mse = mse_l - mse_b; d_ch = w * d_mse; total = float(d_ch.sum())
    per_group = {}
    for g, ix in groups:
        per_group[names[ix[0]].split("@")[0]] = {"delta_score2": float(d_ch[ix].sum()), "delta_mse_by_channel": {names[c]: float(d_mse[c]) for c in ix}, "rmse_ratio_last_over_best_by_channel": {names[c]: math.sqrt(mse_l[c] / mse_b[c]) for c in ix}}
    return {"delta_score2_total": total, "per_group": per_group, "per_channel_delta_score2": {names[c]: float(d_ch[c]) for c in range(len(names))}, "per_channel_rmse_ratio": {names[c]: math.sqrt(mse_l[c] / mse_b[c]) for c in range(len(names))},
            "group_share_of_delta": {g: (v["delta_score2"] / total if total != 0 else None) for g, v in per_group.items()}, "sum_of_group_deltas_equals_total": abs(sum(v["delta_score2"] for v in per_group.values()) - total) <= 1e-12 * max(abs(total), 1e-30)}


def partition_delta(sse_best_parts: dict, sse_last_parts: dict, shares: dict, weights, den: float = 1.0) -> dict:
    """Δscore² (last − best) over additive parts (phases or strata): Δ_total = Σ share × Δ_part (exact because SSE and denominators are additive)."""
    w = np.asarray(weights, np.float64); parts = {}; recon = 0.0
    for k in shares:
        mse_b = np.asarray(sse_best_parts[k], np.float64).sum(0); mse_l = np.asarray(sse_last_parts[k], np.float64).sum(0)
        # a part's Δscore² contribution uses its own pooled MSE within the part and its denominator share
        db = float((mse_b * w).sum()) / max(np.asarray(sse_best_parts[k]).shape[0], 1) / den; dl = float((mse_l * w).sum()) / max(np.asarray(sse_last_parts[k]).shape[0], 1) / den
        parts[k] = {"delta_score2_within_part": dl - db, "share": shares[k], "contribution": shares[k] * (dl - db)}
        recon += shares[k] * (dl - db)
    return {"parts": parts, "reconstructed_delta": recon, "shares_sum": float(sum(shares.values()))}


# ---------------------------------------------------------------------------------------------
# D3: early-stopping replay (post-hoc, same validation year, original LR sequence)
# ---------------------------------------------------------------------------------------------
def early_stopping_replay(scores: list[float], patience: int, min_delta: float = 0.0) -> dict:
    """Read the recorded per-epoch validation scores (1-based epochs) in order; an epoch improves when score < best − min_delta (a tie keeps the
    earlier weights); stop after ``patience`` consecutive non-improving epochs and restore the best seen so far.  Returns the stop / restore
    epochs (1-based), the restored score, the update steps actually spent (through the stop epoch) and the fraction saved."""
    best_i = 0; best = float("inf"); bad = 0; stop_i = None                     # the first epoch always counts as an improvement
    for i, s in enumerate(scores):
        if s < best - min_delta:
            best, best_i, bad = s, i, 0
        else:
            bad += 1
            if bad >= patience:
                stop_i = i; break
    stop_i = len(scores) - 1 if stop_i is None else stop_i
    return {"patience": patience, "min_delta": min_delta, "stopped": stop_i < len(scores) - 1 or bad >= patience, "stop_epoch_1based": stop_i + 1, "restore_epoch_1based": best_i + 1, "restored_score": best,
            "epochs_run": stop_i + 1, "epochs_total": len(scores), "fraction_of_epochs_saved": 1 - (stop_i + 1) / len(scores), "best_of_full_run": min(scores), "equals_full_run_best": best == min(scores)}


def fixed_epoch_replay(curve: dict, epochs_fixed=(10, 12, 15, 30), batches_per_epoch: int = 4384) -> list[dict]:
    """Score / T2M at the fixed epochs vs the full-run best checkpoint; steps = epoch × batches_per_epoch."""
    rows = []
    best_i = int(np.argmin(curve["val_score"]))
    for e in epochs_fixed:
        i = e - 1
        rows.append({"epoch_1based": e, "score": curve["val_score"][i], "t2m_K": curve["val_t2m_K"][i], "steps": e * batches_per_epoch, "fraction_of_full_steps": e / len(curve["val_score"]),
                     "score_minus_full_best": curve["val_score"][i] - curve["val_score"][best_i], "relative_to_full_best": curve["val_score"][i] / curve["val_score"][best_i] - 1})
    return rows


# ---------------------------------------------------------------------------------------------
# D4: cost model
# ---------------------------------------------------------------------------------------------
def gpu_hours(epochs: int, epoch_wall_seconds: float, validation_seconds: float = 0.0, n_val_passes_extra: int = 0) -> float:
    return (epochs * epoch_wall_seconds + n_val_passes_extra * validation_seconds) / 3600.0
