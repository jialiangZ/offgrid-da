"""Pure, testable pieces of Phase 1A.1 (``phase1a_1_nc_audit``, plan docs/PHASE1A_1_NC_AUDIT_PLAN.md @ ce9b9ac).

F1  paired safety: strict 2021 UTC six-hourly time axis, cross-model alignment on full timestamps (never date sets, intersections or a
    reused mapping), value checks, decision recomputation with the mother experiment's own bootstrap, candidate-vs-legacy verdict,
    batch-1 latency for the stage-1 tie-break (batch-8 smoke timings labelled separately).
F2  metric semantics: group contribution sqrt(sum(w·MSE)) vs within-group normalised RMSE sqrt(sum(w·MSE)/sum(w)) vs share of score²;
    the version-1 fields keep their values.
F5  masked scoring with per-channel denominators (valid level p_hPa×100 ≤ ps_Pa; surface channels untouched), NA on zero denominators,
    circular-block bootstrap with per-channel denominators resampled in sync.
F6  stratified near-surface wind statistics (U10 / V10 physical RMSE, vector wind RMSE, MSE-difference decomposition).

``w`` is always the frozen da_09 channel loss weights; ``MSE`` is in the normalised (legacy_state) space; physical RMSE uses the actual
AIFS state scale ``input_std`` of normalization.json.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_ID = "phase1a_1_nc_audit"
RUN_ID = "20261220"
OUT = ROOT / "outputs/phase1a_1_nc_audit" / RUN_ID
PHASES = (0, 6, 12, 18)
VAL_YEAR = 2021
VAL_CYCLES = 1460
SEEDS = (42, 43)
WIND_CHANNELS = {"10m_u_component_of_wind": "U10", "10m_v_component_of_wind": "V10"}
CMP_TOL_R = 1e-8          # r and intervals are compared unrounded in percentage points


class PairedDataError(ValueError):
    """Raised when per-cycle records cannot be paired safely; ``failures`` lists every problem found."""


# ---------------------------------------------------------------------------------------------
# F1: time axis
# ---------------------------------------------------------------------------------------------
def expected_axis(year: int = VAL_YEAR) -> list[pd.Timestamp]:
    """Every six-hourly UTC valid time of the year (naive UTC), 1 January 00Z → 31 December 18Z."""
    return [pd.Timestamp(t) for t in pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 18:00", freq="6h")]


def _naive_utc(t) -> pd.Timestamp:
    v = pd.Timestamp(t)
    if v.tzinfo is not None:
        v = v.tz_convert("UTC").tz_localize(None)
    return v


def validate_time_axis(times, hours=None, year: int = VAL_YEAR) -> dict:
    """Strict check of a per-model time axis against the frozen 2021 six-hourly UTC axis (``expected_axis``): sorted / unique /
    exactly the expected 1,460 cycles / four phases per day / optional ``hour`` field consistent with the timestamp.  The input is
    sorted (an unsorted list is restorable) but never repaired: missing, duplicated, shifted or off-phase entries are failures."""
    exp = expected_axis(year)
    ts = [_naive_utc(t) for t in times]
    rec = {"n": len(ts), "was_sorted": ts == sorted(ts), "tz_aware_inputs": int(sum(pd.Timestamp(t).tzinfo is not None for t in times)), "failures": []}
    f = rec["failures"]
    if len(set(ts)) != len(ts):
        dup = sorted({t for t in ts if ts.count(t) > 1})
        f.append(f"{len(dup)} duplicate valid times, e.g. {[str(d) for d in dup[:3]]}")
    order = np.argsort([t.value for t in ts], kind="stable")
    ts_sorted = [ts[i] for i in order]
    rec["sorted_times"] = [t.isoformat() for t in ts_sorted]
    if ts_sorted != exp:
        missing = sorted(set(exp) - set(ts_sorted)); extra = sorted(set(ts_sorted) - set(exp))
        f.append(f"time axis differs from the expected {year} six-hourly UTC axis: {len(ts)} vs {len(exp)}; missing {len(missing)} e.g. {[str(m) for m in missing[:3]]}; "
                 f"unexpected {len(extra)} e.g. {[str(e) for e in extra[:3]]}")
    by_day = defaultdict(list)
    for t in ts_sorted:
        by_day[t.date()].append(t.hour)
    bad_days = {str(d): sorted(h) for d, h in by_day.items() if sorted(h) != list(PHASES)}
    rec["n_days"] = len(by_day); rec["days_with_exactly_four_phases"] = len(by_day) - len(bad_days)
    if bad_days:
        f.append(f"{len(bad_days)} days without exactly the four phases 00/06/12/18Z, e.g. {dict(list(bad_days.items())[:3])}")
    if hours is not None:
        hs = [int(hours[i]) for i in order]
        mismatch = [(t.isoformat(), h) for t, h in zip(ts_sorted, hs) if h != t.hour]
        rec["hour_field_consistent"] = not mismatch
        if mismatch:
            f.append(f"hour field inconsistent with valid_time in {len(mismatch)} cycles, e.g. {mismatch[:3]}")
    else:
        rec["hour_field_consistent"] = None
    rec["ok"] = not f
    return rec


def align_records(records_by_model: dict, n_channels: int = 82, year: int = VAL_YEAR, background: str | None = "background") -> dict:
    """Sort + validate + align per-cycle records ``{model: [{valid_time, hour, den, sse[82], baseline_sse[82]}, …]}`` on the frozen axis.

    Per model: strict axis (``validate_time_axis``), 82 finite non-negative SSE entries and finite non-negative baseline SSE, finite
    positive denominator.  Across models: identical full timestamp lists (no date-set comparison, no intersection), identical
    denominators per cycle, identical common background SSE per cycle; when a ``background`` model is present its ``sse`` must equal
    the other models' ``baseline_sse``.  Raises ``PairedDataError`` listing every failure; otherwise returns the aligned arrays and the
    day mapping built from the validated axis (not from any single model)."""
    failures, aligned, axes = [], {}, {}
    exp = expected_axis(year)
    pos = {t.isoformat(): i for i, t in enumerate(exp)}
    for m, recs in records_by_model.items():
        if len(recs) != len(exp):
            failures.append(f"{m}: {len(recs)} records, expected {len(exp)}")
        recs_sorted = sorted(recs, key=lambda r: _naive_utc(r["valid_time"]).value)
        ax = validate_time_axis([r["valid_time"] for r in recs_sorted], [r.get("hour") for r in recs_sorted], year=year)
        axes[m] = ax
        failures += [f"{m}: {x}" for x in ax["failures"]]
        try:
            sse = np.asarray([r["sse"] for r in recs_sorted], np.float64).reshape(len(recs_sorted), n_channels)
            base = np.asarray([r["baseline_sse"] for r in recs_sorted], np.float64).reshape(len(recs_sorted), n_channels)
            den = np.asarray([r["den"] for r in recs_sorted], np.float64)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{m}: malformed arrays ({e})"); continue
        if not np.isfinite(sse).all() or (sse < 0).any():
            failures.append(f"{m}: non-finite or negative sse ({int((~np.isfinite(sse)).sum())} non-finite, {int((sse < 0).sum())} negative)")
        if not np.isfinite(base).all() or (base < 0).any():
            failures.append(f"{m}: non-finite or negative baseline_sse")
        if not (np.isfinite(den).all() and (den > 0).all()):
            failures.append(f"{m}: non-finite or non-positive denominator")
        if ax["ok"]:
            idx = np.asarray([pos[r["valid_time"]] for r in recs_sorted])
            sse_full = np.full((len(exp), n_channels), np.nan); base_full = np.full((len(exp), n_channels), np.nan); den_full = np.full(len(exp), np.nan)
            sse_full[idx] = sse; base_full[idx] = base; den_full[idx] = den
            aligned[m] = {"sse": sse_full, "baseline": base_full, "den": den_full}
    if failures:
        raise PairedDataError("; ".join(failures))
    models = list(records_by_model)
    ref = models[0]
    for m in models[1:]:
        if axes[m]["sorted_times"] != axes[ref]["sorted_times"]:
            failures.append(f"{m}: valid-time list differs from {ref}")
        if not np.array_equal(aligned[m]["den"], aligned[ref]["den"]):
            failures.append(f"{m}: denominators differ from {ref}")
        if not np.array_equal(aligned[m]["baseline"], aligned[ref]["baseline"]):
            failures.append(f"{m}: common background SSE differs from {ref}")
    if background in aligned:
        for m in models:
            if m != background and not np.array_equal(aligned[m]["baseline"], aligned[background]["sse"]):
                failures.append(f"{m}: baseline_sse differs from the background model's sse")
    if failures:
        raise PairedDataError("; ".join(failures))
    times = [t.isoformat() for t in exp]
    days, day_of_cycle, den_by_day = day_axis(exp, aligned[ref]["den"])
    return {"times": times, "hours": [t.hour for t in exp], "den": aligned[ref]["den"], "sse": {m: aligned[m]["sse"] for m in models}, "baseline": aligned[ref]["baseline"],
            "days": days, "day_of_cycle": day_of_cycle, "den_by_day": den_by_day, "axes": axes, "checks": {"n_cycles": len(exp), "n_days": len(days), "all_models_same_axis": True,
            "denominators_identical": True, "common_background_sse_identical": True, "background_model_consistent": background in aligned}}


def day_axis(times, den_per_cycle=None):
    """Day mapping of a validated axis: UTC date of each valid time → day index (chronological), cos-lat denominator per day."""
    ts = [pd.Timestamp(t) for t in times]
    days = sorted({t.date() for t in ts})
    dmap = {d: i for i, d in enumerate(days)}
    day_of_cycle = np.asarray([dmap[t.date()] for t in ts])
    den_by_day = np.zeros(len(days))
    if den_per_cycle is not None:
        np.add.at(den_by_day, day_of_cycle, np.asarray(den_per_cycle, np.float64))
    return days, day_of_cycle, den_by_day


def recompute_decision_from_models(sse_by_model: dict, den: np.ndarray, day_of_cycle: np.ndarray, weights, seeds=SEEDS, blocks=(3, 7, 14), main_block: int = 7,
                                   n_boot: int | None = None) -> dict:
    """``sse_by_model[(arm, seed)]``: [n_cycles, 82] aligned per-cycle SSE; ``den``: [n_cycles].  Per seed: pooled cos-lat SSE /
    denominator → sqrt; two-seed mean; r = 100 (S − A) / S in percent; circular block bootstrap (3 / 7 / 14 days, mother-experiment
    seed and index generator, shared resamples across arms and seeds) via ``phase1a_nc_lib.bootstrap_relative`` verbatim.  Returns the
    bootstrap records per block length plus the per-seed scores, the two-seed means and the point r — all unrounded."""
    import phase1a_nc_lib as lib
    arms = sorted({a for a, _ in sse_by_model})
    if len(arms) != 2:
        raise ValueError(f"exactly two finalists expected, got {arms}")
    n_boot = lib.BOOT_N if n_boot is None else n_boot
    days, day_of_cycle, den_by_day = day_axis_of(day_of_cycle, den)
    w = np.asarray(weights, np.float64)
    boot = {str(Lb): lib.bootstrap_relative({a: {s: sse_by_model[(a, s)] for s in seeds} for a in arms}, den_by_day, day_of_cycle, w, tuple(seeds), Lb, n_boot=n_boot) for Lb in blocks}
    score = {f"{a}_s{s}": lib.scores_from_sse(sse_by_model[(a, s)].sum(0), float(np.sum(den)), w) for a in arms for s in seeds}
    mean = {a: float(np.mean([score[f"{a}_s{s}"] for s in seeds])) for a in arms}
    return {"L": boot[str(main_block)]["L"], "H": boot[str(main_block)]["H"], "scores": score, "mean_score": mean, "bootstrap": boot, "n_boot": n_boot,
            "n_cycles": int(len(den)), "n_days": int(days)}


def day_axis_of(day_of_cycle: np.ndarray, den_per_cycle: np.ndarray | None = None):
    """Day index → number of days, chronological day_of_cycle (already 0..n_days−1) and cos-lat denominator per day."""
    n_days = int(np.max(day_of_cycle)) + 1
    den_by_day = np.zeros(n_days)
    if den_per_cycle is not None:
        np.add.at(den_by_day, np.asarray(day_of_cycle), np.asarray(den_per_cycle, np.float64))
    return n_days, np.asarray(day_of_cycle), den_by_day


def compare_with_original(recomputed: dict, decision: dict, tol: float = CMP_TOL_R) -> dict:
    """Field-by-field comparison of the recomputation with the frozen ``decision.json`` (unrounded; r and intervals in percentage
    points; scores absolute)."""
    out = {"fields": {}, "within_tolerance": True, "tolerance_r_and_ci": tol, "tolerance_scores": 1e-12}
    b7 = recomputed["bootstrap"]["7"]; ob = decision["bootstrap"]["7"]
    pairs = [("L", recomputed["L"], decision["L"], None, "exact"), ("H", recomputed["H"], decision["H"], None, "exact"),
             ("r_percent", b7["r_point"], decision["r_percent"], tol, "r_ci"), ("ci95_7day_low", b7["ci95"][0], decision["ci95_7day"][0], tol, "r_ci"), ("ci95_7day_high", b7["ci95"][1], decision["ci95_7day"][1], tol, "r_ci"),
             ("fraction_r_le_0", b7["fraction_r_le_0"], ob["fraction_r_le_0"], tol, "r_ci"), ("same_direction_both_seeds", all(v > 0 for v in b7["r_per_seed"].values()), decision["same_direction_both_seeds"], None, "exact")]
    for Lb in ("3", "7", "14"):
        b, o = recomputed["bootstrap"][Lb], decision["bootstrap"][Lb]
        pairs += [(f"ci95_{Lb}day_low", b["ci95"][0], o["ci95"][0], tol, "r_ci"), (f"ci95_{Lb}day_high", b["ci95"][1], o["ci95"][1], tol, "r_ci"),
                  (f"ci95_{Lb}day_mean_of_per_seed_low", b["ci95_mean_of_per_seed_r"][0], o["ci95_mean_of_per_seed_r"][0], tol, "r_ci"), (f"ci95_{Lb}day_mean_of_per_seed_high", b["ci95_mean_of_per_seed_r"][1], o["ci95_mean_of_per_seed_r"][1], tol, "r_ci"),
                  (f"r_per_seed_42_{Lb}day", b["r_per_seed"]["42"], o["r_per_seed"]["42"], tol, "r_ci"), (f"r_per_seed_43_{Lb}day", b["r_per_seed"]["43"], o["r_per_seed"]["43"], tol, "r_ci")]
        for s in ("42", "43"):
            pairs += [(f"ci95_{Lb}day_per_seed{s}_low", b["ci95_per_seed"][s][0], o["ci95_per_seed"][s][0], tol, "r_ci"), (f"ci95_{Lb}day_per_seed{s}_high", b["ci95_per_seed"][s][1], o["ci95_per_seed"][s][1], tol, "r_ci")]
    for a in decision["finalists"]:
        pairs.append((f"mean_score_{a}", recomputed["mean_score"][a], decision["bootstrap"]["7"]["mean_score"][a], 1e-12, "score"))
        for s in ("42", "43"):
            pairs.append((f"score_{a}_s{s}", recomputed["scores"][f"{a}_s{s}"], decision["finalist_scores"][a][s], 1e-12, "score"))
    for name, new, old, t, kind in pairs:
        if t is None:
            ok = new == old; diff = None
        else:
            diff = abs(float(new) - float(old)); ok = diff <= t
        out["fields"][name] = {"recomputed": new, "original": old, "abs_diff": diff, "ok": bool(ok), "kind": kind}
        out["within_tolerance"] &= bool(ok)
    out["max_abs_diff_r_and_ci"] = max([v["abs_diff"] for v in out["fields"].values() if v["kind"] == "r_ci"], default=None)
    out["max_abs_diff_scores"] = max([v["abs_diff"] for v in out["fields"].values() if v["kind"] == "score"], default=None)
    out["n_fields"] = len(pairs); out["n_failed"] = sum(not v["ok"] for v in out["fields"].values())
    return out


# ---------------------------------------------------------------------------------------------
# F1: 'all candidates behind the legacy reference' and the stage-1 latency tie-break
# ---------------------------------------------------------------------------------------------
def candidates_vs_legacy(candidate_scores: dict, legacy_scores: dict, required_seeds=SEEDS) -> dict:
    """'所有候选均落后历史' := every complete candidate's two-seed mean is strictly greater than the legacy two-seed mean
    (equivalently min(means) > legacy_mean).  A candidate lacking a seed, or a legacy lacking a seed, makes the verdict 'unknown' —
    an incomplete mean is never substituted."""
    complete = {a: v for a, v in candidate_scores.items() if all(int(s) in {int(k) for k in v} for s in required_seeds)}
    incomplete = {a: sorted(int(k) for k in v) for a, v in candidate_scores.items() if a not in complete}
    legacy_complete = all(int(s) in {int(k) for k in legacy_scores} for s in required_seeds)
    legacy_mean = float(np.mean([float(legacy_scores[s]) for s in required_seeds])) if legacy_complete else None
    means = {a: float(np.mean([float(v[s]) for s in required_seeds])) for a, v in complete.items()}
    if not complete or not legacy_complete:
        verdict: bool | str = "unknown"
    else:
        verdict = bool(all(m > legacy_mean for m in means.values()))
    return {"verdict_all_complete_candidates_behind_legacy": verdict, "complete_candidates": sorted(complete), "incomplete_candidates": incomplete, "legacy_complete": bool(legacy_complete),
            "candidate_means": means, "min_candidate_mean": min(means.values()) if means else None, "legacy_mean": legacy_mean, "required_seeds": list(required_seeds),
            "definition": "all complete candidates' two-seed mean strictly > legacy two-seed mean (== min(means) > legacy_mean); 'unknown' when any required seed is missing"}


def screen_rows_with_latency(rows: list[dict], latency_batch1: dict, latency_batch8: dict) -> list[dict]:
    """Stage-1 ranking rows: the tie-break latency must be the real batch-1 p50 (``latency.json``); the smoke batch-8 timing is carried
    separately under ``latency_p50_ms_batch8_smoke`` and never enters the sort key."""
    out = []
    for r in rows:
        r = dict(r)
        r["latency_p50_ms_batch8_smoke"] = latency_batch8.get(r["arm"])
        r["latency_p50_ms"] = latency_batch1.get(r["arm"], float("inf"))
        r["latency_source"] = "batch-1 p50 (latency.json)" if r["arm"] in latency_batch1 else "missing"
        out.append(r)
    return out


# ---------------------------------------------------------------------------------------------
# F2: metric semantics
# ---------------------------------------------------------------------------------------------
GROUP_METRICS_VERSION = 2
GROUP_SEMANTICS = {
    "group_contribution_sqrt": "sqrt(sum_ch w_ch·MSE_ch) — square root of the group's contribution to score² (sum over the 10 groups of the squares reproduces score²); version-1 name group_rmse_normalized",
    "group_rmse_normalized": "(version 1, unchanged value) == group_contribution_sqrt",
    "group_normalized_rmse": "sqrt(sum_ch w_ch·MSE_ch / sum_ch w_ch) — within-group frozen-weight-normalised RMSE; relative changes between two models equal those of group_contribution_sqrt",
    "share_of_score2": "sum_ch w_ch·MSE_ch / score² — fraction of score² carried by the group (sums to 1)",
    "weights": "w = frozen da_09 channel loss weights; MSE in the normalised (legacy_state) space",
}


def group_metrics(sse, den: float | None, weights, groups=None, names=None, mse=None) -> dict:
    """Version-2 group table: contribution sqrt, within-group normalised RMSE, share of score², sum of weights, channel count; plus the
    consistency checks (contributions' squares sum to score², shares sum to 1).  Either (``sse``, scalar ``den``) or a per-channel
    ``mse`` array (e.g. the masked per-channel MSE of ``masked_score``, where each channel has its own denominator)."""
    from error_balanced import GROUPS
    from offgrid_da.data.full_state_data import CHANNELS
    groups = GROUPS if groups is None else groups; names = CHANNELS if names is None else names
    if mse is None:
        mse = np.asarray(sse, np.float64) / float(den)
    mse = np.asarray(mse, np.float64); w = np.asarray(weights, np.float64)
    total = float((mse * w).sum())
    out = {"version": GROUP_METRICS_VERSION, "score": math.sqrt(total), "semantics": GROUP_SEMANTICS, "groups": {}}
    for name, ix in groups:
        g = float((mse[ix] * w[ix]).sum()); sw = float(w[ix].sum())
        out["groups"][names[ix[0]].split("@")[0]] = {"n_channels": int(len(ix)), "sum_w": sw, "group_contribution_sqrt": math.sqrt(g), "group_normalized_rmse": math.sqrt(g / sw),
                                                      "share_of_score2": g / total, "group_weighted_mse": g}
    out["checks"] = {"sum_of_contribution_squares_equals_score2": abs(sum(v["group_contribution_sqrt"] ** 2 for v in out["groups"].values()) - total) <= 1e-12 * total,
                     "shares_sum_to_1": abs(sum(v["share_of_score2"] for v in out["groups"].values()) - 1.0) <= 1e-12}
    return out


def group_diagnostics_v1(sse, den: float, weights) -> dict:
    """Version-1 fields (unchanged values) of ``phase1a_nc_lib.group_diagnostics`` with an explicit semantics note; the version-2
    fields are added alongside, never replacing the old keys."""
    import phase1a_nc_lib as lib
    v1 = lib.group_diagnostics(np.asarray(sse), den, weights)
    v2 = group_metrics(sse, den, weights)
    return {"version": 1, "semantics": GROUP_SEMANTICS | {"note": "version-1 keys keep their values; group_rmse_normalized is the contribution sqrt (a weighted SUM), not a weighted mean"},
            "groups": {g: {**v1[g], **{k: v2["groups"][g][k] for k in ("group_contribution_sqrt", "group_normalized_rmse", "sum_w", "n_channels")}} for g in v1}, "checks_v2": v2["checks"]}


# ---------------------------------------------------------------------------------------------
# F5: masked scoring with per-channel denominators
# ---------------------------------------------------------------------------------------------
PS_PA_MIN, PS_PA_MAX = 40000.0, 110000.0


def check_ps_pa(ps) -> np.ndarray:
    """Surface pressure in Pa, finite, physically plausible (rejects hPa / lnsp inputs and invalid values)."""
    ps = np.asarray(ps, np.float64)
    if not np.isfinite(ps).all():
        raise ValueError("non-finite surface pressure")
    if ps.min() < PS_PA_MIN or ps.max() > PS_PA_MAX:
        raise ValueError(f"surface pressure outside [{PS_PA_MIN:.0f}, {PS_PA_MAX:.0f}] Pa (min {ps.min():.1f}, max {ps.max():.1f}) — Pa expected, hPa / lnsp / invalid values rejected")
    return ps


def level_valid_mask(ps_pa, pressure_hpa) -> np.ndarray:
    """[13, …] boolean: level p is above ground where p_hPa×100 ≤ ps_Pa (equality counts as valid)."""
    ps = check_ps_pa(ps_pa)
    p = np.asarray(pressure_hpa, np.float64) * 100.0
    return p[(slice(None),) + (None,) * ps.ndim] <= ps[None]


def channel_valid_mask(ps_pa, pressure_hpa, n_surface: int = 4, n_levels: int = 13, n_level_vars: int = 6) -> np.ndarray:
    """Expand the [13, H, W] level mask to the flat [82, H, W] channel order (surface 4 + level var × 13); surface channels stay valid."""
    lv = level_valid_mask(ps_pa, pressure_hpa)
    H, W = lv.shape[-2:]
    out = np.ones((n_surface + n_level_vars * n_levels, H, W), bool)
    for v in range(n_level_vars):
        out[n_surface + v * n_levels: n_surface + (v + 1) * n_levels] = lv
    return out


def masked_accumulate(err2_lat: np.ndarray, channel_mask: np.ndarray, lat) -> tuple[np.ndarray, np.ndarray]:
    """Per channel: sum(cosφ·mask·error²) and sum(cosφ·mask) over the grid.  ``err2_lat`` already includes cosφ; ``lat`` [H, W] (or
    broadcastable) is the cos-lat weight itself so the denominator is masked **and** area-weighted — never a raw cell count."""
    m = np.asarray(channel_mask, np.float64)
    sse = (np.asarray(err2_lat, np.float64) * m).sum((-2, -1))
    den = (np.asarray(lat, np.float64) * m).sum((-2, -1))
    return sse, den


def masked_score(sse_masked, den_masked, weights) -> dict:
    """Pooled per-channel MSE = Σ_cycles sse_masked / Σ_cycles den_masked (each channel with its own denominator), then the frozen-weight
    aggregate sqrt(Σ w·MSE).  A channel with zero denominator → NA and the total score is withheld (never a partial sum)."""
    sse = np.sum(np.asarray(sse_masked, np.float64), axis=0); den = np.sum(np.asarray(den_masked, np.float64), axis=0)
    w = np.asarray(weights, np.float64)
    if (sse < 0).any() or not np.isfinite(sse).all() or not np.isfinite(den).all() or (den < 0).any():
        raise ValueError("invalid masked accumulators")
    na = np.where(den <= 0)[0]
    mse = np.full(len(sse), np.nan)
    ok = den > 0
    mse[ok] = sse[ok] / den[ok]
    if len(na):
        return {"score": None, "na_channels": na.tolist(), "mse": mse, "den": den, "complete": False, "reason": f"{len(na)} channel(s) with zero masked denominator"}
    return {"score": float(np.sqrt((mse * w).sum())), "na_channels": [], "mse": mse, "den": den, "complete": True}


def bootstrap_relative_channel_den(sse_by_model: dict, den_by_cycle: np.ndarray, day_of_cycle: np.ndarray, weights, seeds=SEEDS, L: int = 7, n_boot: int | None = None, fixed_L: str | None = None,
                                   relative_to: str = "H") -> dict:
    """``phase1a_nc_lib.bootstrap_relative`` generalised to per-channel denominators ``den_by_cycle`` [n_cycles, 82] (the masked
    denominator varies by cycle and channel): per resample, each channel's MSE = Σ resampled sse / Σ resampled den, then the frozen-weight
    aggregate; both arms and both seeds share the resampled day indices.  With a channel-uniform denominator it reproduces the original
    function bitwise."""
    import phase1a_nc_lib as lib
    n_boot = lib.BOOT_N if n_boot is None else n_boot
    den_by_cycle = np.asarray(den_by_cycle, np.float64)
    if den_by_cycle.ndim == 1:
        den_by_cycle = np.repeat(den_by_cycle[:, None], np.shape(sse_by_model[next(iter(sse_by_model))][seeds[0]])[1], axis=1)
    models_ = list(sse_by_model)
    if len(models_) != 2:
        raise ValueError("bootstrap compares exactly two models")
    n_days = int(day_of_cycle.max()) + 1
    C = den_by_cycle.shape[1]
    day_sse = {m: {s: np.zeros((n_days, C)) for s in seeds} for m in models_}; day_den = np.zeros((n_days, C))
    for m in models_:
        for s in seeds:
            np.add.at(day_sse[m][s], day_of_cycle, np.asarray(sse_by_model[m][s], np.float64))
    np.add.at(day_den, day_of_cycle, den_by_cycle)
    w = np.asarray(weights, np.float64)

    def score(sse_sum, den_sum):
        return np.sqrt(((sse_sum / den_sum) * w).sum(-1))

    point = {m: {str(s): float(score(sse_by_model[m][s].sum(0), den_by_cycle.sum(0))) for s in seeds} for m in models_}
    mean = {m: float(np.mean(list(point[m].values()))) for m in models_}
    Lm = fixed_L if fixed_L is not None else min(models_, key=lambda m: mean[m]); Hm = [m for m in models_ if m != Lm][0]      # L = reference (lower score) unless fixed
    idx = lib.circular_block_indices(n_days, L, n_boot)
    den_idx = day_den[idx].sum(1)                                       # [n_boot, C]
    boot = {m: {s: score(day_sse[m][s][idx].sum(1), den_idx) for s in seeds} for m in models_}
    D = Hm if relative_to == "H" else Lm                                                  # denominator of r: H (protocol: r = 100 (S − A) / S) or the fixed reference L
    per_seed = {str(s): 100 * (boot[Hm][s] - boot[Lm][s]) / boot[D][s] for s in seeds}
    boot_mean = {m: np.mean([boot[m][s] for s in seeds], axis=0) for m in models_}
    r = 100 * (boot_mean[Hm] - boot_mean[Lm]) / boot_mean[D]
    r_mean_of_per_seed = np.mean([per_seed[str(s)] for s in seeds], axis=0)
    r_point = 100 * (mean[Hm] - mean[Lm]) / mean[D]
    r_seeds = {str(s): 100 * (point[Hm][str(s)] - point[Lm][str(s)]) / point[D][str(s)] for s in seeds}
    return {"L": Lm, "H": Hm, "block_days": L, "n_boot": int(len(r)), "r_point": r_point, "r_per_seed": r_seeds, "mean_score": mean, "score": point,
            "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], "fraction_r_le_0": float((r <= 0).mean()), "fraction_r_ge_0": float((r >= 0).mean()),
            "ci95_mean_of_per_seed_r": [float(np.percentile(r_mean_of_per_seed, 2.5)), float(np.percentile(r_mean_of_per_seed, 97.5))],
            "ci95_per_seed": {str(s): [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for s, v in per_seed.items()},
            "definition": "per resample: per-channel MSE = Σ resampled masked SSE / Σ resampled masked denominators (same day indices for every arm, seed and channel), frozen-weight aggregate, seeds averaged, r = 100 (H − L) / H"}


# ---------------------------------------------------------------------------------------------
# F6: near-surface wind statistics
# ---------------------------------------------------------------------------------------------
def wind_rmse(sse_uv: np.ndarray, den: float, input_std_uv) -> dict:
    """Physical RMSE of U10 / V10 (normalised RMSE × AIFS state scale) and the vector wind RMSE sqrt(RMSE_u² + RMSE_v²) — not a wind-speed RMSE."""
    s = np.asarray(input_std_uv, np.float64)
    rm = np.sqrt(np.asarray(sse_uv, np.float64) / float(den)) * s
    return {"rmse_u_ms": float(rm[0]), "rmse_v_ms": float(rm[1]), "vector_rmse_ms": float(math.sqrt(rm[0] ** 2 + rm[1] ** 2)), "mse_u": float(rm[0] ** 2), "mse_v": float(rm[1] ** 2)}


def wind_degradation(a: dict, s: dict) -> dict:
    """A relative to S per component: absolute difference (m/s) and 100 × (A − S) / S (positive = A worse)."""
    out = {}
    for c in ("u", "v", "vector"):
        key = "vector_rmse_ms" if c == "vector" else f"rmse_{c}_ms"
        ra, rs = a[key], s[key]
        out[c] = {"abs_diff_ms": ra - rs, "relative_degradation_percent": 100 * (ra - rs) / rs, "A_worse": bool(ra > rs)}
    return out


def decompose_mse_diff(parts: dict, shares: dict) -> dict:
    """MSE difference A − S of a global quantity decomposed over additive parts: Δ_global = Σ share_part × Δ_part (verified)."""
    total = float(sum(shares.values()))
    rec = {"shares_sum": total, "parts": {}, "reconstructed": 0.0}
    for k, d in parts.items():
        rec["parts"][k] = {"delta": d, "share": shares[k], "contribution": shares[k] * d}
        rec["reconstructed"] += shares[k] * d
    return rec


# ---------------------------------------------------------------------------------------------
# R1 (phase1a_2_nc_fix_overfit): fixed-direction comparisons by model NAME
# ---------------------------------------------------------------------------------------------
GAIN_NUMERATOR, GAIN_REFERENCE, GAIN_UNIT = "S − A", "S", "percent"
WIND_NUMERATOR, WIND_REFERENCE = "A − S", "S"


def named_relative_point(sse_by_model: dict, den, weights, seeds=SEEDS, high: str = "S", low: str = "A", reference: str = "S") -> dict:
    """Point estimate of r = 100 × (high − low) / reference on the per-seed pooled scores and on the two-seed mean, with the direction fixed by
    model name (never by sorting).  For the analysis-field gain: high = S, low = A, reference = S → r > 0 means A is better.  ``den`` is the
    scalar per-cycle denominator [n] or the per-channel denominator [n, 82]."""
    w = np.asarray(weights, np.float64); den = np.asarray(den, np.float64)
    den_sum = den.sum(0)
    def score(sse):
        return float(np.sqrt(((np.asarray(sse, np.float64).sum(0) / den_sum) * w).sum()))
    if high not in sse_by_model or low not in sse_by_model:
        raise ValueError(f"both named models required: {high}, {low}")
    per_seed = {str(s): {"high": score(sse_by_model[high][s]), "low": score(sse_by_model[low][s])} for s in seeds}
    r_seed = {str(s): 100 * (v["high"] - v["low"]) / v[("high" if reference == high else "low")] for s, v in per_seed.items()}
    mh = float(np.mean([v["high"] for v in per_seed.values()])); ml = float(np.mean([v["low"] for v in per_seed.values()]))
    r = 100 * (mh - ml) / (mh if reference == high else ml)
    return {"high": high, "low": low, "numerator": f"{high} − {low}", "reference": reference, "unit": GAIN_UNIT, "r_percent": r, "r_per_seed": r_seed, "mean_score": {high: mh, low: ml},
            "score_per_seed": {m: {str(s): score(sse_by_model[m][s]) for s in seeds} for m in (high, low)},
            "direction": f"positive = {low} better (lower score) than {high}; negative = {high} better" if reference == high else f"positive = {low} lower than {high} relative to {low}"}


def bootstrap_named_relative(sse_by_model: dict, den_by_cycle: np.ndarray, day_of_cycle: np.ndarray, weights, seeds=SEEDS, L: int = 7, n_boot: int | None = None,
                             high: str = "S", low: str = "A", reference: str = "S") -> dict:
    """``bootstrap_relative_channel_den`` with the direction fixed by name: every resample computes r = 100 × (high − low) / reference per seed and on the
    seed-averaged scores, regardless of which model happens to be lower.  ``sse_by_model`` must contain exactly the two named models.
    Metadata (numerator / reference / unit / direction) is stored with the result."""
    if set(sse_by_model) != {high, low}:
        raise ValueError(f"exactly the two named models expected ({high}, {low}), got {sorted(sse_by_model)}")
    if reference not in (high, low):
        raise ValueError("reference must be one of the two named models")
    b = bootstrap_relative_channel_den(sse_by_model, den_by_cycle, day_of_cycle, weights, seeds, L, n_boot, fixed_L=low, relative_to="H" if reference == high else "L")
    b.update(numerator=f"{high} − {low}", reference=reference, unit=GAIN_UNIT, fixed_by="model name (not by sorting)",
             direction=f"positive = {low} better than {high}" if reference == high else f"positive = {low} above {high} relative to {low}")
    pt = named_relative_point(sse_by_model, den_by_cycle, weights, seeds, high, low, reference)
    if abs(pt["r_percent"] - b["r_point"]) > 1e-10 or any(abs(pt["r_per_seed"][s] - b["r_per_seed"][s]) > 1e-10 for s in pt["r_per_seed"]):
        raise ValueError("named point estimate disagrees with the fixed-direction bootstrap point estimate")
    b["point_named"] = pt
    return b


def shadow_decision(scores: dict, boot: dict, task_status: dict, *, expected_seeds=SEEDS, expected_n_boot: int | None = 5000, expected_n_cycles: int | None = VAL_CYCLES,
                    candidate: str = "A", control: str = "S", tol: float = CMP_TOL_R) -> dict:
    """F7 (phase1a_2): independent re-decision from the NAMED per-seed scores.  ``scores``: {model: {seed: score}}; ``boot``: the fixed-direction 7-day
    bootstrap (``bootstrap_named_relative``).  Every check must hold for the candidate to be registered; any contradiction, missing /
    non-finite value, tie, reversed seed or interval touching zero makes ``register`` False with the reasons listed.  Nothing here edits an
    existing registry.  Works whatever the dict order is (names are looked up, never iterated positionally)."""
    reasons: list[str] = []
    cand = {int(s): v for s, v in (scores.get(candidate) or {}).items()}; ctrl = {int(s): v for s, v in (scores.get(control) or {}).items()}
    out = {"candidate": candidate, "control": control, "numerator": boot.get("numerator"), "reference": boot.get("reference"), "unit": boot.get("unit"), "checks": {}}
    ok = True
    def chk(name, cond, detail=None):
        nonlocal ok
        out["checks"][name] = {"ok": bool(cond), "detail": detail}
        if not cond:
            ok = False; reasons.append(name if detail is None else f"{name}: {detail}")
    chk("both_models_present", candidate in scores and control in scores)
    chk("all_seeds_present_finite", all(s in cand and s in ctrl for s in expected_seeds) and all(np.isfinite(list(cand.values())) + np.isfinite(list(ctrl.values()))) if cand and ctrl else False,
        {"candidate_seeds": sorted(cand), "control_seeds": sorted(ctrl)})
    try:
        per_seed_better = {str(s): bool(cand[s] < ctrl[s]) for s in expected_seeds}
        ties = [str(s) for s in expected_seeds if cand[s] == ctrl[s]]
        chk("per_seed_candidate_strictly_better", all(per_seed_better.values()), {"per_seed_better": per_seed_better, "ties": ties})
        r_seed_expected = {str(s): 100 * (ctrl[s] - cand[s]) / ctrl[s] for s in expected_seeds}
        bp = boot.get("r_per_seed", {})
        chk("bootstrap_per_seed_r_consistent_with_scores", all(s in bp and abs(bp[s] - r_seed_expected[s]) <= tol for s in r_seed_expected), {"expected": r_seed_expected, "bootstrap": bp})
        mh = float(np.mean([cand[s] for s in expected_seeds])); ml = float(np.mean([ctrl[s] for s in expected_seeds]))
        r_expected = 100 * (ml - mh) / ml
        chk("bootstrap_r_consistent_with_scores", np.isfinite(boot.get("r_point", np.nan)) and abs(boot["r_point"] - r_expected) <= tol, {"expected": r_expected, "bootstrap": boot.get("r_point")})
        ci = boot.get("ci95", [np.nan, np.nan])
        chk("interval_finite_ordered", len(ci) == 2 and np.isfinite(ci).all() and ci[0] <= ci[1], {"ci95": ci})
        chk("interval_lower_above_zero", bool(ci[0] > 0), {"ci95": ci})
        chk("both_seeds_favour_candidate", all(v > 0 for v in r_seed_expected.values()))
        out["s_wins_both_seeds"] = bool(all(cand[s] > ctrl[s] for s in expected_seeds))
        out["r_percent"] = r_expected; out["r_per_seed"] = r_seed_expected; out["ci95"] = ci
    except (KeyError, TypeError, ZeroDivisionError) as e:  # noqa: BLE001
        chk("named_scores_usable", False, repr(e))
    chk("n_boot_expected", boot.get("n_boot") == expected_n_boot, {"n_boot": boot.get("n_boot")})
    chk("n_cycles_expected", boot.get("n_cycles", expected_n_cycles) == expected_n_cycles and boot.get("n_days", 365) == 365, {"n_cycles": boot.get("n_cycles"), "n_days": boot.get("n_days")})
    chk("direction_fixed_by_name", boot.get("numerator") == f"{control} − {candidate}" and boot.get("reference") == control, {"numerator": boot.get("numerator"), "reference": boot.get("reference")})
    tasks = {k: bool(v) for k, v in task_status.items()}
    chk("F1_to_F6_pass", all(tasks.values()), tasks)
    out["task_status"] = tasks
    out["register_candidate"] = ok
    out["prohibit_candidate"] = (not ok) and bool(out.get("s_wins_both_seeds"))
    out["reasons"] = reasons
    out["decision"] = (f"register {candidate} (both seeds strictly better than {control}, r > 0, interval lower bound > 0, F1–F6 pass)" if ok else
                       (f"PROHIBIT registering {candidate}: {control} wins both seeds (r < 0)" if out.get("prohibit_candidate") else f"do not register {candidate}: " + "; ".join(reasons[:6])))
    return out


# ---------------------------------------------------------------------------------------------
# R3–R4 (phase1a_2): strata means (per-seed sqrt, then mean) and the wind-attribution identity
# ---------------------------------------------------------------------------------------------
def strata_seed_sqrt_mean(strata: dict, arms=("A", "S"), seeds=SEEDS) -> dict:
    """From ``f5_masked_sensitivity.json['strata']``: for each stratum and arm the mean over seeds of the per-seed scores (each score is already a
    square root of a pooled quantity); never the sqrt of a seed-pooled SSE.  Returns unmasked / masked (binary) / per-seed values; masked
    entries that are NA stay NA."""
    out = {}
    for k, row in strata.items():
        rec = {"area_share": row["area_share"], "n_cycles": row["n_cycles"]}
        for kind in ("unmasked", "masked"):
            rec[kind] = {}
            for a in arms:
                per = {str(s): (row[kind][f"{a}_s{s}"]["score"] if isinstance(row[kind][f"{a}_s{s}"], dict) else row[kind][f"{a}_s{s}"]) for s in seeds}
                vals = [v for v in per.values() if v is not None]
                rec[kind][a] = {"per_seed": per, "mean_of_per_seed": float(np.mean(vals)) if len(vals) == len(seeds) else None, "complete": len(vals) == len(seeds)}
        out[k] = rec
    return out


def wind_attribution(table: dict, n_cycles_total: int = VAL_CYCLES, near_zero_rel: float = 1e-6) -> dict:
    """R4 identity on ``f6_wind_review.json['table']`` (physical MSE, m²/s²): per component and per seed Δ = MSE_A − MSE_S, averaged over seeds;
    a cell's contribution = share × Δ̄ where share = area_share × n_cycles / N (strata: area_share; phases: n_cycles / N); fraction = contribution /
    global Δ̄.  Vector: Δ̄_vec = Δ̄_u + Δ̄_v first, then the same shares.  Every mutually exclusive partition must sum to 1 (|Σ − 1| ≤ 1e-9);
    partitions are never added across each other.  When |global Δ̄| is below ``near_zero_rel`` × the global MSE the net fraction is not
    reported (absolute contributions only)."""
    def mse(row, arm, comp, s):
        return row["models"][f"{arm}_s{s}"][f"mse_{comp}"]
    glob = table["global"]
    gA = {c: float(np.mean([mse(glob, "A", c, s) for s in SEEDS])) for c in ("u", "v")}; gS = {c: float(np.mean([mse(glob, "S", c, s) for s in SEEDS])) for c in ("u", "v")}
    gA["vector"] = gA["u"] + gA["v"]; gS["vector"] = gS["u"] + gS["v"]
    delta_glob = {c: gA[c] - gS[c] for c in ("u", "v", "vector")}
    near_zero = {c: abs(delta_glob[c]) <= near_zero_rel * gS[c] for c in delta_glob}
    def cell_delta(row, c):
        return float(np.mean([mse(row, "A", "u", s) - mse(row, "S", "u", s) for s in SEEDS])) if c == "u" else (float(np.mean([mse(row, "A", "v", s) - mse(row, "S", "v", s) for s in SEEDS])) if c == "v" else
               float(np.mean([(mse(row, "A", "u", s) + mse(row, "A", "v", s)) - (mse(row, "S", "u", s) + mse(row, "S", "v", s)) for s in SEEDS])))
    def share(label):
        row = table[label]
        return row["area_share"] * row["n_cycles"] / n_cycles_total if ("×" in label or label in ("land", "ocean", "high_terrain", "low_terrain")) else row["n_cycles"] / n_cycles_total
    partitions = {"surface (land / ocean)": ["land", "ocean"], "terrain (high / low)": ["high_terrain", "low_terrain"], "phase": ["00Z", "06Z", "12Z", "18Z"],
                  "surface × phase": [f"{k}×{h:02d}Z" for k in ("land", "ocean") for h in PHASES], "terrain × phase": [f"{k}×{h:02d}Z" for k in ("high_terrain", "low_terrain") for h in PHASES]}
    out = {"definition": "per seed Δ = MSE_A − MSE_S (physical m²/s²), averaged over seeds; contribution = share × Δ̄; fraction = contribution / global Δ̄; vector = (Δ̄_u + Δ̄_v) before shares; partitions are mutually exclusive within a partition and are never added across partitions",
           "global_delta_mse_A_minus_S": delta_glob, "global_mse_S": gS, "global_mse_A": gA, "net_near_zero": near_zero, "partitions": {}, "cells": {}}
    for pname, labels in partitions.items():
        rec = {"sum_of_shares": float(sum(share(l) for l in labels)), "sum_of_shares_ok": abs(sum(share(l) for l in labels) - 1.0) <= 1e-9, "parts": {}, "sum_fraction": {}}
        for l in labels:
            sh = share(l); d = {c: cell_delta(table[l], c) for c in ("u", "v", "vector")}
            rec["parts"][l] = {"share": sh, "delta_mean": d, "contribution": {c: sh * d[c] for c in d}, "fraction_of_global": ({c: (sh * d[c]) / delta_glob[c] for c in d} if not any(near_zero.values()) else None)}
        for c in ("u", "v", "vector"):
            rec["sum_fraction"][c] = float(sum(rec["parts"][l]["contribution"][c] for l in labels) / delta_glob[c]) if not near_zero[c] else None
        rec["sum_fraction_ok"] = {c: ((rec["sum_fraction"][c] is not None and abs(rec["sum_fraction"][c] - 1.0) <= 1e-9) or near_zero[c]) for c in ("u", "v", "vector")}
        rec["all_partitions_sum_to_one"] = all(rec["sum_fraction_ok"].values())
        out["partitions"][pname] = rec
    # the specific sums requested by the plan, computed (not hard-coded)
    def combo(labels, c):
        return float(sum(share(l) * cell_delta(table[l], c) for l in labels) / delta_glob[c]) if not near_zero[c] else None
    out["combos"] = {"06Z+18Z": {c: combo(["06Z", "18Z"], c) for c in ("u", "v", "vector")}, "ocean×06Z+ocean×18Z": {c: combo(["ocean×06Z", "ocean×18Z"], c) for c in ("u", "v", "vector")},
                     "00Z+12Z": {c: combo(["00Z", "12Z"], c) for c in ("u", "v", "vector")}, "land 06Z+18Z": {c: combo(["land×06Z", "land×18Z"], c) for c in ("u", "v", "vector")}}
    out["all_partitions_ok"] = all(v["all_partitions_sum_to_one"] for v in out["partitions"].values())
    return out


# ---------------------------------------------------------------------------------------------
# misc
# ---------------------------------------------------------------------------------------------
def load_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()] if Path(path).exists() else []


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sanitize(o):
    """Plain-Python copy of a nested report (numpy scalars / arrays / bools → Python) so ``atomic_json`` can always serialise it."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o
