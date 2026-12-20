"""D4.2a — reproducible recomputation of the D4.1 calibration from the original artefacts (read-only ``20261221/`` run).

1. Re-derive the validation new-new exceedances (31 / 19,680: bias 15, rmse 3, max 13; 11 of 16 cycles; q_100 = 14), the calibration
   new-old (36) and validation new-old (55) counts from ``calibration.json`` (the原件, not the CSV) with the E-v1 thresholds; regenerate a
   complete pair-level table with explicit pair identifiers (A0A1 / A0B / A1B / *_old), group, channel, unit and statistic.
2. Re-check accounting: 31 triggers → 31 re-check runs (one per trigger, 11 unique cycles); 8 triggers persisted in the re-check pair,
   25 additional items appeared → the "33" is a full rescan of the re-check comparisons, not "31 became 33".
3. Alternative-rule recomputation under the E-v2 definitions (absolute bias, linear quantiles, strictly-greater): thresholds from the
   2019 day-5 calibration only (48 comparisons) vs the merged day-5 + day-20 set (96), evaluated on the 2019 validation set; cell
   denominators (82 × 5 = 410 channel×metric cells, each a max over pairs) vs per-pair items vs cycles.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C

OLD_RUN = C.HDD_ROOT / "20261221"                                   # read-only
E1_STATS = ("bias", "rmse", "abs_p99", "abs_p999", "abs_max")


def _exceed_e1(comp: dict, th: dict) -> list[tuple]:
    out = []
    for pc in comp["per_channel"]:
        b = th[pc["channel"]]
        for st in E1_STATS:
            v = abs(pc["bias"]) if st == "bias" else pc[st]; bound = b[st]
            ok = (v == 0.0) if bound == 0.0 else (v <= bound)
            if not ok:
                out.append((pc["channel"], st, float(v), float(bound)))
    return out


def pair_table(recs: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in recs:
        for key, c in rec["comparisons"].items():
            grp, orig = key.split(":")
            pair = {"A0": "A0A1", "A0B": "A0B", "A1B": "A1B", "A0_old": "A0_old", "A1_old": "A1_old", "B0_old": "B0_old"}[orig]     # original key 'new_new:A0' = A0 vs A1 (calibration.json, 原件)
            for pc in c["per_channel"]:
                rows.append({"sample_id": rec["sample_id"], "split": rec["split"], "month": int(rec["sample_id"][4:6]), "day": int(rec["sample_id"][6:8]), "hour": int(rec["sample_id"][9:11]),
                             "group": grp, "pair": pair, "orig_key": key, "channel": pc["channel"], "unit": pc["unit"], **{st: pc[st] for st in E1_STATS}})
    return pd.DataFrame(rows)


def e1_counts(recs: list[dict], th: dict) -> dict:
    def pairs(split, grp):
        return [(rec["sample_id"], k, _exceed_e1(c, th)) for rec in recs if rec["split"] == split for k, c in rec["comparisons"].items() if k.startswith(grp)]
    val = pairs("validation", "new_new"); cal = pairs("calibration", "new_new")
    n_val_items = sum(82 * 5 for _ in val)
    exc = [(s, k, e) for s, k, e in val if e]
    return {"validation_new_new": {"pairs": len(val), "items": n_val_items, "exceedances": sum(len(e) for s, k, e in val), "by_stat": dict(collections.Counter(st for _, _, e in exc for _, st, _, _ in e)),
                                   "cycles_with_exceedance": len({s for s, _, _ in exc}), "cycles_total": 16, "q_100_items": sum(1 for _, _, e in exc for ch, _, _, _ in e if ch == "q_100"),
                                   "channel_metric_cells_exceeding": len({(ch, st) for _, _, e in exc for ch, st, _, _ in e})},
            "calibration_new_new_exceedances_vs_own_bound": sum(len(e) for _, _, e in cal), "calibration_new_old": sum(len(e) for _, _, e in pairs("calibration", "new_old")), "validation_new_old": sum(len(e) for _, _, e in pairs("validation", "new_old"))}


def recheck_accounting(recs: list[dict], rechecks: list[dict]) -> dict:
    trig = [(r["sample_id"], r["trigger"]["channel"], r["trigger"]["stat"]) for r in rechecks]
    persisted = 0; additional = 0
    for r in rechecks:
        after = {(e["channel"], e["stat"]) for e in r["exceedances"]}
        persisted += (r["trigger"]["channel"], r["trigger"]["stat"]) in after
        additional += len(after - {(r["trigger"]["channel"], r["trigger"]["stat"])})
    return {"triggers": len(trig), "recheck_runs": len(rechecks), "unique_cycles": len({s for s, _, _ in trig}), "triggers_persisting_in_recheck": persisted,
            "additional_items_in_rechecks": additional, "total_recheck_exceedances": sum(len(r["exceedances"]) for r in rechecks),
            "note": "E-v1 ran one re-check per trigger (31 runs on 11 cycles); '33' is the full rescan of the 31 re-check comparisons (8 persisted triggers + 25 items of the re-check pair itself), not a transformation of 31 into 33"}


# ---------------------------------------------------------------------------------------------- E-v2 alternative-rule recomputation
def e2_values(df: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Per channel × metric: the list of non-negative values (|bias| for bias) over the given comparisons (one row per channel)."""
    out = {}
    for ch, g in pairs[pairs.channel == ch].groupby("channel") if False else pairs.groupby("channel"):
        out[ch] = {st: (g[st].abs() if st == "bias" else g[st]).to_numpy(dtype=np.float64) for st in E1_STATS}
    return out


def e2_thresholds(values: dict, factor: float = 2.0, q: float = 0.999) -> dict:
    ch = {}
    for c, d in values.items():
        ch[c] = {}
        for st, arr in d.items():
            v = float(np.quantile(np.asarray(arr, dtype=np.float64), q, method="linear"))
            ch[c][st] = 0.0 if v == 0.0 else v * factor
    return {"version": "E-v2", "rule": f"T[c,m] = {factor} × quantile(values, {q}, method='linear') over the calibration comparisons; zero → strict zero; strictly-greater = exceedance", "factor": factor, "q": q, "channels": ch}


def e2_violations(values_val: dict, th: dict) -> list[dict]:
    out = []
    for c, d in values_val.items():
        for st, arr in d.items():
            v = float(np.max(arr)) if len(arr) else 0.0; bound = th["channels"][c][st]
            if (v != 0.0 and bound == 0.0) or v > bound:
                out.append({"channel": c, "stat": st, "value": v, "bound": bound})
    return out


def recompute(run_dir: Path) -> dict:
    cal = C.read_json(OLD_RUN / "calibration/calibration.json"); recs = cal["records"]; th_e1 = cal["thresholds"]["channels"]
    df = pair_table(recs)
    out_dir = run_dir / "d42a"; out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "pair_channel_stats_with_ids.csv", index=False)
    counts = e1_counts(recs, th_e1)
    expected = {"exceedances": 31, "bias": 15, "rmse": 3, "abs_max": 13, "cycles": 11, "q_100": 14, "cal_new_old": 36, "val_new_old": 55}
    v = counts["validation_new_new"]
    reproduced = (v["exceedances"] == expected["exceedances"] and v["by_stat"].get("bias") == expected["bias"] and v["by_stat"].get("rmse") == expected["rmse"] and v["by_stat"].get("abs_max") == expected["abs_max"]
                  and v["cycles_with_exceedance"] == expected["cycles"] and v["q_100_items"] == expected["q_100"] and counts["calibration_new_old"] == expected["cal_new_old"] and counts["validation_new_old"] == expected["val_new_old"])
    rc = recheck_accounting(recs, cal["rechecks"])
    # E-v2 alternative rules: calibration sets and validation sets from the same 2019 artefacts
    nn = df[df.group == "new_new"]
    cal5 = nn[nn.split == "calibration"]; merged = nn; val = nn[nn.split == "validation"]
    th5 = e2_thresholds(e2_values(df, cal5)); thm = e2_thresholds(e2_values(df, merged))
    viol5 = e2_violations(e2_values(df, val), th5); violm = e2_violations(e2_values(df, val), thm); violm_same = e2_violations(e2_values(df, merged), thm)
    # the old report's quick number (2/410) came from a per-pair pandas quantile over channel rows of abs_max only, bias not absolute-tested; recompute the exact variants
    quick_old = []
    for ch in th_e1:
        c5 = cal5[cal5.channel == ch]["abs_p99"].quantile(0.999) * 2; vmax = val[val.channel == ch]["abs_p99"].max()
        if vmax > c5: quick_old.append(ch)
    alt = {"validation_new_new_comparisons": int(len(val) / 82), "calibration_day5_comparisons": int(len(cal5) / 82), "merged_comparisons": int(len(merged) / 82),
           "rule": "T = 2 × linear quantile(0.999) of |bias| / rmse / P99 / P99.9 / max over the calibration comparisons; exceedance = strictly greater",
           "day5_only_thresholds_on_2019_validation": {"violations_cells": len(viol5), "of": 410, "items": viol5}, "merged_thresholds_on_2019_validation": {"violations_cells": len(violm), "of": 410, "items": violm},
           "merged_thresholds_on_same_merged_data": {"violations_cells": len(violm_same), "of": 410, "note": "zero on the data the thresholds were derived from proves nothing about generalisation"},
           "old_report_2_of_410_explanation": {"recomputed_p99_x2_day5_only_abs_p99_cells": len(quick_old), "channels": quick_old,
                                              "note": "the D4.1 report quoted 'P99.9×2 → 2/410' from an inline quick calculation that took a per-channel pandas quantile of the calibration pairs and compared it with the validation per-channel maximum; the exact E-v2 recomputation (absolute bias, linear quantile, strictly greater, all five metrics) is given above — the old figure is superseded and listed as an erratum"},
           "denominators": {"channel_metric_cells": "82 channels × 5 metrics = 410 cells; a cell counts once if any pair exceeds (max over pairs)", "per_pair_items": "48 validation pairs × 410 = 19,680 items (the 0.16 % figure)", "cycles": "16 validation cycles; 11 had at least one exceedance"}}
    doc = {"generated": C.timestamp(), "git_head": C.git_head(), "source": str(OLD_RUN / "calibration/calibration.json"), "source_sha256": C.sha256_file(OLD_RUN / "calibration/calibration.json"),
           "thresholds_e1_sha256": cal["thresholds"]["sha256"], "e1_reproduced": reproduced, "e1_counts": counts, "recheck_accounting": rc, "e2_alternative_rules": alt,
           "errata": ["D4.1 report §0/§3: 'validation new-new exceedances 31 → 33 after re-check' must read: 31 triggers, 31 re-check runs; the re-check comparisons contain 33 exceedances (8 persisted triggers + 25 new items of the re-check pair)",
                      "D4.1 report §4 option 1 quoted 'P99.9×2 → 2/410': superseded by the exact recomputation in e2_alternative_rules"],
           "status": "reproduced" if reproduced else "MISMATCH — do not issue"}
    C.atomic_json(out_dir / "recompute_d41.json", doc); C.atomic_json(out_dir / "e2_thresholds_day5_only_2019.json", th5); C.atomic_json(out_dir / "e2_thresholds_merged_2019.json", thm)
    return doc
