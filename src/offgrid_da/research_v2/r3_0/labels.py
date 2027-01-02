"""R3.0 labels (plan §2.5): the old R2.5 ``formal/score/records.jsonl`` re-read and verified, then reduced to per-cycle losses.

Lᵢ(a,h) = SSEᵢ(a,h) / Dᵢ  (K², +6h global T2M primary; all four leads and all channels kept for the seven-metric scoring).
Verified before any use: 4,032 main records = 48 cycles × 21 arms × 4 leads (864 candidate keys per lead), no duplicate / missing
key, every record finite with the same cos-lat denominator D = DEN_UNIT, WS10 from its own saved speed-modulus SSE, land + ocean
strata closing on the global SSE, seed ↔ arm binding and lead time semantics.  Published per-cycle fold tables are used only to
verify the fold assignment — never as a substitute for candidate scores.
"""
from __future__ import annotations

import numpy as np

from . import common as RX
from ..r2_5 import common as R25
from .. import metrics as MT

T2M_IDX = MT.IDX["2t"]
LEADS = RX.LEADS_FORECAST


def expected_keys() -> set[tuple[str, str, int]]:
    return {(sid, arm, h) for sid in RX.FIXED_IDS for arm in RX.ARMS for h in LEADS}


def parse_record(rec: dict) -> dict:
    return rec


def verify_records(records: list[dict], *, strict_time: bool = True) -> dict:
    """Structural verification; raises ValueError on the first violation and returns a summary when clean."""
    n_expected = len(RX.FIXED_IDS) * len(RX.ARMS) * len(LEADS)
    if len(records) != n_expected:
        raise ValueError(f"records count {len(records)} != {n_expected} (48 cycles × 21 arms × 4 leads) — a summary or subset cannot stand in for per-cycle data")
    seen: dict[tuple[str, str, int], int] = {}
    den_vals = []
    t2m_min = np.inf
    for n, r in enumerate(records):
        if r.get("schema") != "research_v2_r2_5.score_record/1":
            raise ValueError(f"record {n}: schema {r.get('schema')!r}")
        if r.get("role") != "main" or int(r.get("replicate", 0)) != 1:
            raise ValueError(f"record {n}: role/replicate {r.get('role')!r}/{r.get('replicate')!r} (only main replicate 1)")
        sid, arm = r.get("sample_id"), r.get("arm")
        if sid not in RX.FIXED_IDS:
            raise ValueError(f"record {n}: sample_id {sid!r} not in the 48 fixed cycles")
        if arm not in RX.ARMS:
            raise ValueError(f"record {n}: arm {arm!r} not in the 21 expected arms")
        lh = r.get("lead_h")
        if isinstance(lh, bool) or lh not in LEADS or str(r.get("lead")) != str(lh):
            raise ValueError(f"record {n}: lead {r.get('lead')!r}/{lh!r} not in 6/12/18/24")
        lh = int(lh)
        key = (sid, arm, lh)
        if key in seen:
            raise ValueError(f"record {n}: duplicate key {key} (first at {seen[key]})")
        seen[key] = n
        action, seed, _old = R25.action_of_arm(arm)
        if int(r.get("seed", -1)) != int(seed):
            raise ValueError(f"record {n}: arm {arm} expects seed {seed}, record says {r.get('seed')}")
        cyc = RX.cycle_by_id(sid)
        init = np.datetime64(cyc["valid_utc"].replace("Z", ""))
        valid = init + np.timedelta64(lh, "h")
        if strict_time:
            if np.datetime64(r["init_utc"].replace("Z", "")) != init or np.datetime64(r["valid_utc"].replace("Z", "")) != valid \
                    or np.datetime64(r["target_valid_utc"].replace("Z", "")) != valid:
                raise ValueError(f"record {n}: time semantics wrong for {sid} +{lh}h: init {r.get('init_utc')} valid {r.get('valid_utc')} target {r.get('target_valid_utc')}")
        if int(r.get("month", -1)) != int(cyc["month"]) or int(r.get("cluster", -1)) != int(cyc["cluster"]) or r.get("season") != cyc["season"]:
            raise ValueError(f"record {n}: month/cluster/season fields differ from the frozen calendar")
        den = float(r.get("den", np.nan))
        if not np.isfinite(den) or den <= 0:
            raise ValueError(f"record {n}: non-finite denominator")
        den_vals.append(den)
        sse = np.asarray(r.get("sse", []), dtype=np.float64)
        if sse.shape != (RX.N_CH,) or not np.isfinite(sse).all() or (sse < 0).any():
            raise ValueError(f"record {n}: sse malformed")
        ws = float(r.get("sse_extra", {}).get("ws10", np.nan))
        if not np.isfinite(ws) or ws < 0:
            raise ValueError(f"record {n}: WS10 speed-modulus SSE malformed")
        st = r.get("strata", {})
        land = np.asarray(st.get("land", {}).get("sse", []), dtype=np.float64); ocean = np.asarray(st.get("ocean", {}).get("sse", []), dtype=np.float64)
        if land.shape != (RX.N_CH,) or ocean.shape != (RX.N_CH,) or not np.isfinite(land).all() or not np.isfinite(ocean).all() or (land < 0).any() or (ocean < 0).any():
            raise ValueError(f"record {n}: land/ocean strata malformed")
        for reg in ("high_terrain", "low_terrain"):
            a = np.asarray(st.get(reg, {}).get("sse", []), dtype=np.float64)
            if a.shape != (RX.N_CH,) or not np.isfinite(a).all() or (a < 0).any() or not np.isfinite(float(st[reg].get("ws10_sse", np.nan))):
                raise ValueError(f"record {n}: {reg} strata malformed")
        for reg in ("land", "ocean"):
            w = float(st[reg].get("ws10_sse", np.nan))
            if not np.isfinite(w) or w < 0:
                raise ValueError(f"record {n}: {reg} ws10_sse malformed")
        gap = np.abs(land + ocean - sse)
        if not (gap <= RX.TOL["strata_partition_rel"] * sse + 1e-300).all():
            raise ValueError(f"record {n}: land + ocean strata do not close on the global SSE (max gap {gap.max():.3e})")
        t2m_min = min(t2m_min, float(sse[T2M_IDX]))
    missing = expected_keys() - set(seen)
    if missing:
        raise ValueError(f"{len(missing)} expected keys missing, e.g. {sorted(missing)[:3]}")
    den_arr = np.asarray(den_vals)
    if np.abs(den_arr - MT.DEN_UNIT).max() > RX.TOL["den_rel"] * MT.DEN_UNIT:
        raise ValueError(f"denominators differ from DEN_UNIT: min {den_arr.min()} max {den_arr.max()}")
    n_cand_per_lead = sum(1 for k in seen if R25.action_of_arm(k[1])[0] in RX.ACTION_ORDER)        # 9 actions × 2 seeds incl. NC/REAL endpoints = 864
    return {"n_records": len(records), "n_expected": n_expected, "unique_keys": len(seen), "missing": 0, "duplicate": 0,
            "candidate_keys_per_lead": n_cand_per_lead // len(LEADS), "candidate_keys_total": n_cand_per_lead,
            "den_min": float(den_arr.min()), "den_max": float(den_arr.max()), "den_unit": float(MT.DEN_UNIT),
            "den_rel_dev_max": float(np.abs(den_arr - MT.DEN_UNIT).max() / MT.DEN_UNIT), "t2m_sse_min": float(t2m_min),
            "strata_partition_rel_tol": RX.TOL["strata_partition_rel"], "arms": list(RX.ARMS), "ok": True}


def build_label_tensors(records: list[dict]) -> dict[str, np.ndarray]:
    """ Dense tensors: sse[lead, arm, cycle, ch], ws10[lead, arm, cycle], strata_sse[lead, stratum, arm, cycle, ch],
    strata_ws10[lead, stratum, arm, cycle], L_t2m_mse[seed, cycle, action, lead]."""
    summary = verify_records(records)
    li = {h: i for i, h in enumerate(LEADS)}; ai = {a: i for i, a in enumerate(RX.ARMS)}; ci = RX.cycle_index()
    sse = np.full((len(LEADS), len(RX.ARMS), RX.N_CYCLES, RX.N_CH), np.nan)
    ws10 = np.full((len(LEADS), len(RX.ARMS), RX.N_CYCLES), np.nan)
    strata_sse = np.full((len(LEADS), len(RX.STRATA), len(RX.ARMS), RX.N_CYCLES, RX.N_CH), np.nan)
    strata_ws10 = np.full((len(LEADS), len(RX.STRATA), len(RX.ARMS), RX.N_CYCLES), np.nan)
    for r in records:
        h, a, i = li[int(r["lead_h"])], ai[r["arm"]], ci[r["sample_id"]]
        sse[h, a, i] = np.asarray(r["sse"], dtype=np.float64); ws10[h, a, i] = float(r["sse_extra"]["ws10"])
        for si, reg in enumerate(RX.STRATA):
            strata_sse[h, si, a, i] = np.asarray(r["strata"][reg]["sse"], dtype=np.float64); strata_ws10[h, si, a, i] = float(r["strata"][reg]["ws10_sse"])
    if not (np.isfinite(sse).all() and np.isfinite(ws10).all() and np.isfinite(strata_sse).all() and np.isfinite(strata_ws10).all()):
        raise ValueError("label tensors incomplete")
    den = float(MT.DEN_UNIT)
    L = np.zeros((len(RX.SEEDS), RX.N_CYCLES, len(RX.ACTION_ORDER), len(LEADS)))
    for si, s in enumerate(RX.SEEDS):
        for aj, act in enumerate(RX.ACTION_ORDER):
            L[si, :, aj, :] = sse[:, ai[R25.action_arm(act, s)], :, T2M_IDX].T / den
    return {"sse": sse, "ws10": ws10, "strata_sse": strata_sse, "strata_ws10": strata_ws10, "L_t2m_mse": L,
            "arms": np.array(RX.ARMS), "ids": np.array(RX.FIXED_IDS), "leads": np.array(LEADS), "actions": np.array(RX.ACTION_ORDER),
            "seeds": np.array(RX.SEEDS), "clusters": np.asarray(RX.CLUSTERS), "summary": np.array(json_dumps(summary))}


def json_dumps(o) -> str:
    import json
    return json.dumps(o, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def metric_numerator(sse: np.ndarray, ws10: np.ndarray | None, metric: str, weights=None, std=None) -> np.ndarray:
    """Named-metric SSE in native units from the last-axis-82 channel SSE (WS10 = saved speed SSE; J = weighted normalised effective SSE)."""
    from ..r2 import stats as RS
    s = np.asarray(sse, dtype=np.float64)
    if metric == "WS10":
        if ws10 is None:
            raise ValueError("WS10 requires the saved speed-modulus SSE")
        return np.asarray(ws10, dtype=np.float64)
    if metric == "J":
        return (s / np.asarray(std, dtype=np.float64) ** 2 * np.asarray(weights, dtype=np.float64)).sum(axis=-1)
    return s[..., [MT.IDX[c] for c in RS.METRIC_CHANNELS[metric]]].sum(axis=-1)


def verify_published_folds(folds_pub: list[dict], per_cycle_pub: list[dict] | None = None) -> dict:
    """Fold-table check only: the published R2.5 LOMO folds must equal the 12 leave-one-month-out folds (and, when given, the per-cycle
    fold assignment and fc-fixed = E6).  Published tables never substitute for candidate scores."""
    ours = RX.fold_table()
    rows = []
    if len(folds_pub) != 12:
        raise ValueError(f"published folds.csv has {len(folds_pub)} rows, expected 12")
    for fr, mine in zip(folds_pub, ours):
        pub_ids = [x.strip() for x in str(fr["heldout_ids"]).split(",")]
        if int(fr["fold_month_cluster"]) != mine["fold"] or pub_ids != mine["heldout_ids"] or int(fr["n_train_clusters"]) != 11:
            raise ValueError(f"published fold {fr} differs from the frozen leave-one-month-out fold {mine['fold']}")
        rows.append({"fold": mine["fold"], "heldout_ids_match": True})
    out = {"folds_match": True, "rows": rows, "ok": True}
    if per_cycle_pub is not None:
        if len(per_cycle_pub) != RX.N_CYCLES:
            raise ValueError("published per_cycle_labels_folds.csv must have 48 rows")
        for r in per_cycle_pub:
            cyc = RX.cycle_by_id(r["sample_id"])
            if int(r["lomo_fold_holds_cluster"]) != int(cyc["cluster"]) or int(r["month"]) != int(cyc["month"]) or int(r["hour"]) != int(cyc["hour"]):
                raise ValueError(f"published per-cycle fold assignment differs for {r['sample_id']}")
        out["per_cycle_fold_match"] = True
        out["published_fc_fixed_plus6_by_seed"] = {s: sorted({r[f"lomo_seed{s}_fc_fixed_plus6"] for r in per_cycle_pub}) for s in RX.SEEDS}
    return out
