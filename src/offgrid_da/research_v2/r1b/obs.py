"""R1b · B1 — model-input observation tokens from the V1.0.1 three-source cycle views (plan §2.2).  Pure transforms of one signed view
file into numpy record tables; no normalisation, no innovation, no neighbour selection, nothing model-specific is stored.

METAR H6   one token per CONTEXT station × variable (role 0, alias-excluded removed — the held-out 20 % stations and the 7 frozen
            alias groups never enter); six hourly slots (bin k = (t−k h, t−(k−1) h], latest qualifying report per slot), physical values,
            per-slot age / latency / quality / validity; the token's own value is the most recent valid slot.
ACARS      the V1 ``c0_track_10min_50hpa_cap24`` thinning (≤ 1 report per platform per 10 min per 50 hPa band, then ≤ 24 per platform
            per cycle; earliest receipt first, stable id tie-break) applied to the strict view; T / u / v with variable-level masks,
            p_hpa and the pressure-source flag.
Drifter    every strict-view record (no thinning); T2M and MSLP only — wind is masked by decision (TIWM undocumented) and never an input.

Archive status of a cycle is kept distinct from a real empty window: ``ok | partial_archive | archive_missing | empty | decode_failed``
(from the view's own funnel).  A gap yields an explicit empty block that is identical for REAL and META; no interpolation, no deletion.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ...dataset_v1.features import thin_aircraft_legacy, ACARS_LEGACY_THIN
from ...dataset_v1.canonical import V_T, V_UV, V_PMSL

SOURCES = ("metar", "aircraft", "drifter")
METAR_VARS = {0: "T2M", 1: "U10", 2: "V10", 3: "Td", 4: "MSLP"}
METAR_SLOTS = 6
ACARS_VARS = {"T": ("T_k", V_T), "U": ("u_ms", V_UV), "V": ("v_ms", V_UV)}
DRIFTER_VARS = {"T2M": ("T_k", V_T), "MSLP": ("pmsl_pa", V_PMSL)}
ACARS_P_SOURCES = ("prlc_direct", "flvl_std_atm", "flvlst_std_atm", "psal_std_atm", "ialt_std_atm", "none")
EPOCH_NAIVE = pd.Timestamp("2018-01-01T00:00:00"); EPOCH_UTC = pd.Timestamp("2018-01-01T00:00:00Z")
GAP_STATUS = ("partial_archive", "archive_missing", "empty", "decode_failed", "view_missing")
POSITION_TOL_DEG = 1e-4; POSITION_TOL_M = 1.0                                                   # beyond float rounding; the V1.0.1 scan found no jitter at all

# ---------------------------------------------------------------------------------------------- stable station identity (R1b-fix F0.2)
# The V1 METAR view rebuilds ``station_id`` per cycle, so ``station_idx`` is a LOCAL index that cannot be compared across cycles.
# The held-out evaluator therefore carries the real station NAME and a stable integer from the frozen split table
# (outputs/dataset_v1/cycles/metar/stations.csv: sorted unique names → gid; role per name).  Names / gids never enter the model,
# a normalisation, training, selection or any context cache — they exist only on the held-out scoring path.
_STATION_TABLE: dict | None = None


def load_station_table() -> dict:
    """{name: gid} over the sorted unique names of the frozen stations.csv (sha-checked against the plan), plus role and sha."""
    global _STATION_TABLE
    if _STATION_TABLE is None:
        import csv
        from . import common as X
        from .. import common as R
        p = X.V1C.OUT / "cycles/metar/stations.csv" if hasattr(X, "V1C") else R.ROOT / "outputs/dataset_v1/cycles/metar/stations.csv"
        sha = R.sha256_file(p)
        if sha != X.R1BFIX["stations_csv_sha256"]:
            raise PermissionError(f"stations.csv sha {sha} differs from the frozen table of the plan {X.R1BFIX['stations_csv_sha256']}")
        rows = list(csv.DictReader(open(p)))
        names = sorted({r["station"] for r in rows}); role = {r["station"]: r["role"] for r in rows}
        _STATION_TABLE = {"gid": {n: i for i, n in enumerate(names)}, "role": role, "sha256": sha, "path": str(p), "n": len(names),
                          "n_heldout": sum(1 for n in names if role[n] == "heldout"), "n_context": sum(1 for n in names if role[n] == "context")}
    return _STATION_TABLE


def station_gid(names) -> np.ndarray:
    """Stable integer from the frozen table; −1 for a name NOT in the frozen split table (the identity audit must flag it)."""
    g = load_station_table()["gid"]
    return np.asarray([g.get(str(n), -1) for n in names], dtype=np.int32)
# which observed quantity has a state counterpart through the V1 operator (plan §2.3): Td has none → innovation_valid False, numeric dims zero
SUPPORTED = {("metar", "T2M"): True, ("metar", "U10"): True, ("metar", "V10"): True, ("metar", "Td"): False, ("metar", "MSLP"): True,
             ("aircraft", "T"): True, ("aircraft", "U"): True, ("aircraft", "V"): True, ("drifter", "T2M"): True, ("drifter", "MSLP"): True}


def _has(z, key: str) -> bool:
    return key in (z.files if hasattr(z, "files") else z)


def view_status(z, source: str) -> tuple[str, dict]:
    """(status, funnel) of a view file: a gap file carries only ``status`` + ``funnel``; a real view carries the funnel with its status."""
    funnel = json.loads(str(z["funnel"])) if _has(z, "funnel") else {}
    if not _has(z, "lat"):
        return str(z["status"]) if _has(z, "status") else "view_missing", funnel
    st = funnel.get("status", "ok")
    if source == "metar":
        st = "ok"
    return st, funnel


def _empty(source: str, status: str, funnel: dict) -> dict:
    return {"source": source, "n": 0, "status": status, "funnel_summary": funnel_summary(funnel)}


def funnel_summary(f: dict) -> dict:
    keys = ("n_raw_rows", "rows_by_file", "n_report_qc_pass", "n_in_window", "n_receipt_missing_in_window", "n_receipt_after_cutoff_excluded", "n_strict_before_dedup",
            "n_duplicates_dropped", "n_after_dedup", "n_tokens", "n_platforms", "n_with_T", "n_with_uv", "n_with_pmsl", "age_h_p50_p90", "latency_min_p50_p95", "p_hpa_p10_p50_p90",
            "archive_note", "status", "records_context_input", "records_heldout", "n_context_input", "n_heldout", "n_tokens_context_latest", "alias_excluded_records",
            "records_negative_latency", "latency_min_min", "n_stations", "n_records", "elapsed_seconds")
    return {k: f[k] for k in keys if k in f}


# ---------------------------------------------------------------------------------------------- METAR H6
def metar_tokens(z, valid, heldout: bool = False, window_h: int = METAR_SLOTS) -> dict:
    """Context (``heldout=False``) or held-out (``heldout=True``) station × variable tokens with six hourly slots.

    Context input = role 0 AND alias_excluded 0; held-out = role 1 (only the ``r1b_eval_heldout`` purpose ever asks for it).
    Position consistency (a METADATA rule, never values): a record whose lat / lon / elev disagrees with the latest record of its
    (station, variable) token beyond POSITION_TOL is not merged into the token — excluded from the input in BOTH arms, counted and listed.
    V1.0.1 scan 2026-12-25 over all 5,844 cycles (102.2 M context tokens): exactly one cycle (20200918T18Z, 271 records / 20 station
    ids, up to 226° lon / 70.7° lat / 2,954 m — a WB2/MADIS source-side anomaly) is affected; every other cycle is exactly consistent."""
    z = {k: z[k] for k in (z.files if hasattr(z, "files") else z)}
    if str(z["schema_version"]) != "dataset_v1.metar_cycle/1":
        raise ValueError(f"METAR view schema {str(z['schema_version'])!r} is not the V1.0.1 schema")
    valid_ts = pd.Timestamp(str(z["valid_time"]))
    if valid_ts != pd.Timestamp(valid).tz_localize(None):
        raise ValueError(f"METAR view valid time {valid_ts} != {valid}")
    t0 = (valid_ts - EPOCH_NAIVE).total_seconds()
    role = z["role"].astype(np.int8); alias = z["alias_excluded"].astype(np.int8)
    ctx = (role == 1) if heldout else ((role == 0) & (alias == 0))
    ctx &= (z["bin"].astype(np.int64) >= 1) & (z["bin"].astype(np.int64) <= window_h)              # the held-out evaluator asks for the last ``window_h`` hours only
    idx = np.flatnonzero(ctx)
    status, funnel = view_status(z, "metar")
    if not len(idx):
        return {**_empty("metar", "empty" if status == "ok" else status, funnel), "heldout": heldout, "n_position_inconsistent_records_excluded": 0, "position_inconsistent_stations": [],
                **({"station_name": np.array([], dtype=object), "station_gid": np.array([], dtype=np.int32)} if heldout else {})}
    # group by (station, variable): tokens = distinct pairs, in the view's deterministic (station, variable) order
    st = z["station_idx"][idx].astype(np.int64); var = z["variable"][idx].astype(np.int8); b = z["bin"][idx].astype(np.int64)
    key = st * 8 + var
    order = np.lexsort((b, key)); idx, key, b = idx[order], key[order], b[order]; st, var = st[order], var[order]
    first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]; pos = np.cumsum(first) - 1                 # token index of every record
    if not ((b >= 1) & (b <= window_h)).all():
        raise ValueError("METAR bin outside 1..6")
    vals = z["value"][idx].astype(np.float64); obs_s = z["obs_s"][idx].astype(np.float64); recv_s = z["recv_s"][idx].astype(np.float64)
    lat_all = z["lat"][idx].astype(np.float64); lon_all = z["lon"][idx].astype(np.float64); elev_all = np.nan_to_num(z["elev"][idx].astype(np.float64))
    dlat = np.abs(lat_all - lat_all[first][pos]); dlon = np.abs((lon_all - lon_all[first][pos] + 180.0) % 360.0 - 180.0); de = np.abs(elev_all - elev_all[first][pos])
    inconsistent = (dlat > POSITION_TOL_DEG) | (dlon > POSITION_TOL_DEG) | (de > POSITION_TOL_M)
    n_inc = int(inconsistent.sum()); inc_stations = sorted({str(z["station_id"][int(k)]) for k in st[inconsistent]}); inc_tokens = int(len(np.unique(key[inconsistent])))
    if n_inc:
        keep = ~inconsistent
        idx, key, b, st, var = idx[keep], key[keep], b[keep], st[keep], var[keep]
        vals, obs_s, recv_s, lat_all, lon_all, elev_all = vals[keep], obs_s[keep], recv_s[keep], lat_all[keep], lon_all[keep], elev_all[keep]
        first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]; pos = np.cumsum(first) - 1
    tok_idx = idx[first]; tok_key = key[first]; n = len(tok_idx)
    lat = lat_all[first]; lon = lon_all[first] % 360.0; elev = elev_all[first]
    slot = b - 1
    age_h = (t0 - obs_s) / 3600.0; lat_min = (recv_s - obs_s) / 60.0
    if not ((age_h >= 0) & (age_h <= window_h)).all():
        raise ValueError("METAR record outside (t−6h, t]")
    if not (recv_s <= t0 + 30 * 60).all():
        raise ValueError("METAR record received after t+30 min")
    slot_values = np.zeros((n, window_h), np.float64); slot_age = np.zeros((n, window_h), np.float32); slot_lat = np.zeros((n, window_h), np.float32)
    slot_mask = np.zeros((n, window_h), bool); slot_quality = np.full((n, window_h), -1, np.int8)
    slot_values[pos, slot] = vals; slot_age[pos, slot] = age_h; slot_lat[pos, slot] = lat_min; slot_mask[pos, slot] = True; slot_quality[pos, slot] = z["quality"][idx].astype(np.int8)
    latest = np.where(slot_mask.any(1), slot_mask.shape[1] - 1 - np.argmax(slot_mask[:, ::-1], axis=1), -1)   # most recent valid slot (smallest bin)
    rows = np.arange(n)
    value = slot_values[rows, latest]; age = slot_age[rows, latest]; latency = slot_lat[rows, latest]
    if (age[latest >= 0] < 0).any():
        raise ValueError("negative age")
    out = {"source": "metar", "n": int(n), "status": status, "heldout": bool(heldout), "funnel_summary": funnel_summary(funnel),
            "station_idx": (tok_key // 8).astype(np.int32), "variable": (tok_key % 8).astype(np.int8), "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "elev_m": elev.astype(np.float32),
            "value": value.astype(np.float64), "age_h": age.astype(np.float32), "latency_min": latency.astype(np.float32), "latest_slot": latest.astype(np.int8),
            "slot_values": slot_values, "slot_age_h": slot_age, "slot_latency_min": slot_lat, "slot_mask": slot_mask, "slot_quality": slot_quality,
            "n_negative_latency_records": int((slot_lat[slot_mask] < 0).sum()),
            "n_position_inconsistent_records_excluded": n_inc, "n_position_inconsistent_tokens": inc_tokens, "position_inconsistent_stations": inc_stations,
            "position_rule": f"records of a (station, variable) token whose lat / lon / elev disagree with the token's latest record by > {POSITION_TOL_DEG} deg / {POSITION_TOL_M} m are not merged (metadata only, both arms)"}
    if heldout:                                                                                          # stable identity for the independent evaluator ONLY (never on the model path)
        names = np.asarray([str(z["station_id"][int(k)]) for k in (tok_key // 8)], dtype=object)
        out["station_name"] = names; out["station_gid"] = station_gid(names)
    return out


# ---------------------------------------------------------------------------------------------- ACARS / drifter
def report_tokens(source: str, z, valid, thin: bool | None = None) -> dict:
    """ACARS (thinned) or drifter (no thinning) record table of a cycle view; a gap file returns an explicit empty block with its status."""
    z = {k: z[k] for k in z.files}
    if str(z["schema_version"]) != "dataset_v1.cycle_view/2":
        raise ValueError(f"{source} view schema {str(z['schema_version'])!r} is not the V1.0.1 schema")
    valid_ts = pd.Timestamp(str(z["valid_time"]))
    if valid_ts != pd.Timestamp(valid).tz_localize("UTC"):
        raise ValueError(f"{source} view valid time {valid_ts} != {valid}")
    status, funnel = view_status(z, source)
    if "lat" not in z:
        return _empty(source, status, funnel)
    if int(z["window_h"]) != 6 or str(z["lower_bound"]) != "open" or int(z["latency_min"]) != 30:
        raise ValueError(f"{source} view rule differs from the frozen rule")
    t0 = (valid_ts - EPOCH_UTC).total_seconds()
    thin = (source == "aircraft") if thin is None else thin
    keep = thin_aircraft_legacy(z) if (source == "aircraft" and thin) else np.arange(len(z["lat"]))
    if source == "aircraft" and thin:
        # the thinning keeps the earliest receipt per (platform, 10 min, 50 hPa band) then caps 24 per platform — exactly the C0 rule
        p = ACARS_LEGACY_THIN
        assert p["name"] == "c0_track_10min_50hpa_cap24"
    lat = z["lat"][keep].astype(np.float64); lon = z["lon"][keep].astype(np.float64) % 360.0; n = len(keep)
    obs_s = z["obs_s"][keep].astype(np.int64); recv_s = z["recv_s"][keep].astype(np.int64)
    age_h = ((t0 - obs_s) / 3600.0).astype(np.float32); lat_min = ((recv_s - obs_s) / 60.0).astype(np.float32)
    if not ((age_h >= 0) & (age_h < 6)).all():
        raise ValueError(f"{source} record outside (t−6h, t]")
    if not (recv_s <= t0 + 30 * 60).all():
        raise ValueError(f"{source} record received after t+30 min")
    rec = {"source": source, "n": int(n), "status": status, "funnel_summary": funnel_summary(funnel), "n_view_records": int(len(z["lat"])), "n_thinned": int(len(z["lat"]) - n),
           "lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "elev_m": z["elev_m"][keep].astype(np.float32), "age_h": age_h, "latency_min": lat_min,
           "qc_flags": z["qc_flags"][keep].astype(np.int32), "var_ok": z["var_ok"][keep].astype(np.int8), "platform_idx": z["platform_idx"][keep].astype(np.int32),
           "platform_masked": z["platform_masked"][z["platform_idx"][keep]].astype(bool), "masks": {}, "values": {}}
    varmap = ACARS_VARS if source == "aircraft" else DRIFTER_VARS
    for var, (col, bit) in varmap.items():
        m = (rec["var_ok"] & bit) > 0
        v = np.where(m, z[col][keep].astype(np.float64), 0.0)
        rec["masks"][var] = m; rec["values"][var] = v                                               # 0.0 where invalid (never NaN in the model input)
    if source == "aircraft":
        rec.update({"p_hpa": z["p_hpa"][keep].astype(np.float32), "p_source_code": z["p_source_code"][keep].astype(np.int8), "ialt_m": z["ialt_m"][keep].astype(np.float32),
                    "p_gt_1000": (z["p_hpa"][keep] > 1000.0), "n_platforms": int(len(np.unique(rec["platform_idx"]))),
                    "n_masked_platforms": int(len(np.unique(rec["platform_idx"][rec["platform_masked"]]))),
                    "p_source_codes": [str(c) for c in z["p_source_codes"]] if "p_source_codes" in z else list(ACARS_P_SOURCES)})
        if not np.isfinite(rec["p_hpa"]).all() or (rec["p_hpa"] <= 0).any():
            raise ValueError("ACARS pressure missing / non-positive")
    else:
        rec.update({"pres_pa": z["pres_pa"][keep].astype(np.float32), "sst_k": z["sst_k"][keep].astype(np.float32), "n_platforms": int(len(np.unique(rec["platform_idx"]))),
                    "n_masked_platforms": int(len(np.unique(rec["platform_idx"][rec["platform_masked"]]))), "wind_masked_by_decision": True})
    for var in varmap:
        if not np.isfinite(rec["values"][var]).all():
            raise ValueError(f"{source} {var}: non-finite value")
    return rec


def build_tokens(source: str, z, valid) -> dict:
    if source == "metar":
        return metar_tokens(z, valid, heldout=False)
    return report_tokens(source, z, valid)


def token_summary(obs: dict) -> dict:
    """Compact per-cycle summary (counts, status) for the run records — never the values."""
    out = {}
    for s in SOURCES:
        o = obs.get(s) or {}
        d = {"n": int(o.get("n", 0)), "status": o.get("status")}
        if s == "metar" and o.get("n"):
            d.update({"n_valid_slots": int(o["slot_mask"].sum()), "latest_slot_hist": np.bincount(o["latest_slot"], minlength=METAR_SLOTS).tolist(),
                      "by_variable": {METAR_VARS[k]: int(v) for k, v in zip(*np.unique(o["variable"], return_counts=True))}, "n_negative_latency": int(o.get("n_negative_latency_records", 0)),
                      "n_position_inconsistent_excluded": int(o.get("n_position_inconsistent_records_excluded", 0)), "position_inconsistent_stations": o.get("position_inconsistent_stations", [])})
        if s == "aircraft" and o.get("n"):
            d.update({"n_view_records": o["n_view_records"], "n_platforms": o["n_platforms"], "with_T": int(o["masks"]["T"].sum()), "with_uv": int(o["masks"]["U"].sum()),
                      "p_p10_p50_p90": [round(float(x), 1) for x in np.percentile(o["p_hpa"], [10, 50, 90])], "frac_clamped_gt1000": round(float(o["p_gt_1000"].mean()), 5)})
        if s == "drifter" and o.get("n"):
            d.update({"n_platforms": o["n_platforms"], "with_T": int(o["masks"]["T2M"].sum()), "with_mslp": int(o["masks"]["MSLP"].sum())})
        out[s] = d
    return out
