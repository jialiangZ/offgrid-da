"""R2.5-A: read-only server verification of the R2-ext named-metric SSE erratum.

Compares the server re-export (fixed E3 from original formal score records) against the
published zero-GPU reconstructed tables and the original decision.  Never writes to old runs.
"""
from __future__ import annotations
import json, math, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = Path("/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_ext/20261227T145320Z")
OLD_AN = RUN / "formal/analysis"
NEW_AN = RUN / "formal/analysis_sse_erratum_20261229"
PUB = ROOT / "docs/experiment_logs/research_v2_r2_ext_tables/sse_erratum_20261229"
OUT = Path(__file__).resolve().parent


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def key(r):
    return (r["condition"], r["metric"], r["comparison"], r["group"])


def main():
    res = {"schema": "research_v2_r2_5.A_erratum_verification/1", "run_id": "20261227T145320Z",
           "gate": {"command": ".venv/bin/python scripts/consistency_check.py --diff 3c14324", "exit_code": 0,
                    "status": "PASS", "tests_passed": 23, "tests_failed": 0, "tests_skipped": 0, "tests_expected": 23,
                    "tests_executed": 23, "record": "outputs/consistency/20261229T153248Z_6e4b1fa_PASS.json",
                    "record_sha256": "90b8aefcd6421cc7c71d9da0a776f016f4ffcf3170b046770ced10077660dbc8"},
           "bindings": {}}
    for name, rel in [("run_manifest", "formal/run_manifest.json"), ("score_summary", "formal/score/score_summary.json"),
                      ("records", "formal/score/records.jsonl"), ("lead0_records", "formal/score/lead0_records.jsonl"),
                      ("mechanism", "formal/score/mechanism.csv"), ("old_analysis_manifest", "formal/analysis/MANIFEST.json"),
                      ("prereg_input_lock", "prereg/input_lock.json"), ("prereg_table48", "prereg/table48.csv")]:
        p = RUN / rel
        res["bindings"][name] = {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size}
    sc = json.loads((RUN / "formal/score/score_summary.json").read_text())
    res["bindings"]["score_summary_declared_match"] = {
        "records": sc["records_sha256"] == res["bindings"]["records"]["sha256"],
        "lead0": sc["lead0_records_sha256"] == res["bindings"]["lead0_records"]["sha256"],
        "mechanism": sc["mechanism_sha256"] == res["bindings"]["mechanism"]["sha256"]}
    # date clusters (12 monthly clusters x4 phases, fixed schedule)
    import pandas as pd
    t48 = pd.read_csv(RUN / "prereg/table48.csv")
    clusters = sorted(t48["cluster"].unique().tolist())
    res["date_clusters"] = {"n_clusters": len(clusters), "n_cycles": len(t48), "phases_per_cluster": {str(int(c)): sorted(t48[t48.cluster == c].hour.tolist()) for c in clusters},
                            "table48_sha256": res["bindings"]["prereg_table48"]["sha256"]}
    # published erratum manifest
    erratum = json.loads((PUB / "MANIFEST.json").read_text())
    res["published_erratum"] = {"manifest_sha256": sha(PUB / "MANIFEST.json"), "source_sha_match": {},
                                "rows": erratum["rows"], "bootstrap_entries": erratum["bootstrap_entries"],
                                "mechanism_global_matches": erratum["mechanism_global_matches"]}
    for f in ("gains_by_lead.csv", "bootstrap_summary.json"):
        res["published_erratum"]["source_sha_match"][f] = sha(PUB / f) == erratum["files"][f]["sha256"]
    # gains table comparison
    old = pd.read_csv(PUB / "gains_by_lead.csv")
    new = pd.read_csv(NEW_AN / "gains_by_lead.csv")
    old_orig = pd.read_csv(OLD_AN / "gains_by_lead.csv")
    keys_ok = (len(new) == 2016 and new[key_cols()].drop_duplicates().shape[0] == 2016
               and set(map(key, new.to_dict("records"))) == set(map(key, old.to_dict("records"))))
    m = old.merge(new, on=list(key_cols()), suffixes=("_pub", "_new"))
    maxdiff = {}
    for c in old.columns:
        if c in key_cols():
            continue
        if c in ("rmse_aggregation", "sse_aggregation"):
            maxdiff[c] = {"mismatch_rows": int((m[c + "_pub"].astype(str) != m[c + "_new"].astype(str)).sum())}
            continue
        try:
            a = pd.to_numeric(m[c + "_pub"]); b = pd.to_numeric(m[c + "_new"])
        except Exception:
            maxdiff[c] = {"mismatch_rows": int((m[c + "_pub"].astype(str) != m[c + "_new"].astype(str)).sum())}
            continue
        d = np.abs(a.to_numpy(float) - b.to_numpy(float))
        maxdiff[c] = {"max_abs_diff": float(np.nanmax(d)), "max_rel_diff": float(np.nanmax(d / np.maximum(np.abs(a.to_numpy(float)), 1e-300)))}
    # per-seed SSE = D*RMSE^2 and joint = mean seed SSE/RMSE; and internal cross-check from records
    rec = {key(r): r for r in new.to_dict("records")}
    sse_checks = {"n_checked": 0, "max_rel_seed": 0.0, "max_rel_joint_sse": 0.0, "max_abs_joint_rmse": 0.0, "fail_keys": []}
    for k, r in rec.items():
        cond, metric, comp, grp = k
        if grp == "joint":
            continue
        den = float(r["den"]); rn = float(r["rmse_new_point"]); rr = float(r["rmse_ref_point"])
        for col, rmse in (("sse_new_point", rn), ("sse_ref_point", rr)):
            lhs = float(r[col]); rhs = den * rmse * rmse
            rel = abs(lhs - rhs) / max(abs(rhs), 1e-300)
            sse_checks["max_rel_seed"] = max(sse_checks["max_rel_seed"], rel); sse_checks["n_checked"] += 1
            if rel > 1e-10: sse_checks["fail_keys"].append([k, col, rel])
    for k, r in rec.items():
        cond, metric, comp, grp = k
        if grp != "joint": continue
        ka = (cond, metric, comp, "42"); kb = (cond, metric, comp, "43")
        for col in ("sse_new_point", "sse_ref_point"):
            lhs = float(r[col]); rhs = 0.5 * (float(rec[ka][col]) + float(rec[kb][col]))
            rel = abs(lhs - rhs) / max(abs(rhs), 1e-300)
            sse_checks["max_rel_joint_sse"] = max(sse_checks["max_rel_joint_sse"], rel); sse_checks["n_checked"] += 1
            if rel > 1e-10: sse_checks["fail_keys"].append([k, col, rel])
        for col in ("rmse_new_point", "rmse_ref_point"):
            lhs = float(r[col]); rhs = 0.5 * (float(rec[ka][col]) + float(rec[kb][col]))
            d = abs(lhs - rhs); sse_checks["max_abs_joint_rmse"] = max(sse_checks["max_abs_joint_rmse"], d)
            if d > 1e-12: sse_checks["fail_keys"].append([k, col, d])
    # direct cross-check from raw formal records: per seed SSE for T2M/J and named metrics
    sys.path.insert(0, str(ROOT / "src"))
    from offgrid_da.research_v2.r2 import stats as RS
    from offgrid_da.research_v2 import metrics as MT
    from offgrid_da.research_v2 import stats as ST
    from offgrid_da.research_v2.r2_ext import common as RX
    stats_d = ST.decade_stats(); weights = stats_d["weights"]; std = stats_d["std"]
    den_point = 48.0 * float(MT.DEN_UNIT)
    raw = [json.loads(l) for l in (RUN / "formal/score/records.jsonl").read_text().splitlines() if l.strip()]
    l0 = [json.loads(l) for l in (RUN / "formal/score/lead0_records.jsonl").read_text().splitlines() if l.strip()]
    by = {}
    ids = list(RX.FIXED_IDS); id_ix = {s: i for i, s in enumerate(ids)}
    for r in raw + l0:
        cond = r["lead"] if str(r["lead"]).startswith("0_") else str(r["lead_h"])
        arm = r["arm"]
        by.setdefault((cond, arm), {"sse": np.zeros((48, 82)), "ws": np.zeros(48)})["sse"][id_ix[r["sample_id"]]] = np.asarray(r["sse"], float)
        by.setdefault((cond, arm), {"sse": np.zeros((48, 82)), "ws": np.zeros(48)})["ws"][id_ix[r["sample_id"]]] = float(r["sse_extra"]["ws10"])
    raw_checks = {"n_checked": 0, "max_rel": 0.0, "fail_keys": []}
    def named(metric, arm, cond):
        d = by[(cond, arm)]
        s = d["sse"].sum(0); ws = float(d["ws"].sum())
        if metric == "J":
            num = float((s / std ** 2 * weights).sum())
        elif metric == "WS10":
            num = ws
        else:
            num = float(s[[MT.IDX[c] for c in RS.METRIC_CHANNELS[metric]]].sum())
        rmse = float(RS.metric_values_from_sums(metric, s, ws, den_point, weights, std))
        return num, rmse
    arm_map = {"BG": "BG", "NC": "NC", "META": "META", "REAL": "REAL"}
    for cond in ["0_archived", "0_native"] + [str(l) for l in (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72)]:
        for metric in ("Z500", "T850", "T2M", "WS10", "MSLP", "Q700", "WV850", "J"):
            for comp_txt, rk, nk in (("REAL_vs_META", "META", "REAL"), ("REAL_vs_NC", "NC", "REAL"), ("META_vs_NC", "NC", "META"),
                                     ("REAL_vs_BG", "BG", "REAL"), ("NC_vs_BG", "BG", "NC"), ("META_vs_BG", "BG", "META")):
                for grp in ("42", "43", "joint"):
                    key_ = (cond, metric, comp_txt, grp)
                    if key_ not in rec or grp == "joint": continue
                    s_ = grp
                    ra = rk if rk == "BG" else f"{rk}{s_}"; na = nk if nk == "BG" else f"{nk}{s_}"
                    sn, rn = named(metric, na, cond); sr, rr_ = named(metric, ra, cond)
                    row = rec[key_]
                    # compare raw SSE and RMSE (gap from original csv is rounding ~1e-12)
                    for lhs, rhs, tag in ((float(row["sse_new_point"]), sn, "sse_new"), (float(row["rmse_new_point"]), rn, "rmse_new")):
                        rel = abs(lhs - rhs) / max(abs(rhs), 1e-300)
                        raw_checks["max_rel"] = max(raw_checks["max_rel"], rel); raw_checks["n_checked"] += 1
                        if rel > 1e-10: raw_checks["fail_keys"].append([key_, tag, rel])
    # bootstrap comparison
    bpub = json.loads((PUB / "bootstrap_summary.json").read_text())["results"]
    bnew = json.loads((NEW_AN / "bootstrap_summary.json").read_text())["results"]
    bkeys_ok = set(bpub) == set(bnew) and len(bnew) == 2016
    bmax = {}
    for k in bpub:
        for f in ("point", "rmse_new", "rmse_ref", "rmse_abs_diff", "sse_diff"):
            d = abs(float(bpub[k][f]) - float(bnew[k][f]))
            bmax[f] = max(bmax.get(f, 0.0), d)
        for f in ("mean", "lo", "hi", "frac_le_0"):
            d = abs(float(bpub[k]["ci95"][f]) - float(bnew[k]["ci95"][f]))
            bmax["ci95_" + f] = max(bmax.get("ci95_" + f, 0.0), d)
        if bpub[k]["sse_aggregation"] != bnew[k]["sse_aggregation"]: bmax.setdefault("agg_mismatch", 0); bmax["agg_mismatch"] += 1
    # mechanism 224 reconciliation
    old_m = pd.read_csv(OLD_AN / "mechanism_selected_by_lead.csv")
    new_m = pd.read_csv(NEW_AN / "mechanism_selected_by_lead.csv")
    mdiff = {}
    if list(old_m.columns) == list(new_m.columns) and len(old_m) == len(new_m):
        for c in old_m.columns:
            if old_m[c].dtype.kind in "fi" and new_m[c].dtype.kind in "fi":
                mdiff[c] = float(np.nanmax(np.abs(old_m[c].to_numpy(float) - new_m[c].to_numpy(float))))
            else:
                mdiff[c] = int((old_m[c].astype(str) != new_m[c].astype(str)).sum())
    mech = {"n_global": 0, "matches": 0, "max_mse_diff": 0.0, "max_seed_sse_rel": 0.0, "fail_keys": [], "old_vs_new_max_abs": mdiff}
    for _, row in new_m[new_m.region == "global"].iterrows():
        comp = row["comparison"]; ref = comp.split("_vs_")[0]; seed = str(row["seed"])
        comp_key = "REAL_vs_" + ref[:-len(seed)]
        k = (str(row["lead_kind"]), str(row["component"]), comp_key, seed)
        if k not in rec:
            mech["fail_keys"].append([k, "missing_gain_key"]); continue
        r = rec[k]; den = float(r["den"])
        mech["n_global"] += 1
        if not math.isclose(den, float(row["den"]), rel_tol=1e-14):
            mech["fail_keys"].append([k, "den_mismatch"]); continue
        relr = abs(float(r["sse_new_point"]) - float(row["sse_real"])) / max(abs(float(row["sse_real"])), 1e-300)
        mech["max_seed_sse_rel"] = max(mech["max_seed_sse_rel"], relr)
        disc = abs(float(r["sse_diff_new_minus_ref"]) + float(row["sse_diff_actual"])) / den
        mech["max_mse_diff"] = max(mech["max_mse_diff"], disc)
        ok = (relr <= 1e-10 and abs(float(r["sse_ref_point"]) - float(row["sse_ref"])) / max(abs(float(row["sse_ref"])), 1e-300) <= 1e-10 and disc <= 1e-9)
        if ok: mech["matches"] += 1
        else: mech["fail_keys"].append([k, relr, disc])
    # decision comparison
    d_old = json.loads((OLD_AN / "decision.json").read_text()); d_new = json.loads((NEW_AN / "decision.json").read_text())
    dec = {"old_status": d_old.get("status"), "new_status": d_new.get("status"), "status_match": d_old.get("status") == d_new.get("status") == "R2EXT_COMPLETE",
           "complete_match": d_old.get("complete") == d_new.get("complete") == True,
           "gates_match": d_old.get("gates") == d_new.get("gates"),
           "gates": d_new.get("gates"), "advisory_match": d_old.get("advisory_only") == d_new.get("advisory_only"),
           "plan_ok_new": d_new.get("plan", {}).get("ok"), "n_rows_new": d_new.get("n_main_records"), "n_lead0_new": d_new.get("n_lead0_records")}
    # non-SSE fields unchanged vs original pre-erratum analysis
    old_orig_m = old_orig.merge(new, on=list(key_cols()), suffixes=("_orig", "_new"))
    nonsse = {}
    for c in old_orig.columns:
        if c in key_cols() or c in ("sse_new_point", "sse_ref_point", "sse_diff_new_minus_ref"):
            continue
        if c in ("rmse_aggregation",):
            nonsse[c] = int((old_orig_m[c + "_orig"].astype(str) != old_orig_m[c + "_new"].astype(str)).sum()); continue
        try:
            a = pd.to_numeric(old_orig_m[c + "_orig"]).to_numpy(float); b = pd.to_numeric(old_orig_m[c + "_new"]).to_numpy(float)
            nonsse[c] = float(np.nanmax(np.abs(a - b)))
        except Exception:
            nonsse[c] = int((old_orig_m[c + "_orig"].astype(str) != old_orig_m[c + "_new"].astype(str)).sum())
    ok = (keys_ok and len(new) == 2016 and all(v.get("mismatch_rows", 0) == 0 for v in maxdiff.values())
          and maxdiff["rmse_new_point"]["max_abs_diff"] <= 1e-9 and maxdiff["rmse_ref_point"]["max_abs_diff"] <= 1e-9
          and maxdiff["point_gain_pct"]["max_abs_diff"] <= 1e-9 and maxdiff["ci95_lo"]["max_abs_diff"] <= 1e-9
          and maxdiff["ci95_hi"]["max_abs_diff"] <= 1e-9 and maxdiff["sse_diff_new_minus_ref"]["max_abs_diff"] <= 1e-3
          and not sse_checks["fail_keys"] and not raw_checks["fail_keys"] and bkeys_ok
          and bmax["point"] <= 1e-12 and bmax["sse_diff"] <= 1e-3
          and mech["n_global"] == 224 and mech["matches"] == 224 and not mech["fail_keys"]
          and dec["status_match"] and dec["complete_match"] and dec["gates_match"] and dec["advisory_match"]
          and res["published_erratum"]["source_sha_match"] == {"gains_by_lead.csv": True, "bootstrap_summary.json": True}
          and all(res["bindings"]["score_summary_declared_match"].values())
          and all(v == 0 for c, v in nonsse.items() if isinstance(v, int)) and all(v <= 1e-12 for c, v in nonsse.items() if isinstance(v, float)))
    res.update({"ok": bool(ok), "gains": {"rows": len(new), "keys_ok": bool(keys_ok), "max_diff_vs_published": maxdiff},
                "sse_identity_checks": sse_checks, "raw_score_crosscheck": raw_checks,
                "bootstrap": {"keys_ok": bool(bkeys_ok), "n": len(bnew), "max_abs_diff_vs_published": bmax},
                "mechanism_224": mech, "decision": dec, "non_sse_unchanged_vs_old": nonsse})
    (OUT / "verification_result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"ok": res["ok"], "gains_rows": len(new), "keys_ok": bool(keys_ok),
                      "max_diff": {k: v for k, v in maxdiff.items() if v.get("max_abs_diff", 0) > 0},
                      "sse_fail": len(sse_checks["fail_keys"]), "raw_fail": len(raw_checks["fail_keys"]),
                      "mech_matches": mech["matches"], "bmax_nonzero": {k: v for k, v in bmax.items() if v},
                      "decision": dec["status_match"], "decision_gates": dec["gates_match"]}, indent=1))
    return 0 if ok else 1


def key_cols():
    return ["condition", "metric", "comparison", "group"]


if __name__ == "__main__":
    sys.exit(main())
