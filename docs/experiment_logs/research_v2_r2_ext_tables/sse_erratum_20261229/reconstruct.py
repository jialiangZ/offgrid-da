"""Read only the pinned published formal tables, reconstruct named SSE columns.

No model, raw score stream, target data or GPU access. Run from any directory;
outputs must be a new directory (default: beside this script, if not present).
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

SOURCE_COMMIT = "3c1432404a411f1d0f0ee62a865ebd6bff0789f7"
SOURCE_SHA = {
    "gains_by_lead.csv": "450e1ad0ae25391601e2f1cf0d2e02212779e98fb1d052f58b6d6f7858ae13e9",
    "bootstrap_summary.json": "3a8eaca09542685b728fd7cb56ca1398fae14554b886026c35fb971af7eddf09",
    "mechanism_selected_by_lead.csv": "d27b0c51ef1b36a7d53e7384541bf8da46b8c12f8921b05ca7c44785ac6ed00d",
}
FIELDS = ("sse_new_point", "sse_ref_point", "sse_diff_new_minus_ref")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def key(row):
    return tuple(row[c] for c in ("condition", "metric", "comparison", "group"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent / "formal")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    src, out = args.source.resolve(), args.out.resolve()
    if out == src or src in out.parents:
        raise ValueError("never write into the historical formal evidence root")
    if out.exists() and any((out / f).exists() for f in ("gains_by_lead.csv", "bootstrap_summary.json", "MANIFEST.json")):
        raise FileExistsError("refuse overwriting a versioned reconstruction")
    for f, expected in SOURCE_SHA.items():
        if sha(src / f) != expected:
            raise ValueError(f"source SHA mismatch: {f}")
    with (src / "gains_by_lead.csv").open(newline="") as f:
        reader = csv.DictReader(f); cols = list(reader.fieldnames); rows = list(reader)
    original = {key(r): dict(r) for r in rows}
    assert len(original) == len(rows) == 2016
    boot = json.loads((src / "bootstrap_summary.json").read_text())
    original_boot = json.loads((src / "bootstrap_summary.json").read_text())
    assert len(boot["results"]) == len(rows)
    pooled = {}
    for k, r in original.items():
        if k[-1] == "joint":
            continue
        assert k[-1] in ("42", "43")
        den = float(r["den"])
        rn, rr = float(r["rmse_new_point"]), float(r["rmse_ref_point"])
        assert den > 0 and min(rn, rr) >= 0 and all(map(math.isfinite, (den, rn, rr)))
        pooled[k] = (den * rn ** 2, den * rr ** 2)
    for row in rows:
        k = key(row); g = k[-1]
        if g == "joint":
            ka, kb = (*k[:-1], "42"), (*k[:-1], "43")
            assert float(original[ka]["den"]) == float(original[kb]["den"]) == float(row["den"])
            sn, sr = (0.5 * (pooled[ka][i] + pooled[kb][i]) for i in (0, 1))
        else:
            sn, sr = pooled[k]
        row.update(zip(FIELDS, (repr(sn), repr(sr), repr(sn - sr))))
        row["sse_aggregation"] = "mean_seed_metric_sse" if g == "joint" else "seed_metric_sse"
        b = boot["results"]["|".join(k)]
        assert (b["point"], b["rmse_new"], b["rmse_ref"]) == tuple(float(row[c]) for c in ("point_gain_pct", "rmse_new_point", "rmse_ref_point"))
        b["sse_diff"] = sn - sr
        b["sse_aggregation"] = row["sse_aggregation"]
        assert all(row[c] == original[k][c] for c in cols if c not in FIELDS)
        assert all(b[c] == v for c, v in original_boot["results"]["|".join(k)].items() if c != "sse_diff")
    # Independent witness: global T2M, Z500, MSLP, WV850 from paired mechanism
    # records. Original mechanism sign is reference minus REAL.
    by = {key(r): r for r in rows}
    matches = 0; max_mse_diff = 0.
    with (src / "mechanism_selected_by_lead.csv").open(newline="") as f:
        for m in csv.DictReader(f):
            if m["region"] != "global":
                continue
            ref = m["comparison"].split("_vs_")[0]
            seed = m["seed"]; comp = "REAL_vs_" + ref[:-len(seed)]
            r = by[(m["lead_kind"], m["component"], comp, seed)]
            den = float(r["den"])
            assert math.isclose(den, float(m["den"]), rel_tol=1e-14)
            assert math.isclose(float(r["sse_new_point"]), float(m["sse_real"]), rel_tol=1e-12, abs_tol=1e-10)
            assert math.isclose(float(r["sse_ref_point"]), float(m["sse_ref"]), rel_tol=1e-12, abs_tol=1e-10)
            discrepancy = abs(float(r["sse_diff_new_minus_ref"]) + float(m["sse_diff_actual"])) / den
            max_mse_diff = max(max_mse_diff, discrepancy)
            assert discrepancy <= 1e-9
            matches += 1
    assert matches == 224
    boot["erratum"] = {
        "date": "2026-12-29", "source_commit": SOURCE_COMMIT,
        "status": "RECONSTRUCTED_FROM_PUBLISHED_PER_SEED_RMSE",
        "definition": "Per seed D * RMSE_native^2; joint mean of seed numerators. J is effective weighted normalised SSE. Point/CI/RMSE unchanged; original git_head/code_sha256 identify the original bootstrap. Raw-score re-export requires server verification.",
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gains_by_lead.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols + ["sse_aggregation"], lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    (out / "bootstrap_summary.json").write_text(json.dumps(boot, indent=1, ensure_ascii=False) + "\n")
    manifest = {
        "schema": "research_v2.r2_ext.sse_erratum/1", "source_commit": SOURCE_COMMIT,
        "source_sha256": SOURCE_SHA, "status": "RECONSTRUCTED_FROM_PUBLISHED_PER_SEED_RMSE",
        "rows": len(rows), "bootstrap_entries": len(boot["results"]),
        "unchanged_non_sse_fields": True, "mechanism_global_matches": matches,
        "mechanism_max_mse_absolute_difference": max_mse_diff, "gpu_seconds": 0,
        "files": {f: {"sha256": sha(out / f), "bytes": (out / f).stat().st_size}
                  for f in ("gains_by_lead.csv", "bootstrap_summary.json")},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
