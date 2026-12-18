#!/usr/bin/env python
"""Dataset V1 acceptance checks (plan §D6/D7).

  legacy   : (a) METAR H6 token reproduction on fixed cycles vs the frozen production cache (bitwise) and the frozen H6 checkpoint
             forward (GPU 2 by default); (b) reference adapters of the C0+ ACARS / drifter tokens on the C0+ design cycles
             (36 × 2020 + 2021-01-15) with the V1-vs-C0+ differences itemised; (c) different loading orders → identical sample and
             batch hashes.
  tests    : run the repository regression suite (pytest) and write audit/tests_summary.json.

  .venv/bin/python scripts/dataset_v1_checks.py legacy [--gpu 2]
  .venv/bin/python scripts/dataset_v1_checks.py tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from offgrid_da.dataset_v1.common import AUDIT, OUT, read_json, atomic_json, timestamp, git_head  # noqa: E402

H6_CYCLES = ["2018-01-05T00", "2018-06-15T12", "2019-03-25T18", "2020-01-05T00", "2020-07-25T06", "2021-01-15T00", "2021-01-15T12", "2022-03-22T00", "2022-12-31T18"]


def legacy(gpu: int | None):
    from offgrid_da.dataset_v1 import legacy_h6 as L, legacy_sources as LS
    from offgrid_da.obs_selection.b2 import validation_dates
    res = {"generated": timestamp(), "git_head": git_head(), "h6_token_checks": [], "forward": None, "source_adapter": []}
    for v in H6_CYCLES:
        try:
            res["h6_token_checks"].append(L.compare_with_cache(v))
        except Exception as e:  # noqa: BLE001
            res["h6_token_checks"].append({"valid": v, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    res["all_tokens_equal"] = all(r.get("all_equal") for r in res["h6_token_checks"])
    if gpu is not None and os.environ.get("CUDA_VISIBLE_DEVICES"):
        res["forward"] = [L.forward_check("2021-01-15T00", device="cuda:0"), L.forward_check("2020-01-05T00", device="cuda:0")]
    # C0+ reference adapters on the 36 design cycles of 2020 (corrected-read cache) + 2021-01-15 phases
    design = [r.cycle for _, r in validation_dates(2020).iterrows()] + ["2021-01-15T00", "2021-01-15T06", "2021-01-15T12", "2021-01-15T18"]
    rows = []
    for c in design:
        for s in ("aircraft", "drifter"):
            try:
                r = LS.compare_with_c0plus(s, c)
                r.pop("feature_diff", None); r.pop("c0plus_funnel_status", None); r.pop("v1_funnel_status", None)
                rows.append(r)
            except Exception as e:  # noqa: BLE001
                rows.append({"valid": c, "source": s, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    df = pd.DataFrame(rows); df.to_csv(AUDIT / "legacy_source_adapter_vs_c0plus.csv", index=False)
    ok = df.loc[df["c0plus_tokens"].notna()] if len(df) and "c0plus_tokens" in df else df.iloc[0:0]
    summ = {}
    for s in ("aircraft", "drifter"):
        g = ok.loc[ok.source == s] if len(ok) else ok
        if len(g):
            summ[s] = {"cycles": int(len(g)), "c0plus_tokens_median": float(g.c0plus_tokens.median()), "v1_closed_thinned_median": float(g.v1_closed_thinned_tokens.median()), "v1_open_thinned_median": float(g.v1_open_thinned_tokens.median()) if g.v1_open_thinned_tokens.notna().any() else None,
                       "matched_fraction_of_c0plus": float((g.matched_tokens / g.c0plus_tokens).median()), "matched_feature_exact_fraction": float((g.matched_feature_exact / g.matched_tokens.clip(lower=1)).median()),
                       "unmatched_c0plus_total": int(g.unmatched_c0plus.sum()), "v1_masked_platforms_median": float(g.v1_masked_platform_records.median())}
    res["source_adapter_summary"] = summ
    atomic_json(AUDIT / "legacy_h6_check.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "h6_token_checks"}, indent=1, default=str))
    print("token checks:", [(r["valid"], r.get("all_equal")) for r in res["h6_token_checks"]])


def order_check():
    """Same samples fetched in different orders and batches → identical content hashes (background, target, observations)."""
    import torch
    from offgrid_da.dataset_v1.dataset import OffgridDataset, collate_offgrid

    def h(d):
        m = hashlib.sha256()
        for k in ("background", "target", "background_normalized", "static"):
            if k in d:
                m.update(d[k].numpy().tobytes())
        for s in sorted(d["observations"]):
            r = d["observations"][s]
            for k in sorted(r):
                v = r[k]
                if isinstance(v, torch.Tensor):
                    m.update(np.ascontiguousarray(v.numpy()).tobytes())
                elif isinstance(v, dict):
                    for kk in sorted(v):
                        if isinstance(v[kk], torch.Tensor):
                            m.update(np.ascontiguousarray(v[kk].numpy()).tobytes())
        return m.hexdigest()
    ds = OffgridDataset(split="val", limit=12)
    a = [h(ds[i]) for i in range(12)]
    b = [h(ds[i]) for i in reversed(range(12))]
    c = [h(ds[i]) for i in (3, 0, 7, 7, 3)]
    batches = [h(collate_offgrid([ds[0], ds[1], ds[2]])), h(collate_offgrid([ds[0], ds[1], ds[2]])), h(collate_offgrid([ds[2], ds[1], ds[0]]))]
    out = {"generated": timestamp(), "git_head": git_head(), "sample_hashes_a": a, "reverse_order_equal": a == b[::-1], "random_order_repeat_equal": c[0] == c[4] and c[2] == c[3],          # indices (3, 0, 7, 7, 3): same index fetched twice
           "batch_repeat_equal": batches[0] == batches[1], "batch_order_changes_hash_expected": batches[0] != batches[2], "sample_ids": [ds.sample_id(i) for i in range(12)]}
    atomic_json(AUDIT / "order_check.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("sample_hashes_a", "sample_ids")}, indent=1))
    return out


def tests(mark: str = "not slow and not requires_gcs"):
    """Regression suite on CPU by default (GPU tests are skipped here and run explicitly on physical GPU 2 / 3)."""
    t0 = time.time()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "pytest", "tests", "-m", mark, "-q", "-p", "no:cacheprovider"]
    log = OUT / "logs" / "pytest_regression_dataset_v1.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    txt = log.read_text()
    import re
    m = re.search(r"(\d+) passed", txt); failed = re.search(r"(\d+) failed", txt); skipped = re.search(r"(\d+) skipped", txt); errs = re.search(r"(\d+) error", txt); deselected = re.search(r"(\d+) deselected", txt)
    out = {"generated": timestamp(), "git_head": git_head(), "command": " ".join(cmd[3:]), "returncode": rc, "passed": int(m.group(1)) if m else 0, "failed": int(failed.group(1)) if failed else 0,
           "skipped": int(skipped.group(1)) if skipped else 0, "errors": int(errs.group(1)) if errs else 0, "deselected": int(deselected.group(1)) if deselected else 0, "elapsed_seconds": round(time.time() - t0, 1), "log": str(log.relative_to(ROOT))}
    atomic_json(AUDIT / "tests_summary.json", out)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("legacy"); p.add_argument("--gpu", type=int, default=2); p.add_argument("--no-forward", action="store_true")
    sub.add_parser("tests"); sub.add_parser("order")
    a = ap.parse_args()
    if a.cmd == "legacy":
        if a.no_forward or not any(os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES",)):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        if a.no_forward:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        legacy(None if a.no_forward else a.gpu)
    elif a.cmd == "tests":
        tests()
    elif a.cmd == "order":
        order_check()
