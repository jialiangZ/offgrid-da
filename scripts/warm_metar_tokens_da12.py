#!/usr/bin/env python3
"""Warm the five-variable METAR token cache of the da_12 (AIFS-background) line.

``MultivarMetarDataset`` builds one token file per cycle lazily on first use (train / val), and
``eval_independent_2022_da12.AIFSTestYearDataset`` does the same for the 2022 test year. This
script walks train 4384 + val 1460 + 2022 1460 cycles once so that training and evaluation never
wait on the network afterwards. It adds no new token logic: every file is produced by the frozen
functions the lazy path uses (``MultivarMetarDataset.observation_sample`` for train / val,
``TestYearDataset.observation_sample`` for 2022); only the scheduling is different.

The worker processes never open the ERA5 / AIFS background stores: the four attributes the token
path needs (METAR reader, observation scales, token signature, cache directory) are resolved once
in the parent. Raw hourly METAR parquet files land in the content-addressed ``outputs/cache`` as
usual.

Usage: .venv/bin/python scripts/warm_metar_tokens_da12.py [--workers N] [--limit N]
Prerequisites: outputs/single_da_12_aifs_background/backgrounds/manifest.json (assembled),
legacy sample cache complete (scripts/warmup_da_cache.py), and for 2022
experiments/aifs-background/data/bg_aifs_2022/manifest.json (scripts/make_bg2022_manifest.py).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

EXP = ROOT / "outputs/single_da_12_aifs_background"
BG2022 = ROOT / "experiments/aifs-background/data/bg_aifs_2022/manifest.json"

CTX = {}


def valid_times() -> dict[str, list[str]]:
    """Valid UTC stamps of the three groups, from the manifests the consumers index."""
    import pandas as pd

    assembled = json.loads((EXP / "backgrounds/manifest.json").read_text())
    if not assembled.get("complete"):
        raise SystemExit("assembled da_12 backgrounds are not complete; run assemble_aifs_backgrounds.py")
    split = {"train": [], "val": []}
    for row in assembled["samples"]:
        split["val" if row["valid_utc"].startswith("2021") else "train"].append(row["valid_utc"])
    rows = sorted((r for r in json.loads(BG2022.read_text())["samples"] if r["valid_utc"].startswith("2022")),
                  key=lambda r: r["valid_utc"])
    split["2022"] = [r["valid_utc"] for r in rows]
    expected = {"train": 4384, "val": 1460, "2022": 1460}
    for kind, n in expected.items():
        stamps = pd.DatetimeIndex(pd.to_datetime(split[kind], utc=True))
        want = pd.date_range(stamps[0], stamps[-1], freq="6h", tz="UTC")
        if len(stamps) != n or not stamps.equals(want):
            raise SystemExit(f"{kind}: {len(stamps)} stamps (expected {n}) or off-cadence: {stamps[0]}..{stamps[-1]}")
    return split


def token_context():
    """Resolve reader / scales / token signature / cache once (same objects the lazy path uses)."""
    from offgrid_da.data.multivar_dataset import MultivarMetarDataset

    val = MultivarMetarDataset(ROOT, "val", experiment=EXP)
    return {"metar_url": val.reader.base_url, "layout": val.reader.layout,
            "cache_dir": str(val.reader.cache_dir), "scales": val.scales,
            "token_signature": val.token_signature, "cache": str(val.cache)}


def initialize(ctx):
    import torch

    from offgrid_da.data.metar import MetarReader

    torch.set_num_threads(1)
    # The same attributes TestYearDataset reaches through ``self.mm`` and MultivarMetarDataset
    # through ``self``; nothing else of the datasets is touched by the token path.
    CTX["mm"] = SimpleNamespace(reader=MetarReader(ctx["metar_url"], ctx["layout"], ctx["cache_dir"]),
                                scales=ctx["scales"], token_signature=ctx["token_signature"],
                                cache=Path(ctx["cache"]))


def build(task):
    """Build one token sample through the frozen code path; returns (kind, valid, status)."""
    import pandas as pd

    from eval_independent_2022 import TestYearDataset
    from offgrid_da.data.multivar_dataset import MultivarMetarDataset

    kind, index, valid_utc = task
    valid = pd.Timestamp(valid_utc).tz_convert("UTC").tz_localize(None)
    target = CTX["mm"].cache / (valid.strftime("%Y%m%dT%H") + ".pt")
    if target.exists():
        return kind, valid_utc, "existing"
    shim = SimpleNamespace(mm=CTX["mm"], root=ROOT, cache=CTX["mm"].cache, reader=CTX["mm"].reader,
                           scales=CTX["mm"].scales, token_signature=CTX["mm"].token_signature,
                           valid_time=lambda i, v=valid: v)
    if kind == "2022":
        TestYearDataset.observation_sample(shim, valid)
    else:
        MultivarMetarDataset.observation_sample(shim, index)
    return kind, valid_utc, "built"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cycles of each group (smoke test)")
    ap.add_argument("--out", default=str(ROOT / "outputs/data_rebuild_1p5/tokens_summary.json"))
    args = ap.parse_args()

    ctx = token_context()
    groups = valid_times()
    todo = [(k, i, v) for k, stamps in groups.items() for i, v in enumerate(stamps[:args.limit] if args.limit else stamps)
            if not (Path(ctx["cache"]) / (v[:10].replace("-", "") + "T" + v[11:13] + ".pt")).exists()]
    cache = Path(ctx["cache"])
    existing = sum(len(s[:args.limit] if args.limit else s) for s in groups.values()) - len(todo)
    print(f"token cache {cache}\n{existing} already present, {len(todo)} to build, workers={args.workers}", flush=True)

    summary = {"cache": str(cache), "token_signature": ctx["token_signature"], "raw_cache": ctx["cache_dir"],
               "built": {}, "existing": existing, "complete": True}
    t0 = time.time()
    done = 0
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(ctx,)) as pool:
            futures = [pool.submit(build, t) for t in todo]
            for f in as_completed(futures):
                kind, valid, status = f.result()
                summary["built"][kind] = summary["built"].get(kind, 0) + 1
                done += 1
                if done % 200 == 0:
                    print(f"{done}/{len(todo)} ({done / (time.time() - t0) * 3600:.0f}/h)", flush=True)
    missing = [v for stamps in groups.values() for v in (stamps[:args.limit] if args.limit else stamps)
               if not (cache / (v[:10].replace("-", "") + "T" + v[11:13] + ".pt")).exists()]
    summary.update(missing=len(missing), complete=not missing,
                   elapsed_s=round(time.time() - t0, 1), groups={k: len(v) for k, v in groups.items()})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    if missing:
        raise SystemExit(f"{len(missing)} token samples missing, first {missing[:3]}")
    print("TOKENS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
