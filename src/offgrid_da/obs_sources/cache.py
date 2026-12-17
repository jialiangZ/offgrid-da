"""Per-cycle token cache for the additional sources (plan §C0): ``outputs/obs_selection_h6/c0/cache/<source>/<signature>/<YYYYMMDDTHH>.pt``.

Cycle availability comes from what B2 actually downloaded and decoded (no new download in C0): ACARS = the 36-date design of
2018, 2019, 2020 (108 cycles) + 2021-01-15 four phases; drifters = the same design for 2020 (36) + the fit subset 2018–2019 (24)
+ 2021-01-15 00Z.  Each file stores the token block (features / mask / locations / platform ids / obs minutes), the funnel
(raw → positioned → in-window → strict → QC → dedup → thinning → tokens, every rejection reason counted), the raw BUFR sha256s
(from the B2 / round-1 download ledgers) and the signature.  A cycle whose raw object does not exist in NNJA gets a cache file
with ``status="archive_missing"`` (0 tokens) so that the loader can distinguish real emptiness from archive gaps.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from pathlib import Path

import pandas as pd

from .common import (C0_DIR, CACHE_ROOT, SOURCES, LAYOUTS, NUMERIC_DIMS, WIND_MASK_DIMS, source_signature, cache_path, empty_token_block, sha256_files, WINDOW_H)
from ..obs_selection.common import OUT as SELECTION_OUT, atomic_json, timestamp, git_head
from ..obs_selection.b2 import B2_DIR, validation_dates
from ..obs_selection.c0plus import DECODED as C0PLUS_DECODED

DECODED_B2 = B2_DIR / "decoded"
DECODED_R1 = SELECTION_OUT / "decoded"
# decoded NNJA rows available locally: round-1 + B2 (same-name files of the design cycles) + C0+ adjacent files (t−6h of every 2020 design
# cycle, 2021-01-14/16 boundaries, recovery sample).  All inputs are recorded in the cache signature (``params.decoded_inputs``).
ACARS_PARQUETS = [DECODED_B2 / "aircar_b2val_reports.parquet", DECODED_B2 / "aircar_b2fit_reports.parquet", DECODED_B2 / "aircar_d15_reports.parquet", DECODED_R1 / "aircar_d15_reports.parquet"] + sorted(C0PLUS_DECODED.glob("aircar_*_reports.parquet"))
DRIFTER_PARQUETS = [DECODED_B2 / "sfcshp_b2_reports.parquet", DECODED_B2 / "S1_sfcshp_d15_reports.parquet", DECODED_R1 / "S1_sfcshp_d15_reports.parquet"] + sorted(C0PLUS_DECODED.glob("sfcshp_*_reports.parquet"))

PARAMS = {"aircraft": None, "drifter": None}   # None -> DEFAULT_PARAMS of the source module (resolved at build time)


def fit_cycles():
    out = []
    for y in (2018, 2019):
        for _, r in validation_dates(y).iterrows():
            if (r.month_idx + r.day_idx) % 3 == 0:
                out.append(r.cycle)
    return out


def available_cycles(source: str) -> list[pd.Timestamp]:
    """Cycles with a decoded NNJA object on disk (B2 real samples)."""
    paths = ACARS_PARQUETS if source == "aircraft" else DRIFTER_PARQUETS
    out = set()
    for p in paths:
        if p.exists():
            for f in pd.read_parquet(p, columns=["file"]).file.unique():
                m = re.search(r"(\d{8})\.t(\d{2})z", f)
                if m:
                    out.add(pd.Timestamp(f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]} {m.group(2)}:00"))
    return sorted(out)


def plan_cycles(source: str) -> list[pd.Timestamp]:
    """Cycles the cache is built for: the cycles that exist for BOTH sources (so B0/A/D/AD share the same sample set) plus the
    2021-01-15 pilot phases when available for that source."""
    both = sorted(set(available_cycles("aircraft")) & set(available_cycles("drifter")))
    pilot = [pd.Timestamp(f"2021-01-15T{h:02d}") for h in (0, 6, 12, 18)]
    have = set(available_cycles(source))
    return sorted(set(both) | {c for c in pilot if c in have})


def _ledger_sha():
    out = {}
    for led in (SELECTION_OUT / "download_ledger.json", B2_DIR / "download_ledger.json"):
        if led.exists():
            for f in json.loads(led.read_text())["files"]:
                out[Path(f["key"]).name] = f.get("sha256")
    return out


def resolved_params(source: str, params: dict | None = None) -> dict:
    """Default parameters of the source + the list of decoded input files present locally (so the cache signature is tied to its inputs)."""
    from . import aircraft, drifter
    mod = aircraft if source == "aircraft" else drifter
    paths = ACARS_PARQUETS if source == "aircraft" else DRIFTER_PARQUETS
    return {**getattr(mod, "DEFAULT_PARAMS"), **(params or {}), "decoded_inputs": [p.name for p in paths if p.exists()]}


def build(source: str, cycles=None, params: dict | None = None, workers: int = 1) -> dict:
    from . import aircraft, drifter
    mod = aircraft if source == "aircraft" else drifter
    params = resolved_params(source, params)
    sig = source_signature(source, params)
    paths = ACARS_PARQUETS if source == "aircraft" else DRIFTER_PARQUETS
    frames = [pd.read_parquet(p) for p in paths if p.exists()]
    df = pd.concat(frames, ignore_index=True) if frames else None
    sha = _ledger_sha()
    cycles = plan_cycles(source) if cycles is None else [pd.Timestamp(c) for c in cycles]
    t0 = time.time(); rows = []
    for valid in cycles:
        path = cache_path(source, sig, valid)
        if path.exists():
            rows.append({"valid": valid.isoformat(), "status": "cached"}); continue
        block, funnel = mod.build_cycle(valid, df, params)
        raw_names = funnel.get("files") or [f"gdas.{valid.strftime('%Y%m%d')}.t{valid.hour:02d}z." + ("aircar.bufr_d.nr" if source == "aircraft" else "sfcshp.bufr_d.nr")]
        sample = {**block, "valid_time": valid, "source": source, "signature": sig, "funnel": funnel, "raw_sha256": {n: sha.get(n) for n in raw_names},
                  "layout": LAYOUTS[source], "numeric_dims": NUMERIC_DIMS[source], "wind_mask_dims": WIND_MASK_DIMS[source], "window_h": WINDOW_H}
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=path.name, dir=path.parent)
        with os.fdopen(fd, "wb") as f:
            import torch
            torch.save(sample, f)
        os.replace(name, path)
        rows.append({"valid": valid.isoformat(), "status": funnel["status"], "n_raw": funnel.get("n_raw", 0), "n_tokens": int(block["mask"].sum()),
                     "n_platforms": funnel.get("n_platforms", 0), "bytes": path.stat().st_size, "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(), "funnel": funnel})
    built = [r for r in rows if r["status"] != "cached"]
    man = {"generated": timestamp(), "git_head": git_head(), "source": source, "signature": sig, "params": params, "layout": LAYOUTS[source], "numeric_dims": NUMERIC_DIMS[source],
           "wind_mask_dims": WIND_MASK_DIMS[source], "decoded_inputs": [str(p) for p in paths if p.exists()], "cycles": len(rows), "built": len(built),
           "status_counts": {s: int(sum(1 for r in rows if r["status"] == s)) for s in sorted({r["status"] for r in rows})},
           "bytes": int(sum(r.get("bytes", 0) for r in built)), "elapsed_seconds": round(time.time() - t0, 1), "cycles_detail": rows}
    atomic_json(CACHE_ROOT / source / sig / "manifest.json", man)
    return man


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else "all"
    for s in (SOURCES if src == "all" else (src,)):
        m = build(s)
        print(s, {k: v for k, v in m.items() if k not in ("cycles_detail", "decoded_inputs")})
