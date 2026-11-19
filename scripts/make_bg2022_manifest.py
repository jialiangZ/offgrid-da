#!/usr/bin/env python3
"""Build an eval-ready manifest for data/bg_aifs_2022 (state_*.npz shards).

Same row schema as the assembled single_da_12 manifests so that
eval_independent_2022_da12.TestYearDataset can consume either source.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments/aifs-background/data/bg_aifs_2022"
OUT = SRC / "manifest.json"

ref = json.loads((ROOT / "outputs/single_da_12_aifs_background/backgrounds/manifest.json").read_text())
rows = []
for f in sorted(SRC.glob("state_*.npz")):
    stamp = f.name.split(".")[0].replace("state_", "")
    init = np.datetime64(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}", "s") - np.timedelta64(6, "h")
    rows.append({
        "valid_utc": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:00:00Z",
        "init_utc": np.datetime_as_string(init, unit="s") + "Z",
        "file": f.name,
        "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        "device": "aifs", "precision": "float32",
    })
rows.sort(key=lambda r: r["valid_utc"])
n2022 = [r for r in rows if r["valid_utc"].startswith("2022")]
expected = list(np.arange(np.datetime64("2022-01-01T00", "s"), np.datetime64("2023-01-01T00", "s"),
                          np.timedelta64(6, "h")).astype("datetime64[s]").astype(str))
missing = sorted(set(expected) - {r["valid_utc"][:19] for r in n2022})
assert not missing, f"missing 2022 stamps: {missing[:5]}"
meta = {k: ref[k] for k in ("checkpoint_sha256", "config_sha256", "statistics_sha256", "scope", "downscale",
                            "channel_names", "surface_variables", "level_variables", "pressure_hpa", "surface_units")}
meta.update({"samples": rows, "n_samples": len(rows), "complete": True,
             "note": "independent test-year 2022 backgrounds; built by make_bg2022_manifest.py"})
OUT.write_text(json.dumps(meta, indent=1) + "\n")
print(f"manifest: {len(rows)} rows ({len(n2022)} in 2022, plus "
      f"{len(rows) - len(n2022)} prev-year tail), complete=True")
