#!/usr/bin/env python
"""Build the per-cycle views of ACARS / drifting buoys for the given years (plan §D1/D4).

  .venv/bin/python scripts/dataset_v1_views.py 2018 [2019 ...]      # only years whose canonical months are fully decoded
  (without arguments: all 2018–2022 — requires the decode to be complete; otherwise cycles of undecoded months would be mis-labelled
  archive_missing; use scripts/dataset_v1_raw.py status / canonical/summary.json first)
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from offgrid_da.dataset_v1 import views as V  # noqa: E402
from offgrid_da.dataset_v1.common import CANON, read_json  # noqa: E402

if __name__ == "__main__":
    years = tuple(int(y) for y in sys.argv[1:]) or (2018, 2019, 2020, 2021, 2022)
    workers = 24
    # guard: every canonical month of the requested years must be decoded (objects_ok == objects_expected)
    for s in ("aircar", "sfcshp"):
        for y in years:
            for mp in sorted((CANON / s / str(y)).glob("*/manifest.json")):
                m = read_json(mp)
                if m["objects_ok"] != m["objects_expected"] or m["errors"]:
                    raise SystemExit(f"canonical month not complete: {mp} ok {m['objects_ok']}/{m['objects_expected']} errors {len(m['errors'])}")
            inv = read_json(ROOT / "outputs/dataset_v1/raw/inventory.json")
            expected_months = {int(o["cycle"][4:6]) for o in inv["streams"][s]["years"][str(y)]["objects"]}
            have_months = {int(mp.parent.name) for mp in (CANON / s / str(y)).glob("*/manifest.json")}
            if not expected_months <= have_months:
                raise SystemExit(f"canonical year {y} of {s}: decoded months {sorted(have_months)} do not cover the archive months {sorted(expected_months)}")
    V.run(sources=("aircraft", "drifter"), years=years, workers=workers)
