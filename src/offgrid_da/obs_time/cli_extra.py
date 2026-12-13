"""Additional sub-commands of scripts/obs_time_pilot.py (registered by ``register``): audit-metar, audit-nnja-listing,
audit-radiosonde, build-sample, smoke, summarize.  Kept separate so the entry script stays readable."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .common import OUT, ROOT, atomic_json, read_jsonl, timestamp, git_head


def register(sub):
    p = sub.add_parser("audit-metar", help="METAR hourly-history availability for the 32 pilot cycles (W=1/3/6/12/24 h)")
    p.add_argument("--windows", default="1,3,6,12,24"); p.add_argument("--cycles", default="all", help="'all' (32) or 'first' (1)")
    p.add_argument("--latency", type=int, default=30); p.add_argument("--allow-download", action="store_true", help="fetch missing hourly parquet partitions (public GCS)")
    p.add_argument("--download-budget-mib", type=float, default=256.0); p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_audit_metar)
    p = sub.add_parser("audit-nnja-listing", help="S3 inventory of NNJA conv files 2018-2022 (listing only)")
    p.add_argument("--years", default="2018,2019,2020,2021,2022"); p.set_defaults(fn=cmd_audit_nnja_listing)
    p = sub.add_parser("audit-radiosonde", help="receipt/launch-time and level-coverage audit from decoded NNJA adpupa + IGRA samples")
    p.add_argument("--decoded", default=str(OUT / "radiosonde/decoded")); p.add_argument("--igra", default=str(OUT / "radiosonde/igra"))
    p.set_defaults(fn=cmd_audit_radiosonde)
    p = sub.add_parser("build-sample", help="build L6/H6 (+R) samples for the pilot cycles")
    p.add_argument("--cycles", default="all"); p.add_argument("--window", type=int, default=6); p.add_argument("--with-radiosonde", action="store_true")
    p.add_argument("--allow-download", action="store_true"); p.set_defaults(fn=cmd_build_sample)
    p = sub.add_parser("smoke", help="forward/backward smoke of M1/L6/H6/M1+R/H6+R on real pilot samples (+synthetic radiosonde fallback)")
    p.add_argument("--gpu", type=int, default=2); p.add_argument("--scale", default="tiny"); p.add_argument("--steps", type=int, default=3)
    p.add_argument("--arms", default="M1,L6,H6,M1R,H6R"); p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("summarize", help="regenerate outputs/obs_time_pilot/summary/*.md")
    p.set_defaults(fn=cmd_summarize)


def _cycles(arg):
    from .common import pilot_cycles
    c = pilot_cycles()
    return c[:1] if arg == "first" else c


# ----------------------------------------------------------------------------------------------
def cmd_audit_metar(a):
    from . import metar_timeline as mt
    cycles = _cycles(a.cycles); windows = [int(x) for x in a.windows.split(",")]
    res = mt.audit_cycles(cycles, windows, latency_min=a.latency, allow_download=a.allow_download, download_budget_mib=a.download_budget_mib)
    out = Path(a.out) if a.out else OUT / "metar_history"
    mt.write_audit(res, out, latency_min=a.latency, allow_download=a.allow_download)
    mt.print_audit(res)


def cmd_audit_nnja_listing(a):
    from . import radiosonde as rs
    years = [int(y) for y in a.years.split(",")]
    inv = rs.nnja_inventory(years)
    out = OUT / "radiosonde"; out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "nnja_inventory_2018_2022.json", {"generated": timestamp(), "git_head": git_head(), "bucket": "s3://noaa-reanalyses-pds", "years": years, **inv})
    for stream in ("adpupa", "prepbufr", "adpsfc"):
        print(f"== {inv['streams'][stream]['prefix']}")
        for y in years:
            s = inv["streams"][stream]["years"].get(str(y))
            if s is None:
                print(f"  {y}: (not listed)"); continue
            miss = s["expected_cycles"] - s["cycles_present"]
            print(f"  {y}: files {s['n_files']}  cycles present {s['cycles_present']}/{s['expected_cycles']} (missing {miss})  bytes {s['bytes']/2**30:.2f} GiB  median file {s['median_bytes']/2**20:.2f} MiB")
    print("written", out / "nnja_inventory_2018_2022.json")


def cmd_audit_radiosonde(a):
    from . import radiosonde as rs
    res = rs.audit(Path(a.decoded), igra_dir=Path(a.igra) if Path(a.igra).exists() else None)
    out = OUT / "radiosonde"; out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "radiosonde_audit.json", res)
    rs.write_audit_markdown(res, out / "radiosonde_audit.md")
    rs.print_audit(res)


def cmd_build_sample(a):
    from . import sample_builder as sb
    res = sb.build(_cycles(a.cycles), window_h=a.window, with_radiosonde=a.with_radiosonde, allow_download=a.allow_download)
    print(json.dumps(res, indent=1, default=str)[:4000])


def cmd_smoke(a):
    from . import smoke as sm
    res = sm.run(scale=a.scale, arms=a.arms.split(","), steps=a.steps, gpu=a.gpu)
    print(json.dumps(res, indent=1, default=str)[:6000])


def cmd_summarize(a):
    from . import reporting as rp
    rp.summarize()
