"""CLI for D5.3 (wired into ``scripts/dataset_v2_plan_e.py``): the dedicated 2023 preparation entry.  It requires an explicit
``--i-accept-prep-only`` and refuses to run once ``prep2023/SEALED.json`` exists."""
from __future__ import annotations

import json
import os
import re
import signal
from pathlib import Path

from . import common as C
from . import prep2023 as P

STEPS = ("backgrounds", "era5", "metar", "nnja", "tables")


def add_parser(sub):
    p = sub.add_parser("prep2023", help="D5.3: isolated preparation of 2023 (materials only; scoring sealed)")
    p.add_argument("--i-accept-prep-only", action="store_true", help="acknowledge: no error metrics, no innovations, no model outputs, no ranking, no selection")
    p.add_argument("--step", default="all", choices=STEPS + ("all",)); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("seal2023", help="D5.3: close the preparation entry (fresh seal only; verified transaction)"); p.set_defaults(fn=cmd_seal)
    p = sub.add_parser("closeout2023", help="D5.3b: metadata-only corrective closeout (dry-run by default; original seal kept)"); p.add_argument("--apply", action="store_true"); p.add_argument("--plan-commit", default=None)
    p.add_argument("--regression", default=None); p.add_argument("--negative-tests", default=None); p.add_argument("--audit", default=None); p.set_defaults(fn=cmd_closeout)
    p = sub.add_parser("status2023", help="D5.3: what exists under prep2023/"); p.set_defaults(fn=cmd_status)


def _summary(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("files", "samples", "months", "contract_vs_2022", "problems")}


def _terminate(signum, frame):
    """SIGTERM / SIGHUP → SystemExit so that the ``finally`` block of ``cmd_prep`` still closes the temporary authorisation."""
    raise SystemExit(f"prep2023 terminated by signal {signum}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0); return True
    except ProcessLookupError:
        return False
    except PermissionError:                                                           # a process of another user: alive
        return True


def claim_open(step: str) -> dict:
    """Write the temporary authorisation marker (single instance).  Refuses while another live invocation holds it; a marker left behind by a
    process that died before its ``finally`` ran (SIGHUP / SIGTERM without a handler, tmux session killed) is removed as stale and recorded."""
    mp = P.P23 / "OPEN"; stale = None
    if mp.exists():
        text = mp.read_text(errors="replace"); m = re.search(r"pid=(\d+)", text); pid = int(m.group(1)) if m else None
        if pid is not None and pid != os.getpid() and _pid_alive(pid):
            raise PermissionError(f"another prep2023 invocation holds the temporary authorisation (pid {pid}: {text.strip()[:120]})")
        mp.unlink(); stale = text.strip()[:200]
        C.ledger_add("note", stage="D5.3-stale-OPEN-removed", marker=stale, reason="holder pid not running (terminated before its finally block)")
    mp.write_text(f"{C.timestamp()} pid={os.getpid()} steps={step} root={C.RUN_DIR.resolve()}\n")      # the permit checks holder / root / age
    return {"stale_removed": stale}


def cmd_prep(args):
    if not args.i_accept_prep_only:
        raise SystemExit("refusing: pass --i-accept-prep-only (materials only; scoring stays sealed)")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _terminate)                                # a terminated invocation must still close the entry (AGENTS: authorisation closes on pause / kill)
    from . import release as REL, stats_freeze as SF
    REL.require_ready("prep2023")                                   # D5.3 opens only after D4.2 READY_FOR_D5 …
    st = SF.all_published()
    if not SF.nc_ready():                                                                           # terminal only: a provisional / pending NC_READY never opens D5.3
        raise SystemExit("refusing: D5.3 requires a terminal NC_READY (D5.2 freeze, reload verified) first")
    if P.sealed():
        raise PermissionError("prep2023 is SEALED — the preparation entry is closed (default sealing)")
    C.ensure_run_root(create=False); C.require_not_blocked()
    claim_open(args.step)                                           # temporary authorisation, closed below on any exit
    P.require_open()
    try:
        return _prep_steps(args)
    finally:
        (P.P23 / "OPEN").unlink(missing_ok=True); C.ledger_add("note", stage="D5.3-entry-closed", sealed=P.sealed())


def _prep_steps(args):
    steps = STEPS if args.step == "all" else (args.step,)
    out = {}
    for st in steps:
        t = C.timestamp()
        if st == "backgrounds":
            out["backgrounds"] = _summary(P.backgrounds(args.gpu))
        elif st == "era5":
            out["era5"] = _summary(P.era5_identity())
        elif st == "metar":
            f = P.metar_fetch(args.workers); out["metar"] = {"fetch": _summary(f), "view": _summary(P.metar_view(args.workers))}
        elif st == "nnja":
            P.nnja_inventory(); d = P.nnja_download(args.workers); dec = P.nnja_decode(args.workers); vw = P.nnja_views(args.workers)
            out["nnja"] = {"download": _summary(d), "decode": dec, "views": {k: _summary(v) for k, v in vw.items()}}
        elif st == "tables":
            out["tables"] = P.tables()
        C.ledger_add("note", stage=f"D5.3-{st}", step=st, started=t)
        print(json.dumps({st: out[st if st in out else list(out)[-1]]}, indent=1, default=C._json_default)[:3000], flush=True)
    return out


def cmd_seal(args):
    C.ensure_run_root(create=False)
    if P.sealed() or P.current_pointer().exists():
        raise SystemExit("refusing: prep2023 is already SEALED — a certificate is never overwritten, re-issued or deleted (corrections: `closeout2023`)")
    if not (P.P23 / "tables/summary_2023.json").exists():
        raise SystemExit("tables missing — run `prep2023 --step tables` first")
    d = P.seal(); print(json.dumps({k: v for k, v in d.items() if k not in ("files", "numbers")}, indent=1)); return d


def cmd_closeout(args):
    """Metadata-only corrective closeout: dry-run by default; ``--apply`` publishes the successor certificate + atomic CURRENT pointer.
    Never opens numerics, never creates / removes OPEN or SEALED."""
    C.ensure_run_root(create=False); C.require_not_blocked()
    d = P.closeout(args.plan_commit, apply=args.apply, regression_json=Path(args.regression) if args.regression else None, negative_json=Path(args.negative_tests) if args.negative_tests else None, audit_json=Path(args.audit) if args.audit else None)
    print(json.dumps(d, indent=1, default=C._json_default)); return d


def cmd_status(args):
    C.ensure_run_root(create=False)
    st = {"sealed": P.sealed(), "backgrounds_manifest": (P.P23 / "backgrounds_manifest.json").exists(), "era5_identity": (P.P23 / "era5_identity.json").exists(),
          "metar_cache_partitions": len(list(P.METAR_CACHE.iterdir())) if P.METAR_CACHE.exists() else 0, "metar_view_manifest": (P.V1ROOT / "cycles/metar/manifest.json").exists(),
          "nnja_objects": sum(1 for _ in P.NNJA_RAW.glob("*/*/*/*.nr")) if P.NNJA_RAW.exists() else 0, "canonical_summary": (P.V1ROOT / "canonical/summary.json").exists(),
          "aircraft_view_manifest": (P.V1ROOT / "cycles/aircraft/manifest.json").exists(), "drifter_view_manifest": (P.V1ROOT / "cycles/drifter/manifest.json").exists(), "tables": (P.P23 / "tables/summary_2023.json").exists()}
    print(json.dumps(st, indent=1)); return st
