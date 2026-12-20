"""CLI for the D3 pilot (wired into ``scripts/dataset_v2_cplus.py``)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import pilot as P
from .common import RUN_DIR, ROOT, atomic_json, timestamp, git_head, AIFS_VENV_PY, gpu_snapshot

PILOT_ROOT = RUN_DIR / "pilot"


def _gpu_uuid(index: int) -> str:
    for g in gpu_snapshot():
        if g["index"] == index:
            return g["uuid"]
    raise SystemExit(f"GPU {index} not found")


def add_parser(sub):
    p = sub.add_parser("pilot-stage"); p.add_argument("--name", required=True, choices=list(P.PILOTS)); p.set_defaults(fn=cmd_stage)
    p = sub.add_parser("pilot-download"); p.add_argument("--name", required=True, choices=list(P.PILOTS)); p.add_argument("--workers", type=int, default=2); p.set_defaults(fn=cmd_download)
    p = sub.add_parser("pilot-chain"); p.add_argument("--name", required=True, choices=list(P.PILOTS)); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_chain)
    p = sub.add_parser("pilot-compare"); p.add_argument("--name", required=True, choices=list(P.PILOTS)); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("pilot-profile"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_profile)
    p = sub.add_parser("pilot-summary"); p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("pilot-replay"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("pilot-old-years"); p.add_argument("--gpu", type=int, default=3, choices=(2, 3)); p.add_argument("--workers", type=int, default=2); p.add_argument("--only", default="y2008,y2012,y2017"); p.set_defaults(fn=cmd_old)


def cmd_stage(args):
    rec = P.stage(args.name, PILOT_ROOT); print(json.dumps({k: v for k, v in rec.items() if k != "linked"}, indent=1)); return rec


def cmd_download(args):
    out = P.download_frames(args.name, PILOT_ROOT, workers=args.workers); print(json.dumps(out, indent=1)); return out


def cmd_chain(args):
    out = P.run_chain(args.name, PILOT_ROOT, gpu_uuid=_gpu_uuid(args.gpu), gpu_index=args.gpu); print(json.dumps({k: v for k, v in out.items() if k != "cmd"}, indent=1)); return out


def cmd_compare(args):
    res = P.compare_pilot(args.name, PILOT_ROOT)
    print(json.dumps({k: v for k, v in res.items() if k != "cycles"}, indent=1))
    for c in res["cycles"]:
        print(json.dumps({k: v for k, v in c.items() if k not in ("per_channel", "structural")}))
    return res


def cmd_profile(args):
    """Stage profiler in the AIFS venv on the replay staging (2019011418 + 2019011500 → 2019-01-15T06)."""
    import os
    P.stage("replay_2019", PILOT_ROOT)
    uuid = _gpu_uuid(args.gpu); out = PILOT_ROOT / "stage_profile.json"
    cmd = [str(AIFS_VENV_PY), str(ROOT / "scripts/dataset_v2_cplus_stage_profile.py"), "--inputs", str(PILOT_ROOT / "replay_2019/inputs/2019"), "--out", str(out), "--stamps", "2019011418", "2019011500"]
    t0 = timestamp(); r = subprocess.run(cmd, cwd=str(ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid}, capture_output=True, text=True)
    log = PILOT_ROOT / "logs/stage_profile.log"; log.parent.mkdir(parents=True, exist_ok=True); log.write_text(f"### {t0} CUDA_VISIBLE_DEVICES={uuid}\n{r.stdout}\n{r.stderr}\n")
    if r.returncode != 0:
        print(r.stderr[-3000:]); raise SystemExit("stage profile failed")
    rec = json.loads(out.read_text()); rec["gpu_index_physical"] = args.gpu; rec["gpu_uuid"] = uuid; atomic_json(out, rec)
    P._ledger(PILOT_ROOT, "profile", "ok", gpu_seconds=rec["pass1_cold"]["total_s"] + rec["pass2_warm"]["total_s"] + rec["model_load_s"], gpu_index=args.gpu)
    print(json.dumps(rec, indent=1)); return rec


def cmd_summary(args):
    s = P.summarize(PILOT_ROOT); print(json.dumps({k: s[k] for k in ("budget", "comparisons")}, indent=1, default=str)); return s


def cmd_replay(args):
    P.stage("replay_2019", PILOT_ROOT); P.run_chain("replay_2019", PILOT_ROOT, gpu_uuid=_gpu_uuid(args.gpu), gpu_index=args.gpu)
    res = P.compare_pilot("replay_2019", PILOT_ROOT)
    print(json.dumps({k: v for k, v in res.items() if k != "cycles"}, indent=1)); return res


def cmd_old(args):
    names = [n for n in args.only.split(",") if n]
    for n in names:
        P.download_frames(n, PILOT_ROOT, workers=args.workers)
        P.run_chain(n, PILOT_ROOT, gpu_uuid=_gpu_uuid(args.gpu), gpu_index=args.gpu)
        P.compare_pilot(n, PILOT_ROOT)
    P.summarize(PILOT_ROOT); print("done", names)
