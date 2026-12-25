#!/usr/bin/env python
"""Launch a formal run under the scientific-consistency gate (AGENTS.md "Scientific Consistency Check" + "Long Jobs in tmux").

    python scripts/launch_guarded.py --id <experiment_id> [--gpu 2|3] [--record PATH|auto] -- <command ...>

Verifies a PASS consistency record against the CURRENT tree (``offgrid_da.consistency.guard.require_pass_record``: code
fingerprint, ledger sha, environment, frozen artefact sha256s, head ancestry; with ``--gpu`` also the targeted GPU integration
evidence when the record says ``gpu_code_touched`` — AGENTS.md GPU rule 4: debugging on the card needs no record, a formal GPU
launch needs the record plus its GPU evidence), prints one binding line for the run log, then ``exec``s the command.  Without a
valid record nothing is launched (exit 2) — this is the unbypassable form of the gate for entry points that do not call the guard
themselves.  ``--gpu`` pins ``CUDA_VISIBLE_DEVICES`` to 2 or 3 (AGENTS.md 2-GPU rule; 0 / 1 / all are refused).  Typical use inside tmux:

    tmux new-session -d -s <id> "python scripts/launch_guarded.py --id <id> --gpu 2 -- python scripts/train_x.py ... 2>&1 | tee <log>"

Trial / smoke / diagnostic runs — including GPU debugging on an idle GPU 2/3 — do not use this wrapper (they proceed unverified
but must be labelled "consistency unchecked").
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.consistency.guard import ConsistencyRecordError, require_pass_record  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default=None, help="experiment / session id (only for the binding line)")
    ap.add_argument("--gpu", choices=("2", "3"), default=None, help="pin CUDA_VISIBLE_DEVICES to GPU 2 or 3 (0 / 1 / all are never allowed)")
    ap.add_argument("--record", nargs="?", const="auto", default="auto", help="PASS record path (default: newest record valid for the current tree)")
    ap.add_argument("--dry-run", action="store_true", help="verify the record and print the binding line, but do not exec")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="-- <command ...>")
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd and not a.dry_run:
        ap.error("no command given after --")
    if a.gpu is None and os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "2", "3"):
        print(f"REFUSED: CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} — pin GPU 2 or 3 with --gpu (AGENTS.md 2-GPU rule)", file=sys.stderr); return 2
    try:
        rec = require_pass_record(None if a.record == "auto" else a.record, repo_root=ROOT, quiet=True, require_gpu_evidence=True if a.gpu is not None else None)
    except ConsistencyRecordError as e:
        print(f"REFUSED to launch: {e}", file=sys.stderr, flush=True); return 2
    env = dict(os.environ)
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = a.gpu
    line = (f"launch-guarded {datetime.now(timezone.utc).isoformat(timespec='seconds')} id={a.id} gpu={env.get('CUDA_VISIBLE_DEVICES') or 'unset'} "
            f"consistency: {rec['_record_path']} sha256 {rec['_record_sha256']} code {rec['code_fingerprint']} head {rec['git_head']} areas {rec.get('areas')} "
            f"gpu_evidence={[e.get('path') for e in rec.get('gpu_evidence') or []]} command: {cmd}")
    print(line, flush=True)
    if a.dry_run:
        return 0
    os.execvpe(cmd[0], cmd, env)                                                                   # replaces this process; the command's own guards still apply
    return 0


if __name__ == "__main__":
    sys.exit(main())
