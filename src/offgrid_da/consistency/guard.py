"""Launch-time verification of a consistency PASS record (AGENTS.md "Scientific Consistency Check", rule 3).

``require_pass_record`` re-derives everything a record claims and refuses (``PermissionError``) unless the record proves that
THIS code, THIS ledger, THIS environment and the present frozen data artefacts were what the gate verified:

  * schema / tool / status PASS, no findings, every static check ok;
  * pytest exited 0 and every collected test was executed exactly once and passed (0 failed / skipped / errors / missing);
  * ``code_fingerprint`` == the fingerprint of the current work tree (any edit after the record invalidates it);
  * ``ledger_sha256`` == the current ledger (a contract changed after the record → re-run the gate);
  * the record's ``git_head`` is HEAD or an ancestor of HEAD;
  * python / torch versions unchanged; every frozen artefact sha256 the record carries is unchanged (or absent on both sides).

Used by ``scripts/consistency_check.py --require-record``, ``scripts/launch_guarded.py`` and the formal (non-trial) paths of the
generic trainers.  Trial / smoke runs call ``label_unchecked`` instead: they proceed but are labelled, and may not be cited.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .ledger import REPO_ROOT, LedgerError, code_fingerprint, environment, git_head

RECORD_SCHEMA = "consistency_record/1"
TOOL = "scripts/consistency_check.py"


class ConsistencyRecordError(PermissionError):
    """The record does not prove what a formal launch must be able to rely on."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_ancestor(commit: str, repo_root: Path) -> bool:
    try:
        return subprocess.run(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", commit, "HEAD"], capture_output=True).returncode == 0
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - tooling failure
        return False


def check_record(rec: dict, record_path: Path | None, repo_root: Path = REPO_ROOT, require_gpu_evidence: bool | None = None) -> list[str]:
    """Every reason why ``rec`` cannot authorise a formal launch on the current tree (empty list = valid).

    ``require_gpu_evidence`` — True for a GPU launch: when the record says ``gpu_code_touched`` it must carry targeted pinned-GPU
    integration evidence (AGENTS.md GPU rule 4 / consistency rule 5); None / False → the evidence is only verified, not required."""
    problems: list[str] = []
    if not isinstance(rec, dict) or rec.get("schema") != RECORD_SCHEMA or rec.get("tool") != TOOL:
        return ["not a consistency record of scripts/consistency_check.py (schema / tool mismatch)"]
    if rec.get("tool_version", "") < "3":
        problems.append(f"record produced by tool version {rec.get('tool_version')!r} without collection-verified execution / fingerprint binding — re-run the gate")
    if rec.get("status") != "PASS":
        problems.append(f"status {rec.get('status')!r} is not PASS")
    if rec.get("findings"):
        problems.append(f"{len(rec['findings'])} finding(s) in the record")
    if not all(c.get("ok") for c in rec.get("static_checks", [])):
        problems.append("a static single-source check failed in the record")
    t = rec.get("tests") or {}
    if not t.get("ran") or t.get("returncode") != 0 or not t.get("passed") or any(t.get(k) for k in ("failed", "skipped", "errors", "missing", "unexpected", "duplicated")):
        problems.append(f"tests not fully verified: {({k: t.get(k) for k in ('ran', 'returncode', 'passed', 'failed', 'skipped', 'errors')})}")
    if not rec.get("changed_files"):
        problems.append("record covers no changed file")
    try:
        fp = code_fingerprint(repo_root)["sha256"]
    except LedgerError as e:  # pragma: no cover
        return problems + [f"code fingerprint unavailable: {e}"]
    if not rec.get("code_fingerprint"):
        problems.append("record carries no code fingerprint")
    elif rec["code_fingerprint"] != fp:
        problems.append(f"code changed since the record (record {rec['code_fingerprint'][:12]} ≠ current {fp[:12]}) — re-run the gate")
    ledger_rel = rec.get("ledger")
    if ledger_rel and (repo_root / ledger_rel).is_file() and _sha(repo_root / ledger_rel) != rec.get("ledger_sha256"):
        problems.append(f"ledger {ledger_rel} changed since the record — re-run the gate")
    head = rec.get("git_head") or ""
    if not head or not (head == git_head(repo_root) or _is_ancestor(head, repo_root)):
        problems.append(f"record head {head[:12]} is neither HEAD nor an ancestor of HEAD")
    env_now = environment(); env_rec = rec.get("environment") or {}
    for key in ("python", "torch"):
        if env_rec.get(key) != env_now.get(key):
            problems.append(f"{key} version differs from the record ({env_rec.get(key)!r} ≠ {env_now.get(key)!r})")
    for rel, sha in (rec.get("artefact_sha256") or {}).items():
        p = repo_root / rel; now = _sha(p) if p.is_file() else None
        if now != sha:
            problems.append(f"frozen artefact {rel} changed / appeared / vanished since the record")
    ev = rec.get("gpu_evidence") or []
    if require_gpu_evidence and rec.get("gpu_code_touched") and not ev:
        problems.append("GPU execution path changed but no GPU integration evidence is attached (AGENTS.md GPU rule 4 / consistency rule 5): run the targeted pinned-GPU check on an idle GPU 2/3 and pass --gpu-evidence")
    for e in ev:
        p = repo_root / str(e.get("path", "")); now = _sha(p) if p.is_file() else None
        if not e.get("sha256") or now != e.get("sha256"):
            problems.append(f"GPU evidence {e.get('path')} missing / changed / vanished since the record")
    _ = record_path
    return problems


def require_pass_record(path: str | Path | None = None, *, repo_root: Path = REPO_ROOT, quiet: bool = False, require_gpu_evidence: bool | None = None) -> dict:
    """Return the valid PASS record (with ``_record_path`` / ``_record_sha256``) or raise ``ConsistencyRecordError``.

    ``path``  — verify exactly that record file (fail-closed).
    ``None``  — the newest record under ``outputs/consistency/`` that is valid for the CURRENT tree; if none is, the error lists why
                every recent record was rejected.
    ``require_gpu_evidence`` — True for a GPU launch (see ``check_record``)."""
    root = Path(repo_root)
    cands = [root / path] if path else sorted((root / "outputs" / "consistency").glob("*.json"), key=lambda q: q.stat().st_mtime, reverse=True)
    if not cands:
        raise ConsistencyRecordError("no consistency record under outputs/consistency/ — run scripts/consistency_check.py --diff <base> first (AGENTS.md: FAIL / no record blocks the launch)")
    reasons: list[str] = []
    for p in cands:
        if not p.is_file():
            reasons.append(f"{p}: missing"); continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            reasons.append(f"{p}: unreadable ({e})"); continue
        problems = check_record(rec, p, root, require_gpu_evidence)
        if not problems:
            rec["_record_path"] = str(p.relative_to(root)) if p.is_relative_to(root) else str(p); rec["_record_sha256"] = _sha(p)
            if not quiet:
                print(f"consistency: {rec['_record_path']} sha256 {rec['_record_sha256']} code {rec['code_fingerprint'][:12]} head {rec['git_head'][:12]} areas {rec.get('areas')} "
                      f"gpu_evidence={len(rec.get('gpu_evidence') or [])}", flush=True)
            return rec
        reasons.append(f"{p.name}: " + "; ".join(problems))
    raise ConsistencyRecordError("no PASS consistency record valid for the current code / ledger / data — run scripts/consistency_check.py --diff <base> and launch again:\n  " + "\n  ".join(reasons[:6]))


def label_unchecked(what: str = "trial / smoke / diagnostic run") -> None:
    """Mark a run that proceeds without a verified record: it may not be cited as a result (AGENTS.md rule 3).  GPU debugging on an
    idle permitted card is such a run (AGENTS.md GPU rule 4: no CPU preflight before it)."""
    print(f"consistency: UNCHECKED ({what}) — not a formal run; numbers must be labelled 'consistency unchecked'", flush=True)


def enforce_formal_launch(record: str | Path | None = None, *, repo_root: Path = REPO_ROOT, what: str = "formal run", require_gpu_evidence: bool = False) -> dict:
    """One-liner for the formal path of a trainer / launcher: the record is required, its binding line is printed for the run log.
    GPU trainers pass ``require_gpu_evidence=True``."""
    try:
        return require_pass_record(record, repo_root=repo_root, require_gpu_evidence=True if require_gpu_evidence else None)
    except ConsistencyRecordError as e:
        print(f"REFUSED to launch {what}: {e}", file=sys.stderr, flush=True)
        raise SystemExit(2) from e


__all__ = ["ConsistencyRecordError", "check_record", "require_pass_record", "label_unchecked", "enforce_formal_launch"]
