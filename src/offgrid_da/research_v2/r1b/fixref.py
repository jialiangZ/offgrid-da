"""R1b-fix (F0/F1) — reference loader for the PINNED original R1b model implementation.

The plan (docs/RESEARCH_V2_R1BFix_INNOVATION_UNIT_PLAN.md §6) allows a pinned copy of the original code as a read-only reference to prove
that META is bitwise reusable and that the old REAL (unit-mismatched innovation) differs from the fixed one.  The original
``src/offgrid_da/research_v2/r1b/model.py`` at commit ``f5a4d4c`` (the version the four R1b arms were trained with) is read from git
(``git show``), written to a temporary file outside the repository and imported as a sub-module of the r1b package so that its relative
imports resolve against the CURRENT common / data modules (no file is added to the package; nothing of the old run root is touched).
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

from . import common as X

PINNED = X.R1BFIX["pinned_old_model_commit"]
_MOD = None


def pinned_model_source(commit: str = PINNED) -> str:
    return subprocess.check_output(["git", "show", f"{commit}:src/offgrid_da/research_v2/r1b/model.py"], cwd=X.ROOT, text=True)


def load_pinned_model_module(commit: str = PINNED):
    """Import the pinned model.py as ``offgrid_da.research_v2.r1b.model_pinned_ref`` (cached per process)."""
    global _MOD
    if _MOD is not None and getattr(_MOD, "__pinned_commit__", None) == commit:
        return _MOD
    import hashlib
    src = pinned_model_source(commit)
    d = Path("/tmp/opencode") / "r1b_fix_pinned"; d.mkdir(parents=True, exist_ok=True)
    p = d / f"model_{commit[:12]}_{hashlib.sha256(src.encode()).hexdigest()[:8]}.py"; p.write_text(src)
    name = "offgrid_da.research_v2.r1b.model_pinned_ref"
    spec = importlib.util.spec_from_file_location(name, p); mod = importlib.util.module_from_spec(spec)
    if "offgrid_da.research_v2.r1b" not in sys.modules:                                                     # make the relative imports of the pinned module resolve
        import offgrid_da.research_v2.r1b  # noqa: F401
    spec.loader.exec_module(mod); mod.__pinned_commit__ = commit; mod.__pinned_source_sha256__ = hashlib.sha256(src.encode()).hexdigest()
    _MOD = mod
    return mod


def pinned_model_sha(commit: str = PINNED) -> str:
    import hashlib
    return hashlib.sha256(pinned_model_source(commit).encode()).hexdigest()
