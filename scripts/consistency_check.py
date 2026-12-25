#!/usr/bin/env python
"""Scientific-consistency gate of offgrid-da (project skill ``scientific-consistency-check``).

Maps the files changed since a git ref onto the areas of ``configs/consistency_ledger.yaml``, runs the CPU-only contract tests
of every touched area (plus the core area) together with the static single-source checks, and writes a record:

    outputs/consistency/<UTC>_<head7>.json      (sha256 printed; attach path + sha to the run record / preregistration)

    PASS  — static checks hold, the ledger is valid, every changed library file is mapped to an area, and every selected test
            ran and passed (a skipped test is NOT a pass: it is an unverified contract).
    FAIL  — anything else.  A formal training / evaluation / data build must not be launched on a FAIL record (AGENTS.md).

CPU only: the gate never reserves a GPU (``CUDA_VISIBLE_DEVICES=""`` for the pytest subprocess); GPU-only tests are not part of
the ledger.  ``--diff`` defaults to ``origin/main`` when that ref exists, else ``HEAD`` (uncommitted work); untracked files count
as changed.  Usage and the procedure around this gate: ``docs/SCIENTIFIC_CONSISTENCY_CHECK.md`` and
``.opencode/skills/scientific-consistency-check/SKILL.md``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.consistency import (  # noqa: E402
    DEFAULT_LEDGER_PATH, Ledger, LedgerError, changed_files, git_dirty, git_head, git_ls_files, git_untracked_files, load_ledger, map_changes,
    resolve_ref, run_static_checks, select_tests, validate_ledger_paths, validate_ledger_tests, gpu_regression_tests,
)

TOOL_VERSION = "2"                                                                                                                    # 2: GPU regression tests inside touched test files are deselected, not "skipped = unverified"
RECORD_SCHEMA = "consistency_record/1"
DEFAULT_OUT_DIR = ROOT / "outputs" / "consistency"
TMP_ROOT = Path("/tmp/opencode")


def _tmp_dir() -> Path:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="consistency_", dir=TMP_ROOT))


# ---------------------------------------------------------------------------------------------- pytest (CPU subprocess, JUnit)
def run_pytest(node_ids: list[str], timeout: int, junit_dir: Path) -> dict:
    """Run the node ids with the project interpreter on the CPU; returns counts plus every failure / skip with its reason."""
    junit = junit_dir / "pytest.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not slow and not requires_gcs", "--timeout", str(timeout), f"--junitxml={junit}", *node_ids]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    out = {"selected": node_ids, "passed": 0, "failed": 0, "skipped": 0, "errors": 0, "failures": [], "skips": [], "errors_detail": [], "seconds": round(time.time() - t0, 1),
           "returncode": proc.returncode, "command": cmd, "tail": "\n".join(proc.stdout.splitlines()[-40:])}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            node = _relink_node(f"{tc.get('classname', '').replace('.', '/')}.py::{tc.get('name', '')}", node_ids)
            if tc.find("failure") is not None:
                out["failed"] += 1; out["failures"].append({"node": node, "message": (tc.find("failure").get("message") or "")[:400]})
            elif tc.find("error") is not None:
                out["errors"] += 1; out["errors_detail"].append({"node": node, "message": (tc.find("error").get("message") or "")[:400]})
            elif tc.find("skipped") is not None:
                out["skipped"] += 1; out["skips"].append({"node": node, "reason": (tc.find("skipped").get("message") or "skipped")[:200]})
            else:
                out["passed"] += 1
    else:
        out["errors"] += 1; out["errors_detail"].append({"node": None, "message": f"pytest produced no JUnit file (rc={proc.returncode})", "tail": out["tail"]})
    return out


def _relink_node(junit_node: str, selected: list[str]) -> str:
    """JUnit classnames are dotted module paths; map back to the selected 'tests/file.py::name' ids (parametrised → base id)."""
    file_part, _, name = junit_node.partition("::")
    base = name.split("[", 1)[0]
    for cand in (f"{file_part}::{name}", f"{file_part}::{base}"):
        if cand in selected:
            return cand
    for sel in selected:
        if sel.endswith("::" + base) or sel.endswith("::" + name):
            return sel
    return junit_node


# ---------------------------------------------------------------------------------------------- the gate
def evaluate(ledger: Ledger, files: list[str], *, run_tests: bool = True, timeout: int = 300, junit_dir: Path | None = None, diff_ref: str = "",
             extra_areas: tuple[str, ...] = ()) -> dict:
    """Everything the gate knows about one set of changed files.  Pure w.r.t. the repository except for the pytest subprocess."""
    rec: dict = {"schema": RECORD_SCHEMA, "tool": "scripts/consistency_check.py", "tool_version": TOOL_VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "git_head": git_head(ROOT), "git_dirty_tracked": git_dirty(ROOT), "diff_ref": diff_ref, "changed_files": list(files), "ledger": str(ledger.path.relative_to(ROOT)),
                 "ledger_sha256": hashlib.sha256(ledger.path.read_bytes()).hexdigest(), "findings": [], "warnings": []}
    # 1. the ledger itself (tooling findings; WARNINGs are informational)
    try:
        lf = validate_ledger_tests(ledger, ROOT) + validate_ledger_paths(ledger, ROOT)
    except LedgerError as e:
        lf = [f"ledger invalid: {e}"]
    rec["ledger_findings"] = [f for f in lf if not f.startswith("WARNING")]
    rec["warnings"] += [f"ledger {f}" for f in lf if f.startswith("WARNING")]
    rec["findings"] += [f"ledger {f}" for f in rec["ledger_findings"]]
    # 2. static single-source checks
    rec["static_checks"] = [c.as_dict() for c in run_static_checks()]
    rec["findings"] += [f"static {c['id']}: {c['detail']}" for c in rec["static_checks"] if not c["ok"]]
    # 3. impact mapping (core area always; forced areas on request)
    impact = map_changes(ledger, files)
    areas = list(impact.areas)
    for aid in extra_areas:
        a = ledger.area(aid)
        if a is None:
            rec["findings"].append(f"unknown area {aid}")
        elif all(x.id != aid for x in areas):
            areas.append(a)
    rec["areas"] = [a.id for a in areas]; rec["unmapped_src"] = list(impact.unmapped_src); rec["unmapped_other"] = list(impact.unmapped_other)
    rec["touched_test_files"] = list(impact.touched_test_files)
    rec["gpu_regression_tests_in_touched_files"] = {f: list(gpu_regression_tests(ROOT / f)) for f in impact.touched_test_files if gpu_regression_tests(ROOT / f)}
    rec["warnings"] += [f"GPU regression test in a touched file (outside this CPU gate; run it pinned to GPU 2/3 per AGENTS.md and record it separately): {f}::{t}"
                        for f, ts in rec["gpu_regression_tests_in_touched_files"].items() for t in ts]
    rec["findings"] += [f"unmapped library file (add it to an area of {ledger.path.name}): {f}" for f in impact.unmapped_src]
    rec["warnings"] += [f"changed file not mapped to any area (map it if it defines data semantics): {f}" for f in impact.unmapped_other]
    # 4. the contract tests of every selected area + the changed test files
    ids = select_tests(ledger, impact)
    for a in areas:
        ids.extend(t for t in a.tests if t not in ids)
    rec["tests"] = {"selected": ids, "ran": False}
    if run_tests:
        rec["tests"] = run_pytest(ids, timeout, junit_dir or _tmp_dir()); rec["tests"]["ran"] = True
        t = rec["tests"]
        rec["findings"] += [f"test FAILED {x['node']}: {x['message']}" for x in t["failures"]]
        rec["findings"] += [f"test ERROR {x['node']}: {x['message']}" for x in t["errors_detail"]]
        rec["findings"] += [f"test SKIPPED (not verified) {x['node']}: {x['reason']}" for x in t["skips"]]
        if t["passed"] == 0:
            rec["findings"].append("no test passed")
    else:
        rec["tests"]["ran"] = False
    static_ok = all(c["ok"] for c in rec["static_checks"])
    if not run_tests:
        rec["status"] = "STATIC_PASS" if (not rec["findings"] and static_ok) else "FAIL"      # informational only — never sufficient to launch (see AGENTS.md)
    else:
        rec["status"] = "PASS" if (not rec["findings"] and static_ok and rec["tests"]["passed"] > 0) else "FAIL"
    rec["rules"] = {"pass": "static checks hold ∧ ledger valid ∧ no unmapped changed library file ∧ every selected test ran and passed (0 failed, 0 skipped, 0 errors)",
                    "skipped_is_not_pass": True, "gpu": "none reserved (CUDA_VISIBLE_DEVICES='' for the subprocess); GPU-only tests are refused by ledger validation"}
    return rec


def write_record(rec: dict, out: Path) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return hashlib.sha256(out.read_bytes()).hexdigest()


def audit(ledger: Ledger) -> int:
    """Informational coverage view: areas, tests, and library files no area claims (not a gate)."""
    lib = sorted(f for f in set(git_ls_files(ROOT)) | set(git_untracked_files(ROOT)) if f.startswith("src/offgrid_da/") and f.endswith(".py") and not f.endswith("__init__.py"))
    print(f"ledger {ledger.path.relative_to(ROOT)}  areas={len(ledger.areas)}")
    for a in ledger.areas:
        print(f"  {a.id:50s} invariants={len(a.invariants):2d} tests={len(a.tests):3d}  {a.title}")
    claimed = [f for f in lib if any(ledger.glob_matches(p, [f]) for a in ledger.areas for p in a.paths)]
    print(f"\nlibrary modules: {len(lib)}  mapped: {len(claimed)}  unmapped: {len(lib) - len(claimed)}")
    for f in lib:
        if f not in claimed:
            print(f"  unmapped: {f}")
    findings = validate_ledger_tests(ledger, ROOT) + validate_ledger_paths(ledger, ROOT)
    print("\n".join(["findings:"] + findings) if findings else "findings: none")
    return 0 if all(f.startswith("WARNING") for f in findings) else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diff", metavar="REF", default=None, help="git ref to compare against (default: origin/main if it exists, else HEAD); untracked files count as changed")
    ap.add_argument("--files", nargs="*", metavar="PATH", default=None, help="explicit changed files instead of a git diff (testing / manual use)")
    ap.add_argument("--area", action="append", default=[], metavar="ID", help="force additional area(s) to be checked")
    ap.add_argument("--out", default=None, metavar="PATH", help="record path (default outputs/consistency/<UTC>_<head7>.json)")
    ap.add_argument("--no-tests", action="store_true", help="static checks + mapping only (status STATIC_PASS is NOT a PASS)")
    ap.add_argument("--list", action="store_true", help="print the selected tests and exit without running them")
    ap.add_argument("--timeout", type=int, default=300, help="per-test timeout in seconds (default 300)")
    ap.add_argument("--audit", action="store_true", help="print the ledger coverage view (areas, tests, unmapped library modules) and exit")
    a = ap.parse_args(argv)
    try:
        ledger = load_ledger(DEFAULT_LEDGER_PATH)
    except LedgerError as e:
        print(f"FAIL  ledger: {e}"); return 1
    if a.audit:
        return audit(ledger)
    ref = resolve_ref(a.diff, ROOT)
    files = list(a.files) if a.files is not None else changed_files(ref, ROOT)
    if a.list:
        impact = map_changes(ledger, files)
        ids = select_tests(ledger, impact)
        for x in a.area:
            ar = ledger.area(x)
            if ar is None:
                print(f"FAIL  unknown area {x!r}"); return 1
            ids.extend(t for t in ar.tests if t not in ids)
        print("\n".join(ids)); return 0
    rec = evaluate(ledger, files, run_tests=not a.no_tests, timeout=a.timeout, diff_ref=ref, extra_areas=tuple(a.area))
    out = Path(a.out) if a.out else DEFAULT_OUT_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{rec['git_head'][:7]}.json"
    sha = write_record(rec, out)
    print(f"status {rec['status']}  diff={ref}  head={rec['git_head'][:12]}{' (dirty)' if rec['git_dirty_tracked'] else ''}  changed={len(files)}  areas={len(rec['areas'])}")
    for aid in rec["areas"]:
        print(f"  area {aid}")
    for c in rec["static_checks"]:
        print(f"  static {'PASS' if c['ok'] else 'FAIL'} {c['id']}: {c['detail'][:160]}")
    if rec["tests"].get("ran"):
        t = rec["tests"]; print(f"  tests passed={t['passed']} failed={t['failed']} skipped={t['skipped']} errors={t['errors']} seconds={t['seconds']}")
    for w in rec["warnings"]:
        if not w.startswith("ledger WARNING") or any(aid + "/" in w for aid in rec["areas"]):      # ledger data-availability notes only for selected areas
            print(f"  warning {w}")
    for f in rec["findings"]:
        print(f"  FINDING {f}")
    print(f"record {out}  sha256 {sha}")
    return 0 if rec["status"] == "PASS" else 1


__all__ = ["evaluate", "run_pytest", "write_record", "audit", "main"]
if __name__ == "__main__":
    sys.exit(main())
