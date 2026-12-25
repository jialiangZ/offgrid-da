#!/usr/bin/env python
"""Scientific-consistency gate of offgrid-da (project skill ``scientific-consistency-check``).

Maps the files changed since a git ref onto the areas of ``configs/consistency_ledger.yaml``, runs the device-independent contract tests
of every touched area (plus the core area) together with the static single-source checks, and writes a record:

    outputs/consistency/<UTC>_<head7>.json      (sha256 printed; attach path + sha to the run record / preregistration)

    PASS        — static checks hold ∧ ledger valid ∧ every changed library / script / config file is mapped (or declared
                  non-compute) ∧ pytest exited 0 ∧ EVERY selected test was collected and executed exactly once and passed
                  (0 failed, 0 skipped, 0 errors, 0 missing).  A skipped test is NOT a pass: it is an unverified contract.
    FAIL        — anything else (every reason is a FINDING line).
    NO_CHANGES  — nothing differs from the ref (e.g. already pushed and compared with origin/main): NOT a PASS — run with
                  ``--diff <the commit before the change>`` so the change is actually covered.
    STATIC_PASS — ``--no-tests``: informational only, never sufficient to launch.

A PASS record is bound to the EFFECTIVE code (sha256 over every tracked / untracked file under src/, scripts/, configs/, tests/,
the skill and pyproject / lock file), to the environment (python / torch / numpy / pytest) and to the sha256 of the frozen data
manifests the ledger names.  ``--require-record [PATH|auto]`` verifies a record against the current tree at launch time
(used by ``scripts/launch_guarded.py`` and by trainers' formal paths); a record from another code state is refused.

Device policy (AGENTS.md GPU rule 4, 2026-12-26): GPU code is debugged on an idle GPU 2/3 only — never on the CPU.  This gate is a
device-independent formal regression that happens to run without a GPU; it is not a debugging stage, not a CPU preflight and never
a prerequisite for GPU diagnostics.  When the change touches the GPU execution path (``gpu_code_touched``), a FORMAL GPU launch
additionally needs targeted pinned-GPU integration evidence bound into the record (``--gpu-evidence PATH[:LABEL]``, verified
unchanged by ``--require-record --for-gpu-run`` / ``launch_guarded.py --gpu``).

The gate itself reserves no GPU (``CUDA_VISIBLE_DEVICES=""`` for the pytest subprocess); the ledger holds device-independent
regression tests and GPU regression tests inside a touched test file are reported, not run.  ``--diff`` defaults to ``origin/main``
when that ref exists, else ``HEAD``; untracked files count as changed.  Usage: ``docs/SCIENTIFIC_CONSISTENCY_CHECK.md``.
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
    DEFAULT_LEDGER_PATH, Ledger, LedgerError, artefact_sha256, changed_files, code_fingerprint, environment, git_dirty, git_head, git_ls_files, git_untracked_files, gpu_code_touched,
    gpu_regression_tests, load_ledger, map_changes, resolve_ref, run_static_checks, select_tests, validate_ledger_paths, validate_ledger_tests, test_decorations,
)
from offgrid_da.consistency.guard import require_pass_record  # noqa: E402

TOOL_VERSION = "3"                                                                                                   # 3: collection-verified execution, rc in PASS, fingerprint / env / artefact binding, NO_CHANGES, unmapped scripts = FAIL, --require-record
RECORD_SCHEMA = "consistency_record/1"
DEFAULT_OUT_DIR = ROOT / "outputs" / "consistency"
TMP_ROOT = Path("/tmp/opencode")
MARKER_FILTER = "not slow and not requires_gcs"


def _tmp_dir() -> Path:
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="consistency_", dir=TMP_ROOT))


# ---------------------------------------------------------------------------------------------- pytest (CPU subprocess, collection-verified)
def _pytest(args: list[str], timeout: int | None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    if timeout is not None:
        cmd += ["--timeout", str(timeout)]
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True)


def collect(node_ids: list[str]) -> tuple[list[str], list[str], int, str]:
    """(collected with the gate's marker filter, collected without it, returncode, tail).  The difference is what the filter deselects."""
    base = ["--collect-only", *node_ids]
    a = _pytest([*base, "-m", MARKER_FILTER], None); b = _pytest(base, None)
    ids = lambda out: sorted(l.strip() for l in out.splitlines() if "::" in l and not l.startswith(("=", " ")))  # noqa: E731
    return ids(a.stdout), ids(b.stdout), a.returncode, "\n".join(a.stdout.splitlines()[-15:]) + "\n" + a.stderr[-800:]


def _junit_node(tc) -> str:
    parts = tc.get("classname", "").split(".")
    file = f"{parts[0]}/{parts[1]}.py" if len(parts) >= 2 else (parts[0] + ".py" if parts and parts[0] else "")
    return "::".join([file, *parts[2:], tc.get("name", "")])


def _match(node: str, expected: list[str]) -> str | None:
    """The expected id a JUnit testcase corresponds to (exact, or by file basename + test name — absolute demo paths)."""
    if node in expected:
        return node
    f, _, name = node.partition("::"); base = Path(f).name
    for e in expected:
        ef, _, en = e.partition("::")
        if Path(ef).name == base and en == name:
            return e
    return None


def run_pytest(node_ids: list[str], timeout: int, junit_dir: Path) -> dict:
    """Run the node ids with the project interpreter without a GPU (device-independent regression only).  PASS-worthy only if pytest exits 0 and every test collected for this
    selection (with the gate's marker filter) was executed exactly once and passed."""
    out: dict = {"selected": node_ids, "passed": 0, "failed": 0, "skipped": 0, "errors": 0, "failures": [], "skips": [], "errors_detail": [], "ran": True}
    expected, unfiltered, collect_rc, collect_tail = collect(node_ids)
    out["expected"] = expected; out["expected_n"] = len(expected); out["deselected_by_marker_filter"] = sorted(set(unfiltered) - set(expected))
    out["collect_returncode"] = collect_rc
    if collect_rc != 0 or not expected:
        out["errors"] += 1; out["errors_detail"].append({"node": None, "message": f"collection failed (rc={collect_rc}) or nothing collected", "tail": collect_tail})
        return out
    junit = junit_dir / "pytest.xml"
    t0 = time.time()
    proc = _pytest(["-m", MARKER_FILTER, f"--junitxml={junit}", *node_ids], timeout)
    out["seconds"] = round(time.time() - t0, 1); out["returncode"] = proc.returncode; out["command"] = proc.args; out["tail"] = "\n".join(proc.stdout.splitlines()[-40:])
    executed: dict[str, int] = {}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            node = _junit_node(tc); key = _match(node, expected) or node; executed[key] = executed.get(key, 0) + 1
            if tc.find("failure") is not None:
                out["failed"] += 1; out["failures"].append({"node": key, "message": (tc.find("failure").get("message") or "")[:400]})
            elif tc.find("error") is not None:
                out["errors"] += 1; out["errors_detail"].append({"node": key, "message": (tc.find("error").get("message") or "")[:400]})
            elif tc.find("skipped") is not None:
                out["skipped"] += 1; out["skips"].append({"node": key, "reason": (tc.find("skipped").get("message") or "skipped")[:200]})
            else:
                out["passed"] += 1
    else:
        out["errors"] += 1; out["errors_detail"].append({"node": None, "message": f"pytest produced no JUnit file (rc={proc.returncode})", "tail": out["tail"]})
    out["executed_n"] = sum(executed.values())
    out["missing"] = sorted(e for e in expected if e not in executed)                                     # collected but never executed
    out["unexpected"] = sorted(k for k in executed if k not in expected)
    out["duplicated"] = sorted(k for k, n in executed.items() if n > 1)
    return out


# ---------------------------------------------------------------------------------------------- the gate
def _data_verified_by(ledger: Ledger, test_ids: list[str]) -> list[str]:
    """Ledger tests among the selection that load real artefacts (so their PASS means the present data was checked)."""
    out = []
    for t in test_ids:
        if "::" not in t:                                                                           # a whole touched test file: any data-dependent test inside
            f, name = t, None
        else:
            f, name = t.split("::", 1); name = name.split("[", 1)[0]
        if f.startswith("tests/") and (ROOT / f).is_file():
            deco = test_decorations(ROOT / f)
            if any(v[1] for k, v in deco.items() if name is None or k == name):
                out.append(t if name is not None else f"{f}::* (data-dependent tests inside)")
    return sorted(set(out))


def evaluate(ledger: Ledger, files: list[str], *, run_tests: bool = True, timeout: int = 300, junit_dir: Path | None = None, diff_ref: str = "",
             extra_areas: tuple[str, ...] = (), gpu_evidence: tuple[str, ...] = ()) -> dict:
    """Everything the gate knows about one set of changed files.  Pure w.r.t. the repository except for the pytest subprocess.
    ``gpu_evidence`` = targeted pinned-GPU integration results (``PATH[:LABEL]``) to bind alongside the formal PASS (AGENTS.md GPU
    rule 4 / consistency rule 5) when the change touches the GPU execution path."""
    fp = code_fingerprint(ROOT)
    rec: dict = {"schema": RECORD_SCHEMA, "tool": "scripts/consistency_check.py", "tool_version": TOOL_VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "git_head": git_head(ROOT), "git_dirty_tracked": git_dirty(ROOT), "diff_ref": diff_ref, "changed_files": list(files), "ledger": str(ledger.path.relative_to(ROOT)),
                 "ledger_sha256": hashlib.sha256(ledger.path.read_bytes()).hexdigest(), "code_fingerprint": fp["sha256"], "code_fingerprint_files": fp["files"], "code_fingerprint_scope": fp["scope"],
                 "environment": environment(), "gpu": "none reserved by the gate itself (CUDA_VISIBLE_DEVICES='' for the subprocess); targeted GPU evidence is attached, not run", "findings": [], "warnings": []}
    rec["artefact_sha256"] = artefact_sha256(ledger, ROOT)
    rec["warnings"] += [f"frozen artefact absent on this machine (not fingerprinted): {k}" for k, v in rec["artefact_sha256"].items() if v is None]
    rec["gpu_code_touched"] = gpu_code_touched(files)
    rec["gpu_evidence"] = []
    for spec in gpu_evidence:
        rel, _, label = spec.partition(":"); p = ROOT / rel
        if not p.is_file():
            rec["findings"].append(f"GPU evidence file missing: {rel}"); continue
        rec["gpu_evidence"].append({"path": rel, "label": label or None, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size})
    if rec["gpu_code_touched"] and not rec["gpu_evidence"]:
        rec["warnings"].append("GPU execution path changed and no --gpu-evidence attached: a FORMAL GPU launch will be refused until the targeted pinned-GPU results are attached (debugging on GPU 2/3 needs no record)")
    # 0. an empty diff verifies nothing about the change
    if not files:
        rec["status"] = "NO_CHANGES"; rec["areas"] = []; rec["static_checks"] = [c.as_dict() for c in run_static_checks()]; rec["tests"] = {"selected": [], "ran": False}
        rec["findings"].append(f"no file differs from {diff_ref!r} — nothing to verify; run with --diff <the commit before the change> (HEAD~N / plan SHA) so the change is covered")
        rec["rules"] = {"pass": "NO_CHANGES is never a PASS: the gate must see the change it verifies", "skipped_is_not_pass": True}
        return rec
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
    rec["non_compute_files"] = list(impact.non_compute); rec["infra_files"] = list(impact.infra); rec["touched_test_files"] = list(impact.touched_test_files)
    rec["gpu_regression_tests_in_touched_files"] = {f: list(gpu_regression_tests(ROOT / f)) for f in impact.touched_test_files if gpu_regression_tests(ROOT / f)}
    rec["warnings"] += [f"GPU regression test in a touched file (outside this CPU gate; run it pinned to GPU 2/3 per AGENTS.md and record it separately): {f}::{t}"
                        for f, ts in rec["gpu_regression_tests_in_touched_files"].items() for t in ts]
    rec["warnings"] += [f"test infrastructure / tooling file changed (no area claims it; the core set runs): {f}" for f in impact.infra]
    rec["findings"] += [f"unmapped library file (add it to an area of {ledger.path.name}): {f}" for f in impact.unmapped_src]
    rec["findings"] += [f"unmapped script / config file (the scorer identity bug was a script-level bug — map it to an area of {ledger.path.name}, or to 'non_compute' if it carries no data semantics): {f}" for f in impact.unmapped_other]
    # 4. the contract tests of every selected area + the changed test files
    ids = select_tests(ledger, impact)
    for a in areas:
        ids.extend(t for t in a.tests if t not in ids)
    rec["tests"] = {"selected": ids, "ran": False}
    if run_tests:
        rec["tests"] = run_pytest(ids, timeout, junit_dir or _tmp_dir())
        t = rec["tests"]
        rec["data_verified_by"] = _data_verified_by(ledger, t["selected"])
        rec["findings"] += [f"pytest exit code {t.get('returncode')} (0 = all selected tests passed)" for _ in [0] if t.get("returncode") != 0]
        rec["findings"] += [f"test FAILED {x['node']}: {x['message']}" for x in t["failures"]]
        rec["findings"] += [f"test ERROR {x['node']}: {x['message']}" for x in t["errors_detail"]]
        rec["findings"] += [f"test SKIPPED (not verified) {x['node']}: {x['reason']}" for x in t["skips"]]
        rec["findings"] += [f"test NOT EXECUTED (collected but never run) {e}" for e in t.get("missing", [])]
        rec["findings"] += [f"test executed although not selected {u}" for u in t.get("unexpected", [])]
        rec["findings"] += [f"test executed more than once {u}" for u in t.get("duplicated", [])]
        rec["findings"] += [f"ledger test deselected by the marker filter {d}" for d in t.get("deselected_by_marker_filter", []) if d in ids or any(d.startswith(i + "[") for i in ids)]
        if t["passed"] == 0:
            rec["findings"].append("no test passed")
    static_ok = all(c["ok"] for c in rec["static_checks"])
    if not run_tests:
        rec["status"] = "STATIC_PASS" if (not rec["findings"] and static_ok) else "FAIL"      # informational only — never sufficient to launch (see AGENTS.md)
    else:
        t = rec["tests"]
        rec["status"] = "PASS" if (not rec["findings"] and static_ok and t.get("returncode") == 0 and t["passed"] > 0 and not t.get("missing") and not t.get("unexpected")
                                   and t["failed"] == 0 and t["skipped"] == 0 and t["errors"] == 0) else "FAIL"
    rec["rules"] = {"pass": "static checks hold ∧ ledger valid ∧ every changed library / script / config file mapped (or non_compute) ∧ pytest rc 0 ∧ every collected test executed once and passed (0 failed, 0 skipped, 0 errors, 0 missing)",
                    "skipped_is_not_pass": True, "bound_to": "code_fingerprint (effective code), environment, ledger sha, artefact sha256s, git head, GPU evidence sha256s",
                    "gpu": "the gate reserves no GPU; the ledger holds device-independent regression tests; targeted GPU integration evidence (--gpu-evidence) is bound into the record and required for a FORMAL GPU launch when gpu_code_touched, never for debugging on the pinned card"}
    return rec


def write_record(rec: dict, out: Path) -> str:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return hashlib.sha256(out.read_bytes()).hexdigest()


def audit(ledger: Ledger) -> int:
    """Informational coverage view: areas, tests, and library / script files no area claims (not a gate)."""
    all_files = sorted(set(git_ls_files(ROOT)) | set(git_untracked_files(ROOT)))
    lib = [f for f in all_files if f.startswith("src/offgrid_da/") and f.endswith(".py") and not f.endswith("__init__.py")]
    scr = [f for f in all_files if f.startswith(("scripts/", "configs/"))]
    print(f"ledger {ledger.path.relative_to(ROOT)}  areas={len(ledger.areas)}  non_compute patterns={len(ledger.non_compute)}  artefacts={len(ledger.artefacts)}")
    for a in ledger.areas:
        print(f"  {a.id:50s} invariants={len(a.invariants):2d} tests={len(a.tests):3d}  {a.title}")
    def unmapped(files):
        return [f for f in files if not any(ledger.glob_matches(p, [f]) for a in ledger.areas for p in a.paths) and not ledger.is_non_compute(f)]
    ul, us = unmapped(lib), unmapped(scr)
    print(f"\nlibrary modules: {len(lib)}  unmapped: {len(ul)}\nscripts / configs: {len(scr)}  unmapped (FAIL when changed): {len(us)}")
    for f in ul + us:
        print(f"  unmapped: {f}")
    findings = validate_ledger_tests(ledger, ROOT) + validate_ledger_paths(ledger, ROOT)
    print("\n".join(["findings:"] + findings) if findings else "findings: none")
    return 0 if all(f.startswith("WARNING") for f in findings) and not ul and not us else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diff", metavar="REF", default=None, help="git ref to compare against (default: origin/main if it exists, else HEAD); untracked files count as changed")
    ap.add_argument("--files", nargs="*", metavar="PATH", default=None, help="explicit changed files instead of a git diff (testing / manual use)")
    ap.add_argument("--area", action="append", default=[], metavar="ID", help="force additional area(s) to be checked")
    ap.add_argument("--out", default=None, metavar="PATH", help="record path (default outputs/consistency/<UTC>_<head7>.json)")
    ap.add_argument("--no-tests", action="store_true", help="static checks + mapping only (status STATIC_PASS is NOT a PASS)")
    ap.add_argument("--list", action="store_true", help="print the selected tests and exit without running them")
    ap.add_argument("--timeout", type=int, default=300, help="per-test timeout in seconds (default 300)")
    ap.add_argument("--audit", action="store_true", help="print the ledger coverage view (areas, tests, unmapped library / script files) and exit")
    ap.add_argument("--require-record", nargs="?", const="auto", default=None, metavar="PATH|auto",
                    help="launch-time check instead of a gate run: verify the PASS record (auto = newest PASS record bound to the CURRENT code fingerprint); exit 0 / 1")
    ap.add_argument("--for-gpu-run", action="store_true", help="with --require-record: the launch is a GPU run → GPU integration evidence is required when the record says gpu_code_touched")
    ap.add_argument("--gpu-evidence", action="append", default=[], metavar="PATH[:LABEL]",
                    help="targeted pinned-GPU integration result (JUnit XML / JSON / log) to bind alongside the formal PASS; repeatable; required for a formal GPU launch when GPU code changed")
    a = ap.parse_args(argv)
    try:
        ledger = load_ledger(DEFAULT_LEDGER_PATH)
    except LedgerError as e:
        print(f"FAIL  ledger: {e}"); return 1
    if a.audit:
        return audit(ledger)
    if a.require_record is not None:
        try:
            rec = require_pass_record(None if a.require_record == "auto" else a.require_record, repo_root=ROOT, require_gpu_evidence=True if a.for_gpu_run else None)
        except PermissionError as e:
            print(f"FAIL  consistency record: {e}"); return 1
        print(f"PASS  consistency record {rec['_record_path']}  sha256 {rec['_record_sha256']}  head {rec['git_head'][:12]}  code {rec['code_fingerprint'][:12]}  areas {rec.get('areas')}  gpu_code_touched={bool(rec.get('gpu_code_touched'))}  gpu_evidence={len(rec.get('gpu_evidence') or [])}")
        return 0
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
        print(f"areas: {[ar.id for ar in impact.areas]}"); print(f"unmapped: src={list(impact.unmapped_src)} other={list(impact.unmapped_other)}"); print("\n".join(ids)); return 0
    rec = evaluate(ledger, files, run_tests=not a.no_tests, timeout=a.timeout, diff_ref=ref, extra_areas=tuple(a.area), gpu_evidence=tuple(a.gpu_evidence))
    out = Path(a.out) if a.out else DEFAULT_OUT_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{rec['git_head'][:7]}_{rec['status']}.json"
    sha = write_record(rec, out)
    print(f"status {rec['status']}  diff={ref}  head={rec['git_head'][:12]}{' (dirty)' if rec['git_dirty_tracked'] else ''}  changed={len(files)}  areas={len(rec.get('areas', []))}  code={rec['code_fingerprint'][:12]}  gpu_code_touched={bool(rec.get('gpu_code_touched'))}  gpu_evidence={len(rec.get('gpu_evidence', []))}")
    for aid in rec.get("areas", []):
        print(f"  area {aid}")
    for c in rec.get("static_checks", []):
        print(f"  static {'PASS' if c['ok'] else 'FAIL'} {c['id']}: {c['detail'][:160]}")
    if rec["tests"].get("ran"):
        t = rec["tests"]
        print(f"  tests passed={t['passed']} failed={t['failed']} skipped={t['skipped']} errors={t['errors']} expected={t['expected_n']} executed={t['executed_n']} missing={len(t.get('missing', []))} rc={t.get('returncode')} seconds={t['seconds']}")
    for w in rec["warnings"]:
        if not w.startswith("ledger WARNING") or any(aid + "/" in w for aid in rec.get("areas", [])):
            print(f"  warning {w}")
    for f in rec["findings"]:
        print(f"  FINDING {f}")
    print(f"record {out}  sha256 {sha}")
    return 0 if rec["status"] == "PASS" else 1


__all__ = ["evaluate", "run_pytest", "collect", "write_record", "audit", "main"]
if __name__ == "__main__":
    sys.exit(main())
