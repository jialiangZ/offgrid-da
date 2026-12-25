"""Scientific-consistency contracts of offgrid-da (skill ``scientific-consistency-check``).

``configs/consistency_ledger.yaml`` maps each area of the pipeline to the contract it must preserve and the device-independent
tests that prove it.  ``ledger`` loads / validates that map, maps a diff onto areas and tests, and fingerprints the code;
``static_checks`` cross-checks constants declared in several modules (channels, levels, variable ids, grid, window / clamp, units);
``guard`` re-verifies a PASS record at launch time.  CLI: ``scripts/consistency_check.py``; tests:
``tests/test_consistency_contracts.py``.
"""
from .ledger import (CORE_AREA, DEFAULT_LEDGER_PATH, EVIDENCE_TYPES, Area, Impact, Invariant, Ledger, LedgerError, artefact_sha256, changed_files, code_fingerprint, environment,
                     git_dirty, git_head, git_ls_files, git_untracked_files, gpu_code_touched, gpu_regression_tests, load_ledger, map_changes, resolve_ref, select_tests,
                     test_decorations, test_names_in_file, validate_ledger_paths, validate_ledger_tests)
from .static_checks import CHECKS, Check, all_pass, run_static_checks

__all__ = ["CORE_AREA", "DEFAULT_LEDGER_PATH", "EVIDENCE_TYPES", "Area", "Impact", "Invariant", "Ledger", "LedgerError", "artefact_sha256", "changed_files", "code_fingerprint",
           "environment", "git_dirty", "git_head", "git_ls_files", "git_untracked_files", "gpu_code_touched", "gpu_regression_tests", "load_ledger", "map_changes", "resolve_ref",
           "select_tests", "test_decorations", "test_names_in_file", "validate_ledger_paths", "validate_ledger_tests", "CHECKS", "Check", "all_pass", "run_static_checks"]
