"""Scientific-consistency contracts of offgrid-da (project skill ``scientific-consistency-check``).

``configs/consistency_ledger.yaml`` maps every area of the computation pipeline to the contract it must preserve and to the
CPU-only tests that prove it; ``ledger`` loads / validates that map and maps a diff onto areas and tests; ``static_checks``
cross-checks the constants that several modules declare (channel order, variable ids, grid, window / clamp rules, units).
``scripts/consistency_check.py`` is the command-line gate; ``tests/test_consistency_contracts.py`` holds the synthetic contract tests.
"""
from .ledger import (CORE_AREA, DEFAULT_LEDGER_PATH, EVIDENCE_TYPES, Area, Impact, Invariant, Ledger, LedgerError, changed_files, git_dirty, git_head, git_ls_files, git_untracked_files,
                     load_ledger, map_changes, resolve_ref, select_tests, test_decorations, test_names_in_file, validate_ledger_paths, validate_ledger_tests, gpu_regression_tests)
from .static_checks import CHECKS, Check, all_pass, run_static_checks

__all__ = ["CORE_AREA", "DEFAULT_LEDGER_PATH", "EVIDENCE_TYPES", "Area", "Impact", "Invariant", "Ledger", "LedgerError", "changed_files", "git_dirty", "git_head", "git_ls_files",
           "git_untracked_files", "load_ledger", "map_changes", "resolve_ref", "select_tests", "test_decorations", "test_names_in_file", "validate_ledger_paths", "validate_ledger_tests",
           "CHECKS", "Check", "all_pass", "run_static_checks"]
