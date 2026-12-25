"""Scientific-consistency ledger: the machine-readable map from code paths to the contracts they must preserve.

The ledger (``configs/consistency_ledger.yaml``) lists *areas* of the research computation pipeline.  Each area states the
mathematical / physical contract its code must preserve (units, domain — physical or normalised — shape, dim order, identity,
denominator …), the library / script paths that implement it, and the device-independent regression tests that prove the contract with an independent
reference or analytic known-answer case AND a counter-example (or an invariance oracle).

This module only loads / validates the ledger and maps a set of changed files onto areas and tests.  It never runs code of the
pipeline itself and never touches a GPU.  ``scripts/consistency_check.py`` is the command-line entry point; the skill
``.opencode/skills/scientific-consistency-check/`` describes the procedure around it.
"""
from __future__ import annotations

import ast
import fnmatch
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]          # src/offgrid_da/consistency/ledger.py → repo root
DEFAULT_LEDGER_PATH = REPO_ROOT / "configs" / "consistency_ledger.yaml"
SCHEMA = "consistency_ledger/1"
# the four kinds of evidence a contract test may provide (see the skill): a second, independent implementation or an analytic
# known-answer case prove the implementation; a counter-example (the plausible wrong formula / layout must FAIL the same tolerance)
# or an invariance oracle (identity / control arm / permutation) proves the test is not vacuous.
EVIDENCE_TYPES = ("reference", "analytic", "counter_example", "invariance")
CORE_AREA = "core.layout_and_single_source"            # always checked, whatever the diff touched
SRC_PREFIX = "src/offgrid_da/"


class LedgerError(ValueError):
    """The ledger itself is malformed (not a scientific finding, a tooling failure)."""


@dataclass(frozen=True)
class Invariant:
    id: str
    statement: str
    tests: tuple[str, ...]
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Area:
    id: str
    title: str
    paths: tuple[str, ...]
    invariants: tuple[Invariant, ...] = field(default_factory=tuple)

    @property
    def tests(self) -> tuple[str, ...]:
        out: list[str] = []
        for inv in self.invariants:
            out.extend(t for t in inv.tests if t not in out)
        return tuple(out)


@dataclass(frozen=True)
class Ledger:
    path: Path
    areas: tuple[Area, ...]
    non_compute: tuple[str, ...] = ()            # path patterns that carry no data semantics (unmapped changes there are informational only)
    artefacts: tuple[str, ...] = ()               # frozen data manifests / release files whose sha256 a PASS record carries (when present)

    def area(self, area_id: str) -> Area | None:
        return next((a for a in self.areas if a.id == area_id), None)

    def glob_matches(self, pattern: str, rel_files: list[str]) -> list[str]:
        pat = pattern.rstrip("/")
        if pat.endswith("/**"):
            head = pat[:-3]
            return [f for f in rel_files if f.startswith(head + "/")]
        return [f for f in rel_files if fnmatch.fnmatchcase(f, pat)]

    def is_non_compute(self, rel: str) -> bool:
        return any(self.glob_matches(p, [rel]) for p in self.non_compute)


# ---------------------------------------------------------------------------------------------- loading / validation
def _require_str_list(obj, key: str, where: str) -> list[str]:
    v = obj.get(key)
    if not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v):
        raise LedgerError(f"{where}: '{key}' must be a non-empty list of strings")
    return [x.strip() for x in v]


def parse_ledger(doc: dict, path: Path) -> Ledger:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise LedgerError(f"{path}: 'schema' must be {SCHEMA!r}")
    raw_areas = doc.get("areas")
    if not isinstance(raw_areas, list) or not raw_areas:
        raise LedgerError(f"{path}: 'areas' must be a non-empty list")
    areas: list[Area] = []
    seen_areas: set[str] = set()
    seen_inv: set[str] = set()
    for i, a in enumerate(raw_areas):
        where = f"{path.name} areas[{i}]"
        if not isinstance(a, dict):
            raise LedgerError(f"{where}: must be a mapping")
        aid = a.get("id")
        if not isinstance(aid, str) or not aid.strip():
            raise LedgerError(f"{where}: 'id' must be a non-empty string")
        aid = aid.strip()
        if aid in seen_areas:
            raise LedgerError(f"{where}: duplicate area id {aid!r}")
        seen_areas.add(aid)
        title = a.get("title")
        if not isinstance(title, str) or not title.strip():
            raise LedgerError(f"{where}: 'title' must be a string")
        paths = _require_str_list(a, "paths", where)
        raw_inv = a.get("invariants")
        if not isinstance(raw_inv, list) or not raw_inv:
            raise LedgerError(f"{where}: 'invariants' must be a non-empty list")
        invs: list[Invariant] = []
        for j, iv in enumerate(raw_inv):
            iwhere = f"{where} invariants[{j}]"
            if not isinstance(iv, dict):
                raise LedgerError(f"{iwhere}: must be a mapping")
            iid = iv.get("id")
            if not isinstance(iid, str) or not iid.strip():
                raise LedgerError(f"{iwhere}: 'id' must be a non-empty string")
            iid = iid.strip()
            if iid in seen_inv:
                raise LedgerError(f"{iwhere}: duplicate invariant id {iid!r}")
            seen_inv.add(iid)
            statement = iv.get("statement")
            if not isinstance(statement, str) or not statement.strip():
                raise LedgerError(f"{iwhere}: 'statement' (the mathematical contract) must be a string")
            tests = _require_str_list(iv, "tests", iwhere)
            for t in tests:
                if "::" not in t or not t.startswith("tests/"):
                    raise LedgerError(f"{iwhere}: test {t!r} must be a node id 'tests/<file>.py::<name>'")
            ev = iv.get("evidence", [])
            if not isinstance(ev, list) or any(e not in EVIDENCE_TYPES for e in ev):
                raise LedgerError(f"{iwhere}: 'evidence' entries must be among {EVIDENCE_TYPES}")
            if not ({"reference", "analytic"} & set(ev)):
                raise LedgerError(f"{iwhere}: an invariant needs a 'reference' or 'analytic' evidence entry (what proves it)")
            if not ({"counter_example", "invariance"} & set(ev)):
                raise LedgerError(f"{iwhere}: an invariant needs a 'counter_example' or 'invariance' evidence entry (what makes the test non-vacuous)")
            invs.append(Invariant(iid, statement.strip(), tuple(tests), tuple(ev)))
        areas.append(Area(aid, title.strip(), tuple(paths), tuple(invs)))
    non_compute = doc.get("non_compute", [])
    if not isinstance(non_compute, list) or not all(isinstance(x, str) and x.strip() for x in non_compute):
        raise LedgerError(f"{path}: 'non_compute' must be a list of path patterns")
    artefacts = doc.get("artefacts", [])
    if not isinstance(artefacts, list) or not all(isinstance(x, str) and x.strip() for x in artefacts):
        raise LedgerError(f"{path}: 'artefacts' must be a list of paths")
    led = Ledger(path, tuple(areas), tuple(x.strip() for x in non_compute), tuple(x.strip() for x in artefacts))
    if led.area(CORE_AREA) is None:
        raise LedgerError(f"{path}: the core area {CORE_AREA!r} is required (it is always checked)")
    return led


def load_ledger(path: Path | str | None = None) -> Ledger:
    p = Path(path) if path else DEFAULT_LEDGER_PATH
    if not p.is_file():
        raise LedgerError(f"ledger not found: {p}")
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:  # pragma: no cover - tooling failure
        raise LedgerError(f"{p}: not valid YAML: {e}") from e
    return parse_ledger(doc, p)


# ---------------------------------------------------------------------------------------------- test discovery (AST, no import)
def test_names_in_file(test_file: Path) -> set[str]:
    """Top-level ``test_*`` function names (parametrised tests share the base name) — found by AST, so nothing is imported."""
    try:
        tree = ast.parse(test_file.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as e:
        raise LedgerError(f"cannot read test file {test_file}: {e}") from e
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name.startswith("test_"):
                    names.add(f"{node.name}::{sub.name}")
    return names


def _split_node_id(node_id: str) -> tuple[str, str]:
    file_part, _, name = node_id.partition("::")
    name = name.split("[", 1)[0]
    return file_part, name


def test_decorations(test_file: Path) -> dict[str, tuple[bool, bool, bool]]:
    """{test name: (needs CUDA, depends on an artefact path, deselected by the gate's marker filter)} from the decorators' source text
    (``cuda`` / ``.exists()`` / ``.is_file()`` / ``slow`` / ``requires_gcs``), following module-level marker aliases such as
    ``requires_data = pytest.mark.skipif(not (...).exists(), ...)`` and the module-level ``pytestmark``."""
    try:
        src = test_file.read_text(encoding="utf-8"); tree = ast.parse(src)
    except (OSError, SyntaxError) as e:
        raise LedgerError(f"cannot read test file {test_file}: {e}") from e
    aliases = {node.targets[0].id: ast.get_source_segment(src, node.value) or "" for node in tree.body
               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and "skipif" in (ast.get_source_segment(src, node.value) or "")}
    module_marks = " ".join(ast.get_source_segment(src, n.value) or "" for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "pytestmark")
    out: dict[str, tuple[bool, bool, bool]] = {}

    def flags(text: str) -> tuple[bool, bool, bool]:
        for name, alias in aliases.items():                      # expand `@requires_data`-style aliases
            if name in text:
                text += " " + alias
        filtered = any(m in text for m in ("mark.slow", "mark.requires_gcs")) or any(m in module_marks for m in ("mark.slow", "mark.requires_gcs"))
        return "cuda" in text, (".exists()" in text or ".is_file()" in text), filtered

    def visit(fn: ast.FunctionDef, prefix: str = ""):
        if fn.name.startswith("test_"):
            out[prefix + fn.name] = flags(" ".join(ast.get_source_segment(src, d) or "" for d in fn.decorator_list))

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            visit(node)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    visit(sub, f"{node.name}::")
    return out


def validate_ledger_tests(ledger: Ledger, repo_root: Path = REPO_ROOT) -> list[str]:
    """Findings for every referenced test that does not exist, needs a GPU or is deselected by the gate's marker filter (``slow`` /
    ``requires_gcs``) — the ledger holds device-independent regression tests, such a test could never pass this gate — or skips on a
    missing artefact (WARNING: unverified → FAIL on a machine without the data).  GPU integration evidence is attached to the record
    separately (``--gpu-evidence``), never as a ledger test."""
    findings: list[str] = []
    cache: dict[str, set[str]] = {}
    deco: dict[str, dict[str, tuple[bool, bool, bool]]] = {}
    for area in ledger.areas:
        for inv in area.invariants:
            for t in inv.tests:
                f, name = _split_node_id(t)
                fp = repo_root / f
                if f not in cache:
                    cache[f] = test_names_in_file(fp) if fp.is_file() else set()
                    deco[f] = test_decorations(fp) if fp.is_file() else {}
                if name not in cache[f]:
                    findings.append(f"{area.id}/{inv.id}: test {t!r} does not exist")
                    continue
                flags = deco[f].get(name, (False, False, False))
                if flags[0]:
                    findings.append(f"{area.id}/{inv.id}: test {t!r} needs a GPU — the ledger holds device-independent regression tests; attach GPU integration evidence with --gpu-evidence instead")
                elif flags[2]:
                    findings.append(f"{area.id}/{inv.id}: test {t!r} is marked slow / requires_gcs and is deselected by the gate; reference an unmarked test instead")
                elif flags[1]:
                    findings.append(f"WARNING {area.id}/{inv.id}: test {t!r} skips when an artefact is missing (unverified → FAIL on a machine without it)")
    return findings


def validate_ledger_paths(ledger: Ledger, repo_root: Path = REPO_ROOT) -> list[str]:
    """Findings for path globs that match no file in the work tree (a stale mapping silently disables an area)."""
    files = git_ls_files(repo_root)
    untracked = git_untracked_files(repo_root)
    all_files = sorted(set(files) | set(untracked))
    findings: list[str] = []
    for area in ledger.areas:
        for pat in area.paths:
            if not ledger.glob_matches(pat, all_files):
                findings.append(f"{area.id}: path pattern {pat!r} matches no file")
    return findings


# ---------------------------------------------------------------------------------------------- git helpers
def _git(args: list[str], repo_root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo_root), *args], check=True, capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:  # pragma: no cover - tooling failure
        raise LedgerError(f"git {' '.join(args)} failed: {getattr(e, 'stderr', e)}") from e


def git_ls_files(repo_root: Path = REPO_ROOT) -> list[str]:
    return [l for l in _git(["ls-files"], repo_root).splitlines() if l]


def git_untracked_files(repo_root: Path = REPO_ROOT) -> list[str]:
    return [l for l in _git(["ls-files", "--others", "--exclude-standard"], repo_root).splitlines() if l]


def git_head(repo_root: Path = REPO_ROOT) -> str:
    return _git(["rev-parse", "HEAD"], repo_root).strip()


def git_dirty(repo_root: Path = REPO_ROOT) -> bool:
    return bool(_git(["status", "--porcelain", "--untracked-files=no"], repo_root).strip())


def resolve_ref(ref: str | None, repo_root: Path = REPO_ROOT) -> str:
    """``None`` → ``origin/main`` when that remote-tracking ref exists, else ``HEAD`` (uncommitted work only)."""
    if ref:
        return ref
    try:
        _git(["rev-parse", "--verify", "--quiet", "origin/main"], repo_root)
        return "origin/main"
    except LedgerError:
        return "HEAD"


def changed_files(ref: str, repo_root: Path = REPO_ROOT) -> list[str]:
    """Files that differ from ``ref`` (tracked, renamed → new path) plus every untracked non-ignored file."""
    out = _git(["diff", "--name-only", "--no-renames", ref, "--"], repo_root)
    files = {l for l in out.splitlines() if l}
    files |= set(git_untracked_files(repo_root))
    return sorted(files)


# ---------------------------------------------------------------------------------------------- impact mapping
@dataclass(frozen=True)
class Impact:
    areas: tuple[Area, ...]                       # areas whose path globs match a changed file (core always included)
    unmapped_src: tuple[str, ...]                 # changed library files no area claims  → FAIL
    unmapped_other: tuple[str, ...]               # changed scripts / configs no area claims → FAIL (the scorer identity bug was a script-level bug)
    non_compute: tuple[str, ...]                  # changed files the ledger declares free of data semantics → informational
    infra: tuple[str, ...]                        # test infra / tooling files (conftest, pyproject, skill) → warning, core set runs
    touched_test_files: tuple[str, ...]           # changed test files → run them as a whole


def _classify(rel: str) -> str:
    if rel.startswith(SRC_PREFIX) and rel.endswith(".py") and not rel.endswith("__init__.py"):
        return "src"
    if rel.startswith("tests/") and rel.endswith(".py") and not rel.endswith("conftest.py"):
        return "test"
    if rel.startswith(("scripts/", "configs/")):
        return "other"
    if rel == "tests/conftest.py" or rel.startswith(".opencode/") or rel in ("pyproject.toml", "requirements-lock.txt"):
        return "infra"
    return "ignore"


def map_changes(ledger: Ledger, files: list[str]) -> Impact:
    hit: dict[str, Area] = {}
    unmapped_src: list[str] = []
    unmapped_other: list[str] = []
    non_compute: list[str] = []
    infra: list[str] = []
    touched_tests: list[str] = []
    for rel in files:
        cls = _classify(rel)
        if cls == "test":
            touched_tests.append(rel)
            continue
        if cls == "ignore":
            continue
        if cls == "infra":
            infra.append(rel)
            continue
        owners = [a for a in ledger.areas if any(ledger.glob_matches(p, [rel]) for p in a.paths)]
        if owners:
            for a in owners:
                hit.setdefault(a.id, a)
        elif cls == "src":
            unmapped_src.append(rel)
        elif ledger.is_non_compute(rel):
            non_compute.append(rel)
        else:
            unmapped_other.append(rel)
    core = ledger.area(CORE_AREA)
    if core is not None:
        hit.setdefault(core.id, core)
    return Impact(tuple(hit.values()), tuple(unmapped_src), tuple(unmapped_other), tuple(non_compute), tuple(infra), tuple(touched_tests))


def gpu_regression_tests(test_file: Path) -> tuple[str, ...]:
    """Tests of one test file whose decorators need CUDA — the GPU regression (AGENTS.md 2-GPU rule, run pinned to GPU 2/3 and recorded
    separately), never part of this CPU gate; a skip there is not an unverified contract."""
    return tuple(sorted(n for n, (cuda, _, _) in test_decorations(test_file).items() if cuda)) if test_file.is_file() else ()


# ---------------------------------------------------------------------------------------------- fingerprints
# The PASS record is bound to the EFFECTIVE code: every tracked or untracked (non-ignored) file under these prefixes / names is
# content-hashed, so a record produced before an edit (of code, scripts, configs, tests or the skill) can never be reused after it.
FINGERPRINT_PREFIXES = ("src/", "scripts/", "configs/", "tests/", ".opencode/skills/")
FINGERPRINT_FILES = ("pyproject.toml", "requirements-lock.txt")
# Files whose change touches the GPU execution path (see gpu_code_touched)
GPU_EXEC_PREFIXES = ("src/offgrid_da/models/", "src/offgrid_da/research_v2/", "src/offgrid_da/traditional/", "src/offgrid_da/losses/")
GPU_EXEC_GLOBS = ("src/offgrid_da/data/collate.py", "src/offgrid_da/data/dataset.py", "src/offgrid_da/dataset_v1/dataset.py", "scripts/train_*.py", "scripts/run_*.py", "scripts/run_*.sh",
                  "scripts/launch_*.sh", "scripts/*_launch*.sh", "scripts/research_v2_*_train.py", "scripts/research_v2_*_smoke.py", "scripts/research_v2_*_resume.py",
                  "scripts/phase1a_nc_train.py", "scripts/phase1a_nc_lib.py", "scripts/step8_5_scaling_lib.py", "scripts/error_balanced_trainer.py", "scripts/traditional_da/run_*.py",
                  "scripts/dispatch_*.py", "scripts/monitor_*.py", "scripts/wait_and_run_confirmation_2023.py", "scripts/launch_guarded.py")


def code_fingerprint(repo_root: Path = REPO_ROOT) -> dict:
    import hashlib
    files = sorted(set(git_ls_files(repo_root)) | set(git_untracked_files(repo_root)))
    h = hashlib.sha256(); n = 0
    for f in files:
        if not (f.startswith(FINGERPRINT_PREFIXES) or f in FINGERPRINT_FILES):
            continue
        p = repo_root / f
        if not p.is_file():
            continue                                                              # a deleted tracked file contributes nothing
        h.update(f.encode()); h.update(b"\0"); h.update(hashlib.sha256(p.read_bytes()).digest()); n += 1
    return {"sha256": h.hexdigest(), "files": n, "scope": list(FINGERPRINT_PREFIXES) + list(FINGERPRINT_FILES)}


def environment() -> dict:
    """Interpreter / numerical library versions of the process that produced a record (a PASS is only meaningful for this environment)."""
    import platform
    env = {"python": platform.python_version(), "implementation": platform.python_implementation(), "platform": platform.platform()}
    for mod in ("torch", "numpy", "pandas", "pytest"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover - optional dependency
            env[mod] = None
    return env


def artefact_sha256(ledger: Ledger, repo_root: Path = REPO_ROOT) -> dict:
    """sha256 of the frozen data manifests / release files the ledger names (missing files are recorded as None, never skipped silently)."""
    import hashlib
    out: dict[str, str | None] = {}
    for rel in ledger.artefacts:
        p = repo_root / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def gpu_code_touched(files: list[str]) -> list[str]:
    """Changed files whose execution path runs on a GPU (models, trainers, launchers, research_v2, torch backends).  When any of them
    changed, a FORMAL GPU launch needs targeted GPU integration evidence attached to the PASS record (AGENTS.md GPU rule 4 and
    consistency rule 5); debugging on the pinned card itself never needs the record."""
    return sorted(f for f in files if f.startswith(GPU_EXEC_PREFIXES) or any(fnmatch.fnmatchcase(f, p) for p in GPU_EXEC_GLOBS))


def select_tests(ledger: Ledger, impact: Impact) -> list[str]:
    """Node ids to run: every invariant test of every hit area, plus the changed test files themselves (whole file) — except that a touched
    file carrying GPU regression tests is expanded into its CPU test node ids (the GPU tests are listed by ``gpu_regression_tests`` and
    reported by the gate as outside the CPU gate, not as skipped = unverified)."""
    ids: list[str] = []
    for a in impact.areas:
        ids.extend(t for t in a.tests if t not in ids)
    for f in impact.touched_test_files:
        fp = REPO_ROOT / f; gpu = gpu_regression_tests(fp)
        if not gpu:
            ids.append(f); continue
        ids.extend(f"{f}::{n}" for n in sorted(test_names_in_file(fp) - set(gpu)) if f"{f}::{n}" not in ids)
    return ids
