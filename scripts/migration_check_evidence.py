#!/usr/bin/env python3
"""Pre-migration check: is every outputs/ and experiments/ path cited by the tracked
markdown either carried along, or known-regenerable bulk?

    .venv/bin/python scripts/migration_check_evidence.py                 # classify against this tree
    .venv/bin/python scripts/migration_check_evidence.py --clone DEST    # also check a rehearsal clone

Each cited path is expanded (bash-style {a,b} and {lo..hi} groups, `*` globs) and
put in exactly one class:

  tracked        in git -> travels with `git clone`
  keep           in the keep set of scripts/migration_keep_set.sh -> copied by --apply
  regenerable    in that tool's purge set -> absent until re-prepared (MIGRATION_GUIDE section 4)
  LOST           exists here, untracked, neither kept nor purged  -> would be forgotten
  MISSING_IN_CLONE  tracked/keep but absent from DEST (--clone only)  -> copy recipe gap

Exit status 1 when a LOST or MISSING_IN_CLONE path exists. "Broken now" cites
(resolve to nothing in this tree) are reported for information only.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "scripts" / "migration_keep_set.sh"
# A cited path = the prefix, then any run of plain segments and {a,b} groups.
# Braces are kept out of the plain class so a group is matched as one unit.
BODY = r'(?:\{[^{}]*\}|[^\s`|()\[\]<>{}“”‘’（）；，。、,;：:！？]+)+'
REF = re.compile(r'(?<![A-Za-z0-9_./\\-])((?:outputs|experiments)/' + BODY + r')')
CODE_SPAN = re.compile(r'`([^`\n]+)`')
EXT = re.compile(r'\.(json|jsonl|md|log|py|sh|npz|pt|ckpt|png|txt|nc|yaml|yml|toml|csv)$')
OTHER_PREFIX = ('docs/', 'scripts/', 'configs/', 'src/', 'tests/', 'http', 'git', '/', '~', '.', '/',
                '$', '-', 'NEW', 'DEST', 'offgrid-da/')
DATA_FAMILIES = ("outputs/cache", "outputs/metar_multivar_cache", "outputs/da_sample_cache",
                 "outputs/da_test_sample_cache", "outputs/bg_t2m_", "outputs/arches_backgrounds_",
                 "outputs/fullstate_backgrounds_test_2022",
                 "outputs/single_da_12_aifs_background/backgrounds",
                 "outputs/single_da_05_input82_ablation/backgrounds",
                 "experiments/aifs-background/data",
                 "experiments/archesweather-reproduction/data", "experiments/archesweather-reproduction/geoarches",
                 "experiments/aifs-background/v1.1", "experiments/aifs-background/.venv")

# Archived reports keep the pre-2026-11-03 directory names on purpose (AGENTS.md:
# old records are not rewritten); docs/renames.json maps them to the current dirs.
_renames = ROOT / "docs" / "renames.json"
RENAMES = json.loads(_renames.read_text(encoding="utf-8")).get("renames", {}) if _renames.exists() else {}
renamed_paths: set[str] = set()   # citations that only resolved through RENAMES


def covered(h: str, entries: set[str]) -> bool:
    """h is an entry, or lies below one (an ancestor directory is an entry)."""
    parts = h.split("/")
    for i in range(len(parts), 0, -1):
        if "/".join(parts[:i]) in entries:
            return True
    return False


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True).stdout.decode()


def with_dirs(paths: set[str]) -> set[str]:
    """The paths plus every ancestor directory, so directory citations classify too."""
    out = set(paths)
    for p in paths:
        parts = p.split("/")
        for i in range(1, len(parts)):
            out.add("/".join(parts[:i]))
    return out


def is_data_family(h: str) -> bool:
    return any(h == f.rstrip("/") or h.startswith(f) for f in DATA_FAMILIES)


def expand(tok: str, cap: int = 400) -> list[str]:
    groups = re.findall(r'\{[^{}]*\}', tok)
    if len(groups) > 8:
        return [tok]
    alts: list[list[str]] = []
    for g in groups:
        items: list[str] = []
        for a in g[1:-1].split(","):
            a = a.strip()
            m = re.fullmatch(r"(\D*?)(-?\d+)\.\.(\D*?)(-?\d+)", a)   # o0..o3, 2021..2023
            if m and m.group(3) in ("", m.group(1)) and abs(int(m.group(4)) - int(m.group(2))) <= 60:
                w = len(m.group(2))
                items += [f"{m.group(1)}{i:0{w}d}" for i in range(int(m.group(2)), int(m.group(4)) + 1)]
            else:
                items.append(a)
        alts.append(items or [""])
    n = 1
    for a in alts:
        n *= len(a)
    if n > cap:
        return [tok]
    out = []
    for combo in itertools.product(*alts):
        t = tok
        for g, c in zip(groups, combo):
            t = t.replace(g, c, 1)
        out.append(t)
    return out


def resolve(path: str) -> list[str]:
    """Concrete existing paths (relative to ROOT) for a cited path or glob."""
    p = path.strip().rstrip(".:")
    if "..." in p or "…" in p:      # prose abbreviation, not a path
        return []
    if not p or "$" in p or "~" in p or p.endswith("/"):
        p = p.rstrip("/")
    if not p or ".." in p.split("/"):
        return []
    if "*" in p:
        return sorted(x[len(str(ROOT)) + 1:] for x in glob.glob(str(ROOT / p), recursive=True))
    if os.path.lexists(ROOT / p):
        return [p]
    parts = p.split("/")
    head, tail = "/".join(parts[:2]), "/".join(parts[2:])   # renames.json keys are outputs/<old-dir>
    new = RENAMES.get(head)
    if new and os.path.lexists(ROOT / new / tail if tail else ROOT / new):
        renamed_paths.add(p)
        return [f"{new}/{tail}" if tail else new]
    return []


def cited(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """-> [(expanded path, raw token)], [bare continuation tokens resolved]."""
    found: list[tuple[str, str]] = []
    bare: list[str] = []
    for line in text.splitlines():
        last_dir = None
        order: list[tuple[int, str, bool]] = []
        for m in REF.finditer(line):
            order.append((m.start(), m.group(1), True))
        for m in CODE_SPAN.finditer(line):
            tok = m.group(1).strip()
            order.append((m.start(), tok, False))
        for _, tok, prefixed in sorted(order):
            if prefixed:
                for p in expand(tok.strip().rstrip(".:")):
                    found.append((p, tok))
                    hits = resolve(p)
                    if hits:
                        h = hits[0]
                        last_dir = h if (ROOT / h).is_dir() else h.rsplit("/", 1)[0]
                continue
            # bare code span: a relative path continuing the previous base directory
            # (may be half of a {a, b} group split across two code spans)
            t = tok.strip().strip("{}").rstrip(".:，。；")
            if not t or t.startswith(OTHER_PREFIX) or t.startswith("outputs/") or t.startswith("experiments/"):
                continue
            if not ("/" in t or EXT.search(t)):
                continue
            for base in ([last_dir] if last_dir else []) + ["outputs", "experiments", "experiments/aifs-background"]:
                cand = f"{base.rstrip('/')}/{t}"
                hits = resolve(cand)
                if hits:
                    for h in hits:
                        found.append((h, t))
                    if (ROOT / hits[0]).is_dir():
                        last_dir = hits[0]
                    bare.append(t)
                    break
    return found, bare


def purge_entry(p: str) -> str:
    """A short label for the purge entry a path belongs to."""
    for top in DATA_FAMILIES:
        if p == top.rstrip("/") or p.startswith(top):
            return top
    parts = p.split("/")
    return "/".join(parts[:2]) if parts[0] == "outputs" and len(parts) > 1 else p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clone", help="rehearsal clone root (git clone + keep set) to check")
    ap.add_argument("--show", type=int, default=12, help="examples to print per informational list")
    args = ap.parse_args()

    tracked = {p for p in run(["git", "-C", str(ROOT), "ls-files", "-z"]).split("\0") if p}
    tracked_dirs = with_dirs(tracked)
    keep = set(run([str(TOOL), "--list", "keep"]).splitlines())
    keep_dirs = with_dirs(keep) | {p for p in keep if (ROOT / p).is_symlink()}
    purge = set(run([str(TOOL), "--list", "purge"]).splitlines())
    docs = sorted(p for p in tracked if p.endswith(".md"))

    def in_tree_key(h: str) -> str:
        """Key of a cited path for the keep / purge tables.

        realpath() follows every symlink. Since the data directories are symlinks onto another
        disk (guide §3, 2026-12-11: outputs -> a data disk, experiments/*/data and three
        outputs/ entries -> the HDD array), that lands outside the repository and no longer
        matches those tables, which are written against in-tree names. So relative symlinks are
        resolved lexically (an alias such as outputs/arches_backgrounds_* -> bg_t2m_* stays
        inside its tree) and the walk stops at the first link with an absolute target: from
        there on the citation is below that in-tree link.
        """
        if h.endswith("/"):
            return h                   # a cited directory as a whole: identity, as before
        real = os.path.realpath(ROOT / h)
        if real == str(ROOT) or real.startswith(str(ROOT) + os.sep):
            return os.path.relpath(real, str(ROOT))
        parts = h.split("/")
        base = Path(os.path.realpath(ROOT / parts[0]))
        cur = base
        head = [parts[0]]
        for i in range(1, len(parts)):
            nxt = cur / parts[i]
            if nxt.is_symlink():
                if os.path.isabs(os.readlink(nxt)):
                    inside = os.path.relpath(cur, base)
                    return "/".join(head + ([inside] if inside != "." else []) + parts[i:])
                cur = Path(os.path.normpath(os.path.join(cur, os.readlink(nxt))))
            else:
                cur = nxt
        inside = os.path.relpath(cur, base)
        return "/".join(head + ([inside] if inside != "." else []))

    def classify(h: str) -> str:
        """Where a cited, currently existing path goes when this machine is left behind."""
        key = in_tree_key(h)
        # arches_backgrounds_* are symlinks to the bg_t2m_* families: a citation
        # through the alias classifies like one through the target (key != h).
        # A symlink whose target lies outside the tree (outputs/ -> a data disk,
        # see guide §3) is the directory itself as far as the tree is concerned.
        if os.path.isdir(ROOT / h) and (key == h or not (ROOT / h).is_symlink()):
            if h in tracked_dirs:
                return "tracked"
            if covered(h, purge):
                return "regenerable"
            if h.startswith("outputs/"):
                return "keep"          # rsync -a carries the directory (empty ones included)
            return "keep" if h in keep_dirs else "LOST"   # experiments/: only via git or evidence logs
        if h in tracked or key in tracked:
            return "tracked"
        if covered(key, purge):
            return "regenerable"
        if h in keep or key in keep:
            return "keep"
        return "LOST"

    classes: dict[str, str] = {}
    where: dict[str, set[str]] = defaultdict(set)
    broken: dict[str, set[str]] = defaultdict(set)
    n_tokens = 0
    for doc in docs:
        try:
            text = (ROOT / doc).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found, _ = cited(text)
        for path, raw in found:
            n_tokens += 1
            hits = resolve(path)
            if not hits:
                if "..." not in path and "…" not in path:    # prose abbreviation, not a path
                    broken[path].add(doc)
                continue
            for h in hits:
                where[h].add(doc)
                cls = classify(h)
                if classes.get(h) == "LOST":
                    continue
                classes[h] = cls
    missing: dict[str, set[str]] = {}
    if args.clone:
        clone = Path(args.clone).resolve()
        for h, cls in classes.items():
            # lexists: a symlink that is still dangling before data re-preparation is fine
            if cls in ("tracked", "keep") and not os.path.lexists(clone / h):
                missing[h] = where[h]

    counts = Counter(classes.values())
    print(f"sources: {len(docs)} tracked markdown files | {n_tokens} path mentions "
          f"-> {len(classes)} distinct existing paths"
          f" ({len(renamed_paths)} cited under pre-rename directory names, resolved via docs/renames.json)")
    for cls in ("tracked", "keep", "regenerable", "LOST"):
        print(f"  {cls:12s} {counts.get(cls, 0):6d}")
    if args.clone:
        print(f"  {'MISSING_IN_CLONE':12s} {len(missing):6d}")

    regen_data: Counter = Counter()
    regen_other: Counter = Counter()
    n_locks = 0
    for h, c in classes.items():
        if c != "regenerable":
            continue
        if h.endswith((".lock", ".pid")):
            n_locks += 1
        elif is_data_family(entry := purge_entry(h)):
            regen_data[entry] += 1
        else:
            regen_other[entry] += 1
    if regen_data:
        print(f"\nregenerable citations: {sum(regen_data.values())} in the data families below "
              f"(absent until re-prepared) and {n_locks} stale runtime locks")
        for entry, n in sorted(regen_data.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {entry}")
    if regen_other:
        print("\nregenerable citations OUTSIDE the data families (expected to be empty):")
        for entry, n in sorted(regen_other.items(), key=lambda kv: -kv[1]):
            print(f"  {n:6d}  {entry}")

    bad = 0
    for h, c in classes.items():
        if c == "LOST":
            bad += 1
            if bad <= args.show:
                print(f"LOST: {h}   <- {sorted(where[h])[:2]}")
    for h in list(missing)[:args.show]:
        print(f"MISSING_IN_CLONE: {h}   <- {sorted(where[h])[:2]}")
    bad += len(missing)
    if broken:
        groups: Counter = Counter("/".join(p.split("/")[:2]) for p in broken)
        print(f"\nunresolved mentions (informational, do not block): {len(broken)} distinct, by directory")
        for g, n in groups.most_common(args.show):
            ex = next(p for p in sorted(broken) if "/".join(p.split("/")[:2]) == g)
            note = "  [pre-rename dir, partial match]" if g in RENAMES else ""
            print(f"  {n:4d}  {g}{note}\n         e.g. {ex}")
    print("\nRESULT:", "OK - nothing cited would be lost" if bad == 0 else f"{bad} problem path(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
