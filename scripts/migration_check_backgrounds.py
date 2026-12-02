#!/usr/bin/env python3
"""Fingerprints of the ArchesWeather background families, for the machine move.

Before the old machine is emptied (data still present):

    .venv/bin/python scripts/migration_check_backgrounds.py --archive

writes, per family, a small summary of the working manifest into
experiments/archesweather-reproduction/data_manifests/backgrounds/: the manifest
header, the sample count, and `files_root_sha256` = sha256 over the lines
"<valid_utc> <file sha256>" in manifest order. The per-file digests themselves
are not archived (14,608 of them answer one yes/no question).

After the families are regenerated on the new machine:

    .venv/bin/python scripts/migration_check_backgrounds.py

hashes every file the regenerated manifest lists and compares the root with the
archived one. Both generators reproduced their files bit-for-bit on the old host
(RTX 4090, frozen environments; 2026-12-03), so a host with the same GPU model
should match every family. A different GPU model may legitimately differ in the
last bits; the numerical anchors of docs/MIGRATION_GUIDE.md section 8 are the
fallback then. AIFS backgrounds are not covered: they are not bit-reproducible
across runs.

Exit status (check mode): 0 all families identical, 1 a root differs,
2 a family is absent or incomplete.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/archesweather-reproduction/data_manifests/backgrounds"

FAMILIES = {  # working directory -> archived summary
    "outputs/bg_t2m_train_2018_2020": "bg_t2m_train_2018_2020",
    "outputs/bg_t2m_val_2021": "bg_t2m_val_2021",
    "outputs/bg_t2m_test_2022": "bg_t2m_test_2022",
    "outputs/single_da_05_input82_ablation/backgrounds": "single_da_05_full82_backgrounds",
    "outputs/fullstate_backgrounds_test_2022": "fullstate_backgrounds_test_2022",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def files_root(pairs) -> str:
    """pairs: (valid_utc, file sha256) in manifest order."""
    return hashlib.sha256("".join(f"{v} {s}\n" for v, s in pairs).encode()).hexdigest()


def archive() -> int:
    for directory, name in FAMILIES.items():
        path = ROOT / directory / "manifest.json"
        raw = path.read_bytes()
        manifest = json.loads(raw)
        samples = manifest["samples"]
        summary = {
            "family": directory,
            "archived": f"{date.today().isoformat()} pre-migration archive; the working copy is "
                        "deleted together with its data directory",
            "original_manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "original_manifest_bytes": len(raw),
            "header": {k: v for k, v in manifest.items() if k != "samples"},
            "n_samples": len(samples),
            "first_valid_utc": samples[0]["valid_utc"],
            "last_valid_utc": samples[-1]["valid_utc"],
            "files_root_sha256": files_root((s["valid_utc"], s["sha256"]) for s in samples),
            "note": "files_root_sha256 = sha256 over '<valid_utc> <file sha256>' lines in manifest "
                    "order. Recompute it with this script's check mode after regenerating the family.",
        }
        (ARCHIVE / f"{name}_manifest_summary.json").write_text(
            json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
        print(f"{name}: {len(samples)} files, root {summary['files_root_sha256'][:16]}…")
    return 0


def check() -> int:
    status = 0
    print(f"{'family':<52}{'archived':>9}{'present':>9}{'identical':>11}")
    for directory, name in FAMILIES.items():
        archived = json.loads((ARCHIVE / f"{name}_manifest_summary.json").read_text())
        work = ROOT / directory
        manifest_path = work / "manifest.json"
        if not manifest_path.is_file():
            print(f"{directory:<52}{archived['n_samples']:>9}{0:>9}{'-':>11}")
            status = max(status, 2)
            continue
        samples = json.loads(manifest_path.read_text())["samples"]
        present, pairs, broken = 0, [], 0
        for s in samples:
            path = work / s["file"]
            if not path.is_file():
                break
            present += 1
            d = digest(path)
            broken += d != s["sha256"]       # the working set disagrees with its own manifest
            pairs.append((s["valid_utc"], d))
        if present != len(samples) or present != archived["n_samples"]:
            print(f"{directory:<52}{archived['n_samples']:>9}{present:>9}{'-':>11}")
            status = max(status, 2)
            continue
        same = broken == 0 and files_root(pairs) == archived["files_root_sha256"]
        print(f"{directory:<52}{archived['n_samples']:>9}{present:>9}{('yes' if same else 'NO'):>11}")
        status = max(status, 0 if same else 1)
    if status == 0:
        print("RESULT: every family is bit-identical to the fingerprints archived on the old machine")
    elif status == 2:
        print("RESULT: a family is absent or incomplete - not fully regenerated yet")
    else:
        print("RESULT: a family differs bitwise (different GPU model?). Check the numerical anchors "
              "in docs/MIGRATION_GUIDE.md section 8 before using it.")
    return status


if __name__ == "__main__":
    sys.exit(archive() if sys.argv[1:] == ["--archive"] else check())
