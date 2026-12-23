"""Copy the small GitHub-bound tables of a stage from the HDD research run dir into docs/experiment_logs/research_v2_r0_r1a_tables/<stage>/
and record source path + sha256 (raw data, checkpoints and full logs stay on the HDD).

    .venv/bin/python scripts/research_v2_tables.py <stage> <relative file> [<relative file> ...]      # e.g. prereg protocol.json version_audit.json
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offgrid_da.research_v2 import common as R  # noqa: E402

DOCS = ROOT / "docs/experiment_logs/research_v2_r0_r1a_tables"
MAX_BYTES = 8 << 20


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__); return 2
    stage = argv[0]; dst = DOCS / stage; dst.mkdir(parents=True, exist_ok=True); idx_p = DOCS / "INDEX.json"
    idx = json.loads(idx_p.read_text()) if idx_p.exists() else {}
    out = []
    for rel in argv[1:]:
        src = R.RUN_DIR / rel
        if not src.exists():
            print("MISSING", src); return 1
        if src.stat().st_size > MAX_BYTES:
            print(f"TOO LARGE for GitHub ({src.stat().st_size} B): {src} — keep on HDD, export a reduced table"); return 1
        d = dst / src.name; shutil.copy2(src, d)
        rec = {"source": str(src).replace(str(R.RUN_DIR), f"outputs/research_v2_r0_r1a/{R.RUN_ID}"), "bytes": src.stat().st_size, "sha256": sha(src)}
        if sha(d) != rec["sha256"]:
            raise RuntimeError("copy differs")
        idx[f"{stage}/{src.name}"] = rec; out.append((d.name, rec["sha256"][:16]))
    idx_p.write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n")
    print("\n".join(f"{a}  {b}" for a, b in out)); print("tables:", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
