#!/usr/bin/env python
"""Copy the small self-contained C0+ products next to the report: docs/experiment_logs/obs_selection_h6_c0plus_tables/."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402

DOCS = ROOT / "docs/experiment_logs/obs_selection_h6_c0plus_tables"


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    items = []
    for d in (CP.AUDIT, CP.PROFILE, CP.MASK):
        items += [p for p in sorted(d.glob("*")) if p.is_file() and p.suffix in (".csv", ".json", ".npz")]
    items += sorted(CP.DECODED.glob("*_manifest.json"))
    items += sorted((CP.C0PLUS_DIR / "configs").glob("*.json"))
    items += sorted(CP.C0PLUS_DIR.glob("*.json")) + [CP.C0PLUS_DIR / "download_ledger.json"]
    items += sorted((CP.C0PLUS_DIR / "evaluation").glob("*/summary.json")) + sorted((CP.C0PLUS_DIR / "evaluation").glob("*/per_cycle_*.jsonl"))
    items += [p for p in sorted(CP.C0PLUS_DIR.glob("runs*/**/result.json"))]
    items += [CP.LOGS / "pytest_regression_c0plus.log", CP.LOGS / "io_cold_read.log"]
    copied = []
    for src in items:
        if not src.exists():
            continue
        rel = src.relative_to(CP.C0PLUS_DIR)
        dst = DOCS / ("_".join(rel.parts[:-1] + (rel.parts[-1],)) if len(rel.parts) > 1 else rel.name)
        shutil.copy2(src, dst); copied.append(dst.name)
    (DOCS / "README.md").write_text("# obs_selection_h6 C0+ 小表副本\n\n由 `scripts/c0plus_export.py` 从 `outputs/obs_selection_h6/c0plus/`（git 忽略）复制的小型自包含产物，供研究端在无服务器数据时复核。\n"
                               "原始相邻 BUFR、解码 parquet、缓存、checkpoint 与逐周期训练日志留在服务器。\n\n文件：\n" + "\n".join(f"- `{c}`" for c in sorted(set(copied))) + "\n")
    print("copied", len(set(copied)), "files to", DOCS)


if __name__ == "__main__":
    main()
