#!/usr/bin/env python3
"""Consolidate every tuning record into one auditable summary table (JSON + markdown)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
TUNE = ROOT / "outputs/traditional_da_v1/tuning"


def main():
    out = {"var3d": {}, "letkf": {}}
    for p in sorted((TUNE / "var3d").glob("*.json")):
        d = json.loads(p.read_text())
        out["var3d"][d["stage"]] = {
            "cycles": d["cycles"],
            "background": d["background"],
            "wall_seconds": d.get("wall_seconds"),
            "configs": d["configs"],
        }
    for p in sorted((TUNE / "letkf").glob("*.json")):
        d = json.loads(p.read_text())
        out["letkf"][p.stem] = d
    for p in sorted((TUNE / "letkf").glob("*.json")):
        pass
    for p in sorted((TUNE / "letkf").glob("*/summary.json")):
        out["letkf"][p.parent.name] = json.loads(p.read_text())
    dest = TUNE / "tuning_summary.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")

    lines = ["# Tuning records (all candidates, complete)", ""]
    for stage, d in out["var3d"].items():
        lines.append(f"## 3D-Var {stage} — {d['cycles']} cycles, background T2M "
                     f"{d['background']['t2m']:.5f} K")
        lines.append("")
        lines.append("| config | T2M | U10 | V10 | MSLP | iters | nobs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for c in d["configs"]:
            lines.append(f"| {c['name']} | {c['t2m']:.5f} | {c['u10']:.4f} | {c['v10']:.4f} | "
                         f"{c['mslp']:.2f} | {c['mean_iterations']:.1f} | "
                         f"{c.get('mean_obs_per_cycle', 0):.0f} |")
        lines.append("")
    for name, d in out["letkf"].items():
        if not isinstance(d, dict) or "runs" not in d:
            continue
        lines.append(f"## LETKF {name} — {d.get('common_cycles')} common cycles")
        lines.append("")
        lines.append("| config | T2M | U10 | V10 | MSLP |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in d["runs"]:
            lines.append(f"| {r['name']} | {r['t2m']:.5f} | {r['u10']:.4f} | {r['v10']:.4f} | "
                         f"{r['mslp']:.2f} |")
        lines.append("")
    (TUNE / "TUNING_RECORDS.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {dest} and {TUNE/'TUNING_RECORDS.md'}")


if __name__ == "__main__":
    main()
