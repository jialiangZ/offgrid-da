#!/usr/bin/env python
"""Collect the C0+ smoke / resume / serial-reference products into one JSON + markdown table (no GPU).

  python scripts/c0plus_collect.py      -> c0plus/smoke_results_s42.json, c0plus/engineering_summary.json, c0plus/tables.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import h6_sources_lib as hlib  # noqa: E402
from offgrid_da.obs_selection import c0plus as CP  # noqa: E402
from offgrid_da.obs_selection.common import atomic_json, timestamp, git_head  # noqa: E402

ARMS = ("b0", "a_full", "a_meta", "a_wind", "d_full", "d_meta", "ad_full", "ad_meta")


def gpu_of(arm, seed=42):
    for log in (CP.LOGS / "smoke_parallel.log", CP.LOGS / "smoke_parallel_meta.log"):
        if log.exists():
            for line in log.read_text().splitlines():
                m = re.search(rf"START {arm} on GPU (\d)", line)
                if m:
                    return int(m.group(1))
    return None


def main():
    rows = []; runs = {}
    for arm in ARMS:
        rp = CP.C0PLUS_DIR / "runs" / arm / "seed42" / "result.json"
        if not rp.exists():
            rows.append({"arm": arm, "status": "missing"}); continue
        r = json.loads(rp.read_text()); c = r["checks"]
        runs[arm] = {"rc": 0, "gpu": gpu_of(arm, 42), "result": r}
        rows.append({"arm": arm, "gpu": gpu_of(arm, 42), "score": round(r["selected_validation"]["score"], 6), "steps": r["steps"], "peak_MiB": round(r["peak_memory_MiB"]),
                     "compute_s": round(r["training_compute_seconds"]), "data_wait_s": round(r["data_wait_seconds"], 1), "data_wait_s_per_step": round(r["data_wait_seconds"] / r["steps"], 4),
                     "bool_checks": all(v for k, v in c.items() if isinstance(v, bool)), "n_bool": sum(isinstance(v, bool) for v in c.values()),
                     "sens": {k: round(v, 4) for k, v in c.items() if isinstance(v, float) and "sensitivity" in k},
                     "grad": {s: round(g["grad_abs_sum"], 4) for s, g in c["gradient_flow"].items()},
                     "neighbour_ids_identical": c.get(("aircraft" if arm.startswith("a") or arm.startswith("ad") else "drifter") + "_neighbour_ids_identical_under_perturbed_values"),
                     "active_frac": {k: round(v, 4) for k, v in c.items() if k.endswith("active_cells_fraction")}})
    df = pd.DataFrame(rows)
    ser = CP.C0PLUS_DIR / "runs_serial" / "a_full" / "seed42" / "result.json"
    serial = json.loads(ser.read_text()) if ser.exists() else None
    res = CP.C0PLUS_DIR / "resume_ad_meta_s42.json"; resume = json.loads(res.read_text()) if res.exists() else None
    cfg = json.loads((CP.C0PLUS_DIR / "configs" / "a_full_s42.json").read_text())
    out = {"generated": timestamp(), "git_head": git_head(), "policy": cfg["neighbour_policy"], "cache_signatures": hlib.cache_signatures(), "runs": runs,
           "two_gpu_vs_one_gpu": {"parallel_a_full_data_wait_s_per_step": runs.get("a_full", {}).get("result", {}).get("data_wait_seconds", 0) / 256 if "a_full" in runs else None,
                                  "serial_a_full_data_wait_s_per_step": serial["data_wait_seconds"] / serial["steps"] if serial else None,
                                  "parallel_a_full_compute_s_per_step": runs["a_full"]["result"]["training_compute_seconds"] / 256 if "a_full" in runs else None,
                                  "serial_a_full_compute_s_per_step": serial["training_compute_seconds"] / serial["steps"] if serial else None,
                                  "note": "parallel = a_full on GPU 2 while another arm trained on GPU 3 (both 4 loader workers, cold backgrounds after the I/O test); serial = a_full alone on GPU 2"},
           "resume_ad_meta": resume, "table": df.to_dict(orient="records")}
    atomic_json(CP.C0PLUS_DIR / "smoke_results_s42.json", out)
    pd.set_option("display.width", 250)
    md = ["### C0+ 真实批次冒烟（seed 42，trial 256 步，验证 2020 36 周期；邻居 A K48 / D K24；修正读档缓存）", "", df.to_markdown(index=False) if False else df.to_string(index=False), "",
          "双卡 vs 单卡（a_full，4 个加载进程）：" + json.dumps(out["two_gpu_vs_one_gpu"], ensure_ascii=False), "", "恢复测试（ad_meta）：" + json.dumps(resume, ensure_ascii=False)]
    (CP.C0PLUS_DIR / "tables.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
