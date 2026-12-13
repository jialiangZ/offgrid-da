#!/usr/bin/env python3
"""obs_time_pilot — multi-source (METAR hourly history, radiosonde) and temporal-window pilot.

Sub-commands (plan A–C):
  audit-baseline   unified baseline_audit.csv (NC10/NC30/DA10/DA30 per seed x year x phase x channel)
  eval-nc30-2021o0 read-only locked evaluation of the finished NC30 Tiny s42 checkpoint on 2021 daily 00Z (365 cycles)
                   plus a DA10 s42 anchor against Step 7 (tolerance 1e-4 K); writes per-cycle sse_n for the table
  audit-metar      METAR hourly-history availability for the 32 pilot cycles and W = 1/3/6/12/24 h
  audit-nnja-listing  S3 inventory of NNJA conv (adpupa / prepbufr) files for 2018–2022 (listing only, no download)
  audit-radiosonde decode-based radiosonde audit (receipt time, launch time, level coverage) from decoded adpupa
  build-sample     build L6 / H6 / R samples for the pilot cycles -> outputs/obs_time_pilot/samples/
  smoke            forward/backward smoke of M1, L6, H6, M1+R, H6+R (+ timing and memory)
  summarize        regenerate outputs/obs_time_pilot/summary/*.md from the saved JSON

Everything is additive and read-only with respect to frozen artefacts.  Nothing is trained here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from offgrid_da.obs_time.common import (EXP_ID, OUT, STEP85, STEP7, AIFS_EXP, atomic_json, read_jsonl, sha256_file, timestamp,  # noqa: E402
                                        git_head, device_info)


# ----------------------------------------------------------------------------------------------
def cmd_audit_baseline(a):
    import pandas as pd
    from offgrid_da.obs_time import baseline_audit as ba
    long = ba.build()
    w = ba.pivot(long)
    manifest = ba.write_outputs(w, long, OUT / "baseline_audit")
    st = ba.score_table(w)
    pd.set_option("display.width", 200)
    print(st.to_string(index=False))
    chk = manifest["contribution_check"]
    print("§7.1b recompute: score NC10 %.6f NC30 %.6f (recorded 0.817031 / 0.811382)" % (chk["score_NC10"], chk["score_NC30"]))
    for g, v in chk["groups"].items():
        print(f"  {g:26s} weight {v['weight_share_pct']:5.1f}%  share of drop {v['share_of_total_drop_pct']:5.1f}% (reported {v['reported_share_pct']})  "
              f"group MSE: loss-weighted {v['loss_weighted_pct']:.2f}% | mean-normalised {v['mean_normalized_mse_pct']:.2f}% (report) | mean per-channel RMSE {v['mean_per_channel_rmse_pct']:.2f}%")
    print("rechecks:", json.dumps(manifest["rechecks"], indent=1))
    print("rows", len(w), "NA cells per arm:", {c: int(w[c].isna().sum()) for c in ("NC10", "NC30", "DA10", "DA30", "BG")})


def cmd_eval_nc30_2021o0(a):
    """Read-only locked evaluation (2021 daily 00Z) of completed arms missing from the Step 7 per-cycle file.

    Groups: ``tiny_nc_s42`` (NC30) always; ``da12_s42`` (DA10) as an anchor that must reproduce Step 7 within 1e-4 K.
    The same code path as scripts/eval_step8_5_scaling.py (sufficient statistics only), writing to the pilot directory.
    """
    import torch
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(a.gpu))
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    import step8_5_scaling_lib as lib
    from offgrid_da.data.multivar_dataset import multivar_collate
    from eval_independent_2022_da12 import AIFSTestYearDataset
    from eval_step8_5_scaling import load_group_model
    groups = [("tiny_nc_s42", STEP85 / "runs/tiny/nc/seed42", "best", "nc", "tiny", 42, None)]
    if not a.no_anchor:
        groups.append(("da12_s42", AIFS_EXP / "seed42/da/formal", "best", "da", "tiny", 42, None))
    models, manifest = {}, {}
    for name, d, which, arm, scale, seed, wide in groups:
        models[name], arm, info = load_group_model(d, which, arm, scale, seed, wide, device)
        manifest[name] = {"run_dir": str(d), "arm": arm, **info}
    ds = AIFSTestYearDataset(2021)
    idxs = list(range(0, len(ds), 4))
    if a.limit:
        idxs = idxs[:a.limit]
    out_dir = OUT / "baseline_audit"; out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "per_cycle_2021_o0_extra.jsonl"
    records = {}
    if path.exists():
        for r in read_jsonl(path):
            records[r["sample_id"]] = r
    latw = torch.cos(torch.deg2rad(torch.linspace(90, -90, 121, device=device))).clamp_min(0)
    t0 = time.time(); n_new = 0
    with torch.inference_mode(), path.open("a") as stream:
        for k, i in enumerate(idxs):
            sample = ds[i]; sid = sample["sample_id"]
            batch = multivar_collate([sample])
            x = batch["background_normalized"].to(device)
            obs = {kk: batch[kk].to(device) for kk in lib.OBSERVATION_KEYS}
            den = float(latw.sum()) * x.shape[-1]
            rec = records.get(sid) or {"valid_utc": sample["valid_time"].isoformat(), "sample_id": sid, "year": 2021, "den": den}
            todo = [g for g in models if g not in rec.get("sse_n", {})]
            if not todo:
                continue
            for g in todo:
                f = models[g](x, lib.prepare_batch_obs(manifest[g]["arm"], obs))["analysis"]
                if not torch.isfinite(f).all():
                    raise ValueError("nonfinite")
                sse_n = ((f.double() - batch["reference_normalized"].to(device).double()).square() * latw[None, None, :, None]).sum((0, 2, 3)).cpu().numpy()
                rec.setdefault("sse_n", {})[g] = sse_n.tolist()
            records[sid] = rec; n_new += 1
            stream.write(json.dumps(rec) + "\n"); stream.flush()
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(idxs)} {time.time() - t0:.0f}s", flush=True)
    path.write_text("".join(json.dumps(records[s]) + "\n" for s in sorted(records, key=lambda s: records[s]["valid_utc"])))
    # anchor check against Step 7 per-cycle file (same cycles, same statistic)
    step7 = {r["sample_id"]: r for r in read_jsonl(STEP7 / "per_cycle_2021_o0.jsonl")}
    istd = np.array(json.loads((AIFS_EXP / "normalization.json").read_text())["input_std"])
    recs = sorted(records.values(), key=lambda r: r["valid_utc"])
    chk = {}
    for g in models:
        if g == "da12_s42":
            ours = np.array([r["sse_n"][g] for r in recs]); ref = np.array([step7[r["sample_id"]]["sse_n"][g] for r in recs])
            ours_rm = np.sqrt(ours.sum(0) / sum(r["den"] for r in recs)) * istd
            ref_rm = np.sqrt(ref.sum(0) / sum(step7[r["sample_id"]]["den"] for r in recs)) * istd
            chk[g] = {"t2m_ours": float(ours_rm[2]), "t2m_step7": float(ref_rm[2]), "max_abs_diff_all_channels": float(np.abs(ours_rm - ref_rm).max()),
                      "t2m_abs_diff": float(abs(ours_rm[2] - ref_rm[2])), "pass_1e-4": bool(abs(ours_rm[2] - ref_rm[2]) < 1e-4)}
    rm = {g: (np.sqrt(np.array([r["sse_n"][g] for r in recs]).sum(0) / sum(r["den"] for r in recs)) * istd).tolist() for g in models}
    atomic_json(out_dir / "per_cycle_2021_o0_extra_manifest.json",
                {"generated": timestamp(), "git_head": git_head(), "cycles": len(recs), "stride": 4, "offset": 0, "year": 2021, "models": manifest,
                 "device": device_info(), "anchor_check": chk, "rmse_by_channel": rm, "path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)})
    print("ANCHOR", json.dumps(chk, indent=1))
    for g in models:
        print(g, "T2M", rm[g][2], "U10", rm[g][0], "MSLP", rm[g][3])
    if not a.no_anchor and not chk["da12_s42"]["pass_1e-4"]:
        raise SystemExit("anchor check failed")


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit-baseline"); p.set_defaults(fn=cmd_audit_baseline)
    p = sub.add_parser("eval-nc30-2021o0"); p.add_argument("--gpu", type=int, default=2); p.add_argument("--limit", type=int, default=None); p.add_argument("--no-anchor", action="store_true"); p.set_defaults(fn=cmd_eval_nc30_2021o0)
    from offgrid_da.obs_time import cli_extra  # noqa: F401  (registers audit-metar / audit-radiosonde / build-sample / smoke / summarize)
    cli_extra.register(sub)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    a.fn(a)


if __name__ == "__main__":
    main()
