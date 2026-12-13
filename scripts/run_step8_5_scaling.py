#!/usr/bin/env python3
"""Step 8.5 driver: audit / prepare / smoke / profile / train / queue / select / status.

Experiment ID step8_5_scaling_da12.  See docs/offgrid-da_Step8.5_Scaling_Plan.md.

  python scripts/run_step8_5_scaling.py --stage audit
  python scripts/run_step8_5_scaling.py --stage prepare
  python scripts/run_step8_5_scaling.py --stage smoke --scale base --arm da --seed 42 --gpu 0
  python scripts/run_step8_5_scaling.py --stage profile --gpu 0
  python scripts/run_step8_5_scaling.py --stage train --scale tiny --arm nc --seed 42 --gpu 0
  python scripts/run_step8_5_scaling.py --stage queue --gpu 0          # full pre-registered sequence
  python scripts/run_step8_5_scaling.py --stage select                 # after main line completes
  python scripts/run_step8_5_scaling.py --stage status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import step8_5_scaling_lib as lib  # noqa: E402

PY = str(ROOT / ".venv/bin/python")
AUDIT_DIR = lib.OUT / "audit"
SMOKE_DIR = lib.OUT / "smoke"
PROFILE_DIR = lib.OUT / "profile"


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S"), msg, flush=True)


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------
# Stage: audit (no training)
# ---------------------------------------------------------------------------------------------
def _load_jsonl(path: Path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def historical_epoch_table():
    rows = []
    for seed in lib.SEEDS:
        for kind, arm in (("da", "da"), ("neural_correction", "nc")):
            d = lib.HISTORICAL / f"seed{seed}" / kind / "formal"
            train = _load_jsonl(d / "training.jsonl"); val = _load_jsonl(d / "validation.jsonl")
            res = json.loads((d / "result.json").read_text())
            epochs = sorted({r["epoch"] for r in train})
            for e in epochs:
                tr = [r for r in train if r["epoch"] == e]
                v = next((r for r in val if r.get("step") == (e + 1) * lib.TRAIN_CYCLES), None)
                if v is None:
                    continue
                rows.append({"seed": seed, "arm": arm, "epoch": e + 1, "step": v["step"],
                             "train_loss_mean_logged": float(np.mean([r["train_loss"] for r in tr])),
                             "gradient_norm_mean_logged": float(np.mean([r["gradient_norm"] for r in tr])),
                             "clip_fraction_logged": float(np.mean([r["gradient_norm"] > 1.0 for r in tr])),
                             "compute_seconds_epoch_est": float(np.sum([r["step_seconds"] for r in tr]) * (lib.TRAIN_CYCLES / len(tr))),
                             "val_score": v["score"], "val_t2m_rmse_K": v["physical_rmse_by_channel"]["2m_temperature"],
                             "val_u10": v["physical_rmse_by_channel"]["10m_u_component_of_wind"],
                             "val_mslp": v["physical_rmse_by_channel"]["mean_sea_level_pressure"],
                             "learning_rate": v["learning_rate"], "peak_memory_MiB": tr[-1]["peak_memory_MiB"]})
            last3 = [r for r in rows if r["seed"] == seed and r["arm"] == arm][-3:]
            rows_summary = {"seed": seed, "arm": arm, "best_step": res["best_step"], "steps": res["steps"],
                            "score_last3_change": last3[-1]["val_score"] - last3[0]["val_score"],
                            "t2m_last3_change": last3[-1]["val_t2m_rmse_K"] - last3[0]["val_t2m_rmse_K"],
                            "score_last": res["selected_validation"]["score"],
                            "t2m_last": res["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"],
                            "parameters": res["parameters"], "convolution_sha256": res.get("convolution_sha256"),
                            "loss_statistics_sha256": res.get("loss_statistics_sha256"),
                            "wall_seconds": res["wall_seconds"], "training_compute_seconds": res["training_compute_seconds"],
                            "peak_memory_MiB": res["peak_memory_MiB"], "signature_data": res["signature"]["data"]}
            rows.append(rows_summary)
    return [r for r in rows if "epoch" in r], [r for r in rows if "epoch" not in r]


def historical_artifact_hashes():
    out = {}
    for seed in lib.SEEDS:
        for kind in ("da", "neural_correction"):
            d = lib.HISTORICAL / f"seed{seed}" / kind / "formal"
            out[f"seed{seed}/{kind}"] = {
                "path": str(d.resolve()),
                **{f: {"sha256": lib.sha256_file(d / f), "bytes": (d / f).stat().st_size} for f in ("config.json", "result.json", "best.pt", "last.pt", "validation.jsonl", "training.jsonl")},
                "step_checkpoints": len(list(d.glob("step_*.pt"))),
                "best_equals_last": lib.sha256_file(d / "best.pt") == lib.sha256_file(d / "last.pt"),
            }
    return out


def observation_density(sample_cycles, device="cuda"):
    """Pre-truncation neighbourhood statistics on a fixed sample of cycles (token cache only)."""
    import torch
    cache = lib.ROOT / "outputs/metar_multivar_cache" / "c5574974c8168918428042708031d3da822f12d9e427326f3411f4d571df9e32"
    rows = []
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lat = torch.linspace(90, -90, 121, device=dev); lon = torch.arange(240, device=dev, dtype=torch.float32) * 1.5
    glat, glon = torch.meshgrid(lat, lon, indexing="ij")
    la, lo = torch.deg2rad(glat.reshape(-1)), torch.deg2rad(glon.reshape(-1))
    grid = torch.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)
    cosine = float(np.cos(1000.0 / 6371.0))
    for split, stamp in sample_cycles:
        s = torch.load(cache / f"{stamp}.pt", map_location="cpu", weights_only=False)
        mask = s["observation_mask"].bool() if "observation_mask" in s else torch.ones(len(s["obs_values"]), dtype=torch.bool)
        loc = s["obs_locations"][mask].to(dev)
        la, lo = torch.deg2rad(loc[:, 0]), torch.deg2rad(loc[:, 1])
        xyz = torch.stack((la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()), -1)
        sim = grid @ xyz.T                                     # (29040, n)
        within = (sim >= cosine)                               # pre-truncation neighbours within 1000 km
        count = within.sum(1)
        sel = sim.topk(min(80, xyz.shape[0]), dim=1).indices
        sel_valid = torch.gather(within, 1, sel)
        stations = np.array(s["context_station_ids"])[mask.numpy()] if "context_station_ids" in s and len(s["context_station_ids"]) == int(mask.sum()) else None
        sel_stations = None
        vars_ = s["obs_variables"][mask].numpy()
        if stations is not None:
            st = torch.tensor(np.unique(stations, return_inverse=True)[1], device=dev)
            sel_st = torch.gather(st[None].expand(sel.shape[0], -1), 1, sel)
            sel_st = torch.where(sel_valid, sel_st, torch.tensor(-1, device=dev))
            srt = sel_st.sort(dim=1).values
            dup = (srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)
            stations = {"uniq": (srt >= 0).sum(1) - dup.sum(1)}  # distinct stations among selected valid tokens
        rows.append({"split": split, "valid_time": str(s["valid_time"]), "n_valid_tokens": int(mask.sum()),
                     "n_context_stations": len(set(s["context_station_ids"])) if "context_station_ids" in s else None,
                     "n_heldout_stations": len(set(s["heldout_station_ids"])) if "heldout_station_ids" in s else None,
                     "tokens_by_variable": {str(v): int((vars_ == v).sum()) for v in range(5)},
                     "grid_points_with_zero_neighbours": int((count == 0).sum()),
                     "grid_points_over_80_pre_truncation": int((count > 80).sum()),
                     "fraction_queries_over_80": float((count > 80).float().mean()),
                     "neighbour_count_median": float(count.float().median()),
                     "neighbour_count_p95": float(count.float().quantile(0.95)), "neighbour_count_max": int(count.max()),
                     "selected_distinct_stations_mean_over80": float(stations["uniq"][count > 80].float().mean()) if stations is not None and (count > 80).any() else None,
                     "selected_distinct_stations_min_over80": float(stations["uniq"][count > 80].float().min()) if stations is not None and (count > 80).any() else None,
                     "selected_distinct_stations_mean_all": float(stations["uniq"].float().mean()) if stations is not None else None,
                     "selected_valid_tokens_mean_over80": float(sel_valid.sum(1)[count > 80].float().mean()) if (count > 80).any() else None,
                     "selected_valid_tokens_mean_all": float(sel_valid.sum(1).float().mean())})
    return rows


def stage_audit(args):
    import torch
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    log("audit: historical epoch table")
    epochs, summary = historical_epoch_table()
    (AUDIT_DIR / "historical_epochs.json").write_text(json.dumps(epochs, indent=1))
    (AUDIT_DIR / "historical_summary.json").write_text(json.dumps(summary, indent=1))
    hashes = historical_artifact_hashes()
    (AUDIT_DIR / "historical_artifact_hashes.json").write_text(json.dumps(hashes, indent=1))
    # plot per-epoch curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for seed in lib.SEEDS:
        for arm, color in (("nc", "tab:blue"), ("da", "tab:red")):
            rows = [r for r in epochs if r["seed"] == seed and r["arm"] == arm]
            style = "-" if seed == 42 else "--"
            axes[0].plot([r["epoch"] for r in rows], [r["val_score"] for r in rows], style, color=color, label=f"{arm.upper()} s{seed}")
            axes[1].plot([r["epoch"] for r in rows], [r["val_t2m_rmse_K"] for r in rows], style, color=color, label=f"{arm.upper()} s{seed}")
        ncr = [r for r in epochs if r["seed"] == seed and r["arm"] == "nc"]; dar = [r for r in epochs if r["seed"] == seed and r["arm"] == "da"]
        axes[2].plot([r["epoch"] for r in ncr], [n["val_t2m_rmse_K"] - d["val_t2m_rmse_K"] for n, d in zip(ncr, dar)], style, color="tab:green", label=f"NC−DA T2M s{seed}")
        axes[2].plot([r["epoch"] for r in ncr], [n["val_score"] - d["val_score"] for n, d in zip(ncr, dar)], style, color="tab:purple", label=f"NC−DA score s{seed}")
    axes[0].set_title("2021 82-ch balanced score (lower=better)"); axes[1].set_title("2021 T2M RMSE (K)"); axes[2].set_title("NC − DA (positive = DA better)")
    for ax in axes: ax.set_xlabel("epoch (4,384 steps each)"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=7); axes[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(AUDIT_DIR / "historical_da12_epoch_curves.png", dpi=130); plt.close(fig)

    log("audit: data / signature verification")
    sig_now = lib.dataset_signatures()
    prep_hist = json.loads((lib.AIFS_EXP / "preparation.json").read_text())
    manifest = json.loads((lib.AIFS_EXP / "backgrounds/manifest.json").read_text())
    norm = json.loads((lib.AIFS_EXP / "normalization.json").read_text())
    stats = lib.loss_statistics()
    token_cache = lib.ROOT / "outputs/metar_multivar_cache" / "c5574974c8168918428042708031d3da822f12d9e427326f3411f4d571df9e32"
    token_count = len(list(token_cache.glob("*.pt")))
    data_audit = {
        "git_head": git_head(), "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dataset_signatures_current": sig_now,
        "dataset_signatures_historical_preparation_json": prep_hist["signatures"],
        "signatures_match_historical": sig_now == prep_hist["signatures"],
        "backgrounds_manifest": {"path": str((lib.AIFS_EXP / "backgrounds/manifest.json").resolve()), "complete": manifest.get("complete"),
                                 "n_samples": manifest.get("n_samples"), "sha256": lib.sha256_file(lib.AIFS_EXP / "backgrounds/manifest.json"),
                                 "historical_sha256": prep_hist.get("backgrounds_manifest_sha256"),
                                 "checkpoint_sha256": manifest.get("checkpoint_sha256")},
        "normalization": {"path": str((lib.AIFS_EXP / "normalization.json").resolve()), "sha256": lib.sha256_file(lib.AIFS_EXP / "normalization.json"),
                          "train_cycles": norm.get("train_cycles"), "channel_names_ok": norm.get("channel_names") == __import__("offgrid_da.data.full_state_data", fromlist=["CHANNELS"]).CHANNELS},
        "loss_statistics": {"path": str(lib.LOSS_STATS), "sha256": lib.sha256_file(lib.LOSS_STATS), "cycles": stats.get("cycles"), "complete": stats.get("complete")},
        "metar_token_cache": {"path": str(token_cache), "files": token_count},
        "legacy_sample_cache": {s: len(list((lib.ROOT / "outputs/da_sample_cache").glob(f"*/{'arches_2018*' if s == 'train' else 'arches_2021*'}.pt"))) for s in ("train", "val")},
    }
    (AUDIT_DIR / "data_audit.json").write_text(json.dumps(data_audit, indent=1))

    log("audit: historical numbers (2021 full / 2022 00Z / heldout)")
    step7 = json.loads((lib.ROOT / "outputs/step7_nc_gain_da12/summary.json").read_text())
    step8 = json.loads((lib.ROOT / "outputs/step8_heldout_station_td_mask_da12/summary.json").read_text())
    # recompute 2022 daily-00Z delta from per-cycle file (fixed full sample of 365)
    pc = _load_jsonl(lib.ROOT / "outputs/step7_nc_gain_da12/per_cycle_2022_o0.jsonl")
    sse = {g: np.array([r["t2m_sse"][g] for r in pc]) for g in ("nc12_s42", "nc12_s43", "da12_s42", "da12_s43")}
    w = np.array([r["t2m_w"] for r in pc])
    rm = {g: float(np.sqrt(v.sum() / w.sum())) for g, v in sse.items()}
    delta = {g: rm[f"nc12_{g}"] - rm[f"da12_{g}"] for g in ("s42", "s43")}
    hist_2021 = {(r["seed"], r["arm"]): r["t2m_last"] for r in summary}
    rec = {"per_cycle_2022_rows": len(pc), "rmse_2022_recomputed": rm, "delta_2022_recomputed": delta,
           "delta_2022_mean_recomputed": float(np.mean(list(delta.values()))),
           "delta_2022_mean_recorded": step7["years"]["2022"]["delta_K"]["mean"],
           "delta_2021_mean_recorded": step7["years"]["2021"]["delta_K"]["mean"],
           "heldout_G_recorded": step8["vs_metar"]["pooled"]["G"],
           "hist_2021_fullyear_by_seed": {f"{k[0]}/{k[1]}": v for k, v in hist_2021.items()},
           "hist_2021_NC_mean": float(np.mean([hist_2021[(s, "nc")] for s in lib.SEEDS])),
           "hist_2021_DA_mean": float(np.mean([hist_2021[(s, "da")] for s in lib.SEEDS]))}
    (AUDIT_DIR / "historical_numbers.json").write_text(json.dumps(rec, indent=1, default=str))

    log("audit: observation density (fixed sample)")
    rows = []
    stamps = sorted(p.stem for p in token_cache.glob("*.pt"))
    train = [s for s in stamps if s.startswith(("2018", "2019", "2020"))]; val = [s for s in stamps if s.startswith("2021")]; y2022 = [s for s in stamps if s.startswith("2022")]
    rng = np.random.default_rng(20261213)
    sample = [("train", train[i]) for i in sorted(rng.choice(len(train), 48, replace=False))] + \
             [("val", val[i]) for i in sorted(rng.choice(len(val), 24, replace=False))] + \
             [("2022_00Z", s) for s in y2022 if s.endswith("T00")][:60]
    dens = observation_density(sample)
    (AUDIT_DIR / "observation_density.json").write_text(json.dumps(dens, indent=1))
    dens_summary = {}
    for split in ("train", "val", "2022_00Z"):
        rr = [r for r in dens if r["split"] == split]
        dens_summary[split] = {"n_cycles": len(rr), "valid_tokens_min_med_max": [int(min(r["n_valid_tokens"] for r in rr)), float(np.median([r["n_valid_tokens"] for r in rr])), int(max(r["n_valid_tokens"] for r in rr))],
                               "context_stations_med": float(np.median([r["n_context_stations"] for r in rr])), "heldout_stations_med": float(np.median([r["n_heldout_stations"] for r in rr])),
                               "fraction_queries_over_80_mean": float(np.mean([r["fraction_queries_over_80"] for r in rr])),
                               "fraction_queries_over_80_max": float(np.max([r["fraction_queries_over_80"] for r in rr])),
                               "neighbour_count_median_mean": float(np.mean([r["neighbour_count_median"] for r in rr])),
                               "grid_points_zero_neighbours_mean": float(np.mean([r["grid_points_with_zero_neighbours"] for r in rr])),
                               "selected_distinct_stations_mean_over80": float(np.mean([r["selected_distinct_stations_mean_over80"] for r in rr if r["selected_distinct_stations_mean_over80"] is not None])) if any(r["selected_distinct_stations_mean_over80"] is not None for r in rr) else None,
                               "selected_distinct_stations_min_over80": float(np.min([r["selected_distinct_stations_min_over80"] for r in rr if r["selected_distinct_stations_min_over80"] is not None])) if any(r["selected_distinct_stations_min_over80"] is not None for r in rr) else None,
                               "tokens_by_variable_mean": {str(v): float(np.mean([r["tokens_by_variable"][str(v)] for r in rr])) for v in range(5)},
                               "sparsest_cycles": sorted(rr, key=lambda r: r["n_valid_tokens"])[:3]}
    (AUDIT_DIR / "observation_density_summary.json").write_text(json.dumps(dens_summary, indent=1))

    log("audit: NC-Wide search")
    wide = {s: lib.search_nc_wide_dim(s) for s in lib.SCALES}
    (AUDIT_DIR / "nc_wide_search.json").write_text(json.dumps(wide, indent=1))
    params = {}
    for s in lib.SCALES:
        for arm in ("da", "nc"):
            m = lib.make_model(arm, s, 42); params[f"{s}/{arm}"] = lib.parameter_report(m)
    (AUDIT_DIR / "parameter_counts.json").write_text(json.dumps(params, indent=1))

    # markdown
    md = []
    md.append("# Step 8.5 历史审计 A（不重训）\n")
    md.append(f"生成：{time.strftime('%Y-%m-%d %H:%M')}；git {data_audit['git_head']}；机器 {data_audit['platform']}；GPU {data_audit['gpu']}；torch {data_audit['torch']}\n")
    md.append("## A.1 da_12 四臂逐 epoch（2021 全 1460 周期验证）\n")
    md.append("| seed | arm | epoch | train loss(均值, 每20步记录) | grad norm | 裁剪率(>1.0) | 计算秒/epoch(估) | val score | T2M K | lr | 显存 MiB |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in epochs:
        md.append(f"| {r['seed']} | {r['arm']} | {r['epoch']} | {r['train_loss_mean_logged']:.5f} | {r['gradient_norm_mean_logged']:.3f} | {r['clip_fraction_logged']:.3f} | {r['compute_seconds_epoch_est']:.0f} | {r['val_score']:.6f} | {r['val_t2m_rmse_K']:.6f} | {r['learning_rate']:.2e} | {r['peak_memory_MiB']:.0f} |")
    md.append("\n注：train loss 为 da_09 冻结权重的 82 通道 balanced loss（无量纲），val score 为同权重的 82 通道 RMSE（无量纲，sqrt 口径），二者量纲一致可直接比较趋势；每 epoch 墙钟时间历史未记录，只有每步计算时间（step_seconds，每 20 步记录一次），墙钟 = 计算 + 数据等待 + 验证。裁剪率只能由记录步的梯度范数推断（每 20 步 1 个样本）。\n")
    md.append("## A.2 四臂最佳步与配对初始化\n")
    md.append("| seed | arm | best_step | steps | last-3 score 变化 | last-3 T2M 变化 | 末步 score | 末步 T2M | 参数 | 卷积初始化 sha | loss stats sha | 墙钟 s | 计算 s |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in summary:
        md.append(f"| {r['seed']} | {r['arm']} | {r['best_step']} | {r['steps']} | {r['score_last3_change']:+.6f} | {r['t2m_last3_change']:+.6f} | {r['score_last']:.6f} | {r['t2m_last']:.6f} | {r['parameters']:,} | `{r['convolution_sha256'][:16]}…` | `{r['loss_statistics_sha256'][:16]}…` | {r['wall_seconds']:.0f} | {r['training_compute_seconds']:.0f} |")
    md.append("\n## A.3 历史数字复核\n")
    md.append(f"- 2021 全时次（1460 周期，每种子池化后两种子算术平均）：见上表末步 T2M。")
    md.append(f"- 2022 每日 00Z（365 周期）由 per_cycle_2022_o0.jsonl 复算：{json.dumps({k: round(v, 6) for k, v in rm.items()})}；Δ=RMSE(NC)−RMSE(DA) s42 {delta['s42']:.6f} / s43 {delta['s43']:.6f} / 均 {np.mean(list(delta.values())):.6f} K（历史记录 2022 {rec['delta_2022_mean_recorded']:.6f}，2021 {rec['delta_2021_mean_recorded']:.6f}）。两个年份不相减估计相位效应。")
    md.append(f"- 留出站 G（2022 00Z，按报告）：历史 step8 summary.json 记录 {json.dumps(rec['heldout_G_recorded'])}（报告值 G 均 0.00953 K；本轮未重算，复用既有充分统计量）。")
    md.append(f"- 2021 全时次两种子平均：NC {rec['hist_2021_NC_mean']:.6f} K，DA {rec['hist_2021_DA_mean']:.6f} K（历史 0.377722 / 0.375962）。\n")
    md.append("## A.4 观测密度（固定样本；截断前统计）\n")
    md.append("```json\n" + json.dumps(dens_summary, indent=1, ensure_ascii=False) + "\n```\n")
    md.append("## A.5 数据与签名核验\n")
    md.append("```json\n" + json.dumps(data_audit, indent=1, ensure_ascii=False) + "\n```\n")
    md.append("## 产物哈希\n")
    md.append("```json\n" + json.dumps(hashes, indent=1) + "\n```\n")
    # ---- narrative findings (A.5 of the plan) ------------------------------------------------
    best_all_last = all(r["best_step"] == r["steps"] for r in summary)
    conv_pair = {s: len({r["convolution_sha256"] for r in summary if r["seed"] == s}) == 1 for s in lib.SEEDS}
    still_improving = all(r["score_last3_change"] < 0 and r["t2m_last3_change"] < 0 for r in summary)
    nc_da_last = {s: (next(r for r in summary if r["seed"] == s and r["arm"] == "nc")["t2m_last"] - next(r for r in summary if r["seed"] == s and r["arm"] == "da")["t2m_last"]) for s in lib.SEEDS}
    hist_cfg = json.loads((lib.HISTORICAL / "seed42/da/formal/config.json").read_text())
    hist_cfg_nc = json.loads((lib.HISTORICAL / "seed42/neural_correction/formal/config.json").read_text())
    cfg_diff = {k: (hist_cfg.get(k), hist_cfg_nc.get(k)) for k in set(hist_cfg) | set(hist_cfg_nc) if hist_cfg.get(k) != hist_cfg_nc.get(k)}
    md.append("## A.6 审计判读（配置偏差 / 数据缺口 / 训练是否仍在改善）\n")
    md.append(f"1. **四臂最佳步均为末步 43,840**：{best_all_last}。末 3 个 epoch 的 score 变化全部为负（{still_improving}），T2M 同样仍在下降（DA s42 −0.00098 K、s43 −0.00095 K；NC s42 −0.00082、s43 −0.00114），且 cosine 学习率已降到 1.5e−5。这说明历史 10 epoch 预算下验证曲线**尚未走平**，只支持「值得测试延长预算」，不构成「延长一定更好」的证据（延长同时改变余弦日程形状）。\n")
    md.append(f"2. **配对初始化可由日志证实**：DA 与 NC 的 `result.json.convolution_sha256` 按 seed 逐一相同（{conv_pair}）；损失统计 sha 四臂同（`bb22d606…`）。**样本顺序只能由当前代码重建**：历史未记录样本序列哈希；`error_balanced_trainer.py` 用 `torch.Generator().manual_seed(seed + epoch)` 生成 `randperm(4384)`，DA 与 NC 同 seed 同顺序（代码证实，非日志证实）。本轮预注册改为每 epoch 落盘 `sample_order_sha256`。\n")
    md.append(f"3. **DA 与 NC 的 config.json 差异**：{cfg_diff}（仅 name）。模型/优化/预算逐字段相同。\n")
    md.append(f"4. **历史配置与 Step 8.5 协议的偏差**：epochs 10→30、patience 4→31（禁早停）、query_chunk 256→1024（执行参数，前向逐位相同，见 profile）、loader_workers 2→4（I/O 参数）、swanlab 关闭。其余（lr 3e−4、wd 0.01、warmup 200、余弦至 5%、裁剪 1.0、TF32 关闭、batch 1、balanced loss、验证 metric）逐字段继承。\n")
    md.append(f"5. **数据缺口**：(a) 数据集签名与历史 `preparation.json` 不同（T2M 两族与 AIFS 背景在本机重生成、非逐位一致），历史训练臂不可 `--resume`，本轮全部从头训练并在新签名下登记；(b) 训练集存在稀疏周期，如 2020-12-01 18Z 仅 4,508 token / 1,143 站（正常约 16,000 / 3,800），属 METAR 源端缺口，**未剔除**（与历史一致，保持可比）；(c) 每周期约 16% 的格点在截断前有 >80 个 1,000 km 内 token，top-80 后实际只覆盖约 19 个独立站（最少 16）——80 是 token 上限而非站数上限，这是冻结结构的一部分，本轮不改。\n")
    md.append(f"6. **I/O 特征**：NC 臂计算仅 617–904 s 但墙钟 11,530–12,040 s（数据等待 ≈95%），DA 臂计算 30,032–30,540 s、墙钟 34,069–34,721 s。单卡顺序排队时 NC 几乎不占 GPU，可与同 (scale, seed) 的 DA 并行跑在同一张卡上（见 profile）。\n")
    md.append(f"7. **历史 NC−DA（2021 全年 T2M）**：s42 {nc_da_last[42]:.6f} K，s43 {nc_da_last[43]:.6f} K，均 {np.mean(list(nc_da_last.values())):.6f} K。\n")
    md.append(f"8. **裁剪率**：DA 从 0.99（epoch 1）单调降到 0.73–0.76（epoch 10），NC 0.80–0.83——梯度范数长期高于 1.0，裁剪在大部分步生效；这是历史实际配置的一部分，本轮不改。\n")
    (AUDIT_DIR / "audit.md").write_text("\n".join(md))
    log("audit done")


# ---------------------------------------------------------------------------------------------
# Stage: prepare (configs + preparation.json + signatures)
# ---------------------------------------------------------------------------------------------
def write_preparation():
    lib.OUT.mkdir(parents=True, exist_ok=True)
    sig = lib.dataset_signatures()
    prep = {"complete": True, "signatures": sig, "loss_statistics_sha256": lib.sha256_file(lib.LOSS_STATS),
            "backgrounds_manifest_sha256": lib.sha256_file(lib.AIFS_EXP / "backgrounds/manifest.json"),
            "normalization_sha256": lib.sha256_file(lib.AIFS_EXP / "normalization.json"),
            "note": "step8_5_scaling_da12: same data pipeline as single_da_12 (ExpData), signatures recomputed on this machine; "
                    "historical preparation.json signatures differ because T2M background families were regenerated (not bit-identical).",
            "git_head": git_head()}
    lib.atomic_json(lib.OUT / "preparation.json", prep)
    return prep


def write_configs(loader_workers=4):
    for scale in lib.SCALES:
        for arm in lib.MAIN_ARMS:
            for seed in lib.SEEDS:
                d = lib.run_dir(scale, arm, seed); d.mkdir(parents=True, exist_ok=True)
                cfg = lib.build_config(arm, scale, seed, loader_workers=loader_workers)
                p = d / "config.json"
                if p.exists() and json.loads(p.read_text()) != cfg:
                    raise SystemExit(f"config drift for {d}: refusing to overwrite")
                if not p.exists():
                    p.write_text(json.dumps(cfg, indent=1) + "\n")


def stage_prepare(args):
    prep = write_preparation()
    write_configs(loader_workers=args.loader_workers)
    log(f"prepare: preparation.json + configs written under {lib.OUT}")
    print(json.dumps(prep, indent=1))


# ---------------------------------------------------------------------------------------------
# helpers for smoke / profile / train
# ---------------------------------------------------------------------------------------------
def _train_cmd(scale, arm, seed, out: Path, prep: Path, trial=False, resume=None, cfg_path=None):
    cmd = [PY, "-u", str(ROOT / "scripts/train_step8_5_scaling.py"), "--config", str(cfg_path or lib.run_dir(scale, arm, seed) / "config.json"),
           "--preparation", str(prep), "--output", str(out), "--arm", arm] + (["--trial"] if trial else [])
    if resume:
        cmd += ["--resume", str(resume)]
    return cmd


def _gpu_free(gpu):
    out = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).split(",")
    return int(out[0]), int(out[1])


def stage_smoke(args):
    """Short trial of one arm in an isolated directory (never the formal run dir)."""
    out = SMOKE_DIR / f"{args.scale}_{args.arm}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = lib.build_config(args.arm, args.scale, args.seed, loader_workers=2)
    cfg["trial_steps"] = args.steps; cfg["trial_validate_every"] = args.steps; cfg["trial_validation_cycles"] = args.val_cycles
    cfg["log_every_steps"] = 1
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    prep = lib.OUT / "preparation.json"
    if not prep.exists():
        prep = write_preparation()
    cmd = _train_cmd(args.scale, args.arm, args.seed, out, prep, trial=True, cfg_path=out / "config.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    log("smoke: " + " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    log(f"smoke rc={rc}")
    sys.exit(rc)


def stage_train(args):
    """One formal run; resumes from last.pt when the signature matches."""
    scale, arm, seed = args.scale, args.arm, args.seed
    d = lib.run_dir(scale, arm, seed)
    if (d / "result.json").exists():
        log(f"already complete: {d}"); return 0
    cfg_path = ensure_config(scale, arm, seed, args.loader_workers)
    resume = d / "last.pt" if (d / "last.pt").exists() else None
    cmd = _train_cmd(scale, arm, seed, d, lib.OUT / "preparation.json", resume=resume, cfg_path=cfg_path)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    log("train: " + " ".join(cmd) + (f"  (resume={resume})" if resume else ""))
    rc = subprocess.call(cmd, env=env)
    log(f"train rc={rc} for {d}")
    sys.exit(rc)


# Pre-registered run order (implemented by the loop in stage_queue): per scale tiny -> small -> base,
# seed 42 pair (NC + DA) first, then seed 43 pair; D stage after selection.


def ensure_config(scale, arm, seed, loader_workers=4):
    """Write the frozen config for (scale, arm, seed) once; refuse to overwrite a different one."""
    d = lib.run_dir(scale, arm, seed); d.mkdir(parents=True, exist_ok=True)
    wide = None
    if arm == "nc_wide":
        wide = json.loads((AUDIT_DIR / "nc_wide_search.json").read_text())[scale]["chosen"]["dim"]
    cfg = lib.build_config(arm, scale, seed, wide_dim=wide, loader_workers=loader_workers)
    p = d / "config.json"
    if p.exists():
        if json.loads(p.read_text()) != cfg:
            raise SystemExit(f"config drift for {d}: refusing to overwrite")
    else:
        p.write_text(json.dumps(cfg, indent=1) + "\n")
    return p


def _spawn(scale, arm, seed, gpu, log_path):
    d = lib.run_dir(scale, arm, seed)
    ensure_config(scale, arm, seed)
    resume = d / "last.pt" if (d / "last.pt").exists() else None
    cmd = _train_cmd(scale, arm, seed, d, lib.OUT / "preparation.json", resume=resume)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    logf = open(log_path, "ab")
    p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ROOT))
    return p, logf, cmd


def stage_queue(args):
    """Persistent sequential driver on one GPU.  NC (GPU-light) runs concurrently with the DA of the
    same (scale, seed) on the same card; the pair must finish before the next pair starts.
    After the 12 main runs: selection -> D stage (NC-Wide + DA-Metadata, 2 seeds)."""
    lib.OUT.mkdir(parents=True, exist_ok=True)
    lock = lib.OUT / "queue.lock"
    if lock.exists():
        old = lock.read_text().strip()
        try:
            os.kill(int(old), 0); log(f"queue already running pid={old}"); return 0
        except Exception:
            pass
    lock.write_text(str(os.getpid()))
    status_path = lib.OUT / "queue_status.json"
    write_configs(loader_workers=args.loader_workers)
    state = {"pid": os.getpid(), "gpu": args.gpu, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": "main", "pairs": [],
             "restarts": []}
    if status_path.exists():  # keep the history of earlier queue processes
        old = json.loads(status_path.read_text())
        state["restarts"] = old.get("restarts", []) + [{k: old.get(k) for k in ("pid", "started", "finished", "phase")}]
        state["pairs"] = old.get("pairs", [])
    try:
        def run_pair(scale, seed, arms, retries=1):
            codes = {}
            for attempt in range(retries + 1):
                procs = {}
                todo = tuple(a for a in arms if codes.get(a, 1) != 0)
                if not todo:
                    break
                for arm in todo:
                    lp = lib.OUT / "logs" / f"{scale}_{arm}_s{seed}.log"; lp.parent.mkdir(exist_ok=True)
                    if (lib.run_dir(scale, arm, seed) / "result.json").exists():
                        codes[arm] = 0; log(f"skip complete {scale}/{arm}/s{seed}"); continue
                    p, lf, cmd = _spawn(scale, arm, seed, args.gpu, lp); procs[arm] = (p, lf); log(f"spawn {scale}/{arm}/s{seed} pid={p.pid} attempt={attempt + 1}")
                if not procs:
                    break
                state["pairs"].append({"scale": scale, "seed": seed, "arms": list(procs), "attempt": attempt + 1, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
                lib.atomic_json(status_path, state)
                while procs:
                    for arm, (p, lf) in list(procs.items()):
                        rc = p.poll()
                        if rc is not None:
                            lf.close(); codes[arm] = rc; del procs[arm]; log(f"done {scale}/{arm}/s{seed} rc={rc}")
                    time.sleep(30)
                state["pairs"][-1].update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "rc": {a: codes[a] for a in codes}})
                lib.atomic_json(status_path, state)
            return codes
        def pair_ok(scale, seed):
            """Technical gate: both arms of the pair completed with all trainer checks passed."""
            for arm in ("nc", "da"):
                p = lib.run_dir(scale, arm, seed) / "result.json"
                if not p.exists():
                    return False
                r = json.loads(p.read_text())
                if not all(bool(v) for k, v in r["checks"].items() if isinstance(v, bool)):
                    return False
            return True
        def mark_gate(scale, seed, text):
            entry = next((x for x in reversed(state["pairs"]) if x["scale"] == scale and x["seed"] == seed), None)
            if entry is None:
                entry = {"scale": scale, "seed": seed, "arms": [], "note": "already complete before this queue process"}; state["pairs"].append(entry)
            entry["gate"] = text; lib.atomic_json(status_path, state)
        # scales of the main line per phase: "tiny" (added 2026-12-13, Tiny-only completion) / "main" / "all"
        scales = {"tiny": ("tiny",), "main": ("tiny", "small", "base"), "all": ("tiny", "small", "base"), "d": ()}[args.phase]
        for scale in scales:
            if True:
                run_pair(scale, 42, ("nc", "da"))
                if not pair_ok(scale, 42):
                    log(f"seed-42 pair of {scale} failed its technical gate; seed 43 of this scale is NOT started")
                    mark_gate(scale, 42, "FAILED -> s43 skipped"); continue
                mark_gate(scale, 42, "passed")
                run_pair(scale, 43, ("nc", "da"))
        if args.phase in ("all", "d"):
            state["phase"] = "select"; lib.atomic_json(status_path, state)
            rc = subprocess.call([PY, str(ROOT / "scripts/run_step8_5_scaling.py"), "--stage", "select"], cwd=str(ROOT))
            if rc != 0:
                log("selection failed; D stage not started"); state["phase"] = "select_failed"
            else:
                state["phase"] = "d"; lib.atomic_json(status_path, state)
                sel = json.loads((lib.OUT / "selection.json").read_text()); scale = sel["selected_scale"]
                for seed in lib.SEEDS:
                    codes = run_pair(scale, seed, ("nc_wide", "da_metadata"))
                    if any(c != 0 for c in codes.values()):
                        run_pair(scale, seed, tuple(a for a, c in codes.items() if c != 0))
                state["phase"] = "d_done"
        state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        lib.atomic_json(status_path, state)
    finally:
        lock.unlink(missing_ok=True)
    log("queue finished")


def stage_select(args):
    """Pre-registered selection rule (plan §6.1): lowest mean DA-Raw best validation score per scale;
    ties within 0.1% of the minimum -> the smaller scale."""
    rows = []
    for scale in lib.SCALES:
        for seed in lib.SEEDS:
            p = lib.run_dir(scale, "da", seed) / "result.json"
            if not p.exists():
                rows.append({"scale": scale, "seed": seed, "complete": False}); continue
            r = json.loads(p.read_text())
            rows.append({"scale": scale, "seed": seed, "complete": True, "best_step": r["best_step"], "score": r["selected_validation"]["score"],
                         "t2m": r["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"], "parameters": r["parameters"]})
    complete = {s: all(r.get("complete") for r in rows if r["scale"] == s) for s in lib.SCALES}
    means = {s: float(np.mean([r["score"] for r in rows if r["scale"] == s and r.get("complete")])) for s in lib.SCALES if complete[s]}
    order = ["tiny", "small", "base"]
    if not means:
        raise SystemExit("no scale complete; cannot select")
    best = min(means.values())
    within = [s for s in order if s in means and means[s] <= best * (1 + 0.001)]
    selected = within[0]
    wide = json.loads((AUDIT_DIR / "nc_wide_search.json").read_text())[selected]["chosen"]["dim"]
    sel = {"selected_scale": selected, "rule": "lowest mean DA-Raw best val score; within 0.1% of minimum -> smaller scale",
           "da_mean_best_score_by_scale": means, "complete_by_scale": complete, "no_tolerance_ranking": sorted(means, key=means.get),
           "rows": rows, "nc_wide_dim": wide, "da_metadata": "same DA-Raw model, obs_values_normalized zeroed for valid tokens",
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_head": git_head()}
    lib.atomic_json(lib.OUT / "selection.json", sel)
    print(json.dumps(sel, indent=1))


def stage_status(args):
    out = {"queue": json.loads((lib.OUT / "queue_status.json").read_text()) if (lib.OUT / "queue_status.json").exists() else None}
    runs = []
    for p in sorted(lib.OUT.glob("runs/*/*/seed*/")):
        rj = p / "result.json"; ep = p / "epochs.jsonl"; tj = p / "training.jsonl"
        row = {"run": str(p.relative_to(lib.OUT))}
        if rj.exists():
            r = json.loads(rj.read_text()); row.update(status="complete", best_step=r["best_step"], score=r["selected_validation"]["score"], t2m=r["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"], wall_h=round(r["wall_seconds"] / 3600, 2))
        else:
            n = len(tj.read_text().splitlines()) if tj.exists() else 0
            last = json.loads(tj.read_text().splitlines()[-1])["step"] if n else 0
            e = len(ep.read_text().splitlines()) if ep.exists() else 0
            row.update(status="running-or-interrupted", step=last, epochs_done=e)
        runs.append(row)
    out["runs"] = runs
    try:
        out["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception:
        pass
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("audit", "prepare", "smoke", "profile", "train", "queue", "select", "status"))
    ap.add_argument("--scale", default="tiny", choices=list(lib.SCALES))
    ap.add_argument("--arm", default="nc", choices=("nc", "da", "nc_wide", "da_metadata"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--loader-workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=256, help="smoke trial steps")
    ap.add_argument("--val-cycles", type=int, default=16, help="smoke validation cycles")
    ap.add_argument("--phase", default="all", choices=("tiny", "main", "d", "all"),
                    help="tiny = Tiny pairs only (no selection, no Small/Base, no D stage); main = all three scales; all = main + select + D")
    args = ap.parse_args()
    {"audit": stage_audit, "prepare": stage_prepare, "smoke": stage_smoke, "train": stage_train,
     "queue": stage_queue, "select": stage_select, "status": stage_status,
     "profile": lambda a: __import__("profile_step8_5_scaling").main(["--gpu", str(a.gpu), "--loader-workers", str(a.loader_workers)])}[args.stage](args)


if __name__ == "__main__":
    main()
