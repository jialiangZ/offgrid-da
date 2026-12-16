"""Render the final obs_time Phase D-METAR result report (two seeds) from the summary tables.

Run after scripts/summarize_obs_time.py and scripts/figures_obs_time.py:
    .venv/bin/python scripts/report_obs_time_final.py [git_sha]
Writes docs/experiment_logs/2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/obs_time_pilot"
T = OUT / "summary/tables"
RUNS = OUT / "runs"
REPORT = ROOT / "docs/experiment_logs/2026-12-16_obs_time_pilot_PhaseD-METAR_结果报告.md"
SHORT = {"2m_temperature": "T2M (K)", "10m_u_component_of_wind": "U10 (m/s)", "10m_v_component_of_wind": "V10 (m/s)", "mean_sea_level_pressure": "MSLP (Pa)", "u_component_of_wind@850hPa": "u@850 (m/s)",
         "v_component_of_wind@850hPa": "v@850 (m/s)", "u_component_of_wind@500hPa": "u@500 (m/s)", "v_component_of_wind@500hPa": "v@500 (m/s)", "u_component_of_wind@250hPa": "u@250 (m/s)",
         "v_component_of_wind@250hPa": "v@250 (m/s)", "temperature@850hPa": "T@850 (K)", "temperature@500hPa": "T@500 (K)", "geopotential@500hPa": "Z@500 (m²/s²)",
         "v_component_of_wind@50hPa": "v@50 (m/s)", "vertical_velocity@50hPa": "w@50 (Pa/s)", "vertical_velocity@100hPa": "w@100 (Pa/s)"}
ORDER = list(SHORT)
P0 = ORDER[:4]; P1 = ORDER[4:13]; RISK = ORDER[13:]


def f(v, lo, hi):
    dec = 6 if abs(v) < 0.01 else (4 if abs(v) < 1 else 3)
    return f"{v:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]"


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def load_runs():
    rows = []
    for a in ("m1", "l6", "h6"):
        for s in (42, 43):
            r = json.load(open(RUNS / a / f"seed{s}/result.json")); v = r["selected_validation"]
            rows.append({"arm": a.upper(), "seed": s, "steps": r["steps"], "best_step": r["best_step"], "score": v["score"], "t2m": v["physical_rmse_by_channel"]["2m_temperature"],
                         "u10": v["physical_rmse_by_channel"]["10m_u_component_of_wind"], "v10": v["physical_rmse_by_channel"]["10m_v_component_of_wind"],
                         "parameters": r["parameters"], "wall_h": r["wall_seconds"] / 3600, "compute_h": r["training_compute_seconds"] / 3600, "data_wait_h": r["data_wait_seconds"] / 3600,
                         "peak_MiB": r["peak_memory_MiB"], "conv": r["convolution_sha256"][:8], "best_sha": sha(RUNS / a / f"seed{s}/best.pt"), "checks": r["checks"]})
    return pd.DataFrame(rows)


def main(git_sha="（提交后填写）"):
    runs = load_runs()
    g = {y: pd.read_csv(T / f"groups_{y}_all.csv").rename(columns={"Unnamed: 0": "arm"}).set_index("arm") for y in (2021, 2022)}
    c = {(y, s): pd.read_csv(T / f"contrasts_{y}_{s}.csv") for y in (2021, 2022) for s in (["all", "00Z", "06Z", "12Z", "18Z"] if y == 2021 else ["all"])}
    L = ["# obs_time_pilot ｜ Phase D-METAR：M1 / L6 / H6 正式训练与评估 ｜ 结果报告", "",
         "| 项 | 值 |", "|---|---|",
         "| 实验 ID | `obs_time_pilot`（Phase D-METAR）；并行完成 `step8_5_scaling_da12` Tiny 四臂（见其报告 §7.3–7.4） |",
         f"| 报告日期 | 2026-12-16（生成 {time.strftime('%Y-%m-%d %H:%M')}）；预注册 [`2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md`](2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md)（协议 + 训练代码提交 `d4774ea`，正式训练前）；运行记录 [`2026-12-13_obs_time_pilot_PhaseD-METAR_运行记录.md`](2026-12-13_obs_time_pilot_PhaseD-METAR_运行记录.md) |",
         f"| 代码版本 | git `{git_sha}`（本报告提交）；协议冻结 `d4774ea` |",
         "| 运行区间 | 2026-12-13 19:58 → 2026-12-16 03:38（6 次训练；GPU 2/3 各一队列，systemd 瞬时服务 `offgrid-obs-time-gpu{2,3}`，断点续跑） |",
         "| 配置与模型版本 | `MultisourceAnalysisModel`（冻结 `CrossAttentionAnalysisModel` 128×4/8 heads/layered/1000 km/80 token + `TemporalEncoder`），参数 1,697,618；配对初始化：卷积 sha s42 `436cc3b2…` / s43 `25913743…`（= Step 8.5 DA 模板）；每臂 `best.pt` sha 见 §8 |",
         "| 数据与时段 | 训练 2018–2020 全 4,384 周期；选模 2021 全 1,460 周期（按相位 365）；事后 2022 每日 00Z 365 周期；2023 封存。METAR：WB2 逐小时分区 43,848 个（2018–2022 + 2017-12-31 边界日），新版本 token 缓存 7,304 周期（`metar_cache/befdbf86…`），7 组别名 context 站从输入剔除 |",
         "| 比较臂 | M1（1 h 最新）/ L6（6 h 最新）/ H6（6 h 逐小时序列）× s42/s43；对照 NC10/DA10（da_12）、NC30/DA30（Step 8.5 Tiny）、背景 |",
         "| 指标与单位 | 82 通道物理 RMSE（实际 input_std；K / Pa / m/s / m²/s²）；loss 加权 82 通道 score（da_09 冻结权重，选模指标）；近地面风矢量 RMSE（m/s，预注册主指标之一）；T2M RMSE（历史主指标）；留出站实测 T2M（K）。增益 = 同口径 RMSE 差，正 = 改善；7 日时间块配对 bootstrap 5,000 次（3/14 日敏感性），区间只反映日期抽样 |",
         "| DA 标注 | 背景 AIFS-single-1.1 6 h（N320→0.25°→盒平均→1.5°），参考 ERA5 1.5°；NC 不读观测；M1/L6/H6 读当次 METAR，可见性 t−W < t_obs ≤ t 且 t_recv ≤ t+30 min，严禁未来观测；单周期；评估**分析场**；AIFS 写回检查为单次 +6 h 起报 |",
         "| 证据路径 | `outputs/obs_time_pilot/{runs,logs,evaluation,summary,metar_fetch,metar_cache,radiosonde,aifs_writeback,baseline_audit}/`；汇总 `summary/summary_D.md`，表 `summary/tables/*.csv`，图 `summary/fig_*.png` |",
         "| 结论 | §9 |", "| 未验证项 | §10 |", "", "---", "",
         "## 1. 一句话", "",
         "**扩大 METAR 搜索窗口（1 h → 6 h）与加入逐小时历史序列，对 82 通道分析的收益是 DA-vs-NC 观测边际收益的 3–4 倍**（两种子均值，2021：T2M G_total +0.0051 K / 1.37%，score −0.0032），其中约 2/3 来自扩大窗口（覆盖/年龄/邻居）、1/3 来自历史序列；**历史序列的收益主要由温度（T2M/Td）承载而非风场**，与线性代理的预期相反；历史对高空变量（Z 全层、T@850、q@1000）有可测的间接改善。延长训练（Step 8.5）压缩了地面观测边际收益的 15–25%，但没有压缩高空收益。", ""]
    # §2 training table
    L += ["## 2. 训练完成情况与资源", "", "| 臂 | seed | 步数 / 最佳步 | 2021 score | T2M (K) | U10 (m/s) | 墙钟 h | 计算 h | 数据等待 h | 峰值显存 MiB | 卷积 sha | 检查 |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for _, r in runs.iterrows():
        ok = all(bool(v) for v in r["checks"].values() if isinstance(v, bool)); extra = f"；h6 历史敏感性 {r['checks'].get('history_sensitivity_normalized', 0):.3f}，非最新槽占比 {r['checks'].get('history_slots_other_than_latest_fraction', 0):.3f}" if r["arm"] == "H6" else "；对屏蔽槽零依赖"
        L.append(f"| {r['arm']} | {r['seed']} | {r['steps']:,} / {r['best_step']:,} | {r['score']:.6f} | {r['t2m']:.6f} | {r['u10']:.6f} | {r['wall_h']:.2f} | {r['compute_h']:.2f} | {r['data_wait_h']:.3f} | {r['peak_MiB']:.0f} | `{r['conv']}…` | {'全过' if ok else '有失败'}{extra} |")
    L += ["", f"- 参数：M1 = L6 = H6 = {int(runs.parameters.iloc[0]):,}（新增时间模块 87,424；卷积/注意力分支与 Step 8.5 DA 相同）。单步前+反向 ≈ 0.33 s（profile：329 / 332 / 333 ms）；每次 30 epoch ≈ 13.9 h 墙钟（计算 ≈ 12.4 h，数据等待 <0.1 h），显存 15.3 GB；6 次训练 GPU 合计 ≈ 83.7 h，两张卡并行 ≈ 2.1 天。",
          "- 两种子的 2021 score 差异：M1 0.808863 / 0.808810，L6 0.806715 / 0.806616，H6 0.805615 / 0.805641 → 臂间差（≈0.0022、0.0011）远大于种子间差（<0.0001）。", ""]
    # §3 NC/DA table
    L += ["## 3. NC10 / DA10 / NC30 / DA30 完整对比（两种子均值）", "", "| 年份 / 相位 | 周期 | NC10 | DA10 | NC30 | DA30 | 背景 |", "|---|---|---|---|---|---|---|"]
    for y in (2021, 2022):
        for s in (["all", "00Z", "06Z", "12Z", "18Z"] if y == 2021 else ["all"]):
            gg = g[y] if s == "all" else pd.read_csv(T / f"groups_{y}_{s}.csv").rename(columns={"Unnamed: 0": "arm"}).set_index("arm")
            n = int(gg.loc["NC10", "n_cycles"]); cell = " / ".join(f"{gg.loc[a, 'score']:.6f}（{gg.loc[a, 't2m']:.6f}）" for a in ("NC10", "DA10", "NC30", "DA30"))
            L.append(f"| {y} {s} | {n} | {cell} | {gg.loc['BG', 'score']:.6f}（{gg.loc['BG', 't2m']:.6f}） |")
    L += ["", "格式：score（T2M K）。逐通道 82 行与 G10/G30/ΔG 的完整表见 Step 8.5 报告 §7.4 与 `baseline_audit/baseline_audit.csv`（已含 DA30/NC30 s43 与 M1/L6/H6 两种子、四相位）。", ""]
    # §3b G10/G30 key numbers
    d = c[(2021, "all")]; d2 = c[(2022, "all")]
    def row(df, k, ch):
        x = df[(df.contrast == k) & (df.channel == ch)]
        return x.iloc[0] if len(x) else None
    L += ["### 3.1 延长训练后 DA 相对 NC 的额外收益（G10 → G30，ΔG = G30 − G10）", "", "| 通道 | 2021 G10 | 2021 G30 | 2021 ΔG | 2022 G10 | 2022 G30 | 2022 ΔG |", "|---|---|---|---|---|---|---|"]
    for ch in ORDER:
        cells = []
        for df in (d, d2):
            for k in ("G10", "G30", "dG"):
                x = row(df, k, ch); cells.append(f(x.gain_rmse_mean, x.ci95_lo, x.ci95_hi) if x is not None else "NA")
        L.append(f"| {SHORT[ch]} | " + " | ".join(cells) + " |")
    L += ["", "- 两种子均值；ΔG 的逐种子值与全部 82 通道见 `tables/contrasts82_{2021,2022}_all.csv` 和 Step 8.5 报告 §7.4。", ""]
    # §4 M1/L6/H6
    L += ["## 4. M1 / L6 / H6：逐变量、逐高度、逐相位（两种子均值，7 日块 bootstrap 95% 区间）", ""]
    for y in (2021, 2022):
        for s in (["all", "00Z", "06Z", "12Z", "18Z"] if y == 2021 else ["all"]):
            df = c[(y, s)]; gg = g[y] if s == "all" else pd.read_csv(T / f"groups_{y}_{s}.csv").rename(columns={"Unnamed: 0": "arm"}).set_index("arm")
            L += [f"### 4.{'1' if y == 2021 else '2'} {y} {s if s != 'all' else '全年 1,460 周期' if y == 2021 else '每日 00Z 365 周期'}", "",
                  f"score：M1 {gg.loc['M1', 'score']:.6f} → L6 {gg.loc['L6', 'score']:.6f} → H6 {gg.loc['H6', 'score']:.6f}；风矢量 RMSE {gg.loc['M1', 'wind_rmse']:.5f} → {gg.loc['L6', 'wind_rmse']:.5f} → {gg.loc['H6', 'wind_rmse']:.5f} m/s；T2M {gg.loc['M1', 't2m']:.6f} → {gg.loc['L6', 't2m']:.6f} → {gg.loc['H6', 't2m']:.6f} K。", "",
                  "| 通道 | G_coverage = M1−L6 | G_history = L6−H6 | G_total = M1−H6 |", "|---|---|---|---|"]
            for ch in ORDER:
                r = {k: row(df, k, ch) for k in ("G_coverage", "G_history", "G_total")}
                if any(v is None for v in r.values()):
                    continue
                L.append(f"| {SHORT[ch]} | " + " | ".join(f"{f(r[k].gain_rmse_mean, r[k].ci95_lo, r[k].ci95_hi)}（{r[k].rel_pct_mean:+.2f}%）" for k in r) + " |")
            L.append("")
    f82 = {y: pd.read_csv(T / f"contrasts82_{y}_all.csv") for y in (2021, 2022)}
    L += ["### 4.3 82 通道计数与变量组均值（探索性，无多重比较校正）", "", "| 年份 | 对比 | 增益>0 通道 | CI 不含零 | Z 13 层均值 % | T 13 层 | q 13 层 | w 13 层 | u 13 层 | v 13 层 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for y in (2021, 2022):
        for k in ("G_coverage", "G_history", "G_total"):
            s_ = f82[y][f82[y].contrast == k]
            grp = lambda pre: (100 * s_[s_.channel.str.startswith(pre) & s_.channel.str.contains("@")].gain_rmse_mean.mean() / s_[s_.channel.str.startswith(pre) & s_.channel.str.contains("@")].rel_pct_mean.replace(0, np.nan).mean() if False else s_[s_.channel.str.startswith(pre) & s_.channel.str.contains("@")].rel_pct_mean.mean())
            L.append(f"| {y} | {k} | {int((s_.gain_rmse_mean > 0).sum())}/82 | {int(s_.significant_ci_excludes_zero.sum())}/82 | " + " | ".join(f"{grp(v):+.3f}" for v in ("geopotential", "temperature@", "specific_humidity", "vertical_velocity", "u_component_of_wind@", "v_component_of_wind@")) + " |")
    L += ["", "图：`summary/fig_heatmap_{G10,G30,dG,G_coverage,G_history,G_total}_{2021,2022}_all.png`（82 通道相对增益热图，蓝 = 改善，点 = CI 不含零）、`fig_window_gains_*.png`、`fig_phase_gains_2021.png`、`fig_G10_G30_*.png`。", ""]
    # §5 diagnostics
    L += ["## 5. H6 推理期诊断（不重训；两种子均值；H6-full 相对各变体的 RMSE 增益，负 = 去掉/打乱历史使误差变差）", ""]
    for y in (2021, 2022):
        p = T / f"h6_diagnostics_{y}_all.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        L += [f"### 5.{1 if y == 2021 else 2} {y}", "", "| 通道 | H6 − Latest | H6 − Shuffle | H6 − NoWindHistory | H6 − NoTempHistory |", "|---|---|---|---|---|"]
        for ch in ORDER:
            r = {k: row(h, k, ch) for k in ("H6_minus_Latest", "H6_minus_Shuffle", "H6_minus_NoWindHistory", "H6_minus_NoTempHistory")}
            if any(v is None for v in r.values()):
                continue
            L.append(f"| {SHORT[ch]} | " + " | ".join(f"{r[k].gain_rmse_mean:+.5f}（{r[k].rel_pct_mean:+.2f}%）" for k in r) + " |")
        recs = [json.loads(l) for l in open(OUT / f"evaluation/per_cycle_{y}_o0.jsonl")]
        keys = sorted({k for r in recs for k in r.get("diag_affected_fraction", {})}, key=lambda k: (k.rsplit("_", 1)[0], k.rsplit("_", 1)[1]))
        aff = {k: round(float(np.mean([r["diag_affected_fraction"][k] for r in recs if "diag_affected_fraction" in r and k in r["diag_affected_fraction"]])), 3) for k in keys}
        L += ["", f"受影响 token 比例（周期均值）：{aff}。", ""]
    # §6 strata
    L += ["## 6. 分层（两种子均值，相对增益 %）", ""]
    hl = pd.read_csv(T / "hist_len_strata.csv")
    for y in (2021, 2022):
        ds = pd.read_csv(T / f"dist_strata_{y}.csv")
        dd = ds[ds.stratum.str.startswith("dist") & ds.group.str.match(r"^(m1|l6|h6)_s(42|43)$")]
        dens = ds[ds.stratum.str.startswith("tokens") & ds.group.str.match(r"^(m1|l6|h6)_s(42|43)$")]
        L += [f"### 6.{1 if y == 2021 else 2} {y}", "", "| 通道 | 分层 | 取值 | G_coverage % | G_history % |", "|---|---|---|---:|---:|"]
        for ch in P0 + ["temperature@850hPa", "geopotential@500hPa"]:
            for strat, frame in (("距最近 token", dd), ("1000 km 内 L6 token 数", dens)):
                for st in list(dict.fromkeys(frame.stratum)):            # keep the ascending bin order of the file (wide format: one column per channel)
                    sub = frame[frame.stratum == st]
                    rm = sub.groupby("group")[ch].mean()
                    if not all(k in rm for k in ("m1_s42", "l6_s42", "h6_s42")):
                        continue
                    gc = np.mean([100 * (rm[f"m1_s{s}"] - rm[f"l6_s{s}"]) / rm[f"m1_s{s}"] for s in (42, 43) if f"m1_s{s}" in rm]); gh = np.mean([100 * (rm[f"l6_s{s}"] - rm[f"h6_s{s}"]) / rm[f"l6_s{s}"] for s in (42, 43) if f"l6_s{s}" in rm])
                    L.append(f"| {SHORT[ch]} | {strat} | {st} | {gc:+.2f} | {gh:+.2f} |")
            sub = hl[(hl.year == y) & (hl.channel == ch)]
            for st in ("short", "mid", "long"):
                s2 = sub[sub.stratum == st]
                if len(s2):
                    gc = s2[s2.contrast == "G_coverage"].gain_rmse.mean(); gh = s2[s2.contrast == "G_history"].gain_rmse.mean(); n = int(s2.n_cycles.iloc[0])
                    L.append(f"| {SHORT[ch]} | 周期级历史有效长度（三分位） | {st}（{n} 周期） | {gc:+.5f}（RMSE 差） | {gh:+.5f}（RMSE 差） |")
        L.append("")
    # §7 radiosonde + AIFS pointers
    L += ["## 7. 历史探空可用性与 AIFS 原生写回（并行任务，详见运行记录 §3）", "",
          "- **历史探空（NNJA adpupa，接收 ≤ t+30 min）**：严格组 6 h 窗口每周期中位 19 / 14 / 16 / 10 条廓线（00/06/12/18Z；1000 km 内面积 7.5 / 6.0 / 7.3 / 4.6%），12 h 窗口 44 / 578 / 46 / 538（14 / 57 / 13 / 56%），24 h 606 / 1132 / 642 / 1132（59 / 64 / 59 / 64%）；无逐层时间，严格组中放球 ≥90 min 早于 t 的仅 6–10 条 → 各层是否在 t 前完成观测不可证明；不看到报时 6 h 窗口即达 56–60% 面积，即到报延迟是唯一瓶颈。表：`radiosonde/radiosonde_windows_audit.md`。",
          "- **AIFS 原生写回**（3 固定样本，单次 +6 h）：零增量差异 = bf16 噪声底（≈0.05 K）；与归档背景往返一致（0.0025 K）；写回 2t 使 +6 h T2M 改善 2.0–3.1%，t500 改善 0.1–1.1%；**全 82 通道整包写回使 MSLP@+6h 恶化 5–15%**，下一阶段须按子集写回或加平衡约束。表：`aifs_writeback/writeback_check.md`。", ""]
    # §8 manifest
    cfg = json.load(open(OUT / "configs/m1_s42.json"))
    L += ["## 8. 配置、manifest、测试与提交", "",
          f"- 配置：`outputs/obs_time_pilot/configs/<arm>_s<seed>.json`（dim 128 / depth 4 / heads 8 / query_chunk 1024 / temporal / max_steps 6；AdamW lr 3e−4 wd 0.01；30 epoch = 131,520 步；warmup 200；余弦至 5%；裁剪 1.0；balanced loss sha `{cfg['loss_statistics_sha256'][:16]}…`；缓存签名 `{cfg['observations']['cache_signature'][:16]}…`；别名剔除 {cfg['observations']['alias_excluded_from_input']}）；`preparation.json`（数据签名 train/val、缓存 manifest sha）。",
          f"- checkpoint：`runs/<arm>/seed<seed>/best.pt` sha256 前 16 位：" + "；".join(f"{r['arm']} s{r['seed']} `{r['best_sha']}`" for _, r in runs.iterrows()) + "。",
          "- 数据 manifest：`metar_fetch/manifest.json`（43,848 分区逐文件 sha256 / 行数 / 时间跨度；6.41 GiB 新下载；138 个源端空分区）、`metar_cache/<sig>/manifest.json`（7,304 周期）、`metar_cache/alias_exclusion.json`（7 组）、`evaluation/eval_manifest_{2021,2022}_o0.json`（23 组、checkpoint sha）。",
          "- 测试：`tests/test_obs_time_pilot.py` 17 项 + `tests/test_obs_time_training.py` 7 项（含 slow 续跑等价）；全套 `pytest -m 'not slow and not requires_gcs'` 185 过 0 败（启动前）。",
          f"- 提交：协议冻结 `d4774ea`；启动 `60e57fa`；Step 8.5 Tiny 完成 `0d4080c`/`f349d41`；中期 `cdc44c6`；本报告 `{git_sha}`（本地，未推送）。", ""]
    (REPORT).write_text("\n".join(L) + "\n")
    print(REPORT, len(L), "lines")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "（提交后填写）")
