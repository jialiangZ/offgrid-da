"""Append the seed-42 interim results section to the obs_time Phase D-METAR run record (tables rendered from summary CSVs)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "outputs/obs_time_pilot/summary/tables"
REC = ROOT / "docs/experiment_logs/2026-12-13_obs_time_pilot_PhaseD-METAR_运行记录.md"
SHORT = {"2m_temperature": "T2M (K)", "10m_u_component_of_wind": "U10 (m/s)", "10m_v_component_of_wind": "V10 (m/s)", "mean_sea_level_pressure": "MSLP (Pa)", "u_component_of_wind@850hPa": "u@850 (m/s)",
         "v_component_of_wind@850hPa": "v@850 (m/s)", "u_component_of_wind@500hPa": "u@500 (m/s)", "v_component_of_wind@500hPa": "v@500 (m/s)", "u_component_of_wind@250hPa": "u@250 (m/s)",
         "v_component_of_wind@250hPa": "v@250 (m/s)", "temperature@850hPa": "T@850 (K)", "temperature@500hPa": "T@500 (K)", "geopotential@500hPa": "Z@500 (m²/s²)", "v_component_of_wind@50hPa": "v@50 (m/s)"}
ORDER = list(SHORT)
Q3 = '"""'


def f(v, lo, hi):
    dec = 6 if abs(v) < 0.01 else (4 if abs(v) < 1 else 3)
    return f"{v:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]"


def main():
    g = pd.read_csv(T / "groups_2021_all.csv").rename(columns={"Unnamed: 0": "arm"}).set_index("arm")
    g22 = pd.read_csv(T / "groups_2022_all.csv").rename(columns={"Unnamed: 0": "arm"}).set_index("arm")
    L = ["", "## 4. 中期结果（仅 seed 42；两种子结果见最终报告）", "",
         "| 臂（s42） | 2021 score | T2M (K) | 风矢量 RMSE (m/s) | 最佳步 | 墙钟 h | 检查 |", "|---|---:|---:|---:|---|---|---|"]
    for a in ("m1", "l6", "h6"):
        r = json.load(open(ROOT / f"outputs/obs_time_pilot/runs/{a}/seed42/result.json")); s = r["selected_validation"]
        L.append(f"| {a.upper()} | {s['score']:.6f} | {s['physical_rmse_by_channel']['2m_temperature']:.6f} | {g.loc[a.upper(), 'wind_rmse']:.5f} | {r['best_step']:,} | {r['wall_seconds'] / 3600:.1f} | 全过（h6 历史敏感性 {r['checks'].get('history_sensitivity_normalized', '—')}） |")
    L += ["", f"参照：DA30 s42 score {g.loc['DA30', 'score']:.6f} / T2M {g.loc['DA30', 't2m']:.6f} / 风矢量 {g.loc['DA30', 'wind_rmse']:.5f}；NC30 s42 {g.loc['NC30', 'score']:.6f} / {g.loc['NC30', 't2m']:.6f}。", ""]
    for year, d, gg, label in ((2021, pd.read_csv(T / "contrasts_2021_all.csv"), g, "2021 全年 1,460 周期"), (2022, pd.read_csv(T / "contrasts_2022_all.csv"), g22, "2022 每日 00Z（365 周期）")):
        L += [f"### 4.{1 if year == 2021 else 2} {label}（s42；7 日块 bootstrap 95% 区间）", "", "| 通道 | G_coverage = M1−L6 | G_history = L6−H6 | G_total = M1−H6 |", "|---|---|---|---|"]
        for c in ORDER:
            r = {k: d[(d.contrast == k) & (d.channel == c)].iloc[0] for k in ("G_coverage", "G_history", "G_total")}
            L.append(f"| {SHORT[c]} | " + " | ".join(f"{f(r[k].gain_rmse_mean, r[k].ci95_lo, r[k].ci95_hi)}（{r[k].rel_pct_mean:+.2f}%）" for k in r) + " |")
        L += ["", f"score：M1 {gg.loc['M1', 'score']:.6f} / L6 {gg.loc['L6', 'score']:.6f} / H6 {gg.loc['H6', 'score']:.6f}；风矢量 RMSE {gg.loc['M1', 'wind_rmse']:.5f} / {gg.loc['L6', 'wind_rmse']:.5f} / {gg.loc['H6', 'wind_rmse']:.5f}。", ""]
    L += ["### 4.3 H6 推理期诊断（s42，2021；H6-full 相对各变体的 RMSE 增益，负 = 去掉/打乱历史使误差变差）", "",
          "| 通道 | H6 − Latest | H6 − Shuffle | H6 − NoWindHistory | H6 − NoTempHistory |", "|---|---|---|---|---|"]
    h = pd.read_csv(T / "h6_diagnostics_2021_all.csv")
    for c in ORDER:
        r = {k: h[(h.contrast == k) & (h.channel == c)].iloc[0] for k in ("H6_minus_Latest", "H6_minus_Shuffle", "H6_minus_NoWindHistory", "H6_minus_NoTempHistory")}
        L.append(f"| {SHORT[c]} | " + " | ".join(f"{r[k].gain_rmse_mean:+.5f}（{r[k].rel_pct_mean:+.2f}%）" for k in r) + " |")
    recs = [json.loads(l) for l in open(ROOT / "outputs/obs_time_pilot/evaluation/per_cycle_2021_o0.jsonl")]
    aff = {k.replace("_s42", ""): round(float(np.mean([r["diag_affected_fraction"][k] for r in recs if "diag_affected_fraction" in r and k in r["diag_affected_fraction"]])), 3) for k in recs[0]["diag_affected_fraction"]}
    L += ["", f"受影响 token 比例（周期均值）：{aff}（Latest/Shuffle 影响几乎所有有 ≥2 槽的 token；NoWind/NoTemp 影响风/温度类 token 约 44%）。", "",
          "### 4.4 分层（s42，2021，相对增益 %）", "",
          "- 距最近生产 token：T2M 的 G_coverage / G_history 在 0–100 km 为 1.20% / 1.25%，100–300 km 0.73% / 0.67%，300–1000 km 1.12% / **0.03%**，>1000 km ≈0 → 历史信息是局地信息，覆盖收益延伸更远；Z500 两项在 0–1000 km 均约 0.4%（非局地）；U10 两项 0.1–0.4%。",
          "- 密度（1000 km 内 L6 token 数）：T2M 的 G_coverage / G_history 随密度单调增加（0–20：0.40/0.04；20–80：1.06/0.25；80–200：0.60/0.46；>200：1.47/1.65%）；U10 与密度关系弱（0.1–0.4%）。",
          "- 历史有效长度（周期级 mean_slots 三分位）：G_coverage 在历史短的周期最大（T2M 0.0047 vs 0.0017 K），G_history 基本持平（0.0016–0.0019 K）。",
          "", "### 4.5 中期解读（s42，待 s43 复核）", "",
          "1. 时间窗口收益远大于 DA−NC 边际：G_total（T2M 0.0050 K）≈ G30（0.0014 K）的 3.5 倍；其中约 2/3 来自扩大窗口（G_coverage），1/3 来自历史序列（G_history）。",
          "2. **风场并不比温度更依赖历史**：G_history 的相对增益 T2M 0.47% > MSLP 0.27% > U10 0.11% > V10 0.07%；推理诊断中去掉温度历史使 T2M 变差 5.9%、U10 变差 2.1%，而去掉风历史只使 U10 变差 0.1%——H6 模型的历史依赖几乎全部由温度（T2M/Td）序列承载，与线性代理的预期相反。",
          "3. 历史改善了未直接观测的高空变量：G_history 对 Z 全层 0.2–0.5%、T@850 0.12%、T@500 0.05%、q@1000 0.5%（CI 不含零）；u/v 高空风 ≤0.05%。",
          "4. 顺序敏感：Shuffle 使 T2M 变差 3.4%（Latest 变差 5.3%）→ 时间顺序本身携带信息，但注意这些是训练后模型的依赖性诊断，不等于匹配重训的收益（G_history 0.47%）。"]
    with REC.open("a") as fh:
        fh.write("\n".join(L) + "\n")
    print("appended", len(L), "lines")


if __name__ == "__main__":
    main()
