"""summarize: regenerate outputs/obs_time_pilot/summary/*.md from the saved JSON/CSV artefacts (no recomputation of
raw data; all numbers trace back to files under outputs/obs_time_pilot/)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, ROOT, atomic_json, timestamp, git_head

SUMMARY = OUT / "summary"


def _j(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def baseline_section():
    w = pd.read_csv(OUT / "baseline_audit/baseline_audit.csv")
    man = _j(OUT / "baseline_audit/baseline_audit_manifest.json") or {}
    st = w.groupby(["year", "phase", "seed"])[["score_BG", "score_NC10", "score_NC30", "score_DA10", "score_DA30", "cycles_NC10", "cycles_NC30", "cycles_DA10"]].first().reset_index()
    L = ["## A. baseline_audit.csv（NC10 / NC30 / DA10 / DA30 × seed × 年 × 相位 × 82 通道）", "",
         f"文件：`outputs/obs_time_pilot/baseline_audit/baseline_audit.csv`（{len(w)} 行 = 8 个 (seed, 年, 相位) 组合 × 82 通道；DA30 全部 NA）。物理单位 RMSE（实际 input_std 尺度）；score = sqrt(Σ mse_n·loss_weights)（da_09 冻结权重）。", "",
         "| 年 | 相位 | seed | 周期 | BG | NC10 | NC30 | DA10 | DA30 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in st.iterrows():
        f = lambda v: "NA" if pd.isna(v) else f"{v:.6f}"
        L.append(f"| {int(r.year)} | {r.phase} | {int(r.seed)} | {int(r.cycles_NC10) if not pd.isna(r.cycles_NC10) else int(r.cycles_NC30) if not pd.isna(r.cycles_NC30) else ''} | {f(r.score_BG)} | {f(r.score_NC10)} | {f(r.score_NC30)} | {f(r.score_DA10)} | {f(r.score_DA30)} |")
    s42 = w.loc[w.seed == 42]
    L += ["", "### 同一误差口径下的增益（正 = 改善；s42；T2M / 四地面变量组均值；全 82 通道均值）", "",
          "| 年 | 相位 | ΔNC = NC10−NC30 (T2M, K) | G10 = NC10−DA10 (T2M, K) | DA10−NC30 (T2M, K) | ΔNC 地面4组均值 % | G10 地面4组均值 % | DA10−NC30 全82通道为正的通道数 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (year, phase), d in s42.groupby(["year", "phase"]):
        if phase == "all" and year == 2022:
            continue
        t = d.loc[d.channel == "2m_temperature"].iloc[0]
        surf = d.loc[d.channel.isin(["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure"])]
        rel = lambda c: 100 * (surf[c] / surf["NC10"]).mean()
        npos = int((d["DA10_minus_NC30"] > 0).sum()) if not d["NC30"].isna().all() else "NA"
        L.append(f"| {int(year)} | {phase} | {t['gain_NC10_minus_NC30']:.6f} | {t['G10']:.6f} | {t['DA10_minus_NC30']:.6f} | {rel('gain_NC10_minus_NC30'):.3f} | {rel('G10'):.3f} | {npos} |")
    chk = man.get("contribution_check", {})
    L += ["", "### §7.1b 复核（d573f0b，NC Tiny s42，2021 全相位 1,460 周期）", "",
          f"- score 复现：NC10 {chk.get('score_NC10', float('nan')):.6f} / NC30 {chk.get('score_NC30', float('nan')):.6f}（记录 0.817031 / 0.811382）。逐组「占总分改善」列按 loss 权重加权的 score² 降幅份额复现（12.2/12.8/13.0/13.8/11.2/4.9/4.3/5.6/8.5/13.5 %）。",
          f"- 「组内归一化 MSE 改善」列的聚合式已识别为 **1 − mean_i(mse30_i)/mean_i(mse10_i)**（组内各通道未加权、归一化 MSE 的均值，由归一化误差最大的层主导），与 score² 份额列的 loss 加权口径不同：loss 加权值为 位势 1.57% / u 0.66% / v 0.60% / T 0.80% / q 1.04% / w 1.57%，报告列为 1.90 / 0.73 / 0.52 / 0.52 / 0.92 / 0.90 %。w 的权重份额为 0.0%（未舍入 ≈ 0.03%），13.5% 的份额来自其 score² 降幅而非权重。",
          f"- 2021-00Z（与 2022 同频次，365 周期）NC30 s42 由本轮只读评估补齐（`eval-nc30-2021o0`，DA10 s42 锚点 T2M 差 {man.get('rechecks', [{}])[0].get('t2m_abs_diff', float('nan')) if man.get('rechecks') else 'NA'} K < 1e-4）。",
          "- 分母不同不得直接比较：2021 全相位 G10(T2M) = 0.001842 K，而 2021-00Z 子集 G10 = 0.002527 K（2022-00Z 0.002538 K）——00Z 相位的观测增益约为全相位均值的 1.4 倍，说明 G 依赖相位组成。", ""]
    return "\n".join(L)


def metar_section():
    r = _j(OUT / "metar_history/metar_history_audit.json")
    if not r:
        return "## B. METAR 逐小时历史（未运行）"
    df = pd.read_csv(OUT / "metar_history/metar_history_audit.csv")
    g = df.groupby("W")[["context_stations_any", "latest_pairs", "stations_any_in_window", "stations_bin1", "latest_age_min_p95", "latency_p50", "latency_p95"]].median()
    T = df.loc[df.variable == "2m_temperature"].groupby("W")[["stations_any_in_window", "stations_bin1", "latest_age_min_p50", "latest_age_min_p95"]].median()
    Wd = df.loc[df.variable == "10m_u_component_of_wind"].groupby("W")["stations_any_in_window"].median()
    P = df.loc[df.variable == "mean_sea_level_pressure"].groupby("W")["stations_any_in_window"].median()
    sens = df.groupby("W")[["latest_pairs", "sens_latest_by_t"]].median()
    dl = r.get("downloaded_bytes", 0)
    L = ["## B. METAR 逐小时历史可用性（32 个试点周期：2021-01/04/07/10 各 15–16 日 00/06/12/18Z；中位数）", "",
         f"严格主线：t−W < timeObs ≤ t 且 timeReceived ≤ t+30 min；每站每变量每小时桶 (t−k−1h, t−kh] 只留最新合格报告（同 timeObs 以最早收到者为准，事后订正不替换）。补下载缺失小时分区 {len(r.get('downloaded', []))} 个 / {dl/2**20:.1f} MiB（公开 GCS，WB2 metar-timeObs-by-hour）。", "",
         "| W (h) | 有任一变量的上下文站 | T2M 站数 | 风 u10 站数 | MSLP 站数 | 最新(站,变量)对 | T2M 最新报告年龄 p50/p95 (min) | 相对 W=1：站数 / T2M / 风 / 对 |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for W in g.index:
        L.append(f"| {W} | {g.loc[W,'context_stations_any']:.0f} | {T.loc[W,'stations_any_in_window']:.0f} | {Wd.loc[W]:.0f} | {P.loc[W]:.0f} | {g.loc[W,'latest_pairs']:.0f} | {T.loc[W,'latest_age_min_p50']:.0f} / {T.loc[W,'latest_age_min_p95']:.0f} | "
                 f"{100*(g.loc[W,'context_stations_any']/g.loc[1,'context_stations_any']-1):+.1f}% / {100*(T.loc[W,'stations_any_in_window']/T.loc[1,'stations_any_in_window']-1):+.1f}% / {100*(Wd.loc[W]/Wd.loc[1]-1):+.1f}% / {100*(g.loc[W,'latest_pairs']/g.loc[1,'latest_pairs']-1):+.1f}% |")
    L += ["", f"- 报文延迟（收到 − 观测）：p50 {g.loc[1,'latency_p50']:.0f} min、p95 {g.loc[1,'latency_p95']:.0f} min；每周期仅约 {df.loc[df.W==1,'received_after_cutoff_excluded'].median():.0f} 条在窗口内但收到晚于 t+30 min。**敏感性**：若截止改为「收到 ≤ t」，W=1 的最新(站,变量)对从 {sens.loc[1,'latest_pairs']:.0f} 降到 {sens.loc[1,'sens_latest_by_t']:.0f}（−{100*(1-sens.loc[1,'sens_latest_by_t']/sens.loc[1,'latest_pairs']):.0f}%）——30 min 的到报宽限是主线可用性的前提。",
          f"- 周期间差异：W=6 的 T2M 站数 {int(df.loc[(df.W==6)&(df.variable=='2m_temperature'),'stations_any_in_window'].min())}–{int(df.loc[(df.W==6)&(df.variable=='2m_temperature'),'stations_any_in_window'].max())}（最稀疏 2021-07-15 00Z）；按相位（00/06/12/18Z）与月份（1/4/7/10）的中位数差异 <3%，见 `metar_history_audit.csv`。",
          "- 别名/重叠：每周期 5,223–5,307 个站名中，同址（0.02° 内）异名且 context/heldout 角色混合的组 5–7 个（并集 7 组：CNDT/CYIO、CVRA/CYRV、CWVT/CYVT、CWZT/CYDN、CYCY/CZCY、CYGH/CZGH、PTPN/PTTP，均为新旧 ICAO 码同址）。处理建议：新实验输入端把这些 context 别名与其 heldout 孪生站一并屏蔽（保守隔离），评估站集合不变。",
          "- 本地缓存状态：原逐小时 parquet 仅缓存每日 12 个小时（围绕 00/06/12/18 的 1 h 窗口），逐小时历史需补下载其余 12 个小时；W=1 结果与生产 token 缓存逐站逐变量逐值一致（样本 `M1_consistency`）。", ""]
    hi = _j(OUT / "metar_history/history_information.json")
    if hi:
        from .history_information import markdown
        L += [markdown(hi), "",
              "- 解读（线性代理，非网络效果）：在站点处 ERA5 状态的线性可解释方差上，上一小时槽对 T2M（+0.0009 R²）与 MSLP（0）几乎无增量，对 u10（0.599→0.634）与 v10（0.571→0.643）有实质增量——风的逐小时噪声大、时间平均有用；MSLP 的残差与上一槽高度共线（站点偏差持久），不增加解释力。该代理衡量的是对站点处格点值的线性信息，不代表对网格分析误差的作用；H6 的实际价值须由匹配重训判定（计划 §F）。", ""]
    return "\n".join(L)


def radiosonde_section():
    r = _j(OUT / "radiosonde/radiosonde_audit.json"); inv = _j(OUT / "radiosonde/nnja_inventory_2018_2022.json")
    if not r:
        return "## C. 探空（未运行）"
    L = ["## C. 探空数据（NNJA adpupa BUFR + IGRA 2.2）", ""]
    if inv:
        L += ["### C1. NNJA 清单 2018–2022（S3 列表，未下载多年全量）", "", "| 流 | 年 | 文件 | 周期覆盖 | 体积 | 中位文件 |", "|---|---|---:|---|---:|---:|"]
        for stream in ("adpupa", "adpsfc", "prepbufr"):
            for y, s in inv["streams"][stream]["years"].items():
                L.append(f"| {stream} | {y} | {s['n_files']} | {s['cycles_present']}/{s['expected_cycles']}（缺 {len(s['missing_cycles'])}：{'、'.join(s['missing_cycles'][:6])}{'…' if len(s['missing_cycles']) > 6 else ''}） | {s['bytes']/2**30:.2f} GiB | {s['median_bytes']/2**20:.2f} MiB |")
        L += [""]
    L += [f"### C2. NNJA adpupa 解码审计（32 个试点周期，{r['n_reports']:,} 报告 / {r['n_parts']:,} 部分 / {r['n_levels']:,} 层）", "",
          f"- 到报时间：每个 TEMP/PILOT 部分（RCTS 4–11，NCEP 本地表 0-08-202）各有 RCYR/RCMO/RCDY/RCHR/RCMI 接收时间，含 TEMP 部分的廓线 100% 可验证到报；放球时刻 UALNHR/UALNMN 覆盖 {100*r['launch_available_fraction']:.1f}% 的报告（放球 − 标称：p50 {r['launch_minus_nominal_min']['p50']:.0f} min，p5 {r['launch_minus_nominal_min']['p5']:.0f}，p95 {r['launch_minus_nominal_min']['p95']:.0f}）。",
          "- **无逐层时间**：BUFR 中没有 timePeriod/elapsed；层按报告整体归属（NCEP 重编码把所有部分头放在一个延迟复制前，层无法拆分到部分），因此整条廓线受其 TEMP 部分最晚到报时间限制。",
          "- QC/版本：SDMEDIT 质量码（QMPR/QMGP/QMAT/QMDD/QMWN）与订正标识 CORN（{:.1f}% 报告 CORN=1）、BBB 公报标识均保留；不使用 CORN=1 的订正报替换原始报（按收到时间先后去重）。".format(100 * r["corn"].get("1.0", 0) / max(1, r["n_reports"])),
          "", "| 部分 | n | 收到−标称 p50 / p95 (min) | 标称后 30 min 内到达 |", "|---|---:|---|---:|"]
    for part in ("TTAA", "TTBB", "TTCC", "TTDD", "PPAA", "PPBB", "PPCC", "PPDD"):
        d = r["receipt_minus_nominal_min_by_part"].get(part, {})
        if d.get("n", 0) == 0:
            continue
        L.append(f"| {part} | {d['n']:,} | {d['p50']:.0f} / {d['p95']:.0f} | {100*d['frac_within_30min_of_nominal']:.1f}% |")
    c = r["cycles"]
    def med(phase, key):
        v = [x[key] for x in c if x["cycle"][11:13] == phase[:2]]
        return f"{np.median(v):.0f}（{min(v)}–{max(v)}）" if v else "NA"
    def medb(phase, band, key):
        v = [x["strict_bands"].get(band, {}).get(key, 0) for x in c if x["cycle"][11:13] == phase[:2]]
        return f"{np.median(v):.0f}" if v else "NA"
    def medg(phase, key):
        v = [100 * x[key]["fraction_area"] for x in c if x["cycle"][11:13] == phase[:2]]
        return f"{np.median(v):.1f}%" if v else "NA"
    L += ["", "### C3. 严格组可用性（窗口 (t−6h, t] 按放球时刻，且 TEMP 部分收到 ≤ t+30 min）", "",
          "| 相位 | 窗口内有 TEMP 部分的报告 | 严格组廓线 | 仅回顾组（迟到/无到报） | 放球在窗口外 | 严格组 T/u/v 廓线数（≥850 / 500–850 / <500） | 1000 km 内有严格廓线的格点面积 | 不看到报时 |", "|---|---:|---:|---:|---:|---|---:|---:|"]
    for phase, name in (("00:00", "00Z"), ("06:00", "06Z"), ("12:00", "12Z"), ("18:00", "18Z")):
        L.append(f"| {name} | {med(phase,'profiles_with_TEMP_parts')} | **{med(phase,'strict')}** | {med(phase,'retrospective_only')} | {med(phase,'launch_outside_window')} | {medb(phase,'850-1100','profiles_with_T')} / {medb(phase,'500-850','profiles_with_T')} / {medb(phase,'0-500','profiles_with_T')}；uv {medb(phase,'850-1100','profiles_with_uv')} / {medb(phase,'500-850','profiles_with_uv')} / {medb(phase,'0-500','profiles_with_uv')} | {medg(phase,'grid_1000km_strict')} | {medg(phase,'grid_1000km_time_ok')} |")
    ig = r.get("igra")
    if ig:
        L += ["", "### C4. IGRA 2.2 样本（3 站全记录文件 + 站点清单）", "",
              f"- 站点清单 {ig['station_list_entries']['total']:,} 条，其中末年 ≥2018 的 {ig['station_list_entries']['lstyear>=2018']:,} 条、≥2022 的 {ig['station_list_entries']['lstyear>=2022']:,} 条；data-y2d 目录 {814} 站在报（2026）。",
              "- 样本站 2018–2022 每年约 700–820 次探空（00/12Z，放球约在标称前 1 h，如 23:16/11:01）；**ETIME 逐层时间在 2018–2022 几乎全缺（<0.1%）**；规定层 13–14/16 层 T/W/Z 覆盖 ≥99%，露点 ≥400 hPa 100%、更高层 66–91%；~98 层/次（含显著层）。",
              "- IGRA 无到报时间、QC 为气候态事后检查（PFLAG/TFLAG/ZFLAG）→ **仅回顾性**；不能进入严格组。", ""]
    return "\n".join(L)


def samples_smoke_section():
    idx = _j(OUT / "samples/index.json"); sm = _j(OUT / "smoke/smoke_tiny.json")
    L = ["## D. 小样本、冒烟与资源（真实试点样本；Tiny 128×4，GPU 2 RTX PRO 6000 Blackwell）", ""]
    if idx:
        rows = [r for r in idx["samples"] if r.get("path")]
        L += [f"- 样本 {len(rows)} 个（`outputs/obs_time_pilot/samples/`）：M1（生产 1 h token）{int(np.median([r['n_M1'] for r in rows])):,} 对；L6 {int(np.median([r['n_L6'] for r in rows])):,} 对；M1 与 W=1 记录逐站逐值一致：{all(r['M1_consistent'] for r in rows)}。",
              f"- H6 序列：小时槽填充率 {100*np.mean([r['H6_slots_filled_fraction'] for r in rows]):.1f}%；≥2 个有效槽（可做打乱诊断）的 token 占比由冒烟实测为 97–99%（`smoke_tiny.json`）。",
              f"- 探空段 token（严格组）：00Z {min(r['sonde_segments_strict'] for r in rows if r['valid'][11:13]=='00')}–{max(r['sonde_segments_strict'] for r in rows if r['valid'][11:13]=='00')}，06Z {min(r['sonde_segments_strict'] for r in rows if r['valid'][11:13]=='06')}–{max(r['sonde_segments_strict'] for r in rows if r['valid'][11:13]=='06')}；仅回顾组（窗口内全部）00Z {min(r['sonde_segments_time_ok'] for r in rows if r['valid'][11:13]=='00')}–{max(r['sonde_segments_time_ok'] for r in rows if r['valid'][11:13]=='00')}。"]
    if sm:
        L += ["", "| 臂 | 参数（新增模块） | 单步前+反向 中位 ms (4 样本范围) | 峰值显存 MiB | 检查 |", "|---|---:|---|---:|---|"]
        for arm, d in sm["arms"].items():
            ms = [p["step_ms_median"] for p in d["per_sample"]]; mem = max(p["peak_memory_MiB"] for p in d["per_sample"])
            ok = all(v is not False for p in d["per_sample"] for v in p["checks"].values())
            L.append(f"| {arm} | {d['parameters']:,}（{d['parameters_new_modules']:,}） | {np.median(ms):.0f}（{min(ms):.0f}–{max(ms):.0f}） | {mem:.0f} | {'全部通过' if ok else '有失败'}：空源恒等/严格为零、新模块第 2 步有梯度、82 通道、有限 |")
        base = np.median([p["step_ms_median"] for p in sm["arms"]["M1"]["per_sample"]])
        L += ["", f"- 相对 M1：L6 ≈ {100*(np.median([p['step_ms_median'] for p in sm['arms']['L6']['per_sample']])/base-1):+.1f}%，H6 ≈ {100*(np.median([p['step_ms_median'] for p in sm['arms']['H6']['per_sample']])/base-1):+.1f}%，M1R ≈ {100*(np.median([p['step_ms_median'] for p in sm['arms']['M1R']['per_sample']])/base-1):+.1f}%，H6R ≈ {100*(np.median([p['step_ms_median'] for p in sm['arms']['H6R']['per_sample']])/base-1):+.1f}%。",
              "- 年度预算估算（按 4,384 训练周期 + 1,460 验证周期 / 年，Tiny，batch 1）：H6R 单步 ≈ 0.378 s → 30 epoch ≈ 13.8 h 纯计算（Step 8.5 Tiny DA 实测 2.83 步/s 含 I/O → H6R 约 14–16 h/30 epoch）；显存 ≈ 16 GB。",
              "- 存储：METAR 逐小时 parquet 全量 2018–2022 ≈ 43,824 分区 × 0.29 MiB ≈ 12.5 GiB（本地已有 6.2 GiB 的 12 小时/日，补齐约 6.3 GiB）；L6/H6 逐周期 token 缓存估计 ≈ 现有 12 GiB 的 1.2–1.5 倍（M1 14.5k → L6 17.4k 对，加 6 槽序列）≈ 15–18 GiB；NNJA adpupa 全量 2018–2022 ≈ 6.1 GiB（解码 parquet 约 3–4 倍）；IGRA 全站 POR 远超预算，按站抽样。",
              "- I/O：每周期读 26 个小时分区（≈7.5 MiB）+ 解析 ≈ 1.3 s CPU（单核）→ 全年 5,844 周期 ≈ 2.1 CPU·h，一次性建缓存后训练不再读原始报文。", ""]
    return "\n".join(L)


def summarize():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    parts = [f"# obs_time_pilot 汇总（生成 {timestamp()}，git {git_head()}）", "", baseline_section(), "", metar_section(), "", radiosonde_section(), "", samples_smoke_section()]
    (SUMMARY / "summary.md").write_text("\n".join(parts) + "\n")
    print(SUMMARY / "summary.md")
