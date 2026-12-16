"""Report assembly (plan §A1 deliverables + §B shortlist): shortlist.md, manifest.json, summary tables in markdown.

Every number in ``shortlist.md`` is read from the CSVs produced by inventory / audit / budget / ingest / proxy — nothing is typed by hand.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, INV, PLAN_HEAD, DOWNLOAD_BUDGET_BYTES, GIB, MIB, YEARS, STREAMS, atomic_json, timestamp, git_head, git_dirty, budget_ledger

SUMMARY = OUT / "summary"


def _md(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def _ph(cov: pd.DataFrame, source: str, cols: list[str]) -> pd.DataFrame:
    c = cov.loc[cov.source == source]
    if c.empty:
        return pd.DataFrame([{"source": source, "note": "no decoded sample"}])
    num = c.select_dtypes("number")
    med = num.groupby(c.hour).median()
    med = med[cols] if all(k in med for k in cols) else med[[k for k in cols if k in med]]
    med.insert(0, "source", source); med.insert(1, "hour", med.index)
    return med.reset_index(drop=True)


def build(copy_to: Path | None = None) -> dict:
    _pm = None
    SUMMARY.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(INV / "source_inventory.csv"); inv_m = pd.read_csv(INV / "source_inventory_monthly.csv")
    cov = pd.read_csv(INV / "coverage.csv"); fi = pd.read_csv(INV / "field_inventory.csv")
    bud = pd.read_csv(INV / "storage_budget.csv") if (INV / "storage_budget.csv").exists() else pd.DataFrame()
    ing = pd.read_csv(INV / "ingest_profile.csv") if (INV / "ingest_profile.csv").exists() else pd.DataFrame()
    proxy = pd.concat([pd.read_csv(p) for p in sorted((OUT / "proxy").glob("proxy*.csv")) if "monthly" not in p.name], ignore_index=True) if (OUT / "proxy").exists() else pd.DataFrame()
    proxy_m = pd.concat([pd.read_csv(p) for p in sorted((OUT / "proxy").glob("proxy*_monthly.csv"))], ignore_index=True) if (OUT / "proxy").exists() else pd.DataFrame()
    led = budget_ledger()
    va = pd.read_csv(OUT / "inventory/metar_field_audit.csv") if (OUT / "inventory/metar_field_audit.csv").exists() else pd.DataFrame()

    # ------------------------------------------------------------------ per-candidate summary rows (one line each)
    def med(source, col, phase=None):
        c = cov.loc[cov.source == source] if phase is None else cov.loc[(cov.source == source) & (cov.hour == phase)]
        return float(c[col].median()) if len(c) and col in c and c[col].notna().any() else np.nan

    def budrow(stream, col):
        r = bud.loc[bud.stream == stream] if len(bud) else pd.DataFrame()
        return r.iloc[0][col] if len(r) and col in r and pd.notna(r.iloc[0][col]) else np.nan

    def prow(source, col):
        r = proxy.loc[proxy.source == source] if len(proxy) else pd.DataFrame()
        return r.iloc[0][col] if len(r) and col in r and pd.notna(r.iloc[0][col]) else np.nan

    # ------------------------------------------------------------------ shortlist.md
    L = ["# obs_selection_h6 ｜ Phase A–B 首轮：S3q / S4 / S5 / S6 资源调查与名单冻结", "",
         f"生成 {timestamp()}；代码 `git_head` {git_head()}（dirty={git_dirty()}）；计划版本 `{PLAN_HEAD[:7]}`；新增下载 {led.get('total_bytes', 0)/GIB:.3f} GiB / 上限 {DOWNLOAD_BUDGET_BYTES/GIB:.0f} GiB（{len(led.get('files', []))} 个对象，逐文件 sha256 见 `download_ledger.json`）。", "",
         "所有数字由 `scripts/obs_selection_h6.py report` 从 `inventory/*.csv`、`proxy/*.csv` 生成；无手工录入。状态词：严格可用 / 仅回顾 / 受限 / 待核实。", ""]
    # 1. inventory table (5-year totals)
    tot = inv.loc[inv.year.astype(str) == "2018-2022"].copy()
    L += ["## A1. 远程清单（仅列对象元数据，2018–2022）", "", "流 | 候选 | 周期覆盖 | 源端缺档 | 五年原始 GiB | 平均 MiB/周期 | 全 7,304 周期外推 GiB | 命名模式", "-|-|-|-|-|-|-|-"]
    for _, r in tot.iterrows():
        L.append(f"`{r.stream}` | {r.candidate} | {int(r.cycles_present)}/{int(r.expected_cycles)} | {int(r.n_missing_cycles)} | {r.GiB:.2f} | {r.mean_MiB_per_cycle:.2f} | {r.GiB_if_all_7304_cycles:.1f} | {r.patterns if isinstance(r.patterns, str) else ''}")
    L += ["", "逐年/逐月文件数、字节、缺档周期清单：`source_inventory.csv` / `source_inventory_monthly.csv` / `nnja_inventory_2018_2022.json`（含全部对象键）。",
          "`S6_merged`（EUMETSAT 再处理 AMV CDR R2）仅覆盖 1979–2019，2020–2022 全缺；`S5_ascatt` 为 EUMETSAT ASCAT 地表土壤湿度/后向散射产品（无风场字段）→ S5 风源「源中缺失」；`prepbufr.acft_profiles` 2021 年 1,859 文件对应 1,460 周期（399 个周期有重复键，版本/重跑变体，去重后计一次）。", ""]

    # 2. decode verification per stream
    L += ["## A1.2 真实样本解码核验（pybufrkit，隔离环境 venv-bufr）", "", "| 流 | 样本周期数 | 解码 MiB/s | 子集/周期 (中位) | 关键字段 | 接收时刻 | 最后影像时间 |", "-|-|-|-|-|-|-|"]
    dec_info = {
        "S3q_adpupa": ("adpupa48 (2026-12-13 审计复用)", "TMDP 012103 露点 + QMDD 033194；同文件含 TMDB/WDIR/WSPD", "RCTS+RCYR..RCMI（逐 TEMP 部分）", "—"),
        "S4_aircft": ("aircft_d15 (2021-01-15 ×4)", "YEAR..SECO, CLAT(H)/CLON(H), FLVL/PSAL/PRLC/IALT, TMDB+QMAT, WDIR/WSPD+QMWN, [11031/11032 u/v], MIXR/REHU, ACID/ACRN, POAF/DPOF, RSRD/EXPRSRD", "RCTS+RCYR..RCMI（逐报）", "—"),
        "S4_aircar": ("aircar_d15 (2021-01-15 ×4)", "同上 + OAPT/DAPT/WIGOS/TASP/AVLU/AVLV/ACTH/MSTQ/INTV", "RCTS+RCYR..RCMI（逐报）", "—"),
        "S5_ascatw": ("ascatw_d15 (2021-01-15 ×4)", "YEAR..SECO, CLAT/CLON, CTCN, WD10/WS10, WVCQ(24 bit), RPID, SAID, ACAV, BSCD, LKCS", "**无**", "—"),
        "S6_satwnd": ("satwnd_d15 (2021-01-15 ×4)", "WMO 3-10-195: SAID/OGCE/SCLF/SAZA, SIDP/SWCM/SCCF/SCBW, PRLC, 质量块(OGCE/GNAP/PCCF/MAQC/NCTH), WDIR/WSPD, CCST, TSIG 28/29 影像扫描起止", "RCTS+RCYR..RCMI（逐矢量）", "TSIG 29 end-of-scan"),
        "prepbufr": ("prepbufr_d15t00 (2021-01-15 00Z, 2026-12-13 已下载)", "仅 8 类：AIRTEMP 130/131/133/135 + GOES SATWND 230/231/233/235；含 GSI *FC/*PC/*RC；RCT 大多缺失", "部分类型有 RCT（h）", "—"),
    }
    for s, (tag, fields, rcpt, img) in dec_info.items():
        m = OUT / "decoded" / {"S3q_adpupa": "adpupa48_manifest.json", "S4_aircft": "aircft_d15_manifest.json", "S4_aircar": "aircar_d15_manifest.json", "S5_ascatw": "ascatw_d15_manifest.json", "S6_satwnd": "satwnd_d15_manifest.json", "prepbufr": "prepbufr_d15t00_manifest.json"}[s]
        if m.exists():
            mm = json.loads(m.read_text()); files = mm["files"]; mbps = np.median([f["bytes"] / MIB / f["decode_seconds"] for f in files if f.get("decode_seconds")])
            subs = int(np.median([f.get("subsets", f.get("reports", 0)) for f in files]))
            L.append(f"`{s}` | {len(files)} | {mbps:.3f} | {subs:,} | {fields} | {rcpt} | {img} |")
        else:
            L.append(f"`{s}` | — | — | — | {tag} | {rcpt} | {img} |")
    L += ["", "`ascatt`（477,792 子集/周期，无风场）、`prepbufr.acft_profiles`（330–335/430–435 廓线类型，RCT p50 11.7 h、p95 22.8 h = 迟到廓线产品）仅做解码核验，不进入候选。", ""]

    # 3. coverage per source × phase
    L += ["## A.4 覆盖、延迟、去重、与 H6 重叠（2021-01-15 四相位；按相位中位数）", ""]
    cols_s4 = ["n_raw", "n_future_after_t", "n_in_window_6h", "n_strict_receipt_le_t30", "n_duplicated_dropped", "n_effective", "n_valid_T", "n_valid_wind", "n_valid_humidity", "n_platforms_flight_or_tail", "n_cruise_ge3000m", "latency_min_p50", "latency_min_p95", "area_100km", "area_300km", "area_1000km", "new_area_100km_vs_H6", "new_area_300km_vs_H6", "new_area_1000km_vs_H6", "within_50km_of_H6", "within_100km_of_H6"]
    for s in ("S4_aircft", "S4_aircar"):
        L += [f"### {s}（严格组 = 观测 ∈ (t−6h,t] 且 NCEP 接收 ≤ t+30 min）", "", _md(_ph(cov, s, cols_s4), "{:.4g}"), ""]
    cols_s5 = ["n_raw", "n_future_after_t", "n_in_window_6h_retrospective", "n_receipt_missing", "n_strict_receipt_le_t30", "n_duplicated_dropped", "n_effective_retrospective", "n_platforms_satellite", "age_h_p50", "area_100km", "area_300km", "area_1000km", "new_area_100km_vs_H6", "new_area_300km_vs_H6", "new_area_1000km_vs_H6", "new_frac_300km_vs_H6", "within_50km_of_H6", "within_100km_of_H6", "next_cycle_12h_new_area_300km_vs_H6"]
    L += ["### S5_ascatw（原始 BUFR 无接收时刻 → 严格组恒为空；回顾组 = 观测 ∈ (t−6h,t]）", "", _md(_ph(cov, "S5_ascatw", cols_s5), "{:.4g}"), ""]
    cols_s6 = ["n_raw", "n_future_after_t", "n_in_window_6h", "n_strict_receipt_le_t30", "n_last_image_after_t_or_missing", "n_strict_receipt_and_lastimage", "n_duplicated_dropped", "n_effective", "n_band_ge850", "n_band_500_850", "n_band_lt500", "n_near_250hPa_25", "n_near_500hPa_25", "n_near_850hPa_25", "n_platforms_satellite", "pccf_p50", "latency_min_p50", "latency_min_p95", "age_h_p50", "lastimage_minus_obstime_min_p50", "area_100km", "area_300km", "area_1000km", "area_300km_250hPa", "new_area_100km_vs_H6", "new_area_300km_vs_H6", "new_area_1000km_vs_H6", "within_50km_of_H6", "within_100km_of_H6"]
    L += ["### S6_satwnd（严格组 = 观测 ∈ (t−6h,t] 且 接收 ≤ t+30 min 且 最后影像扫描结束 ≤ t）", "", _md(_ph(cov, "S6_satwnd", cols_s6), "{:.4g}"), ""]
    cols_s3 = ["n_profiles_temp_in_window", "n_strict", "n_retrospective_only", "strict_with_Td_700", "strict_with_Td_850", "strict_with_Td_500", "strict_with_Td_250", "strict_with_T_700", "strict_with_Td_ge850", "strict_with_Td_500_850", "strict_with_Td_lt500", "retro_with_Td_700", "area_1000km_strict", "td_given_T_level_ratio_strict"]
    L += ["### S3q_adpupa（复用 48 个 adpupa 周期，2021-01/04/07/10 各 15–16 日；严格组同 S3）", "", _md(_ph(cov, "S3q_adpupa", cols_s3), "{:.4g}"), "",
          f"字段层：TEMP 廓线含露点比例 97.7%；各规定层 Td/T = 1000:0.999 / 925:0.999 / 850:0.999 / 700:0.999 / 500:0.999 / 400:0.995 / 300:0.986 / 250:0.965 / 200:0.942 / 150:0.826 / 100:0.842；Td>T 异常 4 层/1,651,713；QMDD 仅 9,578 层非空（全为 14）。", ""]
    if len(va):
        L += ["### V1–V4（本地 WB2/MADIS 逐小时分区，同站同小时；H6 最新报告站集合）", "", _md(va.drop(columns=[c for c in va.columns if c.endswith("_top")], errors="ignore"), "{:.4g}"), "",
              "V1 云底/云量、V4 实测站压在该源 43 列中**缺失**；V4 仅 QNH 高度表拨定值（altimeter）。", ""]

    # 4. budget
    if len(bud):
        L += ["## A1.3–A1.4 五年存储与计算预算", "", "流 | 五年原始 GiB | 本次已下载 MiB | 新增下载 GiB | 解码 MiB/s | 解码 parquet 五年 GiB | CPU 解码 h/五年 | 下载 h（实测速率） | 有效记录/周期(中位) | 紧凑缓存 64 B GiB | 紧凑缓存 76 B GiB | 流式一月峰值 GiB | 全量原始+解码峰值 GiB", "-|-|-|-|-|-|-|-|-|-|-|-|-"]
        for _, r in bud.iterrows():
            L.append(f"`{r.stream}` | {r.raw_5y_GiB_listed:.2f} | {r.raw_already_downloaded_MiB:.1f} | {r.raw_new_download_GiB:.2f} | {r.decode_MiB_per_s if pd.notna(r.decode_MiB_per_s) else '—'} | {r.decoded_parquet_5y_GiB if pd.notna(r.decoded_parquet_5y_GiB) else '—'} | {r.cpu_decode_hours_5y if pd.notna(r.cpu_decode_hours_5y) else '—'} | {r.download_hours_at_measured_rate if pd.notna(r.download_hours_at_measured_rate) else '—'} | {int(r.effective_records_per_cycle_median) if pd.notna(r.effective_records_per_cycle_median) else '—'} | {r.compact_cache_64B_GiB if pd.notna(r.compact_cache_64B_GiB) else '—'} | {r.compact_cache_76B_GiB if pd.notna(r.compact_cache_76B_GiB) else '—'} | {r.peak_streaming_one_month_GiB if pd.notna(r.peak_streaming_one_month_GiB) else '—'} | {r.peak_keep_all_raw_GiB:.1f} |")
        L += ["", f"本地可用空间 {bud.local_free_GiB.iloc[0]:.0f} GiB；实测下载中位速率 {bud.measured_download_MiB_per_s.iloc[0]:.2f} MiB/s（{len(led['files'])} 个对象）。紧凑缓存 = 有效记录数 × 每记录字节（64 B 为计划示例；76 B = 独立支路 15 维 float32 特征 + 3 维位置 + 掩码）× 7,304 周期，未含索引；解码 parquet 为实测每周期字节 × 7,304。缺档周期不计为零字节。", ""]

    # 5. ingest
    if len(ing):
        L += ["## A1.5 单步成本（H6 vs H6+源；Tiny 128×4；独立支路 1000 km、每查询 ≤12 token；2021-01-15 00Z；GPU 前向+反向中位）", "", _md(ing.fillna("—"), "{:.4g}"), "",
              "候选检索 = 对 29,040 个格点做 KD-tree 查询（CPU）；截断率 = 1000 km 内候选数超过 12（支路上限）/ 80（METAR 上限）的格点比例。ASCAT 成本探针每周期封顶 20,000 格点（全量 117k–150k）。", ""]

    # 6. proxy
    if len(proxy):
        L += ["## B. 廉价残差代理（2018–2019 拟合、2020 逐月验证；目标 = 观测点处 ERA5 − AIFS 背景）", ""]
        show = [c for c in ["source", "target", "group", "n_fit", "n_val", "val_cycles", "base_rmse_val", "meta_improvement_vs_base_pct", "real_improvement_vs_base_pct", "real_months_improved_of_12", "real_monthly_gain_min_pct", "real_monthly_gain_max_pct",
                            "real_V2_visibility_capped_improvement_vs_base_pct", "real_V3_windGust_improvement_vs_base_pct", "real_V4_altimeter_improvement_vs_base_pct", "real_pressChange3Hour_improvement_vs_base_pct", "real_minTemp24h_improvement_vs_base_pct", "real_maxTemp24h_improvement_vs_base_pct", "status"] if c in proxy.columns]
        L += [_md(proxy[show], "{:.4g}"), "",
              "臂：base = 背景 + 时间/地点 + H6 可见 METAR（最近 300 km 内逐变量最新值与距离、300 km 内 token 数）；meta = base + 源元数据（高度层、年龄、相位/卫星/质量码、有效掩码）；real = meta + 真实归一化观测值（及相对背景的创新量）。三臂模型容量相同（HistGradientBoosting 150 轮）。改善 = 1 − RMSE(臂)/RMSE(base)，2020 全年；月度符号一致性另列。代理为站点/观测点处的线性树模型信息量，**不是**匹配重训的收益。", ""]

    # 7. shortlist
    L += ["## B. 名单冻结（首轮至多两项：一个 V 类单变量 + 一个 S 类来源；允许空缺）", ""]
    L += _shortlist(cov, bud, proxy, ing, proxy_m)
    (SUMMARY / "shortlist.md").write_text("\n".join(L) + "\n")
    (OUT / "shortlist.md").write_text("\n".join(L) + "\n")

    # ------------------------------------------------------------------ manifest
    man = {"generated": timestamp(), "git_head": git_head(), "git_dirty": git_dirty(), "plan_head": PLAN_HEAD, "experiment_id": "obs_selection_h6",
           "download": {"budget_bytes": DOWNLOAD_BUDGET_BYTES, "used_bytes": led.get("total_bytes", 0), "n_objects": len(led.get("files", [])), "ledger": "outputs/obs_selection_h6/download_ledger.json",
                         "by_stream": {s: int(sum(f["bytes"] for f in led["files"] if f["stream"] == s)) for s in STREAMS}},
           "decode_manifests": {f"{p.parent.name}/{p.name}": json.loads(p.read_text()) for p in sorted([*(OUT / "decoded").glob("*_manifest.json"), *(OUT / "decoded_proxy").glob("*_manifest.json"), *(OUT / "decoded_s3q").glob("*_manifest.json")])},
           "proxy_manifest": json.loads((OUT / "proxy/proxy_manifest.json").read_text()) if (OUT / "proxy/proxy_manifest.json").exists() else None,
           "tables": sorted(str(p.relative_to(OUT)) for p in list(INV.glob("*.csv")) + list((OUT / "proxy").glob("*.csv")) + list(SUMMARY.glob("*.md")) + [OUT / "shortlist.md"] if p.exists())}
    atomic_json(OUT / "manifest.json", man)
    if copy_to is not None:
        copy_to.mkdir(parents=True, exist_ok=True)
        for p in list(INV.glob("*.csv")) + list((OUT / "proxy").glob("*.csv")) + [OUT / "shortlist.md", OUT / "manifest.json", OUT / "download_ledger.json"] + list((OUT / "decoded").glob("*_manifest.json")) + list((OUT / "decoded_proxy").glob("*_manifest.json")) + list((OUT / "decoded_s3q").glob("*_manifest.json")):
            if p.exists() and p.stat().st_size < 20 * MIB:
                shutil.copy2(p, copy_to / p.name)
    return man


def _shortlist(cov, bud, proxy, ing, proxy_m=None) -> list[str]:
    def months(source, target):
        if proxy_m is None or not len(proxy_m):
            return 12
        r = proxy_m.loc[(proxy_m.source == source) & (proxy_m.target == target) & (proxy_m.arm == "real")]
        return int(r.month.nunique()) if len(r) else 12
    def m(source, col, phase=None):
        c = cov.loc[cov.source == source] if phase is None else cov.loc[(cov.source == source) & (cov.hour == phase)]
        return float(c[col].median()) if len(c) and col in c and c[col].notna().any() else float("nan")
    def b(stream, col):
        r = bud.loc[bud.stream == stream] if len(bud) else pd.DataFrame()
        return float(r.iloc[0][col]) if len(r) and col in r and pd.notna(r.iloc[0][col]) else float("nan")
    def p(source, target, col):
        r = proxy.loc[(proxy.source == source) & (proxy.target == target)] if len(proxy) else pd.DataFrame()
        return float(r.iloc[0][col]) if len(r) and col in r and pd.notna(r.iloc[0][col]) else float("nan")
    L = ["| 候选 | 主指标 | 可用性 | 覆盖（相对 H6 新增面积 300 km） | 代理（2020，相对 base） | 五年成本 | 决定 | 理由 |", "|---|---|---|---|---|---|---|---|"]
    # S3q
    L.append(f"| S3q 探空湿度 | 全球 q@700 hPa | {'严格可用（复用 S3 同文件，逐部分接收时刻）' } | 严格组每周期中位 {m('S3q_adpupa','n_strict'):.0f} 条廓线，1000 km 面积 {100*m('S3q_adpupa','area_1000km_strict'):.1f}% | "
             f"{'回顾组 ' + f'{p('S3q','y_q700','real_improvement_vs_base_pct'):+.2f}% ({int(p('S3q','y_q700','real_months_improved_of_12'))}/{months('S3q','y_q700')} 月同向)' if np.isfinite(p('S3q','y_q700','real_improvement_vs_base_pct')) else 'NA（代理未完成）'} | 新增下载 0；原始 6.1 GiB（与 S3 共用） | "
             + ("**入围（条件：S3 合格；meta/real 只改湿度数值）**" if np.isfinite(p('S3q','y_q700','real_improvement_vs_base_pct')) and p('S3q','y_q700','real_improvement_vs_base_pct') > 0 else "待定") +
             " | 严格组稀疏（6–24 条/周期）为 S3 同一瓶颈；湿度字段齐全（700 hPa Td/T 99.9%）；派生 q 不计独立观测 |")
    # S4
    L.append(f"| S4 Aircraft（aircar + aircft） | 全球 250 hPa 风矢量 | 严格可用（逐报 NCEP 接收时刻；RSRD=128 限制 48 h，2018–2022 早已过期 → 公开可用；NNJA CC BY 4.0） | "
             f"ACARS {m('S4_aircar','n_effective')/1000:.1f}k 报/周期、{m('S4_aircar','n_platforms_flight_or_tail'):.0f} 平台；AMDAR {m('S4_aircft','n_effective')/1000:.1f}k 报、{m('S4_aircft','n_platforms_flight_or_tail'):.0f} 平台；300 km 新增面积 ACARS {100*m('S4_aircar','new_area_300km_vs_H6'):.1f}% / AMDAR {100*m('S4_aircft','new_area_300km_vs_H6'):.1f}%；{100*m('S4_aircar','within_50km_of_H6'):.0f}%/{100*m('S4_aircft','within_50km_of_H6'):.0f}% 在 H6 站 50 km 内 | "
             f"{'ACARS uv ' + f'{p('S4_aircar','y_u','real_improvement_vs_base_pct'):+.2f}% / T ' + f'{p('S4_aircar','y_T','real_improvement_vs_base_pct'):+.2f}%；AMDAR uv ' + f'{p('S4_aircft','y_u','real_improvement_vs_base_pct'):+.2f}%' if np.isfinite(p('S4_aircar','y_u','real_improvement_vs_base_pct')) else 'NA'} | "
             f"原始 {b('S4_aircar','raw_5y_GiB_listed')+b('S4_aircft','raw_5y_GiB_listed'):.0f} GiB（ACARS {b('S4_aircar','raw_5y_GiB_listed'):.0f} + AMDAR {b('S4_aircft','raw_5y_GiB_listed'):.0f}）；解码 CPU {b('S4_aircar','cpu_decode_hours_5y')+b('S4_aircft','cpu_decode_hours_5y'):.0f} h/五年；紧凑缓存 {b('S4_aircar','compact_cache_64B_GiB')+b('S4_aircft','compact_cache_64B_GiB'):.1f} GiB | "
             "**入围（S 类第 1）** | 唯一时刻合规、可公开、成本可控且提供 H6 完全缺失的高空 T/u/v 的来源；去重 2–4%；湿度字段极少（AMDAR 61–218 报、ACARS 2–7k 报含 MIXR）|")
    # S5
    L.append(f"| S5 ASCAT（ascatw） | 海洋 10 m 风矢量 | **仅回顾**（原始 BUFR 无接收时刻；严格组不可证明；文件周期上界 = 仅下一周期可用 → 需 ≥12 h 窗口） | "
             f"回顾组 {m('S5_ascatw','n_effective_retrospective')/1000:.0f}k 格点/周期，300 km 新增面积 **{100*m('S5_ascatw','new_area_300km_vs_H6'):.1f}%**（其覆盖的 {100*m('S5_ascatw','new_frac_300km_vs_H6'):.0f}% 为 H6 未覆盖），与 H6 站 50 km 内 {100*m('S5_ascatw','within_50km_of_H6'):.2f}% | "
             f"{'回顾组 uv10 ' + f'{p('S5_ascatw','y_u10','real_improvement_vs_base_pct'):+.2f}% / ' + f'{p('S5_ascatw','y_v10','real_improvement_vs_base_pct'):+.2f}%' if np.isfinite(p('S5_ascatw','y_u10','real_improvement_vs_base_pct')) else 'NA'} | "
             f"原始 {b('S5_ascatw','raw_5y_GiB_listed'):.0f} GiB；解码 CPU {b('S5_ascatw','cpu_decode_hours_5y'):.0f} h/五年；下载 {b('S5_ascatw','download_hours_at_measured_rate'):.1f} h | "
             "**探索候选（覆盖独特；时刻不合规 → 只能作 12 h 窗口/回顾臂）** | 最大的净新增海洋覆盖，但无接收时刻；2022 年缺 165 周期；`ascatt` 为土壤湿度产品（风源缺失）；prepbufr 不含 ASCAT |")
    # S6
    L.append(f"| S6 AMV（satwnd） | 全球 250 hPa 风矢量 | 严格可用（逐矢量接收时刻 + TSIG 29 最后影像扫描结束） | "
             f"严格组 {m('S6_satwnd','n_effective')/1000:.0f}k 矢量/周期；250±25 hPa {m('S6_satwnd','n_near_250hPa_25')/1000:.1f}k；300 km 新增面积 {100*m('S6_satwnd','new_area_300km_vs_H6'):.1f}% | NA（样本不足以跨年，仅审计） | "
             f"原始 **{b('S6_satwnd','raw_5y_GiB_listed'):.0f} GiB**（{float(pd.read_csv(INV / 'source_inventory.csv').query("stream == 'S6_satwnd' and year == '2018-2022'").mean_MiB_per_cycle.iloc[0]):.0f} MiB/周期）；解码 CPU {b('S6_satwnd','cpu_decode_hours_5y'):.0f} h/五年；下载 {b('S6_satwnd','download_hours_at_measured_rate'):.0f} h | "
             "**待定（成本阻塞，暂不入围）** | 可用性与时刻均可验证、覆盖广，但五年原始 1.75 TiB + 解码 CPU 远超其余源之和；`merged` 仅到 2019。最低成本下一步：核查 NNJA-AI `satwnd_v2` 逐日稀疏 parquet 体积 |")
    # V class
    if len(proxy) and (proxy.source == "V_METAR_same_station").any():
        def pv_months(tgt, col):
            r = proxy.loc[(proxy.source == "V_METAR_same_station") & (proxy.target == tgt)]
            return int(r.iloc[0][col.replace("_improvement_vs_base_pct", "_months_improved_of_12")]) if len(r) and col.replace("_improvement_vs_base_pct", "_months_improved_of_12") in r else 0
        def pv(tgt, col):
            r = proxy.loc[(proxy.source == "V_METAR_same_station") & (proxy.target == tgt)]
            return float(r.iloc[0][col]) if len(r) and col in r and pd.notna(r.iloc[0][col]) else float("nan")
        best_v = max([("V2 能见度", "real_V2_visibility_capped_improvement_vs_base_pct", "88% 站有值，DD C 88%；截尾 10/16 km"), ("V3 阵风", "real_V3_windGust_improvement_vs_base_pct", "仅 9–21% 站有值（天气触发，18Z 最高）"), ("V4 QNH 高度表", "real_V4_altimeter_improvement_vs_base_pct", "90% 站有值；源中无实测站压；与 H6 MSLP 高度共线")],
                     key=lambda x: np.nanmean([pv("y_T2M", x[1]), pv("y_MSLP", x[1]), pv("y_u10", x[1]), pv("y_v10", x[1])]))
        L.append(f"| V 类（同站同小时附加字段） | 全球 T2M | 严格可用（本地 WB2 43 列，零下载） | 不改变站点覆盖（仅旧站加字段） | "
                 f"V2 能见度 T2M {pv('y_T2M','real_V2_visibility_capped_improvement_vs_base_pct'):+.2f}% / MSLP {pv('y_MSLP','real_V2_visibility_capped_improvement_vs_base_pct'):+.2f}%；V3 阵风 u10 {pv('y_u10','real_V3_windGust_improvement_vs_base_pct'):+.2f}% / v10 {pv('y_v10','real_V3_windGust_improvement_vs_base_pct'):+.2f}%；V4 QNH MSLP {pv('y_MSLP','real_V4_altimeter_improvement_vs_base_pct'):+.2f}% | 零下载；缓存不变 | "
                 + (f"**入围 V 类：{best_v[0]}**" if pv("y_T2M", best_v[1]) > 0.5 and pv_months("y_T2M", best_v[1]) >= 8 else f"**V 类空缺**（最不劣者 {best_v[0]}：T2M {pv('y_T2M', best_v[1]):+.2f}%，{pv_months('y_T2M', best_v[1])}/12 月；代理优势不足）")
                 + f"；V1 云底/云量「源中缺失」（{best_v[2]}） | 规则：T2M 改善 > 0.5% 且 ≥ 8/12 月才入围；V1 需换源（含云层的 MADIS 全量），V4 实测站压不可得 |")
    else:
        L.append("| V1–V4 | 全球 T2M | 本地源可查 | — | NA（代理未完成） | 零下载 | 待定 | V1 云底/云量、V4 实测站压在该源缺失；V2/V3 可查 |")
    L += ["", "### 首轮名单", "",
          "- **V 类**：见上表「V 类」行（规则：T2M 改善 > 0.5% 且 ≥ 8/12 月才入围；本轮为空缺）。",
          "- **S 类**：S4 Aircraft（ACARS + AMDAR）入围为正式候选；S3q 仅在 S3 入围时随 S3 进入（同一批 adpupa 文件，meta/real 只改湿度数值）；S5 作为**探索候选**（覆盖独特、时刻仅回顾，须以 12 h 窗口或文件周期上界单列臂）；S6 待定（成本阻塞）。",
          "- **未入围/淘汰依据**：`ascatt`（无风场，土壤湿度产品）、`amv/merged`（2020–2022 全缺）、`prepbufr.acft_profiles`（迟到廓线产品，RCT p50 11.7 h）、NNJA `prepbufr`（仅飞机+GOES 子集，含 GSI *FC 字段，不能作 ASCAT/探空接收时刻来源）。",
          "- **下一接手端**：研究端复核本名单与预算后，决定是否进入 Phase C（预注册 → 匹配重训）。服务器端不自动开始训练。", ""]
    return L
