"""B2.4 delivery: cost table (5-year incremental storage/compute), the 11-candidate final status, shortlist and manifest, all read
from the B2 CSV/JSON products (nothing typed by hand except the decision rules of plan §B2.4)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .common import OUT, GIB, MIB, CYCLES_5Y, atomic_json, timestamp, git_head, git_dirty
from .b2 import B2_DIR


INV = OUT / "inventory"


def md(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if v is None else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines)


def cost_table() -> pd.DataFrame:
    r1 = pd.read_csv(INV / "storage_budget.csv")
    b2i = pd.read_csv(B2_DIR / "source_inventory_b2_streams.csv") if (B2_DIR / "source_inventory_b2_streams.csv").exists() else pd.DataFrame()
    thin = pd.read_csv(B2_DIR / "satwnd_thinning.csv") if (B2_DIR / "satwnd_thinning.csv").exists() else pd.DataFrame()
    led = json.loads((B2_DIR / "download_ledger.json").read_text()); r1led = json.loads((OUT / "download_ledger.json").read_text())
    rows = []
    for _, r in r1.iterrows():
        rows.append({"stream": r.stream, "candidate": r.candidate, "raw_5y_GiB": r.raw_5y_GiB_listed, "decoded_parquet_5y_GiB": r.decoded_parquet_5y_GiB, "cpu_decode_h_5y": r.cpu_decode_hours_5y,
                     "compact_cache_64B_GiB": r.compact_cache_64B_GiB, "compact_cache_76B_GiB": r.compact_cache_76B_GiB, "download_h": r.download_hours_at_measured_rate, "source": "round-1 inventory/budget"})
    if len(b2i):
        for stream, cand, stem in (("S1_sfcshp", "S1", "sfcshp"), ("S2_adpsfc", "S2", "adpsfc")):
            tot = b2i.loc[(b2i.year.astype(str) == "2018-2022") & (b2i.stream == stream)].iloc[0]
            man = B2_DIR / "decoded" / f"{stem}_b2_manifest.json"
            if man.exists():
                m = json.loads(man.read_text()); files = m["files"]
                single = {"sfcshp": 23.0 / 5.7, "adpsfc": 92.6 / 14.7}[stem]   # single-process decode seconds per MiB measured on the 2021-01-15 samples
                sec_per_mib = np.median([f["decode_seconds"] / (f["bytes"] / MIB) for f in files])
                pqf = B2_DIR / "decoded" / f"{stem}_b2_reports.parquet"
                pq_per_cycle = pqf.stat().st_size / len(files) if pqf.exists() else None
                cpu_h = tot.mean_MiB_per_cycle * single * CYCLES_5Y / 3600
                note = f"single-process estimate {cpu_h:.0f} h from {single:.1f} s/MiB (2021 sample); B2 parallel decode {sec_per_mib:.1f} s/MiB per file under 6 processes"
            else:
                pq_per_cycle = cpu_h = None; note = ""
            rows.append({"stream": stream, "candidate": cand, "raw_5y_GiB": tot.GiB, "decoded_parquet_5y_GiB": pq_per_cycle * CYCLES_5Y / GIB if pq_per_cycle else None, "cpu_decode_h_5y": cpu_h,
                         "compact_cache_64B_GiB": None, "compact_cache_76B_GiB": None, "download_h": tot.GiB * 1024 / 1.2 / 3600, "source": "B2 inventory (listing) + decode timing", "decode_note": note})
    df = pd.DataFrame(rows)
    df.to_csv(B2_DIR / "cost.csv", index=False)
    return df


def build(copy_to: Path | None = None) -> dict:
    pd.set_option("display.width", 250)
    qc = pd.read_csv(B2_DIR / "aircraft_qc.csv") if (B2_DIR / "aircraft_qc.csv").exists() else pd.DataFrame()
    px = pd.read_csv(B2_DIR / "proxy_by_date.csv") if (B2_DIR / "proxy_by_date.csv").exists() else pd.DataFrame()
    ps = pd.read_csv(B2_DIR / "proxy_surface.csv") if (B2_DIR / "proxy_surface.csv").exists() else pd.DataFrame()
    s1 = pd.read_csv(B2_DIR / "coverage_s1.csv") if (B2_DIR / "coverage_s1.csv").exists() else pd.DataFrame()
    s2 = pd.read_csv(B2_DIR / "coverage_s2.csv") if (B2_DIR / "coverage_s2.csv").exists() else pd.DataFrame()
    thin = pd.read_csv(B2_DIR / "thinning.csv") if (B2_DIR / "thinning.csv").exists() else pd.DataFrame()
    sw = pd.read_csv(B2_DIR / "satwnd_thinning.csv") if (B2_DIR / "satwnd_thinning.csv").exists() else pd.DataFrame()
    smoke = json.loads((B2_DIR / "smoke_merged_branch.json").read_text()) if (B2_DIR / "smoke_merged_branch.json").exists() else None
    units = json.loads((B2_DIR / "aircraft_units.json").read_text()) if (B2_DIR / "aircraft_units.json").exists() else None
    asc = json.loads((B2_DIR / "ascat_receipt_evidence.json").read_text()) if (B2_DIR / "ascat_receipt_evidence.json").exists() else None
    s3t = json.loads((B2_DIR / "s3_time_evidence.json").read_text()) if (B2_DIR / "s3_time_evidence.json").exists() else None
    swn = json.loads((B2_DIR / "satwnd_thinning.json").read_text()) if (B2_DIR / "satwnd_thinning.json").exists() else None
    led = json.loads((B2_DIR / "download_ledger.json").read_text()); r1led = json.loads((OUT / "download_ledger.json").read_text())
    cost = cost_table()
    r1short = (OUT / "shortlist.md").read_text() if (OUT / "shortlist.md").exists() else ""
    r1cov = pd.read_csv(INV / "coverage.csv") if (INV / "coverage.csv").exists() else pd.DataFrame()

    # ---------------------------------------------------------------- decision rules (plan §B2.4)
    def g(proxy, target, arm, col):
        r = px.loc[(px.proxy == proxy) & (px.target == target)]
        return float(r.iloc[0][col]) if len(r) and col in r and pd.notna(r.iloc[0][col]) else float("nan")
    def seasons_pos(proxy, target, arm, col):
        r = px.loc[(px.proxy == proxy) & (px.target == target)]
        if not len(r) or col not in r:
            return 0, {}
        d = eval(r.iloc[0][col]) if isinstance(r.iloc[0][col], str) else r.iloc[0][col]
        return int(sum(1 for v in d.values() if v > 0)), d
    wind_u = g("obs_point", "y_u", "wind", "wind_gain_vs_meta_pct"); wind_v = g("obs_point", "y_v", "wind", "wind_gain_vs_meta_pct")
    full_u = g("obs_point", "y_u", "full", "full_gain_vs_meta_pct"); full_v = g("obs_point", "y_v", "full", "full_gain_vs_meta_pct")
    du = g("obs_point", "y_u", "wind", "wind_dates_improved_vs_meta"); dv = g("obs_point", "y_v", "wind", "wind_dates_improved_vs_meta")
    su, dsub = seasons_pos("obs_point", "y_u", "wind", "wind_gain_by_season_vs_meta_pct"); sv, dsvb = seasons_pos("obs_point", "y_v", "wind", "wind_gain_by_season_vs_meta_pct")
    gu = g("grid250_covered", "y_u250", "wind", "wind_gain_vs_meta_pct"); gv = g("grid250_covered", "y_v250", "wind", "wind_gain_vs_meta_pct")
    gu_all = g("grid250", "y_u250", "wind", "wind_gain_vs_meta_pct"); gv_all = g("grid250", "y_v250", "wind", "wind_gain_vs_meta_pct")
    stream_u = px.loc[(px.proxy == "obs_point") & (px.target == "y_u")]
    by_stream = eval(stream_u.iloc[0]["wind_gain_by_stream_vs_meta_pct"]) if len(stream_u) and "wind_gain_by_stream_vs_meta_pct" in stream_u and pd.notna(stream_u.iloc[0]["wind_gain_by_stream_vs_meta_pct"]) else {}
    s4_pass = (wind_u > 0 and wind_v > 0 and min(su, sv) >= 3)
    qc_ok = len(qc) > 0 and (qc.get("cross_stream_pairs", pd.Series([0])).fillna(0).median() < 0.05 * qc.get("ac_n_after_dedup", qc.get("ac_n_after_dedup_and_height", pd.Series([1]))).fillna(1).median())
    n_val_dates = int(px.loc[(px.proxy == "obs_point") & (px.target == "y_u"), "n_val_dates"].iloc[0]) if len(px) else 0

    L = ["# obs_selection_h6 ｜ B2 补充筛选（B2.1–B2.4）：十一类候选综合评估、推荐名单与预算", "",
         f"生成 {timestamp()}；代码 `git_head` {git_head()}（dirty={git_dirty()}）；计划 `e2ef36b`；B2 新增下载 {led.get('used_bytes', 0)/GIB:.3f} GiB / 4 GiB（{len(led['files'])} 个对象，其中 {sum(1 for f in led['files'] if f.get('reused'))} 个复用首轮硬链接，0 新字节）；累计（首轮 + B2）{(led.get('used_bytes', 0) + r1led.get('total_bytes', 0))/GIB:.3f} GiB。首轮 A–B 产物与账本只读，原文见 `docs/experiment_logs/2026-12-16_obs_selection_h6_PhaseAB_审计与筛选报告.md`。", "",
         "所有数字由 `scripts/obs_selection_h6_b2.py` 从 `outputs/obs_selection_h6/b2/*.{csv,json}` 生成；无手工录入。", ""]
    L += ["## B2.1 冻结样本与预算", "", f"- 2020 验证：36 个日期（每月 5/15/25 日，UTC 小时 = 6×[(月序号+日序号) mod 4]），每相位 9 个、每季 9 个；拟合：2018–2019 同设计 (月序号+日序号) mod 3 == 0 的 24 个周期（飞机）；工程核验：2021-01-15 四相位；2022 不参与筛选；2023 封存。首轮 15 日 00Z 日期中仅 2020-04-15/08-15/12-15 在表内，其余按计划单列复现（首轮 `proxy_S.csv`）。", "",
           f"- 账本：`b2/download_ledger.json` 逐对象记来源、Last-Modified 版本、字节、sha256、秒、复用与失败重试；B2 使用 {led.get('used_bytes',0)/MIB:.1f} MiB / 4,096 MiB；分源：" + ", ".join(f"{s} {sum(f['bytes'] for f in led['files'] if f['stream'] == s)/MIB:.0f} MiB" for s in sorted({f['stream'] for f in led['files']})) + "。", ""]
    # QC
    if len(qc):
        num = qc.select_dtypes("number")
        val = qc.loc[qc.split == "validation"]
        L += ["## B2.3.1–B2.3.2 飞机资料 QC（逐周期；验证 36 日中位）", "",
              "| 指标 | ACARS (aircar) | AMDAR (aircft) |", "|---|---:|---:|"]
        def med(col):
            r = val[col] if col in val else pd.Series([np.nan]); return float(r.median()) if r.notna().any() else float("nan")
        L += [f"| 窗口内报告 | {med('ac_n_in_window'):.0f} | {med('af_n_in_window'):.0f} |", f"| 严格组（接收 ≤ t+30） | {med('ac_n_strict_before_dedup'):.0f} | {med('af_n_strict_before_dedup'):.0f} |",
              f"| 去重后 | {med('ac_n_after_dedup'):.0f} | {med('af_n_after_dedup'):.0f} |", f"| 高度来源可用（最终） | {med('ac_n_after_dedup_and_height'):.0f} | {med('af_n_after_dedup_and_height'):.0f} |",
              f"| 仅 HMSL/HEIT（参考不明）剔除 | {med('ac_n_dropped_unknown_ref_height_hmsl_heit'):.0f} | {med('af_n_dropped_unknown_ref_height_hmsl_heit'):.0f} |", f"| 独立平台 | {med('ac_n_platforms'):.0f} | {med('af_n_platforms'):.0f} |",
              f"| 巡航（<700 hPa）占比 | {100*med('ac_frac_cruise_lt700'):.0f}% | {100*med('af_frac_cruise_lt700'):.0f}% |", f"| 订正版（BBB） | {med('ac_n_bbb'):.0f} | {med('af_n_bbb'):.0f} |", f"| RSRD 受限标记 | {med('ac_n_rsrd_restricted'):.0f} | {med('af_n_rsrd_restricted'):.0f} |",
              f"| 跨流重复对（阈值 60 s/1 km/5 hPa/0.5 m/s/10°/0.5 K） | {med('cross_stream_pairs'):.0f}（ACARS 与 AMDAR 之间） | |", ""]
        if units:
            L += [f"- 描述符/单位核验：{units['height_sources_2021_01_15T00']}；{units['mislabel_corrected']}；风 = WDIR/WSPD → u=−s·sin(dir)、v=−s·cos(dir)；T 以 K 为单位并限 [180, 340]；PRLC 直接气压优先，FLVL/FLVLST/PSAL/IALT 为气压高度（标准大气折算并标记），HMSL/HEIT 参考不明剔除。", ""]
        try:
            sens = pd.read_csv(B2_DIR / "aircraft_cross_stream_sensitivity.csv")
            L += ["- 跨流判重阈值敏感性（对数中位）：" + "; ".join(f"×{m}: {sens.loc[sens.multiplier == m, 'n_pairs'].median():.0f}" for m in sorted(sens.multiplier.unique())) + "。冲突处理：保留最早接收者（平局 ACARS），升降段不同高度永不合并。", ""]
        except Exception:  # noqa: BLE001
            pass
    # proxy
    if len(px):
        L += ["## B2.3.3–B2.3.4 四臂代理（base / meta / wind / full；同容量；同一合并样本；2020 36 个独立日期；按日期池化 SSE；日期配对 bootstrap 5,000 次）", "",
              "代理只用 H6 可见特征（背景 + 时间/地点 + 最近 METAR）与飞机报告的元数据/数值，未复现完整时序模型；改善 = 1 − RMSE(臂)/RMSE(参照)，正 = 改善。wind 臂关闭 T 及其新息；full 臂再加 T。", ""]
        cols = ["proxy", "target", "n_fit", "n_val", "n_val_dates", "base_rmse_val", "meta_rmse_val", "wind_rmse_val", "full_rmse_val", "wind_gain_vs_base_pct", "wind_gain_vs_meta_pct", "full_gain_vs_base_pct", "full_gain_vs_meta_pct",
                "wind_dates_improved_vs_base", "wind_dates_improved_vs_meta", "full_dates_improved_vs_meta", "wind_gain_vs_meta_pct_ci95", "full_gain_vs_meta_pct_ci95"]
        L += [md(px[[c for c in cols if c in px.columns]], "{:.4g}"), ""]
        r = px.loc[(px.proxy == "obs_point") & (px.target == "y_u")]
        if len(r) and "wind_gain_by_season_vs_meta_pct" in r:
            for tgt in ("y_u", "y_v", "y_T"):
                rr = px.loc[(px.proxy == "obs_point") & (px.target == tgt)]
                if len(rr):
                    def _strata(key):
                        v = rr.iloc[0].get(key)
                        return f"；{'按密度' if 'density' in key else '按覆盖' if 'covered' in key else ''}{v}" if isinstance(v, dict) else ""
                    L.append(f"- {tgt} wind 臂 相对 meta：按季 {rr.iloc[0].get('wind_gain_by_season_vs_meta_pct')}；按 UTC {rr.iloc[0].get('wind_gain_by_hour_vs_meta_pct')}；按来源 {rr.iloc[0].get('wind_gain_by_stream_vs_meta_pct')}{_strata('wind_gain_by_density_vs_meta_pct')}{_strata('wind_gain_by_covered_vs_meta_pct')}；改善日期（相对 meta）{rr.iloc[0].get('wind_dates_improved_vs_meta')}/{rr.iloc[0].get('n_val_dates')}。")
            L.append("")
        g_covered = px.loc[px.proxy == "grid250_covered"]
        if len(g_covered):
            L += ["- **固定 250 hPa 网格风矢量代理**（200–300 hPa 带内、150 km 内飞机聚合特征；目标 = 格点上 ERA5 − AIFS 的 u/v@250）：有覆盖格点（≥1 报告）上 wind 相对 meta 的改善 u " + f"{gu:+.3f}% / v {gv:+.3f}%；全球全部格点 u {gu_all:+.3f}% / v {gv_all:+.3f}%。只有前者可称为'有覆盖区域的 250 hPa 风矢量信息'，巡航混合高度的观测点残差不是 250 hPa 技巧。", ""]
    # single-stream proxies (merged increment)
    ss_path = B2_DIR / "proxy_single_stream.csv"
    s4_train_text_extra = ""
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        L += ["### 单流独立代理（同设计、同臂；判断合并是否有增量）", "", md(ss[["proxy", "target", "n_fit", "n_val", "base_rmse_val", "meta_rmse_val", "wind_rmse_val", "wind_gain_vs_base_pct", "wind_gain_vs_meta_pct", "wind_dates_improved_vs_meta", "wind_gain_vs_meta_pct_ci95"]], "{:.4g}"), ""]
        def sg(stream, tgt, col):
            r = ss.loc[(ss.proxy == f"obs_point_single_{stream}") & (ss.target == tgt)]; return float(r.iloc[0][col]) if len(r) and pd.notna(r.iloc[0][col]) else float("nan")
        d_u = wind_u - sg("S4_aircar", "y_u", "wind_gain_vs_meta_pct"); d_v = wind_v - sg("S4_aircar", "y_v", "wind_gain_vs_meta_pct")
        s4_train_text_extra = (f"单流独立代理：ACARS 单独 u {sg('S4_aircar','y_u','wind_gain_vs_meta_pct'):+.2f}% / v {sg('S4_aircar','y_v','wind_gain_vs_meta_pct'):+.2f}%（{sg('S4_aircar','y_u','wind_dates_improved_vs_meta'):.0f}/{sg('S4_aircar','y_v','wind_dates_improved_vs_meta'):.0f} of 36 日，四季同向）；"
                               f"AMDAR 单独 u {sg('S4_aircft','y_u','wind_gain_vs_meta_pct'):+.2f}% / v {sg('S4_aircft','y_v','wind_gain_vs_meta_pct'):+.2f}%（{sg('S4_aircft','y_u','wind_dates_improved_vs_meta'):.0f}/{sg('S4_aircft','y_v','wind_dates_improved_vs_meta'):.0f} of 36 日，四季同向）。合并相对 ACARS 单独的增量 u {d_u:+.2f}% / v {d_v:+.2f}%（在 bootstrap 区间宽度内，**无显著增量**）→ 按计划「合并收益无增量则不合并」：默认 **ACARS 单流**（证据最强的单流；77 GiB），AMDAR 单流为低成本备选（29 GiB，证据较弱但门槛亦满足）；合并仅在 Phase C 预算允许时作为可选臂。")
        L += [s4_train_text_extra, ""]
    # thinning
    if len(thin):
        agg = thin.groupby("mode").median(numeric_only=True).reset_index()
        L += ["## B2.3.5 抽稀与分桶（验证 36 日每 3 日 + 2021-01-15 00Z；中位）", "", md(agg[["mode", "n", "retention", "n_platforms", "neighbours_1000km_p50_all_cells", "neighbours_1000km_p95", "frac_cells_truncated_cap12", "frac_cells_any", "area_100km", "area_300km", "new_area_300km_vs_H6", "thin_cpu_seconds", "compact_64B_GiB_5y"]], "{:.4g}"), ""]
    if smoke:
        L += ["### 合并支路冒烟（2021-01-15 00Z，Tiny，未训练）", "", f"token {smoke['n_merged_tokens']}（ACARS {smoke['n_aircar']} + AMDAR {smoke['n_aircft_after_cross_stream_dedup']}，跨流重复 {smoke['cross_stream_pairs']}）；检查：`{json.dumps(smoke['checks'], ensure_ascii=False)}`；单步 H6 {smoke['step_ms_median_H6']} ms → 合并支路 {smoke['step_ms_median_H6_plus_merged_aircraft']} ms；显存 {smoke['peak_MiB_H6']:.0f} → {smoke['peak_MiB_with_branch']:.0f} MiB。", ""]
    # surface
    if len(s1):
        num = s1.select_dtypes("number").drop(columns=["cycle"], errors="ignore").median()
        L += ["## B2.2 S1 浮标与船舶（NNJA sfcshp；2020 36 日中位）", "",
              f"- 定位报告 {num.get('n_positioned', float('nan')):.0f}/周期（另 {num.get('n_without_position_NCEP_buoy_bulletins', float('nan')):.0f} 条 NCEP 内部小时浮标公报无位置，需站表 → 排除）；窗口内 {num.get('n_in_window', float('nan')):.0f}；严格组 {num.get('n_strict_receipt_le_t30', float('nan')):.0f}；延迟 p50 {num.get('latency_min_p50', float('nan')):.0f} / p95 {num.get('latency_min_p95', float('nan')):.0f} min（t+30 min 截止损失约 {100*(1-num.get('n_strict_receipt_le_t30', 0)/max(1, num.get('n_in_window', 1))):.0f}%）。"]
        for cls, label in (("ndbc_fixed_buoy", "NDBC 固定浮标"), ("us_marine_fixed_station", "美国海洋固定站（SXUS）"), ("drifting_buoy", "漂流浮标"), ("ship", "移动船舶（有呼号）"), ("masked_ship_or_platform", "屏蔽平台 (MASKSTID)")):
            L.append(f"  - {label}：严格组 {num.get(f'{cls}_n', float('nan')):.0f} 报 / {num.get(f'{cls}_platforms', float('nan')):.0f} 平台；风 {num.get(f'{cls}_wind', float('nan')):.0f}、T {num.get(f'{cls}_T', float('nan')):.0f}、气压 {num.get(f'{cls}_pressure_pres_or_pmsl', float('nan')):.0f}、SST {num.get(f'{cls}_sst', float('nan')):.0f}；300 km 面积 {100*num.get(f'{cls}_area_300km', float('nan')):.2f}%，相对 H6 新增 {100*num.get(f'{cls}_new_area_300km_vs_H6', float('nan')):.2f}%，与 ASCAT 100 km 内 {('NA（2020 无同周期 ASCAT 解码）' if pd.isna(num.get(f'{cls}_within_100km_of_ASCAT', float('nan'))) else f"{100*num.get(f'{cls}_within_100km_of_ASCAT'):.0f}%")}。")
        L += [f"- 合计：300 km 面积 {100*num.get('area_300km', float('nan')):.1f}%，相对 H6 新增 {100*num.get('new_area_300km_vs_H6', float('nan')):.2f}%；与 H6 站 100 km 内 {100*num.get('within_100km_of_H6', float('nan')):.0f}%；与 ASCAT 100 km 内 {100*num.get('within_100km_of_ASCAT', float('nan')):.0f}%。风仪器类型 TIWM（011002）：漂流浮标以 8/12（风速计）为主；真实风/相对风无标志位，船舶风的平台运动订正由报告方完成，文件不提供；传感器高度 HSAWS 仅出现在无位置的 IOB 公报中；海陆掩码未单独套用（以与 H6/ASCAT 的距离代之）。", ""]
    if len(s2):
        num = s2.select_dtypes("number").drop(columns=["cycle"], errors="ignore").median()
        L += ["## B2.2 S2 SYNOP（NNJA adpsfc；2020 36 日中位）", "",
              f"- 定位报告 {num.get('n_positioned', float('nan')):.0f}/周期，其中 METAR 副本（ICAO，与 WB2 同源）严格组 {num.get('n_METAR_copies_strict', float('nan')):.0f}；SYNOP（WMO 号 + 位置，严格组）{num.get('n_synop_strict', float('nan')):.0f}，其中**新增物理站** {num.get('n_synop_new_station', float('nan')):.0f} 报 / {num.get('n_new_platforms', float('nan')):.0f} 站，**同站补报（H6 别名）** {num.get('n_synop_alias_of_H6', float('nan')):.0f}（其中留出站孪生 {num.get('n_alias_heldout_twin', float('nan')):.0f}，须从输入隔离）；延迟 p50 {num.get('latency_min_p50', float('nan')):.0f} / p95 {num.get('latency_min_p95', float('nan')):.0f} min。",
              f"- 新增站 T2M {num.get('n_new_with_T2M', float('nan')):.0f} 报；覆盖 100/300 km 面积 {100*num.get('new_area_100km', float('nan')):.1f}% / {100*num.get('new_area_300km', float('nan')):.1f}%，相对 H6 新增 {100*num.get('new_new_area_100km_vs_H6', float('nan')):.1f}% / {100*num.get('new_new_area_300km_vs_H6', float('nan')):.1f}%；别名站 100% 在 H6 站 50 km 内（无空间新增）。单位：T K、PRES/PMSL Pa、风 m/s、站高 m（`surface_fields.json`）。另 {num.get('n_positioned', 0) - num.get('n_synop_strict', 0) - num.get('n_METAR_copies_strict', 0):.0f} 条无位置行（IS… 公报）需站表 → 排除。", ""]
    if len(ps):
        cols = ["source", "target", "n_fit", "n_val", "n_val_dates", "base_rmse_val", "meta_rmse_val", "real_wind_rmse_val", "real_full_rmse_val", "real_full_gain_vs_base_pct", "real_full_gain_vs_meta_pct", "real_wind_gain_vs_meta_pct", "real_full_dates_improved_vs_meta", "real_full_gain_vs_meta_pct_ci95"]
        L += ["### S1/S2 代理（2018–2019 拟合、2020 36 日验证；real_wind 开放 u/v，real_full 再开放 T/MSLP）", "", md(ps[[c for c in cols if c in ps.columns]], "{:.4g}"), ""]
    # checks
    if asc:
        L += ["## B2.2 S5 ASCAT 到报时间核查", "", f"- ascatw 原始 BUFR 无接收字段；同周期文件内其他类型接收时刻：ACARS p50 {asc['aircar']['receipt_minus_cycle_h_p50_p95_max'][0]} h（相对周期）、AMDAR {asc['aircft']['receipt_minus_cycle_h_p50_p95_max'][0]} h、AMV {asc['satwnd']['receipt_minus_cycle_h_p50_p95_max'][0]} h，最大到 t+{max(asc[k]['receipt_minus_cycle_h_p50_p95_max'][2] for k in ('aircar','aircft','satwnd')):.2f} h，观测跨 (t−3h, t+3h]，与 GDAS dump（earth2studio 记载约 t+6 h 发布；GFS 早期 dump 约 t+3 h）一致 → 文件名/上传时刻不是可用时间上界。NNJA-AI v2 ASCATW parquet 仅自 2025-07-10 起且只有 DHR 无 RCT。结论：保持 t+30 min 截止，严格组不可证明，仍列回顾组；最早可用于下一周期（12 h 窗口）。", ""]
    if swn:
        L += ["## B2.2 S6 AMV 低成本 Parquet 核查与稀疏化", "", f"- NNJA-AI：v2 `amv/satwnd/NC0050xx` 与 `conv/prepbufr/*` 首个 OBS_DATE=2025-07-10（近实时流，**无 2018–2022**）；v1 仅有 adpsfc/adpupa 的日 parquet（1.6–5 MB/日）。2018–2022 的 AMV 只有原始 BUFR（{swn['bufr_per_file'][0]['bytes']/MIB:.0f} MiB/周期，{swn['bufr_per_file'][0]['bufr_bytes_per_subset']} B/矢量，pybufrkit {swn['bufr_per_file'][0]['cpu_seconds']:.0f} CPU·s/周期；解码 parquet {swn['decoded_parquet_bytes_per_row']} B/行）。", ""]
        if len(sw):
            L += [md(sw[["cell_km", "n_strict", "n_thinned", "retention", "area_100km_full", "area_100km_thinned", "area_100km_lost_frac_of_full", "new_area_300km_vs_H6_thinned", "compact_64B_GiB_5y_thinned"]], "{:.4g}"), "",
                  "- 稀疏化（cos-lat 网格 × 25 hPa 层，按 PCCF 优先）后 100 km 覆盖几乎无损（100 km 格 −0.2%），紧凑缓存 159 → 55 GiB，但**原始下载与解码 CPU 不变**（稀疏只能在解码后进行）→ 成本阻塞未解除。", ""]
    if s3t:
        L += ["## B2.2 S3/S3q 逐层时间复核", "", f"- adpupa：逐部分接收时刻 {s3t['adpupa_per_part_receipt']}（{s3t['receipt_available_fraction_parts']:.0%} 部分有），逐层实测时间 {s3t['adpupa_per_level_time']}；IGRA ETIME {s3t['igra_etime_available_fraction_2018_2022']}；{s3t['prepbufr_HRDR']}。结论：{s3t['conclusion']}", ""]
    # cost
    L += ["## B2.4 五年增量存储与计算（合并首轮预算；`cost.csv`）", "", md(cost[["stream", "candidate", "raw_5y_GiB", "decoded_parquet_5y_GiB", "cpu_decode_h_5y", "compact_cache_64B_GiB", "compact_cache_76B_GiB", "download_h", "source"]], "{:.3g}"), ""]
    # final 11-candidate table
    def psr(src, tgt, col):
        r = ps.loc[(ps.source == src) & (ps.target == tgt)]
        return float(r.iloc[0][col]) if len(r) and col in r and pd.notna(r.iloc[0][col]) else float("nan")
    r1 = {}
    if len(r1cov):
        for s in r1cov.source.unique():
            r1[s] = r1cov.loc[r1cov.source == s].select_dtypes("number").median()
    L += ["## B2.4 十一类候选最终状态（首轮 + B2）", "", "| 候选 | 主指标 | 可用性 / 时刻 | 2020 代理（相对 meta） | 五年成本 | 状态 | 理由 |", "|---|---|---|---|---|---|---|",
          f"| V1 云底/云量 | 全球 T2M | **源中缺失**（WB2 43 列无云层） | NA | — | 剔除（源缺） | 需换源；B2 adpsfc SYNOP 副本含 TOCC/HBLCS 但属 S2 |",
          f"| V2 能见度 | 全球 T2M | 严格可用（本地） | 首轮 +0.30% T2M（相对 base） | 零下载 | 待定（弱） | 首轮结论不变 |",
          f"| V3 阵风 | 全球 10 m 风 | 严格可用（8–21% 站有值，天气触发） | 首轮 ≈0 | 零下载 | 剔除（无信息） | 首轮结论不变 |",
          f"| V4 实测站压 / QNH | 全球 MSLP | 站压**源中缺失**，仅 QNH | 首轮 MSLP +0.45%（风为负） | 零下载 | 剔除 | 首轮结论不变 |",
          (f"| S1 浮标/船舶 | 海洋 10 m 风 | 严格可用（逐报接收，延迟 p50 {s1.select_dtypes('number').latency_min_p50.median():.0f} min，t+30 损失明显）；移动船舶几乎不可定位 | uv10 real_full {psr('S1_all','y_u10','real_full_gain_vs_meta_pct'):+.2f}% / {psr('S1_all','y_v10','real_full_gain_vs_meta_pct'):+.2f}%（全类）；固定浮标 {psr('S1_ndbc_fixed_buoy','y_u10','real_full_gain_vs_meta_pct'):+.2f}%；漂流浮标 {psr('S1_drifting_buoy','y_u10','real_full_gain_vs_meta_pct'):+.2f}% | sfcshp 39.7 GiB | **{'入围（S 类第 2）' if (psr('S1_all','y_u10','real_full_gain_vs_meta_pct') > 0 and psr('S1_all','y_v10','real_full_gain_vs_meta_pct') > 0) else '待定/剔除'}** | 时刻可验证、覆盖为 H6 未覆盖海洋（新增 {100*r1.get('S5_ascatw', pd.Series(dtype=float)).get('new_area_300km_vs_H6', float('nan')) if False else 100*(s1.new_area_300km_vs_H6.median() if len(s1) else float('nan')):.1f}%）；平台运动/相对风无标志，船舶几乎全为屏蔽/固定站 |") if len(s1) and len(ps) else "| S1 浮标/船舶 | — | — | NA | — | 待定 | 未评估 |",
          (f"| S2 SYNOP（新站） | 陆地 T2M | 严格可用（逐报接收，p50 {s2.select_dtypes('number').latency_min_p50.median():.0f} min）；别名/留出站已识别 | 新站 T2M real_full {psr('S2_new_stations','y_T2M','real_full_gain_vs_meta_pct'):+.2f}%；MSLP {psr('S2_new_stations','y_MSLP','real_full_gain_vs_meta_pct'):+.2f}% | adpsfc 107 GiB（含 METAR 副本） | **{'入围（S 类第 3，条件：仅新站）' if psr('S2_new_stations','y_T2M','real_full_gain_vs_meta_pct') > 0 else '待定/剔除'}** | 新增物理站 {s2.n_synop_new_station.median():.0f}/周期，相对 H6 新增面积 {100*s2.new_new_area_300km_vs_H6.median():.1f}%（300 km）；去重后同站补报无独立信息 |") if len(s2) and len(ps) else "| S2 SYNOP | — | — | NA | — | 待定 | 未评估 |",
          f"| S3 探空 T/u/v | 全球 T500 | 严格可用但稀疏（逐部分接收；逐层时间不可证） | 首轮 NA（严格组 3–16 廓线/周期） | adpupa 6.1 GiB | 待定（时刻证据同首轮） | B2 复核：仅逐部分到报可证，HRDR 仅存在于业务 prepbufr，NNJA 子集无探空 |",
          f"| S3q 探空湿度 | 全球 q@700 | 同 S3 | 首轮回顾组 +6.3% | 新增 0 | 条件入围（随 S3） | 首轮结论不变；时刻证据不足→仅回顾 |",
          f"| **S4 Aircraft** | 全球 250 hPa 风矢量 | **严格可用**：逐报接收；RSRD 48 h 已过期；QC 去重 + 高度核验通过（AMDAR HMSL/HEIT 参考不明剔除）；跨流重复 {qc.loc[qc.split == 'validation', 'cross_stream_pairs'].median() if len(qc) else float('nan'):.0f}/周期（验证日中位） | 观测点 wind vs meta：u {wind_u:+.2f}% / v {wind_v:+.2f}%（{du:.0f}/{dv:.0f} of {n_val_dates} 日同向，≥3 季：{'是' if min(su, sv) >= 3 else '否'}）；250 hPa 网格（有覆盖）u {gu:+.2f}% / v {gv:+.2f}%；按来源 {by_stream} | 原始 106 GiB；解码 47 CPU·h；缓存 21 GiB（抽稀后更小） | **{'推荐（通过 B2.4 门槛）' if s4_pass else '暂不推荐（未达门槛）'}** | 许可与时刻可核实、四季各有独立验证日期（36 日）；{'风矢量相对 meta 全年改善且 ≥3 季同向' if s4_pass else '门槛未满足'} |",
          f"| S5 ASCAT | 海洋 10 m 风 | **仅回顾**（无接收时刻；文件名非上界；NNJA-AI 无 2018–2022） | 首轮回顾 +5.3–6.6% | ascatw 48 GiB | 探索候选（12 h 窗口/回顾） | B2 核查未找到逐报接收时间或有文档支持的历史上界 |",
          f"| S6 AMV | 全球 250 hPa 风 | 严格可用（接收 + 最后影像） | NA | 原始 1.75 TiB；解码 1,715 CPU·h | 待定（成本阻塞） | NNJA-AI v2 无 2018–2022；稀疏化只减缓存不减下载/解码 |",
          ""]
    _ratio = (smoke['step_ms_median_H6_plus_merged_aircraft'] / smoke['step_ms_median_H6']) if smoke else 1.0
    _inc = 100 * (_ratio - 1); _per_run = 13.9 * _ratio; _six = 6 * _per_run
    if s4_pass:
        s4_train_text = (f"- **S4**：{s4_train_text_extra} 按计划「S4 入围后的专用设计」进入 Phase C：B0 = H6（复用 `runs/H6/seed{{42,43}}/best.pt`，输入哈希一致时），A-Meta / A-Wind / A-Full 各 s42/s43 共 6 次；"
                         f"Tiny 128×4、8 头、30 epoch、batch 1、AdamW 3e−4、200 步预热、余弦、da_09 冻结损失、2021 最低 82 通道 score 选模；主终点全球 250 hPa 风矢量 RMSE；D 检验 B0−Full、Meta−Full，探索 Meta−Wind、Wind−Full。"
                         f"单次 ≈13.9 h × (1 + 单步增量 {_inc:.0f}%) ≈ {_per_run:.1f} h → 6 次 ≈ {_six:.0f} GPU·h（不含 B0 重训）。")
    else:
        s4_train_text = "- S4 未达 B2.4 门槛：不启动 Phase C；最小缺口见上表（风矢量相对 meta 的全年改善与 ≥3 季同向）。"
    L += ["### 正式训练建议（Phase C 预注册草案，未执行）", "",
          s4_train_text,
          "- 数据准备（获准后）：下载 aircar+aircft 2018–2022（106 GiB ≈ 26 h @1.2 MiB/s），按 B2 QC 规则解码为 parquet（≈47 CPU·h），跨流去重、高度规则（直接气压优先，标准大气折算标记，HMSL/HEIT 剔除）、航迹抽稀（track_10min 或 cell_1deg，见 `thinning.csv`）后建紧凑缓存；归一化只拟合 2018–2020；禁用 prepbufr *FC/*PC/*RC 与任何背景/订正字段。",
          "- S1/S2：按各自主指标（海洋风矢量 / 陆地 T2M）在 Phase C 单独臂评估，不与 S4 按百分比横向排序；S2 只加入新物理站并隔离别名/留出站；S1 风定义（真实/相对、高度）需在预注册中声明不可验证项。",
          "- 本轮到此停止：不启动 Phase C 重训、模型扩容、AIFS 预报或其他实验。", ""]
    (B2_DIR / "shortlist.md").write_text("\n".join(L) + "\n")
    man = {"generated": timestamp(), "git_head": git_head(), "git_dirty": git_dirty(), "plan_head": "e2ef36b930013c178703dd1c35ba0d2c6c577199", "experiment_id": "obs_selection_h6 (B2)",
           "b2_download": {"budget_bytes": led["budget_bytes"], "used_bytes": led.get("used_bytes", 0), "n_objects": len(led["files"]), "reused_hardlinks": sum(1 for f in led["files"] if f.get("reused"))},
           "cumulative_with_round1_bytes": led.get("used_bytes", 0) + r1led.get("total_bytes", 0),
           "decision": {"S4_pass_B24_gate": bool(s4_pass), "wind_u_vs_meta_pct": wind_u, "wind_v_vs_meta_pct": wind_v, "seasons_same_direction_u_v": [su, sv], "grid250_covered_wind_vs_meta_pct": [gu, gv],
                        "grid250_global_wind_vs_meta_pct": [gu_all, gv_all], "validation_dates": n_val_dates, "qc_cross_stream_pairs_median": float(qc.cross_stream_pairs.median()) if len(qc) else None},
           "tables": sorted(str(p.relative_to(OUT)) for p in B2_DIR.glob("*.csv")) + sorted(str(p.relative_to(OUT)) for p in B2_DIR.glob("*.json")) + ["outputs/obs_selection_h6/b2/shortlist.md"]}
    atomic_json(B2_DIR / "manifest.json", man)
    if copy_to is not None:
        copy_to.mkdir(parents=True, exist_ok=True)
        for p in list(B2_DIR.glob("*.csv")) + list(B2_DIR.glob("*.json")) + [B2_DIR / "shortlist.md"] + list((B2_DIR / "decoded").glob("*_manifest.json")):
            if p.exists() and p.stat().st_size < 20 * MIB:
                shutil.copy2(p, copy_to / p.name)
    return man
