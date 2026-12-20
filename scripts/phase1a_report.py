"""Script-generated tables of Phase 1A (``outputs/phase1a_nc_selection/<run_id>/summary/report.md`` + ``tables.json`` + curves).

The human-written run record / final report live in docs/experiment_logs/; this module only renders the self-contained
machine tables from the artefacts under the run directory (no numbers are typed by hand).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

KEY_CHANNELS = ["2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential@500hPa", "temperature@850hPa",
                "u_component_of_wind@250hPa", "v_component_of_wind@250hPa", "specific_humidity@700hPa", "v_component_of_wind@50hPa", "vertical_velocity@50hPa", "vertical_velocity@100hPa"]
UNIT = {"2m_temperature": "K", "mean_sea_level_pressure": "Pa", "10m_u_component_of_wind": "m/s", "10m_v_component_of_wind": "m/s"}


def _fmt(x, nd=6):
    return "—" if x is None else f"{x:.{nd}f}"


def load_all(lib) -> dict:
    S = lib.SUMMARY
    read = lambda p: json.loads(Path(p).read_text()) if Path(p).exists() else None  # noqa: E731
    return {"preflight": read(lib.PREFLIGHT / "preflight.json"), "parameter_match": read(lib.PREFLIGHT / "parameter_match.json"), "cache": read(lib.PREFLIGHT / "cache.json"),
            "profile": read(lib.PROFILE / "profile.json"), "budget": read(lib.PROFILE / "budget.json"), "preparation": read(lib.OUT / "preparation.json"),
            "smoke": {a: read(lib.SMOKE / f"{a}_s42" / "smoke.json") for a in lib.ARMS}, "runs": {(a, s): read(lib.run_dir(a, s) / "result.json") for a in lib.ARMS for s in (42, 43)},
            "selection": read(S / "selection_stage1.json"), "eval": {p.stem[len("summary_"):]: read(p) for p in sorted(lib.EVAL.glob("summary_*.json"))} if lib.EVAL.exists() else {},
            "latency": read(S / "latency.json"), "decision": read(S / "decision.json"), "queue": read(lib.OUT / "queue_status.json")}


def run_rows(lib, A: dict) -> list[dict]:
    rows = []
    for (arm, seed), r in A["runs"].items():
        if r is None:
            continue
        ev = A["eval"].get(lib.run_name(arm, seed)); lat = (A["latency"] or {}).get("runs", {}).get(lib.run_name(arm, seed))
        rows.append({"arm": arm, "seed": seed, "params": r["parameters"], "best_epoch": (r["best_epoch"] + 1) if r.get("best_epoch") is not None else None, "last_epoch": r["steps"] // lib.TRAIN_CYCLES, "score": r["selected_validation"]["score"],
                     "t2m": r["selected_validation"]["physical_rmse_by_channel"]["2m_temperature"], "gpu_h": r["wall_seconds"] / 3600, "peak_MiB": r["peak_memory_MiB"],
                     "ms_step_compute": 1000 * r["training_compute_seconds"] / r["steps"], "ms_step_wall": 1000 * r["wall_seconds"] / r["steps"], "data_wait_h": r["data_wait_seconds"] / 3600,
                     "val_s": float(np.mean([h["validation_seconds"] for h in r["validation_history"]])), "lat": lat, "eval": ev, "best_step": r["best_step"], "config_sha256": r["signature"]["config_sha256"][:12]})
    return rows


def write_report(lib) -> dict:
    A = load_all(lib)
    lib.SUMMARY.mkdir(parents=True, exist_ok=True)
    rows = run_rows(lib, A)
    out = []
    out.append(f"# Phase 1A ｜ 四种静态背景订正网络选择 ｜ 机器表格（脚本生成 {lib.now()}）\n")
    out.append(f"实验 ID `{lib.EXP_ID}` ｜ 运行目录 `outputs/phase1a_nc_selection/{lib.RUN_ID}/` ｜ 计划 `docs/PHASE1A_NC_SELECTION_PLAN.md` @ 2a3af4b ｜ git `{(A['preflight'] or {}).get('git', {}).get('head', '?')}`\n")
    out.append("所有数字由 `scripts/run_phase1a_nc.py --stage report` 从运行目录的产物渲染；人工叙事见 `docs/experiment_logs/2026-12-19_phase1a_nc_selection_*.md`。\n")
    # ---- preflight ---------------------------------------------------------------------------------------------
    pf = A["preflight"] or {}
    if pf:
        out.append("## 1. 预检\n")
        out.append(f"- Dataset V1.0.1 状态：**{pf['freeze_v1_0_1']['status']}**（`{pf['freeze_v1_0_1']['sha256'][:16]}…`）；存储守卫：`{pf['storage_guard']['resolved']}`（{pf['storage_guard']['source']}）")
        sp = pf["splits"]
        out.append(f"- 划分：训练 {sp['train']['n']}（{sp['train']['first']} → {sp['train']['last']}），验证 {sp['val']['n']}（{sp['val']['first']} → {sp['val']['last']}），四相位各 {sp['phases_val']['0']}；交集 {sp['intersection']}；筛选仅 `pair_ok`（{sp['filter']}）；训练期 ACARS 缺档周期 {sp['aircraft_gap_cycles_train_not_excluded']} 个**未剔除**（本实验不读观测）")
        out.append(f"- 损失权重 sha `{pf['loss_statistics']['sha256'][:16]}…`（4,384 周期、complete）；归一化 sha `{pf['normalization']['sha256'][:16]}…`（= dataset_v1 `legacy_state`，T2M input_std {pf['normalization']['T2M_input_std']:.4f}）")
        st = pf["static"]
        out.append(f"- 静态场 sha `{st['npz_sha256'][:16]}…`，NaN {st['nan_count']}，日期变更线两侧 coast_distance 最大差 {st['coast_distance_max_abs_diff_across_dateline_km']:.3f} km；陆格 {st['land_fraction_threshold_cells']}，高地（≥{lib.HIGH_TERRAIN_M:.0f} m）格 {st['high_terrain_cells']}；标准化 sha `{pf['static_standardization']['standardized_sha256'][:16]}…`（{pf['static_standardization']['rule']}）")
        pm = pf["parameter_match"]
        out.append(f"- 参数匹配目标 S = {pm['target']['trainable_parameters']:,}（±10 % → [{pm['target']['window'][0]:,}, {pm['target']['window'][1]:,}]）：" + "；".join(f"{a} {c['trainable_parameters']:,}（{c['gap_fraction'] * 100:+.2f}%）" for a, c in pm["chosen"].items() if c["gap_fraction"] is not None) + f"；T {pm['chosen']['T']['trainable_parameters']:,}")
        out.append(f"- 配置：T {json.dumps(pm['chosen']['T']['config'])}；S {json.dumps(pm['chosen']['S']['config'])}；A {json.dumps({k: v for k, v in pm['chosen']['A']['config'].items()})}；P {json.dumps(pm['chosen']['P']['config'])}")
        an = pf["legacy_anchor_direct"]
        out.append(f"- **历史锚点**（Tiny NC30 s42 `best.pt` 经本适配器直读路径）：score {an['s42']['score']:.6f} / T2M {an['s42']['t2m']:.6f} K，期望 {an['s42']['expected']['score']} / {an['s42']['expected']['t2m']}，|Δ| {an['s42']['abs_diff']['score']:.1e} / {an['s42']['abs_diff']['t2m']:.1e}，容差 1e-5 → {'通过' if an['s42']['within_1e-5'] else '未通过'}；s43 {an['s43'].get('score', float('nan')):.6f} / {an['s43'].get('t2m', float('nan')):.6f}；背景 {an['background']['score']:.6f} / {an['background']['t2m']:.6f}")
        if "legacy_anchor_cache" in pf:
            ac = pf["legacy_anchor_cache"]
            out.append(f"- 锚点经紧凑缓存：score {ac['s42']['score']:.6f} / T2M {ac['s42']['t2m']:.6f} K（与直读 {'一致' if ac['s42']['score'] == an['s42']['score'] else '不一致'}）")
        c = A["cache"]
        if c:
            out.append(f"- 紧凑缓存：{c['GiB']:.1f} GiB，{c['built']['train']['n']} + {c['built']['val']['n']} 周期，逐位校验 {'通过' if c['verified'] else '失败'}（抽 {c['verify']['train']['n_checked']} + {c['verify']['val']['n_checked']}，签名 {c['verify']['train']['cache_signature'][:16]}…）")
        out.append("")
    # ---- smoke / profile / budget ---------------------------------------------------------------------------------
    if A["profile"]:
        pr, bd = A["profile"], A["budget"]
        out.append("## 2. 冒烟、吞吐与预算\n")
        out.append("| 臂 | 参数 | 冒烟 单步 ms | 冒烟 峰值 MiB | 8 样本短拟合 loss 首末 | 验证吞吐 样本/s | 常驻推理 ms | 检查 |")
        out.append("|---|---:|---:|---:|---|---:|---:|---|")
        for a in lib.ARMS:
            sm = A["smoke"].get(a); vt = pr["val_throughput"].get(a, {})
            if sm:
                out.append(f"| {a} | {sm['n_params']:,} | {sm['ms_per_step_timed']:.1f} | {sm['peak_memory_MiB']:.0f} | {sm['short_fit']['loss_first8_mean']:.4f} → {sm['short_fit']['loss_last8_mean']:.4f}（×{sm['short_fit']['ratio']:.3f}） | {vt.get('samples_per_s', float('nan')):.1f} | {vt.get('resident_infer_ms', float('nan')):.1f} | {'全过' if sm['passed'] else '未全过'} |")
        io = pr
        out.append(f"\nI/O（4 worker DataLoader，训练划分）：直读单进程 {io['io_direct_1']['samples_per_s_total']:.2f} 样本/s（{io['io_direct_1']['MiB_per_s_total']:.0f} MiB/s），两进程并发合计 {io['io_direct_2']['samples_per_s_total']:.2f}（惩罚 ×{io['hdd_concurrency_penalty_direct']:.2f}）" +
                   (f"；缓存单进程 {io['io_cache_1']['samples_per_s_total']:.2f}，两进程 {io['io_cache_2']['samples_per_s_total']:.2f}" if "io_cache_1" in io else "") + f"。HDD 受压则串行判定：{'是' if io['serialise_if_hdd_pressed'] else '否'}。")
        out.append(f"\n预算估计（数据源 {bd['data_source']}）：" + "；".join(f"{a} {v['wall_h_two_concurrent']:.1f} h/次（计算 {v['train_compute_h']:.2f} h + 验证 {v['validation_h']:.2f} h，峰值 {v['peak_memory_MiB']:.0f} MiB）" for a, v in bd["per_arm"].items()) +
                   f"。四次 s42 ≈ {bd['s42_four_arms_gpu_h']:.1f} GPU·h，两次 s43（{', '.join(bd['s43_two_most_expensive'])}）≈ {bd['s43_gpu_h']:.1f}，评估 ≈ {bd['evaluation_and_latency_gpu_h']:.1f}，**合计 ≈ {bd['total_gpu_h_estimate']:.1f} GPU·h**（上限 {bd['budget_cap_gpu_h']}，{'在预算内' if bd['within_budget'] else '超预算'}）；双卡墙钟 ≈ {bd['wall_estimate_two_gpus_h']:.1f} h。{bd['parallel_plan']}。")
        out.append("")
    # ---- main table --------------------------------------------------------------------------------------------------
    out.append("## 3. 主表（2021 全 1,460 周期，best checkpoint；score 越低越好）\n")
    out.append("| ID | 模型 | seed | 参数 | 最佳轮 | 末轮 | score | T2M (K) | GPU·h | 峰值显存 MiB | 训练 ms/步（计算 / 墙钟） | 验证 s/轮 | 推理 p50 / p95 (ms) | 峰值显存(推理) MiB |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|")
    for r in sorted(rows, key=lambda r: (r["arm"], r["seed"])):
        lat = r["lat"] or {}
        out.append(f"| {r['arm']} | {lib.ARM_LABEL[r['arm']]} | {r['seed']} | {r['params']:,} | {r['best_epoch']} | {r['last_epoch']} | **{r['score']:.6f}** | {r['t2m']:.6f} | {r['gpu_h']:.2f} | {r['peak_MiB']:.0f} | {r['ms_step_compute']:.1f} / {r['ms_step_wall']:.1f} | {r['val_s']:.0f} | {lat.get('latency_p50_ms', float('nan')):.2f} / {lat.get('latency_p95_ms', float('nan')):.2f} | {lat.get('peak_memory_MiB_infer', float('nan')):.0f} |")
    bg = (A["eval"].get("background") or (pf.get("legacy_anchor_direct", {}).get("background") if pf else None)) or {}
    out.append(f"| — | 背景 AIFS-single-1.1 +6 h（参考） | — | 0 | — | — | {bg.get('score', float('nan')):.6f} | {bg.get('t2m_K', bg.get('t2m', float('nan'))):.6f} | — | — | — | — | — | — |")
    for tag, lab in (("legacy_nc30_s42", "历史 Tiny NC30（10 ep→30 ep，无静态，零填充）s42"), ("legacy_nc30_s43", "历史 Tiny NC30 s43")):
        e = A["eval"].get(tag)
        if e:
            wall = {"legacy_nc30_s42": "5.46", "legacy_nc30_s43": "3.77，搭车 DA 同卡"}[tag]
            # phase1a_1_nc_audit F2: best epoch from the legacy run's own ledger / checkpoint (the historical table hard-coded 30 for both seeds)
            legacy_dir = {"legacy_nc30_s42": lib.LEGACY_TINY_NC30_S42, "legacy_nc30_s43": lib.LEGACY_TINY_NC30_S43}[tag]
            best_ep, best_src = None, "unknown"
            try:
                import torch
                ck = torch.load(legacy_dir / "best.pt", map_location="cpu", weights_only=False)
                best_ep = int(ck["best_step"]) // lib.TRAIN_CYCLES if ck.get("best_step") else None; best_src = "best.pt best_step // 4384"
            except Exception:  # noqa: BLE001
                ep_rows = lib.load_jsonl(legacy_dir / "epochs.jsonl")
                if ep_rows:
                    best_ep = int(min(ep_rows, key=lambda r: (r["validation_score"], r["epoch"]))["epoch"]) + 1; best_src = "epochs.jsonl"
            out.append(f"| — | {lab}（参考，不参与排序） | {tag[-3:]} | {e.get('parameters', 1285842):,} | {best_ep if best_ep is not None else '—'} | 30 | {e['score']:.6f} | {e['t2m_K']:.6f} | {wall}（Step 8.5 记录） | 310 | — | — | — | — |")
    out.append("\nGPU·h = 墙钟小时（单卡）；训练 ms/步不含数据等待。推理延迟：单卡 batch 1、常驻输入、预热 20 次后同步计时 200 次，不含 I/O。\n")
    # ---- selection -----------------------------------------------------------------------------------------------------
    sel = A["selection"]
    if sel:
        out.append("## 4. 阶段 1 筛选（s42）\n")
        if sel["status"] == "complete":
            out.append("| 名次 | ID | s42 score | T2M | 参数 | 最佳轮 | batch-1 推理 p50 ms | 入围 |")
            out.append("|---:|---|---:|---:|---:|---:|---:|---|")
            for i, r in enumerate(sel["ranked"]):
                lat_v = r.get("latency_p50_ms")
                lat_s = f"{lat_v:.2f}" if isinstance(lat_v, (int, float)) else "—"
                out.append(f"| {i + 1} | {r['arm']} | {r['score']:.6f} | {r['t2m_K']:.6f} | {r['parameters']:,} | {r['best_epoch']} | {lat_s}{'' if r.get('latency_source', '').startswith('batch-1') else '（原记录为冒烟 batch-8，见勘误）'} | {'✅ s43' if r['arm'] in sel['finalists'] else '—'} |")
            out.append(f"\n规则：{sel['rule']}。{sel.get('latency_note', '历史 selection_stage1.json 的 latency_p50_ms 字段实为冒烟 batch-8 计时（phase1a_1_nc_audit F1 勘误：同分判据应为 batch-1 p50；本次无同分，排名不变）')}。\n")
        else:
            out.append(f"状态：{sel['status']}，缺臂 {sel.get('missing_arms')} —— **缺臂不宣布胜者**。\n")
    # ---- decision ----------------------------------------------------------------------------------------------------------
    dec = A["decision"]
    if dec:
        out.append("## 5. 双种子决策（入围 " + " vs ".join(dec["finalists"]) + "）\n")
        out.append("| ID | s42 score | s43 score | 两种子均值 |")
        out.append("|---|---:|---:|---:|")
        for a in dec["finalists"]:
            s = dec["finalist_scores"][a]
            out.append(f"| {a} | {s['42']:.6f} | {s['43']:.6f} | {dec['bootstrap']['7']['mean_score'][a]:.6f} |")
        b7 = dec["bootstrap"]["7"]
        out.append(f"\nL = {dec['L']}（均分较低），H = {dec['H']}；r = 100 × (score_H − score_L) / score_H = **{dec['r_percent']:.4f} %**；逐种子 r = " + "，".join(f"s{k} {v:+.4f} %" for k, v in b7["r_per_seed"].items()) + f"；两种子方向一致：{dec['same_direction_both_seeds']}。")
        out.append("\n循环块 bootstrap（按日、保留四相位、两模型两种子共享索引、按 SSE 重算、平均种子；5,000 次，种子 20261219）：\n")
        out.append("| 块长 | r 的 95 % 区间 | s42 区间 | s43 区间 | r ≤ 0 的比例 |")
        out.append("|---:|---|---|---|---:|")
        for L in ("3", "7", "14"):
            b = dec["bootstrap"][L]
            out.append(f"| {L} 日 | [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] % | [{b['ci95_per_seed']['42'][0]:+.4f}, {b['ci95_per_seed']['42'][1]:+.4f}] | [{b['ci95_per_seed']['43'][0]:+.4f}, {b['ci95_per_seed']['43'][1]:+.4f}] | {b['fraction_r_le_0']:.4f} |")
        out.append(f"\n成本（单卡 batch 1 推理）：" + "；".join(f"{a} p50 {c['latency_p50_ms']:.2f} ms，峰值 {c['peak_memory_MiB']:.0f} MiB，参数 {c['parameters']:,}" for a, c in dec["costs_by_arm"].items()))
        out.append(f"\n**判定**：状态 `{dec['status']}`，推荐 **{dec.get("recommended")}** —— {dec.get("reason")}。{dec.get("cost_rule", "")}")
        out.append(f"\n{dec['decision']}。需人工复核：{dec['needs_manual_review']}；标记：{dec['review_flags']}")
        if "trend_detail" in dec:
            out.append("\n末轮趋势 / 训练-验证间隙（推荐者）：")
            for s, d in dec["trend_detail"].items():
                out.append(f"- seed {s}：最佳轮 {d['best_epoch']}（末轮？{d['best_at_last_epoch']}），第 27→30 轮 score 相对变化 {d['rel_change_e27_e30']:+.4%}，末轮 sqrt(train loss) − val score = {d['train_val_gap_sqrt_loss_minus_score_e30']:+.5f}")
            out.append("逐组相对另一入围者（两种子均值，归一化组 RMSE）：" + "；".join(f"{g} {d['relative_degradation']:+.3%}" for g, d in dec["group_detail"].items()))
        lg = dec["legacy_reference"]
        verdict = dec.get("all_complete_candidates_behind_legacy", dec.get("all_candidates_below_legacy_reference"))
        verdict_txt = {True: "是（所有完整候选均分均严格大于历史双种子均分）", False: "否（至少一个完整候选优于历史双种子均分）"}.get(verdict, f"未知（{verdict}）")
        if "candidates_vs_legacy" in dec:
            cv = dec["candidates_vs_legacy"]; verdict_txt += f"；范围 {cv['complete_candidates']}，缺种子候选 {cv['incomplete_candidates'] or '无'}，min 候选均分 {cv['min_candidate_mean']:.6f} vs 历史 {cv['legacy_mean']:.6f}"
        elif "all_candidates_below_legacy_reference" in dec:
            verdict_txt += "（历史 decision.json 字段名 all_candidates_below_legacy_reference 实为 max(入围均分) > 历史均分；本数据 max 与 min 判定一致，均为 False；phase1a_1_nc_audit F1 更正为 min 判定）"
        out.append(f"\n历史参考：Tiny NC30 两种子均值 score {lg['mean_score']:.6f}（s42 {lg['per_seed']['legacy_nc30_s42']['score']:.6f} / s43 {lg['per_seed']['legacy_nc30_s43']['score']:.6f}）；所有候选均落后于该参考：{verdict_txt}。{dec['note_on_scope']}")
        out.append("\n候选清单（保留两种子；默认 NC 未覆盖，Phase 1B 未启动）：\n")
        out.append("| ID | seed | score | checkpoint | sha256 |")
        out.append("|---|---:|---:|---|---|")
        for c in dec["candidate_list"]:
            out.append(f"| {c['arm']} | {c['seed']} | {c['score']:.6f} | `{c['checkpoint']}` | `{c['sha256'][:16]}…` |")
        out.append("")
    # ---- appendix: groups / channels / strata ------------------------------------------------------------------------------
    ev = A["eval"]
    arms_done = sorted({n for n in ev if n not in ("background",) and not n.startswith("legacy")})
    stats_json: dict = {}
    if arms_done:
        out.append("## 6. 附表 A ｜ 十组诊断与 82 通道物理 RMSE（best checkpoint，2021 全年）\n")
        groups = list(next(iter(ev.values()))["group_diagnostics"].keys())
        out.append("十组诊断语义（phase1a_1_nc_audit F2 更正）：`group_rmse_normalized` = **组贡献平方根 sqrt(Σ_ch w·MSE)**（冻结权重加权和的开方，是 score² 的组贡献，不是加权均值；十组的平方和 = score²）；"
                   "括号内为 score² 份额 Σw·MSE / score²。组内归一化 RMSE sqrt(Σw·MSE / Σw) 见 `group_metrics_v2`；两者的同组相对变化相同，因此 >1 % 复核标志不变。\n")
        out.append("| 组 | " + " | ".join(arms_done) + " | 背景 |")
        out.append("|---|" + "---:|" * (len(arms_done) + 1))
        for g in groups:
            out.append(f"| {g} | " + " | ".join(f"{ev[n]['group_diagnostics'][g]['group_rmse_normalized']:.5f}（{ev[n]['group_diagnostics'][g]['share_of_score2'] * 100:.1f}%）" for n in arms_done) + f" | {ev.get('background', {}).get('group_diagnostics', {}).get(g, {}).get('group_rmse_normalized', float('nan')):.5f} |")
        out.append("\n关键通道物理 RMSE（归一化 RMSE × AIFS 状态尺度 input_std）：\n")
        out.append("| 通道 | 单位 | " + " | ".join(arms_done) + " | 背景 |")
        out.append("|---|---|" + "---:|" * (len(arms_done) + 1))
        for ch in KEY_CHANNELS:
            u = UNIT.get(ch.split("@")[0], "")
            out.append(f"| {ch} | {u} | " + " | ".join(f"{ev[n]['physical_rmse_by_channel'][ch]:.4f}" for n in arms_done) + f" | {ev.get('background', {}).get('physical_rmse_by_channel', {}).get(ch, float('nan')):.4f} |")
        out.append(f"\n全部 82 通道见 `summary/tables.json`（`channels82`）。背景 score {ev.get('background', {}).get('score', float('nan')):.6f}。\n")
        # per pressure level: frozen-weight-normalised RMSE pooled over the six level variables at that level
        wts = np.asarray(lib.loss_statistics()["loss_weights"]); mse_ch = {}
        for n in list(arms_done) + ["background"]:
            recs = lib.load_jsonl(lib.EVAL / f"per_cycle_{n}.jsonl")
            if recs:
                mse_ch[n] = np.sum([r["sse"] for r in recs], 0) / sum(r["den"] for r in recs)
        out.append("按气压层（该层 6 个变量按冻结权重池化后的归一化 RMSE，再开方）：\n")
        out.append("| hPa | " + " | ".join(arms_done) + " | 背景 |")
        out.append("|---|" + "---:|" * (len(arms_done) + 1))
        stats_json["pressure_levels"] = {}
        for li, p_ in enumerate(lib.PRESSURE):
            ix = [4 + v * 13 + li for v in range(6)]
            row = {n: float(np.sqrt((mse_ch[n][ix] * wts[ix]).sum())) for n in mse_ch}
            stats_json["pressure_levels"][str(p_)] = row
            out.append(f"| {p_} | " + " | ".join(f"{row[n]:.5f}" for n in arms_done) + f" | {row.get('background', float('nan')):.5f} |")
        out.append("")
        # strata
        out.append("## 7. 附表 B ｜ 分层诊断（cos-lat 面积加权；score 同口径 = 冻结权重归一化 RMSE）\n")
        w = np.asarray(lib.loss_statistics()["loss_weights"])
        for stratum_key in ("phase", "strata"):
            names = ["00Z", "06Z", "12Z", "18Z"] if stratum_key == "phase" else ["land", "ocean", "high_terrain", "low_terrain"]
            out.append(f"\n**{'相位' if stratum_key == 'phase' else '陆海 / 地形（land_fraction ≥ 0.5；orography ≥ 1500 m）'}**\n")
            out.append("| 层 | 周期数 | 面积占比 | " + " | ".join(arms_done) + " | 背景 |")
            out.append("|---|---:|---:|" + "---:|" * (len(arms_done) + 1))
            table = {}
            for nm in names:
                per_model = {}
                den_tot = None
                for n in list(arms_done) + ["background"]:
                    recs = lib.load_jsonl(lib.EVAL / f"per_cycle_{n}.jsonl")
                    if not recs:
                        continue
                    if stratum_key == "phase":
                        sel_r = [r for r in recs if r["hour"] == int(nm[:2])]
                        sse = np.sum([r["sse"] for r in sel_r], 0); den = sum(r["den"] for r in sel_r)
                    else:
                        sse = np.sum([r["strata"][nm]["sse"] for r in recs], 0); den = float(np.mean([r["strata"][nm]["den"] for r in recs])) * len(recs)
                    per_model[n] = float(np.sqrt((sse / den * w).sum()))
                    den_tot = den / len(recs)
                table[nm] = per_model
                area = den_tot / float(np.mean([r["den"] for r in recs]))
                n_cyc = len(sel_r) if stratum_key == "phase" else len(recs)
                out.append(f"| {nm} | {n_cyc} | {area:.3f} | " + " | ".join(f"{per_model[n]:.5f}" for n in arms_done) + f" | {per_model.get('background', float('nan')):.5f} |")
            stats_json[stratum_key] = table
        out.append("\n诊断只解释差异，不事后更改排名。\n")
    # ---- curves ---------------------------------------------------------------------------------------------------------------
    curves = {}
    for (arm, seed), r in A["runs"].items():
        if r:
            curves[f"{arm}_s{seed}"] = [{"epoch": h["epoch"] + 1, "score": h["score"], "t2m": h["t2m_rmse_K"]} for h in r["validation_history"]]   # ledger epochs are 0-based → report 1-based (step 0 → epoch 0)
            ep = lib.load_jsonl(lib.run_dir(arm, seed) / "epochs.jsonl")
            for h, e in zip([c for c in curves[f"{arm}_s{seed}"] if c["epoch"] >= 1], ep):
                h["train_loss_mean"] = e.get("train_loss_mean"); h["clip_fraction"] = e.get("clip_fraction"); h["epoch_wall_seconds"] = e.get("epoch_wall_seconds")
    out.append("## 8. 训练曲线（逐轮；完整逐周期充分统计量在 `evaluation/per_cycle_*.jsonl`）\n")
    out.append("| run | " + " | ".join(f"e{e}" for e in (1, 5, 10, 15, 20, 25, 27, 28, 29, 30)) + " | 末 3 轮 Δscore | 末 3 轮相对 |")
    out.append("|---|" + "---:|" * 12)
    for k, c in curves.items():
        by = {h["epoch"]: h for h in c}
        if max(by) < 30:
            continue
        d3 = by[30]["score"] - by[27]["score"]
        out.append(f"| {k} | " + " | ".join(f"{by[e]['score']:.5f}" for e in (1, 5, 10, 15, 20, 25, 27, 28, 29, 30)) + f" | {d3:+.6f} | {d3 / by[27]['score']:+.3%} |")
    out.append("")
    try:
        _curves_png(lib, curves)
        out.append(f"![curves](curves.png)\n")
    except Exception as e:  # noqa: BLE001
        out.append(f"(curve figure not rendered: {e})\n")
    tables = {"generated": lib.now(), "main_rows": rows, "channels82": {n: e["physical_rmse_by_channel"] for n, e in ev.items()}, "groups": {n: e["group_diagnostics"] for n, e in ev.items()},
              "strata": stats_json if arms_done else None, "curves": curves, "decision": dec, "selection": sel, "budget": A["budget"]}
    lib.atomic_json(lib.SUMMARY / "tables.json", tables)
    (lib.SUMMARY / "report.md").write_text("\n".join(out))
    return tables


def _curves_png(lib, curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = {"T": "tab:gray", "S": "tab:blue", "A": "tab:red", "P": "tab:green"}
    for k, c in curves.items():
        arm, seed = k.split("_s")
        style = "-" if seed == "42" else "--"
        ep = [h["epoch"] for h in c if h["epoch"] >= 1]
        axes[0].plot(ep, [h["score"] for h in c if h["epoch"] >= 1], style, color=colors[arm], label=k)
        axes[1].plot(ep, [h["t2m"] for h in c if h["epoch"] >= 1], style, color=colors[arm], label=k)
    axes[0].set_title("2021 82-ch balanced score (lower = better)"); axes[1].set_title("2021 T2M RMSE (K)")
    for ax in axes:
        ax.set_xlabel("epoch (4,384 steps)"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(lib.SUMMARY / "curves.png", dpi=130); plt.close(fig)
