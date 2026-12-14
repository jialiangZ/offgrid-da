# obs_time_pilot ｜ Phase D-METAR 运行记录：Step 8.5 Tiny 收尾 + M1/L6/H6 正式训练 + 数据补齐 + 并行审计

| 项 | 值 |
|---|---|
| 实验 ID | `obs_time_pilot`（Phase D-METAR）；并行完成 `step8_5_scaling_da12` Tiny 四臂 |
| 日期 | 运行 **2026-12-13 18:20 启动**（本机）；本记录首稿 2026-12-13 20:15（已启动 / 部分结果），训练完成后更新为最终结果 |
| 代码基线 | `2af6476`（含 `edc1c05` pilot）；预注册协议 + 训练代码提交 **`d4774ea`**（正式训练前）；本记录随结果提交 |
| 预注册 | [`2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md`](2026-12-13_obs_time_pilot_M1L6H6_预注册协议.md) |
| 设备 / GPU | GPU 2：Step 8.5 Tiny 队列（`--phase tiny`）；GPU 3：obs_time 队列。GPU 0 由其他用户使用，GPU 1 未用（按"最多 2 张"） |
| 服务 | `offgrid-step8-5-scaling`（`GPU=2 MEMORY_MAX=100G MEMORY_HIGH=infinity scripts/launch_step8_5_scaling.sh start tiny`）；`offgrid-obs-time-gpu3`（`GPU=3 scripts/launch_obs_time.sh start`）。均为 systemd 用户瞬时服务，`Restart=no`，可续跑；summary timer **未启用**（评估显式运行） |
| 数据 | METAR 逐小时分区 2018–2022 + 2017-12-31 边界日：43,848 个（新下载 21,768 个 / 6.41 GiB；本地已有 22,080 个复用），352.6M 报告，0 缺失 0 损坏，138 个源端空分区；`timeObs`/`timeReceived` 原样保留；manifest `outputs/obs_time_pilot/metar_fetch/manifest.json`（逐分区 sha256/行数/时间跨度）；2023 封存。新版本 token 缓存 `outputs/obs_time_pilot/metar_cache/befdbf86…/`（7,304 周期，0 问题，19 GiB） |
| 比较臂 | Step 8.5：NC10/DA10（已有）、NC30/DA30（s42 完成，s43 训练中）；obs_time：M1/L6/H6 × s42/s43（训练中） |
| 指标与单位 | 82 通道物理 RMSE（实际 input_std）、loss 加权 score、近地面风矢量 RMSE（m/s）、留出站实测 T2M（K）；G10/G30/ΔG、G_coverage/G_history/G_total |
| DA 标注 | 背景 AIFS-single-1.1 6 h、ERA5 1.5° 参考；NC 不读观测，DA/M1/L6/H6 读当次 METAR（可见性 t−W < t_obs ≤ t，t_recv ≤ t+30 min）；单周期；评估分析场；AIFS +6 h 写回检查为单次起报 |
| 证据路径 | `outputs/obs_time_pilot/{metar_fetch,metar_cache,runs,logs,evaluation,summary,radiosonde,aifs_writeback,baseline_audit}/`；`outputs/step8_5_scaling_da12/runs/tiny/` |
| 状态 | 见 §2（训练进行中） |

---

## 1. Step 8.5 Tiny 收尾（GPU 2）

- 核实 `start all` / `main` 会在 Tiny 后继续 Small、Base 与 D 阶段 → 新增 `--phase tiny`（只跑 Tiny 两个 seed 对，不选档、不启动 D），`all/main/d` 语义不变；`tests/test_step8_5_scaling.py` 17 项通过。
- DA s42 从 `last.pt`（step 118,000，签名校验通过，优化器/调度器/RNG 状态恢复，lr 2.24e−5）续跑；NC s42 已完成跳过。
- **DA30 s42 完成**（19:48）：131,520 步，最佳步 = 末步，2021 全 1,460 周期 score **0.808720**、T2M **0.373418 K**（DA10 0.813950 / 0.375869；NC30 0.811382 / 0.374729），检查全部通过（空观测恒等、数值敏感性 1.62、重载一致）；续跑段墙钟 1.46 h。
- 技术门通过 → s43 对（NC ∥ DA 同卡）19:49 启动 → **12-14 09:39 Tiny 四臂全部完成**：NC30 s43 score 0.811670 / T2M 0.374862（最佳步 127,136，3.77 h）；DA30 s43 0.808537 / 0.373368（最佳步 127,136，13.8 h）；检查全过；末 3 轮 score 变化 −0.02～−0.06%（近平台）。
- **两种子 G10 / G30 / ΔG（2021 全年、按相位、2022 00Z、留出站）**：写在 Step 8.5 结果报告 §7.3–7.4（2026-12-14 补记），数据表 `outputs/obs_time_pilot/summary/tables/`（`contrasts82_*.csv`、`step85_G10_G30_dG_2021_by_phase.csv`、`heldout_bootstrap_*.csv`）。要点：T2M G10 0.00176 → G30 0.00140 K（−20%，两种子同向，区间不含零）；U10/V10 −15～−18%；风矢量 −16%；高空 u/v@850、500 略增（<0.001 m/s）；留出站 ΔG 2021 +25%、2022 −19%。

## 2. obs_time M1 / L6 / H6（GPU 3）

- 数据补齐：`python -m offgrid_da.obs_time.metar_fetch 6`（78 min，1.3 MiB/s）→ `cache_builder 24 2018..2022`（186 s 增量；全量 7,304 周期 19 GiB）。别名排除清单（7 组 context 名）在 2018–2022 每月两周期抽样 119/120 周期一致后冻结：`metar_cache/alias_exclusion.json`。
- 正式训练前验收：`tests/test_obs_time_training.py` 7 项（含 slow 续跑等价：8 步连续 vs 4+续跑 4 步损失逐位相同）+ 全套 185 过；三臂冒烟检查全过；资源测量 GPU 3：m1 329 / l6 332 / h6 333 ms（前+反向），15.3 GB，参数 1,697,618（卷积 sha `436cc3b2…` = Step 8.5 s42 DA 模板）。
- 队列 19:58 启动：m1 s42 → l6 s42 → h6 s42 → m1 s43 → l6 s43 → h6 s43（每臂 ≈13.5–14 h）；step-0 验证 = 背景（0.886759 / T2M 0.429808，与 Step 8.5 相同）。
- 事故：首次启动两臂因空周期（WB2 源端空分区，如 2018-02-20T17Z–21T00Z）在 `__getitem__` 抛错 → 队列标记 FAILED 并重试一次同样失败 → 停队列、改为与生产缓存一致的空样本（恒等）、补测试后重新 `prepare` 并重启；无 checkpoint 受影响（两次均在首 epoch 内失败）。
- 另一处修正：`ExpData.arm` 由类属性改为实例属性（spawn worker 不继承类属性，否则 worker 中回落为 h6 可见性）；该问题在冒烟的"m1 对被屏蔽槽零依赖"检查中暴露，未进入正式训练。

## 3. 并行任务（已完成）

- **历史探空 6/12/24 h 可用性**（`radiosonde/radiosonde_windows_audit.{json,md}`；补下 2021-01/04/07/10-14 的 16 个 adpupa 文件 13.7 MiB，解码 48 文件）：6 h 严格组 00/06/12/18Z 中位 19/14/16/10 条廓线（7.5/6.0/7.3/4.6% 面积）；12 h：44/578/46/538（13.9/57.2/13.4/56.0%）；24 h：606/1132/642/1132（58.7/64.2/58.7/63.5%）。无逐层时间，严格组中放球 ≥90 min 早于 t 的仅 6–10 条（6 h）→ 各层是否在 t 前完成观测不可证明；整条按放球时刻 + TEMP 部分最晚到报 ≤ t+30 处理。
- **AIFS 原生写回检查**（`aifs_writeback/writeback_results.json`，3 固定样本 2021-01-15 00Z / 07-15 00Z / 10-15 12Z，`experiments/aifs-background/writeback_check.py`）：原生输入 90 变量 × 2 帧 N320 + 4 常量；82 通道映射 `10u,10v,2t,msl` + `z,u,v,t,q,w`×13 层；两次相同输入的 bf16 噪声底 max|ΔF| ≈0.05–0.08 K，零增量差异同量级；F0 盒平均与归档背景往返 RMSE 0.0025 K；写回 2t（DA10 增量）使 +6 h T2M RMSE 0.4524→0.4383 / 0.4181→0.4070 / 0.4310→0.4224（−3.1/−2.7/−2.0%）；写回 t500 使 T500 0.1665→0.1663 / 0.1712→0.1707 / 0.1666→0.1648；**全 82 通道写回使 MSLP@+6h 恶化 +12–15%、T500 恶化 +2–5%**（T2M 仍改善）；5× 放大恶化。其他原生变量与时间强迫逐位不变。
- **Step 8 留出站别名敏感性**（`baseline_audit/step8_heldout_alias_sensitivity.json`）：剔除 14 个别名站（2,489 条报告 / 0.77%）后 G 均值 0.009527 → 0.009428 K（−1.0%），结论不变。

## 4. 待完成（训练结束后）

- DA30 s43、NC30 s43（GPU 2，≈14 h）；M1/L6/H6 六次（GPU 3，第二队列待 GPU 2 空出后加入）。
- 评估：2021 全 1,460 周期 × 13 组逐周期（进行中：已完成臂）；2022 00Z；留出站；H6 推理诊断；汇总表/图；baseline_audit.csv 补齐 DA30/NC30 s43。

## 5. 真实命令

```bash
cd /home/user/ssd/jialiang/Projects/offgrid-da
# Step 8.5 Tiny（仅 Tiny；all/main 会继续 Small/Base/D，勿用）
GPU=2 MEMORY_MAX=100G MEMORY_HIGH=infinity scripts/launch_step8_5_scaling.sh start tiny
journalctl --user -u offgrid-step8-5-scaling -f          # 队列日志
# METAR 补齐 + 缓存（新版本，不覆盖生产缓存）
.venv/bin/python -m offgrid_da.obs_time.metar_fetch 6
taskset -c 0-47 .venv/bin/python -m offgrid_da.obs_time.cache_builder 24 2018,2019,2020,2021,2022
# obs_time 正式训练（预注册协议 d4774ea）
.venv/bin/python scripts/run_obs_time.py --stage prepare
CUDA_VISIBLE_DEVICES=3 .venv/bin/python -m pytest tests/test_obs_time_training.py -q      # 含 slow 续跑等价
GPU=3 scripts/launch_obs_time.sh start                   # 第二张卡：GPU=2 scripts/launch_obs_time.sh start
GPU=3 scripts/launch_obs_time.sh status
# 评估与汇总
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/eval_obs_time.py --gpu 3 --year 2021 --stride 1 --diagnostics
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/eval_obs_time.py --gpu 3 --year 2022 --diagnostics
.venv/bin/python scripts/summarize_obs_time.py
.venv/bin/python scripts/obs_time_pilot.py eval-nc30-2021o0 --gpu 3 --no-anchor   # （如需）补 2021-00Z NC30 s43
.venv/bin/python scripts/obs_time_pilot.py audit-baseline
# 并行任务
.venv/bin/python experiments/aifs-background/writeback_check.py --stage increments --gpu 3
experiments/aifs-background/v1.1/.venv/bin/python experiments/aifs-background/writeback_check.py --stage aifs --gpu 3
```
