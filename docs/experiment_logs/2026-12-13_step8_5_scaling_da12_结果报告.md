# step8_5_scaling_da12 ｜ Step 8.5 强基线与模型规模实验 ｜ 结果报告

| 项 | 值 |
|---|---|
| 实验 ID | `step8_5_scaling_da12` |
| 报告日期 | **2026-12-13**（首次落稿 04:30，09:45 更新 §7：Tiny NC s42 完成；训练于 2026-12-13 03:47 启动） |
| 运行日期 / 区间 | 2026-12-13 03:47 → **16:06 按用户指令暂停**（Tiny DA s42 停在 step 118,000/131,520 = epoch 26/30，`last.pt` 完整可续跑；恢复后主线预计再需 ≈12 天，D 阶段 +1–4 天） |
| 预注册 | [`2026-12-13_step8_5_scaling_da12_预注册协议.md`](2026-12-13_step8_5_scaling_da12_预注册协议.md)，正式训练前提交 git `909298c`；后续 `d43ec35`（GPU 指派修正）、`8e9215b`（服务内存上限）、`ab221dc`（汇总脚本回归测试） |
| 配置与模型版本 | 三档 Tiny/Small/Base = `dim×depth` 128×4 / 192×6 / 256×8，heads 8，radius 1000 km，max_neighbors 80，layered，`use_innovation=False`；DA 参数 1,610,194 / 5,158,546 / 11,977,554，NC 1,285,842 / 4,141,330 / 9,651,538（实例化逐模块统计，`audit/parameter_counts.json`）；每个 run 的 `config.json`、`best.pt`/`last.pt`/`epoch10.pt` sha 见 `summary/run_ledger.json`；配对初始化卷积 sha s42 `436cc3b2…`、s43 `25913743…`（与 da_12 历史逐位同） |
| 数据与时段 | 训练 2018–2020 全 4,384 周期；验证/选模 2021 全 1,460 周期；2022 每日 00Z 365 周期仅锁定后复评；2023 封存。数据集签名（本机）train `ac2daa82…` / val `acb6650c…`；loss_statistics sha `bb22d606…`；normalization sha `2c434e65…`；AIFS 背景 manifest sha `a9ba025a…`（本机重生成，与历史 `ac9738c3…` 不同） |
| 比较臂 | 主线：NC vs DA-Raw × {Tiny, Small, Base} × {s42, s43}（12 次，30 epoch）；历史锚点 da_12（Tiny，10 epoch）；D 阶段：NC-Wide（宽度 144/215/286 按选档）与 DA-Metadata（选定档，2 种子） |
| 指标与单位 | 2021 验证 score（da_09 冻结权重的 82 通道 RMSE，无量纲）；全球 T2M RMSE（K，cos-lat 池化 SSE 后开方）；2022 锁定评估同口径 + 留出站实际 T2M（K，按报告/每站等权）；7 日块 bootstrap 5,000 次 |
| DA 实验标注 | 背景 AIFS-single-1.1 6 h（N320→0.25°→盒平均→1.5°）；NC 不读当次观测，DA-Raw/DA-Metadata 读 (t−60 min, t] 内 METAR；**单周期**；评估对象是**分析场**，无预报 |
| 证据路径 | `outputs/step8_5_scaling_da12/`：`audit/audit.md`、`profile/profile.csv` + `README.md`、`runs/<scale>/<arm>/seed<seed>/`、`logs/`、`queue_status.json`、`preparation.json`；评估 `evaluation/`、汇总 `summary/` |
| 结论 | 见 §8（含"待定"项） |
| 未验证项 | 见 §9 |

---

## 1. 一句话（截至本稿）

历史审计证实 da_12 四臂在 10 epoch 预算下**均未收敛**（最佳步全在末步 43,840，末 3 轮 score/T2M 仍在下降），因此"NC 占总降幅 96.7%、观测边际 0.0018 K"可能受训练不足影响——但这只是**值得测试延长预算**，不是"延长一定更好"的证据。本轮按预注册实现了 30 epoch × 三档 × 双种子的公平对照，全部技术验证（17 项测试、历史首步回归、续跑等价、资源测量）通过后，于 2026-12-13 03:47 在**单卡 GPU 2** 上以可续跑的 systemd 队列启动。Tiny s42 对正在运行；**三档谁最好、G 如何随规模变化、参数/元数据对照的结论均待训练完成**，本稿不预设大模型更好。

## 2. 历史审计 A（不重训；全文 `audit/audit.md`）

**A.1/A.2 四臂逐 epoch 与最佳步**（2021 全 1,460 周期）：

| seed | arm | 最佳步 | 末 3 轮 score 变化 | 末 3 轮 T2M 变化 | 末步 score | 末步 T2M (K) | 墙钟 h | 计算 h |
|---|---|---|---|---|---|---|---|---|
| 42 | DA | 43,840（末步） | −0.002590 | −0.000983 | 0.813950 | 0.375869 | 9.5 | 8.3 |
| 42 | NC | 43,840（末步） | −0.003219 | −0.000824 | 0.817031 | 0.377711 | 3.3 | 0.17 |
| 43 | DA | 43,840（末步） | −0.002067 | −0.000952 | 0.814027 | 0.376055 | 9.6 | 8.5 |
| 43 | NC | 43,840（末步） | −0.002547 | −0.001139 | 0.817253 | 0.377732 | 3.2 | 0.25 |

- 训练损失（balanced loss，无量纲）从 epoch 1 的 ≈0.73 降到 epoch 10 的 ≈0.65，与验证 score（sqrt 口径，0.84→0.81）同向、量纲一致；裁剪率（记录步梯度范数 >1.0 的比例）DA 0.99→0.75、NC 0.99→0.80，裁剪长期生效。
- 配对初始化**由日志证实**（DA 与 NC 的 `convolution_sha256` 按 seed 逐一相同）；样本顺序**只能由代码重建**（`randperm(seed+epoch)`，历史未落盘序列哈希）——本轮改为每 epoch 落盘 `sample_order_sha256`。
- DA 与 NC 的 `config.json` 仅 `name` 不同。

**A.3 历史数字复核**：2021 全时次两种子均值 NC 0.377722 / DA 0.375962 K（复现）；2022 每日 00Z 由 365 条逐周期记录复算 Δ=RMSE(NC)−RMSE(DA) = s42 0.002539 / s43 0.002135 / 均 **0.002337 K**（与记录一致；2021 为 0.002419）；留出站 G 均 **0.00953 K**（复用 step8 充分统计量）。两个年份不相减。

**A.4 观测密度**（固定样本：train 48 / val 24 / 2022 00Z 60 周期，截断前统计）：每周期有效 token 中位 ≈16,400（稀疏周期 2020-12-01 18Z 仅 4,508 / 1,143 站，METAR 源端缺口，未剔除）；上下文站 ≈3,800、留出站 ≈900；**约 16% 的格点在 1,000 km 内有 >80 个 token**（截断前），top-80 后这些格点实际只覆盖约 **19 个独立站（最少 16）**——80 是 token 上限而非站数上限，每站最多 5 条；约 40% 格点邻域为空。变量覆盖：T2M ≈3,750、Td ≈3,730、U/V10 ≈3,300–3,600、MSLP ≈1,480 token/周期。

**A.5 数据与签名**：背景 manifest complete 5,844、normalization 与 loss_statistics sha 与历史相同；METAR token 7,304；**数据集签名与历史 `preparation.json` 不同**（T2M 两族与 AIFS 背景在本机重生成、非逐位一致，README 2026-12-12 已披露），因此本轮全部从头训练并在新签名下登记；历史 best.pt 不可续跑但可评估（锚点自检）。

## 3. 实现与协议偏离（全部登记在预注册 §4）

| 项 | 历史 da_12 | 本轮 | 性质 |
|---|---|---|---|
| epochs / patience | 10 / 4 | **30 / 31（禁早停）** | 实验变量 |
| dim×depth | 128×4 | 128×4 / 192×6 / 256×8 | 实验变量 |
| query_chunk | 256 | **1024** | 执行参数；训练好的 da_12 在 20 个固定 2021 周期上 T2M 差 −5.4e−11 K、逐周期输出 max\|Δ\| ≤1e−6（归一化） |
| loader_workers | 2 | 4 | I/O 参数 |
| 检查点 | best/last/每 1000 步 | + **epoch10.pt**；每 epoch `epochs.jsonl` 含 train-loss 均值、裁剪率、墙钟、样本序列哈希 | 记录 |
| swanlab | offline | 关闭（JSONL 字段兼容） | 记录 |
| 其余 | lr 3e−4、wd 0.01、warmup 200、余弦至 5%、裁剪 1.0、TF32 关、batch 1、balanced loss、验证 metric、样本顺序、配对初始化 | **逐字段相同** | — |

新增脚本：`scripts/step8_5_scaling_lib.py`、`run_step8_5_scaling.py`（audit/prepare/smoke/profile/train/queue/select/status）、`train_step8_5_scaling.py`、`profile_step8_5_scaling.py`、`eval_step8_5_scaling.py`、`summarize_step8_5_scaling.py`、`launch_step8_5_scaling.sh`；测试 `tests/test_step8_5_scaling.py`。历史脚本与冻结协议未改动。

## 4. 技术验证（正式训练前）

- 套件 `pytest -m "not slow and not requires_gcs"`：**161 过 0 败**（含 17 项新增：参数表逐位复现、零初始化=背景、空观测精确恒等、多样本部分空/非有限值/越界纬度掩码、NC 不注册观测参数、配对初始化、首步零输出头阻断上游梯度且第二步观测分支有梯度、DA-Metadata 数值不变性与元数据敏感性、留出站互斥、query_chunk 容差、NC-Wide 搜索 144/215/286、学习率关键步、样本顺序确定性、汇总脚本逐位复现 step7/step8 的 Δ 与 bootstrap 区间）。
- **续跑等价**（GPU，真实数据）：连续 8 步 vs 4 步+中断+续跑，8 步损失逐位相同，参数差 ≤2.4e−7（cuDNN 反向原子加，与历史 `test_single_cycle_resume` 同口径）。
- **历史首步回归**：本机 Tiny DA s42 首步 loss 0.987555 / 梯度范数 5.24924 vs 历史 0.987677 / 5.249531（相对差 1.2e−4 / 5.5e−5；来源为重生成输入非逐位一致 + query_chunk + GPU）。
- 冒烟（隔离目录 `smoke/tiny_da_s42`，60 步 + 12 周期验证）：loss 下降、无 NaN、`empty_exact_identity`/`observation_sensitivity`/`checkpoint_reload_exact` 全过。
- 正式运行 step-0 验证：score 0.886759 / T2M 0.4298079（历史 0.886756 / 0.429807，差 3e−6，重生成输入）。

## 5. 资源测量（`profile/README.md`、`profile.csv`）

| 档位 | DA 步时 中位/P95 (ms) | DA 单次 30 epoch 估 | NC 单次 | GPU reserved DA / NC | 正式实测 DA 速率 |
|---|---|---|---|---|---|
| Tiny | 326 / 328 | 13.2 h | 2.0 h（冷缓存实测 ≈5–6 h） | 16.8 / 0.4 GB | **2.83 步/s**（≈14.2 h） |
| Small | 708 / 711 | 28.3 h | 2.2 h | 33.9 / 0.7 GB | — |
| Base | 1175 / 1178 | 47.0 h | 3.1 h | 58.1 / 1.2 GB | — |

- NC 与同 (scale, seed) 的 DA 同卡并行时 DA 步时不变（328/711/1181 ms）；两次 DA 同卡并发无增益（Tiny 2×1.46 < 3.06 步/s）→ DA 顺序、NC 搭车。
- HDD：两臂合计约 9 样本/s ≈ 105–170 MB/s（AIFS npz 8.2 MB + ERA5 切片 9.5 MB + 采样 0.9 MB/样本）；DA 等待被隐藏。
- 服务内存：anon ≈12.4 GiB；页缓存 ≈40 GiB（可回收）。首次启动 MemoryHigh=56G 导致 2,751 次节流（NC 掉到 2.3 步/s），改为 MemoryHigh=infinity / MemoryMax=100G 后恢复。
- **事故记录**：首次启动（03:36）队列把服务级 `CUDA_VISIBLE_DEVICES=2` 覆盖成队列内相对索引 0，训练落到 **GPU 0**（另一用户随后在该卡启动 94 GB 的 VLLM）；5 分钟内发现并停止，清除部分产物，03:47 以物理索引重启到 GPU 2（日志 `DEVICE … CUDA_VISIBLE_DEVICES=2`）。无历史文件受影响。

## 6. 运行状态与恢复（截至 2026-12-13 16:06：**已暂停**）

- **当前状态**：用户 16:05 指令暂停。训练队列服务 `offgrid-step8-5-scaling` 与评估定时器 `offgrid-step8-5-summary.timer` 均已 `stop`，GPU 2 已释放（15 MiB）。完成：Tiny NC s42（30/30）；中断可续：Tiny DA s42（last.pt @ step 118,000，epoch 26/30，best 0.809468 @ 113,984，`epoch10.pt` 已存）；未开始：Tiny s43 对、Small ×4、Base ×4、D 阶段 ×4。
- **恢复**：`scripts/launch_step8_5_scaling.sh start all`（DA s42 从 `last.pt` 续跑，签名校验通过才续）；再 `systemctl --user start offgrid-step8-5-summary.timer` 恢复 12 h 自动评估。
- 服务：`systemctl --user status offgrid-step8-5-scaling`（MainPID 见 `queue_status.json`；`Linger=yes`，登出不中断）。驱动日志：`journalctl --user -u offgrid-step8-5-scaling -f`；各臂日志 `outputs/step8_5_scaling_da12/logs/<scale>_<arm>_s<seed>.log`。
- 顺序：Tiny s42 对（NC ∥ DA 同卡）→ 技术门 → Tiny s43 对 → Small s42 → s43 → Base s42 → s43 → `--stage select` → D 阶段（NC-Wide ∥ DA-Metadata，s42 对 → s43 对）。
- 暂停前进度（16:05）：**Tiny NC s42 完成**（5.46 h，2021 score 0.811382 / T2M 0.374729）；Tiny DA s42 epoch 26/30（验证 0.809468 / 0.373635，≈27 min/epoch，原预计 18:10 完成）。若恢复：DA s42 剩 ≈6.2 h → 技术门 → Tiny s43 对（≈ 14 h）→ Small 两对（各 ≈ 28 h）→ Base 两对（各 ≈ 47 h）→ 选档 → D 阶段。
- **恢复命令**：`scripts/launch_step8_5_scaling.sh start all`（已完成臂跳过，中断臂从各自 `last.pt` 续跑，签名完全相符才续；失败臂自动重试一次后标记并继续）；`scripts/launch_step8_5_scaling.sh status`。
- 机器重启后服务不自启（`Restart=no`，避免抢占 GPU），需手动执行上面的恢复命令。
- 锁定后评估：`python scripts/eval_step8_5_scaling.py --gpu 2 --d-stage`（按组增量、按 sample_id 续跑；锚点自检 <1e−4 K 否则暂停），`python scripts/summarize_step8_5_scaling.py`。两者在历史逐周期文件上已验证逐位复现 step7/step8 数字。**自动刷新**：systemd 定时器 `offgrid-step8-5-summary.timer`（每日 06:30 / 18:30）运行 `scripts/update_step8_5_summary.sh`，把已完成臂增量加入 2022 评估并重写 `summary/`；它不参与选档（选档只用 2021）。

## 7. 结果（部分：12 次主线中 1 次完成）

### 7.1 2021 验证（选模口径，全 1,460 周期）

| 臂 | 预算 | epoch | score | T2M (K) | 备注 |
|---|---|---|---|---|---|
| NC Tiny s42（历史 da_12） | 10 ep | 10/10 | 0.817031 | 0.377711 | 最佳=末步 |
| DA Tiny s42（历史 da_12） | 10 ep | 10/10 | 0.813950 | 0.375869 | 最佳=末步 |
| **NC Tiny s42（本轮）** | 30 ep | 10/30 | 0.824518 | 0.380818 | 30 ep 余弦此处 lr≈1.5e−4，落后于 10 ep 曲线属日程差异 |
| **NC Tiny s42（本轮）** | 30 ep | **30/30** | **0.811382** | **0.374729** | 最佳=末步；末 2 轮仍 −0.00026 K |


### 7.1b NC 延长训练的逐变量 / 逐通道提升（Tiny s42，30 ep vs 历史 10 ep）

82 通道 error-balanced score（选模指标，da_09 冻结权重）：**2021 全年 0.817031 → 0.811382（−0.69%）**；2022 每日 00Z 0.931859 → 0.927698（−0.45%）。

| 变量组（权重份额） | 组内归一化 MSE 改善（2021） | 占总分改善 | 13 层均值逐通道 RMSE 改善 2021 / 2022 |
|---|---:|---:|---|
| 10m u（0.5%） | −1.93% | 12.2% | −0.97% / −0.47% |
| 10m v（0.4%） | −2.05% | 12.8% | −1.03% / −0.51% |
| T2M（8.8%） | −1.57% | 13.0% | −0.79% / −0.93% |
| MSLP（6.9%） | −2.27% | 13.8% | −1.14% / −0.92% |
| 位势 13 层（75.5%） | −1.90% | 11.2% | −0.80% / −0.54% |
| u 风 13 层（0.7%） | −0.73% | 4.9% | −0.34% / −0.16% |
| v 风 13 层（0.3%） | −0.52% | 4.3% | −0.30% / −0.15% |
| 温度 13 层（6.2%） | −0.52% | 5.6% | −0.40% / −0.22% |
| 比湿 13 层（0.7%） | −0.92% | 8.5% | −0.52% / −0.33% |
| 垂直速度 13 层（0.0%） | −0.90% | 13.5% | −0.73% / −0.46% |

- 82 个通道 **2021 全部改善（82/82）**，2022 改善 81/82（唯一例外 v@50hPa +0.02%）。最大改善 w@1000 −2.48%（2021），最小 v@50 −0.03%。
- 垂直结构：越靠低层改善越大（1000 hPa 各变量 −1～−2.5%；50 hPa ≈0～−0.6%）——与 NC 学的是"背景→分析"的低层订正映射一致。
- 口径：2021 为验证年全 1,460 周期（result.json 逐通道 RMSE 按 da_09 physical_std 换算回实际 input_std）；2022 为锁定年每日 00Z（逐周期 sse_n × 实际 input_std）。单种子、仅 NC 臂；10 ep 历史臂的余弦在 10 轮已降到 5%，30 ep 臂同期仍高，因此差异包含日程形状变化，不能只归因于步数。
- 82 通道逐行表与图：`outputs/step8_5_scaling_da12/summary/nc30_vs_nc10_channels.{md,png}`。

30 epoch 的 NC 比历史 10 epoch NC 好 **−0.0030 K（2021，T2M 单通道）**，并已低于历史 10 epoch **DA**（0.375869）。但最佳步仍在末步、末 2 轮仍在改善：对 NC 而言 30 epoch 也未饱和。墙钟 5.46 h（计算 0.58 h，其余为数据等待与验证），GPU 0.3 GB。

### 7.2 2022 每日 00Z 锁定评估（365 周期，全部完成臂 + 历史锚点同一轮；`evaluation/per_cycle_2022_o0.jsonl`）

**锚点自检通过**：background / da12 s42,s43 / nc12 s42,s43 的 T2M 与 `step7_nc_gain_da12/summary.json` 相差 ≤1.6e−6 K（门 1e−4）。

| 组 | 全球 T2M (K, ERA5 参考) | 82 通道 score | 留出站 T2M 按报告 (K, METAR 参考) | 每站等权 (K) |
|---|---:|---:|---:|---:|
| 背景 AIFS-1.1 | 0.408177 | 0.983898 | 2.384816 | 2.389173 |
| NC 10 ep s42 / s43（历史） | 0.351505 / 0.351334 | 0.931859 / 0.932447 | 2.342018 / 2.338459 | 2.352404 / 2.349156 |
| DA 10 ep s42 / s43（历史） | 0.348967 / 0.349198 | 0.929309 / 0.929886 | 2.332282 / 2.329139 | 2.343801 / 2.341356 |
| **NC 30 ep Tiny s42（本轮）** | **0.348238** | **0.927698** | 2.340802 | 2.350739 |

- 历史锚点 Δ = RMSE(NC)−RMSE(DA)（2022）：s42 0.002538 / s43 0.002136 / 均 **0.002337 K**，7 日块 95% [0.002040, 0.002682]（记录 0.002337 [0.002040, 0.002683]）；留出站 G 均 **0.009528 K** [0.007748, 0.011422]（记录 0.009527 [0.007745, 0.011424]）。本机重生成背景的逐周期差异在聚合后 <2e−6 K。
- **首个观察（单种子、仅 NC 臂，不构成结论）**：延长训练让 NC 在 ERA5 网格上超过历史 DA（0.348238 vs 0.348967/0.349198），但在**留出站实测**上仍落后于历史 DA（2.3408 vs 2.3323/2.3291），只略好于历史 NC。即：网格口径的 NC−DA 差距被训练预算压缩，站点口径的 DA 优势仍在——与 Step 8 "92% 收益来自 <100 km" 的局地信息解释一致。DA 30 epoch、第二种子与更大档位完成前，不能判断 G 的走向。

## 8. 对计划 §8 问题的回答（本稿）

1. **原训练是否可能不足？** 可能。四臂最佳步均在末步且末 3 轮仍在改善，验证曲线在 10 epoch 内未走平；但延长同时改变余弦日程形状，是否真的不足要看 30 epoch 曲线第 10 轮 vs 末轮/最佳轮（预注册已要求）。
2. **三档谁最好？** 待定（仅 Tiny NC s42 完成）。
3. **扩大后 G 如何变化？** 待定（主对比 G(Base)−G(Tiny)，7 日块 bootstrap）。部分线索见 §7.2：NC 延长训练压缩了网格差距但未改变留出站上 DA 的优势。
4. **参数控制（NC-Wide）与真实数值控制（DA-Metadata）是否仍支持 DA？** 待定（D 阶段，选档后）。
5. **建议哪对 checkpoint 进入 Step 9？** 待定；进入 Step 9 前先做原生 AIFS 零增量与非零写回验证（计划 §8）。
6. **尚未解决什么？** 见 §9。

## 9. 未验证项与风险

- 全部主线/D 阶段结果（§7–8 待定）。
- 单卡墙钟约 2 周：若 GPU 2 被他人占用（Base DA 需 58 GB）会 OOM → 该臂暂停、重试一次、标记后继续；资源不足优先 Tiny/Small 双种子，**未完成档位不得宣称饱和**。
- 本机重生成的 AIFS 2022 背景与历史非逐位一致（逐周期 SSE 差 ≈0.05%，站点 h 差 ≤0.02 K）；锚点自检以 365 周期聚合 T2M <1e−4 K 为门。
- 两种子不足以估计训练随机性；bootstrap 区间只反映日期抽样。
- 稀疏训练周期未剔除（与历史一致）；80 token 上限在高密度区只覆盖约 19 站，属冻结结构，本轮不改。

## 10. 真实命令

```bash
cd /home/user/ssd/jialiang/Projects/offgrid-da
.venv/bin/python scripts/run_step8_5_scaling.py --stage audit            # outputs/step8_5_scaling_da12/audit/
.venv/bin/python scripts/run_step8_5_scaling.py --stage prepare           # preparation.json + 12 configs
.venv/bin/python scripts/run_step8_5_scaling.py --stage smoke --scale tiny --arm da --seed 42 --gpu 2 --steps 60 --val-cycles 12
.venv/bin/python scripts/run_step8_5_scaling.py --stage profile --gpu 2 --loader-workers 4
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest -m "not slow and not requires_gcs"      # 161 passed
CUDA_VISIBLE_DEVICES=2 .venv/bin/python -m pytest tests/test_step8_5_scaling.py -m slow     # resume equivalence
scripts/launch_step8_5_scaling.sh start all                              # systemd user service on GPU 2
scripts/launch_step8_5_scaling.sh status | log 50
.venv/bin/python scripts/run_step8_5_scaling.py --stage select            # after the 12 main runs (queue does it)
.venv/bin/python scripts/eval_step8_5_scaling.py --gpu 2 --d-stage        # locked 2022 evaluation (incremental)
.venv/bin/python scripts/summarize_step8_5_scaling.py                     # summary/, training curves
```
