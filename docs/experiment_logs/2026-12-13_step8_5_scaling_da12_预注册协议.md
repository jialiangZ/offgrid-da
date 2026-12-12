# step8_5_scaling_da12 ｜ 预注册协议（Step 8.5 强基线与模型规模实验）

| 项 | 值 |
|---|---|
| 实验 ID | `step8_5_scaling_da12` |
| 预注册日期 | 2026-12-13（正式训练启动前写就并本地提交；git HEAD 见文末） |
| 依据 | `docs/offgrid-da_Step8.5_Scaling_Plan.md`（2026-12-13 独立交接版） |
| 历史锚点 | `single_da_12`（AIFS-1.1 背景，10 epoch，Tiny 128×4，NC/DA × s42/s43）：`outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/` |
| 输出根 | `outputs/step8_5_scaling_da12/`：`audit/`、`smoke/`、`profile/`、`runs/<scale>/<arm>/seed<seed>/`、`logs/`、`evaluation/`、`summary/`、`selection.json`、`preparation.json`、`queue_status.json` |
| 执行机器 | RTX PRO 6000 Blackwell（97,887 MiB）× **1 张**（GPU 2），torch 2.13.0+cu130，`.venv`；systemd 用户服务 `offgrid-step8-5-scaling`（MemoryMax 100G、CPU 64–127、Nice 15） |

## 1. 问题与判读原则

选出一对可信的 NC 与 Existing DA，回答四个问题：延长训练、同时加宽加深、增加无观测模型参数、保留观测元数据各自对结果的影响。**允许 Tiny 获胜，允许 DA 落后；不得按 NC−DA 最大选择论文基线。** 任何结论都不能从分析误差直接推出预报收益。

## 2. 冻结矩阵

| 档位 | dim × depth | heads | NC 参数（实例化） | DA 参数（实例化） | 主线 |
|---|---|---|---:|---:|---|
| Tiny | 128 × 4 | 8 | 1,285,842 | 1,610,194 | NC、DA-Raw × s42/s43 |
| Small | 192 × 6 | 8 | 4,141,330 | 5,158,546 | 同上 |
| Base | 256 × 8 | 8 | 9,651,538 | 11,977,554 | 同上 |

参数由 `step8_5_scaling_lib.parameter_report` 逐模块实例化统计（`audit/parameter_counts.json`），与计划表逐位一致。三档共同改变宽度、深度、注意力次数、每头维度与感受野，**只能归因于整体配置变化**。

- 主线 12 次训练（3 档 × 2 臂 × 2 种子），每次 30 epoch × 4,384 = 131,520 步，合计 1,578,240 步。
- D 阶段（§5）4 次训练，合计上限 16 次 / 2,104,320 步。不含冒烟与评估。
- 运行顺序：Tiny s42 对 → Tiny s43 对 → Small s42 → Small s43 → Base s42 → Base s43 → 选档 → D 阶段 s42 对 → s43 对。**不能按第一种子输赢删掉第二种子。**
- NC（GPU 占用 <0.5 GB、计算 ≈6–20 ms/步）与同 (scale, seed) 的 DA 在**同一张卡**上并行；profile 实测 DA 步时在并发下的变化见 §6。资源不足时优先完成 Tiny 与 Small 双种子配对，**未完成档位不得宣称饱和**。

## 3. 数据与预处理（继承 da_12，不重建）

- 训练 2018–2020 共 4,384 周期；验证与选模 2021 全 1,460 周期；2022 每日 00Z 共 365 周期**仅在锁定后复评**；2023 封存。
- 背景 AIFS-single-1.1 6 h（ckpt sha `6acedcd2…`），N320→0.25°→7×7 盒平均→1.5°；参考 ERA5 1.5°（era5_240）；82 通道顺序 `full_state_data.CHANNELS`；输入归一化 `outputs/single_da_12_aifs_background/normalization.json`（sha `2c434e65…`，train-only 82 通道矩）。
- 观测：METAR T2M/U10/V10/Td/MSLP 原始值 token，每站每变量保留最新合格报告；发生于 (t−60 min, t]，接收 ≤ t+30 min；哈希留出 20%（seed 42）；token 签名 `c5574974…`，缓存 7,304 条（train 4,384 / val 1,460 / 2022 1,460）。
- 数据集签名（本机重算，`preparation.json`）：train `ac2daa82…`、val `acb6650c…`。**与历史 `preparation.json`（`4d3dd74c…` / `82111422…`）不同**：T2M 两族与 AIFS 背景在本机重生成、非逐位一致（README 2026-12-12 已披露；评估数字 4 位小数复现）。因此历史训练臂不可 `--resume`，本轮全部在新签名下从头训练并登记。
- 损失：da_09 冻结 `loss_statistics.json`（sha `bb22d606…`，4,384 周期），`balanced_loss` 与 82 通道验证 score 均沿用，**禁止按规模重拟合**。
- 稀疏周期（如 2020-12-01 18Z 仅 4,508 token）不剔除，与历史一致。

## 4. 模型与训练协议（只改 dim/depth，其余逐字段继承 da_12）

| 项目 | 冻结值 |
|---|---|
| DA | `CrossAttentionAnalysisModel(channels=82, dim, heads=8, depth, injection=layered, radius_km=1000, max_neighbors=80)`，原始值 token，`use_innovation=False` |
| NC | `BackgroundCorrection(template)`：从同种子同档 DA 模板深拷贝 input/blocks/output，共享初始化（卷积 sha 逐位同），不共享训练后参数；**不注册任何观测参数** |
| 初始化 | `torch.manual_seed(seed)` 紧贴构造；s42 卷积 sha `436cc3b2…`、s43 `25913743…`，与 da_12 历史逐位同（smoke 已复现） |
| 优化 | AdamW lr 3e−4、weight decay 0.01、warmup 200 步、余弦至 5%、裁剪 1.0、TF32 关闭、batch 1 |
| 预算 | 30 epoch，131,520 步；每 epoch 全量 2021 验证；`patience_epochs=31`（禁早停）；保留 best / last / epoch10 |
| 样本顺序 | `torch.Generator().manual_seed(seed + epoch)` → `randperm(4384)`（与历史同），**每 epoch 落盘 `sample_order_sha256`**；数据加载随机源与训练随机源分离 |
| 选模 | 每臂每种子按 2021 最低 score 选 best（同值取最早）；另报固定末步（last）结果 |
| 执行参数 | `query_chunk=1024`（历史 256）。**数值容差与实测**：训练好的 da_12 s42 在 20 个固定 2021 周期上，qc 1024 vs 256 的 T2M RMSE 差 −5.4e−11 K、score 差 −1.7e−11，逐周期输出 max|Δ| ≤ 1e−6（归一化，≈2e−5 K）；未训练随机网络因随机输出头放大为 ~1e−4，属浮点重排而非语义差异。Tiny/Small 训练步时 −30%。 |
| 其他 | `loader_workers=4`（I/O 参数）；swanlab 关闭，改为 `training.jsonl`/`validation.jsonl`/`epochs.jsonl` |

## 5. 对照 D（选档后执行，不反向修改主线选择）

1. **选档规则**（查看新训练结果前写定）：每档取两个 DA-Raw best checkpoint 的 2021 验证 score 算术均值，越低越好；与最低值相差 ≤0.1% 时取其中较小档。同步报告无容差排名。规则由 `run_step8_5_scaling.py --stage select` 机械执行，结果写 `selection.json`（含每臂每种子 checkpoint sha、配置、理由）。
2. **NC-Wide**：保持选定档 depth，搜索宽度使 NC 实例化参数最接近 DA-Raw（`audit/nc_wide_search.json`）。规则：|差距| ≤1% 内优先 heads 整除，否则取最近整数。结果：Tiny **144**（+0.14%，整除）、Small **215**（+0.25%；216 为 +1.17% 超限）、Base **286**（+0.34%；288 为 +1.73% 超限）。NC 无注意力模块，整除性无计算意义。参数匹配不代表计算量匹配。
3. **DA-Metadata**：同 DA、同初始化、同有效观测集合从头重训；在 QC/筛选/归一化之后、数值投影之前把有效观测的 `obs_values_normalized` 置 0（`step8_5_scaling_lib.zero_observation_values`），保留位置/高度/时间/变量/来源/质量码/掩码/邻居；禁用新息（无 `innovation` 投影）。训练结束检查：任意改数值输出逐位不变、改元数据输出变化。QC、缺测与质量码仍可能间接携带信息。

## 6. 资源测量与预算（profile，GPU 2，4 loader workers；`profile/README.md`、`profile/profile.csv`）

| 档位 | DA-Raw 单次 30 epoch（墙钟估） | NC 单次 | GPU reserved DA / NC |
|---|---:|---:|---|
| Tiny | 13.2 h（train 11.9 + 30×全量验证 1.3） | 2.0 h | 16.8 / 0.4 GB |
| Small | 28.3 h | 2.2 h | 33.9 / 0.7 GB |
| Base | 47.0 h | 3.1 h | 58.1 / 1.2 GB |

- DA 步时（中位/P95）：Tiny 326/328 ms，Small 708/711 ms，Base 1175/1178 ms；与同卡并行的 NC 一起跑时不变（328 / 711 / 1181）。
- HDD 4 worker 约 19 样本/s，DA 的数据等待被完全隐藏；NC 受 I/O 限制。
- 两次 DA 同卡并发无增益（Tiny 2×1.46 < 3.06 步/s）→ DA 顺序执行，每对只有 NC 搭车。
- 主线 12 次 ≈ 177 h（7.4 天）；D 阶段 +26 / +57 / +94 h（Tiny / Small / Base）。
- **技术门**：seed 42 对完成后，`result.json` 存在且 `checks` 全过（有限、空观测恒等、数值敏感或元数据不变、重载逐位同）才启动该档 seed 43 对；否则跳过该档 s43 并记录失败，继续其他档。
- 资源不足时优先完成 Tiny 与 Small 双种子配对，**未完成档位不得宣称饱和**。

## 7. 统计与判读（锁定后统一执行）

- 2022 每日 00Z 全部 365 周期，所有完成臂 + 历史锚点（da12/nc12 s42/s43）同一轮评估，`eval_step8_5_scaling.py` 写 Step 7 逐周期充分统计量（`sse_n`/`t2m_sse`/`den`/`dist_sse`/`dist_den`/`st_sse`/`st_n`）与 Step 8 留出站逐报告 `h`；**锚点自检**：da12_s42/s43、nc12_s42/s43、background 的 T2M 须与 `step7_nc_gain_da12/summary.json` 相差 <1e−4 K，否则暂停。
- 主规模对比：G(Base)−G(Tiny)，G(s)=RMSE(NC_s)−RMSE(DA_s)（2022 全球 T2M，cos-lat 池化 SSE 后开方，每种子单独算再平均，**禁止平均每日 RMSE**）。正值表示更大配置下系统间差距扩大。另列两臂绝对变化。Base 未完成则主对比标缺，其余属探索。
- 选定档：RMSE(NC-Wide)−RMSE(DA-Raw)、RMSE(DA-Metadata)−RMSE(DA-Raw)。
- 7 日时间块 bootstrap 5,000 次（`default_rng([20261202, L])`），3/14 日敏感性；所有臂与种子共用同一轮日期索引；每次重算各 RMSE、差与差中差；输出每种子点估计与均值 95% 区间。区间只反映日期抽样，两种子不足以估计训练随机性。82 通道与分层结果标探索性。
- 留出站实际 T2M：按报告池化与每站等权两种；距输入站分桶 [0,25,50,100,300,1000,∞) km；82 通道物理 RMSE 用实际 `input_std`；高层 v@50、w@50、w@100 单列。
- 判读：NC 与 DA 同步改善→查融合机制；G 变大且 DA 本身改善→扩容可能有用；G 缩小→看 NC-Wide 与 Metadata 及绝对误差；训练改善而验证退化→查过拟合。

## 8. 容差、失败处理与作废

- NaN / OOM / 签名不符 / 磁盘不足：保存诊断并暂停该臂，继续独立可做工作；队列对该臂自动以 `last.pt` 续跑一次（签名完全相符才续），仍失败则标记并继续。
- 显存不足优先减 `query_chunk`（前向逐位同族，见 §4 容差），必要时激活重计算并验证输出与梯度一致；**不得静默减少 80 邻居、半径或改精度**。
- 若发现主线真实实现错误：修正后记录作废范围，错误运行不纳入排名。
- 续跑等价性（`tests/test_step8_5_scaling.py::test_interrupted_resume_matches_continuous`）：连续 8 步 vs 4 步+中断+续跑，8 步损失逐位相同，参数差 ≤2.4e−7（cuDNN 反向原子加非确定性，历史测试同口径）。
- 历史回归：本机首步 loss 0.987555 / 梯度范数 5.24924 vs 历史 0.987677 / 5.249531（相对差 1.2e−4 / 5.5e−5，来源：重生成的输入非逐位一致 + query_chunk + GPU）。

## 9. 交付与停止位置

`audit/audit.md`、`profile/profile.csv`、运行清单（`summary/run_ledger.json`）、配置与哈希、每轮曲线、best/last/epoch10、`selection.json`、`evaluation/per_cycle_2022_o0.jsonl`、`summary/summary.json` 与绘图；结果报告 `docs/experiment_logs/2026-12-13_step8_5_scaling_da12_结果报告.md`。只暂存本任务文件，本地提交，不推送。**本轮到 Step 8.5 结束；不启动 Step 9 正式预报、循环同化、新数据提取、40M 以上模型或新方法大规模训练。**

---
预注册时 git HEAD：`9964a3511d37510e74323bb296fe7c4195e7242a`（提交本文件前的工作区 HEAD；本文件与脚本在同一提交入库）。
