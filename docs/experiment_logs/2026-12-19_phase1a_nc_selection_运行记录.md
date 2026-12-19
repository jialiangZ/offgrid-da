# phase1a_nc_selection ｜ Phase 1A 四种静态背景订正网络选择 ｜ 运行记录

| 项 | 值 |
|---|---|
| 实验 ID | `phase1a_nc_selection`（Phase 1A） |
| 记录日期 | **2026-12-19**（服务器端执行记录；结果另见[结果报告](2026-12-19_phase1a_nc_selection_结果报告.md)，预注册见[预注册记录](2026-12-19_phase1a_nc_selection_预注册记录.md)） |
| 运行区间 | 预检 2026-12-19 16:22 → 16:30；缓存 16:32 → 16:41（校验 16:44）；冒烟 16:36 → 16:55；profile 16:46 → 16:49；**正式队列启动见 §5** |
| 依据 / 版本 | 计划 `docs/PHASE1A_NC_SELECTION_PLAN.md` @ main `2a3af4b`（`git pull --ff-only`，工作区干净）；实现与预注册提交见 §5 的 SHA；机器 128 核 / 219 GiB / 4×RTX PRO 6000 96 GB；只用 **GPU 2、3** |
| 配置与模型版本 | 四臂冻结配置见 `phase1a_nc_tables/configs.json`（= `outputs/phase1a_nc_selection/20261219/runs/<ID>/seed<seed>/config.json`）；参数 T 1,295,058 / S 4,155,154 / A 4,209,880 / P 4,299,736；每个 run 的 `best.pt` sha 在 `summary/decision.json` 候选清单与 `summary/report.md` |
| 数据与时段 | 训练 2018–2020 全 4,384 周期；验证/选模 2021 全 1,460 周期（四相位各 365）；2022/2023 本轮不读。数据签名 train `356cf8a7…` / val `d61c984e…`（`preparation.json`）；损失权重 sha `bb22d606…`；归一化 sha `2c434e65…`；静态 npz sha `42db6378…`，标准化张量 sha `a2e859ac…` |
| 比较臂 | T / S / A / P 四臂 s42；入围两臂 s43；背景 AIFS-single-1.1 +6 h 与历史 Tiny NC30（s42/s43，无静态、零填充）为参考 |
| 指标与单位 | 2021 验证 score = da_09 冻结权重的 82 通道 cos-lat 池化 RMSE（无量纲，逐周期 SSE 汇总后开方）；T2M 等物理 RMSE（K / m/s / Pa，= 归一化 RMSE × AIFS 状态尺度 `input_std`）；推理延迟 ms；GPU·h = 单卡墙钟小时 |
| DA 实验标注 | **NC**（不读当次观测，无观测窗口/到报条件）；背景 AIFS-single-1.1 +6 h（起报 t−6 h，N320→0.25°→7×7 盒平均→1.5°）；**单周期**；评估对象是**分析场** xc = xb + C(xb, g)，无预报 |
| 证据路径 | `outputs/phase1a_nc_selection/20261219/`：`preflight/`（`preflight.json`、`parameter_match.json`、`static_standardization.json`、`cache.json`）、`cache/`（103.7 GiB）、`smoke/`、`profile/`（`profile.json`、`budget.json`）、`preparation.json`、`runs/<ID>/seed<seed>/`（`config.json`、`training.jsonl`、`validation.jsonl`、`epochs.jsonl`、`best.pt`、`last.pt`、`epoch10.pt`、`result.json`）、`logs/`、`evaluation/`、`summary/`、`queue_status.json`；小表副本 `docs/experiment_logs/phase1a_nc_tables/` |
| 结论 | 见 §6 / 结果报告 |
| 未验证项 | 见 §7 |

---

## 1. 对齐与预检（16:22–16:30，GPU 3）

- `git status -sb`：`main...origin/main [behind 1]`，工作区干净；`git fetch` + `git pull --ff-only` → `2a3af4b`（即计划提交）。`tmux ls` 无会话；`nvidia-smi`：GPU 0/1 被其他用户占用（93–95 GB，100 %），GPU 2/3 空闲。
- 核验（`preflight/preflight.json`）：Dataset V1.0.1 `FROZEN`；存储守卫解析到 HDD；训练 4,384 / 验证 1,460，无重复、无交集；损失统计 complete、十组各占平衡 MSE 0.1；归一化与 `dataset_v1.stats.legacy_moments` 逐位相等；静态场 sha 与 manifest 一致、8 通道顺序同计划、无 NaN；静态标准化一次计算并落盘（sha `a2e859ac…`）。
- **历史锚点**：Tiny NC30 s42 `best.pt` 经本实验的只读适配器（直读路径）评估 2021 全年：score **0.8113819**（期望 0.811382，|Δ| 7.2e−8）/ T2M **0.3747293 K**（期望 0.374729，|Δ| 2.9e−7），容差 1e−5 **通过**；s43 0.8116700 / 0.3748622；背景 0.8867592 / 0.4298079。经紧凑缓存复评：**逐位相同**（16:45）。
- 参数匹配记录冻结（`parameter_match.json`）：S 4,155,154；A +1.32 %、P +3.48 %（均按"计划宽度 + MLP 4 + n_enc = n_dec + 最均匀分配 + 最小 |gap|"的预注册规则选出 3/3/3）；T 1,295,058。
- 测试：新增 `tests/test_phase1a_nc.py` 38 项；全套 `pytest -m "not slow and not requires_gcs"`（GPU 2，tmux `phase1a_pytest`）：首轮 292 过 / 1 败（设备守卫测试的跳过条件写法），修正后提交前复跑 **291 过 / 1 跳过（钉卡忙时跳过）/ 1 败**（趋势复核测试未给足 30 轮账本，已修正并复验通过）；slow 断点续训等价测试（T、P，GPU 2）：连续 8 步 vs 4+4 续跑，逐步损失**逐位相同**、参数差 ≤ 2.4e−7 量级、调度器状态相同 → **通过**。

## 2. 紧凑缓存（16:32–16:44；CPU + HDD，无 GPU）

- 构建由与直读相同的 `read_background/read_target` + `legacy_state` 归一化生成，float32 `.npy [2,82,121,240]`，每文件 sha256 入 `cache/manifest_<split>.json`；验证 1,460 周期 37 s（页缓存命中 40 文件/s），训练 4,384 周期 462 s（HDD 冷读 9.4 文件/s ≈ 180 MB/s）；合计 **103.7 GiB** 于 NVMe `outputs/phase1a_nc_selection/20261219/cache/`。
- 校验：每划分随机 64 + 首末周期共 66 个样本与直读路径**逐位相等**（`cache.json`，含直接/缓存 sha），缓存签名 = 直读数据集签名。
- 事故：`verify_cache` 首版未传 `cache_dir`（TypeError）导致 tmux 中的 `--stage cache` 在校验步骤退出码 1（构建已完成）；修正后在进程内重跑校验通过。`build_cache` 首版用嵌套函数作 pool 任务不可 pickle，改为模块级任务 + 每进程一次初始化。

## 3. 冒烟（16:36–16:55，GPU 3；`smoke/<ID>_s42/smoke.json`）

同一组 8 个训练样本（s42 epoch-0 排列前 8 个：2020-03-28T12、2019-03-06T00、2020-05-09T00、2019-08-30T06、2018-05-03T12、2020-05-07T00、2019-03-05T12、2018-05-31T18）：32 步预热 + 128 步计时（batch 8）+ 32 步计时（batch 1）+ 300 步短拟合（lr 1e-3、无 warmup）。四臂全部通过：初始输出逐位等于背景；全程有限；短拟合损失下降（T 1.431→0.757，S 75.96→0.854，A 1.061→0.869，P 0.949→0.879）；第 1 步只有输出头有梯度、上游为 0（零头阻断）；第 2 步全部模块梯度非零；头非零后对静态输入（置零 / 经度平移）有响应。

| 臂 | 单步 batch 1 (ms) | 峰值显存 batch 1 (MiB) | 常驻推理 batch 1 (ms) |
|---|---:|---:|---:|
| T | 7.0 | 514 | 2.18 |
| S | 19.5 | 815 | 7.98 |
| A | 104.4 | 11,083 | 29.13 |
| P | 38.3 | 4,284 | 10.79 |

- 观察：S 在 lr 1e-3、无 warmup 的诊断性短拟合中前 8 步出现瞬时损失峰值 **3,670** 后回落到 0.85（T 峰值 2.54，A/P ≤ 1.25）。用正式日程（3e−4、200 步 warmup）在同样 8 样本上复测 400 步：四臂最大损失均 ≈ 1.011（第 3 步）、第 200 步 0.54–0.57、全程有限（`smoke/formal_schedule_8sample_check.json`）。诊断用的 1e-3 无 warmup 不是正式配方；正式 S 运行前 200 步另按 `training.jsonl` 复核（§5）。

## 4. 吞吐与预算（16:46–16:49，GPU 3；`profile/profile.json`、`profile/budget.json`）

- I/O（4 worker DataLoader，训练划分）：直读单进程 21.6 样本/s，两进程并发合计 44.5（并发无惩罚，HDD 未受压 → 不需串行）；紧凑缓存单进程 462.9、两进程 784.1 样本/s。四臂 batch 1 计算均慢于缓存供给 → **正式运行读缓存、计算受限**。
- 验证吞吐（batch 1 推理含缓存加载）：T 257 / S 128 / P 94 / A 36 样本/s → 每轮验证 5.7 / 11.4 / 15.5 / 40.5 s。
- 预算估计（31 次验证）：T 0.30 h、S 0.81 h、A 4.16 h、P 1.53 h（含验证，双卡并发口径）；四次 s42 ≈ 6.8 GPU·h，两次 s43（A、P）≈ 5.7，评估与延迟 ≈ 0.5 → **合计 ≈ 13.0 GPU·h**（上限 120，在预算内，不减少任何臂的样本或轮数）；峰值显存 11.1 GB ≪ 96 GB；双卡墙钟估计 ≈ 6.8 h。

## 5. 提交与正式启动

（待填：提交 SHA、tmux 会话、泳道、启动时间、恢复命令。）

## 6. 结果

（待填：见结果报告。）

## 7. 未验证项 / 风险 / 偏离

（待填。）
