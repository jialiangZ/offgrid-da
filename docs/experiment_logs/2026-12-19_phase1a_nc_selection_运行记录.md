# phase1a_nc_selection ｜ Phase 1A 四种静态背景订正网络选择 ｜ 运行记录

> **勘误指引（2026-12-20，phase1a_1_nc_audit）**：§6.1 "A s42 … 末轮 T2M 0.3941 K" 应为 **0.396178 K**（0.3941 属 s43）；其余数字经 F2 与原始产物逐项核对一致。原文保留，更正表与复核见 [2026-12-20_phase1a_1_nc_audit_修复与复核报告.md](2026-12-20_phase1a_1_nc_audit_修复与复核报告.md) §4.2。

| 项 | 值 |
|---|---|
| 实验 ID | `phase1a_nc_selection`（Phase 1A） |
| 记录日期 | **2026-12-19**（运行启动日；最终更新 2026-12-20 03:45；服务器端执行记录；结果另见[结果报告](2026-12-20_phase1a_nc_selection_结果报告.md)，预注册见[预注册记录](2026-12-19_phase1a_nc_selection_预注册记录.md)） |
| 运行区间 | 预检 2026-12-19 16:22 → 16:30；缓存 16:32 → 16:44；冒烟 16:36 → 16:55；profile 16:46 → 16:49；**正式队列 17:07 启动**（22:25 事故后 22:31 重启）；s42 四臂 18:46–22:25 完成；22:31 重启后 s43 S 23:28、A 2026-12-20 02:53 完成；03:14 再次重启后评估/延迟/判定/出表 03:14–03:19 **完成** |
| 依据 / 版本 | 计划 `docs/PHASE1A_NC_SELECTION_PLAN.md` @ main `2a3af4b`（`git pull --ff-only`，工作区干净）；实现与预注册提交见 §5 的 SHA；机器 128 核 / 219 GiB / 4×RTX PRO 6000 96 GB；只用 **GPU 2、3** |
| 配置与模型版本 | 四臂冻结配置见 `phase1a_nc_tables/configs.json`（= `outputs/phase1a_nc_selection/20261219/runs/<ID>/seed<seed>/config.json`）；参数 T 1,295,058 / S 4,155,154 / A 4,209,880 / P 4,299,736；每个 run 的 `best.pt` sha 在 `summary/decision.json` 候选清单与 `summary/report.md` |
| 数据与时段 | 训练 2018–2020 全 4,384 周期；验证/选模 2021 全 1,460 周期（四相位各 365）；2022/2023 本轮不读。数据签名 train `356cf8a7…` / val `d61c984e…`（`preparation.json`）；损失权重 sha `bb22d606…`；归一化 sha `2c434e65…`；静态 npz sha `42db6378…`，标准化张量 sha `a2e859ac…` |
| 比较臂 | T / S / A / P 四臂 s42；入围两臂 s43；背景 AIFS-single-1.1 +6 h 与历史 Tiny NC30（s42/s43，无静态、零填充）为参考 |
| 指标与单位 | 2021 验证 score = da_09 冻结权重的 82 通道 cos-lat 池化 RMSE（无量纲，逐周期 SSE 汇总后开方）；T2M 等物理 RMSE（K / m/s / Pa，= 归一化 RMSE × AIFS 状态尺度 `input_std`）；推理延迟 ms；GPU·h = 单卡墙钟小时 |
| DA 实验标注 | **NC**（不读当次观测，无观测窗口/到报条件）；背景 AIFS-single-1.1 +6 h（起报 t−6 h，N320→0.25°→7×7 盒平均→1.5°）；**单周期**；评估对象是**分析场** xc = xb + C(xb, g)，无预报 |
| 证据路径 | `outputs/phase1a_nc_selection/20261219/`：`preflight/`（`preflight.json`、`parameter_match.json`、`static_standardization.json`、`cache.json`）、`cache/`（103.7 GiB）、`smoke/`、`profile/`（`profile.json`、`budget.json`）、`preparation.json`、`runs/<ID>/seed<seed>/`（`config.json`、`training.jsonl`、`validation.jsonl`、`epochs.jsonl`、`best.pt`、`last.pt`、`epoch10.pt`、`result.json`）、`logs/`、`evaluation/`、`summary/`、`queue_status.json`；小表副本 `docs/experiment_logs/phase1a_nc_tables/` |
| 结论 | **Phase 1A 完成**：四臂 s42 均优于历史 Tiny NC30；入围 A、S；双种子 r = +0.277 %（7 日循环块 95 % [+0.233, +0.323] %）→ 规则推荐 **A**，但 10 m u/v 风组 A 劣于 S 1.08–1.09 % 触发复核标记，**暂不冻结**；详见结果报告 |
| 未验证项 | 见 §7 与结果报告 §8 |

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

- **预注册提交 `ccc056c`**（2026-12-19 17:06，本地；推送见交接）：`src/offgrid_da/models/nc_static.py`、`scripts/phase1a_nc_lib.py`、`scripts/phase1a_nc_train.py`、`scripts/run_phase1a_nc.py`、`scripts/phase1a_report.py`、`scripts/launch_phase1a_nc.sh`、`tests/test_phase1a_nc.py`、预注册记录、本运行记录（§1–§4）、索引行、小表副本。提交内容不含任何验证结果。
- **正式启动 2026-12-19 17:07:19**：tmux 会话 **`phase1a_queue`**（`scripts/launch_phase1a_nc.sh queue 2 3` → `set -o pipefail && CUDA_VISIBLE_DEVICES='' .venv/bin/python -u scripts/run_phase1a_nc.py --stage queue --gpus 2 3 2>&1 | tee logs/phase1a_queue_20261219T170718.log`）；驱动日志 `outputs/phase1a_nc_selection/20261219/logs/phase1a_queue_20261219T170718.log`，各臂日志 `logs/<ID>_s<seed>.log`，队列状态 `queue_status.json`，锁 `queue.lock`（重复启动被拒）。
- 泳道（按预算估计，最贵两臂各占一卡先跑）：**GPU 2**：A s42 → S s42；**GPU 3**：P s42 → T s42；四臂完成后阶段 1 选择 → 入围两臂 s43（最贵者 GPU 2、另一 GPU 3）→ `eval`（GPU 2）→ `latency`（GPU 2）→ `decide` → `report`。驱动本身不用 GPU；每个训练进程 `CUDA_VISIBLE_DEVICES=<物理卡>`，启动时 `device_guard` 核对 UUID（A：GPU 2 `58af6913…`；P：GPU 3 `7f325da3…`，日志 `DEVICE` 行）。
- 启动时 GPU 状态：GPU 0/1 被其他用户占用（93–95 GB），GPU 2/3 空闲（15 MiB）；启动后 A 占 12.4 GB（94 % 利用率）、P 占 5.5 GB（88 %）。显存与单步时间与冒烟一致（A 105 ms/步、10.9 GB；P 40 ms/步、4.1 GB；数据等待 < 1 ms/步 → 缓存完全隐藏 I/O）。
- Step-0 验证（两臂）：score **0.886759197942642 = baseline0**，T2M 0.4298079 —— 零初始化在 2021 全年逐位成立。
- **恢复**：`tmux kill-session -t phase1a_queue` 后重新执行 `scripts/launch_phase1a_nc.sh queue 2 3` —— 已完成臂跳过，中断臂从各自 `last.pt` 续跑（签名、配置 sha、数据签名、缓存开关全部相符才续；每 2,000 步存一次），失败臂自动重试一次（OOM 时启用激活重算）。机器重启后 tmux 不保留，同样用上面命令恢复并在本记录注明中断点。查看：`scripts/launch_phase1a_nc.sh status | log queue [N]`；`tail -f outputs/phase1a_nc_selection/20261219/logs/<ID>_s<seed>.log`。
- 预计完成：P ≈ 18:45、T ≈ 19:20（GPU 3）、A ≈ 21:20、S ≈ 22:10（GPU 2）。
- **实际**：P s42 18:46:54 完成（rc 0）→ T s42 19:10:38 完成（rc 0）；A s42 21:29:19 完成（rc 0）→ S s42 启动；S s42 22:25 完成（rc 0）。
- **事故（s43 启动失败，22:25:49）**：四臂 s42 完成后阶段 1 选择正确产出（入围 A、S），但队列驱动在启动 s43 泳道线程时因列表推导中 `lambda g=gpu` 的变量名错误抛出 `NameError` 退出（`logs/phase1a_queue_20261219T170718.log` 尾部），GPU 2/3 随即空闲约 6 分钟，无训练进程受影响（s42 产物完整，锁文件已由 `finally` 清除）。修正为 `lambda g=g`（提交 `629c49a`），**22:31:41 重启队列**（新 tmux 会话同名 `phase1a_queue`，日志 `logs/phase1a_queue_20261219T223141.log`，`queue_status.json` 的 `restarts` 记录了前一进程）：s42 四臂全部"skip complete"，阶段 1 重算结果相同，**A s43 → GPU 2、S s43 → GPU 3**（最贵者 GPU 2）。S s43 23:28:03 完成（rc 0）、A s43 02:53 完成（rc 0）。
- **第二次事故（eval 阶段启动失败，02:53:23）**：驱动在 s43 两臂完成后调用 `eval` 子阶段时把整数 GPU 索引直接放进命令列表（`TypeError: expected str, bytes or os.PathLike object, not int`）退出，GPU 2/3 空闲约 21 分钟；修正为 `str(args.gpus[0])` 后 **03:14:31 再次重启队列**（日志 `logs/phase1a_queue_20261220T031431.log`）：六次训练全部"skip complete"，阶段 1 重算相同，随后 `eval`（9 个逐周期评估：背景、历史 Tiny NC30 s42/s43、T/S42、S/s42、S/s43、A/s42、A/s43、P/s42；历史锚点 0.8113819 / 0.3747293 通过；事后 score 与训练时 best 差 < 1e−6）→ `latency`（GPU 2）→ `decide` → `report` 于 **03:19:07 完成**（`queue_status.json` phase `done`）。两次事故均为驱动脚本的参数/变量名缺陷，不涉及训练配方；训练产物、checkpoint 与判定未受影响。

## 6. 结果（最终；叙事与附表见[结果报告](2026-12-20_phase1a_nc_selection_结果报告.md)，机器表 `summary/report.md`）

### 6.1 四臂 s42（2021 全 1,460 周期，best checkpoint；score 越低越好）

| 名次 | ID | 模型 | 参数 | 最佳轮 | 末轮 score | **score** | T2M (K) | GPU·h | 训练 ms/步（计算） | 峰值显存 MiB | 推理 p50 ms |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **A** | ArchesWeather-style | 4,209,880 | 11 | 0.812919 | **0.799623** | 0.371725 | 4.37 | 106.9 | 10,916 | 29.43 |
| 2 | **S** | Small CNN + Static 192×6 | 4,155,154 | 23 | 0.802866 | **0.801752** | 0.373383 | 0.94 | 20.9 | 632 | 8.37 |
| 3 | T | Tiny CNN + Static 128×4 | 1,295,058 | 30 | 0.806702 | 0.806702 | 0.372563 | 0.39 | 7.8 | 323 | 2.30 |
| 4 | P | Aurora-style | 4,299,736 | 14 | 0.819272 | 0.809030 | 0.374919 | 1.66 | 39.4 | 4,109 | 10.84 |
| — | 历史 Tiny NC30 s42（无静态、零填充；参考） | Step 8.5 CNN | 1,285,842 | 30 | — | 0.811382 | 0.374729 | 5.46（Step 8.5 记录） | — | 310 | — |
| — | 背景 AIFS-single-1.1 +6 h | — | 0 | — | — | 0.886759 | 0.429808 | — | — | — | — |

- 四臂 s42 全部低于历史 Tiny NC30 s42（0.811382）：A −1.45 %、S −1.19 %、T −0.58 %、P −0.29 %。所有 run 通过 `identity_at_init`（step-0 score = baseline0 0.8867592）、`checkpoint_reload_exact`、`output_finite`；无 NaN、无 OOM、无重试；数据等待 ≤ 222 s/全程。
- **阶段 1**：入围 **A、S**（`summary/selection_stage1.json`）。
- **训练动态**：A 与 P 两种窗口注意力模型**早期最佳、后期明显过拟合**——A 第 11 轮 0.7996 → 末轮 0.8129（+1.7 %，T2M 0.3717 → 0.3941 K），P 第 14 轮 0.8090 → 0.8193（+1.3 %），训练损失全程下降（A 末轮 0.567，sqrt 0.753 vs 验证 0.813，间隙 0.060）；S 轻微（末轮 +0.14 %）；T 持续改善到末轮（第 27→30 轮 −0.03 %）。按计划 §2.4 只说明"本配方下的性能"。

### 6.2 s43 与双种子判定

| ID | s42 | s43 | 两种子均值 | 末轮 s42 / s43 |
|---|---:|---:|---:|---|
| **A** | 0.799623 | 0.799923（第 10 轮） | **0.799773** | 0.812919 / 0.812823 |
| **S** | 0.801752 | 0.802232（第 24 轮） | 0.801992 | 0.802866 / 0.803470 |

- r = 100 × (score_S − score_A) / score_S = **+0.2766 %**；逐种子 +0.2655 %（s42）/ +0.2878 %（s43）；7 日循环块 bootstrap 5,000 次 95 % 区间 **[+0.2330, +0.3230] %**（3 日 [+0.2437, +0.3090]，14 日 [+0.2169, +0.3398]；r ≤ 0 比例 0）。规则 §4.3 三条件全部满足 → **推荐 A**。
- 规则 §4.4：末轮趋势无标记（A 最佳第 11/10 轮，非末轮）；逐组退化 **10 m u +1.08 %、10 m v +1.09 %（A 劣于 S）> 1 % → 需人工复核，暂不冻结**；其余八组 A 均更优（MSLP −2.13 %、位势 −1.81 %、温度 −0.81 %、T2M −0.73 %、比湿 −0.31 %、v −0.11 %、u −0.02 %；垂直速度 +0.84 % 未过线）。
- 成本：A 推理 p50 29.44 ms / 611 MiB，S 8.37 ms / 115 MiB；训练 4.4 vs 0.94 GPU·h/次。
- 分层：A 的优势集中在陆地（−0.67 %）与高地（−2.01 %；背景 1.3005），海上 −0.05 %；00Z/12Z 相位 −0.33 % / −0.51 %，06Z/18Z ≈ 0；50–700 hPa A 更优，850–1000 hPa S 略优（与 10 m 风退化一致）。
- 候选清单（两种子保留；默认 NC 未覆盖）：A s42 `runs/A/seed42/best.pt` sha `304862e8ca726289…`、A s43 `dbb27231c864d559…`、S s42 `2601d982fa0eacbe…`、S s43 `059fea62e8106f22…`。

### 6.3 资源

正式训练 **12.66 GPU·h**（A 8.73、P 1.66、S 1.88、T 0.39）+ 预检/冒烟/profile/评估/延迟 ≈ 0.3 → **≈ 13.0 GPU·h**（估计 13.0，上限 120）；墙钟 2026-12-19 17:07 → 2026-12-20 03:19，含两次驱动重启（GPU 空闲合计 ≈ 27 min）；只用 GPU 2/3；缓存 103.7 GiB（可删可重建），`runs/` 18 GB。

## 7. 未验证项 / 风险 / 偏离（最终）

- **偏离/事故**：(1) 队列驱动两处缺陷（s43 线程启动 `NameError` 22:25；eval 启动参数类型 `TypeError` 02:53），修正后重启，训练与判定不受影响；(2) 预检阶段 `verify_cache`/`build_cache` 缺陷与冒烟 `grad_reach`/短拟合广播缺陷，均在正式训练前修正；(3) `parameter_match` 首版规则选出退化配置，改为预注册规则后冻结（未看验证结果）。
- **边界条件与历史 CNN 不同**：四臂经度周期（历史零填充），T 与 Tiny NC30 的差异同时含静态输入与边界两项，不能单独归因。
- **需人工复核**：A 的 10 m u/v 风组劣于 S 1.08–1.09 %（规则触发）；A 的 30 轮日程后期过拟合（最佳第 10–11 轮，末轮差 1.7 %）；A 的推理延迟 3.5× / 训练显存 17× 于 S。
- **P 未入围**：A 对 P 的比较只有 s42 单种子（A 低 1.16 %）；P 两种子表现未验证；A 与 P 的差异不能单独归因于某个注意力模块。
- 2022/2023 未读；无预报评估；无独立年验证；区间只反映 2021 内时间抽样波动；两种子不足以估计训练随机性；未测试正则/更短日程。
- **停止于 Phase 1A**：未进入观测更新网络训练（Phase 1B），默认 NC 未覆盖。
