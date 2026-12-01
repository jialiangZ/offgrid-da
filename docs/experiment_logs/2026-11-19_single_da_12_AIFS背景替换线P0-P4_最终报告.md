> **归档说明（2026-12-02 整理）**：本记录原路径 `docs/AIFS_BACKGROUND_REPLACEMENT_FINAL.md`，已迁入 `docs/experiment_logs/`，正文保持原文；按日期浏览见 `docs/experiment_logs/README.md`。
# AIFS 背景替换线收官报告（P0–P4，2026-11-11 ~ 2026-11-19）

**一句话结论**：把表面 DA 线的 82 通道背景从 ArchesWeather 换成 AIFS-single-1.1（盒平均约定）
是**大幅净赚**的：验证年 DA T2M 0.3759 vs 对照 0.4349，独立测试年 2022 再确认
0.3490 vs 0.4152（−15.9% 相对）。收益的主要来源是**背景桥接**（NC 臂无观测也拿到
+12.1%），观测的**边际**价值如预注册预期被挤压（DA−NC 从 0.0034 K 减半到 0.0018 K）。

---

## 1. 设计与干预变量

匹配对照原则贯穿全链：唯一干预变量 = 背景来源（AIFS-single-1.1 vs ArchesWeather-250k），
其余全部对齐——同 trainer、同损失统计（da_09 loss_statistics sha 钉死）、同预算
（43840 步）、同种子语义（**配对初始化与 da_09 逐字节同 sha**：s42 `436cc3b2eb1b…`、
s43 `25913743…`）、同数据管线。DA 推理契约不动（82ch/1.5°），AIFS 原生分辨率推理，
接口处盒平均降尺度（见 §5 契约）。

## 2. 关卡记录

| 关卡 | 判据 | 结果 |
|---|---|---|
| P1 接口 | 通道映射数值反推、时间语义 T±6h 探针 | ✅ 锁定 |
| P2 背景质量门 | 2021 全年 1458 配对 | ✅ T2M 0.4298 vs 0.4414（ratio 0.974，PARTIAL 带），81/82 通道 AIFS 胜 |
| P3 数据门 | 组装 5844 唯一 + complete | ✅（含组装器去重修复，见 §4） |
| P3 小规模检查 1–4 | 组装/normalization/trial 四项/前向抽查 | ✅ 全过（trial 256 步 × 4 臂） |
| P3 formal | 4 臂 × 43840 步 | ✅ 昨 2026-11-17 20:26 全部完成 |
| 2022 独立确认 | step6 同族协议 + 锚点自检先行 | ✅ 锚点四位小数复现后采信 |

## 3. 结果

### 3.1 Formal（val 2021，1460 周期，双种子）

| 臂 | da_12 (AIFS) | da_09 (对照) |
|---|---:|---:|
| 背景 T2M | 0.4298 | 0.4414 |
| DA T2M (s42/s43) | **0.3759 / 0.3761** | 0.4349 / 0.4352 |
| NC T2M (s42/s43) | 0.3777 / 0.3777 | 0.4383 / 0.4391 |
| DA vs 背景 | **+12.5%** | +1.5% |
| DA−NC 观测边际 | **0.0018 K (0.49%)** | 0.0034 K (0.78%) |

背景基线与 P2 独立评测逐位吻合（交叉验证）。无量纲 score 同向（0.814 vs 0.989）。

### 3.2 2022 独立时段确认（stride-4/365 周期）

| 组 | 2021 锚点 | 2022 测试年 |
|---|---:|---:|
| AIFS 背景 | 0.4090 | 0.4082 |
| da_12 (s42/s43) | 0.3479 / 0.3480 | **0.3490 / 0.3492** |
| DA vs 背景 | +14.95% | **+14.51%** |

- 跨年退化仅 +0.001 K：收益形态在完全未触碰的测试年完整保持，非 val 过拟合。
- 跨实验：da_12 0.3490 vs da_09 0.4152（2022 档案）= **−0.066 K / −15.9% 相对**。
- 评测骨架先过锚点自检（背景 0.4207 / da_09 s42 0.4122，四位小数复现已知数字）。

### 3.3 预注册判读对照（P3_PROTOCOL_FREEZE.md）

| 预注册判据 | 实测 | 判定 |
|---|---|---|
| DA 整体收益 < 0.004 K 收窄 → SNR 挤压 | DA−NC 0.0018 K < 0.004 K | **观测边际挤压方向成立** |
| 持平/放大 → 桥接价值上升 | 整体收益 +1.5% → +12.5%（8 倍） | **桥接价值大幅上升** |
| NC 自身变化有信息量 | NC 独得 +12.1%（占总改善 ~97%） | **增益主体为背景→分析映射** |

> **2026-12-02 复核指引**：上表第一行把 0.004 K 阈值套在 **DA−NC** 上；冻结协议原文（`docs/P3_PROTOCOL_FREEZE.md` 第 46 行）字面为"DA 整体收益（vs 背景）收窄 < 0.004 K"。按字面，整体收益 0.0538 K 应落入"放大"分支；"挤压"判定是对阈值换用差值后的事后解读，引用时须注明。详见 `experiment_logs/2026-12-02_single_da_12_AIFS单周期同化结果复盘.md` §3.3。

叙事合流：更好的背景让"从背景到分析"的学习问题变得远更可压缩（桥接），而表面观测
在更强背景上的**边际**贡献占比下降（0.49% vs 0.78%）。后续 da_11 结构交叉
（中距离桥接）因此更具吸引力，属新一轮假设，本轮不做。

## 4. 过程中的工程修复（均已提交）

| 提交 | 内容 |
|---|---|
| `24ff0a5` | smoke 越界：Stage A smoke 改用 10 探针硬链接目录（run_aifs_background 遍历整个 --inputs） |
| `833d714` | 组装器去重：跨年 1 月 1 日头在相邻年份目录双生成（逐位不同版本）→ 每时次一条 + 截断区间，5844 与对照臂同构 |
| `9f7b266` | `ExpData` 局部类 vs spawn DataLoader：提升模块级（da_09 路径零改动） |
| `4b776af`/`54984b6` | formal 驱动 + `--resume` 透传（best.pt 全状态续跑，抗外部杀进程） |
| `5b967e9`/`b089945` | 2022 数据链 + 评测变体（评测核心逐字复制自冻结脚本，冻结脚本不动） |

## 5. 披露（诚实清单）

1. **跨年头背景双版本**：每年目录多生成下年 1 月 1 日头；相邻两年生成的同头背景因
   GPU 归约顺序**逐位不同**（数值等价）。组装器保留先入库版本、每时次仅一条记录，
   取舍规则写入代码注释与契约。
2. **推理非逐位可复现**：同类已知漂移（~1e-4 级；与预训练模型复评 ~0.05 K 级漂移
   同类），全部钉版本物均钉实际产出的 sha256。
3. **口径差异**：formal val T2M（0.3759，平衡口径/全年 1460）与 step6 口径
   （0.3479，stride-4 365 周期普通余纬加权）不同规约，两者各自与同口径对照比较；
   da_09 存在完全相同的口径差（0.4349 vs 0.4122）。
   > **2026-12-02 复核指引**：两处 T2M 均为 cos-lat 池化 RMSE（`train_error_balanced.py::evaluate` 与 `eval_independent_2022_da12.py` 同一权重定义）；0.3759 与 0.3479 的差异来自**周期子集**（1460 全相位 vs 365 仅 00Z；00Z 相位偏易，背景 0.4298 vs 0.4090），不是加权规约不同。详见复盘 §2.3、§3.4。
4. 2022 测试年背景在 formal 完成后才生成；测试年从未参与任何训练/选择。

## 6. 产物与复现入口

- 训练产物：`outputs/single_da_12_aifs_background/seed{42,43}/{da,neural_correction}/formal/`
  （config/result/validation.jsonl/best.pt，含 preparation.json 钉 manifest/损失统计 sha）
- 评测产物：`outputs/step6_independent_2022_da12/`、锚点复验
  `outputs/step6_anchor_recheck_da12_line/`、P2 配对 `experiments/aifs-background/p2_paired82/`
- 契约冻结：`configs/forecast/aifs_single_1_1_6h_contract.json`
  （ckpt sha `6acedcd2…`、manifest sha `ac9738c3…`、normalization sha `2c434e65…`）
- 关键脚本：`scripts/run_single_da_12.py`、`scripts/assemble_aifs_backgrounds.py`、
  `scripts/eval_independent_2022_da12.py`、`scripts/make_bg2022_manifest.py`、
  驱动 `experiments/aifs-background/{train_year_prep,gen_train_backgrounds_B,prep_2022_chain,run_p3_formal}.sh`
- 工程全记录：`experiments/aifs-background/P0_NOTES.md`；登记：`docs/EXPERIMENT_REGISTRY.md` 阶段 5
