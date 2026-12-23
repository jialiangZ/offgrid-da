# dataset_v2_cplus ｜ D5.3b 封存收尾与独立验收报告（metadata-only seal closeout）

| 项 | 值 |
|---|---|
| 实验 ID | `dataset_v2_cplus`（Dataset V2，方案 E-v2 的 D5.3b 收尾；计划 [`docs/DATASET_V2_PLAN_E_D53B_CLOSEOUT.md`](../DATASET_V2_PLAN_E_D53B_CLOSEOUT.md) @ `eea9005aff63…`，文档 sha `b5406564844f…`；Issue #6） |
| 报告日期 | **2026-12-23**（运行区间 2026-12-23 19:18 → 20:26 CST；预注册提交 19:20 先于任何新增验证） |
| 基准 / 执行代码 | 同步 `origin/main` 自 `4d374e1` → `d5754fa`（仅两份文档提交，`AGENTS.md` 用户本地修改保留未提交）；修复代码提交 **`84005c2`**（流水线签名 `772b4ae07e0051b1…`）、CLI / 脚本 **`8fd9fc8`**（后继证书所记 git_head）；交付 SHA 见提交后交接 |
| 运行根 / 签名 | `outputs/dataset_v2_plan_e/20261221b/`（HDD）；READY_FOR_D5 **第 20 次签发 `1b6ffde3be94e34f…`**（前序 `d7328640…`，120 月逐件复核）；NC_READY 冻结于 `c46743745f7461a1…`（统计文件 sha 逐件核对未变）；原封存 `SEALED.json` sha `bbdf609cb159cf72…`（sealed_at **2026-12-23T18:09:47**）；首次作废封存 `SEALED_superseded_1_…` sha `bde3d1f4fbecb4e4…`（17:20:49）；后继证书 `seal_successor_v1.json` sha **`c6e501d673c3c39a…`**（原子指针 `prep2023/closeout/CURRENT.json`，published_at **2026-12-23T20:25:04**） |
| 访问范围 | **仅元数据**：读取既有 JSON / CSV / 清单 / 日志，制品路径仅 `stat`；2023 NPZ / NetCDF / parquet / BUFR **零打开、零解码、零重哈希**；外部下载 0；AIFS / GPU 推断 0；无训练、无评分、无 2024–2025 访问；**D6 未启动** |
| 证据路径 | 小表 [`dataset_v2_plan_e_tables/d53b/`](dataset_v2_plan_e_tables/d53b/)（预注册、基准审计、旧缺陷复现、真实根负测试矩阵、后继证书、CURRENT、修正表、字段映射、join 审计、原件副本、回归摘要）；HDD `closeout_d53b/20261221b/`（候选表、原件字节级副本、访问日志） |
| 裁决 | **D5.3b_CLOSEOUT_PASS**（工程验收；不是 READY_FOR_D6，不是评分授权；2023 继续封存） |

## 0. 首页回答

| 问题 | 回答 |
|---|---|
| F1 封存后 2023 真实入口是否被权限拒绝 | 修复前否：合成根上 `Binding("prep2023")` 在 SEALED 下绑定 era5 / metar_view 并调用 opener（2 次），background 仅因目录错误 PathError；真实根旧负测试 0 项封存门拒绝。修复后：9 种合法 kind × 3 个合法 2023 周期 × 7 种授权状态全部 **SealedError / AuthorizationError 先于任何日历 / 路径 / IO**，opener 0 次；真实根矩阵 **95/95**（74 SealedError、17 RoleError、3 项 NC 2008–2017 正例、1 终态），opener 0 次；封存前后各一次 |
| F2 错误汇总能否被封存 | 修复前可（complete=0 出证书）。修复后 `seal2023` 为受验证事务：31 项完整性谓词、锁、入口关闭、终态 NC、有效放行；任何硬失败不出证书；已存在封存永不覆写 / 重签 / 删除；后继证书仅经 metadata-only `closeout2023` 发布（dry-run → apply），原件字节级副本 + SHA，CURRENT 指针原子切换且幂等，指针 / 证书不一致即拒绝 |
| F3 METAR 三列为何为空 | `tables()` 读 `records/tokens/heldout`，V1 清单字段为 `n_records/n_tokens_context_latest/n_heldout`；仅用既有清单 1:1 join 回填 **1,460/1,460**（records 175,323,689 / tokens 25,154,961 / heldout 33,901,519），`n_heldout ≤ n_records` 全部成立，其余列逐格不变（样本选择不变） |
| F4 暂定 NC_READY 是否可被读取 | 修复前可（pending / reload_ok=false 均被接受）。修复后公开加载器仅接受终态（reload_ok True、无 pending、终态标记、放行绑定、统计签名一致、2008–2017），私有 `verify_stats_for_reload` 仅供冻结重载自检且不暴露加载器 |
| 旧封存是否仍有效 | **是**：`SEALED.json` 全程保留且 sha 不变，是关闭守卫；后继证书是版本化 metadata 修正（F3 三列 + 证据补充），两个时间戳并存（18:09:47 原封存 / 20:25:04 后继发布） |

## 1. 预注册与基准快照（D5.3b-A）

- 预注册（`preregistration.json`，提交 `48c3986`）：基准 SHA（release `d7328640…`、SEALED `bbdf609c…`、NC_READY）、访问范围、样本（1,460 周期元数据 / 120 月复核）、预期旧代码发现 F1–F4、验收门、资源上限、停止条件；账本记账。
- 基准审计（`baseline_audit.json`，`BASELINE_CONSISTENT`；访问日志 **1,507 次元数据读取、1,460 次 stat、0 次数值打开**）：1,460 行状态表 = 可信日历 = 年度清单 = 12 份月度清单（ID / 有效时刻 / SHA 逐条），每相位 365；complete 1,095 / complete_without_acars 1,460 / non_complete 365；ACARS 1,095 ok / 10 partial_archive / 355 archive_missing，D4 锚点 1,095 / 10 / 355，4–6 月全缺 349 / 非完整 354；摘要 / 子集 / 月 / 季 / 相位表与逐行重算一致；METAR / NNJA 视图清单与漏斗逐周期一致；下载 complete、校验 2,562/2,562、解码 0 错；ERA5 身份 contract_ok；封存证书 11 个文件 SHA 全符；三列空值 **1,460/1,460/1,460**。
- 旧负测试分类（不改原件）：34 项 = 12 项非法 kind、2 项**路径失败**（background 目录错误）、10 项其他用途的年份 / 角色拒绝、9 项入口拒绝、1 项畸形 ID；**0 项证明封存门**。
- 合成复现于基准代码（`old_behavior_synthetic_baseline_4d374e1.json`）：F1 opener 2 次；F2 出证书；F3 三列空；F4 pending / reload_failed 均 ACCEPTED。修复后同脚本（`old_behavior_synthetic_after_fix.json`）：F1–F4 全部消失。

## 2. 修复与合成测试（D5.3b-B）

| 发现 | 修复 | 合成测试 |
|---|---|---|
| F1 | `binding.prep_permit`（唯一制备许可：未封存 + 存活持有者 pid + 当前运行根 + <48 h）；`Binding.authorize` 对 prep2023 用途在任何日历 / 路径 / IO 之前拒绝（`SealedError` / `AuthorizationError`，均为 PermissionError 子类）；`open_numeric` / `read_bytes_checked` / `_precheck` 读时复检（封存前取得的 Bound 失效）；2023 背景 canonical 改为 `prep2023/months/<月>/backgrounds`，`load_published_manifests` 以年度清单为准逐月交叉核验（文件名 / 月份 / SHA 任一不符 → StaleCacheError）；`prep2023` 全部物化 / 解码 / 视图 / 表子入口需许可 | 7 状态 × 9 合法 kind × 3 周期，opener spy 0 次、文件缺失亦拒绝；存活许可正例（月目录 / 帧 / NNJA / ERA5 / 视图）；metadata 用途无数值权限；非法 kind / 畸形 ID 为独立拒绝类型 |
| F2 | `materials_integrity` 31 项谓词（元数据 + stat）；`seal()`：锁、无 OPEN（含陈旧）、运行根 / 设备、放行、NC 终态、完整性，任何失败不出证书，已封存永不再签；`closeout2023`：dry-run 默认，原件字节级副本 + SHA，候选表完整性验收，原表"仅 F3 失败"核验，版本化后继证书（无时间戳、内容确定）+ 原子 CURRENT 指针，幂等，指针 / 证书不一致拒绝，无 SEALED 则拒绝 | 完整性 11 类硬失败（complete=0、缺表、错 SHA、重复 ID、缺件、ERA5/NNJA/NC 异常…）；封存事务 6 类拒绝；closeout dry-run / apply / 幂等 / 篡改指针 / 缺 SEALED / 有 OPEN |
| F3 | `tables()` 改读 V1 字段；`correct_metar_columns` 1:1 join（重复 / 未知 / 缺失日期拒绝；缓存行无计数 = 缺证据 NA，不补零） | join / 缺证据 / 非计数列不变 / 重复 / n_heldout>n_records 拒绝 |
| F4 | `loader.nc_terminal`；`load_nc_stats` 仅终态；`verify_stats_for_reload` 私有；`stats_freeze.nc_ready` 供 prep2023 / 监督服务；重载子进程额外断言"公开加载器拒绝 pending" | pending / reload_ok=false / 缺终态标记 / 无放行绑定 / 统计签名不符 / fit 年份含 2018 全拒绝；终态正例 |

17 项新测试（`tests/test_dataset_v2_plan_e_d53b.py`），既有 3 个 plan_e 测试文件按存活许可格式更新；77 项通过。

**事故（已处置）**：一处模块级 `CURRENT` 常量在导入时捕获真实运行根，使一个合成测试向真实根写入孤立的 `prep2023/closeout/CURRENT.json`（指向 /tmp 合成证书）——19:5x 发现后立即移除并记账（SEALED sha 核对未变），改为 `current_pointer()` 按活动根派生，测试断言指针只能落在本合成根内。

## 3. METAR 元数据修正（D5.3b-C）

- 输入：原 1,460 行状态表 + 既有 V1 METAR 清单 `cycles_detail`（1,460 行 ok，均含 `n_records / n_tokens_context_latest / n_heldout`）；**未打开任何 NPZ funnel、未重建视图、未估算补零**。
- join：按 naive-UTC 有效时刻 1:1（无重复 / 未知 / 缺失）；三列各回填 1,460/1,460，合法非负整数，`n_heldout ≤ n_records` 1,460/1,460；与清单逐行比对 0 差异。
- 字段语义（`field_mapping.json`）：`metar_records` ← `n_records`（(t−6h,t] 窗口 QC / 收到截止后记录数）；`metar_tokens` ← `n_tokens_context_latest`（context 站、站-变量小时最新值 token 数，**非 H6 全时序 token 数**）；`metar_heldout` ← `n_heldout`（留出**记录**数，非留出站数）。
- 不变项：其余 33 列逐格相同（含 complete / 子集 / 来源状态 / 背景 SHA）；摘要 / 子集 / 月 / 季 / 相位计数重算一致（`candidate_tables`）；原表原样留档（`original/tables/`，SHA 入证书）。

## 4. 独立验收、重签与后继证书（D5.3b-D）

| 验收项 | 结果 |
|---|---|
| 访问硬门槛 | 合成矩阵全部拒绝、opener 0；真实根（SEALED + CURRENT，无 OPEN）**95/95**：74 SealedError（9 kind × 3 周期 × bind/open/read + 9 伪造 Bound + 10 子入口 + 畸形 ID）、17 RoleError（metadata / nc_prep / replay / calibration / loader_test / nc_fit 对 2018+ 与 2023 的 background+era5）、3 项 nc_fit 2008/2017 正例（解析到清单 sha，不打开）、1 终态；`np.load / xr.open_dataset / 数值 Path.read_bytes` 守卫 0 次触发 |
| 可信日历与背景 | 1,460/1,460 ID 精确、不重复、每相位 365；年度 / 月度清单 ID / 时刻 / SHA 对账（制品仅 stat，不重读字节）；ERA5 身份 contract_ok、1e-9° 网格、365 日时间轴 |
| 材料状态 | BG / ERA5 / METAR / drifter 各 1,460；ACARS 1,095 / 10 / 355；complete 1,095、无 ACARS 完整 1,460、非完整 365、4–6 月 349 / 354；anchor true；传输 / 解码故障 0；摘要 / 子集 / 月季相位互相对账 |
| METAR | 三列 1,460/1,460 由既有元数据精确回填、合法整数、join 1:1；非计数字段与原始制品未改 |
| 封存防错与证书链 | 合成 11 类完整性硬失败 + 6 类事务拒绝 + closeout 篡改 / 幂等 均不出有效后继；旧封存与 superseded 保留、全程关闭；候选修复版 metadata-only 验收通过后才签署原子后继证书 |
| 回归及签名 | 专项 17/17；离线回归 **438 项 = 437 过 / 0 败 / 1 跳（`test_device_guard_accepts_single_allowed_card`，卡忙）/ 43 deselected（slow / requires_gcs）**，GPU 3 钉索引，581 s；READY 第 20 次重签 `1b6ffde3…`（120 月逐件复核）；D4 阈值 / 验证 / 复算 / 故障注入 / NC_status / 统计文件 SHA 与预注册一致 |
| 资源和科学边界 | 2023 数值 / 评分 / 新息 / 模型输出 / 排序 0；2024–25 读取 0；外部科学数据下载 0；重建 0；GPU **≈0.16 h**（仅回归，≤0.5）；HDD 新增 **≈2.1 MiB**（closeout 目录，≤1 GiB）；NVMe 0；CPU ≤4；D6 未启动 |

**后继证书链**：原 `SEALED.json`（18:09:47，`bbdf609c…`）→ `seal_successor_v1.json`（sha `c6e501d6…`；绑定 E-v1 / E-v2 / D5.3b 计划 SHA、git `8fd9fc8` + 流水线 sha、release `1b6ffde3…`、NC_READY 文件 sha 与冻结签名 `c4674374…` 的显式继承、日历签名、7 个候选表 + 12 个原表 + 21 份清单 / 摘要元数据 SHA、基准审计 / 负测试 / 回归证据 SHA、前序两级封存 sha）→ `closeout/CURRENT.json`（20:25:04，原子）。**本轮只复核元数据；制品 SHA 来自历史发布记录，未重新校验真实文件字节。**

## 5. 未验证项 / 限制

- 未重新读取任何 2023 数值制品：制品完整性依据发布时 R3 逐件校验记录与清单 SHA，本轮仅 stat；若需重新校验字节需新授权。
- 视图对缺失 canonical 一律 `partial_archive`：传输故障与源缺档的分离依赖双列源状态（本轮传输 / 解码故障为 0）。
- 回归跳过项（卡忙）未作为通过；`slow` / `requires_gcs` 标记的 43 项未运行（需 GCS / 长时）。
- 合成测试曾向真实根写入孤立 CURRENT 指针（已移除、记账、根因修复）；该事件本身说明"模块级路径常量"类缺陷的危险性，已列入测试断言。
- 第 20 次重签仍为工程修正；数值证据文件 SHA 自首签未变，但频繁重签反映首次端到端执行缺少对未走通路径的合成覆盖（现 438 项）。
- 本裁决为工程验收：不授予任何 2023 评分 / 读取权限；D6 与 Research Report V2 R0–R1 由研究端另行裁定。

## 6. 复算与恢复命令

```
git fetch origin && git pull --ff-only                       # 基准 d5754fa → 48c3986 … 8fd9fc8（AGENTS.md 本地修改保留）
OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_prereg.py          # 预注册
OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_audit.py           # A 基准审计（仅元数据）
OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_oldbehaviour.py --out <json>   # F1–F4 合成复现
.venv/bin/python -m pytest tests/test_dataset_v2_plan_e_d53b.py -q                                  # 专项
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/dataset_v2_plan_e_regression.py --run-id 20261221b --label pytest_d53b   # 回归（tmux）
.venv/bin/python scripts/dataset_v2_plan_e.py issue-ready --regression <run>/logs/pytest_d53b_summary.json --reissue   # 重签（120 月复核）
OFFGRID_DA_PLAN_E_RUN_ID=20261221b .venv/bin/python scripts/dataset_v2_plan_e_d53b_negative_real.py   # 真实根门禁矩阵（opener 守卫）
.venv/bin/python scripts/dataset_v2_plan_e.py closeout2023 --plan-commit eea9005aff639825cdba5f1404e9fff7b38bb335 --regression … --negative-tests … --audit … [--apply]   # dry-run / 发布后继证书（幂等）
```

**裁决：D5.3b_CLOSEOUT_PASS。2023 保持数值封存；D6 未启动；当前授权止于此。**
