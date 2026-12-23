# Dataset V2 方案 E-v2 ｜D5.3b 封存收尾与独立验收计划

2026-12-23 · 实验 ID dataset_v2_cplus · Issue #6 · 基准 main@4d374e121bd9570fb4442d0d0dd5617aa5ba7564 · 服务器 Agent 执行

**授权范围：D5.3b-A～D5.3b-D（修复、合成测试、既有元数据复核、纠正封存证书、交付报告）。逐阶段通过后可自动进入下一阶段；失败立即 BLOCKED 并交付证据。禁止 D6、训练、NC/DA 推断、技能评分、2023 数值读取、补源、重新构建背景、重新下载/解码、循环同化、2024–2025 访问。** 2008–2017 NC_READY 与现有 2023 材料保持不变；2023 从头至尾保持数值封存。不因本文存在而授予实验年份的新读取权限。

## 0. 背景与问题

先读 [仓库规则](../AGENTS.md)、[实验索引](experiment_logs/README.md)、[E-v2 原计划](DATASET_V2_PLAN_E_D42_D53.md)、[D5.0–D5.3 终版报告](experiment_logs/2026-12-21_dataset_v2_cplus_方案E复核与构建报告.md)、[使用说明](DATASET_V2.md) 及 [机器表](experiment_logs/dataset_v2_plan_e_tables/)。

现有运行 20261221b 于 12-23 18:09:47 重新封存，报告交付 4d374e1，终版实现 5bc36e4，最终 READY_FOR_D5 签名 d7328640…，十年 NC_READY 原签名 c4674374…。研究端仅基于 GitHub 代码/机器表审计：1460/1460 不重复 UTC 周期与年度背景 manifest 的 ID、有效时刻和 SHA 一致；BG、ERA5、METAR、drifter 1460，ACARS 1095 ok / 10 partial_archive / 355 archive_missing，complete 1095 / without_acars 1460，缺档均与 D4 清单锚点一致；4–6 月 354 个非完整（349 个全缺）。**数据制备 PASS，封存门禁仍需补验；尚无实际 2023 泄漏或评分的证据。** 不将静态缺陷写成已经发生的数据泄漏。

| 编号 | 发现（基准代码/证据） | 风险 |
|---|---|---|
| F1 | binding.py 的 Binding.authorize/canonical/bind/open_numeric 对 prep2023 用途未检查 SEALED / OPEN；prep2023 的背景 canonical 与 manifest 仍指向旧目录 prep2023/backgrounds；真实发布目录是 prep2023/months/YYYY-MM/backgrounds。negative_tests_after_seal 以 target（真实 kind 是 era5）为目标，背景因 PathError 拒绝；未证明合法种类被权限拒绝 | 修正路径后可能允许已封存的真实 ERA5/观测路径，现有拒绝不等于授权门禁 |
| F2 | prep2023_cli.cmd_seal 只检查 summary_2023.json 存在；prep2023.seal 哈希现有文件后生成证书，不强制完整性谓词、关闭状态或失败原子性。第一次 complete=0 也生成 SEALED | 后续可能把错误汇总、缺件或未经校验的材料封存为成功 |
| F3 | cycles_2023_status.csv 中 metar_records / metar_tokens / metar_heldout 各 1460/1460 为空。metar_view.py 的现有字段为 n_records、n_tokens_context_latest、n_heldout，tables() 却取 records/tokens/heldout | 不为零观测，但缺失覆盖/密度/留出站计数证据 |
| F4（轻量一并加固） | NC_status.json 在重载验证前暂写 NC_READY + reload_pending；load_nc_stats 未拒绝 pending，cmd_prep 仅检查 status。D5.2 的统计/签名已终态通过，未来代码仍应拒绝临时状态 | 避免中断或并发过程中误用暂定 NC_READY |

基准参考：源码 src/offgrid_da/dataset_v2/plan_e/{binding.py,prep2023.py,prep2023_cli.py,loader.py,stats_freeze.py}，METAR src/offgrid_da/dataset_v1/metar_view.py；公开小表 SEALED.json、summary_2023.json、cycles_2023_status.csv、backgrounds_manifest_2023.json、negative_tests_after_seal.json。原报告统计回归 420/0/1（43 deselected），现有负测试数量与类型须从机器表重新枚举，新报告不得把 PathError/非法 kind 的拒绝当成正确年份权限拒绝。

## 1. 执行与资源边界

- 开工查 git status -sb / HEAD / origin / git fetch origin / tmux ls / 用户服务 / GPU / 磁盘 / 设备标记，核对 GitHub 本计划 SHA 后安全快进。保留用户本地 AGENTS.md 未提交修改，禁止硬重置、强推、覆盖他人工作。仅改本任务文件；发现其他任务或分支分叉时独立 worktree，不能并行运行原 supervisor。
- 运行根仍 20261221b，现有 SEALED、superseded seal、旧小表、NC_READY、120 个月清单、原始数据及 V1.0.1 冻结树只读保留。D5.3b 使用独立子目录 closeout_d53b/<run_id>/ 保存基准证书/元数据哈希、候选新表、测试与审计证据；不删 SEALED、不开 OPEN、不调用原 prep2023 自动制作链。不得通过临时移除旧封存来生成新封存。
- 允许读取 2023 已存在的 JSON/CSV/manifest/日志中的结构、日历、计数、SHA、路径、源状态；对制品路径只做 stat 与标记/清单对账，**无 2023 NPZ、NetCDF、parquet、BUFR 数值打开、解码、哈希重读原始大件或重新生成观测视图**。保留已有制品 SHA；报告点明不是重新校验原始数据内容。元数据中若有误差/新息等禁读字段，不读取、不导出；不访问真实封存数据来验证绕过路径。若需要新增真实数值/字节读取才能解决，停止并向研究端申请新授权。
- 合成/临时夹具允许自由读写，不与真实运行根、冻结缓存或真实输入挂载混用。为重签按 E-v2 现有规则可核验 120 月 2008–2017 NC 已发布背景的既有签名及结构（必要的 NC 文件完整性回验、不计算新误差/统计）；不重新计算冻结统计或任何模型前向。
- 新外部下载 0 B（Git 同步不计科学数据下载）；不启动 AIFS/GPU 推断、训练、解码。先 CPU 单测，回归如需仓库原 GPU 小测试，最多 1 张 GPU（物理 2 或 3）、总额 ≤0.5 GPU·h；只在空闲且钉 UUID/索引后启动，否则 CPU 覆盖并列未跑原因。全部预算并入账本且不重置 E-v2 总额；新增 HDD ≤1 GiB（特指日志/夹具/元数据，不复制原始大件），NVMe 0，最多 4 CPU worker、单路重 I/O、MemoryHigh ≤48 GiB（防页缓存 oomd），长任务一律 tmux、有唯一锁和 STOP、失败 ≤3 次；预期主要为代码与小表复核，不应产生新的数值计算作业。即将超限就安全停止。
- 研究端负责本计划/独立复核，服务器端负责实现、运行记录、证据、报告和索引。先提交预注册（基准 SHA、样本、访问范围、测试预期、资源上限），再运行新增验证。任何修正均应先提交测试并复现旧缺陷，后验证修复；不要用真钱包式“通过的退出码”替代语义判据。

## 2. D5.3b-A ｜只读快照及旧缺陷的合成复现

1. 记录工作树、本地和 origin/main SHA、当前代码版本、release/NC_READY/SEALED 文件的内容和哈希、现存 OPEN/锁及 supervisor 状态；所有真实 2023 数值入口保持关闭。对已有负测试逐项分类：合法 kind/非法 kind、权限拒绝/路径失败/缺件、是否验证“打开前拒绝”，按实际机器表计数，不改原件。
2. 用已发布 1460 行 CSV 对比可信 UTC 日历、backgrounds_manifest 与 subsets；每相位 365，ID/时间/SHA 逐条一致，完整/非完整、缺档分类与月/季度汇总一致；打印三列为空的计数；核验当前 seal 中列明的小表文件 SHA（只读取/校验元数据、不得打开真实数值制品）。如原表哈希不符，先 BLOCKED，不直接覆盖修正。
3. 仅在合成根再现 F1–F4：创建合法路径的 mock ERA5/观测/背景文件及境况正确的 manifest，opener/read_bytes/NetCDF/NPZ 调用全部替换为 spy（被调用即断言失败），证明旧代码至少一条真实类型访问未被权限门禁阻断；模拟 complete=0 / summary 存在却被旧 seal 接受；以正确 V1 metadata schema 复现缺计数；模拟 reload_pending 的 NC_READY。严禁在真实 2023 上试探。
4. 输出 baseline_audit.json/csv、old_behavior_synthetic.json、冻结证据清单/哈希、资源/访问记录。若基准 2023 材料对账不一致，停止；仅代码问题可按 B 修复。

## 3. D5.3b-B ｜统一授权门禁和封存事务

### B1. 访问边界：权限拒绝必须先于路径/IO

- 在 Binding 的唯一权限入口中，若角色 primary_test：seal 已存在则一律拒绝当前 E-v2 prep2023 的数值/字节访问；未封存也要求真实、有效、对应当前运行根、活跃持有者的临时授权，且用途/制品/时间依赖白名单均合法。授权只是制备许可，不能进入评分。OPEN 不存在、过期、持有进程死亡、当前根签名不符、已封存而 OPEN 存在等均拒绝。普通 metadata 仅可取清单等结构元数据，不授予 numeric read。当前无任何合法评分用途。
- 在 canonical / bind / open_numeric / read_bytes_checked（Bound 可被旧调用持有或传入）及其他可直接访问制品的实际入口复用该检查，防止先取得 Bound、后封存仍读入；不要在失效后继续通过缓存路径/打开器。检查读取时代码/角色/用途；不得仅在 CLI 层检查或依赖不存在的路径保护。直接可调用的 prep2023 物化/解码/视图子入口也须要求同一有效制备许可；纯元数据检修单列狭窄入口，不授予数值访问权限。
- 修正合法 2023 canonical 及 load_published_manifests：按月份定位 prep2023/months/YYYY-MM/backgrounds 与实际年度、月度已发布 manifest，统一解析 NPZ 文件名与 SHA，禁止旧目录 fallback、调用方自行指定路径、未发布/不匹配 SHA、路径逃逸。此修复仅用合成夹具验证“未封存且真正授权期间的正确绑定”，真实 SEALED 不开放。
- 审计所有真实 kind（era5, background, metar_view, aircraft_view, drifter_view, frame, frame_dependency, nnja_raw, metar_partition；枚举 PURPOSES 的实际名称及 loader_nc），负测试必须以合法 kind、合法 2023 ID（首周期、末周期和跨月代表）、现存合成文件及正确 manifest 为条件；验证 PermissionError/RoleError 等专用权限错误和 opener 次数 0。非法 kind、畸形 ID、路径失败另列独立类型测试，不能代替封存门禁。已合法获取但后来撤销的 Bound、假 OPEN、封存前后并发/锁以及跨年依赖同样必测。
- NC 正例仍只使用 2008–2017；拒绝 reload_pending 或 reload_ok 不为真、统计 SHA 不一致、年度分区不符、无终态冻结证明等状态。若需要 fresh-process reload 自检，设计私有 staging/验证入口，仅验证自身合成或 NC 允许的数据，不把临时 NC_READY 公布为可训练。既有 120 月与统计哈希保持不变；不重跑冻结统计。所有正常 loader 公开只接受终态，测试重载失败、崩溃、伪标记及成功终态。

### B2. 封存证书必须是受验证、不可静默覆盖的结果

- 封存前 assert 唯一锁、无 OPEN（含 stale）、当前运行根/设备/签名合法、NC_READY 真正终态、可信日历 + 年度/月度清单证据、材料完整性、来源/故障状态和小表 SHA。完整性谓词见 §5；输入文件仅存在不是 PASS。缺失/重复/错时刻/伪造状态/空 SHA/显式错误/摘要和明细矛盾/源缺档被传输错误掩盖，均硬失败，不能写新有效 seal。
- 旧 seal 已经存在，普通 seal2023 不得覆写、重复签发或删除；新增 **metadata-only corrective closeout** 入口，默认 dry-run，绑定旧 SEALED SHA、本计划 commit、修复代码 SHA、当前 release 与 NC_READY、候选 metadata table SHA、回归及负测试证据；严禁创建/删除 OPEN 或打开数值。该入口只应用本次授权的 F3 元数据更正与证书证据补充。
- 在 closeout 子目录生成候选表、证书及证据，校验后保存原始 SEALED 和所有旧表的字节级副本及 SHA（包含第一次 superseded seal），使用原子切换/版本指针发布经过验证的后继证书；**任何时刻原有效 SEALED 都存在并继续拒绝读取**。不要为了写新表或重签临时解除封存。若发布过程中崩溃，旧封存仍阻断；恢复时识别版本/签名一致性，不能用新表配旧证书宣布成功。若当前架构不能安全原子切换多文件，保留旧根完全不变，发布版本化后继 manifest + 原子 CURRENT 指针并明示唯一有效版本；旧 SEALED 始终作为关闭守卫。重新执行必须幂等，旧链可追溯。
- 新证书至少绑定 E-v1/E-v2/D5.3b 计划 SHA、真实代码 commit 与 run-code SHA、最终 release signature、NC_READY 与唯一日历 SHA、1460 状态明细/子集/全部月季相位表、年度/月度背景 manifest、ERA5 identity、METAR/NNJA manifest/下载与解码 summary 的元数据 SHA、负测试/回归与前序 seal SHA。仅已有可复核元数据，缺失证据不伪造。报告中区分“原制品 SHA 不变/metadata 修正/证书后继”及两个时间戳，不声称重新制作数值数据。
- 复用既有 require_ready / reissue 规则。如果流水线代码签名变化，重跑规定离线回归并按既有放行规程校验 120 月；数值校准/验证阈值和证据 SHA 必须保持不变，禁止重跑 D4 数值实验；保存原释放链、将本次理由精确记录。NC_READY 对旧 release 的绑定需显式追溯后继签名与统计/文件不变，不能简单抹掉旧签名或重估。任何签名冲突无法证明一致则停止，不重复触发构建 supervisor。

## 4. D5.3b-C ｜修正 METAR 元数据状态表（只用 manifest）

- 从现有 V1 METAR manifest 的 cycles_detail 读取 valid/status/n_records/n_tokens_context_latest/n_heldout 等已生成的计数与可用 SHA。按可信 1460 UTC 日历做一对一 join，显式规范 naive/aware UTC，检查重复、未知日期、缺失、单位/非负整数，不能按行号或顺序猜测。
- 检查原 1460 行状态表，把 metar_records ← n_records，metar_tokens ← n_tokens_context_latest（表头/说明注明 context latest-per-station-variable 的具体语义，并不假称 H6 全时序 token 数），metar_heldout ← n_heldout（报告数而非留出站数）。确认 n_heldout ≤ n_records、counts 与 manifest 一致；零是合法计数，空值是缺证据，不能混同。
- cached rows 若仅有 status 而无计数，优先找现有已保存 metadata/manifest/station 计数表，**不得重新打开真实 NPZ 读 funnel，也不得重建视图、算新息或用估算填零**。若仍缺计数，明确缺失 ID/原因，D5.3b 阻断并交研究端裁定新的元数据读取权限。只用既有完整元数据时应达到 1460/1460 各列非空。
- 以原状态表为基准只更正这三列及其字段语义/审计字段，其他科学信息、日期、来源状态、观测策略、ERA5 参考、背景 SHA 不变。不调用原 tables()（它会打开观测视图读取 funnel）；另用纯 CSV/JSON 小表重构并独立 recompute 汇总、子集、月/季/相位计数。输出 original_vs_corrected_diff、field_mapping.json、join_audit.json、修正后 CSV 与 counts，对比证明没有改变样本选择。原表原样留档。
- 边界：实际 2023 观测合同 METAR H6、ACARS、drifter；(t−6h,t] / receipt≤t+30min；complete=1095，complete_without_acars=1460，non_complete=365；部分与全缺须分别计数。不能把仅 METAR 缺字段误解为数据缺失或重新筛选天气。

## 5. D5.3b-D ｜独立验收、重新签发证书与交付

先运行新的专项合成测试（F1–F4 所有覆盖），再离线回归。不得使用 sealed 年真实数值作为测试 fixture。现有真实根上的权限验证仅限“入口预检查”，用拦截实际 opener 的 guard；若未在读前拒绝，测试立即 FAIL；禁止为了证明漏洞真正打开文件。逐项列出实际合法 kind/phase/授权状态/预期错误/实际错误/opener 调用数；不能只输出总通过数。

| 验收项 | 通过条件 |
|---|---|
| 访问硬门槛 | 所有合法 2023 数值/字节入口在 SEALED、无有效 OPEN 或过期授权时均为权限拒绝，任何 opener/数值读次数=0；合法合成未封存制备态正例能够通过对应的白名单/实际目录/manifest；metadata 专用入口无数值权限；NC 正例与 2018+/未知年份负例、pending NC_READY 拒绝通过 |
| 可信日历与背景 | 1460/1460 个 ID 精确一致、不重复/不缺失、每 UTC 相位365；逐条年度/月份清单 ID、有效时间、SHA 对账（已有制品只 stat，不重新读取真实 2023 数值或重哈希大型数据）；ERA5 identity contract_ok、格点/层序/年份身份记录不变 |
| 材料状态 | BG/ERA5/METAR/drifter 各1460，ACARS 1095 ok/10 partial/355 fully missing，完整1095、无 ACARS 完整1460、非完整365、4–6 月全缺349/非完整354、D4 anchor true；传输/解码故障0。摘要/子集/月季相位互相对账；传播 SHA、完整性与路径证据一致 |
| METAR | 三列各1460/1460 由已有元数据精确回填、合法整数，join 1:1；无虚构/补零、未改非计数字段和原始制品；若缺元数据未授权，明确 BLOCKED |
| 封存防错与证书链 | 合成 complete=0、错误摘要、缺表、错误 SHA、重复 ID、活动/过期 OPEN、错误 root、上下代证书不匹配、半途写失败/重试都不能产生有效后继 seal；旧封存与 superseded 保留、全程关闭，候选修复版 metadata-only 验收成功后才签署原子后继证书 |
| 回归及签名 | 专项全过，离线回归 0 failed；明确 pass/skip/deselected 及理由（设备守卫跳过不算通过）；原 D4 阈值与数值证据 SHA、NC 120 月及 stats/weights 签名不变，按原规则重签且完整追溯 |
| 资源和科学边界 | 2023 数值/评分/新息/模型输出/排序、2024–25 读取、外部科学数据下载、背景/观测重建、训练/推断均为0；GPU≤0.5h（仅允许旧回归小测试）、HDD 新增≤1GiB、NVMe=0，审计账本/访问日志对账。D6 未启动 |

**裁决：** 所有硬门槛 PASS → D5.3b_CLOSEOUT_PASS（仅工程验收，不是新的 READY_FOR_D6 或评分授权）；保留现有 2023 封存。任一失败 → D5.3b_BLOCKED，旧有效封存仍保留，提交失败/已完成证据并等待研究端。不得降低阈值、替换日期、修改 anchor、绕过已有许可或自动启动 D6。若原有真实 artifact 哈希来自历史发布记录，应如实声明本轮只复核 metadata，不能将其说成重新验证了真实文件字节。

### 交付物

- 预注册/代码/测试记录、访问门禁矩阵、合成旧缺陷复现与新验收、NC 状态机回归、原封存和现有小表快照/sha，closeout metadata diff、corrected counts、seal successor/machine summary、release/NC_READY 继承证据、资源账本和日志。
- 在 docs/experiment_logs/ 新增 YYYY-MM-DD_dataset_v2_cplus_D53b_封存收尾报告.md（报告日期取真实日期；注明运行起止），小表放既有 dataset_v2_plan_e_tables/ 的独立 d53b 子目录，避免覆盖旧终版证据。更新唯一索引和 DATASET_V2.md，原 D5.3 报告只加简短更正指引且保留历史描述；EXPERIMENT_REGISTRY 按现有结构记录裁决。报告注明执行代码 SHA、实际 plan SHA、run id、签名、通过/拒绝的精确分母、证据路径、复现命令、未验证项及“不启动 D6”。
- 按 AGENTS.md 审核 diff，仅提交任务文件、保留 AGENTS.md 的用户改动；安全 push 到 origin/main（分叉时独立分支并交接，不 force）。推送后核对远端交付 SHA 和文件，向研究端交接实验 ID、阶段/状态、负责端、计划/代码/交付 SHA、最终 seal SHA 与前序链、资源与访问证明、结论/限制。失败亦提交已完成证据，不继续到新阶段。

**下一步**：研究端独立复核 D5.3b_CLOSEOUT_PASS 后另行裁定 D6/Research Report V2 R0–R1。当前授权止于此。
