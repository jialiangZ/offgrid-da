# research_v2_r2_forecast_value ｜ R2.0 预注册记录（48 周期 AIFS +6h 预报价值先导）

- **实验 ID**：`research_v2_r2_forecast_value`（Research V2 R2）
- **阶段 / 状态**：`R2_PREREGISTERED`（2026-12-27；UTC run id **`20261227T075200Z`**，本地记录 15:53:51 CST）
- **计划**：[`docs/RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md`](../RESEARCH_V2_R2_FORECAST_VALUE_PILOT_PLAN.md) @ `d9dbce3`（索引 `a2a72a1`；内容 sha256 `0a3b4458e36c47e223cf11c0e45dcfa0121c6547097fdcbbb01d331362f054cb`；基准 `b495a19`，计划/索引/基准均为 HEAD 祖先）
- **候选清单**：`docs/experiment_logs/research_v2_r1b_fix_tables/s43_confirmation/p3/candidate_manifest.json` @ `27407e7`，文件 sha256 `c5085ad38712734e08ad984d1769057c5d2190da3af8a44cc6b4991803fca8fc`（决定 sha256 `a5a3c280…`，`R1BFIX_DUAL_DEV_PASS`）
- **运行根（独立 HDD realpath）**：`/home/user/hdd/jialiang/offgrid-da/data/research_v2_r2_forecast_value/20261227T075200Z/`（逻辑 `outputs/research_v2_r2_forecast_value/20261227T075200Z/`）
- **协议 / 锁 / 表**：`protocol.json` sha256 `63aebd4a9ceb2f86327dfad5c078ee9f98e9f6f406bcbe47d1b9e0b2b545f131`；`input_lock.json` sha256 `8dfbf54eaf3e163e0a4604db83e4f563db06802a73acba68f829ee7a70dbf143`；`table48.csv` sha256 `b3ff306cdcf38406ec98a9ed01f78cb7417c9da069d142ba79e9a5d1aea21531`；`preregistration.json` sha256 `233b7bddc2d9e380aa3b89d8734724d620676d033297057ac37b1240fc08b7b6`；代码签名 `531bef527f64dab86edf25b61262649282289174f3d5c81ada731c263128c21b`
- **小表副本**：[`research_v2_r2_forecast_value_tables/prereg/`](research_v2_r2_forecast_value_tables/prereg/)（`MANIFEST.json` 含全部 SHA；不含权重/气象原件/目标数值）

## 1. 锁定的 cohort 与臂

- **48 个固定 2021 周期**：2021 每月 5 日 00/06/12/18Z（12 个日期簇 × 4 相位；四季各 3 簇），逐周期 `t−12h`/`t−6h` 历史输入帧、`t` 原生背景、`t+6h` 验证时刻；所有时间在 2021。固定诊断子集（4 周期，不增加 cohort）：`20210105T00Z`、`20210405T00Z`、`20210705T00Z`、`20211005T00Z`。
- **7 主臂**：`BG`（AIFS 当前帧 B(t) 未改）、`NC42/NC43`（B+U(xc_s−xb)）、`META42/META43`（B+U(xmeta_s−xb)）、`REAL42/REAL43`（B+U(xreal_s−xb)）；双种子冻结候选：NC = A0_s42 `8bfdb03a…` / A0_s43 `5aa38cd5…`，META = `d10edc7b…` / `d0ee72ad…`，REAL = REAL_s42_fix `37be17c8…` / REAL_s43_fix `36100b80…`；观测统计内容 sha `f17ca2d6…` / `6e33609d…`（文件 sha `fa524635…` / `55860c3c…`）。
- **原生写回**：`state_prev = ARCO(t−6) N320 原生帧`；`state_cur = B(t) + U(δ_arm)`，U 为显式周期经度坐标 1.5°→0.25°→N320，只改 82 个投影通道的当前帧；8 个非投影预报输入、常量、t−6 帧逐位不变。每臂两次同状态独立推理（replicate=1 主评分，replicate=2 敏感性/score-noise）；每周期 BG 零写回（逐位零路径）与新进程 BG restart 控制。
- **AIFS-single-1.1**：契约 `configs/forecast/aifs_single_1_1_6h_contract.json`（文件 sha `c88b171a0cf3caef7d6771c6a8ae2117d3c1d7f9ac01d68668b9f6f2315ac58a`）；checkpoint sha `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`（`input_lock.json.aifs_checkpoint`，993,937,386 bytes）；constants sha `0cf82666…`；N320、BF16 autocast、chunks=32；weight matrices（0.25°→N320 / N320→0.25° linear）sha `7b6bbe37…` / `fd804ec5…`。
- **E-v2 阈值**：`thresholds_e2.json` 文件 sha `3cb53359…`，内容 sha `1422a6bcad6552da859829be958322168d56eafa854c74d0ec626a258ed25a7e`；控制场差按 R0 E-v2 四主阈值 + max 报警核对，不放宽。

## 2. 输入 / 权限锁与数值读取

- 对 60 个唯一 2021 ARCO 输入帧（t−12/t−6；11.57 GiB）流式 SHA-256 锁定（`input_lock.json.frames`；无逐帧历史 SHA，来源限制已注明）；48 个归档 V1 背景（与 V1 清单 sha 一致）、144 个 V1.0.1 context 视图（METAR/ACARS/Drifter，与已发布清单 sha 一致）、常量、AIFS checkpoint、候选权重/obs stats、冻结静态/十年统计、S43 逐周期评分记录均锁定 SHA。
- 4 个 2021 ERA5 分片 SHA 只读继承 R1b-fix 账本并做 stat 绑定（`…/research_v2_r1b_fix/20261227T021518Z/b1/era5_shard_shas.json`），R2.0 未打开 ERA5；**numeric decoder 调用 0、target/observation 数值解码 0**（仅流式文件字节哈希；`no_decode_guard` 对 `np.load`/`xarray.open_dataset` 计数为 0）。
- **新 `R2Binding` 白名单**：`r2_da_context`（background/METAR/ACARS/Drifter views + 冻结候选/静态/统计）、`r2_forecast_context`（background/frame t−12/frame t−6/constants/AIFS checkpoint + 阈值）、`r2_eval_target`（background + ERA5(t)/ERA5(t+6)）、`r2_metadata`；2022/2023/2024+ 仅凭 ID 在任何日历/路径/IO 前拒绝，非 48 周期/错 purpose/错 kind/错 offset 同样先拒绝；target 仅评分进程可读，不进入 DA/AIFS worker。
- 候选清单/锚点核验全部通过（`candidates.json`）；冻结静态/十年统计 SHA 核验通过（`frozen_references` 均 true）；旧 R1b / D5 / 2023 封存件只读未改；本轮不重训、不进入 FVL/DIO、不读 2022/2023、不循环同化。

## 3. 预注册统计与裁决（R2.3 用）

- 七项物理 RMSE：Z500、T850、T2M、WS10（逐格点 `sqrt(u²+v²)` 自身速度 SSE）、MSLP、Q700、WV850（`sqrt((SSE_u+SSE_v)/D)` 无 0.5）；J 辅助；float64 cos-lat 池化 SSE、单一共同分母、先池化后开方；lead0 归档/原生分别报告，lead6 对 ERA5(t+6)。
- 共享 **12 日期簇** 季节分层 bootstrap：DJF/MAM/JJA/SON 各 3 簇，每季有放回抽 3 簇（保留 4 相位），5,000 次，RNG `20261223`；每次先按 seed 池化 SSE 再开方算 gain，最后等权平均两 seed（不拼接）。
- 主判据 +6h T2M：REAL vs META、REAL vs NC 联合主点增益均 ≥0.10%，95% CI 下界 > 该比较 η*；两 seed 与两 replicate 方向均正；无留日敏感性明显翻转；无未决保护风险。η = max_{r,s∈{1,2}}|G(ref^r,new^s)−G(1,1)|；另报 BG 零写回/新进程 restart 相对 BG repeat1 扰动，η* = 二者最大。保护诊断相对同 seed NC（地表 T2M/U10/V10/MSLP >0.5%、海洋 06/18Z U/V10 >1%、七指标或 10 组 >1%、同变量 ≥3 相邻层 >1%、w1000 异常、未解释 native 失真）。
- 裁决枚举：`R2_PILOT_POSITIVE` / `R2_PILOT_NEGATIVE` / `R2_PILOT_INCONCLUSIVE` / `R2_BLOCKED`（工程/权限/身份/路径/模型/重网格/有限性/预算/48 全量或门禁失败）。新增预算 **≤4 GPU·h = 14,400 GPU·s**（独立账本）；仅空闲物理 GPU 2/3，最多 2 独立单卡队列；HDD 新增峰 ≤20 GiB；无 NVMe/外部科学下载。

## 4. 提交前状态与偏差

- 首次预注册尝试（run `20261227T074855Z`）在写入前因工程校验把 E-v2 阈值 JSON 的内容 sha 当成文件 sha 而 `BLOCKED_PREREG`（未打开任何数值/target，未运行任何模型）；修正为文件 sha 锁定 + 内容 sha 单独记录后以新 run `20261227T075200Z` 重新预注册；旧 run 保留为失败记录（HDD 独立目录），未用于本轮数值。
- 本记录与代码/测试/账本映射在 R2.0 提交推送；下一步 R2.1 真实 GPU 路径诊断。
