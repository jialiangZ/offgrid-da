# 迁移指南（2026-12-03 第二版）

把仓库迁到另一台机器：**只带代码、文档和不可再生的训练产物**；凡能由公开数据源 + 入库脚本
重建的数据一律丢弃，在新机器上按本文重建。

- 首版 2026-11-13（git `3de54b6`）。本版按 12-03 的复核重写：首版之后新增了
  `single_da_12`（AIFS 背景 DA）、`traditional_da_v1`、step6–8 三条线，可再生数据从
  0.65 TB 长到 2.05 TB；首版的搬运清单不认识这些新线，§4.5/§6 还留着已撤回的
  0.3513 锚点（见索引 2026-11-15 行）。
- 本文的规模数字来自 12-03 本机的 `scripts/migration_keep_set.sh --plan` 与迁移演练，
  耗时数字来自保留的运行日志；逐项出处见
  [`experiment_logs/2026-12-03_迁移前复核与清理_记录.md`](experiment_logs/2026-12-03_迁移前复核与清理_记录.md)。
- 2026-12-05 在新机上第三次修订：§3 由"sed 替换绝对路径"改为"脚本自行解析仓库根"，并记下
  环境、数据、权重经符号链接放到数据盘的布局与四个注意事项；新机实测与两次事故见同一记录的
  "12-05 补记三"。
- 同日第四次修订：新机是 RTX PRO 6000 Blackwell（sm_120），§4 按三个环境在新机上的实测重写
  （torch 2.13.0 / 2.13.0 / 2.8.0+cu128，只有 torch 一族偏离旧机冻结），§5 预检、§5.2 对账、§8 清单
  相应更新；冻结文件分 `docs/env_freeze/`（旧机）与 `docs/env_freeze/2026-12-05_blackwell/`（新机）。
  依据见同一记录的"12-05 补记四"。
- 2026-12-06 第五次修订：ArchesWeather 线整线归档（AIFS 已验证更优），§4.1、§5.2–5.4、§6、§8 中为它
  准备的步骤改为"已归档 / 仅复现配方"，迁移的必做数据只剩 era5_240 1.5°（AIFS 线的参考）与 AIFS
  输入/背景；见 `experiment_logs/2026-12-06_ArchesWeather线_归档记录.md`。
- 2026-12-11 第六次修订：用户决定留在 1.5°、先备数据不训练。§5 改为用 `scripts/prepare_data_1p5.sh` 重备，
  并更正第五次修订的一处结论——必做数据还有 ArchesWeather **T2M 两族**（train/val）、legacy 采样缓存与 METAR
  token：da_12 的数据集以它们为索引；`bg_t2m_test_2022` 与全状态两族仍不必重生成。同时记下新机的三条约束
  （ARCO 打开方式的内存、长任务的启动方式、1 Gbps 出口）。依据见
  `experiment_logs/2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md` 与
  `experiment_logs/2026-12-11_1p5数据重备_运行记录.md`。

## 0. 一页流程

旧机（全部提交已推送之后）：

```bash
scripts/migration_keep_set.sh --plan                 # 搬运集 / 待删集规模 + 全部一致性断言
.venv/bin/python scripts/migration_check_evidence.py # 文档引用的证据无一遗漏（LOST 必须为 0）
scripts/migration_keep_set.sh --apply /path/to/新克隆  # 方式 A：灌入一份新克隆并逐文件 sha256 校验
scripts/migration_keep_set.sh --purge --yes          # 最后一步：删除本机的可再生数据（2.05 TB）
```

新机：

```bash
git clone https://github.com/jialiangZ/offgrid-da.git && cd offgrid-da
#   方式 A：旧机可达 —— 把旧机上已 --apply 并 VERIFIED 的那份克隆拷过来
#   方式 B：旧机已 --purge —— 把整个仓库目录拷过来（不要带根目录 .venv）
#   方式 C：只能访问 GitHub —— 见下，从私有 Release 取搬运集（不需要 root，也不需要 gh）
bash scripts/migration_release.sh fetch ~/keep-set    # 没设置令牌时会提示粘贴：粘贴后回车，不回显
bash scripts/migration_release.sh unpack ~/keep-set
# 然后：§3 落盘（可选：环境/数据放别的盘）→ §4 环境 → §5 数据（scripts/prepare_data_1p5.sh launch）→ §8 验证
```

只 `git clone` 拿不到训练权重、冻结包和任何实验结果（它们都不入库），也复评不了任何已有
数字；`clone` 加上搬运集才是完整的"拉代码 → 取搬运集 → 下载数据 → 复评"。

## 1. 三类东西

| 类别 | 规模 | 去向 |
|---|---|---|
| git 跟踪 | 339+ 个文件，约 40 MB | `git clone` |
| 搬运集（不入库、不可再生）| 16,798 项，7.64 GB | §2 |
| 可再生数据 | 51 个条目，2.05 TB | 丢弃，新机按 §5 重建 |

"可再生"的判据：能由公开数据源（WeatherBench2、ARCO-ERA5、HuggingFace）+ 入库脚本重建。
不可再生的只有**训练产物及其证据链**：训练权重、指标、报告、运行日志、归一化统计。

## 2. 搬运集

规则的唯一事实来源是 `scripts/migration_keep.rules`；`outputs/` 下未被该文件排除的一切都随迁。

| 内容 | 规模 | 说明 |
|---|---:|---|
| `outputs/forecast_freeze/archesweather_250k_20261031/` | 1.0 GB | 自含冻结包；`checkpoint.ckpt` sha256 = `267641ee1f05…` |
| `outputs/single_da_12_aifs_background/`（不含 `backgrounds/`）| 3.3 GB | DA / NC × s42 / s43 的 trial 与 formal 权重、`result.json`、`validation.jsonl`、`normalization.json` |
| `outputs/single_da_11_multiscale/`、`single_da_09_*`、`single_da_08_*` 及其余 single_da 系列 | 约 2.2 GB | 各线训练权重与指标（`08` 的权重被 cycling_full82_02 冻结引用）|
| `outputs/cycling_*`、`step2`–`step8`、`obs_diagnostics_2021`、`report_single_da_20261102` | 约 1.5 GB | 评估指标、逐时次记录、脚本生成的报告、图表 |
| `outputs/traditional_da_v1/` | 0.2 GB / 15,290 文件 | 3D-Var / LETKF 调参与评估产物 |
| `outputs/normalization/`、`data_audit/`、`forecast_contract/` | < 30 MB | 归一化统计、审计与契约校验记录 |
| `outputs/` 各处的 `*.log` | 23 个根目录日志 + 各实验目录内日志 | 训练 / 评估日志（被 `*.log` 忽略，但索引将其列为证据）|
| `experiments/**/*.log` | 17 个 | AIFS 链与 era5 准备的运行日志 |
| `outputs/arches_backgrounds_{train_2018_2020,val_2021}` | 2 个符号链接 | 指向 `bg_t2m_*` 的别名，消费方依赖；随迁但数据再生前是悬空链接 |

工具在复制或删除前断言：搬运集中没有任何文件位于待删条目内；15 个指名资产与 `outputs/` 下
全部 57 个训练权重都在搬运集内；`--apply` 结束时逐文件比对 sha256 并报告 `VERIFIED`。

**搬运集不在 git 里，有三种带法：**

| 方式 | 适用 | 做法 | 校验 |
|---|---|---|---|
| A | 新机能连到旧机 | 旧机对新克隆跑 `migration_keep_set.sh --apply`，再把这份克隆拷过去 | `VERIFIED`（逐文件 sha256）|
| B | 旧机已执行 `--purge` | 直接拷整个仓库目录（不带根目录 `.venv`）| 无；先在旧机跑 `migration_check_evidence.py` |
| C | 新机只能访问 GitHub | `bash scripts/migration_release.sh fetch PARTS_DIR`：有已登录的 gh 就用 gh，否则用 `curl` + 令牌（没设置 `GH_TOKEN` 时提示粘贴）| `fetch` 核对 `SHA256SUMS`；`unpack` 逐文件比对 `MANIFEST.sha256` 与 `SYMLINKS.txt`。附件在私有仓库 `jialiangZ/offgrid-da-keep-set` 的最新 Release（标签 `keep-set-<提交短哈希>`）|

方式 C 已于 2026-12-03 端到端验证（Release `keep-set-96798ed9d588`，5 卷共 6.11 GB）：从 GitHub
下载、校验、在全新克隆里解包，再与源端逐文件比对，16,796 个文件与 2 个符号链接全部一致。
2026-12-05 增加了不依赖 gh 的取法（令牌 + curl），同样端到端验证过。

方式 C 的附件由旧机的 `scripts/migration_release.sh pack OUT_DIR` 生成：若干个**各自独立**的
`*.partNN.tar.gz`（每卷小于 2 GB，GitHub 单个附件上限）加 `MANIFEST.sha256`、`SYMLINKS.txt`、
`SHA256SUMS`。某一卷下载坏了只需重下那一卷。打包前须提交并推送（分卷按 HEAD 命名）。

**方式 C 不需要 root，也不需要 gh。**`fetch` 有已登录的 gh 就用 gh，否则只用 `curl` 和一个令牌：

1. 在浏览器里建令牌：GitHub → Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate new token。Repository access 选 Only select repositories →
   `jialiangZ/offgrid-da-keep-set`；Permissions → Repository permissions → Contents → Read-only；
   有效期按迁移需要设（例如 7 天）。
2. 新机上运行 `fetch`：没有设置 `GH_TOKEN` 时它会提示粘贴令牌（不回显）。令牌只存在于该进程
   内，不进 shell 历史。完事在 GitHub 上删掉令牌。**不要把令牌粘到命令行上**——那既不会生效
   （`GH_TOKEN` 没被赋值），又会留在 shell 历史里。
3. 下载中断就重跑同一条命令：未完成的分卷续传，已完整的跳过。约 6 GB，旧机实测 4 分钟。

令牌只发给 `api.github.com`，分卷从它返回的签名地址取。`github.com/…/releases/download/…` 那类
网页地址对私有仓库一律 404，不要手工拼。令牌无效或无权时 `fetch` 会在几秒内报错退出。
（本机验证用的是 gh 登录得到的令牌；细粒度令牌的最小权限按 GitHub 文档是 Contents 只读，
没有实测。不确定时用经典令牌勾 `repo` 范围也可以。）解包之后 `~/keep-set` 可以删。

分卷目录放在 home 下，不要放 `/tmp`：有的机器 `/tmp` 是内存盘，或者会被定期清理，6 GB 的下载
可能中途失败或重启后消失。

**不留在原位的东西——背景家族的 `manifest.json`**：三个背景生成器都按"清单里有的时次 = 文件
已存在"续跑，全状态版还比对清单头的 `generator_sha256` 与脚本自身摘要。清单在、数据文件不在时，
再生会在第一步失败（`resume file failed checksum` / `Cannot mix generation implementations or
schemas`）。所以这些目录**整目录清空**，清单进 git 存档：

- `experiments/archesweather-reproduction/data_manifests/backgrounds/`：5 个 ArchesWeather 家族
  清单的指纹（清单头、文件数、全部文件摘要的根哈希），再生后用于逐位对账（§5.2）；
- `experiments/aifs-background/data_manifests/`：AIFS 输入元数据与各年背景清单（小文件为原样
  副本，带逐文件摘要的为摘要），以及组装清单的摘要（AIFS 背景跨次运行不逐位可复现，
  逐文件摘要不是再生目标）。

## 3. 仓库根与数据落盘

代码不再写死任何绝对路径。原先写死 `/home/jlzhang/Documents/offgrid-da` 的 21 个文件（AIFS 链脚本与
3 个 Python、era5 准备脚本 2 个、`scripts/` 下 9 个历史脚本、2 个测试）自 2026-12-05 起由脚本自己
解析仓库根：Python 用 `Path(__file__).resolve().parents[N]`，shell 用
`"$(dirname -- "${BASH_SOURCE[0]}")"`，与仓库其余脚本一直以来的写法一致。克隆到任何路径都可以直接
运行，首版/第二版的 sed 替换步骤作废。仍含绝对路径的只有 `docs/`、`experiments/*/data_manifests/`
与 `docs/env_freeze/*.txt`，那是历史记录的内容，不要改（`geoarches.txt` 的 `-e file://…` 一行因此
在本机 `uv pip freeze` 对比时会差 1 行，属预期）。**例外是冻结包**：`outputs/forecast_freeze/archesweather_250k_20261031/`
的 `config.yaml`（三处）与 `manifest.json`（三处）里也写着旧机路径；它们的 sha256 被校验、不能改文件，
`generate_arches_backgrounds.py` 在加载后把 `config.yaml` 的路径在内存里改写到当前仓库根（2026-12-11，
起因是 `t2m` 阶段因此在 `norm_stats_path` 上 `FileNotFoundError`）。两个测试依赖本机数据，见 §8。

环境、数据与权重可以放到别的盘。仓库只认下面的路径，把它们做成指向数据盘目录的符号链接即可，
所有脚本和本文的命令都不用改（新机就是这么做的，见记录"12-05 补记三"）：

| 仓库内路径 | 内容 |
|---|---|
| `outputs/` | 搬运集权重与指标、今后所有实验输出与缓存（整个目录；git 不跟踪其中任何文件） |
| `.venv`、`experiments/archesweather-reproduction/geoarches`、`experiments/aifs-background/v1.1/.venv` | 三个环境 |
| `experiments/archesweather-reproduction/data`、`experiments/aifs-background/data` | era5_240；AIFS 输入与背景（2026-12-11 起指向 HDD 阵列，见表下说明） |
| `experiments/aifs-background/v1.1/aifs-single-mse-1.1.ckpt` | AIFS 权重（单个文件链接） |

四个注意事项（都是新机上实测的）：

1. 这些路径都在 `.gitignore` 里，但带斜杠的规则（`outputs/`、`.venv/`）**不匹配符号链接**，7 个
   链接会显示为未跟踪。在本机 `.git/info/exclude` 里不带斜杠地再列一遍（不入库），否则
   `git add -A` 会把链接本身提交进去。
2. 链接要指向**已存在**的目录：`uv venv .venv`、`uv pip install --python .venv/bin/python`、
   `git clone … geoarches` 都能直接穿过链接写入，悬空链接则报 "File exists"。
3. `assemble_aifs_backgrounds.py` 用 `os.link` 硬链接组装且没有跨文件系统的回退，
   `experiments/aifs-background/data/` 必须与 `outputs/` 在同一块盘上。
4. shell 脚本按 `BASH_SOURCE[0]` 定位，通过符号链接调用脚本本身（如 `~/bin/x.sh → 仓库/…`）
   会解析到链接所在目录；按仓库内路径调用即可。

**2026-12-11 起，数据落 HDD 阵列**（用户要求：下载类数据不占 SSD，且任何资源都不要一次占满）。两个 `data`
链接改指 `/home/user/hdd/jialiang/offgrid-da/data/{arches,aifs}`（`/dev/sda`，29 TB 硬件 RAID 阵列，实测顺序写
约 1.5 GB/s）。另有三个链接指到其内：

| 仓库内路径 | 指向 |
|---|---|
| `outputs/bg_t2m_train_2018_2020`、`outputs/bg_t2m_val_2021` | `/home/user/hdd/jialiang/offgrid-da/data/arches/bg_t2m_*` |
| `outputs/single_da_12_aifs_background/backgrounds` | `/home/user/hdd/jialiang/offgrid-da/data/aifs/assembled_single_da_12` |

这三个用绝对路径：`outputs/` 本身是指向 SSD 的符号链接，其内的相对链接会按物理位置解析而悬空（2026-12-11 实测）。

组装集与各年背景因此仍在同一个文件系统上，上面第 3 条的硬链接约束照旧成立。采样与 token 缓存
（`outputs/da_sample_cache`、`metar_multivar_cache`、`cache`）体量小、训练时随机读，留在 SSD。这些链接的
目标目录要先建好再建链接（第 2 条）；`experiments/aifs-background/data/aifs_inputs_smoke`（硬链接的探针分片）
与背景同盘，硬链接同样成立。

## 4. 环境

全程不需要 root。`uv` 装到用户目录：`curl -LsSf https://astral.sh/uv/install.sh | sh`，之后把
`~/.local/bin` 加进 PATH；系统自带的 Python 版本不够时，`uv venv --python 3.12` 会自动下载一个。
建议把 uv 缓存放到数据盘的用户级目录（缓存的 wheel 与 venv 在同一文件系统时才会硬链接而不是复制；新机实测
约 2.3 GB 的 torch 及 CUDA 运行库 38 秒装完）。用 uv 自己的配置文件持久化，不依赖 shell：
`~/.config/uv/uv.toml` 写一行 `cache-dir = "/home/user/ssd/jialiang/uv-cache"`（新机已这样配置；
`uv cache dir` 可核对，`UV_CACHE_DIR` 环境变量可临时覆盖）。

三个环境的**实际包版本**有两套冻结：顶层 `docs/env_freeze/{root,aifs_v1.1,geoarches}.txt` 是旧机
（RTX 4090，2026-12-03）的，保留作证据；`docs/env_freeze/2026-12-05_blackwell/` 是新机（RTX PRO 6000
Blackwell，驱动 580.196）的。重建后用 `OUT=docs/env_freeze/<机器> scripts/migration_env_freeze.sh`
生成一份，与之 diff。旧机的 venv 一律不迁。

**torch 版本由显卡决定。** 带 Blackwell（sm_120）内核的 torch 从 2.7.0 起且只在 cu128 及以上的构建里；
CUDA 13 的构建要驱动 ≥ 580。三个环境里只有 torch 一族偏离旧机冻结，其余包与旧机冻结相同或仅补丁号不同：

| 环境 | 新机 | 旧机（冻结） | 说明 |
|---|---|---|---|
| 根环境 | torch 2.13.0+cu130 | 2.6.0+cu124 | 其余按 pyproject 解析（numpy 2.5.5、xarray 2026.12.0、zarr 3.4.2、pandas 3.1.2）；12-11 补装 swanlab 0.10.3（及其依赖）与 h5netcdf 1.8.2 / h5py 3.16.0 |
| geoarches | 补丁后的 lock 原样：torch 2.13.0+cu130、torchvision 0.28.0 | `uv sync` 后用 pip 降级到 2.5.1+cu124 | 除 torch/torchvision/sympy/triton 与 12 个随 2.5.1 残留的 cu12 运行库外，其余与旧机冻结同版本（含 swanlab 0.10.3，由补丁后的 lock 自带） |
| AIFS-1.1 | torch 2.8.0+cu128 + 官方 flash-attn 2.8.3.post2 | torch 2.4.1 + flash-attn 2.6.3（cu123） | 141 个包与旧机冻结同版本，0 个移除；triton 随 torch 3.0.0→3.4.0 |

### 4.0 根环境
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.13.0          # PyPI 默认即 CUDA 13.0 构建；驱动需 ≥ 580
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"   # 应含 sm_120
.venv/bin/python -c "import swanlab, h5netcdf"   # 训练日志与 era5 分片的 NetCDF 写入库，见下
```
- **`swanlab` 与 `h5netcdf` 不能缺**（2026-12-11 补入 `pyproject.toml`）：`scripts/train_*.py` 无条件 `import swanlab`，
  缺了所有训练脚本都起不来；era5_240 分片旧机是用 h5netcdf（NetCDF4/HDF5）写的，只有 scipy 时 `to_netcdf` 会写成
  NetCDF3——数值相同但字节数对不上入库快照。补上 `h5netcdf==1.8.2`、`h5py==3.16.0`、`swanlab==0.10.3`（旧机冻结的版本，
  swanlab 会把 protobuf 降回 6.x）后重做，分片字节数与快照逐片相同。12-05 建的根环境缺这两组包，冻结文件已于 12-11 重出。
Ada 显卡（RTX 4090 一类）把第二行换成旧机写法：
`--index-url https://download.pytorch.org/whl/cu124 torch==2.6.0`。

### 4.1 geoarches（era5-2023 准备与 ArchesWeather T2M 两族背景所需）
ArchesWeather 背景生成器（`generate_arches_backgrounds.py` / `generate_full_state_backgrounds.py`）import
`geoarches.dataloaders` 并校验 geoarches 的提交与补丁摘要——这条用途自 2026-12-06 起归档（§5.2）。
仍然需要这个环境的是 `prepare_era5_2023_arco.py`（§5.2 的 2023 分片）、`generate_arches_backgrounds.py`
（§5.3 的 T2M 两族——da_12 的数据集依赖它们）与传统 DA 的运行脚本（已归档）。ArchesWeather 的全状态背景生成器已归档。
```bash
cd experiments/archesweather-reproduction
git clone https://github.com/INRIA/geoarches.git geoarches
cd geoarches && git checkout fb2285fc960fca4a42ae6d3cfaadabbe68318544
git apply "$(cd ../../.. && pwd -P)/outputs/forecast_freeze/archesweather_250k_20261031/geoarches_worktree.patch"
git diff --binary HEAD | sha256sum    # 须为 630acb76c488f6a5…（冻结包 manifest.json 的 geoarches.worktree_patch_sha256）
../../scripts/prepare_train_env.sh    # 从 PATH 找 uv（可用 UV= 指定）：uv sync --frozen（lock 解析到 torch 2.13.0）+ 自检
```
- 补丁会改 geoarches 的 `pyproject.toml` 与 `uv.lock`（加 swanlab 等），`--frozen` 装的是补丁后的 lock。
- `geoarches` 若是符号链接到数据盘（§3），`git apply` 的相对路径按**物理** cwd 解析会找不到文件，
  所以上面用绝对路径。
- 旧机在 sync 之后把 torch 降级到 2.5.1+cu124，为的是与 ArchesWeather-250k 训练环境同版本以争取逐位一致。
  Blackwell 没有 cu124 内核，这一步现为 opt-in，仅 Ada 显卡使用：
  `GEOARCHES_TORCH124=1 ../../scripts/prepare_train_env.sh`。
- 自检应打印 `2.13.0+cu130 cuda 13.0 devices 4 sm_120 [...]` 与 `SwanLab 0.10.3 SwanLabLogger`；脚本会断言
  当前显卡的 sm 架构在 torch 的架构列表里。

### 4.2 AIFS-1.1（仅 AIFS 线需要）
```bash
cd experiments/aifs-background/v1.1
curl -L -o aifs-single-mse-1.1.ckpt "https://huggingface.co/ecmwf/aifs-single-1.1/resolve/main/aifs-single-mse-1.1.ckpt"
sha256sum aifs-single-mse-1.1.ckpt   # 6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c
cd .. && uv venv v1.1/.venv --python 3.12
uv pip install --python v1.1/.venv --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -r ../../docs/env_freeze/2026-12-05_blackwell/aifs_v1.1.txt
```
整份冻结文件可直接当安装输入（2026-12-05 对空 venv 做过解析验证：158 个包）。Ada 显卡仍用旧机写法
（torch 2.4.1 + `flash_attn-2.6.3+cu123torch2.4` wheel，见本节的 git 历史）。

- **flash-attn 是硬依赖，不能省、也不能换成 PyTorch 自带的 SDPA**：anemoi-inference 0.6.3 加载的是整个
  pickle 化的模型对象，注意力层把 `flash_attn.flash_attn_func` 存成了属性——没有这个包 checkpoint 无法
  反序列化（`ModuleNotFoundError`），注意力实现也烤在对象里，`patch_metadata` 改配置实测无效。官方预编译
  wheel 只覆盖到 torch 2.8（`+cu12torch2.8`），其 `setup.py` 默认架构列表 `80;90;100;120`，实测在 sm_120 上
  前向/反向正常，所以 AIFS 环境停在 torch 2.8.0+cu128（torch 2.8 的 wheel 自带 CUDA 12.8 运行库，驱动 ≥ 570 即可）。
- 模型以 `flash_attention` 训练（模型卡注明）。新机实测：真实 checkpoint 反序列化、模型构建（16 个
  `FlashAttentionWrapper`）、bf16 与 fp32 的 6h 前向全部有限；峰值显存 19.9 GiB，约 2.2 s/步。
- 必须用 `v1.1/.venv`（anemoi-models 0.9.x 无法加载 1.1 的 pickle）；
  `ANEMOI_INFERENCE_NUM_CHUNKS=32`（默认不分块）；需 ≥21 GiB 空闲的整卡——本机是共用的，`pick_gpu.py`
  的空闲显存检查要保留（2026-12-05 曾有其他用户同时占满 4 卡）。
- `experiments/aifs-background/uv.lock` 固定的是外层 AIFS-2.0 环境，只有历史的 wave 探针使用，可不建。

## 5. 数据重备（`scripts/prepare_data_1p5.sh`，2026-12-11 起）

> 12-06 版把本节标为"暂缓，待 res025 决定"，并认为必做数据只剩 era5_240 与 AIFS 输入/背景。用户 2026-12-10
> 决定留在 1.5°、先备数据不训练。重备启动时发现 da_12 的**数据集**还依赖 ArchesWeather T2M 两族与由它们建立的
> 采样缓存（[`experiment_logs/2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md`](experiment_logs/2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md)），
> 本节据此重写。运行状态与结果见
> [`experiment_logs/2026-12-11_1p5数据重备_运行记录.md`](experiment_logs/2026-12-11_1p5数据重备_运行记录.md)。

### 5.0 一条命令

```bash
scripts/prepare_data_1p5.sh launch          # 作为 systemd 用户服务启动全部阶段（推荐）
scripts/prepare_data_1p5.sh status           # 各阶段标记、各类数据的片数、服务内存、driver.log 末尾
scripts/prepare_data_1p5.sh stop             # 停止；再次 launch 时各阶段从 .done 标记续跑
scripts/prepare_data_1p5.sh era5_core t2m    # 只重跑指定阶段（在当前 shell 里）
```

- 日志、阶段标记与对账报告全部在 `outputs/data_rebuild_1p5/`；`exit.code` 为 `0` 表示全部阶段通过，`143` 表示被 `stop`。
  服务名 `offgrid-data-prep-1p5`：`systemctl --user status offgrid-data-prep-1p5`。
- 每个阶段幂等：底层脚本都按"已存在且校验通过的分片跳过"续跑，阶段通过后写 `<阶段>.done`。
- **不要重跑 `experiments/aifs-background/train_year_prep.sh`**：它是旧机 P3 链的历史证据，检查的是 `/home`（本机根盘
  只有 595 GB，低于它 1500 GB 的门槛），往 `train_year_prep.log` 等**旧证据日志**追加内容，并假设 2021 年尾背景已存在。
  `gen_train_backgrounds_B.sh`、`prep_2022_chain.sh` 同理（它们把 GPU 钉在旧机的编号上、写旧日志）。
- **不要从 VS Code 隧道的终端里直接起长任务**，用 `launch`（§5.7）。

### 5.1 阶段与必做数据

| 阶段 | 数据 | 规模 | 谁在用 | 旧机对应 |
|---|---|---|---|---|
| `era5_core` | era5_240 2017–2022（24 片，WB2 保守 1.5°） | 约 83 GB | 参考/目标场（`run_full_update_v1.Data`、`TestYearDataset`）、T2M 背景的输入、冒烟验收门 | §5.1 |
| `era5_2023` | era5_240 2023（4 片，ARCO 一阶保守重网格） | 约 14 GB | 2023 时段的参考场 | §5.1 |
| `t2m` | ArchesWeather T2M 背景：`outputs/bg_t2m_train_2018_2020`（4384）+ `bg_t2m_val_2021`（1460） | 约 2.2 GB | **da_12 数据集的索引、站点成员与 legacy 采样缓存**（见复核记录） | §5.2（12-06 版误标为"已归档"） |
| `aifs_inputs` | AIFS 输入 `data/aifs_inputs/{2018..2022}`（2020 为闰年 1464 片）加跨年尾各 2 片 | 约 1.41 TB | AIFS 背景的输入 | §5.5 |
| `aifs_bg` | AIFS 背景 `data/bg_aifs_train_{2018,2019,2020}`、`bg_aifs_2021`、`bg_aifs_2022`；组装进 `outputs/single_da_12_aifs_background/backgrounds/`（硬链接 5844 个）；2022 评估清单 | 约 60 GB | da_12 的背景 | §5.6 |
| `legacy_cache` | legacy 采样缓存 `outputs/da_sample_cache/<signature>/arches_*.pt`（train 4384 + val 1460） | 约 11 GB | da_12 训练与 2021/2022 评估（`FullStateInputDataset` 要求它完整） | §5.4（对 da_12 同样必做） |
| `tokens` | METAR 五变量 token `outputs/metar_multivar_cache/<token_signature>/`（train 4384 / val 1460 / 2022 1460）；原始逐小时 parquet 落在 `outputs/cache/` | 约 20 GB | da_12 训练与评估的观测 token（原为首次运行时懒加载，这里提前预热） | §5.3 |

不在范围内（已归档，仍不必重生成）：`bg_t2m_test_2022`、ArchesWeather 全状态两族（`single_da_05_input82_ablation/backgrounds`、
`fullstate_backgrounds_test_2022`）、da_06 线的 `prepare_multivar_metar.py`。`migration_check_backgrounds.py` 因此仍预期
退出码 2（缺三族），它对 T2M 两族的对账结果写在 `driver.log` 里。

依赖顺序：`era5_core` → `t2m` → `aifs_smoke`（门）→ `aifs_bg`；`t2m` → `legacy_cache` → `tokens`（还需组装集与 2022 清单）。
`aifs_inputs` 与 `era5_core` 之后的各阶段并行，`aifs_bg` 输入齐一年做一年。

### 5.2 era5_240
- **为什么是 2017–2023**：T2M 背景生成器按 `domain='all'` 使用目录里现存的分片；只给 2017–2023 的 28 片时，6 个起报时刻的
  模型输入与给全部 104 片时逐位相同（2026-12-05 实测）。2017 年是为了 2018-01-01T00 那个背景的初值（起报于 2017-12-31）。
  1998–2016 只在重训 ArchesWeather 时才需要（`prepare_era5_1998_2020.py` 不带 `--years`）。
- 2023：WB2 只有到 2023-01-10 的分片，全年从 ARCO v3 一阶保守重网格；脚本先对 2022 的 WB2 分片验证（`--validate-2022 4`），
  驱动让 4 片并行（旧机串行共 11.6 小时），最后不带 `--hour` 再跑一遍得到汇总报告。每个"天·片"从 ARCO 取 10 个分块、
  约 614 MiB（高空变量的分块带全部 37 层，只要 13 层也得整块取，属固有开销）；4 片并行在 50 MiB/s 下全年实测 5.7 小时。
  读取处必须写 `snap = snap.chunk().load()`：不赋值的话 `load()` 作用于临时对象，后面逐变量的 `.values` 会把分块再取一遍
  （2026-12-12 出过，流量和时间都翻倍）。
- 对账：`data/era5_240/prepare_*_report.json` 与入库快照 `data_manifests/era5_240/` 逐片比较字节数与状态
  （`rebuild_1p5_check.py`）；字节数不同的分片改为对云端 zarr 逐值比较。
- **约定**：该数据是面积平均（conservative）约定。一切与它对比或喂给 DA 的场必须同约定
  （AIFS 侧已内置 N320→0.25°→7×7 盒平均，勿改回线性；2023 脚本即一阶保守重网格）。

### 5.3 ArchesWeather T2M 两族（`t2m`）——必做
12-06 版把 §5.2 整体标为"已归档，不再生成"，对这两族是错的：`LazyArchesDataset` 以
`outputs/arches_backgrounds_{train_2018_2020,val_2021}/manifest.json` 为索引并逐个检查 npz 存在，legacy 采样缓存由它读出；
缺它们时 `MultivarMetarDataset`（da_12 训练与 2021/2022 评估都构造它）直接抛 `FileNotFoundError`。驱动用与旧机相同的两条命令：

```bash
G=experiments/archesweather-reproduction/geoarches/.venv/bin/python
PYTHONPATH=experiments/archesweather-reproduction/geoarches CUDA_VISIBLE_DEVICES=<空闲卡> $G scripts/generate_arches_backgrounds.py \
  --start 2018-01-01T00 --end 2021-01-01T00 --output outputs/bg_t2m_train_2018_2020 --device cuda:0
PYTHONPATH=… CUDA_VISIBLE_DEVICES=<空闲卡> $G scripts/generate_arches_backgrounds.py \
  --start 2021-01-01T00 --end 2022-01-01T00 --output outputs/bg_t2m_val_2021 --device cuda:0
```

- 目录从空开始，**不要**把存档的清单副本放回去当 `manifest.json`。清单头记的是 checkpoint / config / 统计三个
  文件的 sha256（启动时校验），不是生成器自身的摘要；生成器 2026-12-11 增加了"把冻结配置里的旧机路径在内存里改写到
  当前仓库根"一步（§3），不改任何输出格式。
- 逐位对账：`scripts/migration_check_backgrounds.py` 比对全部文件摘要的根哈希。GPU 型号不同时可能末位有差异，属预期；
  此时以数值锚点为准（val 族 1460 个背景对 era5_240 2021 的 T2M RMSE ≈ 0.4414 K，见 §8 第 7 项与 `rebuild_1p5_check.py`）。
- 搬运集里的两个符号链接 `arches_backgrounds_{train_2018_2020,val_2021} -> bg_t2m_*` 此时自动生效。

### 5.4 legacy 采样缓存与 METAR token（`legacy_cache`、`tokens`）
```bash
.venv/bin/python scripts/warmup_da_cache.py --workers 8          # train 4384 + val 1460，日志以 WARMUP COMPLETE 结束
.venv/bin/python scripts/warm_metar_tokens_da12.py --workers 16   # train / val / 2022 各周期的观测 token
```
- `warmup_da_cache.py` 读 T2M 两族、云端 WB2 的 ERA5 T2M 与 METAR，写 `outputs/da_sample_cache/<legacy signature>/`。旧机实测
  约 6000 个/小时。它属于 da_06 线的说法只对 `prepare_multivar_metar.py`（用已归档的 da_05 背景目录）成立。
- token 预热只调度、不新增逻辑：每个文件仍由 `MultivarMetarDataset.observation_sample` / `TestYearDataset.observation_sample`
  生成，worker 进程不打开 ERA5/AIFS 存储。前提：T2M 两族、legacy 缓存、组装集与 2022 评估清单都已就绪。

### 5.5 AIFS 输入（`aifs_inputs`）
```bash
cd experiments/aifs-background && ../../.venv/bin/python prepare_aifs_inputs.py --year 2021 --workers 4
```
- 跨年头的背景需要上一年 12-31 12Z/18Z 两个输入：2017 年尾由探针阶段抽好后移进 2018 目录，其余年份由驱动硬链接进下一年
  目录（在该年抽完、写 `inputs_<年>.done` 之前就链入，因为背景生成只认这个标记；2026-12-11 因链晚了出过一次
  2019 年少 1 个背景的事故）；2020 是闰年（1464 片）。`verify_shard.py` 需要一片 2021 的同季参考（`2021011500`），探针阶段一并抽取。
- **速率由限速代理统一控制**（§5.7），进程数只决定并发，驱动默认 12 个（每个进程下完一片后约有 7 秒不下载，
  见 §5.7）。不受限速时一个进程能拉到 12 MiB/s 以上，所以不要脱离驱动单独多开。
- **不要改回默认的 dask 打开方式**：`xr.open_zarr` 默认为整个约两千万分片的存储建任务图，每个进程打开就占 16.4 GiB、
  峰值 24.5 GiB，12 个进程在 220 GiB 的机器上会被 OOM 杀掉（2026-12-11 实测，见运行记录 §4）。现在用 `chunks=None`
  打开、只在选出的子集上 `.chunk()`，分片与原写法逐字节相同。

### 5.6 AIFS 背景 → 组装 → 2022 清单（`aifs_smoke`、`aifs_bg`）
```bash
cd experiments/aifs-background
CUDA_VISIBLE_DEVICES=<空闲卡> ANEMOI_INFERENCE_NUM_CHUNKS=32 v1.1/.venv/bin/python run_aifs_background.py \
  --inputs data/aifs_inputs/2021 --out data/bg_aifs_2021
../../.venv/bin/python ../../scripts/assemble_aifs_backgrounds.py          # 硬链接组装 + 新清单，complete 须为 true
../../.venv/bin/python ../../scripts/make_bg2022_manifest.py                # 2022 评估清单（82 通道顺序，complete: true）
```
- 先过冒烟门：10 个探针时次推理出 9 个背景，对 era5_240 的 T2M RMSE 均值 < 0.65 K（旧机 0.4481）；线性点采样而非盒平均
  会落到 0.65 以上（`decompose_regrid.py` 实测差约 0.2 K）。`constants_0p25` 在冒烟时取回并缓存，之后的进程不再访问网络。
- 显存：每个推理进程峰值约 20 GiB，`pick_gpu.py --min-free-mib 21000` 选卡；驱动默认 2 个进程并发（`BG_PAR`），本机单卡
  95 GiB，给其他用户留余量。
- `run_aifs_background.py` 的网格是脚本内常量（`LATITUDE / LONGITUDE / PRESSURES`，2026-12-06 解耦），不读 ArchesWeather 文件。
- `make_bg2022_manifest.py` 生成的清单才是 `eval_independent_2022_da12.py` 能读的（生成器自己写的 `channel_names` 是
  `z_50` 这类短名）。

### 5.7 新机的四条约束（2026-12-11 定）
这台机器是共用的：出口 1 Gbps、220 GiB 内存、128 核、SSD 与 HDD 阵列都有别人在用。两次把机器拖死之后
（[运行记录](experiment_logs/2026-12-11_1p5数据重备_运行记录.md) §4），重备改成每类资源都有硬上限：

1. **网络**：所有下载经本地限速代理 `scripts/rate_limit_proxy.py`（HTTP CONNECT 隧道，TLS 端到端，只按一个
   全局时间表给字节排期）。总量默认 ≤ 50 MiB/s（约链路的 2/5；2026-12-11 13:23 之前是 30），运行中改
   `outputs/data_rebuild_1p5/net_budget_mib` 即时生效；并发连接由代理的隧道上限（384）兜底。gcsfs 默认不理会 `HTTPS_PROXY`，驱动通过 `PYTHONPATH`
   上的 `scripts/data_prep_python/sitecustomize.py` 让它在 `GCSFS_TRUST_ENV=1` 时带上 `trust_env=True`——不改
   任何数据脚本和 `src/`。**不要靠"少开几个进程"限速**：实测 8 个并发连接就能在 1 秒内冲到 112 MiB/s。
2. **内存**：`launch` 起的服务带 `MemoryMax=109G`、`MemoryHigh=87G`、`MemorySwapMax=0`（全机 219 GiB 的一半；
   13:23 之前是 48G/36G）——宁可服务内的进程被 OOM 杀掉（阶段会自动续跑），也不换页拖死整机。用户级 cgroup 里只有 memory 控制器可用：`CPUQuota`、
   `IOWeight` 不起作用，所以 CPU 另想办法（下一条）。
3. **CPU**：整个服务用 `taskset -c 64-127` 绑在节点 1 的 64 个核上（全机一半，与 GPU 2/3 同节点；13:23 之前是
   120–127 这 8 个核），`Nice=15`；`DASK_NUM_WORKERS=24`（每进程）、`OMP/MKL/OPENBLAS/NUMEXPR=2`。进程数：era5
   抽取 4（`ERA5_PREP_WORKERS`）、AIFS 抽取 12、2023 分片 4 片并行、legacy 预热 4、token 预热 8、AIFS 推理 1。
   AIFS 抽取开到 12 个是因为每个进程下完一片（660 MiB）后约有 7 秒在压缩落盘、不下载：实测 2 个进程 40 MiB/s、
   4 个 44、12 个贴住 50 的上限（13:37–13:41 实测 48.0–50.0）。
4. **磁盘**：数据写 HDD 阵列（§3），一次性挪动用 `rsync --bwlimit`。网络限速后落盘速率自然 ≤ 下载速率。

代价是慢：AIFS 输入一个时次实际要从 GCS 拉 660 MiB（源分片把 37 层整块存储，远大于落盘的 200 MB），五年
约 4.7 TB；加上 era5 约 0.2 TB、2023 分片 0.5–1 TB，合计 5–6 TB。按 50 MiB/s 算约 **1.5 天**（用户同意）。2026-12-11/12 实测：经代理下行共 5.86 TiB（AIFS 输入约 4.7 TiB、2023 分片单份 0.85 TiB，其余为 era5、验证与诊断），资源上限就位后约 40 小时走完；逐阶段耗时与验收结果见运行记录 §5。
网络阶段仍然串行（era5_core → AIFS 抽取 → 2023 分片 → 缓存），只是为了让每个阶段独享同一个预算。

### 5.8 验收（`accept` 阶段）
`scripts/rebuild_1p5_check.py` 两步，任一项不过则阶段失败：
- `--phase inventory`：28 片 era5_240 的状态与字节数对入库快照（字节数不同则对云端逐值比较）；T2M 两族的样本数与旧机指纹
  （逐位一致只报告）加数值锚点；AIFS 输入的 `meta.json` 对入库副本；各年 AIFS 背景清单的 checkpoint sha256 与通道名对入库清单、
  组装集 5844 且 complete、2022 评估清单；da_12 的 `MultivarMetarDataset(train/val)` 可构造；7304 个 token 文件。
- `--phase anchors`：用随迁权重重跑 `eval_independent_2022_da12.py`（stride 4、offset 0、五臂），2021 与 2022 各 365 周期，
  与归档的 `outputs/step7_nc_gain_da12/results_{2021,2022}_o0.json` 逐通道比较（82 通道 × 5 臂 × 2 年）。输出写在
  `outputs/data_rebuild_1p5/anchor_step6_{2021,2022}/`，不覆盖历史结果。

## 6. 数据回来之后的复评入口

| 目的 | 入口 |
|---|---|
| da_12 的 2022 独立时段 / 匹配 NC / 82 通道收益 | `scripts/eval_independent_2022_da12.py`、`summarize_nc_gain_da12.py`、`summarize_channels82_da12.py` |
| 留出站实测验证与露点屏蔽 | `scripts/eval_heldout_station_da12.py`、`summarize_step8_heldout.py` |
| P3 匹配训练（重训才需要）| `experiments/aifs-background/run_p3_trial.sh`、`run_p3_formal.sh` |
| 传统 DA 对比（**已归档**，用 da_09 权重与 ArchesWeather 全状态背景） | `scripts/traditional_da/run_all_evaluation.sh` |
| 空间分层 / 脉冲响应等诊断（**已归档**，ArchesWeather 背景） | `scripts/step3_*.py` |

各实验的确切命令、时段与判读在 `docs/experiment_logs/` 对应记录里。

## 7. 磁盘预算（按需累加）

| 项 | 大小 |
|---|---:|
| git + 搬运集 | 7.7 GB |
| era5_240（§5.1 必做） | 2017–2023 共 28 片约 97 GB；全量 26 年 337 GB（仅重训 ArchesWeather 时需要） |
| ArchesWeather T2M 背景（train + val，§5.1 必做） | 约 2.2 GB |
| ArchesWeather T2M 背景（test 2022）与全状态两族 | 约 0.5 GB + 45 GB + 12 GB；**已归档，不必重生成** |
| METAR token 缓存 + 原始逐小时 parquet（§5.1 必做） | 约 20 GB（估算；da_06 线的旧缓存 22 GB 不必做） |
| legacy 采样缓存（§5.1 必做） | 约 11 GB |
| AIFS 输入 | 约 282 GB/年，2018–2022 共约 1.41 TB |
| AIFS 背景 | 约 12 GB/年，共约 60 GB（组装进 da_12 时是硬链接，不另占空间）|
| 三个 venv | 约 17 GB |
| **1.5° AIFS 线的全部数据（§5.1 的必做项）** | **约 1.6 TB** |

AIFS 背景本身只有 60 GB，但再生它要先抽取 1.4 TB 输入。旧机的抽取速率是每年约 5 小时（12 进程共约 15 MiB/s）；
新机按链路定进程数（§5.7），实测耗时见 `experiment_logs/2026-12-11_1p5数据重备_运行记录.md`。

## 8. 验证清单

1. `git log -1` 与旧机最后一个提交一致；`git status` 干净（方式 C 解包后输出 `UNPACKED`，
   并给出搬运集打包时的提交）。
2. `sha256sum outputs/forecast_freeze/archesweather_250k_20261031/checkpoint.ckpt`
   = `267641ee1f0512a6ef38e4b0ccd7167b6fe64d7f1fbb5a199dd675a6b0c3d230`。
3. `.venv/bin/python scripts/migration_check_evidence.py`：`LOST = 0`
   （可再生类别在数据重备前显示为未解析，属预期）。
4. `pytest -q`：**数据重备前预期 181 通过、3 跳过**。那三项（`test_single_cycle_training.py` 两项、
   `test_single_cycle_resume.py` 一项，后者还需要 GPU）读 ArchesWeather T2M 训练背景。2026-12-06 归档时它们被无条件
   跳过；2026-12-11 起改为按数据是否在场条件跳过——T2M 两族是 da_12 数据集的依赖（§5.3），由 `t2m` 阶段重生成后
   这三项自动恢复。个别测试会读 WeatherBench2 云端并在 `outputs/cache/` 写缓存。新机实测：12-06 与 12-11（改动后、
   数据重备前）都是 181 过 3 跳过；T2M 两族回来后为 **184 通过**（12-11 05:40，77 秒）——这还需要根环境里有
   `swanlab`（§4.0），否则续训一致性那一项会以 `ModuleNotFoundError` 失败。
5. ArchesWeather 背景逐位对账（`migration_check_backgrounds.py`）：T2M 两族由 §5.3 重生成后，脚本对它们报告
   `identical` 或 `NO`（GPU 型号不同时属预期），对另外三族报告缺失（退出码 2 或 1）；结果写在
   `outputs/data_rebuild_1p5/driver.log`。不作为独立验证项，以第 7 与第 9 项的数值锚点为准。
6. 环境重建后：`OUT=docs/env_freeze/<机器> scripts/migration_env_freeze.sh`，与
   `docs/env_freeze/2026-12-05_blackwell/`（新机）或顶层三份（旧机）逐行 diff，应无差异
   （`-e file://…` 一行会随仓库路径变化，属预期）。
7. 数值锚点（T2M RMSE，单位 K；来自 `docs/experiment_logs/README.md`）：

| 锚点 | 数值 |
|---|---|
| P2 全年配对（1458 时次）| AIFS 0.42977 vs ArchesWeather 0.44139 |
| da_12，2021 全年，DA s42 / s43 | 0.375869 / 0.376055（NC 0.377711 / 0.377732；背景 0.42981）|
| da_09，2021 全年，DA s42 / s43 | 0.434938 / 0.435161（背景 0.441409）|
| da_12，2022 每日 00Z（365 周期），DA s42 / s43 | 0.348967 / 0.349200（背景 0.408175；NC 0.351507 / 0.351335）|
| da_12，2021 每日 00Z（365 周期，step7 参照） | 背景 0.409021；DA 0.347864 / 0.347986；NC 0.350391 / 0.350298 |
| step7 观测边际 Δ，2022 / 2021 | 0.002337 / 0.002419 |
| step8 留出站 G，2022 | 0.00953 |

读取已随迁权重做前向的评估应复现到上表小数位；背景若非逐位一致（不同 GPU 型号），
数字预期数值等价（差异在浮点尾数量级），按 4 位小数对账。AIFS 背景则总是数值等价而非逐位一致。

8. 数据重备：`scripts/prepare_data_1p5.sh status` 的 11 个阶段全部 `[x]`，
   `outputs/data_rebuild_1p5/exit.code` 为 `0`。
9. `outputs/data_rebuild_1p5/reconciliation.json` 的 `passed` 为 `true`；`anchors_check.json` 的两项均 `ok`——
   后者是第 7 项里 da_12 每日 00Z 两年的五个臂（背景、DA s42/s43、NC s42/s43）、82 通道逐通道的自动对账，
   由 `accept` 阶段用随迁权重的纯前向评估生成，输出在 `outputs/data_rebuild_1p5/anchor_step6_{2021,2022}/`。
