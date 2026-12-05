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
# 然后：§3 落盘（可选：环境/数据放别的盘）→ §4 环境 → §5 数据（按需）→ §8 验证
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
在本机 `uv pip freeze` 对比时会差 1 行，属预期）。两个测试依赖本机数据，见 §8。

环境、数据与权重可以放到别的盘。仓库只认下面的路径，把它们做成指向数据盘目录的符号链接即可，
所有脚本和本文的命令都不用改（新机就是这么做的，见记录"12-05 补记三"）：

| 仓库内路径 | 内容 |
|---|---|
| `outputs/` | 搬运集权重与指标、今后所有实验输出与缓存（整个目录；git 不跟踪其中任何文件） |
| `.venv`、`experiments/archesweather-reproduction/geoarches`、`experiments/aifs-background/v1.1/.venv` | 三个环境 |
| `experiments/archesweather-reproduction/data`、`experiments/aifs-background/data` | era5_240；AIFS 输入与背景 |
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
| 根环境 | torch 2.13.0+cu130 | 2.6.0+cu124 | 其余按 pyproject 解析（numpy 2.5.5、xarray 2026.12.0、zarr 3.4.2、pandas 3.1.2） |
| geoarches | 补丁后的 lock 原样：torch 2.13.0+cu130、torchvision 0.28.0 | `uv sync` 后用 pip 降级到 2.5.1+cu124 | 除 torch/torchvision/sympy/triton 与 12 个随 2.5.1 残留的 cu12 运行库外，其余与旧机冻结同版本（含 swanlab 0.10.3，由补丁后的 lock 自带） |
| AIFS-1.1 | torch 2.8.0+cu128 + 官方 flash-attn 2.8.3.post2 | torch 2.4.1 + flash-attn 2.6.3（cu123） | 141 个包与旧机冻结同版本，0 个移除；triton 随 torch 3.0.0→3.4.0 |

### 4.0 根环境
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.13.0          # PyPI 默认即 CUDA 13.0 构建；驱动需 ≥ 580
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"   # 应含 sm_120
```
Ada 显卡（RTX 4090 一类）把第二行换成旧机写法：
`--index-url https://download.pytorch.org/whl/cu124 torch==2.6.0`。

### 4.1 geoarches（现为 era5-2023 准备所需；ArchesWeather 背景再生已归档）
ArchesWeather 背景生成器（`generate_arches_backgrounds.py` / `generate_full_state_backgrounds.py`）import
`geoarches.dataloaders` 并校验 geoarches 的提交与补丁摘要——这条用途自 2026-12-06 起归档（§5.2）。
仍然需要这个环境的只有 `prepare_era5_2023_arco.py`（§5.1 的 2023 分片）与传统 DA 的运行脚本（已归档）。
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

## 5. 数据重备（按需，顺序即依赖序）

> **2026-12-06 起暂缓，待 res025 决定**：以下 §5.1 / §5.5 / §5.6 服务于 1.5° 的 AIFS 线。若项目转到 0.25°
> （可行性调研与试点见 `experiment_logs/2026-12-06_res025_可行性调研与试点_记录.md`），1.5° 的 era5_240
> 不再需要，AIFS 输入链也要改为 0.25° 输出；决定前不要启动本节的大批量下载。

| 步 | 内容 | 规模 | 旧机实测 |
|---|---|---:|---|
| 5.1 | era5_240 参考场 | 复现 DA 结果只需 2017–2023：28 片、约 91 GB；全量 104 片 337 GB 仅重训 ArchesWeather 时需要 | 日志未记耗时 |
| 5.2 | ArchesWeather 背景（T2M 三族 + 全状态两族） | 60 GB | **已归档（2026-12-06），不再生成**；旧机实测 T2M < 20 分钟、全状态约 80 分钟 |
| 5.3 | METAR 观测缓存（da_06 线的预热） | 22 GB | **已归档**；da_12 线的观测缓存由数据集懒加载自建，不需要这一步 |
| 5.4 | DA 采样缓存（da_06 线） | 11 GB | **已归档**；同上 |
| 5.5 | AIFS 输入 | 282 GB/年 × 5 | 12 workers 约 312 时次/时 → 约 4.7 小时/年 |
| 5.6 | AIFS 背景与组装 | 60 GB + 45 GB 硬链接 | 约 583 时次/时 → 约 2.5 小时/年 |

**下载前的预检**（§4.0 的根环境建好之后做）。三个数据源都在 Google Cloud Storage 上，
而它的 era5 是按 0.6 MiB 的小块存储的，用单个文件测速说明不了问题；按项目自己的读取方式量：

```bash
df -h ~ | tail -1                                    # 复现全部 DA 结果（不含 AIFS 线）估算约 190 GB，另加 venv 约 17 GB
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
.venv/bin/python - <<'EOF'
import time, xarray as xr
url = "gs://weatherbench2/datasets/era5/1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
ds = xr.open_zarr(url, storage_options={"token": "anon"}, chunks=None)
t = time.time(); a = ds["2m_temperature"].isel(time=slice(0, 365 * 4)).load(); dt = time.time() - t
print(f"{a.nbytes / 2**20:.0f} MiB in {dt:.1f} s = {a.nbytes / 2**20 / dt:.1f} MiB/s")
EOF
```

旧机这段读出 162 MiB，用时 26 秒，即 6.2 MiB/s（单线程；准备脚本是 4 个进程并发，会更快）。
新机的数字若低一个量级，era5 首批 91 GB 就要从几小时变成两天左右，这时应考虑从旧机直接传数据，
而不是重新下载。显卡决定 torch 版本（§4）：Blackwell 按 §4 各节的新机写法，Ada 显卡按各节保留的旧机写法。

新机 2026-12-05 实测：同一段单进程 **9.4 / 14.5 MiB/s**（两次；zarr 3 的异步分块读取约 10 个并发请求，
单连接只有 0.3–0.5 MiB/s 但并发线性扩展），4 个独立进程 **29.9 MiB/s**，ARCO-ERA5 桶单进程 **38 MiB/s**
——不劣于旧机，era5 直接下载（28 片约 91 GB，按 4 进程估算约 1 小时）。ARCO 的时间轴前 350,617 个条目是
1900–1939 的占位（全 NaN），要用 `.sel(time=…)` 或按真实起点（1940-01-01T01）读取，不要 `isel(time=slice(0, …))`。

### 5.1 era5_240（WeatherBench2 公共 zarr）
```bash
cd experiments/archesweather-reproduction/scripts
# 第一批：复现全部 DA 结果只需要这些（2017–2023，28 片、约 91 GB）
../../.venv/bin/python prepare_era5_1998_2020.py --years 2017-2020
../../.venv/bin/python prepare_era5_2021_2022.py
# 2023：WB2 只有到 2023-01-10 的分片，全年需从 ARCO v3 保守重网格
../geoarches/.venv/bin/python prepare_era5_2023_arco.py --validate-2022
../geoarches/.venv/bin/python prepare_era5_2023_arco.py --make-2023     # 裸跑会静默空转，必须带 flag
# 仅当要从头重训 ArchesWeather：再补 1998–2016（已有的分片会校验后跳过）
../../.venv/bin/python prepare_era5_1998_2020.py
```
- **为什么只要 2017–2023**：背景生成器按 `domain='all'` 使用目录里现存的分片。2026-12-05 实测：
  只给 2017–2023 的 28 片时，从 2017 年底到 2023 年底 6 个起报时刻的模型输入（每个 476 万个数值）
  与给全部 104 片时逐位相同。1998–2016 只在重训 ArchesWeather 时用到；2017 年是为了
  2018-01-01T00 那个背景的初值（起报于 2017-12-31）。
- 对账：`data/era5_240/prepare_*_report.json` 与入库快照
  `experiments/archesweather-reproduction/data_manifests/era5_240/` 逐片比较字节数与状态。
- **约定**：该数据是面积平均（conservative）约定。一切与它对比或喂给 DA 的场必须同约定
  （AIFS 侧已内置 N320→0.25°→7×7 盒平均，勿改回线性；2023 脚本即一阶保守重网格）。

### 5.2 ArchesWeather 背景（需 §4.1、§5.1、冻结包）——已归档，仅作复现配方

> **2026-12-06 起不再需要**：ArchesWeather 线整线归档（`experiment_logs/2026-12-06_ArchesWeather线_归档记录.md`），
> 延续线只有 AIFS。下面的命令保留为复现配方；只有要重跑 P2 基线（`bg_t2m_val_2021`）或传统 DA 时才按此生成。
> 随之不再做的还有：`migration_check_backgrounds.py`（新机预期退出码 2）与依赖训练期背景的三项测试（已标记 skip）。

```bash
cd experiments/archesweather-reproduction
G=$PWD/geoarches/.venv/bin/python; export PYTHONPATH=$PWD/geoarches CUDA_VISIBLE_DEVICES=0
$G ../../scripts/generate_arches_backgrounds.py --start 2018-01-01T00 --end 2021-01-01T00 --output ../../outputs/bg_t2m_train_2018_2020 --device cuda:0
$G ../../scripts/generate_arches_backgrounds.py --start 2021-01-01T00 --end 2022-01-01T00 --output ../../outputs/bg_t2m_val_2021  --device cuda:0
$G ../../scripts/generate_arches_backgrounds.py --start 2022-01-01T00 --end 2023-01-01T00 --output ../../outputs/bg_t2m_test_2022 --device cuda:0
$G ../../scripts/generate_full_state_backgrounds.py --output ../../outputs/single_da_05_input82_ablation/backgrounds        # 默认 2018-01-01 → 2022-01-01
$G ../../scripts/generate_full_state_backgrounds.py --start 2022-01-01T00 --end 2023-01-01T00 --output ../../outputs/fullstate_backgrounds_test_2022
cd ../.. && .venv/bin/python scripts/migration_check_backgrounds.py     # 逐位对账，见下
```
（前三条为 T2M，后两条为全状态 82 通道；命令形式于 2026-12-03 冒烟验证。年初头两个时次的
初值在上一年的 12-31，era5 分片要连带前一年。）
- 目录从空开始，**不要**把存档的清单副本放回去当 `manifest.json`（§2）；同一目录续跑期间不要
  改动生成器脚本——它的 sha256 记在清单头里，改动后续跑会被拒绝。
- 包装脚本 `generate_arches_val_test.py` 把输出写到 `arches_backgrounds_*`（现为符号链接）
  并钉死 GPU 3，新机上直接用上面的生成器命令。
- 搬运集里的两个符号链接 `arches_backgrounds_{train_2018_2020,val_2021} -> bg_t2m_*` 此时自动生效。
- **逐位对账**：两个生成器在旧机上逐位可复现（TF32 关闭；12-03 冒烟重生成 5 个文件、
  现存 14,608 个文件，均与清单摘要一致）。同型号 GPU（RTX 4090）+ 冻结环境下，
  `migration_check_backgrounds.py` 应报五个家族全部 `identical`（它比对的是全部文件摘要的
  根哈希，约 2 分钟）；GPU 型号不同时可能末位有差异（退出码 1），此时以 §8 的数值锚点为准。
  新机（Blackwell，torch 2.13.0 而非 2.5.1）属于后一种情况，预期退出码 1，不构成问题。

### 5.3 METAR 观测缓存（WeatherBench2 公共 parquet）——已归档（da_06 线）

> da_12 线**不需要**这一步：它的观测缓存由 `MultivarMetarDataset` 在首次运行时从 WB2 懒加载自建
> （`outputs/metar_multivar_cache/<token_signature>/` 与内容寻址的 `outputs/cache/`）。以下为 da_06 线的旧流程。

```bash
.venv/bin/python scripts/prepare_multivar_metar.py
```
实证过的依赖顺序：① §5.2 的背景已存在（否则 `cache must already be complete`）；
② `da_sample_cache` 已预热：`.venv/bin/python scripts/warmup_da_cache.py --workers 8`
（从 WB2 拉参考与观测，写 `outputs/cache`）。

### 5.5 AIFS 输入（ARCO-ERA5 v3 → zstd-7 分片）
```bash
cd experiments/aifs-background
../../.venv/bin/python prepare_aifs_inputs.py --year 2021 --workers 12     # 2018–2022 逐年，断点安全
```
跨年头的背景需要上一年 12-31 12Z/18Z 两个输入，须链接进下一年目录
（`train_year_prep.sh` 的 `link_prev_tails`）；2020 是闰年（1464 片）。

### 5.6 AIFS 背景 → P2 配对验收 → 组装
```bash
CUDA_VISIBLE_DEVICES=0 ANEMOI_INFERENCE_NUM_CHUNKS=32 v1.1/.venv/bin/python run_aifs_background.py \
  --inputs data/aifs_inputs/2021 --out data/bg_aifs_2021
../../.venv/bin/python eval_p2_paired82.py          # 权威口径；写入 p2_paired82/（入库文件，数字应不变）
../../.venv/bin/python ../../scripts/assemble_aifs_backgrounds.py   # 硬链接组装 + 新清单，complete 须为 true
```
- `run_aifs_background.py` 曾用一个 ArchesWeather 全状态背景 npz 当网格参照（`REF_NPZ`）。ArchesWeather 线
  已归档（2026-12-06），**同日已解耦**：网格改为脚本内常量（`LATITUDE` / `LONGITUDE` / `PRESSURES`），与原生成器
  写入 npz 的表达式逐字相同、逐位等价（见归档记录 §5）。
- `train_year_prep.sh` 的 P2 验收门只读**已入库**的 `p2_paired82/results.json` 与 `p2_final.log` 的 `P2 FINAL DONE`
  标记（两者都在搬运集），`verify_smoke_rmse` 只对 ERA5 1.5° 参考与绝对阈值判定——不需要任何 ArchesWeather
  数据文件；其门的依赖只剩 era5_240 分片。重放前读脚本头部注释。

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
| era5_240 | 约 13 GB/年；复现 DA 结果 2017–2023 共 28 片约 91 GB；全量 26 年 337 GB |
| ArchesWeather T2M 背景（三个家族）| 2.7 GB |
| ArchesWeather 全状态背景（2018–2021 + 2022 测试）| 45 GB + 12 GB |
| METAR 观测缓存 | 22 GB |
| DA 采样缓存 | 11 GB |
| AIFS 输入 | 282 GB/年 |
| AIFS 背景 | 12 GB/年（组装进 da_12 时是硬链接，不另占空间）|
| 三个 venv | 约 17 GB |
| **复现全部 DA 结果（不含 AIFS 线）** | **约 190 GB（估算）** |
| **全量** | **2.05 TB** |

AIFS 背景本身只有 60 GB，但再生它要先下载 1.4 TB 输入。若新机到 GCS 的带宽有限，
把 `experiments/aifs-background/data/bg_aifs_*` 随迁比重新抽取省约 36 小时（5 年 ×
4.7 小时下载 + 2.5 小时推理）。

## 8. 验证清单

1. `git log -1` 与旧机最后一个提交一致；`git status` 干净（方式 C 解包后输出 `UNPACKED`，
   并给出搬运集打包时的提交）。
2. `sha256sum outputs/forecast_freeze/archesweather_250k_20261031/checkpoint.ckpt`
   = `267641ee1f0512a6ef38e4b0ccd7167b6fe64d7f1fbb5a199dd675a6b0c3d230`。
3. `.venv/bin/python scripts/migration_check_evidence.py`：`LOST = 0`
   （可再生类别在数据重备前显示为未解析，属预期）。
4. `pytest -q`：**预期 181 通过、3 跳过**。那三项（`test_single_cycle_training.py` 两项、
   `test_single_cycle_resume.py` 一项）读 ArchesWeather T2M 训练背景，该线 2026-12-06 归档后已标记 skip，
   不再有待它们"回来"的时点。个别测试会读 WeatherBench2 云端并在 `outputs/cache/` 写缓存。
   （新机实测：归档前 181 过 3 败，3 败均为 `FileNotFoundError: …/bg_t2m_train_2018_2020/manifest.json`；
   归档后 181 过 3 跳过，53 秒。）
5. ArchesWeather 背景逐位对账（`migration_check_backgrounds.py`）：**已归档**。新机上该脚本预期退出码 2
   （五个家族缺失），不再作为验证项；§5.2 的命令只作复现配方。
6. 环境重建后：`OUT=docs/env_freeze/<机器> scripts/migration_env_freeze.sh`，与
   `docs/env_freeze/2026-12-05_blackwell/`（新机）或顶层三份（旧机）逐行 diff，应无差异
   （`-e file://…` 一行会随仓库路径变化，属预期）。
7. 数值锚点（T2M RMSE，单位 K；来自 `docs/experiment_logs/README.md`）：

| 锚点 | 数值 |
|---|---|
| P2 全年配对（1458 时次）| AIFS 0.42977 vs ArchesWeather 0.44139 |
| da_12，2021 全年，DA s42 / s43 | 0.375869 / 0.376055（NC 0.377711 / 0.377732；背景 0.42981）|
| da_09，2021 全年，DA s42 / s43 | 0.434938 / 0.435161（背景 0.441409）|
| da_12，2022 每日 00Z（365 周期），DA s42 / s43 | 0.348967 / 0.349200（背景 0.408175）|
| step7 观测边际 Δ，2022 / 2021 | 0.002337 / 0.002419 |
| step8 留出站 G，2022 | 0.00953 |

读取已随迁权重做前向的评估应复现到上表小数位；背景若非逐位一致（不同 GPU 型号），
数字预期数值等价（差异在浮点尾数量级），按 4 位小数对账。AIFS 背景则总是数值等价而非逐位一致。
