# AIFS 数据溯源清单（入库快照）

原件位于不入库的 `data/` 下，在 2026-12-03 迁移前清理中随数据**整目录删除**；
此处保留快照，供新机器重备后对账。

- `aifs_inputs_<year>_meta.json`：`prepare_aifs_inputs.py` 为每个年份写的元数据
  （ARCO 来源、布局、90 通道清单）。原样副本。
- `bg_aifs_train_2018_manifest.json` 等五个 `bg_aifs_*_manifest.json`：`run_aifs_background.py`
  为每个背景目录写的清单（checkpoint sha256、输入目录、重网格约定、82 通道名）。原样副本。
- `bg_aifs_2022_manifest_summary.json`：2022 独立时段背景清单的摘要（清单头 + 文件数 +
  原文件 sha256；逐文件摘要省略）。工作副本由 `scripts/make_bg2022_manifest.py` 生成。
- `da12_assembled_backgrounds_manifest_summary.json`：`scripts/assemble_aifs_backgrounds.py`
  组装出的 `outputs/single_da_12_aifs_background/backgrounds/manifest.json` 的摘要。

新机器重备后应满足：checkpoint sha256 =
`6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`、通道顺序一致、
时次数一致（组装集 5844 = 2018–2021，complete = true）。

注意：AIFS 背景跨次运行**不逐位可复现**（GPU 归约顺序），清单里的逐文件 sha256 是读取时的
完整性校验，不是再生目标。`run_aifs_background.py` 每次运行结束都会重写输出目录的
`manifest.json`；再生后与本目录比对 checkpoint sha256 与 `channel_names` 即可，不要把快照
放回工作目录当 `manifest.json`。
