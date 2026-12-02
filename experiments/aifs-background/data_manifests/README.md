# AIFS 数据溯源清单（入库快照）

- `aifs_inputs_<year>_meta.json`：`prepare_aifs_inputs.py` 为每个年份写的元数据
  （ARCO 来源、布局、90 通道清单）。
- `bg_aifs_*_manifest.json`：`run_aifs_background.py` 为每个背景目录写的清单
  （checkpoint sha256、输入目录、重网格约定、82 通道名）。

原件位于不入库的 `data/` 下，在 2026-12-03 迁移前清理中随数据删除；此处保留快照。
新机器重备后应满足：checkpoint sha256 = `6acedcd2baee0e4a9ac6e8a9193b594247305801a26932aca5a3dee49ac3da8c`、
通道顺序一致、时次数一致。逐文件 sha256 的权威参照是搬运集内的
`outputs/single_da_12_aifs_background/backgrounds/manifest.json`（5844 条）。
