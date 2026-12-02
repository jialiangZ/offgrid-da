# era5_240 数据准备报告（入库快照）

`prepare_*.json` 是 `scripts/prepare_era5_*.py` 写在数据目录旁边的溯源报告（每片的状态、
字节数、来源 zarr）。数据目录 `data/era5_240/` 不入库且在 2026-12-03 迁移前清理中删除，
故在此保留快照，供新机器重备后逐片对账字节数与状态。再生流程见
`docs/MIGRATION_GUIDE.md` §4.1；重备会重新生成同名报告，可与本快照 diff。
