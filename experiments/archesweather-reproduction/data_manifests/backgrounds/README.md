# ArchesWeather 背景清单存档（入库指纹）

各背景家族的 `manifest.json` 原件位于 `outputs/` 下、不入库，并在 2026-12-03 迁移前清理中
**连同数据一起删除**。这里保留的是每个家族的指纹：

- `<家族>_manifest_summary.json`：清单头（checkpoint / config / 统计量 / 生成器的 sha256、
  有效时间区间、通道与单位、`complete` 标志）、文件数、首末有效时间、原清单文件的 sha256，
  以及 `files_root_sha256` = 对全部 "`<valid_utc> <文件sha256>`" 行（清单顺序）再取一次 sha256。
  逐文件摘要本身不入库——14,608 条摘要只回答一个是/否问题。
- `bg_t2m_train_2018_2020_m2_diagnostic.json`：M2 单批过拟合诊断记录（1 KB，原样）。

| 存档文件 | 对应的工作目录（再生后）| 文件数 |
|---|---|---:|
| `bg_t2m_train_2018_2020_manifest_summary.json` | `outputs/bg_t2m_train_2018_2020` | 4,384 |
| `bg_t2m_val_2021_manifest_summary.json` | `outputs/bg_t2m_val_2021` | 1,460 |
| `bg_t2m_test_2022_manifest_summary.json` | `outputs/bg_t2m_test_2022` | 1,460 |
| `single_da_05_full82_backgrounds_manifest_summary.json` | `outputs/single_da_05_input82_ablation/backgrounds` | 5,844 |
| `fullstate_backgrounds_test_2022_manifest_summary.json` | `outputs/fullstate_backgrounds_test_2022` | 1,460 |

## 用途：再生后的逐位对账

```bash
.venv/bin/python scripts/migration_check_backgrounds.py          # 校验（新机，再生之后）
.venv/bin/python scripts/migration_check_backgrounds.py --archive # 重新归档（仅数据还在时有意义）
```

依据：两个生成器（TF32 关闭、fp32）在旧机上**逐位可复现**——2026-12-03 冒烟各重生成数个文件，
与现存文件 sha256 全部一致；同日现存 14,608 个文件与各自清单全部吻合。同型号 GPU
（RTX 4090）+ 冻结环境下，再生后校验应报五个家族全部 `identical`；GPU 型号不同时可能末位
有差异（退出码 1），此时以 `docs/MIGRATION_GUIDE.md` §8 的数值锚点为准。指纹只回答是否
逐位一致，不能定位是哪个文件不同。

## 为什么整目录删除、不把 manifest 留在原位

三个背景生成器都按"清单里有的时次 = 文件已存在"续跑，全状态版还会比对清单头里的
`generator_sha256` 与脚本自身摘要。清单在、文件不在时，再生会在第一步失败
（`resume file failed checksum` 或 `Cannot mix generation implementations or schemas`）。

AIFS 背景不在此列：它跨次运行不逐位可复现（见 `scripts/assemble_aifs_backgrounds.py`
注释），对应的存档在 `experiments/aifs-background/data_manifests/`。
