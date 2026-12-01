> **归档说明（2026-12-02 整理）**：本记录原路径 `outputs/step5_multiscale_spatial/EVAL_BUG_NOTE.md`，已迁入 `docs/experiment_logs/`，正文保持原文；按日期浏览见 `docs/experiment_logs/README.md`。
# step5 评估错载事故与修复（2026-11-12）

## 事故
首版 step5 分层中 multiscale_s42 行显示 T2M 全面恶化（0.5794/0.4870/0.3729，
甚至差于背景）——与 trainer 内部评估（T2M 组 MSE −3.0%、总分 0.98827 vs
0.98940）直接矛盾。

## 根因
`step3_obs_content_diag.load_model` 用硬编码 MODEL_CFG（radius_km=1000/
max_neighbors=80）构造模型再 load_state_dict。**非参数超参（radius_schedule/
neighbors_schedule）不在 state_dict 里，构造参数即运行时行为**——multiscale
权重被装进了原结构邻域，形成"训练/推理邻域分布错配"的混合模型，表现自然
怪异。该 bug 不影响此前所有评估（da_09/step2 两臂的超参与硬编码一致）。

## 修复
load_model 从 sibling config.json 恢复结构超参（radius_km/max_neighbors/
schedules），无 config 时回退原默认。已验证 da_11 恢复 [400/700/1000/1000]×
[80/48/32/24]、da_09 保持原样。首版 report 作废，以 run2 为准。

## 教训
1. checkpoint 只存参数不存结构超参——任何带非参数超参的模型变体评估必须
   从 config 恢复（长期修复：checkpoint 里应存运行时超参字典）。
2. 结构实验的评估管线先做"锚点自检"（correct 条件应复现 trainer 的
   selected_validation 数字）再下结论——本次若有该自检可立即发现错载。
