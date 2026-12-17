### 资源表（2020 设计周期 4 个相位；未训练模型；中位）

| metric | B0 | A | D | AD |
|---|---|---|---|---|
| parameters | 1867926 | 1867926 | 1867926 | 1867926 |
| parameters_new_branches | 170308 | 170308 | 170308 | 170308 |
| obs_per_cycle_median | 50895.5 | 50895.5 | 50895.5 | 50895.5 |
| metar_tokens_median | 17528 | 17528 | 17528 | 17528 |
| aircraft_tokens_median | 31398.5 | 31398.5 | 31398.5 | 31398.5 |
| drifter_tokens_median | 2028.5 | 2028.5 | 2028.5 | 2028.5 |
| aircraft_active_cell_fraction_median | 0 | 0.372 | 0 | 0.372 |
| drifter_active_cell_fraction_median | 0 | 0 | 0.331 | 0.331 |
| peak_MiB | 15290.803 | 16256.783 | 15868.542 | 16542.774 |
| inference_peak_MiB | 496.51 | 649.971 | 497.005 | 649.476 |
| step_ms_median | 332.429 | 382.656 | 369.493 | 422.479 |
| step_ms_p95 | 427.669 | 399.644 | 373.163 | 529.102 |
| inference_s_per_cycle_median | 0.107 | 0.135 | 0.118 | 0.145 |
| inference_s_per_cycle_p95 | 0.222 | 0.145 | 0.119 | 0.156 |
| estimated_30epoch_train_h | 12.145 | 13.98 | 13.499 | 15.435 |
| estimated_30epoch_inference_h | 1.3 | 1.637 | 1.434 | 1.767 |
| estimated_30epoch_total_h | 13.445 | 15.617 | 14.933 | 17.201 |
| step_vs_B0 | 0 | 0.151 | 0.111 | 0.271 |
| memory_vs_B0_MiB | 0 | 965.98 | 577.74 | 1251.971 |

### 覆盖与 QC（2020 验证 36 周期；中位）

| metric | aircraft | drifter |
|---|---|---|
| hour | 9 | 9 |
| n_raw | 84497 | 17607.5 |
| n_future_after_t | 40451.5 | 2565.5 |
| n_strict | 32566 | 3290 |
| n_after_dedup | 32566 | 2765 |
| n_tokens | 11907 | 2136 |
| n_platforms | 915.5 | 444.5 |
| latency_p50 | 6 | 22 |
| latency_p95 | 17 | 53.9 |
| age_p50_h | 1.9083 |  |
| area_300km | 0.148 | 0.0737 |
| area_1000km | 0.3413 | 0.3248 |
| new_area_300km_vs_H6 | 0.0588 | 0.0419 |
| new_area_1000km_vs_H6 | 0.0432 | 0.1032 |
| frac_tokens_beyond_300km_of_any_METAR | 0.0502 | 0.2835 |
| frac_cells_any_token_1000km | 0.3413 | 0.3248 |
| n_tokens_T | 11907 | 1730 |
| n_tokens_uv | 11858.5 | 0 |
| frac_cruise | 0.7308 |  |
| n_dropped_track | 17023.5 |  |
| n_dropped_cap | 2564.5 |  |
| n_rejected_qmat | 672 |  |
| n_rejected_qmwn | 235.5 |  |
| p50_hPa | 466.25 |  |
| n_tokens_MSLP |  | 1850 |
| n_reports_wind |  | 1784 |
| wind_rate |  | 0.9844 |
| lat_p50 |  | 37.8 |
| n_excluded_other_classes |  | 10834 |

### 冒烟（seed s42，trial 256 步，验证 2020 36 周期）

| item | a_full | d_full | ad_full |
|---|---|---|---|
| rc | 0 | 0 | 0 |
| seconds | 173 | 169 | 185 |
| steps | 256 | 256 | 256 |
| best_step | 256 | 256 | 256 |
| score | 0.87 | 0.8697 | 0.8699 |
| baseline0_score | 0.8897 | 0.8897 | 0.8897 |
| t2m_K | 0.412 | 0.4119 | 0.4122 |
| params | 1867926 | 1867926 | 1867926 |
| peak_MiB | 16256.5195 | 15889.3589 | 16559.2783 |
| step_s | 0.3889 | 0.3764 | 0.4232 |

检查明细：{"a_full": {"bool": {"empty_exact_identity": true, "all_off_equals_h6_path": true, "aircraft_off_contributes_nothing": true, "aircraft_meta_insensitive_to_perturbed_values": true, "aircraft_empty_equals_off": true, "drifter_off_contributes_nothing": true, "checkpoint_reload_exact": true}, "sensitivity": {"metar_value_sensitivity_normalized": 0.03766632080078125, "history_sensitivity_normalized": 0.5625009536743164, "history_slots_other_than_latest_fraction": 0.8237262964248657, "aircraft_value_sensitivity": 0.0843779593706131}, "tokens": {"aircraft_tokens_in_batch": 35308, "drifter_tokens_in_batch": 2067}, "gradient_flow": {"aircraft": {"mode": "full", "grad_abs_sum": 0.13573474652366713, "grad_nonzero": true, "n_param_tensors": 12, "encoder_grad": 0.044186872968566604, "attention_grad": 0.09107857508934103}, "drifter": {"mode": "off", "grad_abs_sum": 0.0, "grad_nonzero": false, "n_param_tensors": 12, "encoder_grad": 0.0, "attention_grad": 0.0}}}, "d_full": {"bool": {"empty_exact_identity": true, "all_off_equals_h6_path": true, "aircraft_off_contributes_nothing": true, "drifter_off_contributes_nothing": true, "drifter_meta_insensitive_to_perturbed_values": true, "drifter_empty_equals_off": true, "checkpoint_reload_exact": true}, "sensitivity": {"metar_value_sensitivity_normalized": 0.04286479949951172, "history_sensitivity_normalized": 0.6333649158477783, "history_slots_other_than_latest_fraction": 0.8237262964248657, "drifter_value_sensitivity": 0.10575097799301147}, "tokens": {"aircraft_tokens_in_batch": 35308, "drifter_tokens_in_batch": 2067}, "gradient_flow": {"aircraft": {"mode": "off", "grad_abs_sum": 0.0, "grad_nonzero": false, "n_param_tensors": 12, "encoder_grad": 0.0, "attention_grad": 0.0}, "drifter": {"mode": "full", "grad_abs_sum": 0.15094093055085978, "grad_nonzero": true, "n_param_tensors": 12, "encoder_grad": 0.05184506501973374, "attention_grad": 0.09851437760517001}}}, "ad_full": {"bool": {"empty_exact_identity": true, "all_off_equals_h6_path": true, "aircraft_off_contributes_nothing": true, "aircraft_meta_insensitive_to_perturbed_values": true, "aircraft_empty_equals_off": true, "drifter_off_contributes_nothing": true, "drifter_meta_insensitive_to_perturbed_values": true, "drifter_empty_equals_off": true, "checkpoint_reload_exact": true}, "sensitivity": {"metar_value_sensitivity_normalized": 0.04368245601654053, "history_sensitivity_normalized": 0.6563074588775635, "history_slots_other_than_latest_fraction": 0.8237262964248657, "aircraft_value_sensitivity": 0.07190142571926117, "drifter_value_sensitivity": 0.09430253505706787}, "tokens": {"aircraft_tokens_in_batch": 35308, "drifter_tokens_in_batch": 2067}, "gradient_flow": {"aircraft": {"mode": "full", "grad_abs_sum": 0.13111830122943502, "grad_nonzero": true, "n_param_tensors": 12, "encoder_grad": 0.043714692306821235, "attention_grad": 0.0869627064676024}, "drifter": {"mode": "full", "grad_abs_sum": 0.1451047471673519, "grad_nonzero": true, "n_param_tensors": 12, "encoder_grad": 0.04861904656354454, "attention_grad": 0.09594722639303654}}}}

### 2020 逐周期评估（冒烟权重；非正式结果）

| metric | a_full_s42_smoke | ad_full_s42_smoke | b0_h6_ckpt | d_full_s42_smoke |
|---|---|---|---|---|
| cycles | 36 | 36 | 36 | 36 |
| score_mean | 0.86284 | 0.86284 | 0.79236 | 0.86258 |
| baseline0_score_mean | 0.88353 | 0.88353 | 0.88353 | 0.88353 |
| t2m_K_mean | 0.41108 | 0.41123 | 0.35287 | 0.411 |
| wind10_ms_mean | 0.5301 | 0.53038 | 0.4714 | 0.53012 |
| mslp_Pa_mean | 25.77102 | 25.74754 | 22.22199 | 25.73244 |
| global_uv250_ms_mean | 0.65719 | 0.6573 | 0.64854 | 0.65711 |
| global_uv250_bg_ms_mean | 0.6589 | 0.6589 | 0.6589 | 0.6589 |
| global_uv500_ms_mean | 0.4961 | 0.4961 | 0.4866 | 0.49603 |
| global_uv850_ms_mean | 0.39986 | 0.39988 | 0.3764 | 0.39992 |
| global_t250_K_mean | 0.23019 | 0.23023 | 0.22632 | 0.23025 |
| global_t250_bg_K_mean | 0.23074 | 0.23074 | 0.23074 | 0.23074 |
| oceanproxy_uv10_ms_mean | 0.24437 | 0.24447 | 0.21849 | 0.24436 |
| oceanproxy_uv10_bg_ms_mean | 0.25007 | 0.25007 | 0.25007 | 0.25007 |
| oceanproxy_frac_area_mean | 0.65191 | 0.65191 | 0.65191 | 0.65191 |
| acars_cov_uv250_ms_mean | 0.68434 | 0.68457 | 0.67532 | 0.68446 |
| acars_cov_uv250_bg_ms_mean | 0.68713 | 0.68713 | 0.68713 | 0.68713 |
| acars_cov_frac_area_mean | 0.147 | 0.147 | 0.147 | 0.147 |
| src_tokens_mean | {"aircraft": 14790.805555555555, "drifter": 1951.0833333333333} | {"aircraft": 14790.805555555555, "drifter": 1951.0833333333333} | {"aircraft": 14790.805555555555, "drifter": 1951.0833333333333} | {"aircraft": 14790.805555555555, "drifter": 1951.0833333333333} |
| inference_seconds_p50 | 0.12112 | 0.13156 | 0.10722 | 0.11769 |
| score_improved_dates_vs_bg | 36 | 36 | 36 | 36 |

