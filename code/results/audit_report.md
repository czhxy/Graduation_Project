# 实验账本审计报告

- PASS: 68
- WARN: 1
- FAIL: 0

| 级别 | 检查项 | 细节 |
|---|---|---|
| PASS | 必备 CSV 齐全 | 缺失=[] |
| PASS | baseline_val: overall 0.7932 | 实际 0.793161 |
| PASS | baseline_val: n=1199 | 实际 1199 |
| PASS | baseline_test: overall 0.7943 | 实际 0.794270 |
| PASS | baseline_test: n=5794 | 实际 5794 |
| PASS | val: 只保留 bg 选头 run | run_ids={'20261130_shortcut_sets_val_bg_score_seed42'} |
| PASS | val/water: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 6)] |
| PASS | val/land: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | val/ltc: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | val/union_alternate: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | val: 并集与 LTC 同集合（k=2） | k=2 时两捷径共有头导致重合，注释已说明 |
| PASS | test: 只保留 bg 选头 run | run_ids={'20261130_shortcut_sets_test_bg_score_seed42'} |
| PASS | test/water: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 6)] |
| PASS | test/land: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | test/ltc: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | test/union_alternate: 头数 == k(2) 且去重 | heads=[(11, 3), (11, 9)] |
| PASS | test: 并集与 LTC 同集合（k=2） | k=2 时两捷径共有头导致重合，注释已说明 |
| PASS | test 主评测: test run_id 唯一（只评一次） | run_ids={'20261130_shortcut_sets_test_bg_score_seed42'} |
| PASS | 换景复评: test run_id 唯一（只评一次） | run_ids={'20261130_swap_intervene_test_k2_seed42'} |
| WARN | 背景识别复评: 有 test 行 |  |
| PASS | 换景 test/to_water: baseline 与原评分一致 | 原 0.014824/0.100000 vs 复评 0.014824/0.100000 |
| PASS | 换景 test/to_land: baseline 与原评分一致 | 原 0.011630/0.800000 vs 复评 0.011630/0.800000 |
| PASS | 背景识别 val/B1 原图: baseline 与原基线一致 | 原 0.668891 vs 复评 0.668891 |
| PASS | 背景识别 val/B2 去前景: baseline 与原基线一致 | 原 0.652210 vs 复评 0.652210 |
| PASS | ablation_smoke.csv: 主键无重复 | 重复 0 条 |
| PASS | ablation_smoke.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | baseline_recheck.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | baseline_test.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | baseline_val.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | bg_probe.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | bg_probe_intervene.csv: 主键无重复 | 重复 0 条 |
| PASS | bg_probe_intervene.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | data_manifest.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | error_by_group.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | error_cases_val.csv: 主键无重复 | 重复 0 条 |
| PASS | error_cases_val.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | group_stats.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_bg_land.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_bg_land.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_bg_water.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_bg_water.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_bgo_land.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_bgo_land.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_bgo_water.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_bgo_water.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_demo.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_demo.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_land.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_land.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | head_scores_water.csv: 主键无重复 | 重复 0 条 |
| PASS | head_scores_water.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | ltc_repro.csv: 主键无重复 | 重复 0 条 |
| PASS | ltc_repro.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | predictions_test.csv: 主键无重复 | 重复 0 条 |
| PASS | predictions_test.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | predictions_val.csv: 主键无重复 | 重复 0 条 |
| PASS | predictions_val.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | shortcut_sets_test.csv: 主键无重复 | 重复 0 条 |
| PASS | shortcut_sets_test.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | shortcut_sets_val.csv: 主键无重复 | 重复 0 条 |
| PASS | shortcut_sets_val.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | stability_spearman.csv: 主键无重复 | 重复 0 条 |
| PASS | stability_spearman.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | swap_qc.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | swap_qc_pilot.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | swap_score.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | swap_score_detail.csv: 比例类指标范围 [0,1] | 越界 0 个 |
| PASS | swap_score_intervene.csv: 主键无重复 | 重复 0 条 |
| PASS | swap_score_intervene.csv: 比例类指标范围 [0,1] | 越界 0 个 |
