### LAION：选头排序稳定性（5 折 × 80% 重采样，Spearman）

| 方向 | ρ（vs 全量，均值±sd） | top-3 重合 | top-5 重合 |
|---|---|---|---|
| 水面捷径 | 0.187±0.002 | 1.0/3 | 1.0/5 |
| 陆地捷径 | 0.099±0.002 | 0.0/3 | 1.0/5 |

来源：`stability_spearman_laion.csv`（run_id `20261201_stability_bg_train_R5_f0.8_seed42_laion`）。ρ 越接近 1 越稳定；LAION 背景方向分的重采样稳定性明显偏低，论文需如实说明。
