### LAION：两条捷径的 Top-5 头（TextSpan 背景方向，train 选头）

| 方向 | 排名 | 头 | 背景方向分数 |
|---|---|---|---|
| 水面捷径 | 1 | L11H6 | 0.00799 |
| 水面捷径 | 2 | L10H10 | 0.00611 |
| 水面捷径 | 3 | L4H2 | 0.00169 |
| 水面捷径 | 4 | L0H5 | 0.00159 |
| 水面捷径 | 5 | L10H1 | 0.00135 |
| 陆地捷径 | 1 | L0H10 | 0.00178 |
| 陆地捷径 | 2 | L11H6 | 0.00173 |
| 陆地捷径 | 3 | L0H2 | 0.00161 |
| 陆地捷径 | 4 | L11H1 | 0.00124 |
| 陆地捷径 | 5 | L11H8 | 0.00075 |

来源：`head_scores_bg_water_laion.csv` / `head_scores_bg_land_laion.csv`（run_id `20261201_background_heads_train_plain_seed42_laion`）。注意：LAION 下 5 折重采样排序稳定性很低（ρ≈0.19/0.10，见 `table_stability`），Top-5 具体名次仅供参考。
