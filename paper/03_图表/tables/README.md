# paper/03_图表/tables/ —— 论文表格快照

> 2026-12-01 重写：**无后缀的 `table_*` = LAION 主表口径**（论文主表）；
> `*_openai_k2` = OpenAI ViT-B/16、k=2 的对照表（骨干敏感性/预实验），不是主表。

## LAION 主表（默认，主口径）

| 文件 | 内容 | 数据源 |
|---|---|---|
| `table_main_results.{md,tex}` | **主表**：union vs LTC（同 k=3，MA+KI 方案B），val/test | `shortcut_sets_{val,test}_laion_maki.csv` |
| `table_main_results_ma_only.{md,tex}` | MA-only 参考表（PRS 口径，不含 KI） | 同上 |
| `table_swap_intervene.{md,tex}` | 换景分数复评（前向 MA，补充诊断） | `swap_score_intervene_laion.csv` |
| `table_bg_probe.{md,tex}` | 背景识别 B1/B2（前向 MA，补充诊断） | `bg_probe_intervene_laion.csv` |
| `table_selected_heads.{md,tex}` | 两条捷径 Top-5 头 | `head_scores_bg_*_laion.csv` |
| `table_stability.{md,tex}` | 选头排序稳定性（5 折重采样） | `stability_spearman_laion.csv` |

## OpenAI 对照表（`*_openai_k2`）

由 `python code/scripts/29_make_result_tables.py --tag openai` 生成，保留作对比；
引用时必须注明「OpenAI 参照、k=2」。

## 再生方式

```bash
# LAION 主表（默认）
F:\anaconda\envs\clipbg\python.exe code\scripts\29_make_result_tables.py --tag laion
# OpenAI 对照表
F:\anaconda\envs\clipbg\python.exe code\scripts\29_make_result_tables.py --tag openai
```

注意：`table_swap_intervene` 与 `table_bg_probe` 来自**前向 hook mean ablation**，
是补充诊断；论文主表口径是 LTC 官方 **PRS** 的 MA+KI，二者不可混表。
