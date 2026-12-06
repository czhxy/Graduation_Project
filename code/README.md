# code/ —— 代码工作区

> 这里是唯一写代码的地方。`docs/` 只读，`data/` 只存数据，`paper/` 只写论文。

## 目录职责

| 路径 | 放什么 | 不放什么 |
|---|---|---|
| `configs/` | `base.yaml` + 每个实验一个 `exp_*.yaml` | 硬编码的参数、路径 |
| `src/data/` | Dataset、四组统计、数据校验 | 模型代码 |
| `src/models/` | CLIP 加载、hook 管理、头输出读写 | 训练循环（本课题不训练） |
| `src/scoring/` | 文本分解、头级评分与排序 | 抑制逻辑 |
| `src/intervene/` | 定向抑制、随机抑制 | 评分逻辑 |
| `src/eval/` | 指标计算、分组统计、结果导出 | 画图（画图放 scripts） |
| `scripts/` | 可执行入口，按编号排序 | 被 import 的库代码 |
| `notebooks/` | 探索性分析、临时可视化 | 论文要用的正式结果 |
| `results/logs/` | 每次运行的日志（不进 git） | 手工整理的结论 |
| `results/csv/` | ★ 论文所有数字的唯一来源（进 git） | 大文件 |
| `results/figures/` | 图（300dpi png + pdf）（不进 git） | — |
| `tests/` | 简单自检脚本 | 完整单测体系 |

## 脚本编号约定

```
scripts/
├── 00_check_env.py        # 环境自检（W1）
├── 01_stats_groups.py     # 四组样本统计（W2）
├── 02_make_masks.py       # 由 CUB segmentation 生成前景掩码（W5）
├── 03_make_swaps.py       # 同前景换景样本（两方向，W5）
├── 04_baseline.py         # 零样本基线 + 换景分数 + 背景识别基线（W4–W5）
├── 05_head_scoring.py     # LTC 评分 + 水面/陆地双向选头 + LTC 合并集合（W7–W9）
├── 06_intervene.py        # 单独/并集/LTC/随机抑制（W10）
├── 07_scan_k.py           # 验证集选 k 与方案（W10）
├── 08_main_results.py     # 测试集 6 组主实验 + 同 k 对比（W11）
├── 09_background_probe.py # 背景识别三口径复评（W12）
├── 10_make_tables.py      # 由 results/csv 生成论文表格（W14–W18）
├── 11_plot_baseline.py    # B0 基线结果可视化（阶段汇报图，W2 起可复用）
├── 12_b2_error_analysis.py # B2 四组误差分析 + 错误案例图
├── 13_background_probe.py # B3 背景识别探针基线（B1 原图 / B2 去前景）
├── 14_swap_pilot.py       # B5 换景 pilot（donor 去鸟 + inpaint + 前景像素不变）
├── 15_make_swaps.py       # S48 正式换景（LaMa inpaint，≥30 张/方向）
├── 16_swap_score.py       # S50 换景分数（Δ margin + 翻转率）
├── 17_s46_recheck.py      # S46 test 基线独立复算（手算 + 独立推理）
├── 18_ltc_repro_eval.py   # LTC-MA 动态选头 + PRS 表征贡献编辑评估（OpenAI；ltc 环境）
├── 19_plot_ltc.py         # OpenAI 动态选头 LTC-MA 结果图
├── 20_head_scores_demo.py # B4 TextSpan 式头评分 demo（144 头背景方向分数）
├── 21_ablation_smoke.py   # W10 前置：前向 mean ablation 体检（三项自检 + LTC 3 头对照）
├── 22_shortcut_heads.py   # W7–W9：负组对/错对比评分，水面/陆地分别选头
├── 23_eval_shortcut_sets.py # W10 诊断：水面/陆地/并集/LTC/随机 同 k 对比（val）
├── 24_background_heads.py # W7–W9：TextSpan 背景方向评分选头（water/land）
├── 25_stability_spearman.py # W8-3：选头排序稳定性（重采样 + Spearman）
├── 26_plot_shortcut_results.py # k 曲线 + 头集合重叠图 + Top-k 条形图
├── 27_swap_score_intervene.py # W12：6 组干预的换景分数复评（Δ_margin + 翻转率）
├── 28_bg_probe_intervene.py  # W12：6 组干预的背景识别复评（B1 原图 / B2 去前景）
├── 29_make_result_tables.py  # 生成论文表格：默认 LAION 主表；--tag openai 生成 k=2 对照
├── 30_audit_results.py       # 实验账本审计（溯源 / 同 k / test 只评一次）
├── 31_plot_shortcut_diagram.py # 开题示意图（四组 + 两条背景捷径）
├── 32_w8_water_heads.py      # W8/S57：水面捷径头交付物（OpenAI 动态 LTC 头对照；LAION 头仅参考）
├── 33_w9_overlap.py          # W9/S58–S59：陆地捷径 + 重合分析（与 OpenAI 动态 LTC 3 头对照）
├── 34_w10_single_head_check.py # W10/S62：单头/小组体检（1/3/10 头，需释放内存后跑）
├── 35_w10_m3_checklist.py    # W10/S64：M3 六项自检 + 四条链路（纯 CPU 小 MHA）
├── 40_ltc_laion_repro.py     # LAION 官方 LTC 复刻（MA+KI；val 调参，test 按登记一次）
├── 41_ki_val_sweep.py        # KI 目标头 × accept_no 的 val 扫描
├── 42_w04_laion_baseline_from_pkl.py # W04 第 4 节 LAION 基线/四组/误差（读 pkl）
├── 43_plot_w04_laion.py      # W04 LAION 四张图（基线/B1B2/换景/LTC+KI）
├── 44_random_control_stats.py # W12：随机抑制对照统计（3 seeds）
├── 45_verify_pkl_provenance.py # F01：PRS pkl 权重来源核验（LAION/OpenAI 不混套）
├── 46_pkl_b0_consistency.py  # F01：pkl 复算基线与实测一致性
├── 47_eval_ma_ki_sets.py     # 方案B：全组统一 MA+KI 的 val/test 评估（主表最终口径）
├── 48_b3_independent_scenes.py # B3 独立场景：Intel 场景集下载/评测（抑制前后）
├── 49_head_metric_detail.py  # 选头指标逐头明细（读 CSV，出明细表与 2×2 图）
└── 50_head_visual_example.py # 单头 197×64 实测示例（L11H6，前向一张图）
```

> **LAION 结果命名**：LAION 专用文件统一带 `laion` 标识（`laion_*.csv`、`w04_laion_*.csv`、
> `swap_score_laion.csv`、`fig_w04_laion_*.png`）；OpenAI 旧文件保持原名、不被覆盖。
> LAION pkl 在 `third_party/CLIP_LTC/output_dir_laion/`，不进 git。

> 一键复现入口：`code/run_all.py`（`--list` 看步骤、默认 dry-run、`--check` 查产物；
> test 步骤需 `--include-test`）。单元测试：`code/tests/test_union_rules.py`、
> `test_ablation_selfcheck.py`、`test_b1_dataset.py`。

> 编号是规划；实际已存在 `00_check_env.py`、`01_stats_groups.py`、`02_make_masks.py`、
> `03_smoke_clip.py`、`04_eval_baseline.py` 与 `11`–`21`。新增脚本按上表编号，避免冲突。

## 三条硬规矩

1. **数字可溯源**：论文里每个数字 → `results/csv/xxx.csv` 的某一行 → 某条命令 → 某个 `run_id` + 日志。这条链不能断。
2. **配置驱动**：跑实验只改 `configs/*.yaml`，不改代码；同一实验必须能用一行命令重现。
3. **种子与命名**：所有随机种子从 `configs` 读；结果文件名含 `run_id`（如 `k10_zero_seed42`），
   禁止 `final`、`new`、`test2`、`最终版` 这类命名（三个月后你自己都分不清）。

## 起步

```bash
# 1) 激活环境
conda activate clipbg
# 2) 自检
python scripts/00_check_env.py
# 3) 统计四组（第 7 周）
python scripts/01_stats_groups.py --config configs/base.yaml
# 4) B1 自检：Dataset + 评测模块（W2）
python tests/test_b1_dataset.py
```

依赖见 `requirements.txt`；环境搭建细节见 `../docs/04_软件与环境配置.docx`。
