# 实验代码

从项目根目录执行下列命令。主线为 LAION ViT-B/16，OpenAI 结果作为参照。原始数据、权重与官方 PRS 缓存留在本机。

## 只读检查

```powershell
python code/run_all.py --list
python code/run_all.py --check
python code/run_all.py
& F:/anaconda/envs/clipbg/python.exe code/tests/test_experiment_rules.py
& F:/anaconda/envs/clipbg/python.exe code/tests/test_runtime.py
& F:/anaconda/envs/clipbg/python.exe code/tests/test_union_rules.py
& F:/anaconda/envs/clipbg/python.exe code/tests/test_ablation_selfcheck.py
```

前三条分别列出已注册步骤、检查文件是否存在、预览命令。入口只覆盖部分实验，`--run all` 会实际执行多个阶段并写入文件，含 OpenAI 对照。默认跳过测试集推理，制表仍读取已存档的测试集 CSV。测试集已完成，日常复核只读结果或跑 val。

## 复现实验

本机运行器默认用 `F:/anaconda/envs/` 下的 clipbg 和 ltc，可通过环境变量 `CLIPBG_PYTHON`、`LTC_PYTHON` 指定解释器。常规依赖见 [requirements.txt](requirements.txt)，第三方环境见 [部署说明](../docs/12_LTC代码部署说明.md)。

| 环节 | 脚本编号与注意事项 |
|---|---|
| 环境、四组统计和基线 | 00–04、11–13。04 为早期基线，LAION 基线从 42 读取对应 pkl |
| 换景 | 14–16 构建与计分，27 复评。换景只用于评测 |
| 选头与验证 | 22、24 分别计算负组对比分和背景方向分，25 检查稳定性，32–35 分析重合并核查 |
| 官方 LTC | 40–46 复现、选参和来源核验。LAION 使用 `third_party/CLIP_LTC/output_dir_laion` |
| 同 k 主表 | [47](scripts/47_eval_ma_ki_sets.py) 对水面、陆地、并集、LTC 和随机组执行 PRS MA 与 MA+KI。先准备训练集头评分 CSV 和匹配的 PRS 缓存 |
| 补充实验 | 23、27、28、48 用前向激活消融。51 仅在 val 扫描 k，55–58 对照选头指标与稳定性 |
| 表格与审计 | 29 从 CSV 生成 Markdown 和 LaTeX，30 审计早期 OpenAI 账本，31 绘制早期对照图 |

以下命令会写入验证集结果或重新生成表格。主表使用 k=3，随机种子为 0、1、2。使用其他参数时应另存输出，避免覆盖归档。

```powershell
python code/run_all.py --run maki_val
python code/scripts/29_make_result_tables.py --tag laion
```

## 12 月 14–15 日补充实验

下列独立脚本不需要测试集。先准备 LAION 权重与本地缓存。前两项详见[固定共有头及并集记录](../paper/00_开题/固定共有头与完整并集消融_2026-12-14.md)，后三项详见[词表和部分抑制记录](../paper/00_开题/词表敏感性与L11H3部分抑制_2026-12-15.md)。

| 脚本（scripts/） | 环境 | 输入与用途 |
|---|---|---|
| 62_fixed_pair_val.py | ltc | 验证集 PRS，固定两头并枚举第三头 |
| 63_union_metric_val.py | ltc | 训练集排名及验证集 PRS，比较交替三头与完整五头 |
| 64_partial_b2_val.py | clipbg | 验证集去前景图和训练均值，前向 MA；--check-union 仅复核 batch=1 |
| 65_vocab_train.py | clipbg | 训练集两类错配图，生成 vocab_train_laion.csv |
| 66_vocab_partial_val.py | ltc | 读取 65 的词表结果和 62 的端点对照，核对验证集 MA 与 MA+KI |

## 数据与复核

- [base.yaml](configs/base.yaml)提供通用配置，部分脚本有独立命令行默认值。OpenAI 和 LAION 的权重、头列表、分类器及 pkl 必须对应。
- [选头模块](src/intervene/select_heads.py)处理排序、去重及随机对照。[PRS 评测模块](src/eval/maki.py)复用基线和 KI 结果。主表按 score 排名，历史前向探针按 rank 排名。
- [results/csv](results/csv/)保留各批次原始数值。主表取 20261201 的 k=3、accept_no=2 批次。B1/B2 取 20261208 的统一提示词批次，B3 见 [独立场景 CSV](results/csv/b3_independent_scenes_laion.csv)。脚本 29 和 W05 周报共用[批次选择逻辑](src/results.py)，调整批次时同步更新回归测试。
- 记录运行命令、参数、run_id 与日志。图表位于 [paper/03_图表](../paper/03_图表/)，中间日志和绘图缓存位于 results/logs、results/figures。

## 维护与历史复现

保留编号入口，修改公共行为时优先改下表对应模块。重跑时复制配置到同目录，另设项目内的结果和日志目录，并确认脚本支持 `--config`。部分脚本直接使用固定产物路径。

| 入口 | 共享实现与复现条件 |
|---|---|
| 04、13、16、21–25、27、28、48 | [配置与日志](src/runtime.py)、[冻结 CLIP](src/eval/clip_model.py)。04 复现 OpenAI 的 79.32% 时在配置副本中设置 `data.prompt_template: "a photo of a {class}."`，保留主配置的 LAION 提示词 |
| 13、28、48 | 13 只写 B1、B2。28、48 从同模型、标签、划分和提示词的记录中取对照。B3 独立场景由 48 生成，历史空行不作结果 |
| 14、15 | [换景](src/data/swap.py)保留预实验与正式版的羽化和质检差别。LaMa 在同一 GPU 重复运行时，本次抽查观察到单通道最大差 2 个灰度级。严格复核应复用同一份修补图 |
| 22、32、33、47、51、55 | [LTC 头列表](src/ltc_heads.py)按权重区分，序号和顺序均影响对照 |
| 59–61 | [示意图](src/diagrams.py)共用画布和输出逻辑，保留各图布局 |

[结果写入](src/results.py)按各入口约定的批次或组合键替换，保留其他行。列名不一致时停止写入。同键重跑会更新旧行，新日期的批次不会自动替换论文指定批次。

## 2026-12-15 可解释性实验归档

本批次只使用训练集选头、Waterbirds 验证集和既有 Intel 场景。按下表顺序查阅，运行命令和输入输出详见各报告。原始图片、模型权重、训练均值、PRS 缓存和合成图片留在本地，不随 Git 分发。脚本 68 的案例页依赖本地原始图片。

| 脚本 | 报告与复现入口 | 主要用途 |
|---|---|---|
| 67–68 | [逐图解释](../paper/00_开题/验证集逐图解释_2026-12-15.md) | PRS 头贡献、纠错和新增错误 |
| 69–70 | [换景空间贡献](../paper/00_开题/同前景换景与空间贡献_2026-12-15.md) | 验证集 80 对换景与区域分析 |
| 71、69 --split train、72–73 | [双指标选头](../paper/00_开题/双指标选头_2026-12-15.md) | 训练集 80 对换景、选头稳定性及 PRS 对照 |
| 74–75 | [背景识别保持](../paper/00_开题/双指标背景识别保持_2026-12-15.md) | 前向 MA 下 B1、B2、B3 比较 |
| 76–77 | [统一前向双任务](../paper/00_开题/统一前向双任务_2026-12-15.md) | 同图同特征比较鸟类与背景，作为能力权衡的依据 |

统一前向下，双指标 WGA 为 65.88%，B1 为 69.97%。只抑制共有两头分别为 66.17%、70.56%。第三头的额外收益未获支持。此前 PRS 结果单列，测试集主表不变。
