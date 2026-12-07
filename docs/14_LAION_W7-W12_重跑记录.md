# LAION 主线 · W7–W12 全流程重跑记录（断点续跑）

> **建立**：2026-12-01 00:00（W2）
> **依据**：用户要求以 **LAION** 为主线重跑 W7–W12（“AION”按笔误处理，实际为 LAION `laion2b_s34b_b88k`）。
> **用途**：本次 10 分钟内无法跑完，作为断点记录；下一次会话从这里继续，不要从头重来。
> **2026-12-01 更新**：W7–W12 已全部跑通（LAION，k=3，**MA-only**）；LTC 第 3 头 val/test 与背景 test 均已完成。**关键结果：val LTC-3heads 83.74/66.17 > union 79.57/65.45；test LTC 81.17/65.11 > union 78.15/63.86 > random 74.54/54.60；union 未胜 LTC，也未胜 water-only（64.95）**。**同日修正 W8/W9**：原文件误用 OpenAI 动态 LTC 头，已改为 LAION 官方 `[(10,10),(11,3),(11,6)]` 重跑；修正后 union top-3+top-3 **覆盖全部 LTC 头**，另多出 `(11,2)/(11,4)`，没有少 LTC 头。结果见 §7，问题/结论见 §8。**最终结论口径已改为 MA+KI（方案B，ADR-019）；方案B val/test 已完成：test LTC 78.56/73.13 > union 78.70/71.71 ≈ water 78.65/71.49 > random 78.00/66.92（WGA 排序）；本记录 MA-only 结果仅作参考。**
> **关联**：`docs/13_LAION复刻LTC执行计划.md`、`paper/00_开题/W04_LAION+KI_复刻结果_2026-11-30.md`、`report/W04_2026-12-01_LAION基线复刻.docx`。

---

## 0. 一句话状态

LAION 的 **PRS、基线、背景 B1/B2、换景 val/test、LTC+MA+KI** 已完成；**W7–W12 的项目侧流程（两条捷径选头、重合、并集、六组同 k、干预复评、随机对照）已于 2026-12-01 在 LAION 上全部重跑完成**，结果见 §7–§8；方案 B（全组统一 MA+KI）val/test 也已完成。下一步按主表口径写论文，不再重跑 test。

---

## 1. 已完成（LAION）

| 环节 | 产物 | 状态 |
|---|---|---|
| PRS train/val/test | `third_party/CLIP_LTC/output_dir_laion/binary_waterbirds/ViT-B-16{,_val,_test}.pkl`（4795/1199/5794，finite） | ✅ |
| 零样本基线 | `w04_laion_baseline_summary.csv`：val 76.81/55.64，test 75.46/58.85 | ✅ |
| 四组误差 | `w04_laion_error_by_group.csv`：val 水鸟·陆地 44.36%、陆鸟·水面 39.70%；test 41.12/41.15（基本对称） | ✅ |
| 背景 B1/B2 | `bg_probe.csv` 的 `_laion` 行：B1 77.98（水面 63.11/陆地 92.83），B2 75.48（55.26/95.67） | ✅ |
| 换景 val/test | `swap_score_laion.csv` / `swap_score_detail_laion.csv`：val to_water 47.5%、to_land 45.0%；test 27.5%/35.0% | ✅ |
| LTC 复现（MA+KI） | `laion_ltc_repro.csv`：val 80.90/75.32，test 78.56/73.13（round2） | ✅ |
| 官方 LTC 动态头 | `laion_heads_select-{train,val}.json`（bias/target） | ✅（仅 LTC 口径） |

> 注意：以上 **换景/背景是未干预 baseline**；“6 组干预后的换景/背景复评”已在 W12 完成，结果见 §7。

---

## 2. 当时的待办快照（W7–W12；已于 2026-12-01 全部完成，见 §7）

> 下表状态是 2026-12-01 重跑前的规划快照，保留用于追溯依赖关系；**不要再按 ⬜ 判断当前进度**，当前结果以 §7 与 `进度.md` 为准。

| 周 | 任务 | 对应脚本 | 当前状态 | 依赖/改动 |
|---|---|---|---|---|
| W7 | 两条捷径评分所需的 144 头 direct-effect / 背景方向分 | `22_shortcut_heads.py`、`24_background_heads.py` | ⬜ | 两个脚本都硬编码 `open_clip.load_openai_model`；需加 `--pretrained laion2b_s34b_b88k`，走 `open_clip.create_model_and_transforms` |
| W8 | 水面捷径选头（S57） | `22` + `32_w8_water_heads.py` | ⬜ | 同上；`32` 读取 22 的 CSV |
| W9 | 陆地捷径选头 + 重合（S58–S59） | `22` + `33_w9_overlap.py` | ⬜ | 同上；`33` 读取 22/32 的 CSV |
| W10 | 单独/并集/LTC/随机抑制、验证集选 k（S60–S64） | `23_eval_shortcut_sets.py`、`21_ablation_smoke.py` | ⬜ | `23` 硬编码 OpenAI loader，并使用 `head_means_train_seed42.npz`（OpenAI）；需生成 **LAION 头均值缓存**（同结构，路径改 `head_means_train_laion.npz`） |
| W11 | test 六组主实验（只评一次） | `23 --split test --allow-test` | ⬜ | 需先在 val 冻结 k/并集规则；**test 需重新登记**，不能复用 OpenAI 或 LAION LTC 的 test |
| W12 | 6 组干预的换景/背景复评 | `27_swap_score_intervene.py`、`28_bg_probe_intervene.py` | ⬜ | 两者硬编码 OpenAI loader；需 LAION 模型 + LAION 头均值；换景/背景原图已就绪 |
| W13–W14 | 随机对照 ≥3 seeds、主表、图、M4 | `23` + `44` | 🟡 | OpenAI k=2 随机对照已完成；**LAION 主线版待 W10–W11 重跑后重做** |

---

## 3. 明天的执行顺序（按依赖，不要跳）

### Step 1：给项目脚本加 LAION 加载器（约 30–45 min）

统一改法（与 `13_background_probe.py` / `16_swap_score.py` 已有 patch 一致）：

```python
if args.pretrained == "openai":
    model = open_clip.load_openai_model(...)
else:
    model, _, _ = open_clip.create_model_and_transforms(
        cfg["model_name"], pretrained=args.pretrained, device=str(device), precision="fp32")
```

需要加 `--pretrained` 的脚本：`22`、`23`、`24`、`25`、`27`、`28`。
`32`/`33` 只读 CSV，不需要模型。

### Step 2：LAION 选头（W7–W9）

```bash
# 负组对比评分（水面/陆地）
F:/anaconda/envs/clipbg/python.exe code/scripts/22_shortcut_heads.py --pretrained laion2b_s34b_b88k
# 背景方向评分
F:/anaconda/envs/clipbg/python.exe code/scripts/24_background_heads.py --pretrained laion2b_s34b_b88k
# W8/W9 交付物（读上一步 CSV）
F:/anaconda/envs/clipbg/python.exe code/scripts/32_w8_water_heads.py
F:/anaconda/envs/clipbg/python.exe code/scripts/33_w9_overlap.py
```

**输出命名**：建议在文件名加 `_laion`，不要覆盖 OpenAI 的 `heads_water.csv` / `head_overlap.csv`。

### Step 3：LAION 头均值缓存（W10）

`23` 需要 `head_means_train_*.npz`。用现有 `21_ablation_smoke.py` 或小型脚本在 LAION train 上统计 `(12,12,197,64)` 均值，存为：

```
code/results/cache/head_means_train_laion.npz
```

并在 `23` 中支持 `--head-means` 参数指到该文件。

### Step 4：val 六组同 k（W10）

```bash
F:/anaconda/envs/clipbg/python.exe code/scripts/23_eval_shortcut_sets.py \
  --split val --source bg --ks 1 2 3 5 --pretrained laion2b_s34b_b88k \
  --head-means code/results/cache/head_means_train_laion.npz
```

- 先在 val 定 k 与并集规则；**不要碰 test**。
- 产出 `shortcut_sets_val_laion.csv`（不要覆盖 OpenAI 的 `shortcut_sets_val.csv`）。

### Step 5：test 六组（W11，只评一次，需登记）

在 val 冻结后，登记一次 test：

```bash
F:/anaconda/envs/clipbg/python.exe code/scripts/23_eval_shortcut_sets.py \
  --split test --allow-test --source bg --ks <冻结k> --pretrained laion2b_s34b_b88k \
  --head-means code/results/cache/head_means_train_laion.npz
```

**纪律**：这是 LAION 主线 test 的第 1 次；不再重跑。

### Step 6：W12 干预复评

```bash
F:/anaconda/envs/clipbg/python.exe code/scripts/27_swap_score_intervene.py --pretrained laion2b_s34b_b88k --run-tag laion
F:/anaconda/envs/clipbg/python.exe code/scripts/28_bg_probe_intervene.py --pretrained laion2b_s34b_b88k --run-tag laion
```

输出加 `_laion` 后缀，保留 OpenAI 旧文件。

### Step 7：W13 随机对照（LAION 主线）

用 `23` 的 `--random-seeds 42 43 44`，同 k、同操作、只换随机头；val 先跑，test 随主实验一次。

---

## 4. 文件命名与不覆盖规则

| 类型 | OpenAI 旧文件 | LAION 新文件 |
|---|---|---|
| 选头 | `heads_water.csv` / `head_scores_*.csv` | `heads_water_laion.csv` / `head_scores_*_laion.csv` |
| 并集/六组 | `shortcut_sets_val.csv` / `shortcut_sets_test.csv` | `shortcut_sets_val_laion.csv` / `shortcut_sets_test_laion.csv` |
| 换景复评 | `swap_score_intervene.csv` | `swap_score_intervene_laion.csv` |
| 背景复评 | `bg_probe_intervene.csv` | `bg_probe_intervene_laion.csv` |
| 均值缓存 | `head_means_train_seed42.npz` | `head_means_train_laion.npz` |

> 现有 `13`/`16` 已有 `--run-tag`；`27`/`28` 需同样加，避免覆盖。

---

## 5. 风险与注意

1. **内存**：8 GB 显存 + 主机内存紧张；LAION 前向用 batch 1、`CUDA_MODULE_LOADING=LAZY`；test pkl 1.8 GB，加载前关闭大程序。
2. **test 次数**：OpenAI 主线 test 已 1 次；LAION LTC test 已 2 次（round1/round2）。**LAION 主线（两捷径并集）test 已于 2026-12-01 完成**（MA-only round2 + 方案B round3，见 §7），不再重跑。
3. **权重不可混表**：LAION 与 OpenAI 的所有指标分开报；LAION 下两条捷径基本对称，不能套 OpenAI 的“陆地远强于水面”。
4. **third_party patch**：`compute_prs.py` / `main_bg.py` 的改动不进 git；换机需按 `docs/13` §1.1 重打。
5. **AION 笔误**：本记录按 LAION 处理；若用户指其他模型，先停下确认，不要继续跑。

---

## 6. 本次 10 分钟内的实际动作

- 未启动新的 LAION 训练/推理（避免在未适配脚本上盲跑）；
- 已核查 LAION 资产齐全、列出 6 个待改脚本与依赖；
- 已把主线口径改为 LAION、更新任务单与进度记录；
- 明天从 **Step 1（加 `--pretrained` 加载器）** 开始。

---

## 7. 2026-12-01 重跑结果（LAION）

### W7–W9：选头

| 方向 | 负组对比 top-1 | 背景方向 top-1 |
|---|---|---|
| 水面（landbird_on_water） | **L11H3**（score 0.00958） | **L11H6**（0.00799） |
| 陆地（waterbird_on_land） | **L11H2**（0.00644） | **L0H10**（0.00178） |

稳定性（5 折 × 80% train，**背景方向分**）：water ρ=**0.187±0.002**、land ρ=**0.099±0.002**，top-5 重合均 1.0/5——**LAION 背景方向分重采样稳定性低**（OpenAI 版 ρ≈0.999）。注意：这是方向分数据；负组对比分的负组 bootstrap 5 次 top-3 均 3/3（2026-12-07 补测，见 `paper/00_开题/选头指标_bootstrap_2026-12-07.md`）。

**W8/W9 的 LTC 对照（2026-12-01 修正）**：原 `heads_water_ltc_compare_laion.csv` / `head_overlap_summary_laion.csv` 误用了 **OpenAI 动态头** `[(11,3),(11,9),(9,6)]`；已改为 **LAION 官方 `pred_biased_cls_heads=[(10,10),(11,3),(11,6)]`** 并重跑：

- W8 水面单负组：L11H3 rank **1**、L10H10 rank **2**、L11H6 rank **3**——**LTC-MA 3 头恰好是水面 top-3**；
- W9 拆分并集（水面 top-3 ∪ 陆地 top-3）：**包含全部 3 个 LTC-MA 头，没有少任何一个**，另多出 `(11,2)`、`(11,4)`；
- 旧结论“多出 4 头、少 L9H6/L11H9”是 OpenAI 头集合造成的错误，已作废；
- 两方向 Spearman **−0.8407**（LAION；OpenAI 为 −0.812）。

> 这使 LAION 主线的叙事更清楚：union 在头集合上**覆盖** LTC-MA 的 3 头，但多抑制了 `(11,2)/(11,4)` 两个噪声/额外头，结果反而低于 LTC-3heads（test 78.15/63.86 vs 81.17/65.11）。

### W10：val 六组同 k（source=bg）

| k | union WGA / overall | random 3 seeds WGA / overall |
|---|---|---|
| 2 | 58.65 / 77.81 | 55.12±3.07 / 77.23±0.51 |
| **3（选定）** | **65.45 / 79.57** | 54.78±1.93 / 75.31±1.75 |
| 5 | 64.81 / 79.07 | 47.28±8.47 / 72.23±3.53 |

- k=2 时 LTC（`L10H10|L11H3`）**81.40/62.41**，优于 union 77.81/58.65；
- k=3 时 LTC 只有 2 头，**无法同 k**，LTC 组跳过；
- 按 val 规则（WGA +≥2pp、overall 不降）选 **k=3**：union 相对 baseline（76.81/55.64）WGA +9.81、overall +2.76。

### W11：test 六组（k=3，round1，无 LTC）

| 方法 | overall | WGA |
|---|---|---|
| Baseline | 75.47 | 58.88 |
| Water-only | **78.20** | **64.95** |
| Land-only | 76.01 | 59.81 |
| **Union** | **78.15** | **63.86** |
| Random（3 seeds） | 74.54±1.43 | 54.60±1.57 |

- union 显著优于 random（WGA +9.26pp），但 **water-only 的 WGA（64.95）高于 union（63.86）**，union 的优势不明确。
- LTC 在 k=3 无法同 k；k=2 的 LTC 只在 val 上评过，test 未评。

### W11 追加：LTC 第 3 头 test round2（2026-12-01 登记）

**任务书核对（原文）**：
- B：“分别抑制两组头，并对去重后的并集实施联合抑制”；
- C：“对比原模型、两类单独抑制、并集抑制、LTC 原方案及随机对照。在相同干预头数下比较并集与 LTC”。
- 结论：**单独两臂 + 并集 + LTC + 随机都必须分别跑通**；用户理解准确。

**第 3 头定义**：LAION 官方 `compute_prs.py` 的 `pred_biased_cls_heads['ViT-B-16'] = [(10,10),(11,3),(11,6)]`，前两个是论文 `s_heads`，第三个 `(11,6)` 是官方给出的扩展头。LTC-3heads 取该集合，从而与 union/water/land 的 k=3 同 k。

**test 登记**：
- run_id 后缀：`test_round2_ltc3`；
- 配置：k=3、mean ablation、LTC heads `[(10,10),(11,3),(11,6)]`；
- 这是 LAION 主线 test 的第 2 次（round1 无 LTC，round2 加 LTC）；**只跑一次，之后不再重跑**。
- 产物 `shortcut_sets_test_laion.csv`（run_id 含 `test_round2_ltc3`）。

**round2 test 结果（k=3）**

| 方法 | overall | WGA |
|---|---|---|
| Baseline | 75.47 | 58.88 |
| Water-only | 78.20 | 64.95 |
| Land-only | 76.01 | 59.81 |
| Union | 78.15 | 63.86 |
| **LTC-3heads** | **81.17** | **65.11** |
| Random（3 seeds） | 74.54±1.43 | 54.60±1.57 |

**结论**：同 k=3 下 **val LTC-3heads 83.74/66.17 > union 79.57/65.45；test LTC 81.17/65.11 > union 78.15/63.86 > random 74.54/54.60**；union 也未超过 water-only（val 65.41 / test 64.95）。任务书要求的“同头数比较并集与 LTC”在本数据上**不支持并集优于 LTC**。

### 方案B val：全组统一 MA+KI（2026-12-01）

- 实现：`47_eval_ma_ki_sets.py`，PRS 口径：`ablate(选中头→均值)` + `rs_ortho(目标头 Z_Y, accept_no=2)`；**所有臂共用** `Z_Y=[(11,5),(10,2)]`。
- 目的：主表方案B，MA-only 只作参考。
- 结果（val 1,199）：

| 方法 | overall | WGA |
|---|---|---|
| Baseline | 76.81 | 55.64 |
| water-only + KI | 80.73 | 74.03 |
| land-only + KI | 79.65 | 71.24 |
| **union + KI** | **80.73** | **74.03** |
| **LTC-3heads + KI** | **80.90** | **75.32** |
| Random + KI（3 seeds） | 79.46±0.13 | 69.67±0.12 |

- **结论（val）**：全组统一 KI 后，**LTC 75.32 > union 74.03 ≈ water-only 74.03 > random 69.67**；`union` 仍未胜 LTC，也未胜 water-only。负结果在方案B 下依然成立。
- **test 已跑**：方案B test 于 2026-12-01 第 3 次登记完成，见下方 test round3；不再重跑。
- 产物：`code/results/csv/shortcut_sets_val_laion_maki.csv`、`logs/20261201_maki_sets_val_k3_accept2.txt`。

### 方案B test round3 登记（2026-12-01，用户确认）

- **目的**：方案B（全组统一 MA+KI）的 test 主结果；MA-only test 已评 2 次，这是 LAION 主线第 3 次、也是方案B 的唯一一次 test。
- **配置**：k=3；所有臂（union/water/land/LTC-3heads/random）统一 `MA + KI`；`Z_Y=[(11,5),(10,2)]`、`accept_no=2`、同强度；PRS 口径（`ablate` + `rs_ortho`）。
- **run_id**：`20261201_maki_sets_test_k3_accept2`
- **产物**：`code/results/csv/shortcut_sets_test_laion_maki.csv`、`logs/20261201_maki_sets_test_k3_accept2.txt`
- **纪律**：只跑一次，之后不再重跑；结果写入本节并更新 §8。

**方案B test 结果（k=3，5,794）**

| 方法 | overall | WGA |
|---|---|---|
| Baseline | 75.46 | 58.85 |
| water-only + KI | 78.65 | 71.49 |
| land-only + KI | 78.37 | 68.74 |
| **union + KI** | **78.70** | **71.71** |
| **LTC-3heads + KI** | **78.56** | **73.13** |
| Random + KI（3 seeds） | 78.00±0.10 | 66.92±0.12 |

**结论**：
- **LTC 的 WGA 最高（73.13）**，比 union（71.71）高 **+1.42pp**；union 的 overall 略高（78.70 vs 78.56，+0.14pp）。
- union 比 water-only 略高（WGA +0.22pp、overall +0.05pp），不再是“union 不如 water-only”的强负结果，但 **union 仍未胜 LTC**。
- random+KI 66.92±0.12，明显低于所有定向臂，说明 KI 本身不是全部收益来源。
- 方案B 结论：**LTC > union ≈ water-only > random（WGA）**；但**论文主表仍写并集抑制（union + MA+KI）**，LTC 只作对照；union 未胜 LTC 作为负结果如实报告。

### W12：干预后换景/背景（val + test 换景）

| split | 方向 | baseline Δ / 翻转 | union Δ / 翻转 |
|---|---|---|---|
| val | to_water | +0.0273 / 47.5% | +0.0195 / 30.0% |
| val | to_land | +0.0307 / 45.0% | +0.0262 / 47.5% |
| test | to_water | +0.0223 / 27.5% | +0.0139 / 20.0% |
| test | to_land | +0.0247 / 35.0% | +0.0211 / 30.0% |

背景（val）：union B1 77.98→**76.15**、B2 75.48→**73.89**（小幅代价，−1.83/−1.59）；
LTC-3heads B1 **67.39**、B2 **65.14**（−10.59/−10.34）。union 的背景代价明显小于 LTC。
背景（test，已完成，LTC 已改为 LAION 官方 3 头）：

| 方法 | B1 原图 | B2 去前景 |
|---|---|---|
| Baseline | 78.08 | 75.25 |
| Water-only | 76.41 | 73.68 |
| Land-only | 78.75 | 76.49 |
| Union | 76.49 | 74.46 |
| LTC-3heads | **67.66** | **65.90** |
| Random（3 seeds 均值） | 78.77 | 76.07 |

union 的背景识别代价（−1.59/−0.79）明显小于 LTC（−10.42/−9.35），与 val 一致。

### 产物

- 选头：`head_scores_{water,land,bg_water,bg_land}_laion.csv`、`heads_water_laion.csv`、`head_overlap*_laion.csv`、`stability_spearman_laion.csv`
- 六组：`shortcut_sets_{val,test}_laion.csv`
- 换景/背景：`swap_score_intervene_laion.csv`、`bg_probe_intervene_laion.csv`
- 均值缓存：`code/results/cache/head_means_train_seed42_laion.npz`
- 图：`figures/w7/*_laion.png`、`w8/*_laion.png`、`w9/*_laion.png`、`w12/`

---

## 8. 结论与待决（重要）

1. **LAION 背景方向分重采样稳定性低**（ρ 0.19/0.10，top-5 1/5），与 OpenAI 的 0.999 差距巨大。注意口径：这是**方向分**的 80% 分层重采样；**负组对比分**的负组 bootstrap 5 次 top-3 均 3/3（2026-12-07 补测），不能说“负组对比选头噪声大”。论文若用 LAION 主线，应解释两者重采样方式不同，并如实报告并集指标在 val/test 上差异不稳定。
2. **union 未明显优于 water-only**：test water-only WGA 64.95 > union 63.86；val 两者 65.41 vs 65.45。任务书“并集应同时缓解两类误判”在 LAION 上证据不足。
3. **同 k 的 LTC 对照已完成，但只覆盖 MA**：val LTC-3heads **83.74/66.17 > union 79.57/65.45**；test **81.17/65.11 > union 78.15/63.86**。论文里必须写明“LTC-3heads = LTC 的 **MA（mean ablation）** 方法 + 官方 `pred_biased_cls_heads` 扩展头集合 `[(10,10),(11,3),(11,6)]`；**不是完整 LTC（MA+KI）**”。
4. **W8/W9 已修正（2026-12-01）**：原 `head_overlap_summary_laion.csv` 与 W8 日志误用 OpenAI 动态头；改为 LAION 官方 3 头后，水面 top-3 恰好是 LTC 3 头，拆分并集**包含全部 LTC 头**，另多出 `(11,2)/(11,4)`，没有少 LTC 头。旧“少 L9H6/L11H9”作废。主线解释变为：**union 覆盖了 LTC 的头集合，但多抑制两个额外头，效果反而更低**；这比“union 漏掉 LTC 头”更符合数据。

   **覆盖矩阵**：

   | 环节 | W7–W12 LTC-3heads | W04 完整复现 |
   |---|---|---|
   | 定位（PRS/direct effect、Z_S/Z_SY/Z_Y） | ❌ 用固定官方头，未重跑 PRS | ✅ |
   | MA（mean ablation） | ✅ | ✅ |
   | KI（knowledge injection） | ❌ 未做 | ✅（`rs_ortho(accept)` 近似） |
   | 评估 | ✅（MA-only） | ✅（MA+KI） |

   术语：MA=mean ablation（不是评估/分析）；KI=knowledge injection（不是知识整合/蒸馏）。
4. **test 已评 2 次**：round1（无 LTC）与 round2（加 LTC-3heads）；**不再重跑**。任何 k/LTC 定义调整都需要重新登记。
5. **当前证据不支持“并集优于 LTC”**：test LTC 81.17/65.11 > union 78.15/63.86 > random 74.54/54.60；union 也未超过 water-only（64.95）。
6. **最终结论口径（ADR-019）**：**主表方法 = 并集抑制（union + MA+KI，方案B）**；LTC 只是对照基线，不能取代主表。所有对比臂统一加 KI；MA-only 仅作参考。**方案B val/test 均已完成**：test LTC 78.56/73.13、union 78.70/71.71、water 78.65/71.49、random 78.00/66.92。结论：**LTC WGA 最高，union 第二且略高于 water-only；union 仍未胜 LTC**，按负结果写。
