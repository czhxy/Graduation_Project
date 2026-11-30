# LAION 主线 · W7–W12 全流程重跑记录（断点续跑）

> **建立**：2026-12-01 00:00（W2）
> **依据**：用户要求以 **LAION** 为主线重跑 W7–W12（“AION”按笔误处理，实际为 LAION `laion2b_s34b_b88k`）。
> **用途**：本次 10 分钟内无法跑完，作为断点记录；下一次会话从这里继续，不要从头重来。
> **关联**：`docs/13_LAION复刻LTC执行计划.md`、`paper/00_开题/W04_LAION+KI_复刻结果_2026-11-30.md`、`report/W04_2026-12-01_LAION基线复刻.docx`。

---

## 0. 一句话状态

LAION 的 **PRS、基线、背景 B1/B2、换景 val/test、LTC+MA+KI** 已完成；**W7–W12 的项目侧流程（两条捷径选头、重合、并集、六组同 k、干预复评、随机对照）尚未在 LAION 上重跑**。下一步从“LAION 选头”开始。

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

> 注意：以上 **换景/背景是未干预 baseline**；W12 需要的是“6 组干预后的换景/背景复评”，尚未做。

---

## 2. 未完成（本次要重跑的 W7–W12）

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
2. **test 次数**：OpenAI 主线 test 已 1 次；LAION LTC test 已 2 次（round1/round2）。**LAION 主线（两捷径并集）test 尚未评**，必须在 val 冻结后登记一次。
3. **权重不可混表**：LAION 与 OpenAI 的所有指标分开报；LAION 下两条捷径基本对称，不能套 OpenAI 的“陆地远强于水面”。
4. **third_party patch**：`compute_prs.py` / `main_bg.py` 的改动不进 git；换机需按 `docs/13` §1.1 重打。
5. **AION 笔误**：本记录按 LAION 处理；若用户指其他模型，先停下确认，不要继续跑。

---

## 6. 本次 10 分钟内的实际动作

- 未启动新的 LAION 训练/推理（避免在未适配脚本上盲跑）；
- 已核查 LAION 资产齐全、列出 6 个待改脚本与依赖；
- 已把主线口径改为 LAION、更新任务单与进度记录；
- 明天从 **Step 1（加 `--pretrained` 加载器）** 开始。
