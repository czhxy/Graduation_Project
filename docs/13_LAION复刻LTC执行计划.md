# LAION 复刻 LTC 执行计划

> **建立**：2026-11-30（W2 第 1 天）
> **目标**：把主干从 OpenAI ViT-B/16 切到 **LAION `laion2b_s34b_b88k`**，使用 **论文 prompt** 与 **官方 CLIP_LTC 代码**，完整复刻 LTC 的「定位 + MA + KI」；先做 Phase 1 验证可行性，成功后再决定是否全局迁移。
> **关联**：`third_party/CLIP_LTC/`、`docs/12_LTC代码部署说明.md`、`docs/11_优先任务单.md` P0-1 问题 2、ADR-012/013/017/018。
>
> **2026-12-01 状态**：Phase 1 已通过（LAION 基线 val 76.81/55.64、test 75.46/58.85）；主线已全局迁移到 LAION；W7–W12 与方案 B（union + MA+KI）均已完成，结果见 `docs/14` 与 `paper/00_开题/LAION_W7-W12_结果快照_2026-12-01.md`。本文件保留为执行计划存档，不再作为待办依据。

---

## 0. 目标与成功标准

| 项 | 定义 |
|---|---|
| 复刻对象 | 官方 `compute_prs.py`（PRS 特征）+ `main_bg.py`（Baseline / LTC）|
| 权重 | `laion2b_s34b_b88k`（LAION-2B，ViT-B/16）|
| prompt | **`A photo of a {class}`**（论文附录原句：大写 A、带冠词 a、无句号）|
| 干预 | MA（`ablate(...,'mean')`）+ KI（`rs_ortho(...,mode='accept')`）|
| 评估 | WG（=WGA）、Avg、Gap；四组计数 |
| 成功 | ① pkl 形状/有限性正确；② Baseline 与 LTC 的 WG/Avg 与论文表 1 的 ViT-B/16 差距 **≤ 2pp** 或可解释；③ 命令、日志、run_id 齐全 |
| 失败/回退 | Baseline 与论文差 **> 3pp** 且查不出原因 → 暂停全局迁移，回退「OpenAI 主线 + LAION 附录」|

> 注意：论文正文只写 “We evaluate on OpenCLIP”；官方代码默认 LAION、硬编码头也是 LAION 口径。因此“同代码 + 同权重 + 同 prompt”是当前可执行的最 faithful 复刻。

---

## 1. 现状盘点（2026-11-30）

| 项 | 实测 | 结论 |
|---|---|---|
| `ltc` 环境 | Python 3.10.22 / torch 2.4.0+cu124 / numpy 1.26.4 / CUDA True | ✅ 可用 |
| LAION 权重 | `C:\Users\cz\.cache\huggingface\hub\models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K`，599 MB | ✅ 已缓存，无需下载 |
| 模型冒烟 | 149,620,737 参数；`logit_scale=100.0000076` | ✅ |
| 数据 | train 4795 / val 1199 / test 5794；四组 3498/184/56/1057（train） | ✅ 与项目一致 |
| 官方实现 | `utils/misc.py::ablate`（MA，作用于 PRS 贡献）；`utils/roboshot.py::rs_ortho(mode='accept')`（KI） | ✅ 全链路已实现 |
| 论文头（ViT-B/16） | `Z_SY=[(10,10),(11,3)]`；`Z_Y=[(11,5),(10,2)]` | ✅ 与论文 L10H10/L11H5 对得上 |
| 现有 OpenAI pkl | `output_dir/binary_waterbirds/ViT-B-16*.pkl`（1.5/0.39/1.86 GB） | ⚠️ **不能覆盖**，LAION 写入 `output_dir_laion/` |
| 选头口径 | 官方 `main_bg.py` 默认 train 选头；论文 LTC 为 val 优化 | ⚠️ 待定（D1）|

---

### 1.1 官方代码最小 patch（`third_party/` 不进 git，必须在此留档）

`third_party/CLIP_LTC/` 被 `.gitignore` 排除；为了让 LAION 复刻可重建，改动如下：

| 文件 | 改动 |
|---|---|
| `compute_prs.py` | 新增 `--pretrained`（覆盖 `model_pretrained_dict`）、`--prompt_template`（用 `{class}` 占位）；`zero_shot_classifier` 增加 `template_str` 参数，默认仍为官方 `A photo of {class}` |
| `main_bg.py` | 新增 `--input_dir`、`--tag`、`--pretrained`、`--select_split {train,val}`、`--eval_split {train,val,test}`；`_load_bg(split)` 统一按 split 读取 pkl |
| `code/scripts/13_background_probe.py` | 新增 `--pretrained`、`--run-tag`；非 `openai` 时走 `open_clip.create_model_and_transforms`（HF 默认缓存） |
| `code/scripts/16_swap_score.py` | 新增 `--pretrained`、`--prompt-template`、`--run-tag`；有 run-tag 时写 `swap_score_<tag>.csv`，不覆盖 OpenAI 的 `swap_score.csv` |

## 2. 决策点（待你确认）

| 编号 | 问题 | 推荐 | 状态 |
|---|---|---|---|
| **D1** | 复刻口径：官方代码（train 选头）/ 论文 LTC（val 选头）/ 两套都跑 | **两套都跑，论文 val 口径为主** | ✅ 2026-11-30 用户确认 |
| **D2** | prompt 精确写法 | **`A photo of a {class}`**（论文原句） | ✅ 按你的指示采用 |
| **D3** | 执行范围：先 Phase 1 / 直接全局迁移 / 双轨 | **先 Phase 1，成功再迁移** | ✅ 2026-12-01 用户指定 **LAION 主线**；W7–W12 迁移见 `docs/14_LAION_W7-W12_重跑记录.md` |
| **D4** | LAION 复刻是否在 test 评一次 | **允许新条件评一次**；旧 OpenAI test 作“骨干敏感性/预实验”，不混表 | ✅ 2026-11-30 用户确认 |

---

## 3. 阶段与步骤

### Phase 0 · 准备与隔离（0.5 天，基本完成）

| 步骤 | 内容 | 状态 |
|---|---|---|
| P0-1 | 新建 `third_party/CLIP_LTC/output_dir_laion/binary_waterbirds/`，旧 OpenAI pkl 原地不动 | ✅ |
| P0-2 | 官方代码最小 patch：`compute_prs.py` 加 `--pretrained`、`--prompt_template`；`main_bg.py` 加 `--input_dir`、`--tag`、`--pretrained` | ✅ |
| P0-3 | LAION 加载 + 论文 prompt 冒烟：149.6M、logit_scale=100、分类器 (512,2) | ✅ |
| P0-4 | 论文 prompt vs 官方 prompt 的文本向量余弦：0.917 / 0.878 | ✅ 必须重算分类器 |
| P0-5 | 数据 split / 四组计数核对 | ✅ |

### Phase 1 · LTC 复刻（2–3 天）

| 步骤 | 内容 | 产出 | 验收 |
|---|---|---|---|
| P1-1 | `compute_prs.py` 跑 LAION train / val / test | `output_dir_laion/binary_waterbirds/ViT-B-16{,_val,_test}.pkl` | 3 个 pkl 齐全 |
| P1-2 | pkl 校验：`(N,12,12,512)` / `(N,13,512)`、finite、labels、classifier 与论文 prompt 一致 | 校验日志 | 全部 PASS |
| P1-3 | val 上跑 Baseline（官方 `get_group_perf`） | `results/laion_repro/` | WG/Avg 与论文 ZS 行对照 |
| P1-4 | LTC（硬编码论文头）：MA on `Z_SY` + KI on `Z_Y` | 日志/CSV | WG/Avg 与论文 LTC 行对照 |
| P1-5 | 动态选头：train 选头（官方默认）与 val 选头（论文 LTC）各跑一次，比较头集合 | 选头表 | 头集合与论文头差异可解释 |
| P1-6 | test 评测（**D4 已确认：只评一次**）：Baseline / LTC(MA) / LTC(MA+KI) / LTC-no-ablate / random | CSV | 只评一次，登记 run_id |
| P1-7 | 复刻脚本 `code/scripts/40_ltc_laion_repro.py`：调用官方选头/MA/KI/指标函数，支持 `--select_split` / `--eval_split` / `--head_source`；用增量替换避免 clone 1.7 GB PRS | `code/results/csv/laion_ltc_repro.csv` | 一行一个 method，含 run_id/头集合/KPI |

### Phase 2 · 全局迁移（仅在 Phase 1 通过后，约 1 周）

- `code/configs/base.yaml` 增 `profile: laion`（权重、prompt、路径、输出目录）；
- `src/eval/zeroshot.py`、`src/intervene/ablation.py`、`src/scoring/*` 适配 LAION；
- 重跑：B0/B2/B3/B5、S46 test 基线、S48–S50 换景、W7–W12 选头/六组/复评；
- 旧 OpenAI 结果保留为「骨干敏感性/预实验」，不与新表混。

### Phase 3 · 文档与收口（3–5 天）

- 更新 `docs/12`（patch 说明）、`进度.md`（ADR：LAION 迁移）、`docs/11`（任务状态）；
- 重新生成表 C/D/E 与图；
- 12-01 向导师汇报：复刻口径、prompt 变化、test 纪律。

---

## 4. 命令清单（可直接复制）

> 工作目录：`C:\Users\cz\Desktop\Graduation_Project\third_party\CLIP_LTC`
> Python：`F:\anaconda\envs\ltc\python.exe`
> 建议加 `HF_HUB_OFFLINE=1`，避免每次启动都去 huggingface.co 做 HEAD 检查（权重已缓存）。
> **本机实测（2026-11-30）**：`num_workers=2` + 仅 2.2 GB 空闲内存时，首个 batch 会 CUDA OOM（WDDM 主机内存不足）；改用 `num_workers=0` + `CUDA_MODULE_LOADING=LAZY` 后正常（约 3.0 it/s）。`expandable_segments` 在 Windows 上不支持，会告警但不影响运行。

```bash
# P1-1 train（约 25–40 min，batch 1）
HF_HUB_OFFLINE=1 F:/anaconda/envs/ltc/python.exe compute_prs.py \
  --model ViT-B-16 --dataset binary_waterbirds --data_path ../imagenet \
  --output_dir ./output_dir_laion --batch_size 1 --num_workers 0 \
  --pretrained laion2b_s34b_b88k \
  --prompt_template "A photo of a {class}"

# P1-1 val（约 8–12 min）
... --val ...

# P1-1 test（约 30–40 min；只算特征，不算指标）
... --test ...

# P1-4 LTC（硬编码论文头，MA+KI），val 示例
HF_HUB_OFFLINE=1 F:/anaconda/envs/ltc/python.exe main_bg.py \
  --model ViT-B-16 --dataset binary_waterbirds \
  --input_dir ./output_dir_laion --tag laion_val --pretrained laion2b_s34b_b88k
```

> `main_bg.py` 默认加载 **train** pkl 做选头、**test** pkl 做评估；val 评估需按 P1-3 单独跑（或改 `load_bg_ds` 的 split）。D1 确认后再定。

---

## 5. 验收与回退

| 检查点 | 通过条件 | 不过怎么办 |
|---|---|---|
| P1-2 pkl | 形状/finite/labels/classifier 全对 | 查 `compute_prs` 的 prompt 与 split |
| P1-3 Baseline | 与论文 ZS 行差距 ≤2pp | 先查 prompt/预处理/类别顺序 |
| P1-4 LTC | LTC > Baseline，方向与论文一致 | 查 MA/KI 头与 `rs_ortho` 调用 |
| P1-5 选头 | 动态头与论文硬编码头有交集，差异可解释 | 记录，不强行改 |
| 总体 | Baseline 差距 ≤2pp 且 LTC 增益方向一致 | 差距 >3pp 且无法解释 → 回退 OpenAI 主线 + LAION 附录 |

---

## 6. 时间表

| 阶段 | 内容 | 预计 |
|---|---|---|
| Phase 0 | 隔离/patch/冒烟 | 0.5 天（已完成）|
| Phase 1 | PRS + val 复刻 + 选头对照 | 2–3 天 |
| Phase 1→2 决策 | 看 Baseline/LTC 差距 | 0.5 天 |
| Phase 2 | 全局迁移 | 5–7 天 |
| Phase 3 | 文档/表格/汇报 | 3–5 天 |

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| 覆盖旧 OpenAI pkl | 固定写 `output_dir_laion/`，`main_bg --input_dir` 指向它 |
| HF 联网超时 | `HF_HUB_OFFLINE=1`；权重已在缓存 |
| 8 GB 显存 OOM | batch 1、`num_workers 2`；必要时 `CUDA_MODULE_LOADING=LAZY` |
| prompt 与论文差一个 `a` | 使用 `A photo of a {class}`，并在 pkl classifier 里核对 |
| 选头口径混淆 | D1 确认；两套都跑时分别命名 `ltc_train`/`ltc_val` |
| test 重复评测 | D4 确认前只评 val；test 一次后登记，不再重跑 |
| 论文数字对不上 | 允许 ≤2pp 差距；>3pp 先查数据/prompt/预处理，再回退 |

---

## 8. 变更记录

| 日期 | 内容 | 产物 |
|---|---|---|
| 2026-11-30 | 建立本计划；完成 Phase 0（隔离、patch、LAION + 论文 prompt 冒烟、数据核对） | 本文件、`output_dir_laion/` |
| 2026-11-30 | 首次 PRS 在首个 batch CUDA OOM（主机内存仅 2.2 GB 空闲）；改 `num_workers=0` + `CUDA_MODULE_LOADING=LAZY` 重试成功，train 约 3.0 it/s | `logs/laion_prs_20261130_retry.txt` |

---

## 9. Phase 1 首轮结果（2026-11-30 23:30）

**pkl 校验**：train `(4795,12,12,512)`、val `(1199,...)`、test `(5794,...)`，全部 finite；labels `(N,3)`；classifier `(512,2)`。

### val（1,199）

| 选择口径 | 方法 | WG | Avg | Gap |
|---|---|---|---|---|
| — | Baseline | 55.64 | 76.81 | 21.17 |
| train | MA-dynamic | 69.17 | 80.32 | 11.14 |
| train | LTC-dynamic（MA+KI） | 70.68 | 79.23 | 8.56 |
| train | LTC-paper | 70.82 | 77.81 | 7.00 |
| train | Random-MA（3 seeds 均值） | 56.39 | 77.04 | 20.65 |
| val | LTC-dynamic | 66.17 | 78.57 | 12.40 |

### test（5,794，唯一一次；val 选头）

| 方法 | WG | Avg | Gap |
|---|---|---|---|
| Baseline | 58.85 | 75.46 | 16.61 |
| MA-dynamic | **70.72** | 79.05 | 8.33 |
| LTC-dynamic（MA+KI） | 69.63 | 78.25 | 8.63 |
| KI-only-dynamic | 64.80 | 77.80 | 13.01 |
| Random-MA（3 seeds 均值） | 59.61 | 75.78 | 16.17 |
| MA-paper | 68.07 | 78.86 | 10.79 |
| LTC-paper | 67.72 | 75.63 | 7.91 |

### 论文表 1（ViT-B/16，Waterbirds）对照

| 方法 | WG | Avg | Gap |
|---|---|---|---|
| ZS | 49.7 | 72.1 | 22.4 |
| LTC（表中第一行） | 61.8 | 72.0 | 10.2 |
| LTC\*（表中第二行，疑似主结果） | 73.3 | 74.6 | 1.3 |

### 观察

1. **MA 分支有效**：test WG 从 58.85 升到 70.72（+11.87pp），随机同 k 仅 +0.76pp；定位到的头确实携带背景信息。
2. **KI 分支尚未复现出增益**：test LTC（69.63）低于 MA（70.72）；val 上 train 选头时 LTC 略高（70.68 vs 69.17），val 选头时反而更低（66.17 vs 69.17）。与论文“LTC > MA”的方向不一致。
3. **绝对数字有差距**：LAION baseline WG 58.85，比论文 ZS 49.7 高 9.2pp；因此不能直接逐位对比，需先查 prompt/分类器/权重口径。
4. **KI 可能的问题**：论文 KI 用 GPT-4o 生成的概念向量；官方代码用 Roboshot `rs_ortho(accept)` 近似；目标头集合（dynamic 选出 3 个 vs 论文 paper 头 2 个）也不同。下一步先对照官方 `main_bg.py` 在同一 val pkl 上的输出，再决定 KI 是否按论文公式重写。

**结论**：Phase 1 的「PRS + 选头 + MA」已跑通；「完整 LTC（MA+KI）」尚未复现出论文方向，暂不宣称复刻成功。W04 第 6 节的数字已有 LAION 版本，但 KI 需进一步排查。

### 官方 `main_bg.py` 对拍（2026-11-30 23:45，val，select=val）

| 方法 | 官方 main_bg | 本脚本 wrapper | 是否一致 |
|---|---|---|---|
| Baseline | 55.6 / 76.8 / 21.2 | 55.64 / 76.81 / 21.17 | ✅ |
| Ablate（MA） | 69.2 / 80.3 / 11.1 | 69.17 / 80.32 / 11.14 | ✅ |
| LTC（MA+KI） | 66.2 / 78.6 / 12.4 | 66.17 / 78.57 / 12.40 | ✅ |
| LTC-no-ablate（KI-only） | 60.9 / 77.8 / 16.9 | 60.90 / 77.81 / 16.91 | ✅ |

**结论**：wrapper 与官方实现逐项一致，KI 的“LTC < MA”不是脚本 bug，而是官方代码在本项目 LAION + `A photo of a {class}` 下的真实结果。

### KI 差异的初步定位

1. 官方代码的 KI 用 **Roboshot 的 `rs_ortho(accept)`** 近似；论文的 KI 用 **GPT-4o 生成的类别判别概念向量**。两者不是同一套文本方向。
2. 用 **论文硬编码目标头** `Z_Y=[(11,5),(10,2)]` 时，val 上 KI 有增益（LTC-paper 70.82 vs MA-paper 67.67，+3.15pp）；用 **dynamic val 选出的 3 头**（含 `(11,4)`）时 KI 反而下降（66.17 vs 69.17）。**目标头集合是 KI 成败的关键变量**。
3. test 上 LTC-paper 67.72 vs MA-paper 68.07，KI 基本中性偏负（−0.35pp，接近噪声）。

### 第 1 步 KI 小扫描结果（2026-11-30 23:10，val，未动 test）

扫描 `41_ki_val_sweep.py`：2 个 bias 集合 × 7 个 target 集合 × accept_no 0..2，共 42 行。
**只有 `paper_top2 = [(11,5),(10,2)]` 能稳定超过 MA（3/3 accept_no 全为正）**：

| bias 集合 | accept_no | LTC WG | LTC Avg | ΔWG vs MA | ΔAvg vs MA |
|---|---|---|---|---|---|
| paper `[(10,10),(11,3)]` | 0 | 70.82 | 77.81 | +3.15 | −2.84 |
| paper | 1 | 74.25 | 77.48 | +6.58 | −3.17 |
| paper | 2 | 72.96 | 80.32 | +5.29 | −0.33 |
| dynval `[(10,10),(11,6),(11,3)]` | 0 | 74.03 | 77.65 | +4.86 | −2.67 |
| dynval | 1 | 75.32 | 77.23 | +6.15 | −3.09 |
| **dynval** | **2** | **75.32** | **80.90** | **+6.15** | **+0.58** |

关键观察：

1. **目标头必须是论文的两个 `Z_Y` 头** `[(11,5),(10,2)]`；只用 top-1 `[(11,5)]` 时 KI 反而把 WG 拉低约 12.7pp，top-3/dynamic 3 头也下降。
2. **KI 的收益来自抬升最差组**：dynval/paper_top2/acc2 的 `waterbird_on_land` 从 MA 的 69.17 → 80.45（+11.28pp），代价是 `landbird_on_water` 77.47 → 75.32（−2.15pp）、`landbird_on_land` 87.15 → 84.37（−2.78pp）。
3. **推荐配置**：`bias = val 选出的 dynamic P_S`，`target = paper Z_Y [(11,5),(10,2)]`，`accept_no = 2`；val **WG 75.32 / Avg 80.90**，相对 MA **+6.15 / +0.58pp**，3 个 accept_no 均正。
4. **第 2 步（重写 KI）暂不触发**：第 1 步已稳定超过 MA；若后续 test 复评仍不理想，再按论文表 11–15 重写 KI。
5. **test 未重跑**：本轮 test 仍是 D4 登记的那一次（dynamic 3 头，LTC 69.63）；新配置的 test 数字需要重新登记并由你确认后才能跑。

**鲁棒性检查（2026-11-30 23:25）**：把 bias 换成 **train 选出的 dynamic P_S**，结论不变——`dyntrain / paper_top2` 同样 **3/3 accept_no 全正，min ΔWG = +4.86pp**。三种 bias 集合（paper / dynval / dyntrain）配 `paper_top2` 都稳定超过 MA，说明结论不依赖选头 split。

结果文件：`code/results/csv/laion_ki_sweep_val.csv`（42 行）、`laion_ki_sweep_val_v2.csv`（63 行，含 dyntrain）、`laion_ki_best_val.csv`（6 行）、`logs/laion_ki_sweep_val*.txt`；主复刻脚本已加 `LTC-dynbias+paperZ` 行（val WG 75.32 / Avg 80.90）。

### 第二次 test 评测登记（2026-11-30 23:35，用户确认后执行）

- **登记原因**：第 1 步 KI 扫描在 val 上稳定超过 MA（3 个 bias × 3 个 accept_no），用户明确要求做第二次 test 评测。
- **配置**：`bias = dynval P_S [(10,10),(11,6),(11,3)]`；`target = paper Z_Y [(11,5),(10,2)]`；`accept_no = 2`；`LTC = MA + KI`。
- **run_id**：`20261130_laion_ltc_select-val_eval-test_accept2_seed42_test_round2_ki_best`
- **一次性**：本次 test 只评一次；round1 的 test 结果已冻结在 `paper/00_开题/LAION复刻_第一轮结论_2026-11-30.md`，两轮分开报，不混表。
- **同时评估**：Baseline / MA-dynamic / LTC-dynamic / KI-only / Random-MA（3 seeds）/ MA-paper / LTC-paper / **LTC-dynbias+paperZ**。

**第二轮 test 结果（2026-11-30 23:45）**

| 方法 | WG | Avg | Gap |
|---|---|---|---|
| Baseline | 58.85 | 75.46 | 16.61 |
| MA-dynamic | 70.72 | 79.05 | 8.33 |
| LTC-dynamic（accept2） | 59.19 | 78.86 | 19.67 |
| KI-only-dynamic | 55.92 | 78.53 | 22.61 |
| Random-MA（3 seeds 均值） | 59.61 | 75.78 | 16.17 |
| MA-paper | 68.07 | 78.86 | 10.79 |
| LTC-paper（accept2） | 71.35 | 78.55 | 7.19 |
| **LTC-dynbias+paperZ（推荐）** | **73.13** | **78.56** | **5.44** |

**结论**：推荐配置在 test 上 **WG 73.13**，比 MA-dynamic **+2.41pp**、比第一轮 LTC-dynamic **+3.50pp**；代价是 Avg −0.49pp。`waterbird_on_land` +13.08pp，`landbird_on_land` −5.32pp；新最差组变为 `landbird_on_water`（73.13）。完整对照见 `paper/00_开题/LAION复刻_第二轮test结论_2026-11-30.md`。test 至此共评 2 次，不再重跑。

### 下一步（按优先级）

1. **W04 第 4–6 节 LAION 版已补齐**：baseline/四组/误差、B1/B2、换景 val/test、LTC+MA+KI val/test 与 4 张图均已完成；汇总见 `paper/00_开题/W04_LAION+KI_复刻结果_2026-11-30.md`。
2. **B3 独立场景已补（2026-12-01）**：导师让自行找数据；用 Intel Image Classification `seg_test`（510 水 + 510 陆）完成，结果见 `paper/00_开题/B3_独立场景背景识别_2026-12-01.md`；许可为 copyright-authors，数据不进 git。
3. **论文式 KI（fallback）**：当前用官方 `rs_ortho(accept)` 已稳定超过 MA；若审稿要求严格按论文 GPT-4o 概念向量，再从 PDF 表 11–15 提取 `Z_Y` 文本特征重写 KI。非当前阻塞。
4. **test 不再重跑**：round1/round2 共 2 次；后续任何 KI 改动只在 val 验证，重评 test 需重新登记并由用户确认。
5. **M4 冻结决策**：用户已指定 **LAION 为主线**（2026-12-01）；后续不再改权重/prompt；旧 OpenAI 结果保留为“骨干敏感性/预实验”。W7–W12 项目侧迁移按 `docs/14_LAION_W7-W12_重跑记录.md` 执行。
