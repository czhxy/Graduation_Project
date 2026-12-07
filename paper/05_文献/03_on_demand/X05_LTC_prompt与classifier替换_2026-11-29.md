# X05 OpenAI pkl：prompt 的作用与 classifier 替换

> **日期**：2026-11-29
> **关联**：`paper/05_文献/01_core/02_CLIP_2021_精读笔记.md`（CLIP 张量流）、`docs/12_LTC代码部署说明.md`（LTC 部署）
> **用途**：记录把 LTC 官方 pkl 的文本分类器换成本项目固定 prompt 的原因、做法与影响，避免后续误读基线数字。
>
> **口径提示（2026-12-07）**：本文记录的是 **OpenAI 权重 pkl 的历史口径**，当时项目用 `"a photo of a {class}."`（小写、带句号）。当前 LAION 主实验（论文主线）已改为 LTC 论文原句 `"A photo of a {class}"`（大写 A、无句号）；本文的差异对比只用于解释历史，不要与 LAION 主表混用。

---

## 1. prompt 在 CLIP 张量流里的位置

CLIP 是双塔：图像塔与文本塔各输出 512 维向量。prompt 只进**文本塔**，不进入左侧 ViT 图像塔。

```text
prompt 字符串（"a photo of a landbird."）
   │ tokenizer（BPE，≤76 token，加 [SOS]/[EOS]）
   ▼
Text Transformer（12 层、512 宽、8 头）
   │ 取 [EOS] 位置激活（512 维）
   ▼
LayerNorm → 线性投影 512→512 → L2 归一化
   ▼
T_e（512 维文本 embedding）        ← prompt 的影响在这里定型
   │
   ▼
底部零样本分类：
I_e @ T_e^T → [1, K] → softmax → argmax
```

对应 `01_core/figures/02_CLIP_ViT_tensor_flow.png`：右侧文本塔（`文本 tokens → Text Transformer → [EOS] → 投影 → T_e`）＋底部相似度分类。prompt 决定的是**列**（每个类别一条 `T_e`），图像决定的是**行**（`I_e`）。

作用一句话：**prompt 是文本塔的输入，负责生成分类器权重 `T_e`；它不参与图像塔前向，也不被头级干预修改。**

---

## 2. 为什么要替换 LTC pkl 里的 classifier

本项目用官方 `compute_prs.py` 在 **OpenAI 权重**上把每条图像的头/层贡献存进 pkl，同时存一个 `classifier`（`512×2`，两条文本向量）。官方实现使用的 prompt 是：

```text
"A photo of landbird"   /   "A photo of waterbird"
```

而当时项目约定固定（历史 OpenAI 口径）：

```text
"a photo of a {class}."  →  "a photo of a landbird." / "a photo of a waterbird."
```

> 当前 LAION 主实验已改用 `"A photo of a {class}"`（大写 A、无句号）；本节的历史对比不要与主表混用。

两者会得到不同的 `T_e`，因此分类边界不同。不统一 prompt，LTC 的基线与我方 B0 就不在同一尺度上，后续“同 k 对比”会混入 prompt 差异。

---

## 3. 替换与不替换的实测差异（OpenAI ViT-B/16，val 1,199）

| 口径 | overall | 水鸟·水面 | 水鸟·陆地 | 陆鸟·陆地 | 陆鸟·水面 | WGA |
|---|---:|---:|---:|---:|---:|---:|
| LTC 默认 prompt | 75.15% | 72.18% | 41.35% | 96.15% | 64.59% | **41.35%** |
| 历史项目 prompt（小写带句号） | 79.32% | 55.64% | 21.05% | 98.29% | 83.69% | **21.05%** |

差异：overall **4.2 个百分点**，WGA **20 个百分点**，四组准确率完全重排。若不替换：
- LTC 基线 WGA 看起来是 41%，我方 B0 是 21%，会误以为“LTC 本身更公平”，其实只是 prompt 不同；
- LTC 在 train 上按另一条决策边界选“偏置头”，与我方方法选出的头不可比；
- 后续并集 vs LTC 的同 k 比较会变成“不同 prompt + 不同选头”的混合比较，结论无效。

替换后，val 上 LTC 基线精确回到 **79.32% / WGA 21.05%**（951/1199），与 B0 完全一致。

---

## 4. 替换影响什么、不影响什么

pkl 字段：

| 字段 | 含义 | 受 prompt 影响 |
|---|---|---|
| `attn` | 每个头对 CLS 的贡献 `(N,12,12,512)` | **不受**（纯图像前向） |
| `mlp` | 每层 MLP 贡献 `(N,13,512)` | **不受** |
| `labels` | 类别 / 组别 / 背景 | 不受 |
| `classifier` | 两条文本向量 `(512,2)` | **由 prompt 决定** |

`classifier` 用在三处：
1. 算 baseline 预测 → 判断 train 上哪些样本判对/判错；
2. 由判对/判错集合算头重要性（`get_counts` / `get_impt_heads`），**决定选中哪些头**；
3. val/test 上算 baseline 与消融后的 acc/WGA。

因此替换 classifier **不改变头贡献张量**，但会改变选头集合与所有评估数字；必须对 train/val/test **一致**替换。

---

## 5. 本项目的做法

1. 用 clipbg 环境的 OpenAI ViT-B/16 与历史项目 prompt（`"a photo of a {class}."`；任务书未规定）生成两条文本向量，存为
   `third_party/CLIP_LTC/_classifier_task_prompt.npy`（`512×2`，行顺序 `[landbird, waterbird]`）；
2. 用 `code/scripts/18_ltc_repro_eval.py --classifier-npy ...` 在内存中覆盖 pkl 的 `classifier`，**不重算** `attn/mlp`；
3. 选头与评估全部在该分类器下进行，与 B0 同 prompt、同类别顺序、同预处理。

---

## 6. 注意与边界

- **不是复现论文的绝对数字**：论文用 LAION 权重与官方 prompt，头编号也是那套设置下选的；本项目是“OpenAI ViT-B/16 + 历史项目 prompt”下的重新定位，符合任务书“以预训练 CLIP ViT-B/16 为对象复现 LTC 定位与抑制”，但论文中必须写明是同口径适配，不能声称复现了论文的原始头编号。
- 若目标是复现论文表格数字，应使用官方 prompt/LAION；若目标是本项目的方法对照基线，应使用项目约定的 prompt（当前 LAION 主实验为 `"A photo of a {class}"`；本文历史 OpenAI 段为 `"a photo of a {class}."`）。
- 2026-11-30 状态：train/val/test 的 PRS 均已完成（1.5 GB / 368 MB / 1.86 GB），保存已改为预分配数组；train 动态选 3 头后，val **PRS 贡献编辑** 80.98%/WGA 25.56%（baseline 79.32/21.05），test 81.50%/28.82%（baseline 79.39/23.52）。完整结果见 `code/results/csv/ltc_repro.csv`；**这是表征贡献编辑，不是前向 MA**。
