# 03 GroupDRO / Waterbirds（ICLR 2020）精读笔记

> **原文**：Sagawa, Koh, Hashimoto, Liang. *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization*, ICLR 2020.
> **本地 PDF**：`paper/05_文献/00_原文PDF/Distributionally Robust Neural Networks for Group Shifts.pdf`
> **arXiv**：`1911.08731`
> **状态**：🟡 第一遍读完 §2 / §2.1 / §3.1 / Appendix C.1（2026-11-29）
> **对应**：W2 · S34；本课题**只用 Waterbirds 数据集与 WGA 指标，不复现 GroupDRO 训练**。

> **一句话概括**：平均准确率高不代表模型好；Waterbirds 用「鸟的种类 × 背景」构造四组，GroupDRO 用最差组损失训练，而真正把最差组准确率拉起来的关键是**正则化**。

---

## 0. 元信息

| 项 | 内容 |
|---|---|
| 题目 | Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization |
| 作者 | Shiori Sagawa, Pang Wei Koh, Tatsunori B. Hashimoto, Percy Liang |
| 出处 | ICLR 2020 |
| 类型 | 核心（任务书文献 3） |
| 阅读日期 | 2026-11-29 |
| 对应周次 | W2 · S34 |
| 本课题用途 | Waterbirds 四组定义 + worst-group accuracy（WGA）指标；不复现训练 |

---

## 1. 它解决什么问题

- 标准训练最小化**平均损失**；模型可以在平均准确率很高时，仍在少数/ atypical 组上表现很差。
- 当数据里存在**虚假相关（spurious correlation）**时，模型会利用“捷径”：
  - 例如 Waterbirds 里“水鸟 → 水面”“陆鸟 → 陆地”在训练集里高度相关；
  - 模型可能只看背景，不看鸟。
- 论文的目标：在**组偏移（group shift）**下，优化**最差组**的表现，而不是只看平均。
- 关键结论：对过参数化网络，**朴素 GroupDRO 不够**；必须配合强正则化（强 L2、early stopping），worst-group accuracy 才会显著提升。

---

## 2. 方法

### 2.1 组、最差组风险与 GroupDRO 目标

训练数据带组标签：$(x,y,g)$，其中 $g\in\{1,\dots,m\}$。
每个组对应一个分布 $P_g$；最差组风险定义为：

$$
R(\theta)=\max_{g\in\{1,\dots,m\}}\mathbb{E}_{(x,y)\sim P_g}\left[\ell(\theta;(x,y))\right]
$$

GroupDRO 的经验目标：

$$
\hat\theta_{\mathrm{DRO}}
=\arg\min_{\theta}\max_{g}\mathbb{E}_{(x,y)\sim\hat P_g}\left[\ell(\theta;(x,y))\right]
$$

也就是说：**不是最小化平均损失，而是最小化“当前最差那一组”的损失。**

> 注意：组标签只在训练时可用；测试时模型不能直接用 $g$。

### 2.2 怎么优化：组权重 $q$ + 指数梯度

把 minimax 目标写成：

$$
\min_{\theta}\sup_{q\in\Delta_m}\sum_{g=1}^{m}q_g\mathbb{E}_{(x,y)\sim P_g}\left[\ell(\theta;(x,y))\right]
$$

- $q$ 是组上的分布，高损失组获得更大的 $q_g$；
- 训练时交替更新：
  - 对 $q$ 做**指数梯度上升**（exponentiated gradient ascent）；
  - 对 $\theta$ 做 SGD，并按 $q_g$ 加权。
- 直观理解：**哪个组当前损失大，就把更多训练注意力放到哪个组。**

论文 Algorithm 1 的核心更新：

```text
q'_g = q_g * exp(eta_q * loss)
q = q' / sum(q')
theta = theta - eta_theta * q_g * grad(loss)
```

### 2.3 为什么“正则化”是关键

论文的核心发现：

- 过参数化网络可以完美拟合训练集；如果训练损失为 0，ERM 和 DRO 在训练集上都已经“最优”，DRO 并不能自动改善测试集的最差组。
- 真正的问题是最差组的**泛化 gap**，不是训练损失。
- 因此要配合：
  - 更强的 $\ell_2$ 正则；
  - early stopping；
  - group adjustments（按组大小修正）。
- Group adjustment 的形式：

$$
\hat\theta_{\mathrm{adj}}
=\arg\min_{\theta}\max_{g}\left\{
\mathbb{E}_{(x,y)\sim\hat P_g}[\ell(\theta;(x,y))]
+\frac{C}{\sqrt{n_g}}
\right\}
$$

其中 $n_g$ 是组大小，$C$ 是容量常数。
直观理解：**小样本组更容易过拟合，所以给它额外的“惩罚/关注”。**

### 2.4 Waterbirds 数据集怎么构造

论文用 CUB + Places 构造 Waterbirds：

- 鸟来自 **CUB-200-2011**；
- 背景来自 **Places**；
- 鸟的标签 $Y=\{\text{waterbird},\text{landbird}\}$；
- 背景属性 $A=\{\text{water background},\text{land background}\}$；
- 因此 $m=|A|\times|Y|=4$ 组。

**训练集**（Appendix C.1）：

- 95% 的水鸟放在水面，5% 放在陆地；
- 95% 的陆鸟放在陆地，5% 放在水面；
- 所以“水鸟-水面”“陆鸟-陆地”是多数组，“水鸟-陆地”“陆鸟-水面”是少数组；
- 论文报告训练集 $n=4795$，最小的一组是 **waterbirds on land，56 张**。

**验证/测试集**：

- 把水鸟/陆鸟**平均分配**到水面/陆地；
- 这样 rare group 的数量足够，WGA 才有统计意义。

**本课题的四组顺序**（固定，见 `configs/base.yaml`）：

1. `waterbird_on_water`
2. `waterbird_on_land`
3. `landbird_on_land`
4. `landbird_on_water`

**本课题实测样本数**（以 `code/results/csv/group_stats.csv` 为准）：

| split | 四组数量（按上面顺序） |
|---|---|
| train | 1057 / 56 / 3498 / 184 |
| val | 133 / 133 / 467 / 466 |
| test | 642 / 642 / 2255 / 2255 |

> 不要照抄网上或论文里的数字；论文的 4795 是训练集总数，本课题用官方包实测值。

---

## 3. Worst-group accuracy（WGA）与实验结论

### 3.1 定义

对每个组 $g$：

$$
\mathrm{Acc}_g=\frac{\text{第 }g\text{ 组判对的样本数}}{\text{第 }g\text{ 组样本数}}
$$

Worst-group accuracy：

$$
\mathrm{WGA}=\min_{g\in\{1,2,3,4\}}\mathrm{Acc}_g
$$

平均准确率：

$$
\mathrm{AvgAcc}=\frac{\sum_g n_g\mathrm{Acc}_g}{\sum_g n_g}
$$

区别：

- **平均准确率**按样本数加权，多数组主导；
- **WGA**只看最差的那一组，少数组差就会暴露。

### 3.2 论文的关键数字

- Waterbirds 上 ERM（ResNet-50）：
  - 平均测试准确率 **97.3%**；
  - worst-group 准确率 **60.0%**。
- 也就是说：**平均 97.3% 的模型，最差组只有 60.0%**；多数样本做对，少数错配组被背景带偏。
- 朴素 DRO（不加正则）与 ERM 类似：训练损失接近 0 时，DRO 也不会自动变好。
- 强正则化 DRO 才能显著提升 WGA；论文报告在 Waterbirds 上可到 **86.0%**（同一设置下 ERM 为 6.7%）。
- Group adjustments（Table 2）在 Waterbirds 上：
  - 平均准确率 96.6% → 93.7%；
  - WGA 84.6% → 90.5%。
  - 说明：提升 WGA 可能要以一点平均准确率为代价。

> 这些数字只用来说明“平均高 ≠ 最差组高”，不要直接当成本课题 CLIP 的基线；本课题的基线要用 `03_smoke_clip.py` / 后续 eval 自己跑。

### 3.3 一句话解释“总体 95% 仍可能是坏模型”

因为 95% 可能全部来自多数组；少数组（水鸟在陆地、陆鸟在水面）可能只有 60%。
模型如果靠“水面→水鸟、陆地→陆鸟”的背景捷径，平均分很好看，但一换背景就错——这正是本课题要量化的东西。

---

## 4. 对本课题有什么用

### 4.1 可直接复用的

1. **Waterbirds 四组定义与顺序**：`waterbird_on_water / waterbird_on_land / landbird_on_land / landbird_on_water`。
2. **WGA 作为主指标**：四组准确率取 min；不要只报 overall accuracy。
3. **group shift / spurious correlation 的术语与动机**：开题报告“国内外研究现状”可以直接引用。
4. **“平均高不代表模型好”的实验证据**：Waterbirds 上 97.3% vs 60.0% 是最直观的例子。

### 4.2 需要改造/注意的

- **本课题不复现 GroupDRO 训练**：我们冻结 CLIP、只做推理与头级干预；GroupDRO 论文只提供数据集与指标。
- **WGA 要在四个固定组上算**；组顺序不能变，否则表格对不上。
- **验证集选 k，测试集只评一次**；WGA 也遵守这个纪律。
- **换景分数是 margin 变化，不是准确率**；不要和 WGA 混。
- 论文的 Waterbirds 是 CUB+Places 合成；本课题用官方 Waterbirds 包，样本数以上表实测为准。

### 4.3 可以写进论文哪里

- 第 1 章“研究背景”：虚假相关、group shift、平均准确率的局限；
- 第 2 章“数据集与评价指标”：四组定义、WGA 公式；
- 第 3 章“方法”：为什么主指标用 WGA，为什么还要看换景分数与背景识别。

---

## 5. 没读懂 / 待问

1. Group adjustment 的 $C$ 在 Waterbirds 上怎么选？论文给了 $\lambda=1.0$ 等设置，但我们不复现训练，只需知道它是“按组大小修正”。
2. 论文的 WGA 是在 group-balanced test 上算的；本课题的 test 四组数量是 642/642/2255/2255，WGA 直接用四组准确率取 min，是否需要再按组重加权？——按项目约定：**不重加权，直接取 min**。
3. 论文报告 86.0% / 6.7% 的具体正则化设置（L2 强度、early stopping）需要时再回查 §3.2 / Table 1；目前只记结论。

---

## 6. 下一步动作

1. 在后续 eval 代码里实现：
   ```python
   acc_g = correct_g / n_g
   wga = min(acc_g)
   ```
   并固定四组顺序。
2. 基线跑出来后，同时报 **overall accuracy + 四组 accuracy + WGA**；不要只报 overall。
3. 翻译选文：
   - 候选 **TextSpan**（ICLR 2024，arXiv `2310.05916`）已下载到 `paper/01_文献翻译/04_TextSpan_2024.pdf`；
   - 备选 **Sixteen Heads**（NeurIPS 2019）；
   - **12-01 周二汇报请导师确认**；确认前不开始全文翻译。
4. 把“Waterbirds 四组 + WGA”补进论文第 2 章底稿。

---

## 7. 引用信息

**GB/T 7714**

> SAGAWA S, KOH P W, HASHIMOTO T B, et al. Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization[C]//International Conference on Learning Representations (ICLR). 2020.

**BibTeX**

```bibtex
@inproceedings{sagawa2020groupdro,
  title     = {Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization},
  author    = {Sagawa, Shiori and Koh, Pang Wei and Hashimoto, Tatsunori B. and Liang, Percy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2020}
}
```
