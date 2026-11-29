# 补充文献清单（AI 检索补充）

> **建立日期**：2026-11-29
> **用途**：把 `00_原文PDF/` 里**尚未收录**的参考文献集中列出，明确区分「你原有的 PDF」与「AI 检索补充」。
> **规则**：以后引用文献时，文献名必须与 `00_原文PDF/` 下的 PDF 文件名**完全一致**；正文引用名 = 文件名去掉 `.pdf` 扩展名。
> **位置**：本清单放在 `paper/05_文献/`（可进 git）；PDF 仍放 `paper/05_文献/00_原文PDF/`（不进 git）。
> **重要**：标【AI 检索补充】的条目，是 AI 根据项目内 `tools/plan_spec.py` 的文献清单整理的，**不是你原来已有的 PDF**。
> 引用前请先下载原文核对；AI 不保证 DOI、页码、arXiv 号完全准确，**不要直接照抄本清单里的编号/页码**。

---

## 1. 本地已有 PDF（原有 + 本次补充）

| 编号 | 简称 | 引用名 = 本地 PDF 文件名（不含 `.pdf`） | 来源 | 状态 |
|---|---|---|---|---|
| 1 | ViT | `Transformers for Image Recognition at Scale` | 原有 | ✅ 已有 |
| 2 | CLIP | `CLIP` | 原有 | ✅ 已有 |
| 3 | GroupDRO / Waterbirds | `Distributionally Robust Neural Networks for Group Shifts` | 原有 | ✅ 已有 |
| 4 | TextSpan | `Interpreting CLIP's Image Representation via Text-Based Decomposition` | **【AI 检索补充】** | ✅ 已从 `paper/01_文献翻译/04_TextSpan_2024.pdf` 复制入库 |
| 5 | LTC | `3-Locate then Correct Debiasing Attention Heads in CLIP` | 原有 | ✅ 已有 |
| X01 | Attention | `Attention Is All You Need` | 原有（额外文献） | ✅ 已有 |
| X02 | ResNet | `ResNet` | 原有（额外文献） | ✅ 已有 |

> TextSpan 的 PDF 原本只在 `paper/01_文献翻译/04_TextSpan_2024.pdf`（翻译候选）。
> 2026-11-29 已复制一份到 `00_原文PDF/`，并按论文标题命名，保证「引用名 = 文件名」。

---

## 2. 缺失文献（AI 检索补充，PDF 待下载）

> 以下 14 篇（编号 6–19）在当前 `00_原文PDF/` 中**没有 PDF**。
> 表中标题、作者、出处来自项目内 `tools/plan_spec.py` 的 19 篇清单；**来源列统一标【AI 检索补充】**。
> 下载后请把 PDF 放进 `00_原文PDF/`，文件名改成与「引用名」一致，并把状态改为「✅ 已有」。
> **Windows 文件名提示**：不能含 `:` `?` 等字符，表中已把 `:` 换成 ` - `、去掉 `?`；下载后请让**文件名与「引用名」列完全一致**，之后引用就以这个文件名为准。

| 编号 | 简称 | 引用名（建议 PDF 文件名） | 作者 / 出处 | 用途 / 周次 | 来源 | 状态 |
|---|---|---|---|---|---|---|
| 6 | Sixteen Heads | `Are Sixteen Heads Really Better than One` | Michel P, Levy O, Neubig G. NeurIPS 2019 | 头重要性/剪枝；W2 | 【AI 检索补充】 | ⬜ 待下载 |
| 7 | Voita | `Analyzing Multi-Head Self-Attention - Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned` | Voita E, Talbot D, Moiseev F, et al. ACL 2019 | 头功能分化；W3 | 【AI 检索补充】 | ⬜ 待下载 |
| 8 | ROME | `Locating and Editing Factual Associations in GPT` | Meng K, Bau D, Andonian A, et al. NeurIPS 2022 | 定位后编辑；W10 | 【AI 检索补充】 | ⬜ 待下载 |
| 9 | IOI Circuit | `Interpretability in the Wild - a Circuit for Indirect Object Identification in GPT-2 small` | Wang K, Variengien A, Conmy A, et al. ICLR 2023 | 回路概念/局限；W10 | 【AI 检索补充】 | ⬜ 待下载 |
| 10 | Transformer Circuits | `A Mathematical Framework for Transformer Circuits` | Elhage N, Nanda N, Olsson C, et al. Transformer Circuits Thread, 2021 | 残差流/头写入；W9 | 【AI 检索补充】 | ⬜ 待下载 |
| 11 | DFR | `Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations` | Kirichenko P, Izmailov P, Wilson A G. ICLR 2023 | 简单强基线；W15 | 【AI 检索补充】 | ⬜ 待下载 |
| 12 | JTT | `Just Train Twice - Improving Group Robustness without Training Group Information` | Liu E Z, Haghgoo B, Chen A S, et al. ICML 2021 | 两阶段去偏基线；W15 | 【AI 检索补充】 | ⬜ 待下载 |
| 13 | Bags-of-Words | `When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It` | Yuksekgonul M, Bianchi F, Kalluri P, et al. ICLR 2023 | CLIP 共现依赖；W16 | 【AI 检索补充】 | ⬜ 待下载 |
| 14 | CLIP 图文分离 | `Disentangling Visual and Written Concepts in CLIP` | Materzynska J, Torralba A, Bau D. CVPR 2022 | 视觉/文字子空间；W7 | 【AI 检索补充】 | ⬜ 待下载 |
| 15 | CLIP-Dissect | `CLIP-Dissect - Automatic Description of Neuron Representations in Deep Neural Networks` | Oikarinen T, Weng W, Weng W. ICLR 2023 | 给头自动打标签；W8 | 【AI 检索补充】 | ⬜ 待下载 |
| 16 | Grad-CAM | `Grad-CAM - Visual Explanations from Deep Networks via Gradient-based Localization` | Selvaraju R R, Cogswell M, Das A, et al. ICCV 2017 | 背景依赖可视化；W6 | 【AI 检索补充】 | ⬜ 待下载 |
| 17 | CLIP 捷径鲁棒性（SoL） | `A Sober Look at the Robustness of CLIPs to Spurious Features` | Wang Q, Lin Y, Chen Y, et al. NeurIPS 2024 | 背景捷径评测；W3 | 【AI 检索补充】 | ⬜ 待下载 |
| 18 | 视觉表征去偏 | `Refining Skewed Perceptions in Vision-Language Contrastive Models through Visual Representations` | Dai H, Joshi S. ICCV Workshops 2025 | 表征级干预对照；W15 | 【AI 检索补充】 | ⬜ 待下载 |
| 19 | 概念区域重要性 | `Concept Regions Matter - Benchmarking CLIP with a New Cluster-Importance Approach` | Agarwal A, Karanam S, Gandhi V. CVPR 2026 | 区域级 vs 头级；W16 | 【AI 检索补充】 | ⬜ 待下载 |

---

## 3. 下载与转正流程

1. 按「引用名」在 arXiv / Google Scholar / DOI 检索原文（**不要只信 AI 给的链接**）。
2. 下载 PDF，放进 `00_原文PDF/`，文件名改成「引用名」那一列 + `.pdf`。
3. 回到本表，把该行「来源」改为 `原有（已下载）` 或保留 `【AI 检索补充】` 但状态改 `✅ 已有`。
4. 在 `paper/05_文献/文献笔记汇总.md` 的「本地 PDF 文件名对照」里补一行。
5. 如果某篇最终不引用，在本表标 `⛔ 不引用`，不要直接删行（保留检索痕迹）。

---

## 4. 与「原有引用」的边界

- **原有**：你或师兄/导师此前放进 `00_原文PDF/` 的 6 篇 PDF（ViT、CLIP、GroupDRO、LTC、Attention、ResNet）。
- **【AI 检索补充】**：本次由 AI 根据项目清单整理、或从项目其他目录复制入库的条目。
- 写论文时，参考文献表可以混排，但**文献管理/笔记里要保留来源标记**，避免把 AI 补充的条目误当成导师指定的必读文献。
