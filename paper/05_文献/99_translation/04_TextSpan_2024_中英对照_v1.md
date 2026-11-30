# TextSpan 中英对照阅读稿（v1）

- **原文标题**：Interpreting CLIP's Image Representation via Text-Based Decomposition
- **作者**：Yossi Gandelsman, Alexei A. Efros, Jacob Steinhardt（UC Berkeley）
- **会议 / 年份**：ICLR 2024（arXiv:2310.05916v4，2024-03-29）
- **本地 PDF**：`paper/01_文献翻译/04_TextSpan_2024.pdf`
- **项目页 / 代码**：https://yossigandelsman.github.io/clip_decomposition/
- **术语表**：`docs/08_术语表.md`

> 本稿为阅读辅助稿，不是任务书要求的英文翻译交付件。

**覆盖范围**

- 已译：摘要；正文第 1–6 节；致谢；附录 A.1–A.7 的文字、公式与关键表格说明。
- 未逐项翻译：参考文献列表；附录 A.5 中 64 个头的逐头长表（Tables 7–10）；正文图片中的具体数值。需要时对照原文 PDF。
- 术语：CLIP → CLIP；head → 注意力头；mean-ablation → 均值消融（mean-ablation）；class token → 类别 token（CLS）；patch → 图像块；spurious cue → 虚假线索；worst-group accuracy → 最差组准确率（WGA）。

---

## Abstract

> We investigate the CLIP image encoder by analyzing how individual model components affect the final representation. We decompose the image representation as a sum across individual image patches, model layers, and attention heads, and use CLIP's text representation to interpret the summands. Interpreting the attention heads, we characterize each head's role by automatically finding text representations that span its output space, which reveals property-specific roles for many heads (e.g. location or shape). Next, interpreting the image patches, we uncover an emergent spatial localization within CLIP. Finally, we use this understanding to remove spurious features from CLIP and to create a strong zero-shot image segmenter. Our results indicate that a scalable understanding of transformer models is attainable and can be used to repair and improve models.

**译**：我们研究 CLIP 图像编码器：分析各个模型组件如何影响最终表征。我们把图像表征分解为「图像块、模型层、注意力头」三方面的求和，并利用 CLIP 的文本表征来解释每一项。解释注意力头时，我们自动寻找能张成该头输出空间的文本表征，以此刻画每个头的作用，发现许多头具有属性特化的角色（如位置、形状）。接着解释图像块时，我们发现了 CLIP 内部涌现出的空间定位能力。最后，我们利用这些理解去除 CLIP 中的虚假特征，并构建一个强零样本图像分割器。结果表明，对 Transformer 模型的可扩展理解是可以实现的，并能用于修复和改进模型。

---

## 1. Introduction

> Recently, Radford et al. (2021) introduced CLIP, a class of neural networks that produce image representations from natural language supervision. As language is more expressive than previously used supervision signals (e.g. object categories) and CLIP is trained on a lot more data, its representations have proved useful on downstream tasks including classification (Zhou et al., 2022), segmentation (Lüddecke & Ecker, 2022), and generation (Rombach et al., 2022). However, we have a limited understanding of what information is actually encoded in these representations.

**译**：近来 Radford 等人（2021）提出了 CLIP，一类用自然语言监督产生图像表征的神经网络。由于语言比以往使用的监督信号（如物体类别）更具表达力，且 CLIP 在多得多的数据上训练，它的表征已被证明可用于下游任务，包括分类（Zhou 等, 2022）、分割（Lüddecke & Ecker, 2022）和生成（Rombach 等, 2022）。然而，我们对这些表征究竟编码了什么信息，理解仍然有限。

> To better understand CLIP, we design methods to study its internal structure, focusing on CLIP-ViT (Dosovitskiy et al., 2021). Our methods leverage several aspects of CLIP-ViT's architecture: First, the architecture uses residual connections, so the output is a sum of individual layer outputs. Moreover, it uses attention, so the output is also a sum across individual locations in the image. Finally, the representation lives in a joint vision-language space, so we can label its directions with text. We use these properties to decompose the representation into text-explainable directions that are attributed to specific attention heads and image locations.

**译**：为更好地理解 CLIP，我们设计了研究其内部结构的方法，聚焦 CLIP-ViT（Dosovitskiy 等, 2021）。这些方法利用 CLIP-ViT 架构的几个特点：第一，架构使用残差连接，因此输出是各层输出之和；其次，它使用注意力，因此输出也是图像各个位置贡献之和；最后，表征位于联合的视觉-语言空间，因此可以用文本给它的方向打标签。我们利用这些性质，把表征分解成可被文本解释的方向，并归因到具体的注意力头和图像位置。

> As a preliminary step, we use the residual structure to investigate which layers have a significant direct effect on the output. We find that ablating all layers but the last 4 attention layers has only a small effect on CLIP's zero-shot classification accuracy (Section 3). We conclude that the CLIP image representation is primarily constructed by these late attention layers.

**译**：作为预备步骤，我们利用残差结构考察哪些层对输出有显著的直接影响。我们发现，除最后 4 个注意力层外，把其余层全部消融，对 CLIP 零样本分类准确率只有很小影响（第 3 节）。因此我们得出结论：CLIP 的图像表征主要由这些靠后的注意力层构建。

> We next investigate the late attention layers in detail, leveraging the language space to uncover interpretable structure. We propose an algorithm, TEXTSPAN, that finds a basis for each attention head where each basis vector is labeled by a text description. The resulting bases reveal specialized roles for each head: for example, one head's top 3 basis directions are A semicircular arch, An isosceles triangle and An oval, suggesting that it specializes in shapes (Figure 1(a)).

**译**：接下来我们详细研究靠后的注意力层，利用语言空间揭示可解释结构。我们提出一种算法 TEXTSPAN：为每个注意力头找一组基，每个基向量都用一条文本描述来标注。得到的基揭示了每个头的专门化角色。例如某个头的前 3 个基方向是「半圆拱」「等腰三角形」「椭圆」，说明它专门处理形状（图 1(a)）。

> We present two applications of these identified head roles. First, we can reduce spurious correlations by removing heads associated with the spurious cue; we apply this on the Waterbirds dataset (Sagawa et al., 2019) to improve worst-group accuracy from 48% to 73%. Second, the representations of heads with a property-specific role can be used to retrieve images according to that property; we use it to perform retrieval based on discovered senses of similarity, such as color, location, and texture.

**译**：我们展示这些头角色的两个应用。第一，去除与虚假线索相关的头，以减少虚假相关；我们在 Waterbirds 数据集（Sagawa 等, 2019）上应用，把最差组准确率从 48% 提升到 73%。第二，具有属性特化角色的头，其表征可用于按该属性检索图像；我们据此实现基于「颜色、位置、纹理」等被发现的相似性语义的检索。

> We next exploit the spatial structure provided by attention layers. Each attention head's output is a weighted sum across image locations, allowing us to decompose the output across these locations. We use this to visualize how much each location writes along a given text direction (Figure 1(b)). This yields a zero-shot image segmenter that outperforms existing CLIP-based zero-shot methods.

**译**：接着我们利用注意力层提供的空间结构。每个注意力头的输出是图像各位置的加权和，因此可以把输出按位置分解。我们用这种分解可视化每个位置在某个文本方向上「写了多少」（图 1(b)），由此得到一个零样本图像分割器，性能超过现有基于 CLIP 的零样本方法。

> Finally, we consider the spatial structure jointly with the text basis obtained from TEXTSPAN. For each direction in the basis, the spatial decomposition highlights which image regions affect that basis direction. We visualize this in Figure 1(c), and find that it validates our text labels: for instance, the regions with triangles are the primary contributors to a direction that is labeled as isosceles triangle.

**译**：最后，我们把空间结构与 TEXTSPAN 得到的文本基联合考虑。对基中的每个方向，空间分解会突出显示哪些图像区域影响该方向。图 1(c) 的可视化验证了文本标签：例如，包含三角形的区域正是「等腰三角形」这一方向的主要贡献区域。

> In summary, we interpret CLIP's image representation by decomposing it into text-interpretable elements that are attributed to individual attention heads and image locations. We discover property-specific heads and emergent localization, and use our discoveries to reduce spurious cues and improve zero-shot segmentation, showing that understanding can improve downstream performance.

**译**：总之，我们把 CLIP 图像表征分解为可文本解释的元素，并归因到具体注意力头与图像位置；发现了属性特化的头和涌现的定位能力，并用这些发现减少虚假线索、改进零样本分割，说明「理解」可以提升下游性能。

> **图 1 译**：CLIP-ViT 图像表征分解。把 CLIP 图像表征分解为图像块、模型层与注意力头之和，可以：(a) 自动寻找张成某个头输出空间的文本方向，从而刻画该头角色；(b) 高亮图像中影响「图像-文本相似度」的区域；(c) 展示在某个头上，哪些区域对某个文本方向有贡献。

---

## 2. Related Work

> **Vision model explainability.** A widely used class of explainability methods produces heatmaps to highlight parts in the input image that are most significant to the model output (Selvaraju et al., 2017; Sundararajan et al., 2017; Binder et al., 2016; Voita et al., 2019; Lundberg & Lee, 2017; Chefer et al., 2021). While these heatmaps are useful for explaining the relevance of specific image regions to the output, they do not show how attributes that lack spatial localization (e.g. object size or shape) affect the output. To address this, a few methods interpret models by finding counterfactual edits using generative models (Goetschalckx et al., 2019; Lang et al., 2021; Aberman et al., 2021). All these methods aim to explain the output of the model without interpreting its intermediate computation.

**译**：**视觉模型可解释性。** 一类广泛使用的可解释方法生成热图，突出输入图像中对模型输出最重要的部分（Selvaraju 等, 2017; Sundararajan 等, 2017; Binder 等, 2016; Voita 等, 2019; Lundberg & Lee, 2017; Chefer 等, 2021）。这些热图能解释特定图像区域与输出的相关性，但无法显示「没有空间定位的属性」（如物体大小或形状）如何影响输出。为此，一些方法用生成模型寻找反事实编辑来解释模型（Goetschalckx 等, 2019; Lang 等, 2021; Aberman 等, 2021）。这些方法都只解释模型输出，而不解释中间计算。

> **Intermediate representations interpretability.** An alternate way to explain vision models is to study their inner workings. One approach is to invert intermediate features into the input image space (Dosovitskiy & Brox, 2015; Mahendran & Vedaldi, 2014; Goh et al., 2021). Another approach is to interpret individual neurons (Bau et al., 2020; 2019; Dravid et al., 2023) and connections between neurons (Olah et al., 2020). These approaches interpret models by relying only on visual outputs.

**译**：**中间表征可解释性。** 另一种解释视觉模型的方式是研究其内部运作。一种做法是把中间特征反演回输入图像空间（Dosovitskiy & Brox, 2015; Mahendran & Vedaldi, 2014; Goh 等, 2021）；另一种做法是解释单个神经元（Bau 等, 2020; 2019; Dravid 等, 2023）以及神经元之间的连接（Olah 等, 2020）。这些方法主要依赖视觉输出进行解释。

> Few methods use text to interpret intermediate representations in vision models. Hernandez et al. (2022) provide text descriptions for image regions in which a neuron is active. Yuksekgonul et al. (2023) project model features into a bank of text-based concepts. More closely to us, a few methods analyze CLIP's intermediate representations via text—Goh et al. (2021) find multimodal neurons in CLIP that respond to different renditions of the same subject in images. Materzynska et al. (2022) study entanglement in CLIP between images of words and natural images. We differ from these works by using CLIP's intrinsic language-image space and by exploiting decompositions in CLIP's architecture for interpreting intermediate representations.

**译**：很少有方法用文本解释视觉模型的中间表征。Hernandez 等（2022）为神经元激活的图像区域提供文本描述；Yuksekgonul 等（2023）把模型特征投影到一组基于文本的概念上。更接近我们的是几项用文本分析 CLIP 中间表征的工作：Goh 等（2021）发现 CLIP 中存在对同一主体不同渲染版本都响应的多模态神经元；Materzynska 等（2022）研究 CLIP 中「文字图像」与自然图像之间的纠缠。与这些工作不同，我们利用 CLIP 内在的语言-图像空间，并利用 CLIP 架构中的分解来解释中间表征。

> **Contrastive vision-language models.** Contrastive vision-and-language models like CLIP (Radford et al., 2021) and ALIGN (Jia et al., 2021) showed promising zero-shot transfer capabilities for downstream tasks, including OCR, geo-localization and classification (Wortsman, 2023). Moreover, CLIP representations are used for segmentation (Lüddecke & Ecker, 2022), querying 3D scenes (Kerr et al., 2023), and text-based image generation (Ramesh et al., 2021; Rombach et al., 2022). We aim to interpret what information is encoded in these representations.

**译**：**对比式视觉-语言模型。** CLIP（Radford 等, 2021）与 ALIGN（Jia 等, 2021）这类对比式视觉-语言模型在下游任务上展现出有前景的零样本迁移能力，包括 OCR、地理位置定位与分类（Wortsman, 2023）。此外，CLIP 表征还被用于分割（Lüddecke & Ecker, 2022）、查询 3D 场景（Kerr 等, 2023）以及文本驱动的图像生成（Ramesh 等, 2021; Rombach 等, 2022）。我们的目标是解释这些表征中编码了什么信息。

---

## 3. Decomposing CLIP Image Representation into Layers

> We start by presenting the CLIP model (Radford et al., 2021) and describe how the image representation of CLIP-ViT is computed. We show that this representation can be decomposed into direct contributions of individual layers of the image encoder ViT architecture. Through this decomposition, we find that the last few attention layers have most of the direct effects on this representation.

**译**：我们先介绍 CLIP 模型（Radford 等, 2021），说明 CLIP-ViT 的图像表征如何计算。我们证明该表征可以分解为图像编码器 ViT 各层的直接贡献；通过分解发现，最后几个注意力层对该表征的直接影响最大。

### 3.1 CLIP-ViT Preliminaries

> **Contrastive pre-training.** CLIP is trained to produce visual representations from images I coupled with text descriptions t. It uses two encoders—a transformer-based text encoder M_text and an image encoder M_image. Both map to a shared vision-and-language latent space, allowing us to measure similarity via cosine similarity:

**译**：**对比预训练。** CLIP 从「图像 I + 配文 t」学习视觉表征。它有两个编码器：基于 Transformer 的文本编码器 M_text 与图像编码器 M_image。两者映射到共享的视觉-语言隐空间，因此可用余弦相似度度量相似性：

$$
\mathrm{sim}(I,t)=\frac{\langle M_{\mathrm{image}}(I),M_{\mathrm{text}}(t)\rangle}{\|M_{\mathrm{image}}(I)\|_2\,\|M_{\mathrm{text}}(t)\|_2} \tag{1}
$$

> Given a batch of images and corresponding text descriptions {(I_i, t_i)}_{i∈{1,...,k}}, CLIP is trained to maximize the similarity of the image representation M_image(I_i) to its corresponding text representation M_text(t_i), while minimizing sim(I_i, t_j) for every i ≠ j in the batch.

**译**：给定一批图像及对应文本 {(I_i, t_i)}，CLIP 的训练目标是最大化图像表征 M_image(I_i) 与对应文本表征 M_text(t_i) 的相似度，同时最小化批内所有 i ≠ j 的 sim(I_i, t_j)。

> **Zero-shot classification.** CLIP can be used for zero-shot image classification. To classify an image given a fixed set of classes, each class name (e.g. "Chihuahua") is mapped to a fixed template (e.g. "An image of a {class}") and encoded by the CLIP text encoder. The prediction is the class whose text description has the highest similarity to the image representation.

**译**：**零样本分类。** CLIP 可用于零样本图像分类。给定固定类别集合，把每个类名（如 "Chihuahua"）填入固定模板（如 "An image of a {class}"），经文本编码器得到文本向量；预测与图像表征相似度最高的类别。

> **CLIP image representation.** Several architectures have been proposed for computing CLIP's image representation. We focus on the variant that incorporates ViT as a backbone. Here a vision transformer (ViT) is applied to the input image I ∈ R^{H×W×3} to obtain a d-dimensional representation ViT(I). The CLIP image representation M_image(I) is a linear projection of this output to a d-dimensional representation in the joint vision-and-language space. Denoting the projection matrix by P ∈ R^{d×d}: M_image(I) = P·ViT(I). Both the parameters of the ViT and P are learned during training.

**译**：**CLIP 图像表征。** CLIP 图像表征有多种架构，我们聚焦以 ViT 为主干的变体：ViT 把输入图像 I ∈ R^{H×W×3} 变成 d 维表示 ViT(I)，再经线性投影 P ∈ R^{d×d} 映射到联合视觉-语言空间：

$$
M_{\mathrm{image}}(I)=P\,\mathrm{ViT}(I) \tag{2}
$$

ViT 与投影矩阵 P 都在训练中学习。

> **ViT architecture.** ViT is a residual network built from L layers, each containing a multi-head self-attention (MSA) followed by an MLP block. The input I is first split into N non-overlapping image patches. The patches are projected linearly into N d-dimensional vectors, and positional embeddings are added to create the image tokens {z_i^0}_{i∈{1,...,N}}. An additional learned token z_0^0 ∈ R^d, named the class token, is included and later used as the output token. Formally, the matrix Z^0 ∈ R^{d×(N+1)}, with tokens z_0^0, z_1^0, ..., z_N^0 as columns, is the initial residual stream. It is updated for L iterations via two residual steps:

**译**：**ViT 架构。** ViT 是由 L 层组成的残差网络，每层先多头自注意力（MSA）再 MLP。输入 I 先切成 N 个不重叠图像块，线性投影成 N 个 d 维向量并加位置编码，得到图像 token {z_i^0}；另加一个可学习的类别 token z_0^0，之后用作输出 token。把 z_0^0, z_1^0, ..., z_N^0 作为列组成矩阵 Z^0 ∈ R^{d×(N+1)}，即残差流初始状态；它经过 L 次两步残差更新：

$$
\hat Z^l=\mathrm{MSA}^l(Z^{l-1})+Z^{l-1},\qquad
Z^l=\mathrm{MLP}^l(\hat Z^l)+\hat Z^l \tag{3}
$$

> We denote the first column in the residual stream Z^l, corresponding to the class token, by [Z^l]_cls. The output of the ViT is therefore [Z^L]_cls.

**译**：记残差流 Z^l 中对应类别 token 的第一列为 [Z^l]_cls，则 ViT 的输出为 [Z^L]_cls。

### 3.2 Decomposition into Layers

> The residual structure of ViT allows us to express its output as a sum of the direct contributions of individual layers. Recall that M_image(I) is a linear projection of the ViT output. By unrolling Eq. 3 across layers, the image representation can be written as:

**译**：ViT 的残差结构使输出可写成各层直接贡献之和。M_image(I) 是 ViT 输出的线性投影；把式 (3) 逐层展开可得：

$$
M_{\mathrm{image}}(I)=P\,\mathrm{ViT}(I)
= P[Z^0]_{\mathrm{cls}}
+\sum_{l=1}^{L}P\big[\mathrm{MSA}^l(Z^{l-1})\big]_{\mathrm{cls}}
+\sum_{l=1}^{L}P\big[\mathrm{MLP}^l(\hat Z^l)\big]_{\mathrm{cls}} \tag{4}
$$

> Eq. 4 decomposes the image representation into direct contributions of MLPs, MSAs, and the input class token, allowing us to analyze each term separately. We ignore the indirect effects of one layer's output on another downstream layer. We use this decomposition to analyze CLIP's representations in the next sections.

**译**：式 (4) 把图像表征分解为 MLP、MSA 与输入类别 token 的直接贡献，便于逐项分析；这里忽略一层输出对下游层的间接影响。后续各节都基于这一分解。

> **Evaluating the direct contribution of layers.** As a preliminary investigation, we study which components in Eq. 4 significantly affect the final image representation, and find that the large majority of direct effects come from the late attention layers. To study the direct effect of a component (or set), we use mean-ablation (Nanda et al., 2023), which replaces the component with its mean value across a dataset of images. We measure the drop in zero-shot accuracy before and after ablation; larger direct effects should yield larger drops.

**译**：**评估各层直接贡献。** 我们考察式 (4) 中哪些组件显著影响最终图像表征，发现绝大多数直接影响来自靠后的注意力层。研究某组件（或组件集合）的直接效应时，我们使用**均值消融（mean-ablation）**（Nanda 等, 2023）：用该组件在数据集上的均值替换它，再测零样本准确率的下降；直接效应越大，准确率下降应越大。

> In our experiments, we compute means for each component over the ImageNet (IN) validation set and evaluate the drop in IN classification accuracy. We analyze the OpenCLIP ViT-H-14, L-14, and B-16 models (Ilharco et al., 2021), trained on LAION-2B (Schuhmann et al., 2022).

**译**：实验中，我们在 ImageNet 验证集上计算各组件均值，并评估 ImageNet 分类准确率下降。分析对象是 OpenCLIP 的 ViT-H-14、L-14、B-16（Ilharco 等, 2021），均在 LAION-2B 上训练（Schuhmann 等, 2022）。

> **MLPs have a negligible direct effect.** Table 1 presents the results of simultaneously mean-ablating all MLPs. The MLPs do not have a significant direct effect, as ablating all of them leads to only a small drop in accuracy (1%–3%).

**译**：**MLP 的直接影响可忽略。** 表 1 是同时均值消融所有 MLP 的结果：准确率仅下降 1%–3%，说明 MLP 对图像表征没有显著直接影响。

> 表 1：MLP 均值消融。把所有 MLP 的直接效应替换为 ImageNet 验证集上的均值，零样本分类性能仅小幅下降。ViT-B-16 / L-14 / H-14 的 Base accuracy 分别为 70.22 / 75.25 / 77.95，+MLPs ablation 后为 67.04 / 74.12 / 76.30。

> **Only the last MSAs have a significant direct effect.** We next evaluate different MSA layers. We mean-ablate all MSA layers up to some layer l. Figure 2 shows: removing all early MSA layers (up to the last 4) does not change accuracy significantly; mean-ablating these final MSAs reduces performance drastically.

**译**：**只有最后几个 MSA 有显著直接影响。** 我们均值消融「截至第 l 层的所有 MSA」：去掉最后 4 层之前的早期 MSA，准确率几乎不变；而消融最后这几层 MSA，性能急剧下降（图 2）。

> In summary, the direct effect on the output is concentrated in the last 4 MSA layers. We therefore focus only on these layers, ignoring MLPs and early MSA layers.

**译**：总之，对输出的直接影响集中在最后 4 个 MSA 层；后续只分析这些层，忽略 MLP 与早期 MSA 层。

### 3.3 Fine-Grained Decomposition into Heads and Positions

> We present a more fine-grained decomposition of the MSA blocks used in the next two sections. We focus on the output at the class token, as that is the only term appearing in Eq. 4. Following Elhage et al. (2021), we write the MSA output as a sum over H independent attention heads and the N input tokens:

**译**：下面给出 MSA 的更细粒度分解。由于式 (4) 只涉及类别 token 的输出，我们聚焦它。沿用 Elhage 等（2021），把 MSA 输出写成 H 个注意力头与 N 个输入 token 的求和：

$$
\big[\mathrm{MSA}^l(Z^{l-1})\big]_{\mathrm{cls}}
=\sum_{h=1}^{H}\sum_{i=0}^{N}x_i^{l,h},\qquad
x_i^{l,h}=\alpha_i^{l,h}W_O^{l,h}z_i^{l-1} \tag{5}
$$

> where W_O^{l,h} ∈ R^{d×d} are transition matrices and α_i^{l,h} ∈ R are attention weights from the class token to the i-th token (Σ_i α_i^{l,h}=1). Therefore, the MSA output can be decomposed into direct effects of individual heads and tokens.

**译**：其中 W_O^{l,h} 是转移矩阵，α_i^{l,h} 是类别 token 对第 i 个 token 的注意力权重（对 i 求和为 1）。因此 MSA 输出可分解为单个头与单个 token 的直接效应。

> Plugging Eq. 5 into the MSA term of Eq. 4 gives:

**译**：把式 (5) 代入式 (4) 的 MSA 项：

$$
\sum_{l=1}^{L}P\big[\mathrm{MSA}^l(Z^{l-1})\big]_{\mathrm{cls}}
=\sum_{l=1}^{L}\sum_{h=1}^{H}\sum_{i=0}^{N}c_{i,l,h},\qquad
c_{i,l,h}=P x_i^{l,h} \tag{6}
$$

> In other words, the total direct effect of all attention blocks is the result of contracting the tensor c across all its dimensions. By contracting along only some dimensions, we can decompose effects in useful ways. Contracting along spatial dimension i gives each head's contribution c^{head}_{l,h}=Σ_i c_{i,l,h}; contracting along layers and heads gives each image token's contribution c^{token}_i=Σ_l Σ_h c_{i,l,h}. The quantities c_{i,l,h}, c^{head}_{l,h}, c^{token}_i all live in the d-dimensional joint text-image space, so we can interpret them via text: given description t, ⟨M_text(t), c^{head}_{l,h}⟩ measures the similarity of that head's output to t.

**译**：换言之，所有注意力块的总直接影响就是把张量 c 沿各维求和（收缩）。只沿部分维度收缩就能得到不同分解：沿空间维 i 收缩得到头贡献 c^{head}_{l,h}=Σ_i c_{i,l,h}；沿层与头收缩得到图像 token 贡献 c^{token}_i=Σ_l Σ_h c_{i,l,h}。这些量都位于 d 维联合文本-图像空间，因此可用文本解释：给定描述 t，⟨M_text(t), c^{head}_{l,h}⟩ 就度量该头输出与 t 的相似度。

---

## 4. Decomposition into Attention Heads

> Motivated by Section 3.2, we turn to understanding the late MSA layers in CLIP. We use the decomposition into individual attention heads (Section 3.3), and present an algorithm for labeling each head's latent directions with text descriptions. Examples are in Table 2 and Figure 4，全部 64 个靠后注意力头的结果见附录 A.5。

**译**：受 3.2 节启发，我们转而理解 CLIP 靠后的 MSA 层。利用 3.3 节的逐头分解，我们提出一种用文本描述标注每个头隐方向的算法。表 2 与图 4 给出例子，全部 64 个靠后头的标注见附录 A.5。

> Our labeling reveals that some heads exhibit specific semantic roles, e.g. "counting" or "location", in which many latent directions track different aspects of that role. We show how to exploit these labeled roles for property-specific image retrieval and for reducing spurious correlations.

**译**：标注结果显示，一些头具有特定语义角色（如「计数」「位置」），其许多隐方向都追踪该角色的不同侧面。我们展示如何利用这些角色做属性特定检索与减少虚假相关。

### 4.1 Text-Interpretable Decomposition into Heads

> We decompose an MSA's output into text-related directions in the joint representation space. We rely on two properties: first, each MSA block's output is a sum of individual head contributions (Section 3.3); second, these contributions lie in the joint text-image space and can be associated with text.

**译**：我们把 MSA 输出分解为联合表征空间中与文本相关的方向，依赖两点：第一，每个 MSA 块的输出是各头贡献之和（3.3 节）；第二，这些贡献位于联合文本-图像空间，可与文本关联。

> Recall that the MSA terms of Eq. 4 can be written as Σ_{l,h} c^{head}_{l,h}. To interpret a head's contribution c^{head}_{l,h}, we find a set of text descriptions that explain most of the variation in that head's output (the head's "principal components").

**译**：式 (4) 的 MSA 项可写成 Σ_{l,h} c^{head}_{l,h}。为解释某个头的贡献，我们寻找一组文本描述，使其能解释该头输出的大部分变化（即该头的「主成分」）。

> To formalize, take input images I_1,...,I_K with head outputs c_1,...,c_K (fix layer l and head h, omit from notation). Since c_k are vectors in the joint space, each text t defines a direction M_text(t). Given a collection T, let Proj_T be projection onto span{M_text(t)|t∈T}. Define explained variance:

**译**：形式化地，取输入图像 I_1,...,I_K，对应头输出 c_1,...,c_K（固定 l,h，省略记号）。由于 c_k 位于联合空间，每条文本 t 定义了方向 M_text(t)。给定文本集合 T，令 Proj_T 为到 span{M_text(t)|t∈T} 的投影，定义「解释方差」：

$$
V_{\mathrm{explained}}(T)=\frac{1}{K}\sum_{k=1}^{K}\big\|\mathrm{Proj}_T(c_k-c_{\mathrm{avg}})\big\|_2^2,
\qquad c_{\mathrm{avg}}=\frac{1}{K}\sum_{k=1}^{K}c_k \tag{7}
$$

> We aim to find a set of m descriptions T per head maximizing V_explained(T). Unlike PCA, there is no closed-form solution, so we take a greedy approach.

**译**：目标是为每个头找 m 条描述 T，使 V_explained(T) 最大。与 PCA 不同，该问题没有闭式解，因此采用贪心策略。

> **Greedy algorithm for descriptive set mining.** To approximately maximize Eq. 7, we start with a large pool of candidate descriptions {t_i}_{i=1}^M and greedily select from it to obtain T. Our algorithm, TEXTSPAN, is presented in Alg. 1. It starts by forming matrix C ∈ R^{K×d} of outputs for head (l,h), and R ∈ R^{M×d} of text representations...

**译**：**描述集合挖掘的贪心算法。** 为近似最大化式 (7)，我们从大批候选描述 {t_i} 中贪心挑选得到 T。算法 TEXTSPAN 见算法 1：先构造该头输出的矩阵 C ∈ R^{K×d} 与文本表征矩阵 R ∈ R^{M×d}，然后迭代选择能最大化投影后方差的文本方向，并把已解释分量从 C 与 R 中投影掉，保证新方向与旧方向正交。

> **Algorithm 1: TEXTSPAN**
> Input: head contribution C ∈ R^{K×d}, text pool {t_i}, text representations R ∈ R^{M×d}, basis size m.
> Output: text descriptions T, projected representations Ĉ.
> Initialize Ĉ←0, T←∅.
> for i=1..m:
>   D←RCᵀ; j←argmax_j Var(D[j]); T←T∪{t_j};
>   for k=1..K: Ĉ[k] += ⟨C[k],R[j]⟩/‖R[j]‖² · R[j]; C[k] -= same;
>   for k=1..M: R[k] -= ⟨R[k],R[j]⟩/‖R[j]‖² · R[j]

**译**：算法 1（TEXTSPAN）：输入头贡献矩阵 C、候选文本及其表示 R、基大小 m；输出文本描述集合 T 与投影后表示 Ĉ。初始化 Ĉ=0、T=∅；循环 m 次：计算 D=RCᵀ，选方差最大的列 j，把 t_j 加入 T；对每个样本把 C 在 R[j] 方向的分量加到 Ĉ 并从 C 中减去；对所有候选文本 R 减去其在 R[j] 方向的分量（正交化）。这样每轮选出的文本方向都解释剩余的、与前面正交的方差。

> In practice, we use 3,498 ChatGPT-generated general descriptions; 60 descriptions per head reach 72.77% ImageNet zero-shot accuracy vs 75.25% base (Fig. 3). Class-specific descriptions give higher accuracy with fewer m. Random vectors and common words are weaker baselines.

**译**：实践中使用 3,498 条 ChatGPT 生成的通用描述；每个头 60 条描述即可达到 72.77% ImageNet 零样本准确率（基线 75.25%，图 3）。类别特定描述能用更小的 m 达到更高准确率；随机向量与最常见词是更弱的基线。

### 4.2 Experiments

> We apply TEXTSPAN to all heads in the last 4 MSA layers of CLIP ViT-L, responsible for most direct effects (Section 3.2). Output sizes m ∈ {10,20,30,40,50,60}. We first verify the text representations capture important variation, measured by ImageNet zero-shot accuracy: replace each head's direct contribution c^{head}_{l,h} with its projection Proj_{T(l,h)} c^{head}_{l,h}, and mean-ablate all other terms (MLPs and remaining MSA layers).

**译**：我们把 TEXTSPAN 用于 CLIP ViT-L 最后 4 个 MSA 层的全部头（它们承担大部分直接影响，3.2 节），输出大小 m ∈ {10,20,30,40,50,60}。先用 ImageNet 零样本准确率验证文本表征是否抓住重要变化：把每个头的直接贡献替换为其在 T(l,h) 上的投影，其余项（MLP 与其他 MSA 层）全部均值消融。

> As shown in Fig. 3, 60 descriptions per head reach 72.77% vs 75.25% base; ChatGPT descriptions beat common words and random directions for all m. We can approximate CLIP's representation by projecting each 768-d head output to a 60-d text-interpretable subspace.

**译**：如图 3，每头 60 条描述达到 72.77%，基线 75.25%；在所有 m 下，ChatGPT 描述都优于常见词与随机方向。也就是说，可以把每个 768 维头输出投影到 60 维的「文本可解释子空间」来近似 CLIP 表征。

> **Some attention heads capture specific image properties.** Table 2 lists selected head descriptions (m=60): e.g. L23H12 texture, L22H1 shape, L23H10 object count, L22H11 color. Retrieval by ⟨M_text(t), c^{head}_{l,h}⟩ returns images matching the descriptions (Fig. 4, 11).

**译**：**部分注意力头捕捉特定图像属性。** 表 2 列出部分头的前 5 条描述（m=60）：如 L23H12 纹理、L22H1 形状、L23H10 物体计数、L22H11 颜色。按 ⟨M_text(t), c^{head}_{l,h}⟩ 检索，返回图像与描述相符（图 4、11）。

> **Reducing known spurious cues.** If location is a spurious feature, we can ablate heads specializing in geolocation. We validate on Waterbirds (Sagawa et al., 2019), where background (water/land) is spurious and models misclassify waterbirds on land and vice versa. We manually annotated each head's role using TEXTSPAN descriptions, mean-ablated all "geolocation" and "image-location" heads, and evaluated zero-shot accuracy / worst-group accuracy. As a baseline, we also ablated **10 random heads** and reported the **top accuracy out of 5 trials**. Table 3: worst-group accuracy increases by 25.2% for ViT-L.

**译**：**减少已知虚假线索。** 若位置是虚假特征，可消融专司地理定位的头。我们在 Waterbirds 上验证（Sagawa 等, 2019）：背景（水面/陆地）是虚假线索，模型常把陆地上的水鸟判错、反之亦然。我们用 TEXTSPAN 描述人工标注每个头的角色，均值消融所有「地理定位」与「图像位置」头，评估零样本/最差组准确率。作为基线，我们还消融 **10 个随机头**，并报告 **5 次试验中的最好准确率**。表 3 显示 ViT-L 的最差组准确率提升 25.2%。

> 表 3：Waterbirds 最差组准确率（列：top / base / random / ours）。ViT-B-16：45.6 / 52.3 / 57.5；ViT-L-14：47.7 / 57.7 / 72.9；ViT-H-14：37.2 / 37.0 / 43.3。

> **Property-based image retrieval.** For a head (l,h), compute inner products between a base image's head contribution and all other images' contributions, retrieve highest similarity. Figure 5 shows nearest neighbors for heads capturing color, object count, etc.

**译**：**基于属性的图像检索。** 对头 (l,h)，计算基准图像的头贡献与数据集中其他图像头贡献的内积，取相似度最高者。图 5 展示了颜色头、计数头等的最近邻，检索结果与头属性一致。

---

## 5. Decomposition into Image Tokens

> Decomposing across heads told us what each head contributes; decomposing across image tokens tells us which image regions contribute to the output for a given text direction M_text(t). These regions match the parts described by t, yielding a zero-shot semantic image segmenter that is state-of-the-art among CLIP-based zero-shot methods. We also decompose each head's contributions into per-head image tokens for fine-grained visualizations.

**译**：按头分解回答了「每个头贡献什么」；按图像 token 分解则回答「对某个文本方向 M_text(t)，哪些图像区域在贡献输出」。这些区域与文本描述的部位吻合，由此得到在基于 CLIP 的零样本方法中达到 SOTA 的零样本语义分割器；我们还把头贡献进一步分解到「每个头 × 每个图像 token」，做细粒度可视化。

> **Decomposing MSA outputs into image tokens.** Grouping c_{i,l,h} by position i instead of head gives M_image(I)=Σ_{i=0}^N c^{token}_i(I), where c^{token}_i is the sum over all heads at location i. Empirically, the class token c^{token}_0 has negligible direct effect on zero-shot accuracy (A.2), so we focus on the N image tokens. Given text t, the heatmap is ⟨c^{token}_i(I), M_text(t)⟩ for each position i.

**译**：**把 MSA 输出分解为图像 token。** 若按位置 i（而非头）分组，得到 M_image(I)=Σ_i c^{token}_i(I)，其中 c^{token}_i 是位置 i 上所有头贡献之和。实验发现类别 token c^{token}_0 的直接影响可忽略（A.2），故聚焦 N 个图像 token。给定文本 t，热图第 i 个位置的值是 ⟨c^{token}_i(I), M_text(t)⟩。

> **Quantitative segmentation results.** Following Chefer et al. (2021), compute heatmaps for class descriptions (e.g. "An image of a {class}"), binarize by threshold to foreground/background, and compare to zero-shot segmentations from other explainability methods on ImageNet-segmentation (4,276 images). Table 4: ours is more accurate on all metrics.

**译**：**分割定量结果。** 按 Chefer 等（2021）协议：对类别描述（如 "An image of a {class}"）计算热图，按阈值二值化为前景/背景，在 ImageNet-segmentation（4,276 张）上与其他可解释方法的零样本分割比较。表 4 显示我们在所有指标上都更准。

> 表 4：ImageNet-segmentation 分割性能（Pixel Acc. / mIoU / mAP）。LRP 52.81/33.57/54.37；partial-LRP 61.49/40.71/72.29；rollout 60.63/40.64/74.47；raw attention 65.67/43.83/76.05；GradCAM 70.27/44.50/70.30；Chefer et al. 69.21/47.47/78.29；**Ours 75.21/54.50/81.61**。

> **Joint decomposition into per-head image tokens.** For each image token i, take inner products between c_{i,l,h} and a basis direction M_text(t), obtaining a per-head similarity heatmap. Figure 6 shows heatmaps for the two basis elements with largest/smallest coefficients when producing each head's output; highlighted regions match the text label—e.g. L22H13 is a geolocation head, its top direction is "Photo taken in Paris, France", and contributing image tokens match the Eiffel Tower.

**译**：**联合分解到「每头 × 每图像 token」。** 对每个图像 token i，计算 c_{i,l,h} 与基方向 M_text(t) 的内积，得到逐头相似度热图。图 6 展示每个头输出中系数最大/最小（最负）的两个基元素的热图：高亮区域与文本标签吻合。例如 L22H13 是地理定位头，其最高激活方向是 "Photo taken in Paris, France"，贡献的图像 token 对应埃菲尔铁塔。

---

## 6. Limitations and Discussion

> We studied CLIP's image representation by analyzing how individual model components affect it. Our findings allowed us to reduce spurious cues in downstream classification and improve zero-shot segmentation. We present two limitations and future directions.

**译**：我们通过分析各模型组件如何影响 CLIP 图像表征来研究它；这些发现使我们能减少下游分类中的虚假线索并改进零样本分割。这里给出两点局限与未来方向。

> **Indirect effects.** We analyzed only direct effects. Studying indirect effects (e.g. information flow from early layers to deeper ones) can provide additional insights and unlock more downstream applications.

**译**：**间接效应。** 我们只分析了直接效应。研究间接效应（如早期层到深层的信息流）能提供更多洞见并解锁更多下游应用。

> **Not all attention heads have clear roles.** TEXTSPAN shows not every head captures a single image property. Possible explanations: (1) some heads do not correspond to coherent properties; (2) the initial description pool lacks descriptions of some property; (3) some heads collaborate and have a coherent role only when their outputs are addressed together. Uncovering roles of more complex structures can improve the described applications.

**译**：**并非所有注意力头都有清晰角色。** TEXTSPAN 显示并不是每个头都对应单一图像属性。可能原因有三：① 有些头本身不对应连贯属性；② 初始描述池没有覆盖某些属性；③ 有些头需要协同、把输出合起来看才有连贯角色。揭示更复杂结构的角色可进一步改进上述应用。

> **Future work.** Similar analysis for other CLIP architectures (e.g. ResNet) can shed light on differences between output representations of different networks; our insights may help design better CLIP image encoder architectures and feature extractors.

**译**：**未来工作。** 对其他 CLIP 架构（如 ResNet）做类似分析，可揭示不同网络输出表征的差异；我们的洞见也可能帮助设计更好的 CLIP 图像编码器架构与特征提取器。

> Acknowledgements: thanks to Jean-Stanislas Denain, Jixahai Feng, Fred Zhang, Erik Jones; YG supported by Google Fellowship; AE by DoD (DARPA MCS, ONR MURI) and SAP; JS by NSF Awards 1804794 & 2031899.

**译**：致谢：感谢 Jean-Stanislas Denain、Jixahai Feng、Fred Zhang、Erik Jones 的讨论与反馈；YG 由 Google Fellowship 支持，AE 由 DoD（DARPA MCS、ONR MURI）与 SAP 部分支持，JS 由 NSF 1804794 & 2031899 支持。

---

## Appendix A

### A.1 Layer Normalization

> We describe modifications needed to account for layer-normalizations. There are two places: before the projection layer (on ViT output) and before each ViT layer (on layer input). We show how c_{i,l,h}, c^{head}_{l,h}, c^{token}_i change.

**译**：说明为纳入 LayerNorm 所需的修改。LayerNorm 出现在两处：投影层之前（作用于 ViT 输出）与每个 ViT 层之前（作用于层输入）。下面说明 c_{i,l,h}、c^{head}_{l,h}、c^{token}_i 如何相应变化。

> **Pre-projection layer normalization.** Many CLIP implementations apply LN to ViT output before projection: M_image(I)=P·LN(ViT(I)). LN can be rewritten as LN(x)=γ⊙(x−μ)/√(σ²+ε)+β = γ⊙x/√(σ²+ε) − γ⊙μ/√(σ²+ε)+β. We compute mean/std in forward pass; absorb γ/√(σ²+ε) into P; split the remaining bias term equally among all c_{i,l,h} in Eq. 6.

**译**：**投影前 LayerNorm。** 许多 CLIP 实现在投影前对 ViT 输出做 LN：M_image(I)=P·LN(ViT(I))。LN 可写成 LN(x)=γ⊙(x−μ)/√(σ²+ε)+β = γ⊙x/√(σ²+ε) − γ⊙μ/√(σ²+ε)+β。前向时记录 μ、σ；把 γ/√(σ²+ε) 吸收进投影矩阵 P；剩余偏置项在式 (6) 的所有 c_{i,l,h} 之间平均分摊。

> **MLPs and MSAs input layer normalizations.** More accurately, residual updates are Ẑ^l=MSA^l(LN^l(Z^{l−1}))+Z^{l−1}, Z^l=MLP^l(L̂N^l(Ẑ^l))+Ẑ^l, where L̂N^l/LN^l are LNs on MLP/MSA inputs. This does not affect corollaries about direct contributions of MLP/MSA layers because we only address their outputs; only Eq. 5 changes to x_i^{l,h}=α_i^{l,h}·LN^l(z_i^{l−1})·W_O^{l,h}.

**译**：**MLP/MSA 输入 LayerNorm。** 更准确地说，残差更新为 Ẑ^l=MSA^l(LN^l(Z^{l−1}))+Z^{l−1}、Z^l=MLP^l(L̂N^l(Ẑ^l))+Ẑ^l，其中 L̂N^l、LN^l 分别作用于 MLP、MSA 的输入。这不影响「MLP/MSA 直接贡献」的推论（我们只处理其输出），只把式 (5) 改为 x_i^{l,h}=α_i^{l,h}·LN^l(z_i^{l−1})·W_O^{l,h}。

### A.2 Mean-Ablation of the Class-Token Attended from Itself

> We show we can ignore the direct effect of the class token in the MSA term when decomposing into tokens (Section 5). We mean-ablate the class token's direct contribution in Eq. 6, simultaneously ablating class token and MLPs. Table 5: ImageNet zero-shot accuracy drop is small (Base 70.22/75.25/77.95; +class token ablation 69.37/74.38/76.89; +MLPs ablation 67.32/73.87/76.29).

**译**：说明按 token 分解时（第 5 节）可忽略 MSA 项中类别 token 的直接贡献。我们在式 (6) 中均值消融类别 token 的直接贡献，并同时消融类别 token 与 MLP。表 5：ImageNet 零样本准确率下降很小（Base 70.22/75.25/77.95；+类别 token 消融 69.37/74.38/76.89；+MLP 消融 67.32/73.87/76.29）。

### A.3 Text Descriptions

> **General text descriptions.** Prompted ChatGPT (GPT-3.5) with the prompt in Table 6 to produce image descriptions; manually prompted more examples for specific patterns (colors, letters). Result: 3,498 sentences.
> **Most common words.** 3,498 most common English words from Google's Trillion Word Corpus (Segaran & Hammerbacher, 2009).
> **Class-specific text descriptions.** Prompted ChatGPT with the template in Table 6 for each ImageNet class name; 28,767 unique sentences.
> **Random vectors.** A baseline set of 3,498 vectors sampled from a unit Gaussian.

**译**：**通用文本描述。** 用表 6 的提示词让 ChatGPT（GPT-3.5）生成图像描述，并针对发现的模式（颜色、字母）手动追加例子，共 3,498 句。**最常见词。** 取 Google Trillion Word Corpus 中 3,498 个最常见英文词（Segaran & Hammerbacher, 2009）。**类别特定描述。** 对每个 ImageNet 类名用表 6 模板提示 ChatGPT，得到 28,767 条唯一句子。**随机向量。** 从单位高斯采样 3,498 个向量作为基线。

> Table 6 gives the two ChatGPT prompts (general image characteristics; 40 characteristics true for a class, without naming the class).

**译**：表 6 给出两条 ChatGPT 提示词：一条要求给出通用图像特征；另一条要求给出对某个类别几乎都成立的 40 条特征，且不得提及类名。

### A.4 Additional Initial Description Pool Ablation

> We ablate the initial description pool. Class-specific descriptions (about 8× more examples) give higher accuracy with fewer descriptions per head (smaller m); with m=60 both pools are similar (Fig. 7).

**译**：对初始描述池做消融。类别特定描述（约多 8 倍例子）能用更少的每头描述（更小 m）达到更高准确率；m=60 时两种池效果相近（图 7）。

### A.5 TEXTSPAN Outputs for CLIP-ViT-L

> Tables 7–10 present the first 5 descriptions per head for the last 4 layers of CLIP-ViT-L. （逐头长表未逐项翻译，见原文 PDF Tables 7–10。）

**译**：表 7–10 给出 CLIP-ViT-L 最后 4 层每个头的前 5 条描述（逐头长表未逐项翻译，见原文 PDF）。

### A.6 Qualitative Results for Image Token Decomposition

> Figure 8(a) shows similarity heatmaps for text descriptions; highlighted objects match the text. Figure 8(b) shows relative heatmaps between two descriptions (difference), highlighting regions that make the representation more similar to one text than the other.

**译**：图 8(a) 是文本描述的相似度热图，高亮物体与文本相符；图 8(b) 是两条描述热图之差，突出「让表征更像其中一条文本而不像另一条」的区域。

### A.7 Most Similar Images to TEXTSPAN Results

> We randomly choose 3 attention heads from the last 4 layers of CLIP ViT-L. For each head, retrieve 3 ImageNet validation images with highest similarity between their head contribution and the top 10 text representations from TEXTSPAN. Figure 11 shows that in most cases the top text matches the image attributes.

**译**：从 CLIP ViT-L 最后 4 层随机选 3 个注意力头；对每个头，在 ImageNet 验证集中检索「头贡献与 TEXTSPAN 前 10 条文本表征相似度最高」的 3 张图。图 11 显示多数情况下最高文本与图像属性相符。

---

## 专题回答：Random-k 与 train 的选择机制

> 说明：TextSpan 论文本身**没有**名为 “Random-k” 或 “train” 的头选择机制。下面先澄清论文里实际有什么，再说明如果问题指的是 LTC/本项目时的对应实现。

### 1）论文里的 “Random-k” 实际是什么

论文中没有 “Random-k” 这个术语，最接近的是 **random heads 基线**（§4.2 “Reducing known spurious cues”，p.7；Table 3）：

- **定义**：随机选 **10 个注意力头**（论文的 k=10），对它们做 **mean-ablation**（把头的直接贡献替换为 ImageNet 验证集均值），然后评估 Waterbirds 的 zero-shot / worst-group accuracy。
- **选择流程**：`randomly choose 10 heads` → mean-ablate → 评测；**重复 5 次**，报告 **5 次中最好的准确率**（“reported the top accuracy out of 5 trials”）。
- **设计动机**：作为「没有定位信息、随便压几个头」的对照。如果 TEXTSPAN 选出的头不能稳定超过随机头的最好结果，就不能说明文本定位有效。注意这个基线是**偏乐观的随机基线**（取 5 次最好），所以 TEXTSPAN 超过它更有说服力。
- 另外附录 A.3 还有一个 “random vectors” 基线：用 3,498 个高斯随机向量代替文本描述，用于验证「文本方向」本身的作用；A.7 也随机抽 3 个头做定性检索展示。这些都不是「Random-k 选头算法」。

### 2）论文里的 “train” 是什么

TextSpan 论文中 **没有用训练来选择头**。论文反复强调 “without any additional training”：

- 选头方式是**人工标注**：先用 TEXTSPAN 给每个头生成文本描述，人工阅读这些描述，标注出 “geolocation / image-location” 等角色，然后 mean-ablate 这些头（§4.2）。
- 论文中的 “train” 只出现在 **CLIP 的预训练**（模型在 LAION-2B 上训练）或 “trained models” 的表述里，不是选头机制。
- 如果问题里的 “train” 指「用训练集选头、测试集评估」：这是 **LTC** 的做法，不是 TextSpan。LTC 在 train split 上计算每个头的 PRS/重要性分数，选 top 头，再在 test 上评估；本项目的 `18_ltc_repro_eval.py --select-split train` 就是这一流程。

### 3）代码位置

- **TextSpan 论文没有给出具体文件/函数名**；作者只给出项目页与代码链接：https://yossigandelsman.github.io/clip_decomposition/ 。论文中与 random 头相关的描述在 §4.2 与 Table 3、附录 A.3/A.7，不存在名为 `RandomK` 或 `train_selector` 的函数。
- **如果指 LTC**（本项目已下载的官方代码）：
  - 选头（train split）：`third_party/CLIP_LTC/main_bg.py` 的 `get_impt_heads`、`get_counts`、`get_correct_wrong`（来自 `utils/eval_utils.py`）；train/val/test 的 PRS 由 `compute_prs.py` 生成（默认 train，`--val`/`--test` 切换）。
  - random-k 对照：`main_bg.py` 中 `random.sample(...)` 从最后 4 层随机抽同数量头；mean-ablation 在 `utils/misc.py::ablate(..., type='mean')`。
  - 本项目复现脚本：`code/scripts/18_ltc_repro_eval.py`（train 选头 + val/test 评估 + 3 种子 random-k）。

### 4）通俗解释（可直接向导师汇报）

- **Random-k（随机选 k 个头）**：闭着眼睛从模型里抽 k 个头，按同样的方法压掉，看看准确率会不会也变好。它是「安慰剂/对照组」：如果随便压几个头也能提升，那定向选头就没有说服力。论文为了避免随机运气，重复 5 次并取最好的一次，仍然不如 TEXTSPAN，说明文本定位确实找到了有用的头。
- **train 选头（按训练集选）**：先在训练集上给每个头打分（LTC 用 PRS/重要性），把分数最高的 k 个头挑出来，再拿到测试集上压掉并评估。关键是「选头只看 train，test 只用来最终评估」，否则就是拿考试题调参。
- **TextSpan 的选头**：不训练分类器，也不在 train 上打分；它用文本描述「读懂」每个头在干什么（例如这个头总对应「地理定位」），人工把与背景/位置相关的头挑出来再压掉。优点是直观、可解释；缺点是依赖人工标注。
- **对本课题**：Random-k 是我们必须报告的对照（≥3 种子，均值±标准差）；train 选头对应 LTC 的官方流程；TextSpan 则提供「按文本方向解释头」的工具，用来定位水面/陆地两条捷径的头集合。
