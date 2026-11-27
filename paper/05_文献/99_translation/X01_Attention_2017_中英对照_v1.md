# Attention Is All You Need —— 中英逐段对照阅读稿（v1）

- **原文标题**：Attention Is All You Need
- **作者**：Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin（八人同等贡献，署名顺序随机）
- **会议与年份**：31st Conference on Neural Information Processing Systems (NIPS 2017), Long Beach, CA, USA；arXiv:1706.03762v7 [cs.CL], 2 Aug 2023
- **本地 PDF**：`paper/05_文献/00_原文PDF/Attention Is All You Need.pdf`
  - 注：任务指定的 `X01_Attention_2017.pdf` 在目录中不存在，实际文件名为 `Attention Is All You Need.pdf`（内容即本篇）。PDF 未改名、未移动，只读打开。
- **声明**：本稿为阅读辅助稿，不是任务书要求的英文翻译交付件。
- **术语**：统一按 `docs/08_术语表.md`（token、自注意力、Q/K/V、多头、残差、LayerNorm 等）。

**覆盖范围**：摘要、§1 引言、§2 背景、§3 模型结构（3.1–3.5）、§4 为什么用自注意力（含表 1）、§5 训练（5.1–5.4）、§6 结果（6.1–6.3，含表 2–4）、§7 结论、致谢。

**未译部分**：参考文献（40 条）；附录 “Attention Visualizations”（图 3–5 的注意力可视化图）。本篇附录不含数学推导，也不含分任务超参表，只有可视化图与图注，故整体未译。

---

## Abstract

> The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

**译**：主流的序列转换（sequence transduction）模型都建立在包含编码器与解码器的复杂循环神经网络或卷积神经网络之上。表现最好的模型还会通过注意力机制把编码器和解码器连接起来。我们提出一种新的简单网络结构——Transformer，它完全基于注意力机制，彻底摒弃了循环与卷积。在两个机器翻译任务上的实验表明：这类模型质量更优，同时更易于并行化，训练所需时间也显著更短。我们的模型在 WMT 2014 英德翻译任务上取得 28.4 BLEU，比此前最好结果（包括集成模型）高出 2 BLEU 以上。在 WMT 2014 英法翻译任务上，我们的模型在 8 块 GPU 上训练 3.5 天后，建立了新的单模型最优 BLEU 分数 41.8，而训练成本仅为文献中最好模型的一小部分。我们还把 Transformer 成功应用于训练数据充足与数据有限的英文成分句法分析，说明它能很好地泛化到其他任务。

> 脚注（∗）：同等贡献。署名顺序随机。Jakob 提出用自注意力替代 RNN 并启动了评估这一想法的努力。Ashish 与 Illia 设计并实现了最初的 Transformer 模型，并在本工作的每个方面都起到了关键作用。Noam 提出缩放点积注意力（scaled dot-product attention）、多头注意力（multi-head attention）以及无参数的位置表示，并成为参与几乎每个细节的第二人。Niki 在最初的代码库与 tensor2tensor 中设计、实现、调优并评估了无数模型变体。Llion 也试验了新的模型变体，负责最初的代码库，以及高效的推理与可视化。Lukasz 与 Aidan 花了无数个漫漫长日，设计并实现了 tensor2tensor 的各个部分，替换了先前的代码库，大幅提升了结果并极大加速了我们的研究。
>
> （† 工作完成于 Google Brain 期间。‡ 工作完成于 Google Research 期间。）

---

## 1 Introduction

> Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures [38, 24, 15].

**译**：循环神经网络，尤其是长短期记忆网络 [13] 与门控循环神经网络 [7]，已被牢固确立为序列建模与转换问题（如语言建模和机器翻译 [35, 2, 5]）的最先进方法。此后大量工作持续拓展循环语言模型与编码器-解码器结构的边界 [38, 24, 15]。

> Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states ht, as a function of the previous hidden state ht−1 and the input for position t. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks [21] and conditional computation [32], while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.

**译**：循环模型通常沿着输入与输出序列的符号位置分解计算。它们把位置对齐到计算时间步上，生成一串隐状态 h_t，每个 h_t 是前一隐状态 h_{t−1} 与位置 t 输入的函数。这种内在的顺序性使得在单个训练样本内部无法并行，而序列越长这一点越关键，因为内存限制会约束跨样本的批处理。近期工作通过因式分解技巧 [21] 与条件计算 [32] 在计算效率上取得了显著改进，后者还同时提升了模型性能。但顺序计算这一根本约束依然存在。

> Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

**译**：注意力机制已成为各类任务中优秀的序列建模与转换模型不可或缺的组成部分，它允许建模依赖关系而不必考虑这些依赖在输入或输出序列中的距离 [2, 19]。然而，除极少数情况 [27] 外，这类注意力机制都是与循环网络结合使用的。

> In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

**译**：在本工作中我们提出 Transformer：这一模型结构回避循环，改为完全依靠注意力机制来建立输入与输出之间的全局依赖。Transformer 允许显著更多的并行化，并且在 8 块 P100 GPU 上仅训练 12 小时就能达到新的翻译质量最优。

---

## 2 Background

> The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12]. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

**译**：减少顺序计算这一目标同样是 Extended Neural GPU [16]、ByteNet [18] 与 ConvS2S [9] 的基础，它们都以卷积神经网络为基本构件，对所有输入与输出位置并行地计算隐表示。在这些模型中，若要关联任意两个输入或输出位置的信号，所需操作数随两位置间的距离增长：ConvS2S 为线性，ByteNet 为对数。这会使学习远距离位置之间的依赖更加困难 [12]。在 Transformer 中，这一点被降到常数级操作数，代价是注意力对各位置做加权平均后有效分辨率下降——我们用第 3.2 节所述的**多头注意力**来抵消这一影响。

> Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22].

**译**：**自注意力**（self-attention），有时也称内部注意力（intra-attention），是一种把单个序列中不同位置相互关联、从而算出该序列表示的注意力机制。自注意力已成功用于多种任务，包括阅读理解、摘要生成（生成式摘要）、文本蕴含，以及学习与任务无关的句子表示 [4, 27, 28, 22]。

> End-to-end memory networks are based on a recurrent attention mechanism instead of sequence-aligned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks [34].

**译**：端到端记忆网络基于循环式的注意力机制，而不是与序列对齐的循环，已被证明在简单语言的问答与语言建模任务上表现良好 [34]。

> To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution. In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9].

**译**：但据我们所知，Transformer 是第一个完全依靠自注意力来计算输入与输出表示、而不使用序列对齐的 RNN 或卷积的转换模型。以下各节我们将介绍 Transformer，说明采用自注意力的动机，并讨论它相对于 [17, 18]、[9] 等模型的优势。

---

## 3 Model Architecture

> Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations (x1, ..., xn) to a sequence of continuous representations z = (z1, ..., zn). Given z, the decoder then generates an output sequence (y1, ..., ym) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.

**译**：大多数有竞争力的神经序列转换模型采用编码器-解码器结构 [5, 2, 35]。在这里，编码器把符号表示的输入序列 (x_1, ..., x_n) 映射为连续表示序列 z = (z_1, ..., z_n)。给定 z，解码器随后逐个元素地生成符号输出序列 (y_1, ..., y_m)。每一步模型都是自回归的（auto-regressive）[10]：生成下一个符号时，把此前已生成的符号作为额外输入使用。

**图 1 译**：Transformer 模型结构。

> The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1, respectively.

**译**：Transformer 沿用这一总体结构，编码器与解码器都由堆叠的自注意力层与逐点（position-wise）全连接层构成，分别对应图 1 的左半部分与右半部分。

### 3.1 Encoder and Decoder Stacks

> **Encoder:** The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension dmodel = 512.

**译**：**编码器**：编码器由 N = 6 个相同层堆叠而成。每层有两个子层：第一个是多头自注意力机制，第二个是简单的逐点全连接前馈网络。我们在两个子层各自外面加一条残差连接 [11]，随后接层归一化（layer normalization）[1]。也就是说，每个子层的输出是 `LayerNorm(x + Sublayer(x))`，其中 `Sublayer(x)` 是该子层自身实现的函数。为便于这些残差连接，模型中所有子层以及嵌入层输出的维度都是 `d_model = 512`。

> 译者注：`x + Sublayer(x)` 就是残差连接——子层只负责算出“增量”，原向量 x 原样抄近路加回来。本课题干预 CLIP/ViT 的注意力头，改的正是这条残差流上被加进去的那一项，权重本身不变。

> **Decoder:** The decoder is also composed of a stack of N = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i.

**译**：**解码器**：解码器同样由 N = 6 个相同层堆叠而成。除每个编码器层已有的两个子层外，解码器还插入第三个子层，它对编码器栈的输出做多头注意力。与编码器类似，我们在每个子层外都加残差连接，随后接层归一化。我们还修改了解码器栈中的自注意力子层，阻止某个位置去注意它之后的位置。这种掩码，加上输出嵌入整体偏移一位，共同保证位置 i 的预测只能依赖位置小于 i 的已知输出。

### 3.2 Attention

> An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

**译**：注意力函数可以描述为：把一个 query（查询）和一组 key-value（键-值）对映射成一个输出，其中 query、key、value 与输出都是向量。输出是各 value 的加权求和，而赋给每个 value 的权重由 query 与对应 key 的相容性函数（compatibility function）算出。

> 译者注：这里的“权重”就是一张 n×n 的注意力矩阵（n 为 token 数）。ViT 输入 197 个 token 时它是 197×197；本课题“抑制某个头”改的是这张矩阵背后的那一路计算，而不是删掉 token。

**图 2 译**：（左）缩放点积注意力。（右）多头注意力由若干并行运行的注意力层组成。

#### 3.2.1 Scaled Dot-Product Attention

> We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension dk, and values of dimension dv. We compute the dot products of the query with all keys, divide each by √dk, and apply a softmax function to obtain the weights on the values.

**译**：我们把自己这种注意力称为“缩放点积注意力”（图 2）。其输入由维度为 d_k 的 query 与 key，以及维度为 d_v 的 value 组成。我们计算 query 与所有 key 的点积，把每个点积除以 `√d_k`，再施加 softmax 函数，得到作用在 value 上的权重。

> 译者注：除以 `√d_k` 的唯一目的是控制数值尺度，不改变“谁更相关”的排序。q、k 各分量若近似独立、均值 0 方差 1，点积的方差就是 d_k，开方后才回到 1 量级，softmax 才不会饱和。

> In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix Q. The keys and values are also packed together into matrices K and V. We compute the matrix of outputs as:

**译**：实际实现中，我们同时对一组 query 计算注意力函数，把它们打包成矩阵 Q；key 与 value 也分别打包成矩阵 K 与 V。输出矩阵按下式计算：

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V          (1)
```

读法：先算 Q 与 K 的转置之积（得到每个 query 对每个 key 的原始分数），每一行除以 `√d_k`，按行做 softmax 变成权重，最后用这些权重对 V 的各行加权求和。

> The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of 1/√dk. Additive attention computes the compatibility function using a feed-forward network with a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

**译**：最常用的两类注意力函数是加性注意力 [2] 与点积（乘性）注意力。点积注意力与我们的算法完全相同，只差 `1/√d_k` 这个缩放因子。加性注意力用一个带单隐层的前馈网络计算相容性函数。两者理论复杂度相近，但实践中点积注意力快得多、也更省空间，因为它可以用高度优化的矩阵乘法代码实现。

> While for small values of dk the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of dk [3]. We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients 4. To counteract this effect, we scale the dot products by 1/√dk.

**译**：当 d_k 较小时两种机制表现相近；当 d_k 较大时，若不缩放，加性注意力会优于点积注意力 [3]。我们推测：d_k 大时点积的数值会变得很大，把 softmax 推入梯度极小的区域（见脚注 4）。为抵消这一影响，我们把点积乘以 `1/√d_k`。

> 脚注（4）：为说明点积为何会变大，假设 q 与 k 的各分量是均值 0、方差 1 的独立随机变量。那么它们的点积 `q · k = Σ_{i=1}^{d_k} q_i k_i` 均值为 0、方差为 d_k。

> 译者注：这就是“缩放”的全部理由——数值稳定。推论：d_k 越大越必须缩放；ViT-B/16 每个头 d_k = 64，代进上式方差为 64，除以 `√64 = 8` 恰好回到 1 量级。

#### 3.2.2 Multi-Head Attention

> Instead of performing a single attention function with dmodel-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values h times with different, learned linear projections to dk, dk and dv dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding dv-dimensional output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.

**译**：与其用 d_model 维的 key、value、query 只做一次注意力，我们发现更有利的做法是：用 h 组不同的、可学习的线性投影，分别把 query、key、value 投影到 d_k、d_k、d_v 维，做 h 份。然后在这些投影后的 query、key、value 上并行地做注意力函数，各得到 d_v 维的输出值；把这些输出拼接（concat）起来，再做一次投影，得到最终的输出值，如图 2 所示。

> 译者注：这就是“拆头”：把 d_model 维的 Q/K/V 各自乘一个小矩阵，切成 h 份独立计算，算完再 concat 回 d_model 维。“头”之所以可单独干预，正是因为这 h 份在计算上互不共享参数、结果只是一段段拼起来。

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

**译**：多头注意力让模型能够在不同位置上联合关注来自不同表示子空间的信息；若只有单个注意力头，这种平均会把它们混在一起而抑制掉。

```text
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

读法：第 i 个头先用自己的一组投影矩阵把 Q/K/V 变窄到 d_k、d_v 维，各自算一次注意力，再把 h 个结果沿特征维拼接，最后乘输出矩阵 `W^O` 回到 d_model 维。

> Where the projections are parameter matrices WQi ∈ Rdmodel×dk, WKi ∈ Rdmodel×dk, WVi ∈ Rdmodel×dv and WO ∈ Rhdv×dmodel.

**译**：其中各投影为参数矩阵：`W_i^Q ∈ R^{d_model×d_k}`、`W_i^K ∈ R^{d_model×d_k}`、`W_i^V ∈ R^{d_model×d_v}`，以及 `W^O ∈ R^{h·d_v×d_model}`。

> In this work we employ h = 8 parallel attention layers, or heads. For each of these we use dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

**译**：本工作中我们采用 h = 8 个并行注意力层，即 8 个头。每个头取 `d_k = d_v = d_model / h = 64`。由于每个头的维度被压小，总计算量与“全维度单头注意力”相当。

> 译者注：数字要记牢：`d_model = 512`，`h = 8`，`d_k = d_v = 512/8 = 64`，`W^O` 形状 512×512。ViT/CLIP 沿用同一套账：768 = 12 头 × 64 维，所以“抑制第 i 个头”就是只截掉拼接结果里的第 i 段 64 维。

#### 3.2.3 Applications of Attention in our Model

> The Transformer uses multi-head attention in three different ways:

**译**：Transformer 以三种不同方式使用多头注意力：

> • In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [38, 2, 9].

**译**：• 在“编码器-解码器注意力”层中，query 来自前一个解码器层，而记忆（memory）的 key 与 value 来自编码器的输出。这使解码器的每个位置都能注意输入序列的所有位置，模仿了 [38, 2, 9] 等序列到序列模型中典型的编码器-解码器注意力机制。

> • The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.

**译**：• 编码器包含自注意力层。在自注意力层中，key、value 与 query 全部来自同一处，这里是编码器中前一层的输出。编码器的每个位置都可以注意编码器前一层的所有位置。

> • Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to −∞) all values in the input of the softmax which correspond to illegal connections. See Figure 2.

**译**：• 类似地，解码器中的自注意力层允许解码器的每个位置注意解码器中直到并包含该位置的所有位置。为保持自回归性质，必须阻止解码器中的向左信息流（即让未来位置的信息流回更早位置）。我们在缩放点积注意力内部实现这一点：把 softmax 输入中所有对应非法连接的值屏蔽掉（置为 −∞）。见图 2。

### 3.3 Position-wise Feed-Forward Networks

> In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

**译**：除注意力子层外，编码器与解码器的每一层还包含一个全连接前馈网络，它对每个位置分别且以相同方式施加。该网络由两次线性变换构成，中间夹一个 ReLU 激活。

```text
FFN(x) = max(0, x W_1 + b_1) W_2 + b_2          (2)
```

读法：先做一次线性变换（512 → 2048）再过 ReLU（负值截为 0），然后再做一次线性变换（2048 → 512）；同层内所有位置共用这两个矩阵，不同层之间不共用。

> While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1. The dimensionality of input and output is dmodel = 512, and the inner-layer has dimensionality dff = 2048.

**译**：不同位置之间这两次线性变换相同，但层与层之间使用不同参数。换一种说法，它等价于两个核大小为 1 的卷积。输入与输出的维度是 `d_model = 512`，内层维度是 `d_ff = 2048`。

### 3.4 Embeddings and Softmax

> Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension dmodel. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by √dmodel.

**译**：与其他序列转换模型类似，我们用可学习的嵌入把输入 token 与输出 token 转成 `d_model` 维向量。我们也用常见的可学习线性变换加 softmax 函数，把解码器输出转成“下一个 token”的预测概率。与 [30] 类似，我们的模型让两个嵌入层与 softmax 之前的线性变换共享同一个权重矩阵。在嵌入层中，我们把该权重乘以 `√d_model`。

**表 1 译**：不同层类型的最大路径长度、逐层复杂度与最少顺序操作数。n 为序列长度，d 为表示维度，k 为卷积的核大小，r 为受限自注意力中邻域的大小。

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
|---|---|---|---|
| Self-Attention | O(n² · d) | O(1) | O(1) |
| Recurrent | O(n · d²) | O(n) | O(n) |
| Convolutional | O(k · n · d²) | O(1) | O(log_k(n)) |
| Self-Attention (restricted) | O(r · n · d) | O(1) | O(n/r) |

（对应中文：层类型 / 每层复杂度 / 顺序操作数 / 最大路径长度。四行依次为：自注意力、循环、卷积、受限自注意力。）

### 3.5 Positional Encoding

> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

**译**：由于我们的模型既没有循环也没有卷积，为了让模型利用序列的顺序，必须注入关于 token 在序列中相对或绝对位置的信息。为此，我们在编码器栈与解码器栈底部的输入嵌入上加上“位置编码”（positional encodings）。位置编码与嵌入具有相同的维度 `d_model`，因此两者可以直接相加。位置编码有多种选择，既有可学习的也有固定的 [9]。

> In this work, we use sine and cosine functions of different frequencies:

**译**：在本工作中，我们使用不同频率的正弦与余弦函数：

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

读法：偶数维用 sin、奇数维用 cos；分母是随维度 i 指数增长的波长，i 越大波长越长（变化越慢），于是每一维对应一条不同频率的正弦波。

> where pos is the position and i is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset k, PEpos+k can be represented as a linear function of PEpos.

**译**：其中 pos 是位置，i 是维度。也就是说，位置编码的每一维都对应一条正弦曲线，各维波长构成从 2π 到 10000 · 2π 的等比数列。我们选择这一函数，是因为我们假设它能让模型容易学会按相对位置做注意力——因为对任意固定偏移 k，`PE_{pos+k}` 都可以表示为 `PE_pos` 的线性函数。

> We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

**译**：我们也试验了改用可学习的位置嵌入 [9]，发现两种版本结果几乎相同（见表 3 的 (E) 行）。我们选择正弦版本，是因为它可能让模型外推到比训练时更长的序列长度。

---

## 4 Why Self-Attention

> In this section we compare various aspects of self-attention layers to the recurrent and convolutional layers commonly used for mapping one variable-length sequence of symbol representations (x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd, such as a hidden layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we consider three desiderata.

**译**：本节我们把自注意力层与常用的循环层、卷积层从多个方面作比较，这些层都用于把一条变长的符号表示序列 (x_1, ..., x_n) 映射为另一条等长序列 (z_1, ..., z_n)（x_i, z_i ∈ R^d），例如典型序列转换编码器或解码器中的一个隐层。为说明我们采用自注意力的理由，我们考虑三条期望性质。

> One is the total computational complexity per layer. Another is the amount of computation that can be parallelized, as measured by the minimum number of sequential operations required.

**译**：其一，每层的总计算复杂度。其二，可并行的计算量，以所需的最少顺序操作数来衡量。

> The third is the path length between long-range dependencies in the network. Learning long-range dependencies is a key challenge in many sequence transduction tasks. One key factor affecting the ability to learn such dependencies is the length of the paths forward and backward signals have to traverse in the network. The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies [12]. Hence we also compare the maximum path length between any two input and output positions in networks composed of the different layer types.

**译**：其三，网络中长程依赖之间的路径长度。学习长程依赖是许多序列转换任务的关键难题。影响这种依赖学习能力的一个关键因素，是前向与反向信号在网络中必须经过的路径长度。输入与输出序列中任意位置组合之间的这些路径越短，长程依赖就越容易学到 [12]。因此我们还比较了由不同层类型构成的网络中，任意两个输入与输出位置之间的最大路径长度。

> As noted in Table 1, a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations. In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations. To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size r in the input sequence centered around the respective output position. This would increase the maximum path length to O(n/r). We plan to investigate this approach further in future work.

**译**：如表 1 所示，自注意力层用常数个顺序执行的操作就连通了所有位置，而循环层需要 O(n) 个顺序操作。就计算复杂度而言，当序列长度 n 小于表示维度 d 时，自注意力层比循环层更快；而在机器翻译中，最先进模型所用的句子表示（如 word-piece [38] 与 byte-pair [31] 表示）大多满足这一条件。为提升处理极长序列任务时的计算性能，可以把自注意力限制为只考虑输入序列中以相应输出位置为中心、大小为 r 的邻域。这会把最大路径长度增至 O(n/r)。我们计划在今后的工作中进一步研究这一做法。

> A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions. Doing so requires a stack of O(n/k) convolutional layers in the case of contiguous kernels, or O(logk(n)) in the case of dilated convolutions [18], increasing the length of the longest paths between any two positions in the network. Convolutional layers are generally more expensive than recurrent layers, by a factor of k. Separable convolutions [6], however, decrease the complexity considerably, to O(k · n · d + n · d2). Even with k = n, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model.

**译**：核宽度 k < n 的单个卷积层并不能连通输入与输出的所有位置对。要做到这一点，在连续核的情形需要 O(n/k) 层卷积堆叠，在空洞卷积 [18] 的情形需要 O(log_k(n)) 层，这会加长网络中任意两个位置之间最长路径的长度。卷积层通常比循环层更贵，相差 k 倍。不过，可分离卷积 [6] 能把复杂度显著降到 O(k · n · d + n · d²)。然而即便 k = n，可分离卷积的复杂度也只相当于“一个自注意力层 + 一个逐点前馈层”的组合——这正是我们模型采用的方案。

> As side benefit, self-attention could yield more interpretable models. We inspect attention distributions from our models and present and discuss examples in the appendix. Not only do individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences.

**译**：附带的好处是，自注意力可能带来更可解释的模型。我们检查了模型的注意力分布，并在附录中给出并讨论了例子。单个注意力头不仅清楚地学会了执行不同任务，许多头还表现出与句子句法结构、语义结构相关的行为。

---

## 5 Training

> This section describes the training regime for our models.

**译**：本节描述我们模型的训练方案。

### 5.1 Training Data and Batching

> We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs. Sentences were encoded using byte-pair encoding [3], which has a shared source-target vocabulary of about 37000 tokens. For English-French, we used the significantly larger WMT 2014 English-French dataset consisting of 36M sentences and split tokens into a 32000 word-piece vocabulary [38]. Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens.

**译**：我们在标准的 WMT 2014 英德数据集上训练，该数据集约含 450 万个句子对。句子用 byte-pair 编码 [3] 表示，源语言与目标语言共享约 37000 个 token 的词表。英法方向上，我们使用规模大得多的 WMT 2014 英法数据集（3600 万句），并把 token 切分为 32000 个 word-piece 的词表 [38]。句子对按近似序列长度一起分批。每个训练批次包含一组句子对，合计约 25000 个源端 token 与 25000 个目标端 token。

### 5.2 Hardware and Schedule

> We trained our models on one machine with 8 NVIDIA P100 GPUs. For our base models using the hyperparameters described throughout the paper, each training step took about 0.4 seconds. We trained the base models for a total of 100,000 steps or 12 hours. For our big models,(described on the bottom line of table 3), step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days).

**译**：我们在一台装有 8 块 NVIDIA P100 GPU 的机器上训练模型。对使用本文各处所述超参的基础（base）模型，每个训练步约耗时 0.4 秒；基础模型共训练 100,000 步，即 12 小时。对大（big）模型（见表 3 最下面一行），每步耗时 1.0 秒，共训练 300,000 步（3.5 天）。

### 5.3 Optimizer

> We used the Adam optimizer [20] with β1 = 0.9, β2 = 0.98 and ϵ = 10−9. We varied the learning rate over the course of training, according to the formula:

**译**：我们使用 Adam 优化器 [20]，取 β1 = 0.9、β2 = 0.98、ϵ = 10⁻⁹。训练过程中按下列公式改变学习率：

```text
lrate = d_model^(-0.5) · min(step_num^(-0.5), step_num · warmup_steps^(-1.5))          (3)
```

读法：前 warmup_steps 步内学习率随步数线性升高；此后按步数的平方根倒数下降；整体再乘 `d_model^(-1/2)` 做尺度调整。

> This corresponds to increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used warmup_steps = 4000.

**译**：这相当于在前 warmup_steps 个训练步内线性提高学习率，之后按步数平方根的倒数成比例下降。我们取 warmup_steps = 4000。

### 5.4 Regularization

> We employ three types of regularization during training:

**译**：训练期间我们采用三类正则化：

> **Residual Dropout** We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of Pdrop = 0.1.

**译**：**残差 Dropout**。我们对每个子层的输出施加 dropout [33]，位置在它被加回子层输入并做归一化之前。此外，我们对编码器栈与解码器栈中“嵌入 + 位置编码”的和也施加 dropout。基础模型使用比例 `P_drop = 0.1`。

> **Label Smoothing** During training, we employed label smoothing of value ϵls = 0.1 [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.

**译**：**标签平滑**。训练中我们采用取值为 `ϵ_ls = 0.1` 的标签平滑 [36]。这会损害困惑度（perplexity），因为模型学会变得更“不确定”，但能提升准确率与 BLEU 分数。

---

## 6 Results

### 6.1 Machine Translation

> On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big) in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is listed in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs. Even our base model surpasses all previously published models and ensembles, at a fraction of the training cost of any of the competitive models.

**译**：在 WMT 2014 英德翻译任务上，大 Transformer 模型（表 2 中的 Transformer (big)）比此前报告的最好模型（包括集成模型）高出 2.0 BLEU 以上，创下 28.4 的新最优 BLEU 分数。该模型的配置列于表 3 最下面一行。在 8 块 P100 GPU 上训练耗时 3.5 天。即便我们的基础模型也超过了此前发表的所有模型与集成模型，而训练成本只是任何一个竞争模型的一小部分。

> On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0, outperforming all of the previously published single models, at less than 1/4 the training cost of the previous state-of-the-art model. The Transformer (big) model trained for English-to-French used dropout rate Pdrop = 0.1, instead of 0.3.

**译**：在 WMT 2014 英法翻译任务上，我们的大模型取得 41.0 的 BLEU 分数，超过此前发表的所有单模型，训练成本不到此前最优模型的 1/4。用于英法方向训练的 Transformer (big) 模型使用 `P_drop = 0.1` 而非 0.3。

> 译者注：原文摘要与表 2 给英法大模型记的是 41.8，正文此处写 41.0（指 checkpoint 平均后的单模型结果），原文自身存在这一差异，引用时须注明来源位置。

> For the base models, we used a single model obtained by averaging the last 5 checkpoints, which were written at 10-minute intervals. For the big models, we averaged the last 20 checkpoints. We used beam search with a beam size of 4 and length penalty α = 0.6 [38]. These hyperparameters were chosen after experimentation on the development set. We set the maximum output length during inference to input length + 50, but terminate early when possible [38].

**译**：对基础模型，我们取 10 分钟间隔保存的检查点中最后 5 个做平均，得到单个模型；对大模型，平均最后 20 个检查点。我们使用束搜索，束宽为 4，长度惩罚 α = 0.6 [38]。这些超参是在开发集上实验后选定的。推理时我们把最大输出长度设为输入长度 + 50，但在可能时提前终止 [38]。

> Table 2 summarizes our results and compares our translation quality and training costs to other model architectures from the literature. We estimate the number of floating point operations used to train a model by multiplying the training time, the number of GPUs used, and an estimate of the sustained single-precision floating-point capacity of each GPU 5.

**译**：表 2 汇总了我们的结果，并把翻译质量与训练成本同文献中的其他模型结构作了比较。我们估计训练一个模型所用的浮点运算次数：用训练时间、所用 GPU 数量，以及每块 GPU 持续单精度浮点算力的估计值三者相乘（见脚注 5）。

> 脚注（5）：我们对 K80、K40、M40 与 P100 分别取 2.8、3.7、6.0 与 9.5 TFLOPS。

**表 2 译**：在英德与英法 newstest2014 测试集上，Transformer 以一小部分训练成本取得了优于此前最优模型的 BLEU 分数。

| Model | BLEU EN-DE | BLEU EN-FR | Training Cost (FLOPs) EN-DE | Training Cost (FLOPs) EN-FR |
|---|---|---|---|---|
| ByteNet [18] | 23.75 | | | |
| Deep-Att + PosUnk [39] | | 39.2 | | 1.0 · 10²⁰ |
| GNMT + RL [38] | 24.6 | 39.92 | 2.3 · 10¹⁹ | 1.4 · 10²⁰ |
| ConvS2S [9] | 25.16 | 40.46 | 9.6 · 10¹⁸ | 1.5 · 10²⁰ |
| MoE [32] | 26.03 | 40.56 | 2.0 · 10¹⁹ | 1.2 · 10²⁰ |
| Deep-Att + PosUnk Ensemble [39] | | 40.4 | | 8.0 · 10²⁰ |
| GNMT + RL Ensemble [38] | 26.30 | 41.16 | 1.8 · 10²⁰ | 1.1 · 10²¹ |
| ConvS2S Ensemble [9] | 26.36 | 41.29 | 7.7 · 10¹⁹ | 1.2 · 10²¹ |
| Transformer (base model) | 27.3 | 38.1 | 3.3 · 10¹⁸ | |
| Transformer (big) | 28.4 | 41.8 | 2.3 · 10¹⁹ | |

（表头四列依次为：模型 / 英德 BLEU / 英法 BLEU / 英德训练成本 / 英法训练成本。）

### 6.2 Model Variations

> To evaluate the importance of different components of the Transformer, we varied our base model in different ways, measuring the change in performance on English-to-German translation on the development set, newstest2013. We used beam search as described in the previous section, but no checkpoint averaging. We present these results in Table 3.

**译**：为评估 Transformer 各组成部分的重要性，我们以不同方式改动基础模型，测量英德翻译在开发集 newstest2013 上的性能变化。我们使用上一节所述的束搜索，但**不做**检查点平均。结果见表 3。

**表 3 译**：Transformer 结构的各种变动。未列出的取值与基础模型相同。所有指标均在英德翻译开发集 newstest2013 上测得。所列困惑度是按我们的 byte-pair 编码计算的**每 word-piece** 困惑度，不可与按词的困惑度相比。

| 行 | N | d_model | d_ff | h | d_k | d_v | P_drop | ε_ls | train steps | PPL (dev) | BLEU (dev) | params ×10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 6 | 512 | 2048 | 8 | 64 | 64 | 0.1 | 0.1 | 100K | 4.92 | 25.8 | 65 |
| (A) | 1 | | | 1 | 512 | 512 | | | | 5.29 | 24.9 | 4 |
| (A) | | | | 4 | 128 | 128 | | | | 5.00 | 25.5 | |
| (A) | | | | 16 | 32 | 32 | | | | 4.91 | 25.8 | |
| (A) | | | | 32 | 16 | 16 | | | | 5.01 | 25.4 | |
| (B) | | | | | 16 | | | | | 5.16 | 25.1 | 58 |
| (B) | | | | | 32 | | | | | 5.01 | 25.4 | 60 |
| (C) | 2 | | | | | | | | | 6.11 | 23.7 | 36 |
| (C) | 4 | | | | | | | | | 5.19 | 25.3 | 50 |
| (C) | 8 | | | | | | | | | 4.88 | 25.5 | 80 |
| (C) | | 256 | 32 | | | | | | | 5.75 | 24.5 | 28 |
| (C) | | 1024 | 128 | | | | | | | 4.66 | 26.0 | 168 |
| (C) | | | 1024 | | | | | | | 5.12 | 25.4 | 53 |
| (C) | | | 4096 | | | | | | | 4.75 | 26.2 | 90 |
| (D) | | | | | | | 0.0 | | | 5.77 | 24.6 | |
| (D) | | | | | | | 0.2 | | | 4.95 | 25.5 | |
| (D) | | | | | | | | 0.0 | | 4.67 | 25.3 | |
| (D) | | | | | | | | 0.2 | | 5.47 | 25.7 | |
| (E) | positional embedding instead of sinusoids（用可学习位置嵌入替代正弦编码） | | | | | | | | | 4.92 | 25.7 | |
| big | 6 | 1024 | 4096 | 16 | 64 | 64 | 0.3 | | 300K | 4.33 | 26.4 | 213 |

> In Table 3 rows (A), we vary the number of attention heads and the attention key and value dimensions, keeping the amount of computation constant, as described in Section 3.2.2. While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads.

**译**：表 3 的 (A) 组中，我们改变注意力头数以及注意力的 key、value 维度，同时按第 3.2.2 节所述保持计算量不变。单头注意力比最佳设置低 0.9 BLEU，而头数过多时质量也会下降。

> In Table 3 rows (B), we observe that reducing the attention key size dk hurts model quality. This suggests that determining compatibility is not easy and that a more sophisticated compatibility function than dot product may be beneficial. We further observe in rows (C) and (D) that, as expected, bigger models are better, and dropout is very helpful in avoiding over-fitting. In row (E) we replace our sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical results to the base model.

**译**：表 3 的 (B) 组中，我们看到减小注意力的 key 尺寸 d_k 会损害模型质量。这说明判断相容性并不容易，采用比点积更精细的相容性函数可能是有益的。在 (C)、(D) 组中我们进一步看到，如预期那样，更大的模型更好，而 dropout 对避免过拟合很有帮助。在 (E) 行我们把正弦位置编码换成可学习的位置嵌入 [9]，观察到与基础模型几乎相同的结果。

### 6.3 English Constituency Parsing

> To evaluate if the Transformer can generalize to other tasks we performed experiments on English constituency parsing. This task presents specific challenges: the output is subject to strong structural constraints and is significantly longer than the input. Furthermore, RNN sequence-to-sequence models have not been able to attain state-of-the-art results in small-data regimes [37].

**译**：为评估 Transformer 能否泛化到其他任务，我们在英文成分句法分析（constituency parsing）上做了实验。该任务有特殊的挑战：输出受很强的结构约束，且显著长于输入。此外，RNN 序列到序列模型在小数据情形下一直未能达到最优结果 [37]。

> We trained a 4-layer transformer with dmodel = 1024 on the Wall Street Journal (WSJ) portion of the Penn Treebank [25], about 40K training sentences. We also trained it in a semi-supervised setting, using the larger high-confidence and BerkleyParser corpora from with approximately 17M sentences [37]. We used a vocabulary of 16K tokens for the WSJ only setting and a vocabulary of 32K tokens for the semi-supervised setting.

**译**：我们在 Penn Treebank [25] 的华尔街日报（WSJ）部分（约 4 万句训练数据）上训练了一个 4 层、`d_model = 1024` 的 Transformer。我们还在半监督设置下训练它，使用了更大的 high-confidence 与 BerkleyParser 语料，约 1700 万句 [37]。仅用 WSJ 的设置使用 16K token 的词表，半监督设置使用 32K token 的词表。

> We performed only a small number of experiments to select the dropout, both attention and residual (section 5.4), learning rates and beam size on the Section 22 development set, all other parameters remained unchanged from the English-to-German base translation model. During inference, we increased the maximum output length to input length + 300. We used a beam size of 21 and α = 0.3 for both WSJ only and the semi-supervised setting.

**译**：我们只在第 22 节开发集上做了少量实验来选定 dropout（注意力与残差两处，见第 5.4 节）、学习率与束宽，其余参数都与英德基础翻译模型保持一致。推理时我们把最大输出长度增至输入长度 + 300。仅用 WSJ 与半监督两种设置都使用束宽 21、α = 0.3。

> Our results in Table 4 show that despite the lack of task-specific tuning our model performs surprisingly well, yielding better results than all previously reported models with the exception of the Recurrent Neural Network Grammar [8].

**译**：表 4 的结果显示，尽管没有做任务专门的调优，我们的模型表现仍出奇地好，除 Recurrent Neural Network Grammar [8] 之外，结果优于此前报告的所有模型。

> In contrast to RNN sequence-to-sequence models [37], the Transformer outperforms the BerkeleyParser [29] even when training only on the WSJ training set of 40K sentences.

**译**：与 RNN 序列到序列模型 [37] 不同，即便只在 4 万句的 WSJ 训练集上训练，Transformer 也优于 BerkeleyParser [29]。

**表 4 译**：Transformer 能很好地泛化到英文成分句法分析（结果在 WSJ 第 23 节上测得）。

| Parser | Training | WSJ 23 F1 |
|---|---|---|
| Vinyals & Kaiser el al. (2014) [37] | WSJ only, discriminative | 88.3 |
| Petrov et al. (2006) [29] | WSJ only, discriminative | 90.4 |
| Zhu et al. (2013) [40] | WSJ only, discriminative | 90.4 |
| Dyer et al. (2016) [8] | WSJ only, discriminative | 91.7 |
| Transformer (4 layers) | WSJ only, discriminative | 91.3 |
| Zhu et al. (2013) [40] | semi-supervised | 91.3 |
| Huang & Harper (2009) [14] | semi-supervised | 91.3 |
| McClosky et al. (2006) [26] | semi-supervised | 92.1 |
| Vinyals & Kaiser el al. (2014) [37] | semi-supervised | 92.1 |
| Transformer (4 layers) | semi-supervised | 92.7 |
| Luong et al. (2015) [23] | multi-task | 93.0 |
| Dyer et al. (2016) [8] | generative | 93.3 |

（表头三列依次为：解析器 / 训练方式 / WSJ 第 23 节 F1。）

---

## 7 Conclusion

> In this work, we presented the Transformer, the first sequence transduction model based entirely on attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with multi-headed self-attention.

**译**：在本工作中我们提出了 Transformer：第一个完全基于注意力的序列转换模型，用多头自注意力取代了编码器-解码器结构中最常用的循环层。

> For translation tasks, the Transformer can be trained significantly faster than architectures based on recurrent or convolutional layers. On both WMT 2014 English-to-German and WMT 2014 English-to-French translation tasks, we achieve a new state of the art. In the former task our best model outperforms even all previously reported ensembles.

**译**：在翻译任务上，Transformer 的训练速度显著快于基于循环层或卷积层的结构。在 WMT 2014 英德与 WMT 2014 英法两个翻译任务上，我们都达到了新的最优。在前一个任务上，我们最好的模型甚至超过了此前报告的所有集成模型。

> We are excited about the future of attention-based models and plan to apply them to other tasks. We plan to extend the Transformer to problems involving input and output modalities other than text and to investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video. Making generation less sequential is another research goals of ours.

**译**：我们对基于注意力的模型的未来感到兴奋，并计划把它们应用到其他任务。我们计划把 Transformer 扩展到输入与输出模态不限于文本的问题，并研究局部的、受限的注意力机制，以高效处理图像、音频、视频等大规模输入与输出。让生成过程更少顺序性也是我们的另一个研究目标。

> The code we used to train and evaluate our models is available at https://github.com/tensorflow/tensor2tensor.

**译**：我们用于训练与评估模型的代码可在 https://github.com/tensorflow/tensor2tensor 获取。

---

## Acknowledgements

> We are grateful to Nal Kalchbrenner and Stephan Gouws for their fruitful comments, corrections and inspiration.

**译**：我们感谢 Nal Kalchbrenner 与 Stephan Gouws 提出的富有成效的意见、更正与启发。

---

## 未译部分说明

**参考文献（References，[1]–[40]）未译**：文献条目按学术惯例保留原文，便于按 DOI / arXiv 号检索核对。

**附录（Attention Visualizations，图 3–5）未译**：本 PDF 的附录只有三张注意力可视化图及其图注（图 3 编码器第 5/6 层自注意力对远距离依赖 “making ... more difficult” 的跟踪；图 4 第 5、6 号头对 “its” 的指代消解；图 5 头行为与句子结构的关系），**不含数学推导，也不含各任务超参表**。图中大量内容是对示例句逐词标注的注意力连线，文本层只剩重复的词序列，转写没有阅读价值，故保留原图对照阅读。

> 译者注：论文附录那句 “individual attention heads clearly learn to perform different tasks”（第 4 节也提到）是本课题“按头归因、按头干预”的最早出处之一；但原文只做定性观察，没有给出打分或抑制方法。

--- END OF FILE ---
