# 《Attention Is All You Need》精读笔记

> **论文**：Ashish Vaswani et al., *Attention Is All You Need*, NIPS 2017.
> **对照原文**：`paper/05_文献/00_原文PDF/Attention Is All You Need.pdf`
> **术语表**：`docs/08_术语表.md`
> **修订说明**：本笔记已按批注修正原回答中的不准确处、补全缺失细节，并统一了 query/key/value 与 Q/K/V 的用法。原文引用保留英文原句，附中文解释；两张原有图片引用保留在原位置。

---

## 0. 术语与符号约定

### 0.1 符号表

| 记号 | 含义 | base model 取值 |
|---|---|---|
| $d_{model}$ | 模型宽度，也就是每个 token 向量的维度 | 512 |
| $d_k$ | 每个头中 query/key 的维度 | 64 |
| $d_v$ | 每个头中 value 的维度 | 64 |
| $h$ | 注意力头数 | 8 |
| $N$ | 编码器/解码器层数 | 6 |
| $d_{ff}$ | FFN 内层维度 | 2048 |
| $n$ | 序列长度，也就是 token 数 | 文本中可变；ViT 中为 197 |

### 0.2 大写与小写的约定

- **Q、K、V**：大写，指矩阵——一组 query/key/value 堆成的矩阵。
- **q、k、v**：小写，指单个向量，或每个头投影后的向量。
- **query（查询）、key（键）、value（值）**：指抽象角色。首次出现用中英对照，之后按语境使用。
- **分数矩阵**：$QK^\top/\sqrt{d_k}$，是 softmax 之前的未归一化分数。
- **注意力矩阵 / 注意力权重**：softmax 之后的 $n\times n$ 矩阵，每一行加起来等于 1。

### 0.3 三层符号，不要混

1. **单个注意力函数的输入**（§3.2.1）：Q、K 是 $d_k$ 维，V 是 $d_v$ 维。
2. **MultiHead 的输入**（§3.2.2）：Q、K、V 都是 $d_{model}$ 维。
3. **每个头内部**（§3.2.2）：$Q_i=QW_i^Q$、$K_i=KW_i^K$、$V_i=VW_i^V$，分别投到 $d_k、d_k、d_v$。

示意：

```text
同一输入 X（n × d_model）
        │
        ├── W_i^Q ──► Q_i（n × d_k）
        ├── W_i^K ──► K_i（n × d_k）
        └── W_i^V ──► V_i（n × d_v）
```

> 自注意力中 Q、K、V 同源，都来自同一个 X；多头只是在这个 X 上并行地做 h 套不同的投影和注意力。

---

## 1. 自注意力里 Q、K、V 分别由什么乘出来？三者形状一样吗？

### 核心回答

自注意力里 **Q、K、V 同源**，都来自同一输入表示 X（编码器第一层是 embedding，之后是上一层输出），不是三个不同输入。每个头再用各自的投影矩阵把 Q、K、V 投到低维：

$$
Q_i = QW_i^Q,\qquad K_i = KW_i^K,\qquad V_i = VW_i^V
$$

其中：

$$
W_i^Q,\ W_i^K \in \mathbb{R}^{d_{model}\times d_k},\qquad
W_i^V \in \mathbb{R}^{d_{model}\times d_v}
$$

形状要分三层看：

- **单个注意力函数**：Q、K 是 $n\times d_k$，V 是 $n\times d_v$。Q、K 必须同维才能做点积；V 的 $d_v$ 可以不同。
- **本文的取值**：$d_k=d_v=d_{model}/h=64$，所以每个头的 q/k/v 都是 $n\times64$，形状相同。
- **MultiHead 的输入（自注意力中）**：Q、K、V 是 $n\times d_{model}=n\times512$（base model）。

### 详细解析

1. **三层符号不要混**：
   - 单个注意力函数里，Q、K 的维度是 $d_k$，V 的维度是 $d_v$；
   - MultiHead 接收的 Q、K、V 是 $d_{model}$ 维；
   - 每个头再乘 $W_i^Q、W_i^K、W_i^V$，把维度降到 $d_k、d_k、d_v$。

2. **“小投影矩阵”具体多大**：base model 中 $W_i^Q、W_i^K、W_i^V$ 都是 $512\times64$；8 个头各有一套，参数不共享。

3. **Q、K 为什么必须同维**：注意力分数是 $Q_iK_i^\top$，点积要求两个向量长度相同，所以 Q、K 的 $d_k$ 必须一致。

4. **V 为什么可以不同**：V 不参与点积，只被加权求和；它的维度 $d_v$ 决定每个头输出的维度，所以 $d_v$ 和 $d_k$ 可以不同。本文只是取了 $d_k=d_v=64$。

5. **常见实现写法**：工程上常写成 $Q=XW^Q$、$K=XW^K$、$V=XW^V$，再切成 h 个头；这与原文“每个头用自己的 $W_i^Q$ 投 Q”是等价的。原文公式写成 $QW_i^Q$，是把投影放在每个头内部。

6. **易错点**：
   - 不要把“每个头的再投影”当成“Q/K/V 的来源”；Q/K/V 本身来自同一个输入 X。
   - 不要把小写 q/k/v 和大写 Q/K/V 混用；大写是矩阵，小写是向量或每个头的结果。
   - 不要笼统说“三者形状一定一样”；一般 Q/K 同维、V 可以不同，本文只是取了 $d_k=d_v=64$。

### 原文引用/图示

> **原文（§3.2.1, p.4）**：
> “The input consists of queries and keys of dimension $d_k$, and values of dimension $d_v$.”
>
> **中文**：输入由维度为 $d_k$ 的 query 和 key，以及维度为 $d_v$ 的 value 组成。

> **原文（§3.2.2, p.4）**：
> “Instead of performing a single attention function with $d_{model}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively.”
>
> **中文**：与其用 $d_{model}$ 维的 key、value、query 只做一次注意力，我们发现更有利的做法是：用 h 组不同的、可学习的线性投影，分别把 query、key、value 投影到 $d_k$、$d_k$、$d_v$ 维。

> **原文（§3.2.3, p.5）**：
> “In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder.”
>
> **中文**：在自注意力层里，所有 key、value、query 都来自同一处，也就是编码器上一层的输出。

> **术语表（第 35 行）**：
> “Q / K / V：Query（我要找什么）、Key（我能提供什么）、Value（我携带的信息）。用 Q·K 算相关度，再对 V 加权求和。”

---

## 2. 多头注意力的“多”体现在哪一步？是算多次 softmax 再拼，还是别的？

### 核心回答

“多”体现在：用 $h$ 组**不同**的可学习线性投影，把同一组 Q/K/V 分别投到 $d_k、d_k、d_v$；每个头**独立**做一次完整的 scaled dot-product attention——**每个头各算一次 softmax**，得到一张 $n\times n$ 的注意力矩阵；各输出 $d_v$ 维；把 h 个输出拼接，再乘 $W^O$ 投回 $d_{model}$。

所以不是“先算一次 softmax 再切 h 份”，而是 **h 次 softmax，再拼接**。

### 详细解析

**公式**：

$$
\mathrm{head}_i = \mathrm{Attention}\left(QW_i^Q,\ KW_i^K,\ VW_i^V\right)
$$

$$
\mathrm{MultiHead}(Q,K,V)
= \mathrm{Concat}\left(\mathrm{head}_1,\dots,\mathrm{head}_h\right)W^O
$$

1. **base model 的数值**：$h=8$，$d_k=d_v=64$；每个头输出 64 维；拼接后 $8\times64=512$ 维；$W^O$ 是 $512\times512$，再投回 $d_{model}=512$。
2. **big model 的数值**：$h=16$，$d_{model}=1024$；每个头仍是 64 维；拼接后 $16\times64=1024$ 维。
3. **为什么总计算量与单头全维相似**：每个头的维度从 $d_{model}$ 降到 $d_{model}/h$，h 个头合起来与单头全维同量级（原文 p.5）。
4. **多头的意义**：让模型在不同表示子空间、不同位置联合注意；如果只用一个头做平均，会抑制这种能力（原文 p.5）。
5. **易错点**：
   - “多”不只是“投影多”，还是“注意力函数多、softmax 多”。
   - 每个头有自己的一套 $W_i^Q、W_i^K、W_i^V$，不是共享一套再复制。
   - 不要把 h 次 softmax 说成“一次 softmax 切 h 份”。

### 原文引用/图示

> **原文（§3.2.2, p.4–5）**：
> “Instead of performing a single attention function with $d_{model}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding $d_v$-dimensional output values. These are concatenated and once again projected, resulting in the final values.”
>
> **中文**：与其用 $d_{model}$ 维的 key、value、query 只做一次注意力，我们发现更有利的做法是：用 h 组不同的、可学习的线性投影，分别把 query、key、value 投影到 $d_k$、$d_k$、$d_v$ 维。然后在这些投影后的 query、key、value 上并行地做注意力函数，各得到 $d_v$ 维的输出值；把这些输出拼接起来，再做一次投影，得到最终的输出值。

> **原文（§3.2.2, p.5）**：
> “In this work we employ $h=8$ parallel attention layers, or heads. For each of these we use $d_k=d_v=d_{model}/h=64$.”
>
> **原文（§3.2.2, p.5）**：
> “Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.”

![image-20261128120154528](C:\Users\cz\AppData\Roaming\Typora\typora-user-images\image-20261128120154528.png)

---

## 3. 为什么说自注意力的代价随序列长度平方增长？这对图像意味着什么（这也解释了 ViT 为什么要先切块）

### 核心回答

自注意力每层要算一个 $n\times n$ 的分数矩阵：n 个 query 分别与 n 个 key 做点积，每个点积 $d_k$ 次乘加，所以每层约 $O(n^2d)$（Table 1 写 $O(n^2\cdot d)$）。这就是“代价随序列长度平方增长”。

对图像：如果把每个像素当一个 token，$224\times224=50{,}176$，$n^2\approx2.5\times10^9$，无法承受；ViT 先切 $16\times16$ patch，得到 $14\times14=196$ 个 patch，加上 CLS token 是 197 个 token，$n^2=197^2=38{,}809$，才可行。

注意：这是 **ViT 论文**的动机；Attention 论文本身只在结论里把图像列为未来工作，并没有真的把 Transformer 用到图像上。

### 详细解析

1. **平方从哪来**：
   - 对每个 query，都要和所有 n 个 key 算一个分数，得到 1 行 n 个数；
   - n 个 query 就是 $n\times n$ 的分数矩阵；
   - 每个分数是一次长度为 $d_k$ 的点积，约 $d_k$ 次乘加；
   - 所以每层约 $O(n^2d_k)$。h 个头合起来：$h\cdot n^2d_k=n^2\cdot(h d_k)=n^2d_{model}$，Table 1 简写为 $O(n^2\cdot d)$。

2. **和 §2 的“路径长度”区分**：
   - §2 说的是“关联任意两个输入/输出位置的信号，所需操作数随两位置间的距离增长；Transformer 把它降到常数，代价是有效分辨率下降”。这里讲的是**路径长度/有效分辨率**。
   - 平方复杂度说的是“每层要算 $n\times n$ 个分数”，是**总计算量**。两者不是同一件事，不能拿 §2 那段来解释平方代价。

3. **和 RNN、卷积比**：
   - 自注意力：每层 $O(n^2d)$，对 n 是平方、对 d 是线性；
   - 循环网络：每层 $O(nd^2)$，对 n 是线性、对 d 是平方；
   - 卷积：每层 $O(knd^2)$。
   - 所以 n<d 时，自注意力反而比循环网络便宜（§4, p.6–7）。“平方”不等于“一定比 RNN 慢”。

4. **图像数字**：
   - 若每个像素一个 token：$224\times224=50{,}176$，$n^2\approx2.52\times10^9$；
   - ViT 切 $16\times16$ patch：$224/16=14$，$14\times14=196$ 个 patch；加 CLS 为 197 个 token；
   - 197 个 token 的注意力矩阵是 $197\times197=38{,}809$，比像素级小约 6.5 万倍。

5. **ViT 的切块公式**：ViT 原文 §3.1 写的是 $N=HW/P^2$，其中 $P$ 是 patch 边长。$P=16$ 时，n 从 $HW$ 降到 $HW/256$，平方代价降到约 $1/P^4=1/65{,}536$。

6. **易错点**：不要拿 §2 的“常数级操作数/有效分辨率下降”来解释平方复杂度；那段回答的是“路径长度/有效分辨率”，不是“每层 $n\times n$ 分数矩阵”的总计算量。两个“代价”不要混。

7. **归属**：Attention 论文没有做图像；ViT 是后续工作，不能把 ViT 的切块动机说成这篇论文的内容。

### 原文引用/图示

> **Table 1 摘录（p.6）**：

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
|---|---|---|---|
| Self-Attention | $O(n^2\cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n\cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k\cdot n\cdot d^2)$ | $O(1)$ | $O(\log_k n)$ |

> **原文（§4, p.6）**：
> “a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires $O(n)$ sequential operations.”

> **原文（§2, p.2，易与平方复杂度混淆的一段）**：
> “In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. ... In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.”
>
> **注意**：这段解释的是“路径长度/有效分辨率”，不是“平方复杂度”。它回答的是另一个问题，不要拿来当本题答案。

> **原文（结论, p.10）**：
> “We plan to extend the Transformer to problems involving input and output modalities other than text and to investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video.”
>
> **中文**：我们计划把 Transformer 扩展到文本以外的输入/输出模态，并研究局部、受限的注意力机制，以高效处理图像、音频、视频等大输入/输出。

> **ViT 原文（§3.1, p.3）**：
> “we reshape the image ... into a sequence of flattened 2D patches ..., and $N=HW/P^2$ is the resulting number of patches.”

---

## 4. 3.1 Encoder and Decoder Stacks：一个编码器层 = 哪两个子层？每个子层外面包了什么？

### 核心回答

一个编码器层 = **两个子层**：

1. multi-head self-attention（多头自注意力）；
2. position-wise fully connected feed-forward network（逐位置全连接前馈网络）。

每个子层外面包的是：**残差连接，然后 LayerNorm**，即

$$
\mathrm{LayerNorm}\left(x+\mathrm{Sublayer}(x)\right)
$$

原论文是 **post-LN**（先加残差，再归一化），不是“先 LayerNorm 再进子层”。编码器堆 $N=6$ 层，所有子层和 embedding 的输出维度都是 $d_{model}=512$。

解码器在此基础上多一个**第三个子层**：对编码器输出做 multi-head attention（encoder-decoder attention）；解码器自注意力还要做 mask，防止看到后面的位置。

### 详细解析

1. **编码器**：6 个相同层，每层两个子层；每个子层都是“子层函数 + 残差 + LayerNorm”。
2. **解码器**：也是 6 层；除了编码器的两个子层，还插入第三个子层，对编码器输出做多头注意力；解码器自注意力要 mask 掉未来位置。
3. **残差 + LayerNorm 的顺序**：原论文写的是 $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$，即先加残差、再归一化。不要写成“先 LayerNorm 再进子层”。
4. **mask 的作用**：解码器自注意力在 softmax 之前把非法连接（未来位置）设为 $-\infty$，保证位置 i 只能看到小于 i 的输出。
5. **易错点**：
   - 不要漏掉解码器的第三个子层；
   - 不要把 post-LN 写成 pre-LN；
   - 不要把“残差 + LayerNorm”理解成“LayerNorm 后再加残差”。
6. **备注**：ViT 的实现常用 pre-LN，但本文原文是 post-LN；读这篇论文时以原文为准，不要把 ViT 的实现细节混进来。

### 原文引用/图示

> **原文（§3.1, p.3）**：
> “The encoder is composed of a stack of $N=6$ identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network. We employ a residual connection around each of the two sub-layers, followed by layer normalization. That is, the output of each sub-layer is $\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))$...”
>
> **原文（§3.1, p.3）**：
> “The decoder is also composed of a stack of $N=6$ identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. ... We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions.”

---

## 5. 3.2.1 Scaled Dot-Product Attention：为什么除以 $\sqrt{d_k}$？不除会怎样？

### 核心回答

除以 $\sqrt{d_k}$ 的目的：$d_k$ 大时，点积数值会变得很大，把 softmax 推入梯度极小的区域；除以 $\sqrt{d_k}$ 把数值尺度拉回来。

在原文的假设下（q、k 各分量独立、均值 0、方差 1），点积的方差是 $d_k$；除以 $\sqrt{d_k}$ 后方差回到 1。正缩放不改变“谁更相关”的排序，但会改变 softmax 的尖锐程度。

### 详细解析

1. **点积为什么大**：q、k 各有 $d_k$ 个分量，点积是 $d_k$ 项相加；在原文假设下，每一项均值 0、方差 1，所以点积均值 0、方差 $d_k$，标准差约 $\sqrt{d_k}$。$d_k$ 越大，点积越容易落在绝对值很大的地方。
2. **不除会怎样**：softmax 的输入（logits）数值范围太大，输出容易接近 one-hot，进入“梯度极小”的区域；梯度消失，训练变慢/不稳定。原文的措辞是 “pushing the softmax function into regions where it has extremely small gradients”。
3. **缩放后**：除以 $\sqrt{d_k}$ 后，点积的标准差回到 1 量级，softmax 落在更平缓、梯度更健康的区域。
4. **排序不变 ≠ 权重不变**：除以正数 $\sqrt{d_k}$ 不改变 logits 的相对大小，所以“哪个 key 更相关”的排序不变；但 softmax 是温度敏感的，缩放会改变权重的尖锐程度。说“排序不变”是对的，说“权重不变”就错了。
5. **additive vs dot-product**：$d_k$ 小时两者差不多；$d_k$ 大且不缩放时，additive attention 反而更好（原文 p.4）。这正是缩放必要的动机之一。
6. **易错点**：
   - “唯一目的”过强；原文是 “We suspect... To counteract this effect”，建议说“原文给出的目的/主要目的”；
   - “softmax 饱和”可以，但更贴原文的是“梯度极小/梯度消失”；
   - “q、k 各分量近似独立”是原文的**假设**，不是事实，答题时要注明“在原文假设下”。

### 原文引用/图示

> **原文（§3.2.1, p.4）**：
> “We compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values.”
>
> **原文（§3.2.1, p.4）**：
> “We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by $1/\sqrt{d_k}$.”
>
> **原文（脚注 4, p.4）**：
> “assume that the components of $q$ and $k$ are independent random variables with mean 0 and variance 1. Then their dot product, $q\cdot k=\sum_{i=1}^{d_k}q_ik_i$, has mean 0 and variance $d_k$.”

---

## 6. 3.2.2 Multi-Head Attention：8 个头各自投影到多少维？拼起来再投影回多少维？

### 核心回答

base model：

- 8 个头，各自投影到 $d_k=d_v=64$ 维；
- 每个头输出 64 维；
- 拼起来 $8\times64=512$ 维；
- 再乘 $W^O$（$512\times512$）投回 $d_{model}=512$。

big model：

- 16 个头，每个头仍是 64 维；
- 拼起来 $16\times64=1024$ 维；
- $d_{model}=1024$。

### 详细解析

**公式**：

$$
\mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)
$$

$$
\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O
$$

1. **$W^O$ 的形状**：$W^O\in\mathbb{R}^{h d_v\times d_{model}}$。base model 是 $512\times512$；big model 是 $1024\times1024$。
2. **为什么总计算量相似**：每个头的维度从 $d_{model}$ 降到 $d_{model}/h$，h 个头合起来与单头全维同量级（原文 p.5）。
3. **易错点**：说“拼起来再投影回 512 维”时，要注明这是 **base model**；一般应写“投回 $d_{model}$”。big model 不是 512，而是 1024。

### 原文引用/图示

> **原文（§3.2.2, p.5）**：
> “In this work we employ $h=8$ parallel attention layers, or heads. For each of these we use $d_k=d_v=d_{model}/h=64$.”
>
> **原文（§3.2.2, p.5）**：
> “Where the projections are parameter matrices $W_i^Q\in\mathbb{R}^{d_{model}\times d_k}$, $W_i^K\in\mathbb{R}^{d_{model}\times d_k}$, $W_i^V\in\mathbb{R}^{d_{model}\times d_v}$ and $W^O\in\mathbb{R}^{hd_v\times d_{model}}$.”

---

## 7. 3.3 / 3.4：前馈网络是什么形状？embedding 为什么要乘 $\sqrt{d_{model}}$？

### 核心回答

**FFN（前馈网络）**：对每个位置独立、相同地做

$$
512 \rightarrow 2048 \rightarrow 512
$$

即先线性变换、过 ReLU、再线性变换：

$$
\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2
$$

等价于两个 $1\times1$ 卷积。

**Embedding**：原文只说“把 embedding 层的权重乘 $\sqrt{d_{model}}$”，**没有解释原因**。常见解释是：让 embedding 与位置编码的量级可比（位置编码分量在 $[-1,1]$），相加时不让一方淹没另一方；具体理由与初始化有关，论文没有展开。

注意：$\sqrt{d_{model}}$（embedding 层）与 $1/\sqrt{d_k}$（注意力内部）不是同一个东西，不能把后者的理由搬到前者上。

### 详细解析

1. **FFN 的形状**：输入 $d_{model}=512$，内层 $d_{ff}=2048$，输出 $d_{model}=512$。FFN 对每个位置分别、相同地应用；不同层之间参数不同。
2. **为什么等价于两个 1×1 卷积**：1×1 卷积在每个位置上做一次线性变换，不跨位置混合；FFN 也是逐位置线性变换，所以两者等价。
3. **Embedding 乘 $\sqrt{d_{model}}$**：原文只给了操作，没有给理由。常见解释是尺度匹配：embedding 与位置编码要相加，位置编码的分量在 $[-1,1]$，乘 $\sqrt{d_{model}}$ 让两者的数值尺度可比，避免相加时一方被淹没。这个解释依赖初始化，论文没有展开，答题时不要把它说成原文明确结论。
4. **权重共享**：§3.4 还提到，两个 embedding 层和 pre-softmax 线性层共享同一个权重矩阵（原文 p.5）。
5. **易错点**：
   - 不要把 $1/\sqrt{d_k}$ 的理由（点积大→softmax 梯度小）搬到 $\sqrt{d_{model}}$ 上；
   - 不要漏掉 $d_{ff}=2048$，只说“线性→ReLU→线性”没有回答“形状”；
   - “线性变化”应写“线性变换”。

### 原文引用/图示

> **原文（§3.3, p.5）**：
> “This consists of two linear transformations with a ReLU activation in between. $\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$.”
>
> **原文（§3.3, p.5）**：
> “The dimensionality of input and output is $d_{model}=512$, and the inner-layer has dimensionality $d_{ff}=2048$.”
>
> **原文（§3.3, p.5）**：
> “While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1.”
>
> **原文（§3.4, p.5）**：
> “In the embedding layers, we multiply those weights by $\sqrt{d_{model}}$.”

---

## 8. 3.5 Positional Encoding：为什么自注意力本身“不知道顺序”？用 sin/cos 编码的是什么？

### 核心回答

自注意力没有循环也没有卷积，而且对 token 顺序是**置换等变**的；不注入位置信息，模型无法区分“谁在前、谁在后”。原论文把 sin/cos 位置编码**加到** input embedding 上（维度同为 $d_{model}$，不是拼接），加在编码器和解码器栈的底部：

$$
PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

不同维度对应不同频率的正弦曲线，波长从 $2\pi$ 到 $10000\cdot2\pi$ 等比排列。它编码的是绝对位置；但对固定偏移 k，$PE_{pos+k}$ 可以表示成 $PE_{pos}$ 的线性函数，所以模型容易学相对位置。可学习位置编码的实验结果几乎一样；选正弦是为了可能外推到训练时没见过的更长序列。

### 详细解析

1. **为什么“不知道顺序”**：自注意力对每个 token 的更新只依赖 token 之间的内容相似度；如果把 token 顺序打乱，输出只会跟着打乱，模型本身无法区分顺序。这叫置换等变（permutation equivariance）。原文用“无循环、无卷积”来表述这个事实。
2. **PE 是相加，不是拼接**：位置编码的维度和 embedding 一样，都是 $d_{model}$，所以直接相加；加在编码器/解码器栈的底部。
3. **公式里的 i**：$i=0,1,\dots,d_{model}/2-1$；偶数维用 sin，奇数维用 cos。每一维对应一条正弦曲线（cos 是相移的 sin）。
4. **波长**：第 i 维的波长是 $2\pi\cdot10000^{2i/d_{model}}$，从 $2\pi$ 到约 $10000\cdot2\pi$ 等比排列。
5. **相对位置**：对任意固定偏移 k，$PE_{pos+k}$ 是 $PE_{pos}$ 的线性函数；这是选择 sin/cos 的重要理由，使模型容易学“相对位置”而不是只记绝对位置。
6. **为什么不用可学习位置编码**：实验上两者几乎一样（Table 3 row E）；选正弦是因为它可能外推到更长的序列（原文 p.6）。
7. **易错点**：
   - PE 是**相加**，不是拼接；
   - cos 也是正弦曲线，不要说“只有 sin 是正弦”；
   - 不要只说“编码位置”，还要说“便于学相对位置/可外推”。

### 原文引用/图示

> **原文（§3.5, p.6）**：
> “Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add ‘positional encodings’ to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension $d_{model}$ as the embeddings, so that the two can be summed.”
>
> **原文（§3.5, p.6）**：
> “$PE(pos,2i)=\sin(pos/10000^{2i/d_{model}})$”
> “$PE(pos,2i+1)=\cos(pos/10000^{2i/d_{model}})$”
>
> **原文（§3.5, p.6）**：
> “where $pos$ is the position and $i$ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from $2\pi$ to $10000\cdot2\pi$.”
>
> **原文（§3.5, p.6）**：
> “we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$.”
>
> **原文（§3.5, p.6）**：
> “We also experimented with using learned positional embeddings ... and found that the two versions produced nearly identical results ... We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.”

---

## 9. 注意力函数是什么？197×197 从哪来？抑制一个头改的是什么？

### 核心回答

注意力函数可以描述为：把一个 query（查询）和一组 key-value（键-值）对映射成一个输出，其中 query、key、value 与输出都是向量。输出是各 value 的加权求和，权重由 query 与对应 key 的相容性函数（compatibility function）算出。

单个头、单个样本：

- 分数矩阵：$QK^\top/\sqrt{d_k}$，形状 $n\times n$；
- 注意力权重矩阵：对分数矩阵做 softmax，形状 $n\times n$，每行和为 1；
- 输出：注意力权重矩阵乘 V。

多头：每个头各有一张 $n\times n$ 矩阵。ViT-B/16 有 12 个头，所以每层是 **12 张 $197\times197$**，不是一张。$197=196$ 个 patch $+1$ 个 CLS token。

本课题的头级干预：**mean ablation** 把选中 $(l,h)$ 的 **64 维头输出状态**替换成数据集均值；其他头和残差流不动。它不删 token，不直接改写 $197\times197$ 注意力矩阵，也不直接改 Q/K/V 或 softmax。zero ablation 是把该头输出置零，同样不是把注意力矩阵置零。

### 详细解析

1. **分数矩阵 vs 注意力矩阵**：
   - $QK^\top/\sqrt{d_k}$ 是 softmax 之前的分数矩阵，可正可负；
   - softmax 之后才是注意力权重矩阵，每行和为 1；
   - 输出是“权重矩阵 × V”，所以输出是 value 的加权和。
2. **197 怎么来**：ViT 把 $224\times224$ 的图切成 $16\times16$ 的 patch，$224/16=14$，所以有 $14\times14=196$ 个 patch；再加 1 个 CLS token，共 197 个 token。术语表第 30、32、38 行写得很清楚：patch 196、CLS token、注意力权重 197×197。
3. **多头是 12 张**：ViT-B/16 有 12 个头，每个头有自己的 Q/K/V 和 softmax，所以每层有 12 张 $197\times197$ 的注意力矩阵。说“197×197”时要说明是“每个头一张”。
4. **本课题的干预点**：
   - 本课题主操作是 mean ablation：前向时把选中 $(l,h)$ 的 64 维头输出状态替换为数据集均值（`docs/07` S60；术语表第 79 行；`code/configs/base.yaml` 的 `method: mean_ablation`）。
   - hook 只改目标头的 64 维切片，其余头与残差流不动。
   - 它不删 token；不直接改写注意力矩阵；不直接改 Q/K/V 投影或 softmax。注意力矩阵仍按原样算出，只是该头对残差流的贡献被替换/移除。
   - zero ablation 是把该头输出置零，也不是把注意力矩阵置零。
5. **易错点**：
   - 不要把“抑制头”说成“删 token”；
   - 不要把“抑制头”说成“直接改注意力矩阵”或“改矩阵背后的计算”；按本课题实现，改的是该头输出的 64 维状态；
   - 不要把 197×197 说成整个模型只有一张；每个头各一张，ViT-B/16 是 12 张。

### 原文引用/图示

> **原文（§3.2, p.3–4）**：
> “An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.”
>
> **原文（Eq. 1, p.4）**：
> “$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$”

> **术语表（第 38 行）**：
> “注意力权重：token 之间‘看谁、看多重’的矩阵，形状 197×197。”
>
> **术语表（第 79 行）**：
> “mean ablation（中间激活消融）：前向时把选中头的状态替换成数据集均值。LTC 的主操作，也是本项目主实验操作。”
>
> **`docs/07` S60**：
> “主操作 mean ablation：把选中 `(l,h)` 的状态替换为该数据集上的均值……hook 只改目标头的 64 维切片，其余头与残差流不动。”

![image-20261128115550403](C:\Users\cz\AppData\Roaming\Typora\typora-user-images\image-20261128115550403.png)

---

## 10. 一页速查

| 项目 | 结论 |
|---|---|
| Q/K/V 的来源 | 自注意力中同源，都来自同一输入 X（上一层输出/embedding） |
| Q/K/V 的形状 | 自注意力中基座 Q/K/V 为 $n\times d_{model}$；每个头 q/k 为 $n\times d_k$，v 为 $n\times d_v$；本文 $d_k=d_v=64$ |
| 多头怎么算 | h 组不同投影 → 每个头各做一次 attention（各一次 softmax）→ concat → $W^O$ |
| 多头数值（base） | $h=8$，每头 64 维，concat 512，$W^O$ 512×512 |
| 平方复杂度 | 每层 $O(n^2d)$；$n\times n$ 分数矩阵 |
| 图像切块 | 像素级 $224^2=50{,}176$；patch 16 后 $14^2=196$，加 CLS 为 197 |
| 编码器层 | 多头自注意力 + 逐位置 FFN；每个子层 residual + LayerNorm（post-LN）；$N=6$ |
| 除以 $\sqrt{d_k}$ | 控制点积尺度，避免 softmax 进入梯度极小区域；正缩放不改变排序 |
| FFN 形状 | $512\to2048\to512$；线性→ReLU→线性；等价于两个 1×1 卷积 |
| Embedding 乘 $\sqrt{d_{model}}$ | 原文只给操作，未解释；常见解释是尺度匹配，不要与 $1/\sqrt{d_k}$ 混淆 |
| 位置编码 | sin/cos 加到 embedding；波长 $2\pi$ 到 $10000\cdot2\pi$；绝对位置 + 相对位置线性关系；可外推 |
| 注意力矩阵 | 每个头一张 $n\times n$；ViT-B/16 为 12 张 197×197 |
| mean ablation | 把选中头的 64 维输出状态替换为数据集均值；不删 token，不直接改写注意力矩阵 |

---

## 11. 自测题

1. 自注意力里 Q、K、V 分别从哪里来？为什么说它们“同源”？
2. 为什么 Q、K 必须同维，而 V 可以不同维？本文为什么三者都是 64 维？
3. 多头注意力是“一次 softmax 切 h 份”，还是“h 次 softmax 再拼”？为什么？
4. 自注意力的 $O(n^2d)$ 是怎么来的？它和 §2 的“路径长度/有效分辨率”有什么区别？
5. 如果把 224×224 的图直接当 token，n 和 n² 各是多少？ViT 切 16×16 后呢？
6. 编码器层的两个子层是什么？残差和 LayerNorm 的顺序是什么？
7. 为什么除以 $\sqrt{d_k}$？不除会怎样？为什么说“排序不变但权重会变”？
8. FFN 的形状是什么？embedding 乘 $\sqrt{d_{model}}$ 与注意力里的 $1/\sqrt{d_k}$ 有什么区别？
9. 位置编码为什么要“加”而不是“拼接”？sin/cos 编码的是绝对位置还是相对位置？
10. ViT 的 197×197 是怎么来的？本课题的 mean ablation 到底改的是哪一个量？

---

> **一句话总结**：这篇论文的核心是“用多头自注意力替代循环/卷积”；读的时候抓住三条线——**Q/K/V 的同源与投影层级**、**$n\times n$ 注意力矩阵带来的平方代价**、**残差 + LayerNorm + FFN + 位置编码如何把注意力堆成可训练的深层网络**。
