# ResNet 中英对照阅读稿 v1

**原文**：He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*
**作者**：Kaiming He（何恺明）、Xiangyu Zhang、Shaoqing Ren、Jian Sun（Microsoft Research）
**会议年份**：CVPR 2016（arXiv 预印本 1512.03385v1，2015-12-10）
**本地 PDF**：`paper/05_文献/00_原文PDF/ResNet.pdf`
> 说明：任务描述里写的源文件名是 `X02_ResNet_2016.pdf`，但本机 `00_原文PDF/` 下该文件实际名为 `ResNet.pdf`。按要求未改名、未移动，直接从 `ResNet.pdf` 抽取文本。
**性质**：本稿为阅读辅助稿，不是任务书要求的英文翻译交付件。
**术语**：按 `docs/08_术语表.md` 统一（残差、残差连接、残差块、残差流、BatchNorm 等）；公式保留原式，后面加一句中文读法。
**覆盖范围**：摘要 ~ 第 4.3 节（含图 1–7 题注、表 1–8 题注与关键表数据）。
**未译部分**：附录（目标检测基线等）与参考文献未译。

阅读建议：先只看中文通读一遍抓结构，再回头逐段对照英文；涉及「残差为什么让深层网络可训练」的段落附有 `> 译者注`。

---

## Abstract 摘要

> Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers—8× deeper than VGG nets [41] but still having lower complexity. An ensemble of these residual nets achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task. We also present analysis on CIFAR-10 with 100 and 1000 layers.

**译**：更深的神经网络更难训练。我们提出一个残差学习框架，以缓解那些比以往所用网络深得多的网络的训练难题。我们把网络层显式地重新表达为学习相对于层输入的残差函数，而不是学习无参照（unreferenced）的函数。我们提供了充分的经验证据，表明这些残差网络更容易优化，并能从显著增加的深度中获得准确率提升。在 ImageNet 数据集上，我们评估了深度高达 152 层的残差网络——比 VGG 网络 [41] 深 8 倍，但复杂度仍然更低。这些残差网络的集成在 ImageNet 测试集上取得 3.57% 的错误率，该结果在 ILSVRC 2015 分类任务上获得第一名。我们还给出了在 CIFAR-10 上使用 100 层与 1000 层的分析。

> The depth of representations is of central importance for many visual recognition tasks. Solely due to our extremely deep representations, we obtain a 28% relative improvement on the COCO object detection dataset. Deep residual nets are foundations of our submissions to ILSVRC & COCO 2015 competitions¹, where we also won the 1st places on the tasks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation.

**译**：表征的深度对许多视觉识别任务至关重要。仅因为我们极其深的表征，就在 COCO 目标检测数据集上取得了 28% 的相对提升。深度残差网络是我们提交 ILSVRC 与 COCO 2015 竞赛¹ 的基础，我们还在 ImageNet 检测、ImageNet 定位、COCO 检测和 COCO 分割这些任务上均获得第一名。

> 注¹：http://image-net.org/challenges/LSVRC/2015/ 和 http://mscoco.org/dataset/#detections-challenge2015。

---

## 1 Introduction 引言

> Deep convolutional neural networks [22, 21] have led to a series of breakthroughs for image classification [21, 50, 40]. Deep networks naturally integrate low/mid/high-level features [50] and classifiers in an end-to-end multi-layer fashion, and the "levels" of features can be enriched by the number of stacked layers (depth). Recent evidence [41, 44] reveals that network depth is of crucial importance, and the leading results [41, 44, 13, 16] on the challenging ImageNet dataset [36] all exploit "very deep" [41] models, with a depth of sixteen [41] to thirty [16]. Many other non-trivial visual recognition tasks [8, 12, 7, 32, 27] have also greatly benefited from very deep models.

**译**：深度卷积神经网络 [22, 21] 为图像分类 [21, 50, 40] 带来了一系列突破。深度网络以端到端的多层方式自然地整合低/中/高层特征 [50] 与分类器，而特征的「层级」可以通过堆叠层数（深度）来丰富。近期证据 [41, 44] 表明，网络深度至关重要，且在富有挑战性的 ImageNet 数据集 [36] 上领先的结果 [41, 44, 13, 16] 都采用了「非常深」[41] 的模型，深度从十六 [41] 到三十 [16] 层不等。许多其他有难度的视觉识别任务 [8, 12, 7, 32, 27] 也极大受益于非常深的模型。

> Driven by the significance of depth, a question arises: Is learning better networks as easy as stacking more layers? An obstacle to answering this question was the notorious problem of vanishing/exploding gradients [1, 9], which hamper convergence from the beginning. This problem, however, has been largely addressed by normalized initialization [23, 9, 37, 13] and intermediate normalization layers [16], which enable networks with tens of layers to start converging for stochastic gradient descent (SGD) with backpropagation [22].

**译**：受深度重要性的驱动，产生了一个问题：学习更好的网络是否就像堆叠更多层一样简单？阻碍回答这一问题的是臭名昭著的梯度消失/爆炸问题 [1, 9]，它从一开始就妨碍收敛。然而，这一问题已在很大程度上被归一化初始化 [23, 9, 37, 13] 和中间归一化层 [16] 所解决，它们使具有数十层的网络能够借助反向传播 [22] 的随机梯度下降（SGD）开始收敛。

> When deeper networks are able to start converging, a degradation problem has been exposed: with the network depth increasing, accuracy gets saturated (which might be unsurprising) and then degrades rapidly. Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error, as reported in [11, 42] and thoroughly verified by our experiments. Fig. 1 shows a typical example.

**译**：当更深的网络能够开始收敛时，一个退化（degradation）问题暴露出来：随着网络深度增加，准确率饱和（这或许不足为奇），随后迅速下降。出乎意料的是，这种退化并非由过拟合引起，向一个已足够深的模型继续添加更多层会导致更高的训练误差，正如 [11, 42] 所报告、并被我们的实验充分验证的那样。图 1 展示了一个典型例子。

> The degradation (of training accuracy) indicates that not all systems are similarly easy to optimize. Let us consider a shallower architecture and its deeper counterpart that adds more layers onto it. There exists a solution by construction to the deeper model: the added layers are identity mapping, and the other layers are copied from the learned shallower model. The existence of this constructed solution indicates that a deeper model should produce no higher training error than its shallower counterpart. But experiments show that our current solvers on hand are unable to find solutions that are comparably good or better than the constructed solution (or unable to do so in feasible time).

**译**：（训练准确率的）退化表明，并非所有系统都同样容易优化。让我们考虑一个较浅的架构，以及在其上添加更多层而得到的更深对应架构。对更深的模型而言，存在一个由构造得到的解：新增的层是恒等映射，其余层则从已学好的较浅模型复制而来。这个构造解的存在表明，更深的模型其训练误差不应高于较浅的对应模型。但实验显示，我们手头现有的求解器无法找到与构造解相当或更好的解（或无法在可行时间内做到）。

> In this paper, we address the degradation problem by introducing a deep residual learning framework. Instead of hoping each few stacked layers directly fit a desired underlying mapping, we explicitly let these layers fit a residual mapping. Formally, denoting the desired underlying mapping as H(x), we let the stacked nonlinear layers fit another mapping of F(x) := H(x)−x. The original mapping is recast into F(x)+x. We hypothesize that it is easier to optimize the residual mapping than to optimize the original, unreferenced mapping. To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers.

**译**：本文通过引入深度残差学习框架来解决退化问题。我们并不寄望每若干堆叠层直接拟合一个期望的底层映射，而是显式地让这些层去拟合一个残差映射。形式上，记期望的底层映射为 H(x)，我们让堆叠的非线性层拟合另一个映射 F(x) := H(x)−x。原本的映射于是被重新表达为 F(x)+x。我们假设，优化残差映射比优化原始的、无参照的映射更容易。极端情况下，如果恒等映射是最优的，那么把残差推向零，比用一堆非线性层去拟合一个恒等映射更容易。

> 译者注：残差连接的核心就在这里——把「学 H(x)」换成「学 F(x)=H(x)−x」，最优解附近网络只需学一个小的修正量；若最优就是恒等映射，则令 F(x)≈0 即可，这远比用非线性层硬凑出恒等函数容易优化。

> The formulation of F(x)+x can be realized by feedforward neural networks with "shortcut connections" (Fig. 2). Shortcut connections [2, 34, 49] are those skipping one or more layers. In our case, the shortcut connections simply perform identity mapping, and their outputs are added to the outputs of the stacked layers (Fig. 2). Identity shortcut connections add neither extra parameter nor computational complexity. The entire network can still be trained end-to-end by SGD with backpropagation, and can be easily implemented using common libraries (e.g., Caffe [19]) without modifying the solvers.

**译**：F(x)+x 这种形式可以用带「捷径连接」（shortcut connections）的前馈神经网络来实现（图 2）。捷径连接 [2, 34, 49] 是指跳过一层或多层的连接。在我们的情形中，捷径连接只执行恒等映射，其输出被加到堆叠层的输出上（图 2）。恒等捷径连接既不增加额外参数，也不增加计算复杂度。整个网络仍可用带反向传播的 SGD 端到端训练，并且无需修改求解器、用常见库（如 Caffe [19]）即可轻松实现。

> 译者注：这条「+x」的近路既不加参数也不加算力，却让梯度能绕过中间层直接回传，是深层网络可训练的关键；它也是后面「普通网 vs 残差网」公平对比的基础。

> We present comprehensive experiments on ImageNet [36] to show the degradation problem and evaluate our method. We show that: 1) Our extremely deep residual nets are easy to optimize, but the counterpart "plain" nets (that simply stack layers) exhibit higher training error when the depth increases; 2) Our deep residual nets can easily enjoy accuracy gains from greatly increased depth, producing results substantially better than previous networks. Similar phenomena are also shown on the CIFAR-10 set [20], suggesting that the optimization difficulties and the effects of our method are not just akin to a particular dataset. We present successfully trained models on this dataset with over 100 layers, and explore models with over 1000 layers.

**译**：我们在 ImageNet [36] 上给出全面实验，以展示退化问题并评估我们的方法。我们表明：1) 我们极深的残差网络易于优化，而对应的「普通（plain）」网络（仅简单堆叠层）在深度增加时表现出更高的训练误差；2) 我们的深度残差网络能轻松地从大幅增加的深度中获益于准确率，产生显著优于以往网络的结果。CIFAR-10 数据集 [20] 上也出现了类似现象，说明这种优化困难以及我们方法的效果并不局限于某个特定数据集。我们给出了在该数据集上成功训练超过 100 层的模型，并探索了超过 1000 层的模型。

> On the ImageNet classification dataset [36], we obtain excellent results by extremely deep residual nets. Our 152-layer residual net is the deepest network ever presented on ImageNet, while still having lower complexity than VGG nets [41]. Our ensemble has 3.57% top-5 error on the ImageNet test set, and won the 1st place in the ILSVRC 2015 classification competition. The extremely deep representations also have excellent generalization performance on other recognition tasks, and lead us to further win the 1st places on: ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation in ILSVRC & COCO 2015 competitions. This strong evidence shows that the residual learning principle is generic, and we expect that it is applicable in other vision and non-vision problems.

**译**：在 ImageNet 分类数据集 [36] 上，我们通过极深的残差网络取得了优异结果。我们的 152 层残差网络是 ImageNet 上迄今展示过的最深网络，同时复杂度仍低于 VGG 网络 [41]。我们的集成在 ImageNet 测试集上取得 3.57% 的 top-5 误差，并在 ILSVRC 2015 分类竞赛中获得第一名。这种极深的表征在其他识别任务上也具有优异的泛化性能，并使我们进一步在 ILSVRC & COCO 2015 竞赛的以下任务中夺得第一名：ImageNet 检测、ImageNet 定位、COCO 检测和 COCO 分割。这一有力证据表明，残差学习原理具有通用性，我们预期它也适用于其他视觉与非视觉问题。

**图 1 译**：CIFAR-10 上 20 层与 56 层「普通」网络的训练误差（左）与测试误差（右）。更深的网络具有更高的训练误差，因而测试误差也更高。ImageNet 上的类似现象见图 4。

---

## 2 Related Work 相关工作

> **Residual Representations.** In image recognition, VLAD [18] is a representation that encodes by the residual vectors with respect to a dictionary, and Fisher Vector [30] can be formulated as a probabilistic version [18] of VLAD. Both of them are powerful shallow representations for image retrieval and classification [4, 48]. For vector quantization, encoding residual vectors [17] is shown to be more effective than encoding original vectors.

**译**：**残差表征。** 在图像识别中，VLAD [18] 是一种以相对于字典的残差向量进行编码的表征，而 Fisher Vector [30] 可表述为 VLAD 的概率版本 [18]。二者都是用于图像检索与分类 [4, 48] 的强大浅层表征。在向量量化中，编码残差向量 [17] 被证明比编码原始向量更有效。

> In low-level vision and computer graphics, for solving Partial Differential Equations (PDEs), the widely used Multigrid method [3] reformulates the system as subproblems at multiple scales, where each subproblem is responsible for the residual solution between a coarser and a finer scale. An alternative to Multigrid is hierarchical basis preconditioning [45, 46], which relies on variables that represent residual vectors between two scales. It has been shown [3, 45, 46] that these solvers converge much faster than standard solvers that are unaware of the residual nature of the solutions. These methods suggest that a good reformulation or preconditioning can simplify the optimization.

**译**：在低层视觉与计算机图形学中，为求解偏微分方程（PDE），广泛使用的多重网格方法（Multigrid）[3] 把系统重构成多个尺度上的子问题，其中每个子问题负责求解较粗与较细尺度之间的残差解。多重网格的一种替代方案是层次基预处理 [45, 46]，它依赖表示两个尺度之间残差向量的变量。已有研究表明 [3, 45, 46]，这些求解器比那些不知道解具有残差性质的标准化求解器收敛快得多。这些方法表明，良好的重新表达或预处理可以简化优化。

> **Shortcut Connections.** Practices and theories that lead to shortcut connections [2, 34, 49] have been studied for a long time. An early practice of training multi-layer perceptrons (MLPs) is to add a linear layer connected from the network input to the output [34, 49]. In [44, 24], a few intermediate layers are directly connected to auxiliary classifiers for addressing vanishing/exploding gradients. The papers of [39, 38, 31, 47] propose methods for centering layer responses, gradients, and propagated errors, implemented by shortcut connections. In [44], an "inception" layer is composed of a shortcut branch and a few deeper branches.

**译**：**捷径连接。** 引出捷径连接 [2, 34, 49] 的实践与理论已被研究了很长时间。训练多层感知机（MLP）的一个早期实践，是增加一个从网络输入连到输出的线性层 [34, 49]。在 [44, 24] 中，若干中间层被直接连接到辅助分类器，以应对梯度消失/爆炸。文献 [39, 38, 31, 47] 提出了对层响应、梯度和传播误差进行中心化的方法，通过捷径连接实现。在 [44] 中，一个「inception」层由一个捷径分支和若干更深的卷积分支组成。

> Concurrent with our work, "highway networks" [42, 43] present shortcut connections with gating functions [15]. These gates are data-dependent and have parameters, in contrast to our identity shortcuts that are parameter-free. When a gated shortcut is "closed" (approaching zero), the layers in highway networks represent non-residual functions. On the contrary, our formulation always learns residual functions; our identity shortcuts are never closed, and all information is always passed through, with additional residual functions to be learned. In addition, highway networks have not demonstrated accuracy gains with extremely increased depth (e.g., over 100 layers).

**译**：与我们的工作同期，「highway networks」[42, 43] 提出了带门控函数 [15] 的捷径连接。这些门是数据相关的、且带有参数，而我们的恒等捷径是无参数的。当门控捷径「关闭」（趋近于零）时，highway 网络中的这些层表示的是非残差函数。相反，我们的表述始终学习残差函数；我们的恒等捷径从不关闭，所有信息总是被传递过去，同时学习额外的残差函数。此外，highway 网络并未在深度极大增加（例如超过 100 层）时展示出准确率提升。

**图 2 译**：残差学习：一个构建块（building block）。

---

## 3 Deep Residual Learning 深度残差学习

### 3.1 Residual Learning 残差学习

> Let us consider H(x) as an underlying mapping to be fit by a few stacked layers (not necessarily the entire net), with x denoting the inputs to the first of these layers. If one hypothesizes that multiple nonlinear layers can asymptotically approximate complicated functions², then it is equivalent to hypothesize that they can asymptotically approximate the residual functions, i.e., H(x) −x (assuming that the input and output are of the same dimensions). So rather than expect stacked layers to approximate H(x), we explicitly let these layers approximate a residual function F(x) := H(x) −x. The original function thus becomes F(x)+x. Although both forms should be able to asymptotically approximate the desired functions (as hypothesized), the ease of learning might be different.

**译**：设 H(x) 为希望由若干堆叠层（不一定是整个网络）拟合的底层映射，x 表示这些层中第一层的输入。如果假设多个非线性层可以渐近地逼近复杂函数²，那么等价地，它们也可以渐近地逼近残差函数，即 H(x) −x（假设输入与输出维数相同）。因此，与其期望堆叠层去逼近 H(x)，我们显式地让这些层去逼近残差函数 F(x) := H(x) −x。原函数于是变为 F(x)+x。尽管两种形式都应当能渐近逼近目标函数（正如所假设的），但学习的难易程度可能不同。

> 注²（原文脚注）：这一假设目前仍是一个开放问题，见 [28]。

> 译者注：两种形式在表达能力上等价，差别在「好不好学」。当「什么都不改」是最优时，网络只需把 F(x) 压向 0，而压零是优化器最擅长的事，所以残差形式让极深网络更容易优化。

> This reformulation is motivated by the counterintuitive phenomena about the degradation problem (Fig. 1, left). As we discussed in the introduction, if the added layers can be constructed as identity mappings, a deeper model should have training error no greater than its shallower counterpart. The degradation problem suggests that the solvers might have difficulties in approximating identity mappings by multiple nonlinear layers. With the residual learning reformulation, if identity mappings are optimal, the solvers may simply drive the weights of the multiple nonlinear layers toward zero to approach identity mappings.

**译**：这一重新表达的动机来自关于退化问题的若干反直觉现象（图 1 左）。正如我们在引言中所讨论的，如果新增的层可以被构造成恒等映射，那么更深的模型其训练误差不应大于较浅的对应模型。退化问题表明，求解器可能难以用多个非线性层去逼近恒等映射。借助残差学习的重新表达，若恒等映射是最优的，求解器只需把多个非线性层的权重推向零，就能逼近恒等映射。

> 译者注：关键一步是把「拟合恒等映射」转化为「把残差拟合为零」。用 ReLU 这类非线性层去精确逼近恒等函数很难，而把权重压到 0 做起来容易，这就是残差块能消除退化的直观原因。

> In real cases, it is unlikely that identity mappings are optimal, but our reformulation may help to precondition the problem. If the optimal function is closer to an identity mapping than to a zero mapping, it should be easier for the solver to find the perturbations with reference to an identity mapping, than to learn the function as a new one. We show by experiments (Fig. 7) that the learned residual functions in general have small responses, suggesting that identity mappings provide reasonable preconditioning.

**译**：在真实情形中，恒等映射不太可能是最优的，但我们的重新表达仍可能有助于对问题做预处理（precondition）。如果最优函数比起零映射更接近恒等映射，那么求解器以恒等映射为参照去寻找扰动，应当比把该函数当作全新函数来学习更容易。我们通过实验（图 7）表明，学到的残差函数总体上响应很小，说明恒等映射提供了合理的预处理。

> 译者注：这里的「预条件」是数值优化里的概念：选一个好的起点（恒等映射）能让优化地形更平缓、收敛更快。残差响应普遍偏小（图 7）正是这一直觉的实验佐证。

### 3.2 Identity Mapping by Shortcuts 用捷径实现恒等映射

> We adopt residual learning to every few stacked layers. A building block is shown in Fig. 2. Formally, in this paper we consider a building block defined as:

**译**：我们把残差学习应用到每若干堆叠层上。一个构建块如图 2 所示。形式上，本文考虑如下定义的构建块：

```text
y = F(x, {W_i}) + x.        (1)
```

> 读法：输出 y 等于「残差函数 F（以输入 x 和权重集合 {W_i} 为参数）」再加上输入 x 本身。

> Here x and y are the input and output vectors of the layers considered. The function F(x, {Wi}) represents the residual mapping to be learned. For the example in Fig. 2 that has two layers, F = W2σ(W1x) in which σ denotes ReLU [29] and the biases are omitted for simplifying notations. The operation F + x is performed by a shortcut connection and element-wise addition. We adopt the second nonlinearity after the addition (i.e., σ(y), see Fig. 2). The shortcut connections in Eqn.(1) introduce neither extra parameter nor computation complexity. This is not only attractive in practice but also important in our comparisons between plain and residual networks. We can fairly compare plain/residual networks that simultaneously have the same number of parameters, depth, width, and computational cost (except for the negligible element-wise addition).

**译**：其中 x 与 y 是所考虑层的输入与输出向量。函数 F(x, {W_i}) 表示待学习的残差映射。对于图 2 中带两层的例子，F = W₂σ(W₁x)，其中 σ 表示 ReLU [29]，为简化记号省略了偏置。F + x 这一运算由一个捷径连接和逐元素相加完成。我们在相加之后采用第二个非线性（即 σ(y)，见图 2）。式 (1) 中的捷径连接既不引入额外参数，也不引入计算复杂度。这不仅在实践中具有吸引力，而且在我们对普通网络与残差网络的比较中也很重要。我们可以公平地比较参数数量、深度、宽度和计算代价都相同的普通/残差网络（除可忽略的逐元素相加外）。

> 译者注：「无参数、无额外算力」是后面所有对比的前提：普通网与残差网的参数、深度、宽度完全一致，唯一差别就是那条 +x 的近路，所以任何提升都能干净地归因于残差学习；反向传播时梯度也能经 +x 直接流回浅层。

> The dimensions of x and F must be equal in Eqn.(1). If this is not the case (e.g., when changing the input/output channels), we can perform a linear projection Ws by the shortcut connections to match the dimensions:

**译**：式 (1) 中 x 与 F 的维数必须相等。若不相等（例如改变输入/输出通道数时），我们可以通过捷径连接执行一个线性投影 W_s 来匹配维数：

```text
y = F(x, {W_i}) + W_s x.    (2)
```

> 读法：当 x 与 F 的维数不一致时，先用线性投影 W_s 把捷径上的 x 变换到与 F 相同维数，再相加。

> We can also use a square matrix Ws in Eqn.(1). But we will show by experiments that the identity mapping is sufficient for addressing the degradation problem and is economical, and thus Ws is only used when matching dimensions.

**译**：我们也可以在式 (1) 中使用方阵 W_s。但我们将通过实验表明，恒等映射对于解决退化问题已经足够且更经济，因此 W_s 仅在需要匹配维数时使用。

> The form of the residual function F is flexible. Experiments in this paper involve a function F that has two or three layers (Fig. 5), while more layers are possible. But if F has only a single layer, Eqn.(1) is similar to a linear layer: y = W1x + x, for which we have not observed advantages. We also note that although the above notations are about fully-connected layers for simplicity, they are applicable to convolutional layers. The function F(x, {Wi}) can represent multiple convolutional layers. The element-wise addition is performed on two feature maps, channel by channel.

**译**：残差函数 F 的形式是灵活的。本文实验涉及的 F 具有两层或三层（图 5），也可以有更多层。但如果 F 只有单层，式 (1) 就类似于一个线性层：y = W₁x + x，对此我们没有观察到优势。我们还注意到，尽管上述记号为了简单起见针对全连接层，但它们同样适用于卷积层。函数 F(x, {W_i}) 可以表示多个卷积层。逐元素相加是在两张特征图上逐通道进行的。

### 3.3 Network Architectures 网络架构

> We have tested various plain/residual nets, and have observed consistent phenomena. To provide instances for discussion, we describe two models for ImageNet as follows.

**译**：我们测试了多种普通/残差网络，并观察到一致的现象。为便于讨论，下面描述用于 ImageNet 的两个模型。

> **Plain Network.** Our plain baselines (Fig. 3, middle) are mainly inspired by the philosophy of VGG nets [41] (Fig. 3, left). The convolutional layers mostly have 3×3 filters and follow two simple design rules: (i) for the same output feature map size, the layers have the same number of filters; and (ii) if the feature map size is halved, the number of filters is doubled so as to preserve the time complexity per layer. We perform downsampling directly by convolutional layers that have a stride of 2. The network ends with a global average pooling layer and a 1000-way fully-connected layer with softmax. The total number of weighted layers is 34 in Fig. 3 (middle).

**译**：**普通网络。** 我们的普通基线（图 3 中）主要受 VGG 网络 [41]（图 3 左）设计理念的启发。卷积层大多使用 3×3 卷积核，并遵循两条简单设计规则：(i) 对于相同的输出特征图尺寸，各层具有相同数量的卷积核；(ii) 若特征图尺寸减半，则卷积核数量加倍，以保持每层的时间复杂度。我们直接用步长为 2 的卷积层进行下采样。网络以一个全局平均池化层和一个带 softmax 的 1000 路全连接层结束。图 3（中）中带权重的层总数为 34。

> It is worth noticing that our model has fewer filters and lower complexity than VGG nets [41] (Fig. 3, left). Our 34-layer baseline has 3.6 billion FLOPs (multiply-adds), which is only 18% of VGG-19 (19.6 billion FLOPs).

**译**：值得注意的是，我们的模型比 VGG 网络 [41]（图 3 左）具有更少的卷积核和更低的复杂度。我们的 34 层基线有 36 亿 FLOPs（乘加运算），仅为 VGG-19（196 亿 FLOPs）的 18%。

**图 3 译**：用于 ImageNet 的示例网络架构。左：VGG-19 模型 [41]（196 亿 FLOPs），作为参照。中：一个含 34 个参数层的普通网络（36 亿 FLOPs）。右：一个含 34 个参数层的残差网络（36 亿 FLOPs）。虚线捷径会增大维数。表 1 给出了更多细节与其他变体。

> **Residual Network.** Based on the above plain network, we insert shortcut connections (Fig. 3, right) which turn the network into its counterpart residual version. The identity shortcuts (Eqn.(1)) can be directly used when the input and output are of the same dimensions (solid line shortcuts in Fig. 3). When the dimensions increase (dotted line shortcuts in Fig. 3), we consider two options: (A) The shortcut still performs identity mapping, with extra zero entries padded for increasing dimensions. This option introduces no extra parameter; (B) The projection shortcut in Eqn.(2) is used to match dimensions (done by 1×1 convolutions). For both options, when the shortcuts go across feature maps of two sizes, they are performed with a stride of 2.

**译**：**残差网络。** 在上述普通网络的基础上，我们插入捷径连接（图 3 右），把网络转变为对应的残差版本。当输入与输出维数相同时，可以直接使用恒等捷径（式 (1)）（图 3 中的实线捷径）。当维数增加时（图 3 中的虚线捷径），我们考虑两种选择：(A) 捷径仍执行恒等映射，对增加的维数用额外的零元素填充。此选项不引入额外参数；(B) 使用式 (2) 中的投影捷径来匹配维数（由 1×1 卷积完成）。对于这两种选择，当捷径跨越两种尺寸的特征图时，都以步长 2 执行。

### 3.4 Implementation 实现细节

> Our implementation for ImageNet follows the practice in [21, 41]. The image is resized with its shorter side randomly sampled in [256, 480] for scale augmentation [41]. A 224×224 crop is randomly sampled from an image or its horizontal flip, with the per-pixel mean subtracted [21]. The standard color augmentation in [21] is used. We adopt batch normalization (BN) [16] right after each convolution and before activation, following [16]. We initialize the weights as in [13] and train all plain/residual nets from scratch. We use SGD with a mini-batch size of 256. The learning rate starts from 0.1 and is divided by 10 when the error plateaus, and the models are trained for up to 60 × 104 iterations. We use a weight decay of 0.0001 and a momentum of 0.9. We do not use dropout [14], following the practice in [16].

**译**：我们用于 ImageNet 的实现遵循 [21, 41] 的做法。把图像短边在 [256, 480] 内随机采样进行缩放，以做尺度增强 [41]。从图像或其水平翻转中随机裁剪一个 224×224 的区域，并减去逐像素均值 [21]。使用 [21] 中的标准颜色增强。按照 [16] 的做法，我们在每个卷积之后、激活之前采用批归一化（BN）[16]。我们按 [13] 初始化权重，并从头训练所有普通/残差网络。我们使用小批量大小为 256 的 SGD。学习率从 0.1 开始，当误差进入平台时除以 10，模型最多训练 60 × 10⁴ 次迭代。我们使用 0.0001 的权重衰减和 0.9 的动量。按照 [16] 的做法，我们不使用 dropout [14]。

> In testing, for comparison studies we adopt the standard 10-crop testing [21]. For best results, we adopt the fully-convolutional form as in [41, 13], and average the scores at multiple scales (images are resized such that the shorter side is in {224, 256, 384, 480, 640}).

**译**：在测试时，为了对比研究，我们采用标准的 10-crop 测试 [21]。为获得最佳结果，我们采用如 [41, 13] 中的全卷积形式，并对多个尺度下的得分取平均（把图像缩放到短边处于 {224, 256, 384, 480, 640}）。

---

## 4 Experiments 实验

### 4.1 ImageNet Classification ImageNet 分类

> We evaluate our method on the ImageNet 2012 classification dataset [36] that consists of 1000 classes. The models are trained on the 1.28 million training images, and evaluated on the 50k validation images. We also obtain a final result on the 100k test images, reported by the test server. We evaluate both top-1 and top-5 error rates.

**译**：我们在由 1000 个类别组成的 ImageNet 2012 分类数据集 [36] 上评估我们的方法。模型在 128 万张训练图像上训练，在 5 万张验证图像上评估。我们还在 10 万张测试图像上获得了由测试服务器报告的最终结果。我们同时评估 top-1 和 top-5 两种错误率。

> **Plain Networks.** We first evaluate 18-layer and 34-layer plain nets. The 34-layer plain net is in Fig. 3 (middle). The 18-layer plain net is of a similar form. See Table 1 for detailed architectures.

**译**：**普通网络。** 我们首先评估 18 层与 34 层普通网络。34 层普通网络见图 3（中）；18 层普通网络形式类似。详细结构见表 1。

> The results in Table 2 show that the deeper 34-layer plain net has higher validation error than the shallower 18-layer plain net. To reveal the reasons, in Fig. 4 (left) we compare their training/validation errors during the training procedure. We have observed the degradation problem - the 34-layer plain net has higher training error throughout the whole training procedure, even though the solution space of the 18-layer plain network is a subspace of that of the 34-layer one.

**译**：表 2 的结果显示，更深的 34 层普通网络在验证集上的误差高于更浅的 18 层普通网络。为揭示原因，我们在图 4（左）中比较了它们在训练过程中的训练/验证误差。我们观察到了退化问题——34 层普通网络在整个训练过程中训练误差都更高，尽管 18 层普通网络的解空间是 34 层网络解空间的一个子空间。

> We argue that this optimization difficulty is unlikely to be caused by vanishing gradients. These plain networks are trained with BN [16], which ensures forward propagated signals to have non-zero variances. We also verify that the backward propagated gradients exhibit healthy norms with BN. So neither forward nor backward signals vanish. In fact, the 34-layer plain net is still able to achieve competitive accuracy (Table 3), suggesting that the solver works to some extent. We conjecture that the deep plain nets may have exponentially low convergence rates, which impact the reducing of the training error³. The reason for such optimization difficulties will be studied in the future.

**译**：我们认为这一优化困难不太可能由梯度消失引起。这些普通网络用 BN [16] 训练，BN 能确保前向传播的信号具有非零方差。我们还验证了在使用 BN 时反向传播的梯度具有健康的范数。因此前向与反向信号都不会消失。事实上，34 层普通网络仍能达到有竞争力的准确率（表 3），说明求解器在一定程度上是有效的。我们推测，深层普通网络可能具有指数级低的收敛速率，从而影响训练误差的降低³。这种优化困难的原因将在未来研究。

> 注³（原文脚注）：我们用更多的训练迭代（3 倍）做过实验，仍观察到退化问题，说明该问题无法仅靠使用更多迭代来切实解决。

> **Residual Networks.** Next we evaluate 18-layer and 34-layer residual nets (ResNets). The baseline architectures are the same as the above plain nets, expect that a shortcut connection is added to each pair of 3×3 filters as in Fig. 3 (right). In the first comparison (Table 2 and Fig. 4 right), we use identity mapping for all shortcuts and zero-padding for increasing dimensions (option A). So they have no extra parameter compared to the plain counterparts.

**译**：**残差网络。** 接下来我们评估 18 层与 34 层残差网络（ResNet）。基线结构与上述普通网络相同，只是如图 3（右）那样在每一对 3×3 卷积核上加入一个捷径连接。在第一次比较（表 2 与图 4 右）中，我们对所有捷径使用恒等映射，并对增加的维数使用零填充（选项 A）。因此它们与对应的普通网络相比没有额外参数。

> 注：原文此处写作 "expect"，应为 "except"，系原文排版笔误，译文按「除……之外」理解。

> We have three major observations from Table 2 and Fig. 4. First, the situation is reversed with residual learning – the 34-layer ResNet is better than the 18-layer ResNet (by 2.8%). More importantly, the 34-layer ResNet exhibits considerably lower training error and is generalizable to the validation data. This indicates that the degradation problem is well addressed in this setting and we manage to obtain accuracy gains from increased depth.

**译**：从表 2 和图 4，我们有三个主要观察。第一，在残差学习下情况发生了逆转——34 层 ResNet 优于 18 层 ResNet（高出 2.8%）。更重要的是，34 层 ResNet 表现出明显更低的训练误差，并且能泛化到验证数据。这表明在此设置下退化问题得到了很好的解决，我们成功地随深度增加获得了准确率提升。

> Second, compared to its plain counterpart, the 34-layer ResNet reduces the top-1 error by 3.5% (Table 2), resulting from the successfully reduced training error (Fig. 4 right vs. left). This comparison verifies the effectiveness of residual learning on extremely deep systems.

**译**：第二，与其对应的普通网络相比，34 层 ResNet 把 top-1 误差降低了 3.5%（表 2），这源于成功降低的训练误差（图 4 右对比左）。这一比较验证了残差学习在极深系统上的有效性。

> Last, we also note that the 18-layer plain/residual nets are comparably accurate (Table 2), but the 18-layer ResNet converges faster (Fig. 4 right vs. left). When the net is "not overly deep" (18 layers here), the current SGD solver is still able to find good solutions to the plain net. In this case, the ResNet eases the optimization by providing faster convergence at the early stage.

**译**：最后，我们还注意到，18 层普通/残差网络的准确率相当（表 2），但 18 层 ResNet 收敛更快（图 4 右对比左）。当网络「并不过深」（此处为 18 层）时，当前的 SGD 求解器仍能为普通网络找到好的解。在这种情况下，ResNet 通过在早期阶段提供更快的收敛来缓解优化。

**图 4 译**：在 ImageNet 上训练。细曲线表示训练误差，粗曲线表示中心裁剪的验证误差。左：18 层与 34 层的普通网络。右：18 层与 34 层的 ResNet。在此图中，残差网络与其对应的普通网络相比没有额外参数。

> **Identity vs. Projection Shortcuts.** We have shown that parameter-free, identity shortcuts help with training. Next we investigate projection shortcuts (Eqn.(2)). In Table 3 we compare three options: (A) zero-padding shortcuts are used for increasing dimensions, and all shortcuts are parameter-free (the same as Table 2 and Fig. 4 right); (B) projection shortcuts are used for increasing dimensions, and other shortcuts are identity; and (C) all shortcuts are projections. Table 3 shows that all three options are considerably better than the plain counterpart. B is slightly better than A. We argue that this is because the zero-padded dimensions in A indeed have no residual learning. C is marginally better than B, and we attribute this to the extra parameters introduced by many (thirteen) projection shortcuts. But the small differences among A/B/C indicate that projection shortcuts are not essential for addressing the degradation problem. So we do not use option C in the rest of this paper, to reduce memory/time complexity and model sizes. Identity shortcuts are particularly important for not increasing the complexity of the bottleneck architectures that are introduced below.

**译**：**恒等捷径与投影捷径。** 我们已经表明，无参数的恒等捷径有助于训练。接下来我们研究投影捷径（式 (2)）。在表 3 中我们比较三种选项：(A) 对增加的维数使用零填充捷径，所有捷径都无参数（与表 2 和图 4 右相同）；(B) 对增加的维数使用投影捷径，其他捷径为恒等；(C) 所有捷径都是投影。表 3 表明，三种选项都明显优于对应的普通网络。B 略优于 A，我们认为这是因为 A 中零填充的维数实质上没有进行残差学习。C 略优于 B，我们把这归因于众多（十三个）投影捷径所引入的额外参数。但 A/B/C 之间的微小差异表明，投影捷径对于解决退化问题并非必需。因此，为降低内存/时间复杂度和模型大小，我们在本文其余部分不使用选项 C。恒等捷径对于不增加下文所引入瓶颈架构的复杂度尤为重要。

> **Deeper Bottleneck Architectures.** Next we describe our deeper nets for ImageNet. Because of concerns on the training time that we can afford, we modify the building block as a bottleneck design⁴. For each residual function F, we use a stack of 3 layers instead of 2 (Fig. 5). The three layers are 1×1, 3×3, and 1×1 convolutions, where the 1×1 layers are responsible for reducing and then increasing (restoring) dimensions, leaving the 3×3 layer a bottleneck with smaller input/output dimensions. Fig. 5 shows an example, where both designs have similar time complexity.

**译**：**更深的瓶颈架构。** 接下来我们描述用于 ImageNet 的更深网络。考虑到我们能承受的训练时间，我们把构建块改成瓶颈（bottleneck）设计⁴。对每个残差函数 F，我们用 3 层堆叠而非 2 层（图 5）。这三层是 1×1、3×3 和 1×1 卷积，其中 1×1 层负责先降维再升维（恢复），使 3×3 层成为输入/输出维数更小的瓶颈。图 5 给出一个例子，两种设计的时间复杂度相近。

> 注⁴（原文脚注）：更深的非瓶颈 ResNet（如图 5 左）也能随深度增加而获得准确率提升（如在 CIFAR-10 上所示），但不如瓶颈 ResNet 经济。因此使用瓶颈设计主要是出于实际考虑。我们进一步注意到，普通网络的退化问题在瓶颈设计中同样可见。

**图 5 译**：用于 ImageNet 的更深的残差函数 F。左：一个构建块（作用于 56×56 特征图），如图 3 中用于 ResNet-34 的那样。右：用于 ResNet-50/101/152 的「瓶颈」构建块。

> The parameter-free identity shortcuts are particularly important for the bottleneck architectures. If the identity shortcut in Fig. 5 (right) is replaced with projection, one can show that the time complexity and model size are doubled, as the shortcut is connected to the two high-dimensional ends. So identity shortcuts lead to more efficient models for the bottleneck designs.

**译**：无参数的恒等捷径对瓶颈架构尤为重要。若把图 5（右）中的恒等捷径换成投影，可以证明时间复杂度和模型大小都会翻倍，因为该捷径连接到了两个高维端点。因此，对于瓶颈设计，恒等捷径能得到更高效的模型。

> **50-layer ResNet:** We replace each 2-layer block in the 34-layer net with this 3-layer bottleneck block, resulting in a 50-layer ResNet (Table 1). We use option B for increasing dimensions. This model has 3.8 billion FLOPs.

**译**：**50 层 ResNet：** 我们把 34 层网络中的每个 2 层块替换为这个 3 层瓶颈块，得到 50 层 ResNet（表 1）。对增加的维数我们使用选项 B。该模型有 38 亿 FLOPs。

> **101-layer and 152-layer ResNets:** We construct 101-layer and 152-layer ResNets by using more 3-layer blocks (Table 1). Remarkably, although the depth is significantly increased, the 152-layer ResNet (11.3 billion FLOPs) still has lower complexity than VGG-16/19 nets (15.3/19.6 billion FLOPs).

**译**：**101 层与 152 层 ResNet：** 我们通过使用更多的 3 层块构造 101 层与 152 层 ResNet（表 1）。值得注意的是，尽管深度显著增加，152 层 ResNet（113 亿 FLOPs）的复杂度仍低于 VGG-16/19 网络（153 亿/196 亿 FLOPs）。

> The 50/101/152-layer ResNets are more accurate than the 34-layer ones by considerable margins (Table 3 and 4). We do not observe the degradation problem and thus enjoy significant accuracy gains from considerably increased depth. The benefits of depth are witnessed for all evaluation metrics (Table 3 and 4).

**译**：50/101/152 层 ResNet 以相当大的幅度比 34 层网络更准确（表 3 与表 4）。我们没有观察到退化问题，因而从显著增加的深度中获得了可观的准确率提升。深度带来的好处在所有评估指标上都得到了体现（表 3 与表 4）。

> **Comparisons with State-of-the-art Methods.** In Table 4 we compare with the previous best single-model results. Our baseline 34-layer ResNets have achieved very competitive accuracy. Our 152-layer ResNet has a single-model top-5 validation error of 4.49%. This single-model result outperforms all previous ensemble results (Table 5). We combine six models of different depth to form an ensemble (only with two 152-layer ones at the time of submitting). This leads to 3.57% top-5 error on the test set (Table 5). This entry won the 1st place in ILSVRC 2015.

**译**：**与最先进方法的比较。** 在表 4 中我们与以往最佳的单模型结果进行比较。我们的 34 层 ResNet 基线已达到非常有竞争力的准确率。我们的 152 层 ResNet 单模型在验证集上的 top-5 误差为 4.49%。这一单模型结果优于此前所有的集成结果（表 5）。我们把六个不同深度的模型组成一个集成（提交时仅含两个 152 层模型）。这在测试集上得到 3.57% 的 top-5 误差（表 5）。该条目在 ILSVRC 2015 中获得第一名。

### 4.2 CIFAR-10 and Analysis CIFAR-10 与分析

> We conducted more studies on the CIFAR-10 dataset [20], which consists of 50k training images and 10k testing images in 10 classes. We present experiments trained on the training set and evaluated on the test set. Our focus is on the behaviors of extremely deep networks, but not on pushing the state-of-the-art results, so we intentionally use simple architectures as follows.

**译**：我们在 CIFAR-10 数据集 [20] 上做了更多研究，该数据集包含 10 个类别的 5 万张训练图像和 1 万张测试图像。我们给出在训练集上训练、在测试集上评估的实验。我们的关注点在于极深网络的行为，而不是冲击最先进结果，因此我们刻意使用如下简单架构。

> The plain/residual architectures follow the form in Fig. 3 (middle/right). The network inputs are 32×32 images, with the per-pixel mean subtracted. The first layer is 3×3 convolutions. Then we use a stack of 6n layers with 3×3 convolutions on the feature maps of sizes {32, 16, 8} respectively, with 2n layers for each feature map size. The numbers of filters are {16, 32, 64} respectively. The subsampling is performed by convolutions with a stride of 2. The network ends with a global average pooling, a 10-way fully-connected layer, and softmax. There are totally 6n+2 stacked weighted layers. The following table summarizes the architecture:

**译**：普通/残差架构遵循图 3（中/右）的形式。网络输入为 32×32 的图像，并减去逐像素均值。第一层是 3×3 卷积。然后我们在尺寸分别为 {32, 16, 8} 的特征图上使用 6n 层、每层为 3×3 卷积的堆叠，每个特征图尺寸对应 2n 层。卷积核数量分别为 {16, 32, 64}。下采样由步长为 2 的卷积完成。网络以一个全局平均池化、一个 10 路全连接层和 softmax 结束。带权重的堆叠层总数为 6n+2。下表概括了该架构：

```text
输出特征图尺寸   32×32   16×16   8×8
层数            1+2n    2n      2n
卷积核数量       16      32      64
```

> When shortcut connections are used, they are connected to the pairs of 3×3 layers (totally 3n shortcuts). On this dataset we use identity shortcuts in all cases (i.e., option A), so our residual models have exactly the same depth, width, and number of parameters as the plain counterparts.

**译**：当使用捷径连接时，它们连接到成对的 3×3 层（共 3n 条捷径）。在该数据集上我们在所有情况下都使用恒等捷径（即选项 A），因此我们的残差模型与对应的普通网络具有完全相同的深度、宽度和参数数量。

> We use a weight decay of 0.0001 and momentum of 0.9, and adopt the weight initialization in [13] and BN [16] but with no dropout. These models are trained with a mini-batch size of 128 on two GPUs. We start with a learning rate of 0.1, divide it by 10 at 32k and 48k iterations, and terminate training at 64k iterations, which is determined on a 45k/5k train/val split. We follow the simple data augmentation in [24] for training: 4 pixels are padded on each side, and a 32×32 crop is randomly sampled from the padded image or its horizontal flip. For testing, we only evaluate the single view of the original 32×32 image.

**译**：我们使用 0.0001 的权重衰减和 0.9 的动量，采用 [13] 的权重初始化和 BN [16]，但不使用 dropout。这些模型在两块 GPU 上以 128 的小批量大小训练。学习率从 0.1 开始，在第 32k 和 48k 次迭代时除以 10，并在第 64k 次迭代时终止训练，这些是在 45k/5k 的训练/验证划分上确定的。训练时我们遵循 [24] 中的简单数据增强：每边填充 4 个像素，并从填充后的图像或其水平翻转中随机裁剪 32×32 的区域。测试时，我们只评估原始 32×32 图像的单视图。

> We compare n = {3, 5, 7, 9}, leading to 20, 32, 44, and 56-layer networks. Fig. 6 (left) shows the behaviors of the plain nets. The deep plain nets suffer from increased depth, and exhibit higher training error when going deeper. This phenomenon is similar to that on ImageNet (Fig. 4, left) and on MNIST (see [42]), suggesting that such an optimization difficulty is a fundamental problem.

**译**：我们比较 n = {3, 5, 7, 9}，得到 20、32、44 和 56 层网络。图 6（左）显示了普通网络的行为。深层普通网络受深度增加之累，越深训练误差越高。这一现象与 ImageNet 上（图 4 左）以及 MNIST 上（见 [42]）的现象相似，表明这种优化困难是一个根本性问题。

> Fig. 6 (middle) shows the behaviors of ResNets. Also similar to the ImageNet cases (Fig. 4, right), our ResNets manage to overcome the optimization difficulty and demonstrate accuracy gains when the depth increases.

**译**：图 6（中）显示了 ResNet 的行为。同样与 ImageNet 的情形（图 4 右）相似，我们的 ResNet 设法克服了优化困难，并在深度增加时展现出准确率提升。

> We further explore n = 18 that leads to a 110-layer ResNet. In this case, we find that the initial learning rate of 0.1 is slightly too large to start converging⁵. So we use 0.01 to warm up the training until the training error is below 80% (about 400 iterations), and then go back to 0.1 and continue training. The rest of the learning schedule is as done previously. This 110-layer network converges well (Fig. 6, middle). It has fewer parameters than other deep and thin networks such as FitNet [35] and Highway [42] (Table 6), yet is among the state-of-the-art results (6.43%, Table 6).

**译**：我们进一步探索 n = 18，得到 110 层 ResNet。在这种情况下，我们发现 0.1 的初始学习率略大，难以开始收敛⁵。因此我们用 0.01 来预热训练，直到训练误差低于 80%（约 400 次迭代），然后再回到 0.1 继续训练。其余的学习调度与之前相同。这个 110 层网络收敛良好（图 6 中）。它比 FitNet [35] 和 Highway [42] 等其他深而窄的网络具有更少的参数（表 6），却跻身最先进结果之列（6.43%，表 6）。

> 注⁵（原文脚注）：以 0.1 的初始学习率，它在若干轮后开始收敛（<90% 误差），但仍能达到相近的准确率。

**图 6 译**：在 CIFAR-10 上训练。虚线表示训练误差，粗线表示测试误差。左：普通网络。plain-110 的误差高于 60%，未显示。中：ResNet。右：110 层与 1202 层的 ResNet。

> **Analysis of Layer Responses.** Fig. 7 shows the standard deviations (std) of the layer responses. The responses are the outputs of each 3×3 layer, after BN and before other nonlinearity (ReLU/addition). For ResNets, this analysis reveals the response strength of the residual functions. Fig. 7 shows that ResNets have generally smaller responses than their plain counterparts. These results support our basic motivation (Sec.3.1) that the residual functions might be generally closer to zero than the non-residual functions. We also notice that the deeper ResNet has smaller magnitudes of responses, as evidenced by the comparisons among ResNet-20, 56, and 110 in Fig. 7. When there are more layers, an individual layer of ResNets tends to modify the signal less.

**译**：**层响应分析。** 图 7 展示了层响应的标准差（std）。响应是每个 3×3 层在 BN 之后、其他非线性（ReLU/相加）之前的输出。对 ResNet 而言，这一分析揭示了残差函数的响应强度。图 7 表明，ResNet 的响应总体上小于对应的普通网络。这些结果支持了我们的基本动机（第 3.1 节）——残差函数可能总体上比非残差函数更接近零。我们还注意到，更深的 ResNet 响应幅度更小，正如 ResNet-20、56 和 110 之间的比较（图 7）所表明的那样。当层数更多时，ResNet 的单个层倾向于对信号的修改更小。

**图 7 译**：CIFAR-10 上各层响应的标准差（std）。响应是每个 3×3 层的输出，在 BN 之后、非线性之前。上：各层按原始顺序显示。下：响应按降序排列。

> **Exploring Over 1000 layers.** We explore an aggressively deep model of over 1000 layers. We set n = 200 that leads to a 1202-layer network, which is trained as described above. Our method shows no optimization difficulty, and this 1202-layer network is able to achieve training error <0.1% (Fig. 6, right). Its test error is still fairly good (7.93%, Table 6).

**译**：**探索超过 1000 层。** 我们探索一个超过 1000 层的极深模型。我们设 n = 200，得到 1202 层网络，按上述方式训练。我们的方法没有表现出优化困难，这个 1202 层网络能够达到训练误差 <0.1%（图 6 右）。其测试误差仍然相当好（7.93%，表 6）。

> 注：抽取文本时此处曾出现 “103-layer” 的识别偏差；按上下文（“n = 200 得到 1202 层”）及原文应为 1202 层，译文据此保留 1202。

> But there are still open problems on such aggressively deep models. The testing result of this 1202-layer network is worse than that of our 110-layer network, although both have similar training error. We argue that this is because of overfitting. The 1202-layer network may be unnecessarily large (19.4M) for this small dataset. Strong regularization such as maxout [10] or dropout [14] is applied to obtain the best results ([10, 25, 24, 35]) on this dataset. In this paper, we use no maxout/dropout and just simply impose regularization via deep and thin architectures by design, without distracting from the focus on the difficulties of optimization. But combining with stronger regularization may improve results, which we will study in the future.

**译**：但在这种极深模型上仍有未解决的问题。这个 1202 层网络的测试结果比我们 110 层网络的结果差，尽管二者的训练误差相近。我们认为这是因为过拟合。对这个较小的数据集而言，1202 层网络可能没有必要这么大（19.4M 参数）。在该数据集上取得最佳结果（[10, 25, 24, 35]）时使用了 maxout [10] 或 dropout [14] 等强正则化。本文中我们不使用 maxout/dropout，只是通过设计、以深而窄的架构来施加正则化，以免偏离对优化难点的关注。但结合更强的正则化可能会改善结果，这将在未来研究。

### 4.3 Object Detection on PASCAL and MS COCO PASCAL 与 MS COCO 上的目标检测

> Our method has good generalization performance on other recognition tasks. Table 7 and 8 show the object detection baseline results on PASCAL VOC 2007 and 2012 [5] and COCO [26]. We adopt Faster R-CNN [32] as the detection method. Here we are interested in the improvements of replacing VGG-16 [41] with ResNet-101. The detection implementation (see appendix) of using both models is the same, so the gains can only be attributed to better networks. Most remarkably, on the challenging COCO dataset we obtain a 6.0% increase in COCO's standard metric (mAP@[.5, .95]), which is a 28% relative improvement. This gain is solely due to the learned representations.

**译**：我们的方法在其他识别任务上具有良好的泛化性能。表 7 和表 8 展示了在 PASCAL VOC 2007 与 2012 [5] 以及 COCO [26] 上的目标检测基线结果。我们采用 Faster R-CNN [32] 作为检测方法。这里我们感兴趣的是用 ResNet-101 替换 VGG-16 [41] 所带来的改进。使用两种模型的检测实现（见附录）相同，因此提升只能归因于更好的网络。最值得注意的是，在有挑战性的 COCO 数据集上，我们在 COCO 的标准指标（mAP@[.5, .95]）上取得了 6.0% 的提升，即 28% 的相对提升。这一提升完全归因于所学到的表征。

> Based on deep residual nets, we won the 1st places in several tracks in ILSVRC & COCO 2015 competitions: ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation. The details are in the appendix.

**译**：基于深度残差网络，我们在 ILSVRC & COCO 2015 竞赛的多个赛道中获得第一名：ImageNet 检测、ImageNet 定位、COCO 检测和 COCO 分割。细节见附录。

---

## 图表题注与关键表数据（Tables）

**表 1 译**：ImageNet 的架构。构建块以方括号给出（另见图 5），并标出堆叠的块数。下采样由步长为 2 的 conv3_1、conv4_1 和 conv5_1 完成。

| 网络 | FLOPs |
|---|---|
| 18-layer | 1.8×10⁹ |
| 34-layer | 3.6×10⁹ |
| 50-layer | 3.8×10⁹ |
| 101-layer | 7.6×10⁹ |
| 152-layer | 11.3×10⁹ |

（表 1 详细逐层配置本身是结构表，此处仅保留各网络 FLOPs 汇总，逐层参数见原文第 5 页。）

**表 2 译**：ImageNet 验证集上的 top-1 误差（%，10-crop 测试）。这里 ResNet 与对应的普通网络相比没有额外参数。图 4 展示了训练过程。

| 网络 | 18 layers | 34 layers |
|---|---|---|
| plain | 27.94 | 28.54 |
| ResNet | 27.88 | 25.03 |

**表 3 译**：ImageNet 验证集上的错误率（%，10-crop 测试）。VGG-16 基于我们的测试。ResNet-50/101/152 采用选项 B，即仅在增加维数处使用投影。

| model | top-1 err. | top-5 err. |
|---|---|---|
| VGG-16 [41] | 28.07 | 9.33 |
| GoogLeNet [44] | – | 9.15 |
| PReLU-net [13] | 24.27 | 7.38 |
| plain-34 | 28.54 | 10.02 |
| ResNet-34 A | 25.03 | 7.76 |
| ResNet-34 B | 24.52 | 7.46 |
| ResNet-34 C | 24.19 | 7.40 |
| ResNet-50 | 22.85 | 6.71 |
| ResNet-101 | 21.75 | 6.05 |
| ResNet-152 | 21.43 | 5.71 |

**表 4 译**：ImageNet 验证集上单模型结果的错误率（%）（† 为在测试集上报告）。

| method | top-1 err. | top-5 err. |
|---|---|---|
| VGG [41] (ILSVRC'14) | – | 8.43† |
| GoogLeNet [44] (ILSVRC'14) | – | 7.89 |
| VGG [41] (v5) | 24.4 | 7.1 |
| PReLU-net [13] | 21.59 | 5.71 |
| BN-inception [16] | 21.99 | 5.81 |
| ResNet-34 B | 21.84 | 5.71 |
| ResNet-34 C | 21.53 | 5.60 |
| ResNet-50 | 20.74 | 5.25 |
| ResNet-101 | 19.87 | 4.60 |
| ResNet-152 | 19.38 | 4.49 |

**表 5 译**：集成的错误率（%）。top-5 误差在 ImageNet 测试集上、由测试服务器报告。

| method | top-5 err. (test) |
|---|---|
| VGG [41] (ILSVRC'14) | 7.32 |
| GoogLeNet [44] (ILSVRC'14) | 6.66 |
| VGG [41] (v5) | 6.8 |
| PReLU-net [13] | 4.94 |
| BN-inception [16] | 4.82 |
| ResNet (ILSVRC'15) | 3.57 |

**表 6 译**：CIFAR-10 测试集上的分类误差。所有方法都使用数据增强。对 ResNet-110，我们运行 5 次并给出「最佳（均值±标准差）」，如 [43] 那样。

| method | # layers | # params | error (%) |
|---|---|---|---|
| Maxout [10] | – | – | 9.38 |
| NIN [25] | – | – | 8.81 |
| DSN [24] | – | – | 8.22 |
| FitNet [35] | 19 | 2.5M | 8.39 |
| Highway [42, 43] | 19 | 2.3M | 7.54 (7.72±0.16) |
| Highway [42, 43] | 32 | 1.25M | 8.80 |
| ResNet | 20 | 0.27M | 8.75 |
| ResNet | 32 | 0.46M | 7.51 |
| ResNet | 44 | 0.66M | 7.17 |
| ResNet | 56 | 0.85M | 6.97 |
| ResNet | 110 | 1.7M | 6.43 (6.61±0.16) |
| ResNet | 1202 | 19.4M | 7.93 |

**表 7 译**：使用基线 Faster R-CNN 在 PASCAL VOC 2007/2012 测试集上的目标检测 mAP（%）。更好的结果见表 10 与表 11。

| 网络 | VOC 07 test（train 07+12） | VOC 12 test（train 07++12） |
|---|---|---|
| VGG-16 | 73.2 | 70.4 |
| ResNet-101 | 76.4 | 73.8 |

**表 8 译**：使用基线 Faster R-CNN 在 COCO 验证集上的目标检测 mAP（%）。更好的结果见表 9。

| metric | mAP@.5 | mAP@[.5, .95] |
|---|---|---|
| VGG-16 | 41.5 | 21.2 |
| ResNet-101 | 48.4 | 27.2 |

---

## 未译部分

**附录 / 参考文献未译。** 附录（含 ILSVRC & COCO 各赛道的检测/定位/分割实现与更高分辨率结果表 9–16 等）与参考文献列表不属于阅读主线，本稿不再翻译。如需附录细节，请直接查阅原文 PDF 第 9 页及以后。


