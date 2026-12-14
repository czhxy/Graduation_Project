# -*- coding: utf-8 -*-
"""60_plot_block_diagram.py —— ResidualAttentionBlock（一层 Transformer block）示意图

在 PyCharm 里：右键本文件 → Run '60_plot_block_diagram'（纯绘图，不加载模型）。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe

【画什么】
    参照「多头注意力机制」「MLP」两张示意图的视觉语言（横向流程 + 绿色形状标签 +
    红色操作标注 + 底部直觉说明），画一层 CLIP ViT 的 ResidualAttentionBlock：
        z^{l-1} ─┬──────────────────────────⊕──┬──────────────────⊕──> z^l
                 ├→ LN₁ → MSA ──────────────┘  ├→ LN₂ → MLP ──────┘
    即 Pre-LN 结构：每个子层前先 LayerNorm，子层输出与输入残差相加。

【与论文式 2 的对应】
    ẑ_l = MSA_l(z_{l-1}) + z_{l-1}
    z_l = MLP_l(ẑ_l) + ẑ_l
    论文式把 LN 省略了；实际代码（open_clip transformer.py）里 LN 在子层输入前。

【输出】
    paper/03_图表/fig_block_diagram.png  (300 dpi)
    paper/03_图表/fig_block_diagram.pdf  (矢量)
"""
import sys
from pathlib import Path

from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.diagrams import INK, MUTED, RED, BLUE, GRAY, shape_tag, arrow, render

OUT_PNG = ROOT / "paper" / "03_图表" / "fig_block_diagram.png"
FILL_TOKEN, EDGE_TOKEN = "#eaf1fb", "#2f5597"   # token 张量：蓝
FILL_MSA, EDGE_MSA = "#e8f0fa", "#2f5597"       # MSA 子层：蓝
FILL_MLP, EDGE_MLP = "#eaf4e3", "#548235"       # MLP 子层：绿
FILL_LN, EDGE_LN = "#f3edf9", "#7030a0"         # LayerNorm：紫

Y = 4.15  # 主流程中线


def tensor_block(ax, x, y, w, h):
    """输入/输出 token 张量：带小格子的矩阵块（与 59 图一致）。"""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FILL_TOKEN,
                           edgecolor=EDGE_TOKEN, lw=1.4, zorder=3))
    for i in range(1, 4):
        ax.plot([x + w * i / 4] * 2, [y, y + h], color=EDGE_TOKEN, lw=0.55,
                alpha=0.75, zorder=4)
    for j in range(1, 5):
        ax.plot([x, x + w], [y + h * j / 5] * 2, color=EDGE_TOKEN, lw=0.55,
                alpha=0.75, zorder=4)


def sublayer(ax, x, y, w, h, title, sub, fill, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.06,rounding_size=0.14",
                                fc=fill, ec=edge, lw=1.5, zorder=3))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=edge, zorder=4)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
            fontsize=9.2, color=INK, zorder=4)


def ln_block(ax, x, y, text):
    ax.add_patch(FancyBboxPatch((x, y), 0.80, 0.50,
                                boxstyle="round,pad=0.05,rounding_size=0.08",
                                fc=FILL_LN, ec=EDGE_LN, lw=1.3, zorder=3))
    ax.text(x + 0.40, y + 0.25, text, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=EDGE_LN, zorder=4)


def plus_node(ax, x, y, r=0.19):
    ax.add_patch(Circle((x, y), r, fc="white", ec="#404040", lw=1.6, zorder=5))
    ax.text(x, y, "+", ha="center", va="center", fontsize=15,
            fontweight="bold", color="#404040", zorder=6)


def bypass(ax, x0, y_road, x1, color=GRAY):
    """残差旁路：从主线分叉，绕到上方，再落到加号节点顶部。"""
    ax.plot([x0, x0, x1], [Y, y_road, y_road], color=color, lw=1.4, zorder=2)
    ax.add_patch(FancyArrowPatch((x1, y_road), (x1, Y + 0.19),
                                 arrowstyle="-|>", mutation_scale=14,
                                 lw=1.4, color=color, zorder=2))
    ax.plot([x0], [Y], "o", ms=4.5, color=color, zorder=5)


def draw(ax):
    ax.set_ylim(0.75, 7.95)
    # ======================= 标题 =======================
    ax.text(0.40, 7.56, "ResidualAttentionBlock（一层 Transformer block）",
            fontsize=22, fontweight="bold", color="#222222", ha="left", va="center")
    ax.text(0.40, 7.06,
            "Pre-LN 结构：每个子层前先做 LayerNorm，子层输出再与输入残差相加（两次）",
            fontsize=13, color=RED, ha="left", va="center")

    # ======================= 主流程 =======================
    # 输入张量
    tensor_block(ax, 0.35, 3.55, 0.90, 1.20)
    shape_tag(ax, 0.80, 5.10, "L×d")
    ax.text(0.80, 3.38, r"$z^{l-1}$", fontsize=11, color=BLUE,
            ha="center", va="top")
    ax.text(0.80, 3.16, "输入 token", fontsize=9, color=MUTED,
            ha="center", va="top")

    # LN1
    ln_block(ax, 1.75, 3.90, "LN$_1$")
    ax.text(2.15, 3.72, "Pre-LN", fontsize=9, color=RED, ha="center", va="top")

    # MSA
    sublayer(ax, 2.85, 3.22, 1.40, 1.86, "MSA", "多头自注意力", FILL_MSA, EDGE_MSA)
    shape_tag(ax, 3.55, 5.30, "L×d")
    ax.text(3.55, 3.06, "token 间混合", fontsize=9, color=MUTED,
            ha="center", va="top")

    # 加号 1
    plus_node(ax, 4.75, Y)

    # LN2
    ln_block(ax, 5.40, 3.90, "LN$_2$")
    ax.text(5.80, 3.72, "Pre-LN", fontsize=9, color=RED, ha="center", va="top")

    # MLP
    sublayer(ax, 6.50, 3.22, 1.40, 1.86, "MLP", "FFN: d→4d→d",
             FILL_MLP, EDGE_MLP)
    shape_tag(ax, 7.20, 5.30, "L×4d")
    ax.text(7.20, 3.06, "逐 token 加工", fontsize=9, color=MUTED,
            ha="center", va="top")

    # 加号 2
    plus_node(ax, 8.40, Y)

    # 输出张量
    tensor_block(ax, 8.85, 3.55, 0.90, 1.20)
    shape_tag(ax, 9.30, 5.10, "L×d")
    ax.text(9.30, 3.38, r"$z^{l}$", fontsize=11, color=BLUE,
            ha="center", va="top")
    ax.text(9.30, 3.16, "输出 token", fontsize=9, color=MUTED,
            ha="center", va="top")

    # 主流程箭头
    arrow(ax, 1.25, 1.75, Y)      # 输入 → LN1
    arrow(ax, 2.55, 2.85, Y)      # LN1 → MSA
    arrow(ax, 4.25, 4.56, Y)      # MSA → ⊕1
    arrow(ax, 4.94, 5.40, Y)      # ⊕1 → LN2
    arrow(ax, 6.20, 6.50, Y)      # LN2 → MLP
    arrow(ax, 7.90, 8.21, Y)      # MLP → ⊕2
    arrow(ax, 8.59, 8.85, Y)      # ⊕2 → 输出

    # 残差旁路（第一条绕得低一点，第二条高一点，避免视觉混淆）
    bypass(ax, 1.50, 5.88, 4.75)
    bypass(ax, 5.10, 6.50, 8.40)
    ax.text(3.12, 6.04, "恒等映射（残差）", fontsize=9.5, color=RED,
            ha="center", va="center")
    ax.text(6.75, 6.66, "恒等映射（残差）", fontsize=9.5, color=RED,
            ha="center", va="center")

    # ======================= 右侧：与论文式 2 的对应 =======================
    ax.add_patch(FancyBboxPatch((10.00, 3.05), 3.75, 3.50,
                                boxstyle="round,pad=0.10,rounding_size=0.14",
                                fc="#f7f9fc", ec="#b4c6e7", lw=1.2, zorder=1))
    ax.text(11.875, 6.22, "与论文式 2 的对应", fontsize=12.5, fontweight="bold",
            color=BLUE, ha="center", va="center")
    ax.text(10.25, 5.60,
            r"$\hat{z}^{\,l} = z^{\,l-1} + \mathrm{MSA}(\mathrm{LN}(z^{\,l-1}))$",
            fontsize=10.5, color=INK, ha="left", va="center")
    ax.text(10.25, 5.05,
            r"$z^{\,l} = \hat{z}^{\,l} + \mathrm{MLP}(\mathrm{LN}(\hat{z}^{\,l}))$",
            fontsize=10.5, color=INK, ha="left", va="center")
    ax.plot([10.25, 13.50], [4.68, 4.68], color="#d6dce8", lw=1.0)
    ax.text(10.25, 4.30,
            r"论文式 2 写成 $\mathrm{MSA}(z)+z$、$\mathrm{MLP}(\hat{z})+\hat{z}$，",
            fontsize=9.5, color=MUTED, ha="left", va="center")
    ax.text(10.25, 3.92, "把 LN 省略了；实际代码（open_clip", fontsize=9.5,
            color=MUTED, ha="left", va="center")
    ax.text(10.25, 3.54, "transformer.py）里 LN 在子层输入前。", fontsize=9.5,
            color=MUTED, ha="left", va="center")

    # ======================= 底部：直觉 =======================
    ax.text(0.40, 2.62, "直觉：", fontsize=14.5, fontweight="bold", color=RED,
            ha="left", va="center")
    lines = [
        "① 残差 = 把输入原样加回输出：子层只学「增量」，梯度可沿旁路直通，堆几十层也不会退化。",
        "② LN 放在子层之前（Pre-LN）：原论文是 Post-LN，Pre-LN 训练更稳，CLIP 不做 warmup 也能收敛。",
        "③ 一个 block = MSA（token 间混合）+ MLP（逐 token 加工）；ViT-B/16 图像编码器共 12 个串联。",
    ]
    for i, t in enumerate(lines):
        ax.text(0.40, 2.14 - i * 0.50, t, fontsize=11.0, color=INK,
                ha="left", va="center")


if __name__ == "__main__":
    render(draw, OUT_PNG)
