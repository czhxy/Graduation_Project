# -*- coding: utf-8 -*-
"""59_plot_mlp_diagram.py —— Transformer block 里 MLP(FFN) 子层示意图

在 PyCharm 里：右键本文件 → Run '59_plot_mlp_diagram'（纯绘图，不加载模型）。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe

【画什么】
    参照「多头注意力机制」示意图的视觉语言（横向矩阵流程 + 绿色形状标签 +
    红色操作标注 + 底部直觉说明），画一层 MLP / FFN：
        X (L×d) --×W1--> A (L×4d) --GELU--> H (L×4d) --×W2--> Y (L×d)
    并强调它与 MSA 的本质区别：逐 token 独立、不做 token 间交互。

【与项目的关系】
    CLIP ViT-B/16 每个 Transformer block = MSA 子层 + MLP 子层交替；
    本图是 MLP 子层，L=197，d=768，隐藏维 4d=3072。

【输出】
    paper/03_图表/fig_mlp_diagram.png  (300 dpi)
    paper/03_图表/fig_mlp_diagram.pdf  (矢量，论文用)
"""
import sys
from pathlib import Path

from matplotlib.patches import Rectangle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.diagrams import INK, MUTED, RED, BLUE, shape_tag, arrow, render

OUT_PNG = ROOT / "paper" / "03_图表" / "fig_mlp_diagram.png"
FILL_TOKEN, EDGE_TOKEN = "#eaf1fb", "#2f5597"   # token 级张量：蓝
FILL_HID, EDGE_HID = "#eaf4e3", "#548235"       # 4d 隐藏表示：绿
FILL_W, EDGE_W = "#fdeee3", "#c55a11"           # 权重：橙


def grid_block(ax, x, y, w, h, rows, cols, fill, edge, lw=1.3, z=2):
    """画一个「矩阵小方格」方块，模仿原图矩阵的网格质感。"""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                           lw=lw, zorder=z))
    for i in range(1, cols):
        ax.plot([x + w * i / cols] * 2, [y, y + h], color=edge, lw=0.55,
                alpha=0.75, zorder=z + 1)
    for j in range(1, rows):
        ax.plot([x, x + w], [y + h * j / rows] * 2, color=edge, lw=0.55,
                alpha=0.75, zorder=z + 1)


def draw(ax):
    ax.set_ylim(0, 8)
    # ======================= 标题与定义区 =======================
    ax.text(0.40, 7.56, "MLP（前馈网络 FFN）", fontsize=23, fontweight="bold",
            color="#222222", ha="left", va="center")
    ax.text(0.40, 7.10, "MLP 子层定义：", fontsize=14.5, fontweight="bold",
            color=RED, ha="left", va="center")
    ax.text(0.40, 6.68, r"$\mathrm{FFN}(x) = W_2 \cdot \mathrm{GELU}(W_1 x + b_1) + b_2$",
            fontsize=16, color=INK, ha="left", va="center")
    ax.text(0.40, 6.33,
            r"$W_1 \in \mathbb{R}^{d\times 4d}$，$W_2 \in \mathbb{R}^{4d\times d}$；"
            "隐藏维统一取 4d（ViT-B/16：d=768 → 4d=3072）",
            fontsize=10.5, color=MUTED, ha="left", va="center")

    # ======================= 主流程（横向矩阵） =======================
    Y_ARROW = 4.58

    # 输入 X: L×d
    grid_block(ax, 0.70, 3.85, 1.15, 1.45, rows=5, cols=4,
               fill=FILL_TOKEN, edge=EDGE_TOKEN)
    shape_tag(ax, 1.275, 5.52, "L×d")
    ax.text(1.275, 3.62, "逐 token 特征\n(含位置编码)", fontsize=9.5, color=MUTED,
            ha="center", va="top", linespacing=1.4)

    # 线性层 W1: d×4d
    grid_block(ax, 2.15, 5.00, 0.85, 0.50, rows=2, cols=3,
               fill=FILL_W, edge=EDGE_W, lw=1.1)
    shape_tag(ax, 2.575, 5.66, "d×4d", fs=10)
    ax.plot([2.575, 2.575], [5.00, 4.66], ls=":", color=EDGE_W, lw=1.2, zorder=3)
    ax.text(2.575, 4.30, r"$\times\,\mathbf{W_1}$", fontsize=12, color=RED,
            ha="center", va="center")
    ax.text(2.575, 5.34, "升维", fontsize=9.5, color=EDGE_W, ha="center", va="center")

    arrow(ax, 1.85, 3.30, Y_ARROW)

    # 线性投影后的 A: L×4d
    grid_block(ax, 3.30, 3.35, 1.15, 2.45, rows=8, cols=4,
               fill=FILL_HID, edge=EDGE_HID)
    shape_tag(ax, 3.875, 6.02, "L×4d")
    ax.text(3.875, 3.22, "线性投影后", fontsize=9.5, color=MUTED,
            ha="center", va="top")

    # GELU 激活（红色操作标注）
    arrow(ax, 4.45, 5.55, Y_ARROW)
    ax.text(5.00, 4.80, "GELU\n(非线性)", fontsize=11, color=RED, fontweight="bold",
            ha="center", va="bottom", linespacing=1.3)

    # 隐藏表示 H: L×4d
    grid_block(ax, 5.55, 3.35, 1.15, 2.45, rows=8, cols=4,
               fill=FILL_HID, edge=EDGE_HID)
    shape_tag(ax, 6.125, 6.02, "L×4d")
    ax.text(6.125, 3.22, "4d 维隐藏表示", fontsize=9.5, color=MUTED,
            ha="center", va="top")

    # 线性层 W2: 4d×d
    grid_block(ax, 6.98, 5.00, 0.85, 0.50, rows=2, cols=3,
               fill=FILL_W, edge=EDGE_W, lw=1.1)
    shape_tag(ax, 7.405, 5.66, "4d×d", fs=10)
    ax.plot([7.405, 7.405], [5.00, 4.66], ls=":", color=EDGE_W, lw=1.2, zorder=3)
    ax.text(7.405, 4.30, r"$\times\,\mathbf{W_2}$", fontsize=12, color=RED,
            ha="center", va="center")
    ax.text(7.405, 5.34, "降维", fontsize=9.5, color=EDGE_W, ha="center", va="center")

    arrow(ax, 6.70, 8.10, Y_ARROW)

    # 输出 Y: L×d
    grid_block(ax, 8.10, 3.85, 1.15, 1.45, rows=5, cols=4,
               fill=FILL_TOKEN, edge=EDGE_TOKEN)
    shape_tag(ax, 8.675, 5.52, "L×d")
    ax.text(8.675, 3.62, "输出 y\n(进 Add&Norm)", fontsize=9.5, color=MUTED,
            ha="center", va="top", linespacing=1.4)

    # ======================= 右侧 inset：逐 token 独立 =======================
    ax.text(11.55, 5.78, "每个 token 独立", fontsize=13, fontweight="bold",
            color=BLUE, ha="center", va="center")

    xs, ys = 9.95, [5.05, 4.45, 3.85]
    for i, y in enumerate(ys):
        ax.add_patch(Rectangle((xs, y), 0.52, 0.42, facecolor=FILL_TOKEN,
                               edgecolor=EDGE_TOKEN, lw=1.1, zorder=3))
        ax.text(xs + 0.26, y + 0.21, f"$x_{i + 1}$", fontsize=10.5,
                color=EDGE_TOKEN, ha="center", va="center", zorder=4)

    # 共享的 MLP
    ax.add_patch(FancyBboxPatch((11.02, 3.62), 1.35, 1.92,
                                boxstyle="round,pad=0.08,rounding_size=0.10",
                                fc="#fff7e8", ec=EDGE_W, lw=1.3, zorder=2))
    ax.text(11.695, 4.58, "同一个 MLP\n共享 $W_1$、$W_2$", fontsize=10.5, color="#8a3d12",
            ha="center", va="center", linespacing=1.5, zorder=3)

    for y in ys:
        arrow(ax, 10.47, 11.02, y + 0.21, lw=1.3)
        arrow(ax, 12.37, 12.72, y + 0.21, lw=1.3)
        ax.add_patch(Rectangle((12.72, y), 0.52, 0.42, facecolor=FILL_TOKEN,
                               edgecolor=EDGE_TOKEN, lw=1.1, zorder=3))
        ax.text(12.98, y + 0.21, f"$y_{{{list(ys).index(y) + 1}}}$", fontsize=10.5,
                color=EDGE_TOKEN, ha="center", va="center", zorder=4)

    ax.text(11.55, 3.32, "L 个 token 并行跑同一个 MLP，互不通信",
            fontsize=9.5, color=MUTED, ha="center", va="top")

    # ======================= 底部：直觉 + 与 MSA 的分工 =======================
    ax.text(0.40, 2.42, "直觉：", fontsize=14.5, fontweight="bold", color=RED,
            ha="left", va="center")
    lines = [
        "① 升维 d→4d 给每个 token 更大计算空间，GELU 引入非线性；",
        "    再降回 d，才能与残差直接相加。",
        "② 只在单个 token 的 4d 向量内部变换，token 之间不交互",
        "    —— 这是它与 MSA 最本质的区别。",
        "③ 所有 token 共享同一组 $W_1$、$W_2$，等价于同一个 MLP",
        "    并行跑 L 次，参数量与 token 数 L 无关。",
    ]
    for i, t in enumerate(lines):
        ax.text(0.40, 2.00 - i * 0.33, t, fontsize=10.8, color=INK,
                ha="left", va="center")

    # 右下对比框
    ax.add_patch(FancyBboxPatch((8.95, 0.42), 4.75, 2.28,
                                boxstyle="round,pad=0.10,rounding_size=0.14",
                                fc="#f7f9fc", ec="#b4c6e7", lw=1.2, zorder=1))
    ax.text(11.32, 2.38, "MSA 与 MLP 的分工", fontsize=12.5, fontweight="bold",
            color=BLUE, ha="center", va="center")
    ax.text(9.18, 1.95, r"MSA：token $\leftrightarrow$ token，算 L×L 注意力矩阵，决定「谁看谁」",
            fontsize=10.2, color="#24456e", ha="left", va="center")
    ax.text(9.18, 1.48, "MLP：token 内部，无 L×L 矩阵，各自「加工」自己的特征",
            fontsize=10.2, color="#375623", ha="left", va="center")
    ax.text(9.18, 1.01, "二者交替堆叠 = 一个 Transformer block",
            fontsize=10.2, color=MUTED, ha="left", va="center")


if __name__ == "__main__":
    render(draw, OUT_PNG)
