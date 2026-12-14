# -*- coding: utf-8 -*-
"""61_plot_layernorm_diagram.py —— LayerNorm 示意图

在 PyCharm 里：右键本文件 → Run '61_plot_layernorm_diagram'（纯绘图，不加载模型）。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe

【画什么】
    参照 MSA / MLP / block 三张图的视觉语言（横向流程 + 绿色形状标签 +
    红色操作标注 + 底部直觉），画 LayerNorm：
    上排：L×d 矩阵里每个 token（一行）独立归一化 → 输出；
          右侧小矩阵对比 BatchNorm（按列 / 跨样本）。
    下排：放大一个 token 的 d 维向量，用柱状图展示三步——
          减均值 μ → 除标准差 σ → 乘 γ 加 β（可学习仿射）。

【与项目的关系】
    CLIP ViT 的每个 ResidualAttentionBlock 有 ln_1、ln_2 两个 LayerNorm，
    Pre-LN 结构（LN 在子层输入前）。LN 的 γ、β 与 W1/W2 一样是预训练参数。

【输出】
    paper/03_图表/fig_layernorm_diagram.png  (300 dpi)
    paper/03_图表/fig_layernorm_diagram.pdf  (矢量)
"""
import sys
from functools import partial
import numpy as np
from pathlib import Path

from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.diagrams import INK, MUTED, RED, BLUE, GRAY, shape_tag, arrow as draw_arrow, render

arrow = partial(draw_arrow, lw=1.6, scale=16)
OUT_PNG = ROOT / "paper" / "03_图表" / "fig_layernorm_diagram.png"
FILL_TOKEN, EDGE_TOKEN = "#eaf1fb", "#2f5597"
FILL_HL = "#bdd7ee"            # 高亮行/列
FILL_LN, EDGE_LN = "#f3edf9", "#7030a0"
ORANGE, EDGE_ORANGE = "#ed7d31", "#c55a11"


def grid(ax, x, y, w, h, rows, cols, hl=None, hl_axis="row", lw=1.3):
    """画矩阵格子；hl 指定高亮的行号或列号（0 起）。"""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=FILL_TOKEN,
                           edgecolor=EDGE_TOKEN, lw=lw, zorder=3))
    cw, ch = w / cols, h / rows
    if hl is not None:
        if hl_axis == "row":
            # 第 hl 行（从上往下数）
            ax.add_patch(Rectangle((x, y + h - (hl + 1) * ch), w, ch,
                                   facecolor=FILL_HL, edgecolor="none",
                                   zorder=3.2))
        else:
            ax.add_patch(Rectangle((x + hl * cw, y), cw, h,
                                   facecolor=FILL_HL, edgecolor="none",
                                   zorder=3.2))
    for i in range(1, cols):
        ax.plot([x + w * i / cols] * 2, [y, y + h], color=EDGE_TOKEN,
                lw=0.55, alpha=0.8, zorder=4)
    for j in range(1, rows):
        ax.plot([x, x + w], [y + h * j / rows] * 2, color=EDGE_TOKEN,
                lw=0.55, alpha=0.8, zorder=4)


def bar_group(ax, x0, base, vals, scale, color, label, line=None,
              line_label=None):
    """一组 8 根柱子，表示一个 d 维向量的数值分布。"""
    w, gap = 0.14, 0.21
    for i, v in enumerate(vals):
        x = x0 + i * gap
        h = v * scale
        y = base if h >= 0 else base + h
        ax.add_patch(Rectangle((x, y), w, abs(h), facecolor=color,
                               edgecolor="none", alpha=0.92, zorder=3))
    total_w = 7 * gap + w
    ax.text(x0 + total_w / 2, base - 0.62, label, fontsize=9.5, color=INK,
            ha="center", va="center")
    if line is not None:
        ax.plot([x0 - 0.04, x0 + total_w + 0.04], [line, line], ls="--",
                lw=1.1, color=RED, zorder=5)
        if line_label:
            ax.text(x0 + total_w + 0.08, line, line_label, fontsize=8.5,
                    color=RED, ha="left", va="center")


def draw(ax):
    ax.set_ylim(0.05, 7.95)
    # ======================= 标题与定义 =======================
    ax.text(0.40, 7.56, "LayerNorm（层归一化）", fontsize=23, fontweight="bold",
            color="#222222", ha="left", va="center")
    ax.text(0.40, 7.10,
            "对每个 token 的 d 维向量单独做标准化，再用可学习的 γ、β 缩放平移",
            fontsize=12.5, color=RED, ha="left", va="center")
    ax.text(0.40, 6.62,
            r"$\mathrm{LN}(x)=\gamma \odot \frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$",
            fontsize=15.5, color=INK, ha="left", va="center")
    ax.text(5.30, 6.62,
            r"$\mu=\frac{1}{d}\sum_j x_j$，$\sigma^2=\frac{1}{d}\sum_j(x_j-\mu)^2$，"
            r"$\gamma,\beta \in \mathbb{R}^{d}$（可学习，初始 γ=1、β=0）",
            fontsize=10, color=MUTED, ha="left", va="center")

    # ======================= 上排：逐行归一化 =======================
    X_Y, X_H = 3.70, 1.55
    grid(ax, 0.55, X_Y, 1.20, X_H, rows=5, cols=4, hl=2, hl_axis="row")
    shape_tag(ax, 1.15, X_Y + X_H + 0.34, "L×d")
    ax.text(1.15, X_Y - 0.22, "每个 token 一行", fontsize=9.5, color=MUTED,
            ha="center", va="top")

    # LN 子层
    ax.add_patch(FancyBboxPatch((2.45, X_Y - 0.05), 2.55, X_H + 0.10,
                                boxstyle="round,pad=0.08,rounding_size=0.14",
                                fc=FILL_LN, ec=EDGE_LN, lw=1.5, zorder=3))
    ax.text(3.725, X_Y + 0.98, "LayerNorm", fontsize=13, fontweight="bold",
            color=EDGE_LN, ha="center", va="center", zorder=4)
    ax.text(3.725, X_Y + 0.48, "逐行：每个 token 独立", fontsize=10,
            color=INK, ha="center", va="center", zorder=4)
    ax.text(3.725, X_Y - 0.30, r"$\mu,\sigma$ 只在 d 维内统计", fontsize=9.5,
            color=MUTED, ha="center", va="top")

    arrow(ax, 1.75, 2.45, X_Y + X_H / 2)
    arrow(ax, 5.00, 5.70, X_Y + X_H / 2)
    ax.text(2.10, X_Y + X_H / 2 + 0.18, "逐行", fontsize=9, color=RED,
            ha="center", va="bottom")

    grid(ax, 5.70, X_Y, 1.20, X_H, rows=5, cols=4, hl=2, hl_axis="row")
    shape_tag(ax, 6.30, X_Y + X_H + 0.34, "L×d")
    ax.text(6.30, X_Y - 0.22, "归一化后", fontsize=9.5, color=MUTED,
            ha="center", va="top")

    # ---- BN 对比卡片 ----
    ax.add_patch(FancyBboxPatch((8.05, 2.95), 5.55, 2.95,
                                boxstyle="round,pad=0.10,rounding_size=0.14",
                                fc="#f7f9fc", ec="#b4c6e7", lw=1.2, zorder=1))
    ax.text(10.825, 5.50, "与 BatchNorm 的区别：LN 按行，BN 按列",
            fontsize=12, fontweight="bold", color=BLUE, ha="center", va="center")

    grid(ax, 8.55, 3.55, 1.30, 1.55, rows=5, cols=4, hl=1, hl_axis="col", lw=1.2)
    ax.text(9.20, 3.32, "BN：同一通道、跨样本", fontsize=9, color=INK,
            ha="center", va="center")

    grid(ax, 11.35, 3.55, 1.30, 1.55, rows=5, cols=4, hl=2, hl_axis="row", lw=1.2)
    ax.text(12.00, 3.32, "LN：同一样本、跨通道", fontsize=9, color=INK,
            ha="center", va="center")

    # ======================= 下排：放大一个 token =======================
    ax.text(0.45, 2.86, "放大看一个 token（第 3 行，d 维向量）的数值变化：",
            fontsize=12, fontweight="bold", color=BLUE, ha="left", va="center")

    orig = np.array([0.4, 1.5, 1.2, 2.1, 0.8, 1.6, 1.1, 0.9])
    mu = orig.mean()
    sig = orig.std()
    centered = orig - mu
    normalized = centered / sig
    gamma, beta = 1.2, 0.1
    affine = gamma * normalized + beta

    BASE, SCALE = 1.55, 0.20
    G1, G2, G3, G4 = 0.60, 3.30, 6.00, 8.70

    bar_group(ax, G1, BASE, orig, SCALE, "#9dc3e6", "原始 $x_i$",
              line=BASE + mu * SCALE, line_label="μ")
    bar_group(ax, G2, BASE, centered, SCALE, "#5b9bd5", "中心化 $x_i-\\mu$")
    bar_group(ax, G3, BASE, normalized, SCALE, "#70ad47", "标准化 $z$")
    bar_group(ax, G4, BASE, affine, SCALE, ORANGE, "仿射输出 $y_i$",
              line=BASE + beta * SCALE, line_label="β")

    # 组间操作（红字 + 箭头，在柱子上方）
    ops = [("① 减均值  $\\mu_i$", 2.30, 3.20), ("② 除标准差  $\\sigma_i$", 5.00, 5.90),
           ("③ $\\times\\gamma+\\beta$", 7.70, 8.60)]
    for txt, x0, x1 in ops:
        ax.add_patch(FancyArrowPatch((x0, 2.32), (x1, 2.32), arrowstyle="-|>",
                                     mutation_scale=15, lw=1.5, color=GRAY, zorder=4))
        ax.text((x0 + x1) / 2, 2.52, txt, fontsize=10.5, color=RED,
                fontweight="bold", ha="center", va="center")

    # 零线
    ax.plot([0.45, 10.45], [BASE, BASE], color="#b0b0b0", lw=0.9, zorder=1)
    ax.text(0.40, BASE, "0", fontsize=9, color="#808080", ha="right", va="center")

    # ======================= 底部直觉 =======================
    ax.text(0.40, 0.42,
            "直觉：LN 只在单个 token 的 d 维内做统计，不跨样本、不跨 token —— "
            "batch size 变化不影响结果；γ、β 每个维度一个，让网络自己决定缩放和平移多少。",
            fontsize=10.5, color=INK, ha="left", va="center")


if __name__ == "__main__":
    render(draw, OUT_PNG)
