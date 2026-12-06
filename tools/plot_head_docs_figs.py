# -*- coding: utf-8 -*-
"""plot_head_docs_figs.py —— 两份“选头说明/结果”文档用的示意图

生成：
    paper/03_图表/fig_head_selection_flow.png   选头流程（以 L11H6 为例）
    paper/03_图表/fig_head_sets_overlap.png     四个头集合的成员关系 + 两两 Jaccard

用法：
    F:\\anaconda\\envs\\clipbg\\python.exe tools/plot_head_docs_figs.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "03_图表"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

BLUE = "#2a78d6"
GREEN = "#2e8b57"
ORANGE = "#eb6834"
GRAY = "#8a8a8a"


def flow():
    fig, ax = plt.subplots(figsize=(14.2, 3.4))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    boxes = [
        (0.25, "① 输入\n训练集负组图像\n陆鸟·水面 n=184"),
        (3.00, "② PRS 分解\n每头一个 512 维\n贡献 c_{l,h}"),
        (5.75, "③ 背景方向投影\n<c, u_water>\n<c, u_fg>"),
        (8.50, "④ 相减得分\n0.006551 − (−0.001436)\n= +0.007987"),
        (11.25, "⑤ 144 头排序\nL11H6 排第 1\n→ 水面 top-3"),
    ]
    w, h, y = 2.55, 1.85, 0.95
    colors = ["#e8f0fb", "#e8f0fb", "#e8f0fb", "#eaf4ec", "#eaf4ec"]
    for (x, text), fc in zip(boxes, colors):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                             linewidth=1.2, edgecolor="#555555", facecolor=fc)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=9.5, linespacing=1.55)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + w
        x2 = boxes[i + 1][0]
        ax.add_patch(FancyArrowPatch((x1 + 0.03, y + h / 2), (x2 - 0.03, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.4, color="#555555"))
    ax.text(7.1, 3.12, "背景方向分选头流程（L11H6 为例，LAION ViT-B/16，train）",
            ha="center", fontsize=13)
    ax.text(7.1, 0.35,
            "陆地方向用同一流程（u_land，n=56）；并集按“水面 1 → 陆地 1 → 水面 2 → 陆地 2…”轮流取并去重，截到 k=3。",
            ha="center", fontsize=8.8, color="#555555")
    fig.tight_layout()
    out = OUT / "fig_head_selection_flow.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("OK ->", out)


def sets_overlap():
    heads = ["L11H6", "L10H10", "L4H2", "L0H10", "L0H2", "L11H3"]
    sets = {
        "水面 top-3": {"L11H6", "L10H10", "L4H2"},
        "陆地 top-3": {"L0H10", "L11H6", "L0H2"},
        "并集 (k=3)": {"L11H6", "L0H10", "L10H10"},
        "LTC 官方": {"L10H10", "L11H3", "L11H6"},
    }
    names = list(sets)
    mat = np.array([[1 if h in sets[n] else 0 for n in names] for h in heads])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.imshow(mat, cmap="Greens", vmin=0, vmax=1.6, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels(heads, fontsize=9)
    for i in range(len(heads)):
        for j in range(len(names)):
            if mat[i, j]:
                ax.text(j, i, "●", ha="center", va="center",
                        fontsize=14, color="#1b5e20", fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=10, color="#999999")
    ax.set_title("四个头集合的成员关系", fontsize=11)
    ax.set_xlabel("集合", fontsize=9)

    pairs = [
        ("水面–陆地", 0.20), ("水面–LTC", 0.50), ("陆地–LTC", 0.20),
        ("并集–LTC", 0.50), ("并集–水面", 0.50), ("并集–陆地", 0.50),
    ]
    ax2 = axes[1]
    x = np.arange(len(pairs))
    vals = [p[1] for p in pairs]
    bars = ax2.bar(x, vals, color=[BLUE] * 3 + [GREEN] * 3, width=0.62)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02,
                 f"{v:.2f}", ha="center", fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=8.5, rotation=20, ha="right")
    ax2.set_ylim(0, 0.75)
    ax2.set_ylabel("Jaccard = 交集 / 并集", fontsize=9)
    ax2.set_title("两两重合（top-3 集合）", fontsize=11)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_axisbelow(True)

    fig.suptitle("当前选头结果与 LTC 的重合情况（LAION ViT-B/16，train 选头）", fontsize=13)
    fig.text(0.01, 0.01,
             "注：水面/陆地/并集由背景方向分选出；LTC 为官方固定头 [(10,10),(11,3),(11,6)]，不是本项目重选。",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = OUT / "fig_head_sets_overlap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("OK ->", out)


if __name__ == "__main__":
    flow()
    sets_overlap()
