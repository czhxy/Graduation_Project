# -*- coding: utf-8 -*-
"""开题示意图：Waterbirds 四组与两条背景捷径（纯绘图，不加载模型）。

在 PyCharm 里：右键本文件 → Run '31_plot_shortcut_diagram'。

【历史参照】OpenAI 权重，不能作为 LAION 主表的示意图。
【数据来源】val：四组样本数 133/133/467/466（group_stats.csv）、
    准确率 55.6/21.1/98.3/83.7%（baseline_val.csv）、
    两组负组误判率 78.9%（水鸟·陆地）/16.3%（陆鸟·水面）（error_by_group.csv）。

【输出】paper/00_开题/图_两条捷径示意图.png（300 dpi）
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "00_开题" / "图_两条捷径示意图.png"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

INK = "#1f2937"
MUTED = "#6b7280"
BLUE = "#2f5597"
FILL_MAJOR = "#eaf1fb"      # 多数组
FILL_LAND = "#f3edf9"       # 陆地捷径负组（紫）
FILL_WATER = "#fdeee3"      # 水面捷径负组（橙）


def main():
    fig, ax = plt.subplots(figsize=(10, 7.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # 列标题
    ax.text(2.9, 7.75, "水面背景", ha="center", va="center", fontsize=13,
            color=BLUE, fontweight="bold")
    ax.text(7.1, 7.75, "陆地背景", ha="center", va="center", fontsize=13,
            color=BLUE, fontweight="bold")
    # 行标签
    ax.text(0.35, 5.6, "水鸟", ha="center", va="center", fontsize=13,
            color=BLUE, fontweight="bold", rotation=90)
    ax.text(0.35, 2.4, "陆鸟", ha="center", va="center", fontsize=13,
            color=BLUE, fontweight="bold", rotation=90)

    cells = [
        # x, y, w, h, fill, edge, title, n, acc
        (1.0, 4.3, 3.8, 2.9, FILL_MAJOR, BLUE, "水鸟 · 水面\n多数组", 133, "55.6%"),
        (5.2, 4.3, 3.8, 2.9, FILL_LAND, "#7030a0", "水鸟 · 陆地\n陆地捷径负组", 133, "21.1%"),
        (1.0, 1.0, 3.8, 2.9, FILL_WATER, "#c55a11", "陆鸟 · 水面\n水面捷径负组", 466, "83.7%"),
        (5.2, 1.0, 3.8, 2.9, FILL_MAJOR, BLUE, "陆鸟 · 陆地\n多数组", 467, "98.3%"),
    ]

    for x, y, w, h, fill, edge, title, n, acc in cells:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                             linewidth=2.0, edgecolor=edge, facecolor=fill)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=12, color=INK, fontweight="bold", linespacing=1.5)
        ax.text(x + w / 2, y + h * 0.34, f"{n} 张", ha="center", va="center",
                fontsize=11, color=MUTED)
        ax.text(x + w / 2, y + h * 0.15, f"准确率 {acc}", ha="center", va="center",
                fontsize=12, color=INK)

    # 箭头：陆地捷径（水鸟·陆地 → 判成陆鸟）
    ax.annotate("", xy=(7.1, 3.55), xytext=(7.1, 4.25),
                arrowprops=dict(arrowstyle="-|>", color="#7030a0", lw=2.2,
                                mutation_scale=18))
    ax.text(7.35, 3.9, "陆地捷径\n78.9% 误判为陆鸟", ha="left", va="center",
            fontsize=9.5, color="#7030a0", linespacing=1.4)

    # 箭头：水面捷径（陆鸟·水面 → 判成水鸟）
    ax.annotate("", xy=(2.9, 4.25), xytext=(2.9, 3.55),
                arrowprops=dict(arrowstyle="-|>", color="#c55a11", lw=2.2,
                                mutation_scale=18))
    ax.text(3.15, 3.9, "水面捷径\n16.3% 误判为水鸟", ha="left", va="center",
            fontsize=9.5, color="#c55a11", linespacing=1.4)

    fig.suptitle("Waterbirds 四组与两条背景捷径（val，1199 张）", fontsize=15,
                 color=INK, y=0.985)
    fig.text(0.01, 0.01,
             "数据来源：四组样本数与准确率见 group_stats.csv / baseline_val.csv；"
             "两组负组误判率见 error_by_group.csv。\n"
             "两条捷径不对称：陆地捷径（水鸟→陆地背景）远强于水面捷径（陆鸟→水面背景）。",
             fontsize=8, color=MUTED, va="bottom", linespacing=1.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
