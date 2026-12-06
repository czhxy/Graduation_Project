# -*- coding: utf-8 -*-
"""plot_w05_report_figs.py —— W05 进度报告用图（数据全部读 LAION CSV）

生成：
    paper/03_图表/fig_w05_main_maki.png   方案B（MA+KI）主结果：val/test 的总体准确率与 WGA
    paper/03_图表/fig_w05_swap_bg.png     W12 复评：换景翻转率 + 背景识别 B1/B2 准确率

用法：
    F:\\python\\python.exe tools/plot_w05_report_figs.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "code" / "results" / "csv"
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
ORANGE = "#eb6834"
GRAY = "#8a8a8a"
GREEN = "#2e8b57"
PURPLE = "#7b5aa6"
RED = "#b03024"


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return float(x) * 100


def fig_main_maki():
    """方案B：val/test 两面板，各画 overall 与 WGA。"""
    rows = {"val": {}, "test": {}}
    for split, fn in (("val", "shortcut_sets_val_laion_maki.csv"),
                      ("test", "shortcut_sets_test_laion_maki.csv")):
        for r in read_csv(fn):
            rows[split][r["method"]] = r

    methods = [("baseline", "Baseline"), ("MA+KI-water", "水面"),
               ("MA+KI-land", "陆地"), ("MA+KI-union", "并集"),
               ("MA+KI-ltc", "LTC"), ("MA+KI-random_seed0", "随机")]
    # 随机臂取三个种子的均值
    rnd = {split: {k: [float(rows[split][f"MA+KI-random_seed{s}"][k]) for s in range(3)]
                   for k in ("overall", "wga")} for split in ("val", "test")}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, split, title in ((axes[0], "val", "val（1,199 张）"),
                             (axes[1], "test", "test（5,794 张）")):
        overall, wga, labels = [], [], []
        for key, label in methods:
            labels.append(label)
            if key.startswith("MA+KI-random"):
                overall.append(np.mean(rnd[split]["overall"]) * 100)
                wga.append(np.mean(rnd[split]["wga"]) * 100)
            else:
                overall.append(pct(rows[split][key]["overall"]))
                wga.append(pct(rows[split][key]["wga"]))
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, overall, w, color=BLUE, label="总体准确率")
        b2 = ax.bar(x + w / 2, wga, w, color=ORANGE, label="WGA")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if ax is axes[0]:
            ax.set_ylabel("准确率 / %", fontsize=10)
    axes[1].legend(fontsize=9, loc="lower right")
    fig.suptitle("方案B（全组统一 MA+KI，k=3）：总体准确率与最差组准确率", fontsize=13)
    fig.text(0.01, 0.01,
             "来源：shortcut_sets_{val,test}_laion_maki.csv；随机臂为 seeds 0/1/2 均值。",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = OUT / "fig_w05_main_maki.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("OK ->", out)


def fig_swap_bg():
    """W12 复评：换景翻转率 + 背景识别 B1/B2。"""
    swap = read_csv("swap_score_intervene_laion.csv")
    bg = read_csv("bg_probe_intervene_laion.csv")

    arms = [("baseline", "Baseline", GRAY), ("union", "并集", BLUE), ("ltc", "LTC", ORANGE)]
    xlabels = ["val\n陆鸟→水面", "val\n水鸟→陆地", "test\n陆鸟→水面", "test\n水鸟→陆地"]
    flip = {a: [] for a, _, _ in arms}
    for split, direction in (("val", "to_water"), ("val", "to_land"),
                             ("test", "to_water"), ("test", "to_land")):
        for a, _, _ in arms:
            r = next(r for r in swap if r["split"] == split
                     and r["method"] == a and r["direction"] == direction)
            flip[a].append(pct(r["flip_rate"]))

    bg_labels = ["val B1\n原图", "val B2\n去前景", "test B1\n原图", "test B2\n去前景"]
    bg_acc = {a: [] for a, _, _ in arms}
    for split in ("val", "test"):
        for set_name in ("B1 原图", "B2 去前景"):
            for a, _, _ in arms:
                r = next(r for r in bg if r["split"] == split
                         and r["method"] == a and r["set_name"] == set_name)
                bg_acc[a].append(pct(r["bg_acc"]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, data, labels, ylabel, title in (
            (axes[0], flip, xlabels, "翻转率 / %", "同前景换景：预测翻转率"),
            (axes[1], bg_acc, bg_labels, "背景识别准确率 / %", "背景识别：B1 原图 / B2 去前景")):
        n = len(arms)
        w = 0.8 / n
        x = np.arange(len(labels))
        for i, (a, label, color) in enumerate(arms):
            vals = data[a]
            bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, color=color, label=label)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5,
                        f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8.5, ncol=3, loc="upper right")
    axes[0].set_ylim(0, 65)
    axes[1].set_ylim(50, 84)
    fig.suptitle("抑制后的换景与背景识别复评（LAION，k=3，val/test 各 40 张换景）", fontsize=12.5)
    fig.text(0.01, 0.01,
             "来源：swap_score_intervene_laion.csv、bg_probe_intervene_laion.csv；"
             "换景只作评测，不参与选头/选 k。",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out = OUT / "fig_w05_swap_bg.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("OK ->", out)


if __name__ == "__main__":
    fig_main_maki()
    fig_swap_bg()
