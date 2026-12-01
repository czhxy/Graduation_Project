# -*- coding: utf-8 -*-
"""画 OpenAI 动态选头 LTC-MA 结果（PRS 表征贡献编辑）：Baseline / LTC / Random-k 的 acc 与 WGA。

在 clipbg 环境运行：
    F:\\anaconda\\envs\\clipbg\\python.exe code/scripts/19_plot_ltc.py
输入：code/results/csv/ltc_repro.csv（18_ltc_repro_eval.py 产出）
输出：code/results/figures/ltc/fig_ltc_repro.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv" / "ltc_repro.csv"
OUT = ROOT / "code" / "results" / "figures" / "ltc" / "fig_ltc_repro.png"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False, "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "text.color": "#1a1a1a", "axes.labelcolor": "#333333",
    "xtick.color": "#333333", "ytick.color": "#555555", "axes.edgecolor": "#bbbbbb",
})


def load():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    splits = [s for s in ("val", "test") if any(r["split"] == s for r in rows)]
    out = {}
    for split in splits:
        out[split] = {
            "baseline": next(r for r in rows if r["split"] == split and r["method"] == "baseline"),
            "ltc": next(r for r in rows if r["split"] == split and r["method"] == "ltc_mean"),
            "rand": [r for r in rows if r["split"] == split and r["method"] == "random_k"],
        }
    return out


def main():
    d = load()
    splits = list(d.keys())
    x = np.arange(len(splits))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, metric, title in ((axes[0], "acc", "总体准确率"), (axes[1], "wga", "最差组准确率 WGA")):
        base = [float(d[s]["baseline"][metric]) * 100 for s in splits]
        ltc = [float(d[s]["ltc"][metric]) * 100 for s in splits]
        rand = [np.mean([float(r[metric]) for r in d[s]["rand"]]) * 100 for s in splits]
        rand_sd = [np.std([float(r[metric]) for r in d[s]["rand"]]) * 100 for s in splits]
        b1 = ax.bar(x - w, base, w, color="#c9c9c9", edgecolor="#ffffff", linewidth=2, label="Baseline")
        b2 = ax.bar(x, ltc, w, color="#3d3d3d", edgecolor="#ffffff", linewidth=2, label="LTC-MA（pkl 贡献编辑）")
        b3 = ax.bar(x + w, rand, w, yerr=rand_sd, capsize=3, color="#8a8a8a",
                    edgecolor="#ffffff", linewidth=2, label="Random-k（3 种子）")
        for bars in (b1, b2, b3):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
                        f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(splits, fontsize=10)
        ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20))
        ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
        ax.set_title(title, fontsize=11, loc="left", pad=8)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("准确率", fontsize=9)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("OpenAI 动态选头 LTC-MA（PRS 表征贡献编辑）：val/test", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.015,
             "数据来源：code/results/csv/ltc_repro.csv；随机对照为同 k、3 个种子的均值±标准差。",
             fontsize=7.2, color="#777777")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.20, wspace=0.28)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.18)
    print("saved", OUT)


if __name__ == "__main__":
    main()
