# -*- coding: utf-8 -*-
"""W7–W10 结果图：k 曲线 + 两方向头集合重叠。

在 PyCharm 里：右键本文件 → Run '26_plot_shortcut_results'。

【输入】只读 CSV，不训练、不推理：
    code/results/csv/shortcut_sets_val.csv
    code/results/csv/head_scores_bg_water.csv / _land.csv
【输出】
    code/results/figures/w7/k_curve.png
    code/results/figures/w7/head_overlap.png
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "code" / "results" / "figures" / "w7"
CSV_DIR = ROOT / "code" / "results" / "csv"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
INK = "#1f2937"
MUTED = "#6b7280"
C_WATER = "#e07b39"
C_LAND = "#7b5ea7"
C_UNION = "#c0392b"
C_LTC = "#2f5597"
C_RAND = "#9ca3af"


def read_rows():
    with open(CSV_DIR / "shortcut_sets_val.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 只取背景方向（bg）的 run，避免混入 negroups/bgo
    return [r for r in rows if "_bg_score_" in r["run_id"]]


def plot_k_curve(rows):
    ks = sorted({int(r["k_requested"]) for r in rows})
    methods = ["water", "land", "union_alternate", "ltc"]
    colors = {"water": C_WATER, "land": C_LAND, "union_alternate": C_UNION,
              "ltc": C_LTC}
    labels = {"water": "水面捷径 top-k", "land": "陆地捷径 top-k",
              "union_alternate": "并集（交替）", "ltc": "LTC 原方案"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for ax, metric, title in [(axes[0], "overall", "总体准确率"),
                              (axes[1], "wga", "最差组准确率 WGA")]:
        # 随机对照均值±sd
        for k in ks:
            vals = [float(r[metric]) for r in rows
                    if r["k_requested"] == str(k) and r["method"].startswith("random")]
            if vals:
                ax.errorbar(k, np.mean(vals), yerr=np.std(vals), fmt="o",
                            color=C_RAND, ecolor=C_RAND, capsize=3, ms=4,
                            label="随机 top-k（3 seeds）" if k == ks[0] else None)
        for m in methods:
            xs, ys = [], []
            for k in ks:
                hit = [r for r in rows
                       if r["k_requested"] == str(k) and r["method"] == m]
                if hit:
                    xs.append(k); ys.append(float(hit[0][metric]))
            if xs:
                ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=colors[m],
                        label=labels[m])
        ax.axhline(0.7932 if metric == "overall" else 0.2105,
                   color=MUTED, ls="--", lw=1, label="baseline")
        ax.set_xlabel("抑制头数 k", fontsize=9)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
        ax.set_ylim(0.70 if metric == "overall" else 0.10,
                    0.83 if metric == "overall" else 0.30)
    axes[0].set_ylabel("准确率", fontsize=9)
    axes[0].legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    fig.suptitle("两条捷径选头：k 曲线（Waterbirds val）", fontsize=13, color=INK)
    fig.text(0.01, 0.01,
             "来源：shortcut_sets_val.csv（背景方向选头，train 选头）。k=2 时并集与 LTC 为同一集合；"
             "LTC 只有 3 头，k>3 不画。",
             fontsize=7, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "k_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_head_overlap():
    def top(path, k=5):
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        rows.sort(key=lambda r: int(r["rank"]))
        return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]

    w = top(CSV_DIR / "head_scores_bg_water.csv")
    l = top(CSV_DIR / "head_scores_bg_land.csv")
    inter = set(w) & set(l)
    union = set(w) | set(l)

    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    for l_, h_ in w:
        ax.scatter(h_, l_, s=260, marker="o", facecolors="none",
                   edgecolors=C_WATER, linewidths=2.2, zorder=3)
    for l_, h_ in l:
        ax.scatter(h_, l_, s=150, marker="s", facecolors="none",
                   edgecolors=C_LAND, linewidths=2.2, zorder=3)
    for l_, h_ in inter:
        ax.scatter(h_, l_, s=420, marker="*", color="#111111", zorder=4)
    for l_, h_ in w:
        ax.text(h_, l_ - 0.30, f"W", ha="center", va="bottom",
                fontsize=6.5, color=C_WATER)
    for l_, h_ in l:
        ax.text(h_, l_ + 0.30, f"L", ha="center", va="top",
                fontsize=6.5, color=C_LAND)
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(11.6, -0.6)
    ax.set_xticks(range(12))
    ax.set_yticks(range(12))
    ax.set_xticklabels([f"H{i}" for i in range(12)], fontsize=8)
    ax.set_yticklabels([f"L{i}" for i in range(12)], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9)
    ax.set_ylabel("Transformer 层", fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_title("两条捷径 top-5 头：几乎不重合", fontsize=12, color=INK)
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec=C_WATER,
                   ms=10, label="水面捷径 top-5"),
        plt.Line2D([], [], marker="s", ls="", mfc="none", mec=C_LAND,
                   ms=8, label="陆地捷径 top-5"),
        plt.Line2D([], [], marker="*", ls="", mfc="#111111", mec="#111111",
                   ms=12, label=f"共有（{len(inter)} 个）"),
    ], fontsize=8, loc="lower right", framealpha=0.9)
    fig.text(0.01, 0.01,
             f"来源：head_scores_bg_*.csv（train 选头，背景方向）。交集 {len(inter)} / 并集 {len(union)}。",
             fontsize=7, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "head_overlap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_topk_bars():
    """两方向 top-10 头的分数条形图（W8-3 要求的 Top-k 条形图）。"""
    def top(path, k=10):
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        rows.sort(key=lambda r: int(r["rank"]))
        return rows[:k]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    specs = [
        (axes[0], CSV_DIR / "head_scores_bg_water.csv", "水面捷径 top-10", C_WATER),
        (axes[1], CSV_DIR / "head_scores_bg_land.csv", "陆地捷径 top-10", C_LAND),
    ]
    for ax, path, title, color in specs:
        rows = top(path)
        vals = [float(r["score"]) for r in rows]
        labels = [f"L{r['layer']}H{r['head']}" for r in rows]
        xs = np.arange(len(rows))
        bars = ax.bar(xs, vals, color=color, alpha=0.85, width=0.72)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("背景方向分数", fontsize=9)
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(axis="y", alpha=0.25)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                    ha="center", va="bottom", fontsize=6.5, color=MUTED)
    fig.suptitle("两条捷径：Top-10 头与背景方向分数（train 选头）", fontsize=13)
    fig.text(0.01, 0.01,
             "来源：head_scores_bg_*.csv（TextSpan 背景方向评分）。LTC(MA) 的 L11H3/L11H9 也在水面/陆地 top-3。",
             fontsize=7, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "topk_bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_rows()
    if not rows:
        raise SystemExit("shortcut_sets_val.csv 里没有 bg 运行的行")
    plot_k_curve(rows)
    plot_head_overlap()
    plot_topk_bars()
    print("OK ->", OUT / "k_curve.png", "|", OUT / "head_overlap.png", "|",
          OUT / "topk_bars.png")


if __name__ == "__main__":
    main()
