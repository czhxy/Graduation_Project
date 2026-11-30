# -*- coding: utf-8 -*-
"""
43_plot_w04_laion.py —— 生成 W04 LAION 版的 4 张图

输入（均已存在）：
  code/results/csv/w04_laion_baseline_summary.csv
  code/results/csv/bg_probe.csv            （run_id 含 _laion）
  code/results/csv/swap_score_laion.csv    （LAION 行；OpenAI 行仍在 swap_score.csv）
  code/results/csv/laion_ltc_repro.csv     （val/test accept2 行）

输出：
  code/results/figures/w04_laion/fig1_baseline_groups.png
  .../fig2_bg_probe.png
  .../fig3_swap.png
  .../fig4_ltc_ki.png

用法：
  F:\\anaconda\\envs\\clipbg\\python.exe code/scripts/43_plot_w04_laion.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
OUT = ROOT / "code" / "results" / "figures" / "w04_laion"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300

GROUP_NAMES = ["waterbird_on_water", "waterbird_on_land", "landbird_on_land", "landbird_on_water"]
GROUP_LABEL = ["水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"]
COLORS = ["#2a78d6", "#eb6834"]


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fig1_baseline():
    rows = {r["split"]: r for r in read_csv("w04_laion_baseline_summary.csv")}
    x = np.arange(5)
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, split in enumerate(("val", "test")):
        r = rows[split]
        vals = [float(r[g]) * 100 for g in GROUP_NAMES] + [float(r["wga"]) * 100]
        ax.bar(x + (i - 0.5) * w, vals, w, label=f"{split} (n={r['n']})", color=COLORS[i])
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_LABEL + ["WGA"], fontsize=9)
    ax.set_ylabel("准确率 (%)")
    ax.set_ylim(0, 110)
    ax.set_title("LAION ViT-B/16 零样本基线：四组与 WGA")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = OUT / "fig1_baseline_groups.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def fig2_bg_probe():
    rows = [r for r in read_csv("bg_probe.csv") if "laion" in r.get("run_id", "")]
    by = {r["set"]: r for r in rows if r["set"] in ("original", "foreground_removed")}
    labels = ["B1 原图", "B2 去前景"]
    keys = ["original", "foreground_removed"]
    metrics = [("bg_acc", "总体"), ("acc_water_bg", "水面背景"), ("acc_land_bg", "陆地背景")]
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, k in enumerate(keys):
        vals = [float(by[k][m]) * 100 for m, _ in metrics]
        ax.bar(x + (i - 0.5) * w, vals, w, label=labels[i], color=COLORS[i])
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in metrics])
    ax.set_ylabel("背景识别准确率 (%)")
    ax.set_ylim(0, 110)
    ax.set_title("LAION 背景识别探针 B1/B2（val）")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = OUT / "fig2_bg_probe.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def fig3_swap():
    rows = read_csv("swap_score_laion.csv")
    splits = ["val", "test"]
    dirs = [("to_water", "陆鸟→水面"), ("to_land", "水鸟→陆地")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, splits):
        x = np.arange(len(dirs))
        w = 0.36
        for i, (col, name) in enumerate([("orig_acc", "原图"), ("swap_acc", "换景后")]):
            vals = []
            for d, _ in dirs:
                r = next(r for r in rows if r["split"] == split and r["direction"] == d)
                vals.append(float(r[col]) * 100)
            ax.bar(x + (i - 0.5) * w, vals, w, label=name, color=COLORS[i])
            for xi, v in zip(x + (i - 0.5) * w, vals):
                ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        for xi, (d, _) in enumerate(dirs):
            r = next(r for r in rows if r["split"] == split and r["direction"] == d)
            ax.text(xi, 5, f"翻转 {float(r['flip_rate'])*100:.1f}%", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in dirs])
        ax.set_title(f"{split}（每方向 40 张）")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("准确率 (%)")
    axes[1].legend()
    fig.suptitle("LAION 同前景换景：原图 vs 换景后")
    fig.tight_layout()
    p = OUT / "fig3_swap.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


def fig4_ltc():
    rows = read_csv("laion_ltc_repro.csv")
    runs = {
        "val": "20261130_laion_ltc_select-val_eval-val_accept2_seed42",
        "test": "20261130_laion_ltc_select-val_eval-test_accept2_seed42_test_round2_ki_best",
    }
    methods = ["Baseline", "MA-dynamic", "LTC-dynbias+paperZ", "Random-MA-mean3seeds"]
    labels = ["Baseline", "MA", "MA+KI", "Random"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, runs):
        sub = {r["method"]: r for r in rows if r["run_id"] == runs[split]}
        x = np.arange(len(methods))
        w = 0.36
        for i, (col, name) in enumerate([("worst_group_acc", "WGA"), ("avg_acc", "Avg")]):
            vals = [float(sub[m][col]) * 100 for m in methods]
            ax.bar(x + (i - 0.5) * w, vals, w, label=name, color=COLORS[i])
            for xi, v in zip(x + (i - 0.5) * w, vals):
                ax.text(xi, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_title(f"{split}")
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("准确率 (%)")
    axes[1].legend()
    fig.suptitle("LAION LTC 复现：Baseline / MA / MA+KI / Random")
    fig.tight_layout()
    p = OUT / "fig4_ltc_ki.png"
    fig.savefig(p); plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    fig1_baseline()
    fig2_bg_probe()
    fig3_swap()
    fig4_ltc()
    print("ALL OK ->", OUT)
