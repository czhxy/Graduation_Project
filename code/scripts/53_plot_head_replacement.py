# -*- coding: utf-8 -*-
"""53_plot_head_replacement.py —— 注意力头替换（mean ablation）演示图

只读已有数据，不重跑模型：
  - 单头输出 o：code/results/csv/head_L11H6_tokens_x_channels.csv（197×64）
  - train 均值 m：code/results/cache/head_means_train_seed42_laion.npz（12,12,197,64）

输出：
  paper/03_图表/fig_head_replacement_L11H6.png

用法（PyCharm 右键运行；解释器 F:\\anaconda\\envs\\clipbg\\python.exe）：
  F:\\anaconda\\envs\\clipbg\\python.exe code/scripts/53_plot_head_replacement.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv" / "head_L11H6_tokens_x_channels.csv"
NPZ = ROOT / "code" / "results" / "cache" / "head_means_train_seed42_laion.npz"
OUT = ROOT / "paper" / "03_图表" / "fig_head_replacement_L11H6.png"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def load_data():
    rows = list(csv.reader(open(CSV, encoding="utf-8-sig")))
    o = np.array([[float(x) for x in r[1:]] for r in rows[1:]])          # (197,64)
    means = np.load(NPZ)["means"]                                        # (12,12,197,64)
    m = means[11, 6]                                                     # L11H6
    return o, m


def box(ax, xy, w, h, text, fc="#eef3fb", ec="#4a6fa5"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=9, color="#1b1b1b")


def arrow(ax, p0, p1, text=""):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                                 lw=1.2, color="#4a6fa5"))
    if text:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.012, text,
                ha="center", va="bottom", fontsize=7.5, color="#4a4a4a")


def main():
    o, m = load_data()
    d = o - m
    print(f"o  {o.shape} mean={o.mean():+.6f} std={o.std():.6f} "
          f"min={o.min():+.6f} max={o.max():+.6f}")
    print(f"m  {m.shape} mean={m.mean():+.6f} std={m.std():.6f} "
          f"min={m.min():+.6f} max={m.max():+.6f}")
    print(f"o-m mean={d.mean():+.6f} std={d.std():+.6f} max|.|={np.abs(d).max():.6f}")

    fig = plt.figure(figsize=(14.6, 8.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 2.0], hspace=0.34, wspace=0.30)

    # ---------------- 上排：抽象示意 ----------------
    ax0 = fig.add_subplot(gs[0, :])
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    box(ax0, (0.02, 0.28), 0.19, 0.46,
        "ViT block l=11\n12 个头 × 64 维\n输入 197 个 token")
    box(ax0, (0.25, 0.28), 0.19, 0.46,
        "选中头 L11H6\n输出 o = A·V\n形状 197×64")
    box(ax0, (0.49, 0.28), 0.19, 0.46,
        "train 均值 m\n逐 token 的 64 维均值\n形状 197×64")
    box(ax0, (0.73, 0.28), 0.24, 0.46,
        "替换：o' = m（仅该头）\n→ out_proj → 残差\n其余 143 个头逐位不变",
        fc="#e8f5e9", ec="#3f8f4f")
    arrow(ax0, (0.21, 0.51), (0.25, 0.51))
    arrow(ax0, (0.44, 0.51), (0.49, 0.51), "查表")
    arrow(ax0, (0.68, 0.51), (0.73, 0.51), "替换")
    ax0.set_title("注意力头替换（mean ablation）的抽象示意", fontsize=11, pad=6)

    # ---------------- 下排：热力图 + CLS 行 ----------------
    vmax = float(np.percentile(np.abs(np.concatenate([o.ravel(), m.ravel()])), 99)) or 1e-6
    for col, (mat, name) in enumerate([(o, "原头输出 o（197×64）"),
                                       (m, "train 均值 m（197×64）"),
                                       (d, "被替换掉的部分 o − m")]):
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                       vmin=-vmax if name != "被替换掉的部分 o − m" else -np.abs(d).max(),
                       vmax=vmax if name != "被替换掉的部分 o − m" else np.abs(d).max())
        ax.axhline(0.5, color="black", lw=0.8, ls="--")
        ax.set_xlabel("64 个头维度（channel）", fontsize=8.5)
        if col == 0:
            ax.set_ylabel("197 个 token（0=CLS，1–196=patch）", fontsize=8.5)
        ax.set_title(name, fontsize=9.5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7)
        ax.text(0.02, 0.985, "CLS", transform=ax.transAxes, fontsize=7,
                va="top", bbox=dict(fc="white", ec="none", alpha=0.75))

    # CLS 行 64 维：替换前 vs 替换后
    ax = fig.add_subplot(gs[1, 3])
    x = np.arange(64)
    ax.plot(x, o[0], color="#c0392b", lw=1.2, label="替换前 o[CLS]")
    ax.plot(x, m[0], color="#2f5597", lw=1.6, label="替换后 = m[CLS]")
    ax.set_xlabel("64 个头维度（channel）", fontsize=8.5)
    ax.set_ylabel("数值", fontsize=8.5)
    ax.set_title("CLS token 的 64 维输出：替换前 vs 替换后", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("单个注意力头的 mean ablation：以 LAION ViT-B/16 · L11H6 为例",
                 fontsize=13.5)
    fig.text(0.01, 0.012,
             "具体数字：o 的 mean=%+.4f、std=%.4f、min=%+.4f、max=%+.4f；"
             "m 的 mean=%+.4f、std=%.4f；逐元素差值 max|o−m|=%.4f。\n"
             "说明：本图演示前向中间激活口径（train 均值，197×64）。"
             "论文主表采用 LTC 官方 PRS 实现（512 维贡献 c_{l,h}，均值取评测 split，官方 ablate），"
             "两者因 LayerNorm/非线性不等价，只作同口径补充，不混表。"
             % (o.mean(), o.std(), o.min(), o.max(), m.mean(), m.std(), np.abs(d).max()),
             fontsize=7.6, color="#555555", va="bottom")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("PNG ->", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
