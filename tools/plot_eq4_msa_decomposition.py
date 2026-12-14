# -*- coding: utf-8 -*-
"""plot_eq4_msa_decomposition.py —— 式 (4) 的注意力头贡献示意图

生成：
    report/fig_eq4_msa_decomposition.png

在 PyCharm 里：右键本文件 → Run 'plot_eq4_msa_decomposition'。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe（需要 matplotlib；不需要 torch）。

【图里讲什么】
    MSA_l(z_{l-1}) = Σ_h Σ_i z̃^i_{l,h}
    z̃^i_{l,h} = a^{l,h}_i · W^{l,h}_{V,O} · z^{l-1}_i

    1) 对每个 token i：x_i 先过 W_V 压到 64 维；
    2) 乘以 CLS 对 token i 的注意力权重 a_i；
    3) 再过 W_O 升回 768 维，得到 z̃_i；
    4) 对 i 求和 = 第 h 个头的输出；
    5) 对 h 求和 = 整层 MSA 的输出。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "fig_eq4_msa_decomposition.png"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
})


def main():
    fig, ax = plt.subplots(figsize=(14.5, 10.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")


    def box(x, y, w, h, text, fc="#EAF2FB", ec="#2A78D6", fs=11, bold=False):
        """画一个圆角框，文字居中。text 里可以用 $...$ 写 mathtext。"""
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            linewidth=1.5, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal",
            color="#1F2A36", linespacing=1.35,
        )
        return p


    def arrow(x1, y1, x2, y2, color="#2A78D6", lw=1.7, ls="-"):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=15,
            linewidth=lw, color=color, linestyle=ls,
            shrinkA=2, shrinkB=2,
        ))


    # ---------------------------------------------------------------- 标题
    ax.text(50, 96.5, "式 (4)：第 l 层第 h 个注意力头对 CLS 的贡献",
            ha="center", va="center", fontsize=17, fontweight="bold",
            color="#1F3B63")
    ax.text(50, 92.8,
            r"$\tilde{z}^{i}_{l,h}=a^{l,h}_{i}\cdot W^{l,h}_{V,O}\cdot z^{l-1}_{i}$",
            ha="center", va="center", fontsize=15, color="#444444")

    # ---------------------------------------------------------------- 输入 token
    ax.text(5, 86.5, "输入：第 l−1 层残差流经 LN_1 后的 token（每个 768 维）",
            fontsize=11, color="#333333")
    tokens = [
        (6, 14, r"$x_0$" + "\n(CLS)", "#F2F5F9", "#8A8A8A"),
        (18, 26, r"$x_1$", "#F2F5F9", "#8A8A8A"),
        (42, 50, r"$\cdots$", "#F2F5F9", "#8A8A8A"),
        (54, 62, r"$x_{N}$", "#F2F5F9", "#8A8A8A"),
    ]
    for x0, x1, lab, fc, ec in tokens:
        box(x0, 78, x1 - x0, 6, lab, fc=fc, ec=ec, fs=10)
    # 被单独拿出来演示的 token i
    box(30, 78, 8, 6, r"$x_i$", fc="#FFE8D6", ec="#EB6834", fs=12, bold=True)
    arrow(34, 78, 34, 68)

    # ---------------------------------------------------------------- 第 h 个头（虚线框）
    head_box = FancyBboxPatch(
        (6, 30), 88, 38,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        linewidth=1.4, edgecolor="#8A8A8A", facecolor="#FBFBFB",
        linestyle=(0, (4, 3)),
    )
    ax.add_patch(head_box)
    ax.text(9, 65.2, "第 l 层 · 第 h 个注意力头（h = 1, …, H 并行）",
            fontsize=11.5, fontweight="bold", color="#444444")

    # 头内部流程：x_i -> W_V -> v_i -> ×a_i -> W_O -> z̃_i
    y = 55
    box(10, y - 4, 10, 8, r"$x_i$" + "\n768", fc="#FFE8D6", ec="#EB6834", fs=9.5)
    box(26, y - 4, 14, 8, r"$W_V^{l,h}$" + "\n768→64", fc="#EAF2FB", ec="#2A78D6", fs=9.5)
    box(46, y - 4, 10, 8, r"$v_i^{l,h}$" + "\n64", fc="#EAF2FB", ec="#2A78D6", fs=9.5)
    box(62, y - 4, 10, 8, r"$\times\,a_i^{l,h}$" + "\n标量", fc="#FFF4D6", ec="#D6A400", fs=9.5)
    box(78, y - 4, 14, 8, r"$W_O^{l,h}$" + "\n64→768", fc="#EAF2FB", ec="#2A78D6", fs=9.5)
    box(78, y - 16, 14, 8, r"$\tilde{z}^{i}_{l,h}$" + "\n768", fc="#E8F4EC", ec="#2E8B57", fs=10)

    arrow(20, y, 26, y)
    arrow(40, y, 46, y)
    arrow(56, y, 62, y)
    arrow(72, y, 78, y)
    arrow(85, y - 4, 85, y - 8)

    # 注意力权重公式
    ax.text(70, 66.8,
            r"$a^{l,h}_{i}=\mathrm{softmax}\left(q^{l,h}_{\mathrm{CLS}}\cdot k^{l,h}_{i}/\sqrt{d_h}\right)$",
            ha="center", va="center", fontsize=11.5, color="#7A4B00",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E6", ec="#D6A400", lw=1.1))
    arrow(70, 64.9, 67, 59.2, color="#D6A400", ls="--", lw=1.4)
    ax.text(70, 62.2, "q 来自 CLS，k 来自 token i",
            ha="center", va="center", fontsize=8.5, color="#7A4B00")

    # W_VO 说明
    ax.text(42, 34.2,
            r"$W^{l,h}_{V,O}=W^{l,h}_{O}W^{l,h}_{V}$"
            "：先压到 64 维 → 乘 $a_i$ → 升回 768 维",
            ha="center", va="center", fontsize=9.5, color="#555555")

    # ---------------------------------------------------------------- 对 i 求和
    box(55, 21, 40, 7,
        r"$\sum_{i=0}^{N}\tilde{z}^{i}_{l,h}$" + "  =  第 h 个头对 CLS 的输出（768 维）",
        fc="#E8F4EC", ec="#2E8B57", fs=10)
    arrow(85, 39, 85, 28, color="#2E8B57")
    ax.text(82, 33.5, "对 i 求和", fontsize=9, color="#2E8B57", ha="right", va="center")

    # ---------------------------------------------------------------- 对 h 求和
    box(25, 11, 55, 7,
        r"$\sum_{h=1}^{H}\;\sum_{i=0}^{N}\tilde{z}^{i}_{l,h}"
        r"=\mathrm{MSA}_l(z_{l-1})$",
        fc="#E8F4EC", ec="#2E8B57", fs=12, bold=True)
    arrow(75, 21, 75, 18, color="#2E8B57")
    ax.text(77.5, 19.5, "对 h 求和", fontsize=9, color="#2E8B57", ha="left", va="center")

    # ---------------------------------------------------------------- 残差
    box(25, 2.5, 55, 6.5,
        r"$z_l=z_{l-1}+\mathrm{MSA}_l(z_{l-1})$" + "  →  进入下一个子层",
        fc="#F2F5F9", ec="#8A8A8A", fs=10)
    arrow(52.5, 11, 52.5, 9, color="#8A8A8A")

    # 脚注：LN 与残差的区别
    ax.text(50, 0.6,
            "注：ViT 实际先对输入做 LN_1 再进 MSA，式 (4) 把 LN 吸收进 MSA_l 的记号；"
            "残差连接加回的仍是未归一化的 z_{l−1}。",
            ha="center", va="center", fontsize=8.5, color="#777777")

    # 右侧注记已移除：避免与 z̃ 输出框重叠；读图顺序见正文说明。

    plt.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
