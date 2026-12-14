"""Transformer 教学图共用的画布、形状标注和 PNG/PDF 导出。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

INK = "#1f2937"
MUTED = "#6b7280"
RED = "#c00000"
BLUE = "#2f5597"
GREEN_TXT = "#375623"
GREEN_BG = "#e2efda"
GRAY = "#595959"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
}


def shape_tag(ax, x, y, text, fs=11):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=GREEN_TXT,
            bbox=dict(boxstyle="round,pad=0.30", fc=GREEN_BG, ec="none"), zorder=6)


def arrow(ax, x0, x1, y, color=GRAY, lw=1.7, ls="-", scale=17):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=scale, lw=lw, color=color,
                                 linestyle=ls, zorder=4))


def render(draw, png):
    pdf = png.with_suffix(".pdf")
    png.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(14, 8))
        try:
            ax.set_xlim(0, 14)
            ax.axis("off")
            draw(ax)
            fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
            fig.savefig(pdf, bbox_inches="tight", facecolor="white")
        finally:
            plt.close(fig)
    print(f"[OK] 已输出：{png}")
    print(f"[OK] 已输出：{pdf}")
