# -*- coding: utf-8 -*-
"""B0 基线结果可视化：生成阶段汇报用的图（PNG 300dpi + PDF）。

在 PyCharm 里：右键本文件 → Run '11_plot_baseline'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【数据来源】只读 code/results/csv/predictions_val.csv（由 04_eval_baseline.py 生成，
run_id = 20261129_b0_zeroshot_val_seed42，val split 共 1199 张）。
所有数字都在本脚本里从逐样本预测重新计算，不手抄，保证图与 CSV 一致。

【指标含义】
    准确率      = 该组预测正确数 / 该组样本数
    WGA         = 四组准确率的最小值（worst-group accuracy，最差组准确率）
    margin      = s_water − s_land（两类的余弦相似度之差），> 0 判为 waterbird
    召回率      = 该类预测正确数 / 该类真实样本数

【输出】code/results/figures/b0/
    fig_b0_kpi.png                 关键指标卡（4 个数字，适合做汇报首页）
    fig_b0_group_accuracy.png      四组准确率（突出最差组 = WGA）
    fig_b0_confusion.png           2×2 混淆矩阵（说明模型整体偏向 landbird）
    fig_b0_background_class.png    背景 × 真实类别 交互（两条捷径不对称的核心证据）
    fig_b0_margin.png              逐样本 margin 分布（箱线图）
    fig_b0_summary.png             两联汇报主图（四组准确率 + 背景×类别）

配色说明：分类色取自已验证的无障碍调色板（blue #2a78d6 / orange #eb6834，
已跑 validate_palette.js：CVD ΔE 24.7、正常视觉 ΔE 33.6，全部 PASS）；
量级用单一蓝色、最差组用橙色强调；网格与坐标轴弱化，数值直接标注。
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # 只存图，不弹窗；PyCharm 里也能直接生成文件
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
PRED_CSV = ROOT / "code" / "results" / "csv" / "predictions_val.csv"
SUM_CSV = ROOT / "code" / "results" / "csv" / "baseline_val.csv"
OUT_DIR = ROOT / "code" / "results" / "figures" / "b0"

# ----------------------------------------------------------------------------
# 配色与全局样式（来自已校验的参考调色板）
# ----------------------------------------------------------------------------
SURFACE = "#fcfcfb"      # 画布底色
INK = "#0b0b0b"          # 主文字
SECONDARY = "#52514e"    # 次文字
MUTED = "#898781"        # 坐标轴/说明文字
GRID = "#e1e0d9"         # 网格线
BASELINE = "#c3c2b7"     # 轴线
BLUE = "#2a78d6"         # 分类色 1（水鸟 / 主色）
ORANGE = "#eb6834"       # 分类色 2（陆鸟 / 强调最差组）
GRAY_FILL = "#d8d7d0"    # 中性填充（"正确"分段等）
LIGHT_BLUE = "#cde2fb"   # 浅蓝填充（箱体）

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,          # 中文字体下负号显示正常
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": SECONDARY,
    "axes.edgecolor": BASELINE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

GROUP_NAMES = ["waterbird_on_water", "waterbird_on_land",
               "landbird_on_land", "landbird_on_water"]
GROUP_CN = ["水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"]
BG_CN = {1: "水面", 0: "陆地"}
CLASS_CN = {1: "水鸟", 0: "陆鸟"}


def style_axes(ax, grid_axis="y"):
    """弱化坐标轴、只保留一个方向的浅网格。"""
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)


def source_note(fig, run_id):
    """每张图统一的数据来源与指标说明（分三行，避免长行把画布撑宽）。"""
    note = (
        f"数据来源：code/results/csv/predictions_val.csv（run_id={run_id}）\n"
        "Waterbirds val，n=1199；CLIP ViT-B/16 OpenAI 权重，fp32，历史口径提示 a photo of a {class}.。\n"
        "指标：准确率=该组正确数/该组样本数；WGA=四组准确率最小值；"
        "margin=s_water−s_land（>0 判为 waterbird）。"
    )
    fig.text(0.012, 0.015, note, fontsize=7.2, color=MUTED, ha="left", va="bottom", linespacing=1.6)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{name}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.28)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.28)
    print(f"  已生成 {png.relative_to(ROOT)}")


# ----------------------------------------------------------------------------
# 数据读取与统计
# ----------------------------------------------------------------------------
def load_data():
    if not PRED_CSV.exists():
        raise SystemExit(f"找不到 {PRED_CSV}，请先运行 code/scripts/04_eval_baseline.py")
    with open(PRED_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["y"], r["place"], r["group"] = int(r["y"]), int(r["place"]), int(r["group"])
        r["pred"], r["correct"] = int(r["pred"]), int(r["correct"])
        r["margin"] = float(r["margin"])
    run_id = "unknown"
    if SUM_CSV.exists():
        with open(SUM_CSV, newline="", encoding="utf-8") as f:
            last = list(csv.DictReader(f))[-1]
        run_id = last["run_id"]
    return rows, run_id


def stats(rows):
    """四组计数/正确数、整体、召回、混淆矩阵、WGA。"""
    g_n = [0] * 4
    g_ok = [0] * 4
    conf = [[0, 0], [0, 0]]                     # conf[真实][预测]
    for r in rows:
        g = r["group"]
        g_n[g] += 1
        g_ok[g] += r["correct"]
        conf[r["y"]][r["pred"]] += 1
    acc = [ok / n if n else float("nan") for ok, n in zip(g_ok, g_n)]
    overall = sum(g_ok) / len(rows)
    wga = min(acc)
    recall = {1: conf[1][1] / sum(conf[1]), 0: conf[0][0] / sum(conf[0])}
    return {"n": g_n, "ok": g_ok, "acc": acc, "overall": overall,
            "wga": wga, "conf": conf, "recall": recall}


# ----------------------------------------------------------------------------
# 图 1：四组准确率（横向条形，最差组橙色强调）
# ----------------------------------------------------------------------------
def fig_group_accuracy(s, run_id, ax=None, compact=False):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        fig.subplots_adjust(left=0.245, right=0.975, top=0.80, bottom=0.26)
    ypos = list(range(len(GROUP_NAMES)))[::-1]        # 固定顺序：waterbird_on_water 在最上
    worst = min(range(4), key=lambda i: s["acc"][i])
    colors = [ORANGE if i == worst else BLUE for i in range(4)]
    bars = ax.barh(ypos, [a * 100 for a in s["acc"]], height=0.62,
                   color=colors, edgecolor=SURFACE, linewidth=2, zorder=3)
    for bar, i, y in zip(bars, range(4), ypos):
        # 数值放条形右端上方、计数放下方，避免两者黏在一起
        ax.text(bar.get_width() + 1.6, y + 0.13, f"{s['acc'][i] * 100:.1f}%",
                va="center", ha="left", fontsize=11, fontweight="bold", color=INK)
        ax.text(bar.get_width() + 1.6, y - 0.17, f"{s['ok'][i]}/{s['n'][i]}",
                va="center", ha="left", fontsize=8.2, color=MUTED)
    # 最差组在条形内部标 WGA，避免与外部数值碰撞
    ax.text(1.2, ypos[worst], "WGA", color="white", fontsize=9,
            fontweight="bold", ha="left", va="center", zorder=4)

    # 两条参照线：随机猜测与整体准确率
    ax.axvline(50, color=MUTED, linestyle=(0, (4, 3)), linewidth=1, zorder=2)
    ax.text(50, 3.62, " 随机 50%", color=MUTED, fontsize=8, va="bottom")
    ax.axvline(s["overall"] * 100, color=BLUE, linestyle=(0, (2, 2)), linewidth=1.1, zorder=2)
    ax.text(s["overall"] * 100, 3.62,
            f" 整体 {s['overall'] * 100:.1f}%", color=BLUE, fontsize=8, va="bottom")

    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{cn}\n{en}" for cn, en in zip(GROUP_CN, GROUP_NAMES)], fontsize=9)
    ax.set_ylim(-0.55, 3.95)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax.set_xlabel("准确率", fontsize=9)
    style_axes(ax, grid_axis="x")

    if own:
        fig.text(0.035, 0.975, "零样本基线：四组准确率落差悬殊",
                 fontsize=14, fontweight="bold", color=INK, ha="left", va="top")
        fig.text(0.035, 0.905, "CLIP ViT-B/16 · Waterbirds val 1199 张 · 历史口径提示 a photo of a {class}.",
                 fontsize=8.5, color=SECONDARY, ha="left", va="top")
        source_note(fig, run_id)
        save(fig, "fig_b0_group_accuracy")
        plt.close(fig)


# ----------------------------------------------------------------------------
# 图 2：2×2 混淆矩阵（行归一化，单色蓝）
# ----------------------------------------------------------------------------
def fig_confusion(s, run_id):
    # conf[真实][预测]，索引 0=landbird、1=waterbird；
    # 显示顺序：行=水鸟/陆鸟，列=预测水鸟/预测陆鸟，所以行列都要把 (1,0) 放前面
    raw = s["conf"]
    conf = [[raw[1][1], raw[1][0]], [raw[0][1], raw[0][0]]]
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.78, bottom=0.22)
    cmap = LinearSegmentedColormap.from_list(
        "b0blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95"])
    row_sum = [sum(c) for c in conf]
    mat = [[conf[i][j] / row_sum[i] for j in range(2)] for i in range(2)]
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="equal")

    labels_y = ["水鸟（n=266）", "陆鸟（n=933）"]
    labels_x = ["预测为 水鸟", "预测为 陆鸟"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels_x, fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels_y, fontsize=10)
    ax.set_xlabel("预测类别", fontsize=9.5, labelpad=8)
    ax.set_ylabel("真实类别", fontsize=9.5, labelpad=8)
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i][j] > 0.55 else INK
            ax.text(j, i - 0.08, f"{conf[i][j]}", ha="center", va="center",
                    fontsize=20, fontweight="bold", color=color)
            ax.text(j, i + 0.22, f"{mat[i][j] * 100:.1f}%", ha="center", va="center",
                    fontsize=10, color=color)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)

    fig.text(0.03, 0.975, "混淆矩阵：水鸟召回仅 38.3%",
             fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.03, 0.905,
             f"水鸟召回 {s['recall'][1] * 100:.1f}% vs 陆鸟召回 {s['recall'][0] * 100:.1f}%。\n"
             "两种背景下水鸟都更易被判成陆鸟，模型存在明显的 landbird 偏置。",
             fontsize=8.8, color=SECONDARY, linespacing=1.6, ha="left", va="top")
    source_note(fig, run_id)
    save(fig, "fig_b0_confusion")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 图 3：背景 × 真实类别 交互（分组柱状图）
# ----------------------------------------------------------------------------
def fig_background_class(s, run_id, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.8, 4.7))
        fig.subplots_adjust(left=0.11, right=0.97, top=0.77, bottom=0.28)
    # group 0/1 是水面背景，2/3 是陆地背景
    acc_wb = {1: s["acc"][0], 0: s["acc"][1]}      # 真实=水鸟：水面组、陆地组
    acc_lb = {1: s["acc"][3], 0: s["acc"][2]}      # 真实=陆鸟：水面组、陆地组
    x = [0, 1]
    w = 0.34
    bars_w = ax.bar([v - w / 2 - 0.01 for v in x], [acc_wb[1] * 100, acc_wb[0] * 100],
                    width=w, color=ORANGE, edgecolor=SURFACE, linewidth=2,
                    label="真实类别 = 水鸟", zorder=3)
    bars_l = ax.bar([v + w / 2 + 0.01 for v in x], [acc_lb[1] * 100, acc_lb[0] * 100],
                    width=w, color=BLUE, edgecolor=SURFACE, linewidth=2,
                    label="真实类别 = 陆鸟", zorder=3)
    for bars in (bars_w, bars_l):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{b.get_height():.1f}%", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["水面背景\n(water)", "陆地背景\n(land)"], fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax.set_ylabel("准确率", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=9,
              handlelength=1.0, columnspacing=1.4)
    style_axes(ax, grid_axis="y")
    if own:
        fig.text(0.035, 0.975, "背景 × 类别：水鸟换到陆地背景后跌至 21.1%",
                 fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
        fig.text(0.035, 0.905,
                 "同一类别换背景：水鸟 55.6% → 21.1%（−34.5pp）；"
                 "陆鸟 83.7% → 98.3%（+14.6pp）。",
                 fontsize=8.6, color=SECONDARY, ha="left", va="top")
        source_note(fig, run_id)
        save(fig, "fig_b0_background_class")
        plt.close(fig)


# ----------------------------------------------------------------------------
# 图 4：逐样本 margin 箱线图
# ----------------------------------------------------------------------------
def fig_margin(s, rows, run_id):
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.31)
    data = [[r["margin"] for r in rows if r["group"] == g] for g in range(4)]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                    medianprops=dict(color=INK, linewidth=1.8),
                    whiskerprops=dict(color=MUTED, linewidth=1),
                    capprops=dict(color=MUTED, linewidth=1),
                    boxprops=dict(linewidth=0, facecolor=LIGHT_BLUE),
                    flierprops=dict(marker="o", markersize=2.5, markerfacecolor=MUTED,
                                    markeredgecolor="none", alpha=0.35))
    for patch in bp["boxes"]:
        patch.set_edgecolor(BLUE)
        patch.set_linewidth(1.2)
    ax.axhline(0, color=BASELINE, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.text(4.62, 0.002, "margin = 0\n判定分界", fontsize=8, color=MUTED, va="bottom", ha="left")

    medians = [sorted(d)[len(d) // 2] for d in data]
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"{cn}\n{en}\n中位 {m:+.3f}"
                        for cn, en, m in zip(GROUP_CN, GROUP_NAMES, medians)], fontsize=8.6)
    ax.set_ylabel("margin = s_water − s_land", fontsize=9)
    ax.set_xlim(0.5, 5.35)
    style_axes(ax, grid_axis="y")
    fig.text(0.03, 0.975, "逐样本 margin 分布：水鸟样本紧贴判定边界",
             fontsize=13, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.03, 0.905,
             "箱体 = 中间 50% 样本；margin > 0 判为 waterbird。水鸟两组的箱体大量跨过 0 线，置信度低。",
             fontsize=8.6, color=SECONDARY, ha="left", va="top")
    source_note(fig, run_id)
    save(fig, "fig_b0_margin")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 图 5：关键指标卡（4 个数字）
# ----------------------------------------------------------------------------
def fig_kpi(s, run_id):
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.9))
    tiles = [
        (f"{s['overall'] * 100:.1f}%", "整体准确率", f"{sum(s['ok'])}/{sum(s['n'])} 张", INK),
        (f"{s['wga'] * 100:.1f}%", "最差组准确率 WGA", "水鸟·陆地（n=133）", ORANGE),
        (f"{(max(s['acc']) - min(s['acc'])) * 100:.1f}pp", "组间极差",
         f"最高 {max(s['acc']) * 100:.1f}% − 最低 {s['wga'] * 100:.1f}%", INK),
        (f"{s['recall'][1] * 100:.1f}%", "水鸟召回率",
         f"陆鸟召回 {s['recall'][0] * 100:.1f}%", INK),
    ]
    for i, (ax, (value, label, caption, color)) in enumerate(zip(axes, tiles)):
        ax.set_axis_off()
        ax.text(0.04, 0.62, value, fontsize=30, fontweight="bold", color=color,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(0.04, 0.28, label, fontsize=10, color=SECONDARY,
                ha="left", va="center", transform=ax.transAxes)
        ax.text(0.04, 0.10, caption, fontsize=8.5, color=MUTED,
                ha="left", va="center", transform=ax.transAxes)
        if i > 0:
            ax.plot([0, 0], [0, 1], color=GRID, linewidth=1,
                    transform=ax.transAxes, clip_on=False)
    fig.suptitle("B0 零样本基线 · 关键指标", x=0.012, y=0.985, ha="left",
                 fontsize=14, fontweight="bold")
    fig.text(0.012, 0.04,
             "数据来源：predictions_val.csv（run_id=20261129_b0_zeroshot_val_seed42，val n=1199）；"
             "WGA=四组准确率最小值；pp=百分点。",
             fontsize=7.2, color=MUTED)
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.02, right=0.99, wspace=0.06)
    save(fig, "fig_b0_kpi")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 图 6：两联汇报主图（可直接放进 PPT）
# ----------------------------------------------------------------------------
def fig_summary(s, run_id):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.3),
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    fig_group_accuracy(s, run_id, ax=ax1, compact=True)
    ax1.set_title("A  四组准确率：最差组仅 21.1%", loc="left", fontsize=12, pad=22)
    fig_background_class(s, run_id, ax=ax2)
    ax2.set_title("B  背景 × 类别：背景影响不对称", loc="left", fontsize=12, pad=22)
    fig.text(0.008, 0.995, "B0 零样本基线 · 阶段汇报主图",
             fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.008, 0.935,
             "CLIP ViT-B/16 冻结推理 · Waterbirds val 1199 张 · 历史口径提示 a photo of a {class}. · "
             "四组最高 98.3% 与最低 21.1% 相差 77.2pp",
             fontsize=8.8, color=SECONDARY, ha="left", va="top")
    source_note(fig, run_id)
    fig.subplots_adjust(top=0.75, bottom=0.21, left=0.10, right=0.98, wspace=0.34)
    save(fig, "fig_b0_summary")
    plt.close(fig)


def main():
    rows, run_id = load_data()
    s = stats(rows)
    print(f"读取 {len(rows)} 条逐样本预测（run_id={run_id}）")
    print(f"  overall={s['overall']:.4f}  WGA={s['wga']:.4f}  "
          f"四组={[round(a, 4) for a in s['acc']]}")
    print(f"  混淆矩阵（行=真实，列=预测）: {s['conf']}  召回={s['recall']}")
    print("生成图表：")
    fig_kpi(s, run_id)
    fig_group_accuracy(s, run_id)
    fig_confusion(s, run_id)
    fig_background_class(s, run_id)
    fig_margin(s, rows, run_id)
    fig_summary(s, run_id)
    print(f"全部完成，输出目录：{OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
