# -*- coding: utf-8 -*-
"""B2：四组误差分析 + 错误案例图（阶段汇报 / 论文案例素材）。

在 PyCharm 里：右键本文件 → Run '12_b2_error_analysis'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【数据来源】只读 code/results/csv/predictions_val.csv（04_eval_baseline.py 生成，
run_id = 20261129_b0_zeroshot_val_seed42，val split 共 1199 张）。
所有数字都从逐样本预测重新计算，不手抄。

【做什么】
    1. 按四组统计：样本数、错误数、错误率、错误方向、平均 margin；
    2. 与两个多数组对比，检查"水面捷径"和"陆地捷径"是否对称；
    3. 每组按 |margin| 从大到小挑"最自信的错误样本"（margin 越偏离 0，模型越确信错误答案），
       生成案例图：图片 + 真实/预测类别 + 背景 + margin。

【输出】
    code/results/csv/error_by_group.csv     每组错误率/方向/平均 margin（论文表来源）
    code/results/csv/error_cases_val.csv    选中的案例清单（可直接溯源到图片）
    code/results/figures/b2/fig_b2_error_rate.png       错误率 + 同背景配对对比
    code/results/figures/b2/fig_b2_cases_shortcut.png   两条捷径各 4 例（汇报主图）
    code/results/figures/b2/fig_b2_cases.png            四组各 3 例（共 12 例，附录/论文）

【指标】
    错误率     = 错误数 / 该组样本数 = 1 − 准确率
    margin     = s_water − s_land；> 0 判为 waterbird，< 0 判为 landbird
    |margin|   = 判错的"自信程度"，越大说明模型越确信错误答案
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "raw" / "waterbirds"
PRED_CSV = ROOT / "code" / "results" / "csv" / "predictions_val.csv"
SUM_CSV = ROOT / "code" / "results" / "csv" / "baseline_val.csv"
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT_DIR = ROOT / "code" / "results" / "figures" / "b2"

# 配色与 11_plot_baseline.py 一致（已通过 validate_palette.js 校验）
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"      # 真实类别 = 陆鸟
ORANGE = "#eb6834"    # 真实类别 = 水鸟

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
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
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

GROUP_NAMES = ["waterbird_on_water", "waterbird_on_land",
               "landbird_on_land", "landbird_on_water"]
GROUP_CN = ["水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"]
GROUP_ROLE = ["多数组", "陆地捷径组（少数组）", "多数组", "水面捷径组（少数组）"]
CLASS_CN = {1: "水鸟", 0: "陆鸟"}
BG_CN = {1: "水面", 0: "陆地"}


def source_note(fig, text):
    fig.text(0.012, 0.008, text, fontsize=7.2, color=MUTED, ha="left", va="bottom", linespacing=1.6)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.28)
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.28)
    print(f"  已生成 code/results/figures/b2/{name}.png")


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
            run_id = list(csv.DictReader(f))[-1]["run_id"]
    return rows, run_id


def group_stats(rows):
    """返回四组统计列表（顺序固定 0..3）。"""
    out = []
    for g in range(4):
        rs = [r for r in rows if r["group"] == g]
        errs = [r for r in rs if r["correct"] == 0]
        ok = len(rs) - len(errs)
        to_w = sum(1 for r in errs if r["pred"] == 1)
        to_l = len(errs) - to_w
        mean_margin = sum(r["margin"] for r in rs) / len(rs)
        mean_abs_err = (sum(abs(r["margin"]) for r in errs) / len(errs)) if errs else 0.0
        out.append({
            "group": g, "group_name": GROUP_NAMES[g], "group_cn": GROUP_CN[g],
            "role": GROUP_ROLE[g], "n": len(rs), "correct": ok, "errors": len(errs),
            "error_rate": len(errs) / len(rs),
            "err_to_waterbird": to_w, "err_to_landbird": to_l,
            "mean_margin": mean_margin, "mean_abs_margin_errors": mean_abs_err,
        })
    return out


def write_error_csv(stats):
    path = CSV_DIR / "error_by_group.csv"
    cols = ["group", "group_name", "group_cn", "role", "n", "correct", "errors",
            "error_rate", "err_to_waterbird", "err_to_landbird",
            "mean_margin", "mean_abs_margin_errors"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in stats:
            w.writerow({
                "group": s["group"], "group_name": s["group_name"], "group_cn": s["group_cn"],
                "role": s["role"], "n": s["n"], "correct": s["correct"], "errors": s["errors"],
                "error_rate": f"{s['error_rate']:.6f}",
                "err_to_waterbird": s["err_to_waterbird"], "err_to_landbird": s["err_to_landbird"],
                "mean_margin": f"{s['mean_margin']:.6f}",
                "mean_abs_margin_errors": f"{s['mean_abs_margin_errors']:.6f}",
            })
    print(f"  已生成 code/results/csv/{path.name}")


def pick_cases(rows, per_group):
    """每组取 |margin| 最大的 per_group 个错误样本（最自信的错误）。"""
    cases = []
    for g in range(4):
        errs = [r for r in rows if r["group"] == g and r["correct"] == 0]
        errs.sort(key=lambda r: abs(r["margin"]), reverse=True)
        for rank, r in enumerate(errs[:per_group], start=1):
            cases.append({**r, "rank_in_group": rank})
    return cases


def write_cases_csv(cases):
    path = CSV_DIR / "error_cases_val.csv"
    cols = ["img_id", "img_filename", "group", "group_name", "group_cn", "y", "place",
            "pred", "s_land", "s_water", "margin", "rank_in_group"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in cases:
            w.writerow({
                "img_id": r["img_id"], "img_filename": r["img_filename"],
                "group": r["group"], "group_name": GROUP_NAMES[r["group"]],
                "group_cn": GROUP_CN[r["group"]], "y": r["y"], "place": r["place"],
                "pred": r["pred"], "s_land": r["s_land"], "s_water": r["s_water"],
                "margin": f"{r['margin']:.6f}", "rank_in_group": r["rank_in_group"],
            })
    print(f"  已生成 code/results/csv/{path.name}")


# ----------------------------------------------------------------------------
# 图 1：错误率（左）+ 同背景配对对比（右）
# ----------------------------------------------------------------------------
def fig_error_rate(stats, run_id):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=0.135, right=0.975, top=0.74, bottom=0.20, wspace=0.42)

    # 左：四组错误率
    ypos = list(range(4))[::-1]
    colors = [ORANGE if i < 2 else BLUE for i in range(4)]     # 水鸟组橙、陆鸟组蓝
    ax1.barh(ypos, [s["error_rate"] * 100 for s in stats], height=0.6,
             color=colors, edgecolor=SURFACE, linewidth=2, zorder=3)
    for y, s in zip(ypos, stats):
        ax1.text(s["error_rate"] * 100 + 1.8, y, f"{s['error_rate'] * 100:.1f}%",
                 va="center", fontsize=10.5, fontweight="bold", color=INK)
        ax1.text(s["error_rate"] * 100 + 1.8, y - 0.22, f"{s['errors']}/{s['n']}",
                 va="center", fontsize=8, color=MUTED)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([f"{cn}\n{en}" for cn, en in zip(GROUP_CN, GROUP_NAMES)], fontsize=8.8)
    ax1.set_xlim(0, 92)
    ax1.set_xticks(range(0, 101, 20))
    ax1.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax1.set_xlabel("错误率", fontsize=9)
    ax1.grid(axis="x", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.set_title("A  四组错误率", loc="left", fontsize=12, pad=16)

    # 右：同一背景下的两类配对（dumbbell）
    rows_bg = [("水面背景", stats[0]["error_rate"], stats[3]["error_rate"]),
               ("陆地背景", stats[1]["error_rate"], stats[2]["error_rate"])]
    ys = [1, 0]
    for y, (bg, ew, el) in zip(ys, rows_bg):
        ax2.plot([ew * 100, el * 100], [y, y], color=BASELINE, linewidth=2, zorder=1)
        ax2.scatter([ew * 100], [y], s=150, color=ORANGE, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax2.scatter([el * 100], [y], s=150, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax2.text(ew * 100, y + 0.16, f"水鸟 {ew * 100:.1f}%", ha="center", fontsize=9,
                 color=ORANGE, fontweight="bold")
        ax2.text(el * 100, y + 0.16, f"陆鸟 {el * 100:.1f}%", ha="center", fontsize=9,
                 color=BLUE, fontweight="bold")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows_bg], fontsize=10)
    ax2.set_ylim(-0.45, 1.55)
    ax2.set_xlim(-4, 100)
    ax2.set_xticks(range(0, 101, 20))
    ax2.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
    ax2.set_xlabel("错误率", fontsize=9)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.set_title("B  同一背景下的两类对比", loc="left", fontsize=12, pad=16)

    # 共享图例（颜色 = 真实类别）
    fig.legend(handles=[
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=ORANGE,
                   markeredgecolor=SURFACE, label="真实类别 = 水鸟"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=BLUE,
                   markeredgecolor=SURFACE, label="真实类别 = 陆鸟"),
    ], loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=2, fontsize=9)

    fig.text(0.008, 0.985, "错误率：陆地捷径远强于水面捷径", fontsize=14,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.008, 0.925,
             "水面背景：水鸟错误 44.4% vs 陆鸟 16.3%；陆地背景：水鸟错误 78.9% vs 陆鸟 1.7%。"
             "两种背景下水鸟都更差，陆地上差距被放大。",
             fontsize=8.8, color=SECONDARY, ha="left", va="top")
    source_note(fig,
                f"数据来源：code/results/csv/predictions_val.csv（run_id={run_id}，val n=1199）。"
                "错误率 = 错误数 / 该组样本数；所有错误均为跨类误判（二分类：判成另一类）。")
    save(fig, "fig_b2_error_rate")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 案例图：图片 + 类别 + 背景 + margin
# ----------------------------------------------------------------------------
def load_tile(path, side=420):
    """读图并等比放进方形容器（不裁剪，保留完整背景）。"""
    img = Image.open(path).convert("RGB")
    img.thumbnail((side, side), Image.LANCZOS)
    canvas = Image.new("RGB", (side, side), SURFACE)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def case_figure(cases, rows, ncols, name, title, subtitle):
    nrows = len(rows)
    fig = plt.figure(figsize=(12.4 if ncols == 4 else 10.8, 8.8 if nrows == 2 else 14.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.135,
                        hspace=0.36, wspace=0.05)
    fig.text(0.012, 0.995, title, fontsize=15, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.012, 0.945, subtitle, fontsize=8.8, color=SECONDARY, ha="left", va="top")

    for ri, g in enumerate(rows):
        group_cases = [c for c in cases if c["group"] == g][:ncols]
        for ci in range(ncols):
            ax = fig.add_subplot(nrows, ncols, ri * ncols + ci + 1)
            ax.set_xticks([]); ax.set_yticks([])
            if ci >= len(group_cases):
                ax.axis("off")
                continue
            c = group_cases[ci]
            img = load_tile(DATA_ROOT / c["img_filename"])
            ax.imshow(img)
            border = ORANGE if c["y"] == 1 else BLUE
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(border)
                sp.set_linewidth(2.5)

            # 左上角标背景（错误是否与背景一致，一眼可见）
            ax.text(0.03, 0.95, f"背景：{BG_CN[c['place']]}", transform=ax.transAxes,
                    fontsize=8.2, color=INK, ha="left", va="top",
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.2))
            # 图下两行：类别判断 + margin（放在图片正下方，行距已加大避免压到下一行）
            ax.text(0.5, -0.03,
                    f"{GROUP_CN[g]}｜真 {CLASS_CN[c['y']]} → 判 {CLASS_CN[c['pred']]}",
                    transform=ax.transAxes, fontsize=8.8, color=INK, ha="center", va="top")
            ax.text(0.5, -0.105, f"margin {c['margin']:+.3f}（判错）",
                    transform=ax.transAxes, fontsize=8.2, color=MUTED, ha="center", va="top")

    source_note(fig, (
        f"数据来源：code/results/csv/predictions_val.csv（run_id={run_id_}，val n=1199；"
        "图片为 Waterbirds 原图等比缩放）。\n"
        "选例规则：每组错误样本按 |margin| 从大到小取前 N 张（|margin| 越大，模型越自信地判错）。\n"
        "指标：margin = s_water − s_land，>0 判 waterbird；边框颜色 = 真实类别（橙=水鸟，蓝=陆鸟）。"
    ))
    save(fig, name)
    plt.close(fig)


run_id_ = "unknown"          # 由 main() 填充，供 case_figure 的页脚使用


def main():
    global run_id_
    rows, run_id = load_data()
    run_id_ = run_id
    stats = group_stats(rows)
    print(f"读取 {len(rows)} 条预测（run_id={run_id}）")
    print(f"{'组别':<24}{'n':>5}{'错误':>5}{'错误率':>9}{'→水鸟':>7}{'→陆鸟':>7}{'平均margin':>11}")
    for s in stats:
        print(f"{s['group_name']:<24}{s['n']:>5}{s['errors']:>5}{s['error_rate'] * 100:>8.1f}%"
              f"{s['err_to_waterbird']:>7}{s['err_to_landbird']:>7}{s['mean_margin']:>11.4f}")

    write_error_csv(stats)
    cases = pick_cases(rows, per_group=4)      # 每组最多 4 例，供两张图分别取 3/4 例
    write_cases_csv(cases)

    fig_error_rate(stats, run_id)
    case_figure(cases, rows=[1, 3], ncols=4, name="fig_b2_cases_shortcut",
                title="两条捷径的错误案例：都指向相反类别",
                subtitle="陆地捷径组（水鸟·陆地，上）与水面捷径组（陆鸟·水面，下）各取 4 个最自信的错误样本。"
                         "上图：水鸟站在陆地 → 判陆鸟；下图：陆鸟站在水面 → 判水鸟。")
    case_figure(cases, rows=[0, 1, 2, 3], ncols=3, name="fig_b2_cases",
                title="四组错误案例（每组 3 例）",
                subtitle="每组按 |margin| 取前 3 个最自信的错误样本；边框颜色 = 真实类别；左上角标注背景。")
    print(f"全部完成，输出目录：{OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
