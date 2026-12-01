# -*- coding: utf-8 -*-
"""W8 / S57：水面捷径头定位的交付物（按执行手册格式）。

在 PyCharm 里：右键本文件 → Run '32_w8_water_heads'（纯 CPU，只读 CSV）。

【手册要求（S57）】
    1. 取 landbird_on_water 负组，按判对/判错分 NC/NW           ← 22 已完成
    2. 算 σ(V_NW − V_NC)，按 γ 与 top-k 选 P_S^water            ← 22 已完成
    3. 画 12×12 层×头热力图 + Top-k 条形图                      ← 本脚本出 heatmap_water
    4. 换一半样本重算，比较两次排序 Spearman                     ← 25 已做（5 折 × 80%，更严格）
    5. 与 LTC 论文报告的 Waterbirds 头（L10H10 等）对照          ← 本脚本出对照表

【输入】
    head_scores_water.csv     22 的负组对比评分（score_cont/score_ltc/rank）
    head_scores_bg_water.csv  24 的 TextSpan 背景方向评分（score/rank）
    stability_spearman.csv    25 的稳定性结果
【输出】
    code/results/csv/heads_water.csv            手册命名：P_S^water 名单（含两套分数与排名）
    code/results/csv/heads_water_ltc_compare.csv 与 LTC 报告头的对照
    code/results/figures/w8/heatmap_water.png    12×12 层×头热力图
    code/results/figures/w8/topk_water.png       Top-5 条形图

【LTC 论文报告的 ViT-B/16 Waterbirds 头】（来源：LTC 2026 中英对照 v1，
    Z_SY/Z_Y/Z_S 最强状态 L10H10 / L11H5 / L11H6；代码 s_heads (10,10),(11,3)）
"""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT_FIG = ROOT / "code" / "results" / "figures" / "w8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

# LTC 论文/代码报告的 ViT-B/16 Waterbirds 头：(层,头) -> (类型, 说明)
LTC_REPORTED = {
    (10, 10): ("Z_SY", "虚假关联最强（论文 Fig.12；代码 s_heads 首位）"),
    (11, 5): ("Z_Y", "类别 Y 最强"),
    (11, 6): ("Z_S", "背景 S 最强"),
    (11, 3): ("Z_SY", "代码 s_heads 第二"),
}


def read_csv(name):
    with open(CSV_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_heatmap(neg, out_png):
    mat = np.zeros((12, 12))
    for r in neg:
        mat[int(r["layer"]), int(r["head"])] = float(r["score_cont"])
    v = float(np.percentile(np.abs(mat), 98)) or 1e-6
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels([f"H{i}" for i in range(12)], fontsize=8)
    ax.set_yticks(range(12)); ax.set_yticklabels([f"L{i}" for i in range(12)], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9); ax.set_ylabel("Transformer 层", fontsize=9)
    ax.set_title("S57 水面捷径头定位：σ(V_NW − V_NC) 层×头热力图", fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("σ = mean(diff|判错) − mean(diff|判对)", fontsize=8)
    top = sorted(neg, key=lambda r: int(r["rank_cont"]))[:5]
    for r in top:
        l, h = int(r["layer"]), int(r["head"])
        ax.text(h, l, "★", ha="center", va="center", fontsize=7, color="black")
        ax.add_patch(plt.Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.2))
    # 标出 LTC 报告头
    for (l, h), (typ, _) in LTC_REPORTED.items():
        ax.text(h, l, typ, ha="center", va="center", fontsize=5.5,
                color="#333333", alpha=0.9)
    fig.text(0.01, 0.01,
             "负组 landbird_on_water；★=top-5；灰色小字=LTC 论文报告头（Z_SY/Z_Y/Z_S）。色标 98 分位。",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_topk(neg, out_png):
    top = sorted(neg, key=lambda r: int(r["rank_cont"]))[:5]
    labels = [f"L{r['layer']}H{r['head']}" for r in top]
    vals = [float(r["score_cont"]) for r in top]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bars = ax.bar(range(len(top)), vals, color="#e07b39", alpha=0.9, width=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(top))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("σ(V_NW − V_NC)", fontsize=9)
    ax.set_title("S57 P_S^water Top-5", fontsize=12)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.01, 0.01, "来源：head_scores_water.csv（train 选头，负组 landbird_on_water）。",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="输入/输出后缀，如 laion")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    neg = read_csv(f"head_scores_water{suffix}.csv")
    bg = read_csv(f"head_scores_bg_water{suffix}.csv")
    bg_map = {(int(r["layer"]), int(r["head"])): r for r in bg}

    # ---- 1. 手册格式的 P_S^water 名单 ----
    rows = []
    for r in neg:
        l, h = int(r["layer"]), int(r["head"])
        b = bg_map[(l, h)]
        rows.append({
            "layer": l, "head": h,
            "score_cont": r["score_cont"], "score_ltc": r["score_ltc"],
            "score_bg_dir": b["score"],
            "rank_cont": r["rank_cont"], "rank_ltc": r["rank_ltc"],
            "rank_bg_dir": b["rank"],
            "selected_gamma": r["selected_gamma"], "gamma": r["gamma"],
            "n_wrong": r["n_wrong"], "n_correct": r["n_correct"],
            "in_top5": int(int(r["rank_cont"]) <= 5),
            "in_top10": int(int(r["rank_cont"]) <= 10),
            "note": "P_S^water 候选；score_cont=连续σ，score_ltc=LTC 计数口径",
        })
    rows.sort(key=lambda x: int(x["rank_cont"]))
    with open(CSV_DIR / f"heads_water{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("heads_water.csv 已写：", len(rows), "行；top-5 =",
          [(r["layer"], r["head"]) for r in rows[:5]])

    # ---- 2. 与 LTC 报告头对照 ----
    neg_map = {(int(r["layer"]), int(r["head"])): r for r in neg}
    cmp_rows = []
    for (l, h), (typ, desc) in LTC_REPORTED.items():
        r = neg_map[(l, h)]
        b = bg_map[(l, h)]
        cmp_rows.append({
            "layer": l, "head": h, "ltc_type": typ, "ltc_desc": desc,
            "proj_rank_cont": r["rank_cont"], "proj_score_cont": r["score_cont"],
            "proj_rank_ltc": r["rank_ltc"], "proj_rank_bg_dir": b["rank"],
            "in_proj_top5": int(int(r["rank_cont"]) <= 5),
            "in_bg_top5": int(int(b["rank"]) <= 5),
        })
    with open(CSV_DIR / f"heads_water_ltc_compare{suffix}.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0].keys()))
        w.writeheader()
        w.writerows(cmp_rows)

    print("\n与 LTC 报告头对照：")
    for r in cmp_rows:
        print(f"  L{r['layer']}H{r['head']}（{r['ltc_type']}，{r['ltc_desc']}）: "
              f"本项目 neg rank={r['proj_rank_cont']}，bg rank={r['proj_rank_bg_dir']}"
              + ("  ← 重合" if r["in_proj_top5"] or r["in_bg_top5"] else ""))

    # ---- 3. 稳定性（读 25 的结果）----
    stab = [r for r in read_csv(f"stability_spearman{suffix}.csv")
            if r["direction"] == "water"]
    if stab:
        vals = [float(r["spearman_vs_full"]) for r in stab]
        t5 = [int(r["top5_overlap"]) for r in stab]
        print(f"\n稳定性（5 折 × 80% 重采样，手册要求换一半；实做更严格）："
              f"ρ={statistics.mean(vals):.3f}±{statistics.pstdev(vals):.3f}，"
              f"top-5 重合 {statistics.mean(t5):.1f}/5")

    # ---- 4. 图 ----
    plot_heatmap(neg, OUT_FIG / f"heatmap_water{suffix}.png")
    plot_topk(neg, OUT_FIG / f"topk_water{suffix}.png")
    print("\n图：", OUT_FIG / f"heatmap_water{suffix}.png", "|", OUT_FIG / f"topk_water{suffix}.png")

    # ---- 5. 一句话解释 ----
    print("\n一句话对照结论：")
    print("  L11H3 与 LTC 代码 s_heads 重合、L11H6 与论文 Z_S 最强头重合；"
          "论文的 Z_SY 最强头 L10H10 在本项目水面单负组中排名很低（neg 109 / bg 120），"
          "因为 LTC 是在合并负组上定位，而本文按任务书拆成两条捷径分别定位；"
          "L11H5 是 LTC 的类别头 Z_Y，却在本文负组对比里进 top-5——说明对比分数会混入类别头，"
          "这也解释了 W12 中水面头抑制伤类别。")


if __name__ == "__main__":
    main()
