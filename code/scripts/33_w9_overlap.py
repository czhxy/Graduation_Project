# -*- coding: utf-8 -*-
"""W9 / S59：两组头的重合分析（按执行手册）。

在 PyCharm 里：右键本文件 → Run '33_w9_overlap'（纯 CPU，只读 CSV）。

【手册要求（S59）】
    1. 交集、并集 U、Jaccard、三类归属（只水面 / 只陆地 / 共有）
    2. 144 头按两组分数各排一次序，算 Spearman；再算 top-k 名单重合比例
    3. 与 P_S^LTC 对照：拆分后多出哪些头、少了哪些（P_S^LTC 必须取**同一权重**的头集合：
       LAION 主线 = 官方 [(10,10),(11,3),(11,6)]；OpenAI 参照 = 本数据动态选头）
    4. 层/头分布叠加图（或 Venn）
    口径：不用算术平均；Jaccard 低时用 max / 分层配额（见手册备注）。

【输入】
    head_scores_water.csv / head_scores_land.csv        负组对比（score_cont/rank_cont）
    head_scores_bg_water.csv / head_scores_bg_land.csv  TextSpan 背景方向（score/rank）
【输出】
    code/results/csv/head_overlap.csv          每头归属表（144 行）
    code/results/csv/head_overlap_summary.csv  汇总指标（Spearman/Jaccard/三类计数/LTC 对照）
    code/results/figures/w9/head_overlap_layers.png 层分布叠加图
    code/results/figures/w9/head_overlap_map.png    12×12 两方向 top-10 标记图
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT_FIG = ROOT / "code" / "results" / "figures" / "w9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
C_WATER, C_LAND = "#e07b39", "#7b5ea7"

# 每个权重的 LTC-MA 头集合；只在同一权重内比较。
LTC_HEADS_BY_WEIGHT = {
    # 论文主线：官方 pred_biased_cls_heads
    "laion": [(10, 10), (11, 3), (11, 6)],
    # 参照：OpenAI 本数据 train 动态选头
    "openai": [(11, 3), (11, 9), (9, 6)],
}
WEIGHT_LABEL = {"laion": "LAION（主线）", "openai": "OpenAI（参照）"}


def resolve_weight(tag, weight):
    if weight != "auto":
        return weight
    return "laion" if "laion" in (tag or "").lower() else "openai"


def read_csv(name):
    with open(CSV_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(path, field):
    d = {}
    for r in read_csv(path):
        d[(int(r["layer"]), int(r["head"]))] = float(r[field])
    return d


def rank_of(scores):
    order = sorted(scores.items(), key=lambda kv: -kv[1])
    return {h: i for i, (h, _) in enumerate(order, 1)}


def top_set(scores, k):
    return set(h for h, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k])


def average_rank(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = average_rank(a), average_rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def plot_layers(w_top, l_top, out_png, k=10):
    wa = [0] * 12
    la = [0] * 12
    for (l, h) in w_top:
        wa[l] += 1
    for (l, h) in l_top:
        la[l] += 1
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - 0.2, wa, width=0.4, color=C_WATER, alpha=0.9, label=f"水面 top-{k}")
    ax.bar(x + 0.2, la, width=0.4, color=C_LAND, alpha=0.9, label=f"陆地 top-{k}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}" for i in range(12)], fontsize=8)
    ax.set_xlabel("Transformer 层", fontsize=9)
    ax.set_ylabel("头数", fontsize=9)
    ax.set_title(f"两条捷径 top-{k} 头的层分布（叠加）", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.01, 0.01, "来源：head_scores_water.csv / head_scores_land.csv（train 选头，负组对比）。",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_map(w_top, l_top, out_png, k=10):
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    for (l, h) in w_top:
        ax.scatter(h, l, s=220, marker="o", facecolors="none",
                   edgecolors=C_WATER, linewidths=2, zorder=3)
    for (l, h) in l_top:
        ax.scatter(h, l, s=120, marker="s", facecolors="none",
                   edgecolors=C_LAND, linewidths=2, zorder=3)
    inter = set(w_top) & set(l_top)
    for (l, h) in inter:
        ax.scatter(h, l, s=380, marker="*", color="#111111", zorder=4)
    ax.set_xlim(-0.6, 11.6); ax.set_ylim(11.6, -0.6)
    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xticklabels([f"H{i}" for i in range(12)], fontsize=8)
    ax.set_yticklabels([f"L{i}" for i in range(12)], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9); ax.set_ylabel("Transformer 层", fontsize=9)
    ax.grid(alpha=0.2)
    ax.set_title(f"两条捷径 top-{k} 头：交集 {len(inter)} / 并集 {len(set(w_top) | set(l_top))}",
                 fontsize=12)
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec=C_WATER, ms=10, label="水面"),
        plt.Line2D([], [], marker="s", ls="", mfc="none", mec=C_LAND, ms=8, label="陆地"),
        plt.Line2D([], [], marker="*", ls="", mfc="#111111", mec="#111111", ms=12,
                   label="共有"),
    ], fontsize=8, loc="lower right")
    fig.text(0.01, 0.01, "来源：head_scores_water.csv / head_scores_land.csv（负组对比，train）。",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="输入/输出后缀，如 laion")
    ap.add_argument("--weight", default="auto", choices=["auto", "openai", "laion"],
                    help="LTC 头集合口径；auto 按 tag 推断（含 laion → laion）")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    weight = resolve_weight(args.tag, args.weight)
    ltc_heads = LTC_HEADS_BY_WEIGHT[weight]
    print(f"权重口径：{WEIGHT_LABEL[weight]}；LTC-MA 头={ltc_heads}")
    w_neg = load(f"head_scores_water{suffix}.csv", "score_cont")
    l_neg = load(f"head_scores_land{suffix}.csv", "score_cont")
    w_bg = load(f"head_scores_bg_water{suffix}.csv", "score")
    l_bg = load(f"head_scores_bg_land{suffix}.csv", "score")
    rw, rl = rank_of(w_neg), rank_of(l_neg)
    rw_bg, rl_bg = rank_of(w_bg), rank_of(l_bg)

    heads = sorted(w_neg)
    # 1. Spearman（负组对比 / 背景方向两套分数）
    rho_neg = spearman(np.array([w_neg[h] for h in heads]),
                       np.array([l_neg[h] for h in heads]))
    rho_bg = spearman(np.array([w_bg[h] for h in heads]),
                      np.array([l_bg[h] for h in heads]))
    print(f"[S59] 144 头两方向排序 Spearman：负组对比 ρ={rho_neg:+.3f}；背景方向 ρ={rho_bg:+.3f}")

    # 2. top-k 重合（负组对比为主；背景方向作对照）
    summary = [("spearman", "neg", f"{rho_neg:.4f}", "144 头两方向 score_cont"),
               ("spearman", "bg", f"{rho_bg:.4f}", "144 头两方向背景方向分")]
    for tag, ws, ls in (("neg", w_neg, l_neg), ("bg", w_bg, l_bg)):
        for k in (5, 10, 20):
            a, b = top_set(ws, k), top_set(ls, k)
            inter, union = a & b, a | b
            jac = len(inter) / len(union) if union else 0
            summary.append((f"topk_{tag}", f"k={k}",
                            f"inter={len(inter)};union={len(union)};jaccard={jac:.3f}",
                            "共有=" + str(sorted(inter)) if inter else "无共有"))
            print(f"  {tag} k={k}: 交集 {len(inter)} / 并集 {len(union)} / Jaccard {jac:.3f}"
                  + (f" | 共有 {sorted(inter)}" if inter else ""))

    # 3. 三类归属（各方向 top-10）
    w10, l10 = top_set(w_neg, 10), top_set(l_neg, 10)
    both = w10 & l10
    w_only, l_only = w10 - l10, l10 - w10
    summary.append(("membership_neg", "top-10",
                    f"both={len(both)};water_only={len(w_only)};land_only={len(l_only)}",
                    f"both={sorted(both)}"))
    print(f"[S59] top-10 三类：共有 {len(both)} / 只水面 {len(w_only)} / 只陆地 {len(l_only)}"
          f"；共有头 {sorted(both)}")

    # 4. 与同权重的 P_S^LTC 对照（拆分后多出/少了哪些）
    ltc = set(ltc_heads)
    w3, l3 = top_set(w_neg, 3), top_set(l_neg, 3)
    split_union = w3 | l3
    more = sorted(split_union - ltc)
    less = sorted(ltc - split_union)
    summary.append(("ltc_compare", "top-3+top-3",
                    f"多出={more};少了={less}", f"LTC={sorted(ltc)}"))
    print(f"[S59] 与 {WEIGHT_LABEL[weight]} P_S^LTC 对照：拆分并集多出 {more}；少了 {less}")

    # 5. 每头归属表
    rows = []
    for h in heads:
        in_w10, in_l10 = h in w10, h in l10
        membership = ("both" if in_w10 and in_l10 else
                      "water_only" if in_w10 else
                      "land_only" if in_l10 else "neither")
        rows.append({
            "layer": h[0], "head": h[1],
            "score_water": f"{w_neg[h]:.6f}", "score_land": f"{l_neg[h]:.6f}",
            "rank_water": rw[h], "rank_land": rl[h],
            "score_bg_water": f"{w_bg[h]:.6f}", "score_bg_land": f"{l_bg[h]:.6f}",
            "rank_bg_water": rw_bg[h], "rank_bg_land": rl_bg[h],
            "in_water_top10": int(in_w10), "in_land_top10": int(in_l10),
            "membership_top10": membership,
            "in_ltc": int(h in ltc),
        })
    rows.sort(key=lambda r: (r["rank_water"], r["rank_land"]))
    with open(CSV_DIR / f"head_overlap{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(CSV_DIR / f"head_overlap_summary{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "key", "value", "detail"])
        w.writerows(summary)
    print(f"\n已写 head_overlap.csv（{len(rows)} 行）与 head_overlap_summary.csv")

    # 6. 图
    plot_layers(w10, l10, OUT_FIG / f"head_overlap_layers{suffix}.png")
    plot_map(w10, l10, OUT_FIG / f"head_overlap_map{suffix}.png")
    print("图：", OUT_FIG / f"head_overlap_layers{suffix}.png", "|", OUT_FIG / f"head_overlap_map{suffix}.png")

    # 7. 结论（手册要回答“共用还是各用各的”）
    print("\n结论：")
    if len(both) <= 2:
        print("  两条捷径基本“各用各的头”：top-10 交集只有 "
              f"{len(both)} 个（{sorted(both)}），Jaccard 低。")
    else:
        print(f"  两条捷径有 {len(both)} 个共用头（Jaccard 见上）。")
    print("  口径：Jaccard 低 → 并集按 max/分层配额（交替）截 k，不用算术平均；"
          "三组 γ 取同一值（见 W10 脚本）。")


if __name__ == "__main__":
    main()
