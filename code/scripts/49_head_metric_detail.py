# -*- coding: utf-8 -*-
"""49_head_metric_detail.py —— 选头指标的逐头计算明细与可视化

在 PyCharm 里：右键本文件 → Run '49_head_metric_detail'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（需要 matplotlib；不需要 torch）。

【回答的问题】
    当前实验选头用的到底是什么指标？每个被选中的头，这个指标的
    输入项、中间量和最终得分分别是多少？

【数据来源】只读，不重跑模型：
    code/results/csv/head_scores_bg_water_laion.csv
    code/results/csv/head_scores_bg_land_laion.csv
    code/results/csv/head_scores_water_laion.csv
    code/results/csv/head_scores_land_laion.csv

【两个指标族】
    1) 背景方向分（TextSpan 口径，项目并集/水面/陆地头集合的选头依据）：
           score = mean_i <c_{i,l,h}, u_bg - u_fg>
                 = mean_i <c_{i,l,h}, u_bg> - mean_i <c_{i,l,h}, u_fg>
       CSV 的 score_dir_only 存的是第一项，因此第二项 = score_dir_only - score。
    2) 负组对比分（LTC 口径，用于捷径头定位/诊断）：
           score_cont = mean(diff | 判错) - mean(diff | 判对)
           score_ltc  = 判错子集 rank-first 占比 - 判对子集占比
       diff = 头对「预测类」减「other 类」的 logit 贡献。

【输出】
    code/results/csv/head_metric_detail_laion.csv   逐头明细（长表）
    code/results/figures/w7/head_metric_detail_laion.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
OUT_CSV = CSV / "head_metric_detail_laion.csv"
OUT_PNG = ROOT / "code" / "results" / "figures" / "w7" / "head_metric_detail_laion.png"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

# 当前实验用到的 6 个唯一头（水面 3 + 陆地 3，并集去重后 3 个，LTC 另 3 个）
HEADS = [(11, 6), (10, 10), (4, 2), (0, 10), (0, 2), (11, 3)]
LABELS = [f"L{l}H{h}" for l, h in HEADS]

# 各集合（用于在图上标记）
WATER_SET = {(11, 6), (10, 10), (4, 2)}
LAND_SET = {(0, 10), (11, 6), (0, 2)}
UNION_SET = {(11, 6), (0, 10), (10, 10)}
LTC_SET = {(10, 10), (11, 3), (11, 6)}

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#8a8a8a"
GREEN = "#2e8b57"


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f4(x):
    return f"{float(x):+.6f}"


def main():
    bg = {
        "water": {(int(r["layer"]), int(r["head"])): r
                  for r in read_csv("head_scores_bg_water_laion.csv")},
        "land": {(int(r["layer"]), int(r["head"])): r
                 for r in read_csv("head_scores_bg_land_laion.csv")},
    }
    neg = {
        "water": {(int(r["layer"]), int(r["head"])): r
                  for r in read_csv("head_scores_water_laion.csv")},
        "land": {(int(r["layer"]), int(r["head"])): r
                 for r in read_csv("head_scores_land_laion.csv")
                 if r.get("group") == "1"},
    }

    # ---------- 逐头整理 ----------
    rows = []
    detail = {}
    for key in HEADS:
        label = f"L{key[0]}H{key[1]}"
        d = {"label": label, "sets": []}
        if key in WATER_SET:
            d["sets"].append("水面")
        if key in LAND_SET:
            d["sets"].append("陆地")
        if key in UNION_SET:
            d["sets"].append("并集")
        if key in LTC_SET:
            d["sets"].append("LTC")
        detail[key] = d

        for direction in ("water", "land"):
            r = bg[direction][key]
            s = float(r["score"])
            only = float(r["score_dir_only"])
            fg = only - s                    # <c, u_fg> = <c, u_bg> - score
            d[f"bg_{direction}"] = {
                "n": int(r["n"]), "bg_proj": only, "fg_proj": fg,
                "score": s, "rank": int(r["rank"]),
            }
            rows.append({
                "head": label, "metric": "bg_direction", "direction": direction,
                "n": r["n"], "input_bg_proj": f"{only:.9f}",
                "input_fg_proj": f"{fg:.9f}", "score": f"{s:.9f}",
                "rank": r["rank"],
                "extra": f"u_{direction} - u_fg；mean over negative group",
            })

            q = neg[direction][key]
            sc = float(q["score_cont"])
            d[f"neg_{direction}"] = {
                "n_wrong": int(q["n_wrong"]), "n_correct": int(q["n_correct"]),
                "mean_wrong": float(q["mean_diff_wrong"]),
                "mean_correct": float(q["mean_diff_correct"]),
                "score_cont": sc, "rank_cont": int(q["rank_cont"]),
                "count_wrong": float(q["count_wrong"]),
                "count_correct": float(q["count_correct"]),
                "score_ltc": float(q["score_ltc"]),
                "rank_ltc": int(q["rank_ltc"]),
            }
            rows.append({
                "head": label, "metric": "neg_contrast", "direction": direction,
                "n": f"{q['n_wrong']}+{q['n_correct']}",
                "input_bg_proj": q["mean_diff_wrong"],
                "input_fg_proj": q["mean_diff_correct"],
                "score": f"{sc:.9f}", "rank": q["rank_cont"],
                "extra": (f"score_ltc={float(q['score_ltc']):+.6f}；"
                          f"w-c={float(q['count_wrong']):.6f}-"
                          f"{float(q['count_correct']):.6f}"),
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("CSV ->", OUT_CSV.relative_to(ROOT))

    # ---------- 控制台明细 ----------
    print("\n=== 背景方向分（选头依据） ===")
    print(f"{'head':>7} {'集合':<8} {'n':>4} {'<c,u_bg>':>11} {'<c,u_fg>':>11} "
          f"{'score':>11} {'rank':>5}")
    for key in HEADS:
        d = detail[key]
        for direction in ("water", "land"):
            v = d[f"bg_{direction}"]
            print(f"{d['label']:>7} {'/'.join(d['sets']) or '-':<8} {v['n']:>4} "
                  f"{v['bg_proj']:>+11.6f} {v['fg_proj']:>+11.6f} "
                  f"{v['score']:>+11.6f} {v['rank']:>5}   [{direction}]")

    print("\n=== 负组对比分（LTC 口径） ===")
    print(f"{'head':>7} {'dir':>5} {'nW':>4} {'nC':>4} {'mean_W':>11} "
          f"{'mean_C':>11} {'cont':>11} {'rank':>5} {'w-c':>10} {'LTC':>10}")
    for key in HEADS:
        d = detail[key]
        for direction in ("water", "land"):
            v = d[f"neg_{direction}"]
            print(f"{d['label']:>7} {direction:>5} {v['n_wrong']:>4} "
                  f"{v['n_correct']:>4} {v['mean_wrong']:>+11.6f} "
                  f"{v['mean_correct']:>+11.6f} {v['score_cont']:>+11.6f} "
                  f"{v['rank_cont']:>5} "
                  f"{v['count_wrong'] - v['count_correct']:>+10.6f} "
                  f"{v['score_ltc']:>+10.6f}")

    # ---------- 图：2×2 ----------
    x = np.arange(len(HEADS))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6))

    for ax, direction, title in ((axes[0, 0], "water", "水面方向（负组 landbird_on_water）"),
                                 (axes[0, 1], "land", "陆地方向（负组 waterbird_on_land）")):
        bgp = [detail[k][f"bg_{direction}"]["bg_proj"] for k in HEADS]
        fgp = [detail[k][f"bg_{direction}"]["fg_proj"] for k in HEADS]
        sc = [detail[k][f"bg_{direction}"]["score"] for k in HEADS]
        w = 0.36
        b1 = ax.bar(x - w / 2, bgp, w, color=BLUE, label="<c, u_bg>")
        b2 = ax.bar(x + w / 2, fgp, w, color=GRAY, label="<c, u_fg>")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (0.00025 if h >= 0 else -0.00025),
                        f"{h:+.4f}", ha="center",
                        va="bottom" if h >= 0 else "top", fontsize=6.5)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\ns={s:+.4f}" for lab, s in zip(LABELS, sc)],
                           fontsize=8.2)
        lo = min(min(bgp), min(fgp), 0.0)
        hi = max(max(bgp), max(fgp), 0.0)
        pad = 0.18 * (hi - lo) if hi > lo else 0.001
        ax.set_ylim(lo - 0.10 * (hi - lo), hi + pad)
        ax.set_ylabel("平均投影值", fontsize=9)
        ax.set_title(title + f"（n={detail[HEADS[0]][f'bg_{direction}']['n']}）",
                     fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, loc="upper right")

    for ax, direction, title in ((axes[1, 0], "water", "水面负组：判错 vs 判对均值"),
                                 (axes[1, 1], "land", "陆地负组：判错 vs 判对均值")):
        mw = [detail[k][f"neg_{direction}"]["mean_wrong"] for k in HEADS]
        mc = [detail[k][f"neg_{direction}"]["mean_correct"] for k in HEADS]
        sc = [detail[k][f"neg_{direction}"]["score_cont"] for k in HEADS]
        w = 0.36
        b1 = ax.bar(x - w / 2, mw, w, color=ORANGE, label="mean(diff | 判错)")
        b2 = ax.bar(x + w / 2, mc, w, color=GRAY, label="mean(diff | 判对)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (0.00015 if h >= 0 else -0.00015),
                        f"{h:+.4f}", ha="center",
                        va="bottom" if h >= 0 else "top", fontsize=6.5)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lab}\nσ={s:+.4f}" for lab, s in zip(LABELS, sc)],
                           fontsize=8.2)
        lo = min(min(mw), min(mc), 0.0)
        hi = max(max(mw), max(mc), 0.0)
        pad = 0.18 * (hi - lo) if hi > lo else 0.001
        ax.set_ylim(lo - 0.10 * (hi - lo), hi + pad)
        ax.set_ylabel("logit 贡献差 diff", fontsize=9)
        ax.set_title(title + "（σ = 判错均值 − 判对均值）", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("6 个被选头的两项指标逐头明细（LAION ViT-B/16，train 选头）", fontsize=13)
    fig.text(0.01, 0.01,
             "上排：背景方向分 score = <c,u_bg> − <c,u_fg>（x 轴第二行，项目并集/水面/陆地集合的选头依据）；"
             "下排：LTC 连续对比分 σ = mean(diff|判错) − mean(diff|判对)（诊断/对照）。",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)
    print("\nPNG ->", OUT_PNG.relative_to(ROOT))


if __name__ == "__main__":
    main()
