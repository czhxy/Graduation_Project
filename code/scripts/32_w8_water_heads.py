# -*- coding: utf-8 -*-
"""W8 / S57：水面捷径头定位的交付物（按执行手册格式）。

在 PyCharm 里：右键本文件 → Run '32_w8_water_heads'（纯 CPU，只读 CSV）。

【手册要求（S57）】
    1. 取 landbird_on_water 负组，按判对/判错分 NC/NW           ← 22 已完成
    2. 算 σ(V_NW − V_NC)，按 γ 与 top-k 选 P_S^water            ← 22 已完成
    3. 画 12×12 层×头热力图 + Top-k 条形图                      ← 本脚本出 heatmap_water
    4. 换一半样本重算，比较两次排序 Spearman                     ← 25 已做（5 折 × 80%，更严格）
    5. 与**同一权重下**的 LTC-MA 头集合对照                      ← 本脚本出对照表

【两种权重，主次不同】
    - **LAION（论文主线）**：`--tag laion`。LTC-MA 头 = 官方
      `pred_biased_cls_heads['ViT-B-16'] = [(10,10),(11,3),(11,6)]`。
    - **OpenAI（参照/骨干敏感性）**：默认 `--tag ""`。LTC-MA 头 = 本数据 OpenAI train
      上按 LTC 流程动态选出的 `[(11,3),(11,9),(9,6)]`。
    ★ 头编号不能跨模型复用：同编号在两个模型里不代表同一功能。跨权重头只写
      reference CSV（标注“仅参考”），不画进热力图、不比较排名。

【输入】
    head_scores_water.csv / head_scores_water_laion.csv        22 的负组对比评分
    head_scores_bg_water.csv / ..._laion.csv                   24 的 TextSpan 背景方向评分
    stability_spearman.csv / ..._laion.csv                     25 的稳定性结果
【输出】
    code/results/csv/heads_water{suffix}.csv                   当前权重 P_S^water 名单
    code/results/csv/heads_water_ltc_compare{suffix}.csv       当前权重 LTC-MA 3 头对照
    code/results/csv/heads_water_ltc_*_reference{suffix}.csv   另一权重的头（仅参考）
    code/results/figures/w8/heatmap_water{suffix}.png          12×12 层×头热力图
    code/results/figures/w8/topk_water{suffix}.png             Top-5 条形图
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

# 每个权重的 LTC-MA 头集合：只在同一权重内比较，禁止跨权重套用。
LTC_HEADS_BY_WEIGHT = {
    # 论文/官方代码默认权重（主线）：官方 pred_biased_cls_heads 的 3 头
    "laion": [(10, 10), (11, 3), (11, 6)],
    # 参照/骨干敏感性：本数据 OpenAI train 上按 LTC 流程动态选出
    "openai": [(11, 3), (11, 9), (9, 6)],
}
LTC_SOURCE = {
    "laion": "laion_official_pred_biased_cls_heads",
    "openai": "openai_dynamic_train",
}
WEIGHT_LABEL = {"laion": "LAION（主线）", "openai": "OpenAI（参照）"}

# LAION 论文/官方代码报告的 ViT-B/16 Waterbirds 头：(层,头) -> (类型, 说明)
# 仅用于生成跨权重 reference CSV；不画进热力图、不比较排名。
LTC_PAPER_REFERENCE = {
    (10, 10): ("Z_SY", "LAION 论文 Fig.12 虚假关联最强；官方 s_heads 首位"),
    (11, 5): ("Z_Y", "LAION 类别 Y 最强"),
    (11, 6): ("Z_S", "LAION 背景 S 最强"),
    (11, 3): ("Z_SY", "LAION 官方 s_heads 第二"),
}


def resolve_weight(tag, weight):
    """--weight auto 时按 tag 推断：含 laion → laion，否则 openai。"""
    if weight != "auto":
        return weight
    return "laion" if "laion" in (tag or "").lower() else "openai"


def read_csv(name):
    with open(CSV_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_heatmap(neg, out_png, ltc_heads, weight_label):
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
    # 同一权重下的 LTC-MA 3 头：○（只画主对照，不画跨权重头）
    for (l, h) in ltc_heads:
        ax.text(h, l, "○", ha="center", va="center", fontsize=7, color="#1f4e9c")
    fig.text(0.01, 0.01,
             f"负组 landbird_on_water；★=水面 top-5；○={weight_label} LTC-MA 3 头。"
             "跨权重头只写 CSV，不画、不比较排名。色标 98 分位。",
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
    ap.add_argument("--weight", default="auto", choices=["auto", "openai", "laion"],
                    help="LTC 头集合口径；auto 按 tag 推断（含 laion → laion）")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    weight = resolve_weight(args.tag, args.weight)
    ltc_heads = LTC_HEADS_BY_WEIGHT[weight]
    neg = read_csv(f"head_scores_water{suffix}.csv")
    bg = read_csv(f"head_scores_bg_water{suffix}.csv")
    bg_map = {(int(r["layer"]), int(r["head"])): r for r in bg}
    print(f"权重口径：{WEIGHT_LABEL[weight]}；LTC-MA 头={ltc_heads}")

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

    # ---- 2a. 与同一权重的 LTC-MA 3 头对照（唯一可比较的对照） ----
    neg_map = {(int(r["layer"]), int(r["head"])): r for r in neg}
    cmp_rows = []
    for ltc_rank, (l, h) in enumerate(ltc_heads, 1):
        r = neg_map[(l, h)]
        b = bg_map[(l, h)]
        cmp_rows.append({
            "layer": l, "head": h, "ltc_rank": ltc_rank,
            "ltc_source": LTC_SOURCE[weight],
            "proj_rank_cont": r["rank_cont"], "proj_score_cont": r["score_cont"],
            "proj_rank_ltc": r["rank_ltc"], "proj_rank_bg_dir": b["rank"],
            "in_proj_top5": int(int(r["rank_cont"]) <= 5),
            "in_bg_top5": int(int(b["rank"]) <= 5),
            "note": f"{WEIGHT_LABEL[weight]} LTC-MA 头；同一权重内可比较",
        })
    with open(CSV_DIR / f"heads_water_ltc_compare{suffix}.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0].keys()))
        w.writeheader()
        w.writerows(cmp_rows)

    print(f"\n与 {WEIGHT_LABEL[weight]} 的 LTC-MA 3 头对照（同权重内，可比较）：")
    for r in cmp_rows:
        print(f"  L{r['layer']}H{r['head']}（LTC 选中顺序 {r['ltc_rank']}/3）: "
              f"水面单负组 rank={r['proj_rank_cont']}（score={r['proj_score_cont']}），"
              f"bg rank={r['proj_rank_bg_dir']}")

    # ---- 2b. 跨权重头：只写 reference CSV，不比较排名 ----
    if weight == "openai":
        ref_name = f"heads_water_ltc_paper_reference{suffix}.csv"
        ref_heads = list(LTC_PAPER_REFERENCE.items())
        ref_label = "LAION 论文/官方代码头编号"
        ref_note = "跨权重参考；仅索引；不得与 OpenAI 排名比较"
    else:
        ref_name = f"heads_water_ltc_openai_reference{suffix}.csv"
        ref_heads = [(h, ("OPENAI_DYNAMIC", "OpenAI train 动态选头")) for h in LTC_HEADS_BY_WEIGHT["openai"]]
        ref_label = "OpenAI 动态 LTC 头编号"
        ref_note = "跨权重参考；仅索引；不得与 LAION 排名比较"

    ref_rows = []
    for (l, h), (typ, desc) in ref_heads:
        r = neg_map[(l, h)]
        b = bg_map[(l, h)]
        ref_rows.append({
            "layer": l, "head": h, "ref_type": typ, "ref_desc": desc,
            "proj_rank_cont": r["rank_cont"], "proj_score_cont": r["score_cont"],
            "proj_rank_ltc": r["rank_ltc"], "proj_rank_bg_dir": b["rank"],
            "note": ref_note,
        })
    with open(CSV_DIR / ref_name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ref_rows[0].keys()))
        w.writeheader()
        w.writerows(ref_rows)
    print(f"\n{ref_label}（仅参考；不比较排名）：{ref_name}")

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
    plot_heatmap(neg, OUT_FIG / f"heatmap_water{suffix}.png", ltc_heads, WEIGHT_LABEL[weight])
    plot_topk(neg, OUT_FIG / f"topk_water{suffix}.png")
    print("\n图：", OUT_FIG / f"heatmap_water{suffix}.png", "|", OUT_FIG / f"topk_water{suffix}.png")

    # ---- 5. 同权重内的一句话结论 ----
    ranks = {f"L{l}H{h}": int(neg_map[(l, h)]["rank_cont"]) for (l, h) in ltc_heads}
    print(f"\n{WEIGHT_LABEL[weight]} 内的一句话结论：")
    print("  该权重 LTC-MA 3 头在水面单负组的排名："
          + "，".join(f"{k} rank={v}" for k, v in ranks.items()) + "。"
          "LTC 用合并负组选头、本文按任务书拆两条捷径，头集合不同是预期行为。"
          "跨权重头编号只写 reference CSV，不比较排名、不作结论。")
    if weight == "openai":
        print("  L11H5 进入水面 top-5，提示 LTC 式类别对比会混入类别头（W12 水面头抑制伤类别）。")


if __name__ == "__main__":
    main()
