# -*- coding: utf-8 -*-
"""56_head_metric_overlap.py —— 负组对比分 vs 背景方向分的选头重合表

在 PyCharm 里：右键本文件 → Run '56_head_metric_overlap'。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe（只读 CSV，不加载模型）。

【做什么】
    读取 train split 上两套选头分数（LAION 权重）：
        score_cont : head_scores_{water,land}_laion.csv     负组对比分（连续版）
        score_dir  : head_scores_bg_{water,land}_laion.csv  背景方向分
    对水面 / 陆地 / 并集三个集合，计算 top-k 的交集、Jaccard、以及 144 头的
    Spearman 秩相关，输出 CSV + markdown。

【口径】
    - 只用于 train 选头；不碰 val/test。
    - 并集规则与 47/51 一致：两方向 top-k 交替取、去重、截到 k。
    - score_dir 的列名是 `score`；score_cont 的列名是 `score_cont`。

【输出】
    code/results/csv/head_metric_overlap_laion.csv
    paper/00_开题/选头指标重合_2026-12-07.md
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
OUT_CSV = CSV / "head_metric_overlap_laion.csv"
OUT_MD = ROOT / "paper" / "00_开题" / "选头指标重合_2026-12-07.md"

CONT_FILES = {
    "water": "head_scores_water_laion.csv",
    "land": "head_scores_land_laion.csv",
}
DIR_FILES = {
    "water": "head_scores_bg_water_laion.csv",
    "land": "head_scores_bg_land_laion.csv",
}


def load(name, field):
    """读 CSV，返回 {(layer, head): score}。"""
    with open(CSV / name, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {(int(r["layer"]), int(r["head"])): float(r[field]) for r in rows}


def top(scores, k):
    """按分数降序取前 k 个头。"""
    return [h for h, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]


def union_top(cont_w, cont_l, k):
    """两方向 top-k 交替取、去重、截到 k（与 47/51 一致）。"""
    w, l = top(cont_w, k), top(cont_l, k)
    u = []
    for i in range(k):
        for x in (w, l):
            if i < len(x) and x[i] not in u:
                u.append(x[i])
    return u[:k]


def overlap(a, b):
    sa, sb = set(a), set(b)
    inter = sa & sb
    uni = sa | sb
    return sorted(inter), len(inter), (len(inter) / len(uni) if uni else 0.0)


def spearman(x, y):
    """手写 Spearman 秩相关，避免依赖 scipy。"""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def fmt(heads):
    return " / ".join(f"L{l}H{h}" for l, h in heads)


def main():
    cont = {d: load(f, "score_cont") for d, f in CONT_FILES.items()}
    dire = {d: load(f, "score") for d, f in DIR_FILES.items()}

    print("=" * 72)
    print("负组对比分（score_cont） vs 背景方向分（score_dir），train，LAION")
    print("=" * 72)
    print(f"读入：{CONT_FILES} + {DIR_FILES}")

    rows = []
    for d in ("water", "land"):
        for k in (1, 3, 5, 10):
            c, s = top(cont[d], k), top(dire[d], k)
            inter, n, jac = overlap(c, s)
            rows.append({
                "direction": d, "k": k,
                "cont_heads": fmt(c), "dir_heads": fmt(s),
                "intersection": fmt(inter), "n_inter": n, "jaccard": round(jac, 6),
                "spearman_144": "",
            })
            print(f"[{d}] k={k:2d} 交集 {n}/{k}  Jaccard={jac:.3f}  "
                  f"交集={fmt(inter) or '无'}")

    for k in (3, 5):
        c = union_top(cont["water"], cont["land"], k)
        s = union_top(dire["water"], dire["land"], k)
        inter, n, jac = overlap(c, s)
        rows.append({
            "direction": "union", "k": k,
            "cont_heads": fmt(c), "dir_heads": fmt(s),
            "intersection": fmt(inter), "n_inter": n, "jaccard": round(jac, 6),
            "spearman_144": "",
        })
        print(f"[union] k={k} 交集 {n}/{k}  Jaccard={jac:.3f}  "
              f"cont={fmt(c)}  dir={fmt(s)}")

    keys_w = sorted(cont["water"])
    rho_w = spearman([cont["water"][k] for k in keys_w],
                     [dire["water"][k] for k in keys_w])
    keys_l = sorted(cont["land"])
    rho_l = spearman([cont["land"][k] for k in keys_l],
                     [dire["land"][k] for k in keys_l])
    print(f"\n144 头 Spearman：water rho={rho_w:.4f}  land rho={rho_l:.4f}")

    # ---- 写 CSV ----
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nCSV -> {OUT_CSV}")

    # ---- 写 markdown ----
    L = []
    L.append("# 选头指标重合：负组对比分 vs 背景方向分")
    L.append("")
    L.append("> 日期：2026-12-07 ｜ 权重：LAION `laion2b_s34b_b88k` ｜ split：train 选头")
    L.append("> 口径：`score_cont` = mean(diff|判错) − mean(diff|判对)；"
             "`score_dir` = mean<c,u_bg> − mean<c,u_fg>。两套分数都在 train 上算，未碰 val/test。")
    L.append("")
    L.append("## 1. 方向内 top-k 重合")
    L.append("")
    L.append("| 方向 | k | 负组对比 top-k | 方向分 top-k | 交集 | 交集数 | Jaccard |")
    L.append("|---|---:|---|---|---|---:|---:|")
    for r in rows:
        if r["direction"] in ("water", "land"):
            L.append(f"| {r['direction']} | {r['k']} | {r['cont_heads']} | "
                     f"{r['dir_heads']} | {r['intersection'] or '无'} | "
                     f"{r['n_inter']}/{r['k']} | {r['jaccard']:.3f} |")
    L.append("")
    L.append("## 2. 并集 top-k 重合")
    L.append("")
    L.append("| 集合 | k | 负组对比并集 | 方向分并集 | 交集 | 交集数 | Jaccard |")
    L.append("|---|---:|---|---|---|---:|---:|")
    for r in rows:
        if r["direction"] == "union":
            L.append(f"| union | {r['k']} | {r['cont_heads']} | {r['dir_heads']} | "
                     f"{r['intersection'] or '无'} | {r['n_inter']}/{r['k']} | "
                     f"{r['jaccard']:.3f} |")
    L.append("")
    L.append("## 3. 逐头对照（k=5）")
    L.append("")
    for d, cn in (("water", "水面"), ("land", "陆地")):
        c5, s5 = top(cont[d], 5), top(dire[d], 5)
        L.append(f"### {cn}方向")
        L.append("")
        L.append("| 排名 | 负组对比头 | score_cont | 方向分头 | score_dir |")
        L.append("|---:|---|---:|---|---:|")
        for i in range(5):
            L.append(f"| {i+1} | L{c5[i][0]}H{c5[i][1]} | {cont[d][c5[i]]:+.6f} | "
                     f"L{s5[i][0]}H{s5[i][1]} | {dire[d][s5[i]]:+.6f} |")
        L.append("")
    L.append("## 4. 144 头秩相关")
    L.append("")
    L.append(f"- 水面方向：Spearman ρ = **{rho_w:.4f}**")
    L.append(f"- 陆地方向：Spearman ρ = **{rho_l:.4f}**")
    L.append("")
    L.append("## 5. 读法")
    L.append("")
    L.append("- 水面方向两套指标在 k=3 有 2 个重合（L10H10、L11H6），但 top-1 不同："
             "负组对比选 L11H3，方向分选 L11H6。")
    L.append("- 陆地方向 k=3 **完全无重合**（0/3），144 头 Spearman 仅 0.054，"
             "说明两套指标在陆地捷径上几乎不相关。")
    L.append("- 并集 k=3 只有 L10H10 一个重合，Jaccard=0.200；"
             "负组对比并集 = L11H3/L11H2/L10H10，方向分并集 = L11H6/L0H10/L10H10。")
    L.append("- 因此 `cont` 对照臂不是重复实验：它换的是选头指标，"
             "能回答“收益来自选头指标还是抑制操作”。")
    L.append("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"MD  -> {OUT_MD}")


if __name__ == "__main__":
    main()
