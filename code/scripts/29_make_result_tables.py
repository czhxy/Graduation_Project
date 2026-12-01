# -*- coding: utf-8 -*-
"""把 results/csv 里的关键结果生成论文/开题用表格（Markdown + LaTeX）。

在 PyCharm 里：右键本文件 → Run '29_make_result_tables'（默认生成 LAION 主表）。

用法：
    python code/scripts/29_make_result_tables.py                 # 默认 LAION 主表
    python code/scripts/29_make_result_tables.py --tag laion     # 同上
    python code/scripts/29_make_result_tables.py --tag openai    # 生成 OpenAI k=2 对照表
    python code/scripts/29_make_result_tables.py --tag all       # 两套都生成

【LAION 主表口径（默认，--tag laion）】
    权重：LAION laion2b_s34b_b88k
    主操作：LTC 官方 PRS 实现 —— MA（ablate→均值）+ KI（rs_ortho, accept_no=2）
    数据源：shortcut_sets_{val,test}_laion_maki.csv（方案B，全组统一 MA+KI）
    输出：
        paper/03_图表/tables/table_main_results.{md,tex}      主表：union vs LTC（同 k=3）
        paper/03_图表/tables/table_main_results_ma_only.{md,tex}  MA-only 参考表
        paper/03_图表/tables/table_selected_heads.{md,tex}    两条捷径选出的头
        paper/03_图表/tables/table_stability.{md,tex}         排序稳定性
        paper/03_图表/tables/table_swap_intervene.{md,tex}    换景复评（前向 MA，补充诊断）
        paper/03_图表/tables/table_bg_probe.{md,tex}          背景识别 B1/B2（前向 MA，补充诊断）

【OpenAI 对照表（--tag openai）】
    数据源：shortcut_sets_{val,test}.csv 等 OpenAI ViT-B/16、k=2 旧结果
    输出：table_*_openai_k2.{md,tex}，仅作骨干敏感性/预实验对照，不是论文主表。

约定：
    - 数字统一百分比（保留 2 位小数）；随机组报均值±样本标准差；
    - 每个表都注明数据来源 CSV 与 run_id / 口径，保证可溯源；
    - test 只评一次，不在这里重跑任何实验，只读 CSV。
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT_DIR = ROOT / "paper" / "03_图表" / "tables"

# 四组列名 → 论文表头顺序：水鸟·水面 / 水鸟·陆地 / 陆鸟·陆地 / 陆鸟·水面
GROUP_COLS = [
    ("waterbird_on_water", "水鸟·水面"),
    ("waterbird_on_land", "水鸟·陆地"),
    ("landbird_on_land", "陆鸟·陆地"),
    ("landbird_on_water", "陆鸟·水面"),
]

METHOD_CN = {
    "baseline": "baseline（无干预）",
    "water": "水面 top-k",
    "land": "陆地 top-k",
    "union": "并集 union（主方法）",
    "union_alternate": "并集 union（主方法）",
    "ltc": "LTC-3heads（对照）",
    "MA-water": "水面 top-3（仅 MA）",
    "MA-land": "陆地 top-3（仅 MA）",
    "MA-union": "并集 union（仅 MA）",
    "MA-ltc": "LTC-3heads（仅 MA）",
    "MA+KI-water": "水面 top-3 + KI",
    "MA+KI-land": "陆地 top-3 + KI",
    "MA+KI-union": "并集 union + KI（主方法）",
    "MA+KI-ltc": "LTC-3heads + KI（对照）",
}


# ---------------------------------------------------------------- 基础工具
def pct(x, digits=2):
    """0.7932 -> '79.32'"""
    return f"{float(x) * 100:.{digits}f}"


def fmt_pm(vals, digits=2, scale=100.0, sample=True):
    """均值±标准差；vals 为原始比例（0~1）。

    sample=True 用样本标准差（n-1），LAION 主表按此口径；
    sample=False 用总体标准差，仅用于与历史 OpenAI 表保持数字一致。
    """
    vals = list(vals)
    mean = statistics.mean(vals)
    if len(vals) > 1:
        sd = statistics.stdev(vals) if sample else statistics.pstdev(vals)
    else:
        sd = 0.0
    return f"{mean * scale:.{digits}f}±{sd * scale:.{digits}f}"


def read_csv(name):
    with open(CSV_DIR / name, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def heads_str(raw):
    """'[[11, 6], [10, 10], [4, 2]]' -> 'L11H6 / L10H10 / L4H2'

    用 ' / ' 而不是 '|'：竖线会破坏 Markdown 表格的单元格分隔。
    """
    try:
        heads = json.loads(raw)
    except (TypeError, ValueError):
        return "—"
    if not heads:
        return "—"
    return " / ".join(f"L{int(l)}H{int(h)}" for l, h in heads)


def write_table(stem, title, header, rows, note):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md_lines = [f"### {title}", "",
                "| " + " | ".join(header) + " |",
                "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        md_lines.append("| " + " | ".join(str(c) for c in r) + " |")
    md_lines += ["", note]
    (OUT_DIR / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex = [
        "% 需要 ctex / xeCJK 编译",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{title}}}",
        "\\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        tex.append(" & ".join(str(c) for c in r) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (OUT_DIR / f"{stem}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- LAION 主表
def build_laion_main():
    """方案B：全组统一 MA+KI，k=3。union 为主方法，LTC 为对照。"""
    rows_out = []
    for split in ("val", "test"):
        rows = read_csv(f"shortcut_sets_{split}_laion_maki.csv")
        by = {r["method"]: r for r in rows}
        base = by["baseline"]
        rows_out.append(
            [f"baseline·{split}", "—", pct(base["overall"]), pct(base["wga"])]
            + [pct(base[c]) for c, _ in GROUP_COLS])
        for method in ("MA+KI-water", "MA+KI-land", "MA+KI-union", "MA+KI-ltc"):
            r = by[method]
            rows_out.append(
                [f"{METHOD_CN[method]}·{split}", heads_str(r["bias_heads"]),
                 pct(r["overall"]), pct(r["wga"])]
                + [pct(r[c]) for c, _ in GROUP_COLS])
        rands = [by[f"MA+KI-random_seed{i}"] for i in range(3)]
        rows_out.append(
            [f"随机 top-3 + KI·{split}（3 seeds）", "—",
             fmt_pm([float(r["overall"]) for r in rands]),
             fmt_pm([float(r["wga"]) for r in rands])]
            + [fmt_pm([float(r[c]) for r in rands]) for c, _ in GROUP_COLS])

    write_table(
        "table_main_results",
        "LAION 主表：并集 union vs LTC（同 k=3，MA+KI 方案B）",
        ["设置", "抑制头集合", "总体", "WGA"] + [name for _, name in GROUP_COLS],
        rows_out,
        "单位 %。来源：`shortcut_sets_{val,test}_laion_maki.csv`"
        "（run_id `20261201_maki_sets_{val,test}_k3_accept2`）。"
        "所有臂统一 MA+KI：MA 为 LTC 官方 PRS 口径 mean ablation，"
        "KI 统一 `Z_Y=[(11,5),(10,2)]`、`accept_no=2`；k=3 在 val 选定。"
        "随机组 3 seeds 报均值±样本标准差；test 只评一次。"
        "**结论：LTC 的 WGA 最高，union 未胜 LTC；如实保留负结果。**")


def build_laion_ma_only():
    """MA-only 参考表：同 k=3、同头集合，但不加 KI。"""
    rows_out = []
    for split in ("val", "test"):
        rows = read_csv(f"shortcut_sets_{split}_laion_maki.csv")
        by = {r["method"]: r for r in rows}
        base = by["baseline"]
        rows_out.append(
            [f"baseline·{split}", "—", pct(base["overall"]), pct(base["wga"])]
            + [pct(base[c]) for c, _ in GROUP_COLS])
        for method in ("MA-water", "MA-land", "MA-union", "MA-ltc"):
            r = by[method]
            rows_out.append(
                [f"{METHOD_CN[method]}·{split}", heads_str(r["bias_heads"]),
                 pct(r["overall"]), pct(r["wga"])]
                + [pct(r[c]) for c, _ in GROUP_COLS])
        rands = [by[f"MA-random_seed{i}"] for i in range(3)]
        rows_out.append(
            [f"随机 top-3·{split}（3 seeds）", "—",
             fmt_pm([float(r["overall"]) for r in rands]),
             fmt_pm([float(r["wga"]) for r in rands])]
            + [fmt_pm([float(r[c]) for r in rands]) for c, _ in GROUP_COLS])

    write_table(
        "table_main_results_ma_only",
        "LAION 参考表：MA-only（同 k=3，不含 KI）",
        ["设置", "抑制头集合", "总体", "WGA"] + [name for _, name in GROUP_COLS],
        rows_out,
        "单位 %。来源同上。本表是 **PRS 口径 MA-only 参考**，不是最终主表；"
        "最终主表以 MA+KI 为准（`table_main_results`）。"
        "注意：W7–W12 另有一套**前向 hook** MA-only 结果"
        "（`shortcut_sets_*_laion.csv`），与 PRS 口径不等价，二者不可混表。")


def build_laion_selected_heads():
    head_rows = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        rows = read_csv(f"head_scores_bg_{name}_laion.csv")
        rows.sort(key=lambda r: int(r["rank"]))
        for r in rows[:5]:
            head_rows.append([cn, r["rank"], f"L{r['layer']}H{r['head']}",
                              f"{float(r['score']):.5f}"])
    write_table(
        "table_selected_heads",
        "LAION：两条捷径的 Top-5 头（TextSpan 背景方向，train 选头）",
        ["方向", "排名", "头", "背景方向分数"],
        head_rows,
        "来源：`head_scores_bg_water_laion.csv` / `head_scores_bg_land_laion.csv`"
        "（run_id `20261201_background_heads_train_plain_seed42_laion`）。"
        "注意：LAION 下 5 折重采样排序稳定性很低（ρ≈0.19/0.10，见 `table_stability`），"
        "Top-5 具体名次仅供参考。")


def build_laion_stability():
    rows = read_csv("stability_spearman_laion.csv")
    rows = [r for r in rows if "R5_f0.8" in r["run_id"]]
    out = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        sel = [r for r in rows if r["direction"] == name]
        rho = [float(r["spearman_vs_full"]) for r in sel]
        t3 = [float(r["top3_overlap"]) for r in sel]
        t5 = [float(r["top5_overlap"]) for r in sel]
        if rho:
            out.append([cn, fmt_pm(rho, digits=3, scale=1.0),
                        f"{statistics.mean(t3):.1f}/3",
                        f"{statistics.mean(t5):.1f}/5"])
    write_table(
        "table_stability",
        "LAION：选头排序稳定性（5 折 × 80% 重采样，Spearman）",
        ["方向", "ρ（vs 全量，均值±sd）", "top-3 重合", "top-5 重合"],
        out,
        "来源：`stability_spearman_laion.csv`（run_id "
        "`20261201_stability_bg_train_R5_f0.8_seed42_laion`）。"
        "ρ 越接近 1 越稳定；LAION 背景方向分的重采样稳定性明显偏低，论文需如实说明。")


def build_laion_swap():
    rows = read_csv("swap_score_intervene_laion.csv")
    methods = ["baseline", "water", "land", "union", "ltc"]
    out = []
    for split in ("val", "test"):
        for method in methods:
            sel = [r for r in rows if r["split"] == split and r["method"] == method]
            by_dir = {r["direction"]: r for r in sel}
            if "to_water" not in by_dir or "to_land" not in by_dir:
                continue
            tw, tl = by_dir["to_water"], by_dir["to_land"]
            label = {"baseline": "baseline（无干预）",
                     "water": "水面 top-3", "land": "陆地 top-3",
                     "union": "并集 union（主方法）",
                     "ltc": "LTC-3heads（对照）"}[method]
            out.append([
                f"{label}·{split}",
                f"{float(tw['delta_margin']):.4f}", pct(tw["flip_rate"]),
                pct(tw["orig_acc"]), pct(tw["swap_acc"]),
                f"{float(tl['delta_margin']):.4f}", pct(tl["flip_rate"]),
                pct(tl["orig_acc"]), pct(tl["swap_acc"]),
            ])
        # 随机组按 3 seeds 聚合
        rands = [r for r in rows if r["split"] == split
                 and r["method"].startswith("random_seed")]
        rw = [r for r in rands if r["direction"] == "to_water"]
        rl = [r for r in rands if r["direction"] == "to_land"]
        if rw and rl:
            out.append([
                f"随机 top-3·{split}（3 seeds）",
                fmt_pm([float(r["delta_margin"]) for r in rw], digits=4, scale=1.0),
                fmt_pm([float(r["flip_rate"]) for r in rw]),
                fmt_pm([float(r["orig_acc"]) for r in rw]),
                fmt_pm([float(r["swap_acc"]) for r in rw]),
                fmt_pm([float(r["delta_margin"]) for r in rl], digits=4, scale=1.0),
                fmt_pm([float(r["flip_rate"]) for r in rl]),
                fmt_pm([float(r["orig_acc"]) for r in rl]),
                fmt_pm([float(r["swap_acc"]) for r in rl]),
            ])
    write_table(
        "table_swap_intervene",
        "LAION 换景复评（k=3，前向 mean ablation，补充诊断）",
        ["设置", "to_water Δ", "翻转率", "原图 acc", "换景 acc",
         "to_land Δ", "翻转率", "原图 acc", "换景 acc"],
        out,
        "Δ = 原图 margin − 换景 margin（越大=换景掉分越多）；翻转率=换景后判成背景一致类别。"
        "来源：`swap_score_intervene_laion.csv`。**本表是前向 hook mean ablation 的补充诊断，"
        "不是 PRS 主表口径**；每方向 40 张，test 只评一次。")


def build_laion_bg():
    rows = read_csv("bg_probe_intervene_laion.csv")
    methods = ["baseline", "water", "land", "union", "ltc"]
    out = []
    for split in ("val", "test"):
        for method in methods:
            sel = [r for r in rows if r["split"] == split and r["method"] == method]
            if not sel:
                continue
            by_set = {r["set_name"]: r for r in sel}
            b1 = next((v for k, v in by_set.items() if k.startswith("B1")), None)
            b2 = next((v for k, v in by_set.items() if k.startswith("B2")), None)
            if not b1 or not b2:
                continue
            label = {"baseline": "baseline（无干预）",
                     "water": "水面 top-3", "land": "陆地 top-3",
                     "union": "并集 union（主方法）",
                     "ltc": "LTC-3heads（对照）"}[method]
            out.append([
                f"{label}·{split}",
                pct(b1["bg_acc"]), pct(b1["acc_water_bg"]), pct(b1["acc_land_bg"]),
                pct(b2["bg_acc"]), pct(b2["acc_water_bg"]), pct(b2["acc_land_bg"]),
            ])
        rw = [r for r in rows if r["split"] == split
              and r["method"].startswith("random_seed") and r["set_name"].startswith("B1")]
        rl = [r for r in rows if r["split"] == split
              and r["method"].startswith("random_seed") and r["set_name"].startswith("B2")]
        if rw and rl:
            out.append([
                f"随机 top-3·{split}（3 seeds）",
                fmt_pm([float(r["bg_acc"]) for r in rw]),
                fmt_pm([float(r["acc_water_bg"]) for r in rw]),
                fmt_pm([float(r["acc_land_bg"]) for r in rw]),
                fmt_pm([float(r["bg_acc"]) for r in rl]),
                fmt_pm([float(r["acc_water_bg"]) for r in rl]),
                fmt_pm([float(r["acc_land_bg"]) for r in rl]),
            ])
    write_table(
        "table_bg_probe",
        "LAION 背景识别复评（B1 原图 / B2 去前景，前向 mean ablation）",
        ["设置", "B1 背景 acc", "B1 水面", "B1 陆地",
         "B2 背景 acc", "B2 水面", "B2 陆地"],
        out,
        "来源：`bg_probe_intervene_laion.csv`。B1=原图，B2=去前景背景图；"
        "**前向 hook mean ablation 的补充诊断，不是 PRS 主表口径**。"
        "B3 独立场景需导师提供数据，未纳入本表。")


# ---------------------------------------------------------------- OpenAI 对照表
def build_openai():
    """OpenAI ViT-B/16、k=2 旧结果，仅作对照；输出统一带 _openai_k2 后缀。"""
    suffix = "_openai_k2"
    main_rows = []
    for split, fname in (("val", "shortcut_sets_val.csv"),
                         ("test", "shortcut_sets_test.csv")):
        b = read_csv(f"baseline_{split}.csv")[0]
        main_rows.append([f"baseline·{split}", pct(b["overall_acc"]), pct(b["wga"]),
                          pct(b["acc_waterbird_on_water"]),
                          pct(b["acc_waterbird_on_land"]),
                          pct(b["acc_landbird_on_land"]),
                          pct(b["acc_landbird_on_water"])])
        rows = [r for r in read_csv(fname)
                if "_bg_score_" in r["run_id"] and r["k_requested"] == "2"]
        for method in ("water", "land", "union_alternate", "ltc"):
            hit = [r for r in rows if r["method"] == method]
            if not hit:
                continue
            r = hit[0]
            main_rows.append([f"{METHOD_CN[method]}·{split}",
                              pct(r["overall"]), pct(r["wga"]),
                              pct(r["g0"]), pct(r["g1"]), pct(r["g2"]), pct(r["g3"])])
        rand = [r for r in rows if r["method"].startswith("random")]
        if rand:
            main_rows.append([
                f"随机 top-2·{split}（3 seeds，均值±sd）",
                fmt_pm([float(x["overall"]) for x in rand], sample=False),
                fmt_pm([float(x["wga"]) for x in rand], sample=False),
                "—", "—", "—", "—"])
    write_table(
        "table_main_results" + suffix,
        "OpenAI 对照表：两条捷径同 k 对比（k=2，前向 mean ablation）",
        ["设置", "总体", "WGA", "水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"],
        main_rows,
        "单位 %。来源：`shortcut_sets_val.csv` / `shortcut_sets_test.csv`（k_requested=2）。"
        "**OpenAI ViT-B/16 参照，不是 LAION 主表**；k=2 时并集与 LTC 为同一集合 "
        "{L11H3,L11H9}；test 只评一次。")

    # 换景复评
    swap_rows = []
    for split in ("val", "test"):
        rows = [r for r in read_csv("swap_score_intervene.csv")
                if r["split"] == split and (r["method"] == "baseline" or r["k"] == "2")]
        by_method = {}
        for r in rows:
            by_method.setdefault(r["method"], {})[r["direction"]] = r
        for method in ("baseline", "water", "land", "union", "ltc",
                       "random_seed0", "random_seed1", "random_seed2"):
            if method not in by_method:
                continue
            tw = by_method[method].get("to_water")
            tl = by_method[method].get("to_land")
            if not tw or not tl:
                continue
            swap_rows.append([
                f"{split}·{METHOD_CN.get(method, method)}",
                f"{float(tw['delta_margin']):.4f}", pct(tw["flip_rate"]),
                pct(tw["orig_acc"]), pct(tw["swap_acc"]),
                f"{float(tl['delta_margin']):.4f}", pct(tl["flip_rate"]),
                pct(tl["orig_acc"]), pct(tl["swap_acc"]),
            ])
    write_table(
        "table_swap_intervene" + suffix,
        "OpenAI 对照表：换景分数复评（k=2，6 组干预）",
        ["设置", "to_water Δ", "翻转率", "原图 acc", "换景 acc",
         "to_land Δ", "翻转率", "原图 acc", "换景 acc"],
        swap_rows,
        "Δ = 原图 margin − 换景 margin；来源：`swap_score_intervene.csv`。"
        "**OpenAI 参照，不是 LAION 主表**；test 只评一次。")

    # 选头
    head_rows = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        rows = read_csv(f"head_scores_bg_{name}.csv")
        rows.sort(key=lambda r: int(r["rank"]))
        for r in rows[:5]:
            head_rows.append([cn, r["rank"], f"L{r['layer']}H{r['head']}",
                              f"{float(r['score']):.5f}"])
    write_table(
        "table_selected_heads" + suffix,
        "OpenAI 对照表：两条捷径 Top-5 头（TextSpan 背景方向，train 选头）",
        ["方向", "排名", "头", "背景方向分数"],
        head_rows,
        "来源：`head_scores_bg_water.csv` / `head_scores_bg_land.csv`。"
        "**OpenAI 参照，不是 LAION 主表**。")

    # 稳定性
    stab = [r for r in read_csv("stability_spearman.csv")
            if r["run_id"].endswith("R5_f0.8_seed42")]
    stab_rows = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        vals = [float(r["spearman_vs_full"]) for r in stab if r["direction"] == name]
        t5 = [int(r["top5_overlap"]) for r in stab if r["direction"] == name]
        if vals:
            stab_rows.append([cn, fmt_pm(vals, digits=3, scale=1.0, sample=False),
                              f"{statistics.mean(t5):.1f}/5"])
    write_table(
        "table_stability" + suffix,
        "OpenAI 对照表：选头排序稳定性（5 折 × 80% 重采样，Spearman）",
        ["方向", "ρ（vs 全量）", "top-5 重合"],
        stab_rows,
        "来源：`stability_spearman.csv`。**OpenAI 参照，不是 LAION 主表**。")


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser(description="生成论文表格（LAION 主表 / OpenAI 对照）")
    ap.add_argument("--tag", choices=["laion", "openai", "all"], default="laion",
                    help="laion=LAION 主表（默认）；openai=OpenAI k=2 对照；all=两套")
    args = ap.parse_args()

    if args.tag in ("laion", "all"):
        build_laion_main()
        build_laion_ma_only()
        build_laion_selected_heads()
        build_laion_stability()
        build_laion_swap()
        build_laion_bg()
    if args.tag in ("openai", "all"):
        build_openai()

    print("OK ->", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
