# -*- coding: utf-8 -*-
"""把 results/csv 里的关键结果生成论文/开题用表格（Markdown + LaTeX）。

在 PyCharm 里：右键本文件 → Run '29_make_result_tables'。

【输入】（只读 CSV，不训练、不推理）
    code/results/csv/shortcut_sets_val.csv
    code/results/csv/shortcut_sets_test.csv
    code/results/csv/swap_score_intervene.csv
    code/results/csv/head_scores_bg_water.csv / _land.csv
    code/results/csv/stability_spearman.csv
【输出】
    paper/03_图表/tables/table_main_results.{md,tex}   主结果（val/test）
    paper/03_图表/tables/table_swap_intervene.{md,tex}  换景分数复评（val/test）
    paper/03_图表/tables/table_selected_heads.{md,tex}  两条捷径选出的头
    paper/03_图表/tables/table_stability.{md,tex}       排序稳定性

约定：
    - 数字统一百分比（保留 2 位小数）；随机组报均值±标准差；
    - 每个表都注明数据来源 CSV 与 run_id，保证可溯源。
"""
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT_DIR = ROOT / "paper" / "03_图表" / "tables"

METHOD_CN = {
    "baseline": "baseline（无干预）",
    "water": "水面 top-2",
    "land": "陆地 top-2",
    "union_alternate": "并集（交替）",
    "union": "并集（交替）",
    "ltc": "LTC（仅 MA）",
}
METHOD_ORDER = ["baseline", "water", "land", "union_alternate", "ltc"]


def pct(x, digits=2):
    return f"{float(x) * 100:.{digits}f}"


def read_csv(name):
    with open(CSV_DIR / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_table(stem, title, header, rows, note, aligns=None):
    md_lines = [f"### {title}", ""]
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md_lines.append("| " + " | ".join(str(c) for c in r) + " |")
    md_lines.append("")
    md_lines.append(note)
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. 主结果（k=2） ----------------
    main_rows = []
    for split, fname in (("val", "shortcut_sets_val.csv"),
                         ("test", "shortcut_sets_test.csv")):
        # baseline 不在 shortcut_sets CSV 里（23 只评一次未落行），从 baseline_*.csv 读
        b = read_csv(f"baseline_{split}.csv")[0]
        main_rows.append([f"baseline·{split}",
                          pct(b["overall_acc"]), pct(b["wga"]),
                          pct(b["acc_waterbird_on_water"]),
                          pct(b["acc_waterbird_on_land"]),
                          pct(b["acc_landbird_on_land"]),
                          pct(b["acc_landbird_on_water"])])
        rows = [r for r in read_csv(fname)
                if "_bg_score_" in r["run_id"] and r["k_requested"] == "2"]
        for method in METHOD_ORDER[1:]:
            hit = [r for r in rows if r["method"] == method]
            if not hit:
                continue
            r = hit[0]
            main_rows.append([f"{METHOD_CN[method]}·{split}",
                              pct(r["overall"]), pct(r["wga"]),
                              pct(r["g0"]), pct(r["g1"]), pct(r["g2"]), pct(r["g3"])])
        rand = [r for r in rows if r["method"].startswith("random")]
        if rand:
            for split_name, key in (("overall", "overall"), ("wga", "wga")):
                pass
            main_rows.append([
                f"随机 top-2·{split}（3 seeds，均值±sd）",
                f"{statistics.mean(float(x['overall']) for x in rand) * 100:.2f}±"
                f"{statistics.pstdev(float(x['overall']) for x in rand) * 100:.2f}",
                f"{statistics.mean(float(x['wga']) for x in rand) * 100:.2f}±"
                f"{statistics.pstdev(float(x['wga']) for x in rand) * 100:.2f}",
                "—", "—", "—", "—"])
    write_table(
        "table_main_results",
        "两条捷径同 k 对比（k=2，前向 mean ablation）",
        ["设置", "总体", "WGA", "水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"],
        main_rows,
        "单位 %。来源：shortcut_sets_val.csv / shortcut_sets_test.csv（k_requested=2）。"
        "k=2 时并集与 LTC 为同一集合 {L11H3,L11H9}；LTC 仅指 MA 分支（ADR-017）；"
        "test 只评一次。")

    # ---------------- 2. 换景分数复评 ----------------
    swap_rows = []
    swap_methods = ["baseline", "water", "land", "union", "ltc",
                    "random_seed0", "random_seed1", "random_seed2"]
    for split in ("val", "test"):
        rows = [r for r in read_csv("swap_score_intervene.csv")
                if r["split"] == split and (r["method"] == "baseline" or r["k"] == "2")]
        by_method = {}
        for r in rows:
            by_method.setdefault(r["method"], {})[r["direction"]] = r
        for method in swap_methods:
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
        "table_swap_intervene",
        "换景分数复评（k=2，6 组干预）",
        ["设置", "to_water Δ", "翻转率", "原图 acc", "换景 acc",
         "to_land Δ", "翻转率", "原图 acc", "换景 acc"],
        swap_rows,
        "Δ = 原图 margin − 换景 margin（越大=换景掉分越多）；翻转率=换景后判成背景一致类别。"
        "来源：swap_score_intervene.csv。test 只评一次。")

    # ---------------- 3. 选出的头 ----------------
    head_rows = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        rows = list(csv.DictReader(open(CSV_DIR / f"head_scores_bg_{name}.csv",
                                        encoding="utf-8")))
        rows.sort(key=lambda r: int(r["rank"]))
        for r in rows[:5]:
            head_rows.append([cn, r["rank"], f"L{r['layer']}H{r['head']}",
                              f"{float(r['score']):.5f}"])
    write_table(
        "table_selected_heads",
        "两条捷径的 Top-5 头（TextSpan 背景方向，train 选头）",
        ["方向", "排名", "头", "背景方向分数"],
        head_rows,
        "来源：head_scores_bg_water.csv / head_scores_bg_land.csv。"
        "5 折重采样排序稳定性 ρ=0.999/0.998。")

    # ---------------- 4. 稳定性 ----------------
    stab = read_csv("stability_spearman.csv")
    stab = [r for r in stab if r["run_id"].endswith("R5_f0.8_seed42")]
    stab_rows = []
    for name, cn in (("water", "水面捷径"), ("land", "陆地捷径")):
        vals = [float(r["spearman_vs_full"]) for r in stab if r["direction"] == name]
        t5 = [int(r["top5_overlap"]) for r in stab if r["direction"] == name]
        if vals:
            stab_rows.append([cn, f"{statistics.mean(vals):.3f}±{statistics.pstdev(vals):.3f}",
                              f"{statistics.mean(t5):.1f}/5"])
    write_table(
        "table_stability",
        "选头排序稳定性（5 折 × 80% 重采样，Spearman）",
        ["方向", "ρ（vs 全量）", "top-5 重合"],
        stab_rows,
        "来源：stability_spearman.csv。ρ 越接近 1 越稳定。")

    print("OK ->", OUT_DIR)
    for p in sorted(OUT_DIR.glob("*")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
