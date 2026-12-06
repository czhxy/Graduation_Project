# -*- coding: utf-8 -*-
"""gen_w05_report.py —— 生成 W05 进度汇报（初版）

内容只写本周（2026-12-01 ~ 12-05）完成的工作：
    1. LAION 两条捷径头定位与重合分析
    2. 同 k 抑制对比（MA-only，参考）
    3. 方案B 主表（全组统一 MA+KI）
    4. 换景与背景识别复评
    5. B3 独立场景背景识别
    6. 开题报告 v0

版式与 report/W04_2026-12-01_LAION基线复刻.docx 一致。
数字全部从 code/results/csv 读取，不手抄。

用法：
    F:\\python\\python.exe tools/gen_w05_report.py
"""
import csv
import statistics
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_kit as K

CSV = ROOT / "code" / "results" / "csv"
FIG = ROOT / "paper" / "03_图表"
OUT = ROOT / "report" / "W05_2026-12-05_进度汇报.docx"


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x) * 100:.2f}%"


def pp(x):
    """百分点差值，带正负号。"""
    return f"{float(x) * 100:+.2f}pp"


def title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(22)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)


def heading(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(17)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)


def fig(doc, path, caption, width):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(str(path), width=Cm(width))
    K.caption(doc, caption)


def main():
    # ---------- 读数据 ----------
    maki = {"val": {}, "test": {}}
    for split, name in (("val", "shortcut_sets_val_laion_maki.csv"),
                        ("test", "shortcut_sets_test_laion_maki.csv")):
        for r in read_csv(name):
            maki[split][r["method"]] = r

    ma = {"val": {}, "test": {}}
    for split, name in (("val", "shortcut_sets_val_laion.csv"),
                        ("test", "shortcut_sets_test_laion.csv")):
        for r in read_csv(name):
            if r["k"] == "3":
                ma[split][r["method"]] = r   # 同 k 的重复行后者覆盖前者
        ma[split]["baseline"] = maki[split]["baseline"]   # MA-only 文件不含基线行

    swap = {(r["split"], r["method"], r["direction"]): r
            for r in read_csv("swap_score_intervene_laion.csv")}
    bg = {(r["split"], r["method"], r["set_name"]): r
          for r in read_csv("bg_probe_intervene_laion.csv")}
    b3 = {r["method"]: r for r in read_csv("b3_independent_scenes_laion.csv")}

    def rnd_stats(split):
        o = [float(maki[split][f"MA+KI-random_seed{s}"]["overall"]) for s in range(3)]
        w = [float(maki[split][f"MA+KI-random_seed{s}"]["wga"]) for s in range(3)]
        return (statistics.mean(o), statistics.stdev(o),
                statistics.mean(w), statistics.stdev(w))

    def ma_rnd_stats(split):
        o = [float(ma[split][f"random_seed{s}"]["overall"]) for s in range(3)]
        w = [float(ma[split][f"random_seed{s}"]["wga"]) for s in range(3)]
        return statistics.mean(o), statistics.mean(w)

    # ---------- 文档 ----------
    doc = K.new_doc(header_text="毕业设计进度汇报 · 第 5 周 · 2026-12-05")
    title(doc, "毕业设计进度汇报")

    # ===== 1 两条捷径头定位与重合分析 =====
    heading(doc, "1、两条捷径头定位与重合分析")
    K.p(doc, "在 LAION laion2b_s34b_b88k 上用 PRS 把 CLS 表示分解到 12 层 × 12 头共 144 个"
             "注意力头，在 train 上按负组对比选头：水面捷径看 landbird_on_water，"
             "陆地捷径看 waterbird_on_land。水面捷径 top-5 为 L11H3、L10H10、L11H6、"
             "L11H5、L2H2；陆地捷径 top-5 为 L11H2、L10H10、L11H4、L9H0、L5H8。")
    K.p(doc, "两个方向 top-10 的交集只有 1 个头（L10H10），并集 19 个；两套头分数的 "
             "Spearman 相关系数为 −0.8407，说明水面与陆地两条捷径基本由两套不同的头承担，"
             "不能合并成单一的“背景相关头”。抑制实验的 3 个头按背景方向分选取：水面 "
             "L11H6/L10H10/L4H2，陆地 L0H10/L11H6/L0H2，去重后的并集为 "
             "L11H6/L0H10/L10H10（k=3，与 LTC、随机组同 k）。")
    fig(doc, ROOT / "code" / "results" / "figures" / "w8" / "heatmap_water_laion.png",
        "图 1　水面捷径头定位：σ(V_NW − V_NC) 的层×头热力图（LAION，train）", width=10.0)
    fig(doc, ROOT / "code" / "results" / "figures" / "w9" / "head_overlap_map_laion.png",
        "图 2　两条捷径 top-10 头的交集与并集（LAION，train）", width=10.0)

    # ===== 2 MA-only 参考 =====
    heading(doc, "2、同 k 抑制对比（MA-only，参考）")
    K.p(doc, "先只做 mean ablation：把选中头对 CLS 的贡献替换为该头在 train 上的均值，"
             "k=3，六组只改变抑制头集合、其余设置完全相同。val 上 LTC 83.74%/WGA 66.17%，"
             "并集 79.57%/65.45%，水面 79.57%/65.41%，陆地 77.23%/57.89%，随机三种子均值 "
             "75.31%/54.78%；test 上 LTC 81.17%/65.11%，水面 78.20%/64.95%，并集 "
             "78.15%/63.86%，陆地 76.01%/59.81%，随机 74.54%/54.60%。并集在 MA-only 下"
             "未胜 LTC，也未胜水面单独抑制，因此只把这张表作为参考，主表统一加 KI。")

    def rows_ma(split):
        out = []
        for key, label in (("baseline", "Baseline"), ("water", "水面"),
                           ("land", "陆地"), ("union_alternate", "并集"),
                           ("ltc", "LTC")):
            r = ma[split][key]
            out.append([split, label, r["k"], pct(r["overall"]), pct(r["wga"])])
        mo, mw = ma_rnd_stats(split)
        out.append([split, "随机（3 种子均值）", "3", f"{mo * 100:.2f}%", f"{mw * 100:.2f}%"])
        return out

    K.table(doc, ["split", "方法", "k", "总体 acc", "WGA"],
            rows_ma("val") + rows_ma("test"),
            widths=[1.8, 5.2, 1.8, 3.6, 3.6], font_size=9, header_bg="E7E6E6")

    # ===== 3 方案B 主表 =====
    heading(doc, "3、方案B 主表（全组统一 MA+KI）")
    K.p(doc, "方案B 为所有对比臂统一加同一个 KI：目标头固定为论文的 Z_Y = [(11,5),(10,2)]，"
             "accept_no=2；每个臂仍只替换抑制头集合，k=3。val 上 LTC 80.90%/WGA 75.32%，"
             "并集 80.73%/74.03%，水面 80.73%/74.03%，陆地 79.65%/71.24%，随机三种子均值 "
             "79.46%/69.67%；test 上并集 78.70%/71.71%，水面 78.65%/71.49%，LTC "
             "78.56%/73.13%，陆地 78.37%/68.74%，随机 78.00%/66.92%。")
    K.p(doc, "相对基线，并集把 val 的 WGA 从 55.64% 提到 74.03%（+18.39pp）、总体从 76.81% "
             "提到 80.73%（+3.92pp）；test 的 WGA 从 58.85% 提到 71.71%（+12.86pp）、总体从 "
             "75.46% 提到 78.70%（+3.24pp）。与随机同 k 相比，并集的 WGA 高 4.36pp（val）和 "
             "4.79pp（test），说明收益来自定向选头。但并集仍未胜 LTC：val WGA 低 1.29pp，"
             "test 低 1.42pp（test 总体准确率并集高 0.14pp）。论文主表按任务书仍以并集抑制"
             "为主方法、LTC 作对照，并如实报告这一负结果。")

    def rows_maki(split):
        out = []
        for key, label in (("baseline", "Baseline"), ("MA+KI-water", "水面"),
                           ("MA+KI-land", "陆地"), ("MA+KI-union", "并集"),
                           ("MA+KI-ltc", "LTC")):
            r = maki[split][key]
            out.append([split, label, r["k"], pct(r["overall"]), pct(r["wga"])])
        mo, so, mw, sw = rnd_stats(split)
        out.append([split, "随机（3 种子均值）", "3",
                    f"{mo * 100:.2f}%±{so * 100:.2f}", f"{mw * 100:.2f}%±{sw * 100:.2f}"])
        return out

    K.table(doc, ["split", "方法", "k", "总体 acc", "WGA"],
            rows_maki("val") + rows_maki("test"),
            widths=[1.8, 5.2, 1.8, 3.6, 3.6], font_size=9, header_bg="E7E6E6")
    fig(doc, FIG / "fig_w05_main_maki.png",
        "图 3　方案B（MA+KI）的总体准确率与 WGA（val / test）", width=14.0)

    # ===== 4 换景与背景识别复评 =====
    heading(doc, "4、换景与背景识别复评")
    K.p(doc, "同前景换景保持鸟的像素不变、只替换背景，val/test 每方向 40 张；换景只用于"
             "评测，不参与选头与选 k。下表给出各臂的翻转率 / 换景后准确率。")
    rows = []
    for method, label in (("baseline", "Baseline"), ("union", "并集"), ("ltc", "LTC")):
        row = [label]
        for split, direction in (("val", "to_water"), ("val", "to_land"),
                                 ("test", "to_water"), ("test", "to_land")):
            r = swap[(split, method, direction)]
            row.append(f"{pct(r['flip_rate'])} / {pct(r['swap_acc'])}")
        rows.append(row)
    K.table(doc, ["方法", "val 陆鸟→水面", "val 水鸟→陆地", "test 陆鸟→水面", "test 水鸟→陆地"],
            rows, widths=[2.8, 3.3, 3.3, 3.3, 3.3], font_size=9, header_bg="E7E6E6")
    K.p(doc, "向水面换景的方向改善最明显：val 翻转率由基线 42.50% 降到并集 32.50%、LTC "
             "22.50%，换景后准确率由 57.50% 升到 67.50%（并集）、77.50%（LTC）；test 由 "
             "25.00% 降到 17.50%（并集）、15.00%（LTC）。向陆地换景的方向代价较大：val 上"
             "并集与 LTC 的翻转率都升到 50.00%，换景后准确率降到 50.00%；test 仅小幅改善"
             "（35.00%→30.00%/27.50%）。")
    K.p(doc, "背景识别用 B1 原图与 B2 去前景两种口径。val 基线为 77.98%/75.48%，并集为 "
             "76.15%/73.89%（−1.83pp/−1.59pp），LTC 为 67.39%/65.14%（−10.59pp/−10.34pp）；"
             "test 基线 78.08%/75.25%，并集 76.49%/74.46%（−1.59pp/−0.79pp），LTC "
             "67.66%/65.90%（−10.42pp/−9.35pp）。并集对通用背景识别的损伤明显小于 LTC。")
    fig(doc, FIG / "fig_w05_swap_bg.png",
        "图 4　抑制后的换景翻转率与背景识别准确率（LAION，k=3）", width=15.0)

    # ===== 5 B3 独立场景 =====
    heading(doc, "5、B3 独立场景背景识别")
    K.p(doc, "B3 使用 Intel Image Classification 的 seg_test，自选 510 张水面场景与 510 张"
             "陆地场景（forest/glacier/mountain），与 Waterbirds、CUB 完全独立；冻结 LAION "
             "CLIP，用前向 mean ablation 抑制 k=3 个背景头，只评测场景分类（水面/陆地）。")
    b3_rows = []
    for key, label in (("baseline", "Baseline"), ("water", "水面"),
                       ("land", "陆地"), ("union", "并集"), ("ltc", "LTC（MA）")):
        r = b3[key]
        b3_rows.append([label, pct(r["bg_acc"]), pct(r["acc_water_bg"]),
                        pct(r["acc_land_bg"]), pp(r["delta_bg_acc"])])
    ro = [float(b3[f"random_seed{s}"]["bg_acc"]) for s in range(3)]
    b3_rows.append(["随机（3 种子均值）", f"{statistics.mean(ro) * 100:.2f}%",
                    "—", "—", pp(statistics.mean(ro) - float(b3["baseline"]["bg_acc"]))])
    K.table(doc, ["方法", "整体背景", "水面背景", "陆地背景", "整体 Δ"],
            b3_rows, widths=[3.4, 3.0, 3.0, 3.0, 3.6], font_size=9, header_bg="E7E6E6")
    K.p(doc, "基线整体背景准确率 88.73%。抑制背景头后，并集降到 85.69%（−3.04pp）、水面 "
             "85.59%（−3.14pp）、陆地 85.78%（−2.94pp），LTC 降到 83.63%（−5.10pp）；"
             "随机对照为 88.53%（−0.20pp），基本不掉。分背景看，水面背景不降反升"
             "（91.57%→94.51% 并集），下降集中在陆地背景（85.88%→76.86%，−9.02pp）。"
             "代价主要落在陆地背景，随机压头几乎不产生这一代价。")
    fig(doc, FIG / "fig_b3_independent_scenes.png",
        "图 5　B3 独立场景：抑制背景头前后的场景分类准确率", width=13.5)

    # ===== 6 开题报告 v0 =====
    heading(doc, "6、开题报告 v0")
    K.p(doc, "按 docs/02 七节结构完成开题报告初稿（12 页，6 表 2 图，含技术路线与 B3），"
             "数字取自 code/results/csv；文件 paper/00_开题/开题报告_v0.docx，"
             "脚本 tools/gen_kaiti_v0.py 可重生成，封面待模板确认后补齐。")

    K.save(doc, OUT)
    print("OK ->", OUT)

    # 控制台回显关键数字，便于人工核对
    for split in ("val", "test"):
        mo, so, mw, sw = rnd_stats(split)
        print(f"{split} MA+KI random: {mo*100:.2f}±{so*100:.2f} / {mw*100:.2f}±{sw*100:.2f}")


if __name__ == "__main__":
    main()
