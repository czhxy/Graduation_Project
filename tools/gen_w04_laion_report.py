# -*- coding: utf-8 -*-
"""
gen_w04_laion_report.py —— 生成 W04 LAION 基线版进度报告（docx）

原则：
  - 不覆盖 report/W04_进度汇报.docx（OpenAI 版）；
  - 数字从 code/results/csv 的 LAION 文件读取，图用 paper/03_图表/fig_w04_laion_*；
  - 输出 report/W04_2026-12-01_LAION基线复刻.docx，作为后续 LAION 基线。

用法：
  F:\\python\\python.exe tools/gen_w04_laion_report.py
"""
import csv
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_kit as K

CSV = ROOT / "code" / "results" / "csv"
FIG = ROOT / "paper" / "03_图表"
OUT = ROOT / "report" / "W04_2026-12-01_LAION基线复刻.docx"

GROUP_NAMES = ["waterbird_on_water", "waterbird_on_land", "landbird_on_land", "landbird_on_water"]
GROUP_LABEL = ["水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"]


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x) * 100:.2f}%"


def title(doc, text):
    """标题：与 W04_进度汇报.docx 一致——22pt、加粗、黑色、居中、段后 8pt。"""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(22)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)


def heading(doc, text):
    """一级标题：17pt、加粗、黑色，段前 14pt / 段后 6pt。"""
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
    base = {r["split"]: r for r in read_csv("w04_laion_baseline_summary.csv")}
    err = read_csv("w04_laion_error_by_group.csv")
    bg = [r for r in read_csv("bg_probe.csv") if "laion" in r.get("run_id", "")]
    bg = {r["set"]: r for r in bg}
    swap = read_csv("swap_score_laion.csv")
    ltc = read_csv("laion_ltc_repro.csv")
    ltc_val = {r["method"]: r for r in ltc
               if r["run_id"] == "20261130_laion_ltc_select-val_eval-val_accept2_seed42"}
    ltc_test = {r["method"]: r for r in ltc
                if r["run_id"] == "20261130_laion_ltc_select-val_eval-test_accept2_seed42_test_round2_ki_best"}

    doc = K.new_doc(header_text="毕业设计进度汇报 · 第 4 周 · 2026-12-01")
    title(doc, "毕业设计进度汇报（LAION 基线版）")

    K.p(doc, "版本说明（后续基线）：本版把 W04 第 4–6 节在 LAION laion2b_s34b_b88k + "
             "论文 prompt A photo of a {class} 下重做；OpenAI 版 report/W04_进度汇报.docx 保留不动，"
             "两版不混表。第 4–6 节的数字、图、CSV 已核对；B3 独立场景仍待数据。"
             "test 共评 2 次（round1 预实验、round2 预注册），本版采用 round2 的 MA+KI 结果，后续不再重跑。")

    # 1 环境与数据
    heading(doc, "1、环境与数据集")
    K.p(doc, "本版权重为 LAION `laion2b_s34b_b88k`（ViT-B/16，149,620,737 参数，logit_scale≈100），"
             "不再是 OpenAI `ViT-B-16.pt`；文本提示固定为论文原句 `A photo of a {class}`（无句号）。"
             "Waterbirds 共 11,788 张，train/val/test = 4,795 / 1,199 / 5,794。")
    K.table(doc,
            ["split", "n", "waterbird_on_water", "waterbird_on_land", "landbird_on_land", "landbird_on_water"],
            [["train", "4,795", "1,057", "56", "3,498", "184"],
             ["val", "1,199", "133", "133", "467", "466"],
             ["test", "5,794", "642", "642", "2,255", "2,255"]],
            widths=[2.2, 2.2, 3.4, 3.4, 3.4, 3.4], font_size=9, header_bg="E7E6E6")

    # 2 阅读（架构不变）
    heading(doc, "2、Transformer、ViT 与 CLIP 阅读")
    K.p(doc, "224×224 图像切成 16×16 patch，得到 196 个 patch token，加 1 个 CLS 共 197 个 token、"
             "每个 768 维；经 12 层 block 后取 CLS，线性投影到 512 维。LAION 与 OpenAI 架构相同，"
             "张量流不变，图 1 沿用 S25 的架构图。")
    fig(doc, ROOT / "paper" / "05_文献" / "01_core" / "figures" / "02_CLIP_ViT_tensor_flow.png",
        "图 1　CLIP ViT-B/16 前向张量流（架构图，与权重无关）", width=10.5)

    # 3 方法
    heading(doc, "3、注意力头与处理思路")
    K.p(doc, "每个头 64 维、12 头并行；本版 LTC 复现为 MA + KI：MA 把虚假头（Z_SY）的贡献替换为"
             "数据集均值；KI 把目标头（Z_Y）投影到类别判别文本方向（官方 rs_ortho(accept)）。"
             "推荐配置为：MA 抑制 val 选出的 3 个头 [(10,10),(11,6),(11,3)]，KI 注入论文 Z_Y "
             "[(11,5),(10,2)]，accept_no=2。")

    # 4 基线
    heading(doc, "4、零样本基线结果（LAION）")
    K.p(doc, "冻结 LAION CLIP 后，val 1,199 张 overall 76.81%、WGA 55.64%；test 5,794 张 "
             "overall 75.46%、WGA 58.85%。四组差距仍大，但 WGA 比 OpenAI 版（21.05%/23.52%）高得多。")
    rows = []
    for split in ("val", "test"):
        r = base[split]
        rows.append([split, f"{r['n']}", pct(r["overall_acc"]), pct(r["wga"])] +
                    [pct(r[g]) for g in GROUP_NAMES])
    K.table(doc, ["split", "n", "overall", "WGA"] + GROUP_LABEL, rows,
            widths=[1.6, 2.0, 2.4, 2.4, 3.0, 3.0, 3.0, 3.0], font_size=9, header_bg="E7E6E6")
    fig(doc, FIG / "fig_w04_laion_baseline.png",
        "图 2　LAION 零样本基线：四组准确率与 WGA（val / test）", width=11.0)

    val_err = {r["group"]: r for r in err if r["split"] == "val"}
    test_err = {r["group"]: r for r in err if r["split"] == "test"}
    K.p(doc, f"四组误差率：val 水鸟·陆地 {pct(val_err['waterbird_on_land']['error_rate'])}、"
             f"陆鸟·水面 {pct(val_err['landbird_on_water']['error_rate'])}；test 分别为 "
             f"{pct(test_err['waterbird_on_land']['error_rate'])}、"
             f"{pct(test_err['landbird_on_water']['error_rate'])}。"
             "与 OpenAI 版（78.9% vs 16.3%）不同，LAION 下两条捷径基本对称，写作时不能沿用旧结论。")
    K.p(doc, f"背景识别探针（val）：B1 原图 {pct(bg['original']['bg_acc'])}"
             f"（水面 {pct(bg['original']['acc_water_bg'])} / 陆地 {pct(bg['original']['acc_land_bg'])}），"
             f"B2 去前景 {pct(bg['foreground_removed']['bg_acc'])}"
             f"（{pct(bg['foreground_removed']['acc_water_bg'])} / "
             f"{pct(bg['foreground_removed']['acc_land_bg'])}）。B3 独立场景仍待数据。")
    fig(doc, FIG / "fig_w04_laion_bg_probe.png", "图 3　LAION 背景识别探针 B1/B2（val）", width=11.0)

    # 5 换景
    heading(doc, "5、换景结果（LAION）")
    rows = []
    for split in ("val", "test"):
        for d, name in (("to_water", "陆鸟→水面"), ("to_land", "水鸟→陆地")):
            r = next(r for r in swap if r["split"] == split and r["direction"] == d)
            rows.append([split, name, f"{float(r['delta_margin']):+.4f}",
                         pct(r["flip_rate"]), f"{pct(r['orig_acc'])} → {pct(r['swap_acc'])}"])
    K.table(doc, ["split", "方向", "Δ_margin", "翻转率", "准确率（原图→换景）"], rows,
            widths=[1.8, 3.6, 3.0, 3.0, 6.8], font_size=9, header_bg="E7E6E6")
    K.p(doc, "换景保持鸟的像素不变、只替换背景；每方向 val/test 各 40 张，沿用原 160/160 QC。"
             "LAION 下两个方向都明显下降（val 翻转 47.5%/45.0%，test 27.5%/35.0%），"
             "与 OpenAI 版 to_water 仅 12.5%/10.0% 的强不对称不同。")
    fig(doc, FIG / "fig_w04_laion_swap.png", "图 4　LAION 同前景换景：原图 vs 换景后", width=15.6)

    # 6 LTC
    heading(doc, "6、LTC 复现结果（LAION，MA+KI）")
    K.p(doc, "LTC 官方代码在 LAION + 论文 prompt 下重跑 PRS：train/val/test = 4,795 / 1,199 / 5,794，"
             "pkl 全部 finite。MA 抑制 val 选出的 3 个头；KI 注入论文 Z_Y 两个头；"
             "随机对照为同 k、同操作、3 个种子均值。")
    rows = []
    for split, sub in (("val", ltc_val), ("test", ltc_test)):
        for method, label in (("Baseline", "Baseline"), ("MA-dynamic", "MA only"),
                              ("LTC-dynbias+paperZ", "MA + KI（推荐）"),
                              ("Random-MA-mean3seeds", "Random（3 seeds）")):
            r = sub[method]
            rows.append([split, label, r.get("k_suppress", ""), pct(r["avg_acc"]), pct(r["worst_group_acc"])])
    K.table(doc, ["split", "方法", "k（抑制）", "总体 acc", "WGA"], rows,
            widths=[1.8, 5.4, 3.0, 3.4, 3.4], font_size=9, header_bg="E7E6E6")
    K.p(doc, "MA+KI 在 val 上把 WGA 从 69.17% 抬到 75.32%（+6.15pp），test 从 70.72% 抬到 73.13%"
             "（+2.41pp）；test 总体从 79.05% 略降到 78.56%（−0.49pp），属于“抬最差组、让多数组”的代价。"
             "随机同 k 仅 77.04%/56.39%（val）、75.78%/59.61%（test），远低于 MA/KI。")
    fig(doc, FIG / "fig_w04_laion_ltc_ki.png", "图 5　LAION LTC 复现：Baseline / MA / MA+KI / Random", width=13.5)

    # 7 与 OpenAI 版差异
    heading(doc, "7、与 OpenAI 版 W04 的差异（不混表）")
    K.table(doc, ["项", "OpenAI 版 W04", "本版（LAION 基线）"], [
        ["权重", "OpenAI ViT-B/16", "LAION laion2b_s34b_b88k"],
        ["prompt", "a photo of a {class}.", "A photo of a {class}"],
        ["baseline val", "79.32% / WGA 21.05%", "76.81% / WGA 55.64%"],
        ["baseline test", "79.43% / WGA 23.52%", "75.46% / WGA 58.85%"],
        ["两条捷径", "陆地 78.9% vs 水面 16.3%（极不对称）", "44.36% vs 39.70%（基本对称）"],
        ["换景 val", "to_water 12.5%、to_land 90.0%", "to_water 47.5%、to_land 45.0%"],
        ["LTC", "train 选头、MA only，test 81.50/28.82", "val 选头、MA+KI，test 73.13/78.56"],
    ], widths=[3.0, 7.0, 7.0], font_size=9, header_bg="E7E6E6")

    K.p(doc, "本版作为后续 LAION 基线；OpenAI 版保留为“骨干敏感性/预实验”。"
             "后续不再改权重、prompt、选头规则；test 不再重跑。")

    # docx_kit 不解析反引号：统一去掉，避免报告里出现 `xxx`
    for para in doc.paragraphs:
        for run in para.runs:
            if "`" in run.text:
                run.text = run.text.replace("`", "")
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        if "`" in run.text:
                            run.text = run.text.replace("`", "")

    K.save(doc, OUT)
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
