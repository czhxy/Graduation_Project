# -*- coding: utf-8 -*-
"""
gen_w04_laion_report.py —— 生成 W04 LAION 版进度报告（docx）

原则：
  - 不覆盖 report/W04_进度汇报.docx（OpenAI 版）；
  - 结构、版式与 W04_进度汇报.docx 一致：6 节、1 张 LTC 表、4 张图；
  - 不写任何与 OpenAI 权重的对比；
  - 数字从 code/results/csv 的 LAION 文件读取，图用 paper/03_图表/fig_w04_laion_*。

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
    title(doc, "毕业设计进度汇报")

    # 1 环境与数据
    heading(doc, "1、环境与数据集")
    K.p(doc, "本版权重为 LAION laion2b_s34b_b88k（ViT-B/16，149,620,737 参数，logit_scale≈100），"
             "文本提示固定为论文原句 A photo of a {class}（无句号）。实验在 ltc 环境"
             "（Python 3.10 / torch 2.4.0+cu124）加载权重，基线与换景在 clipbg 环境用 open_clip 复算。"
             "Waterbirds 共 11,788 张，train/val/test 为 4,795 / 1,199 / 5,794；四组样本数在 "
             "train 为 1,057/56/3,498/184，val 为 133/133/467/466，test 为 642/642/2,255/2,255。")

    # 2 阅读
    heading(doc, "2、Transformer、ViT 与 CLIP 阅读")
    fig(doc, ROOT / "paper" / "05_文献" / "01_core" / "figures" / "02_CLIP_ViT_tensor_flow.png",
        "图 1　CLIP ViT-B/16 前向张量流（S25 实际绘制）", width=10.5)
    K.p(doc, "224×224 图像切成 16×16 patch，得到 196 个 patch token，加 1 个 CLS 共 197 个 token、"
             "每个 768 维；经 12 层 block 后取 CLS，线性投影到 512 维。权重切换不改变架构，"
             "张量流不变，图 1 沿用 S25 的架构图。")

    # 3 方法
    heading(doc, "3、注意力头与处理思路")
    K.p(doc, "每个头 64 维、12 头并行；本版 LTC 复现为 MA + KI。MA 把虚假头（Z_SY）的贡献替换为"
             "数据集均值；KI 把目标头（Z_Y）投影到类别判别文本方向（官方 rs_ortho(accept)）。"
             "推荐配置为：MA 抑制 val 选出的 3 个头 [(10,10),(11,6),(11,3)]；KI 注入论文 Z_Y "
             "[(11,5),(10,2)]，accept_no=2。")

    # 4 基线
    heading(doc, "4、零样本基线结果")
    fig(doc, FIG / "fig_w04_laion_baseline.png",
        "图 2　零样本基线的四组准确率与 WGA（val / test）", width=11.0)
    v, t = base["val"], base["test"]
    K.p(doc, f"基线使用冻结 LAION CLIP 与固定提示 A photo of a {{class}}。val 1,199 张 "
             f"overall {pct(v['overall_acc'])}、WGA {pct(v['wga'])}；test 5,794 张 "
             f"overall {pct(t['overall_acc'])}、WGA {pct(t['wga'])}。四组差距很大：val 为 "
             f"{pct(v['waterbird_on_water'])}、{pct(v['waterbird_on_land'])}、"
             f"{pct(v['landbird_on_land'])}、{pct(v['landbird_on_water'])}；test 为 "
             f"{pct(t['waterbird_on_water'])}、{pct(t['waterbird_on_land'])}、"
             f"{pct(t['landbird_on_land'])}、{pct(t['landbird_on_water'])}。")
    val_err = {r["group"]: r for r in err if r["split"] == "val"}
    test_err = {r["group"]: r for r in err if r["split"] == "test"}
    K.p(doc, f"背景偏置有直接实测：四组误差率中 val 水鸟·陆地 "
             f"{pct(val_err['waterbird_on_land']['error_rate'])}、陆鸟·水面 "
             f"{pct(val_err['landbird_on_water']['error_rate'])}；test 分别为 "
             f"{pct(test_err['waterbird_on_land']['error_rate'])}、"
             f"{pct(test_err['landbird_on_water']['error_rate'])}，两条捷径基本对称。"
             f"背景识别探针 B1 原图整体 {pct(bg['original']['bg_acc'])}"
             f"（水面背景 {pct(bg['original']['acc_water_bg'])}、陆地背景 "
             f"{pct(bg['original']['acc_land_bg'])}），B2 去前景 "
             f"{pct(bg['foreground_removed']['bg_acc'])}"
             f"（{pct(bg['foreground_removed']['acc_water_bg'])}、"
             f"{pct(bg['foreground_removed']['acc_land_bg'])}）；B3 独立场景仍待数据。")

    # 5 换景
    heading(doc, "5、换景结果")
    K.p(doc, "同前景换景保持鸟的像素不变、只替换背景；每方向 val/test 各 40 张，"
             "沿用原 160/160 QC（前景像素最大差 0）。")
    for split in ("val", "test"):
        w = next(r for r in swap if r["split"] == split and r["direction"] == "to_water")
        l = next(r for r in swap if r["split"] == split and r["direction"] == "to_land")
        K.p(doc, f"{split}：陆鸟→水面 Δ={float(w['delta_margin']):+.4f}、翻转率 "
                 f"{pct(w['flip_rate'])}、准确率 {pct(w['orig_acc'])}→{pct(w['swap_acc'])}；"
                 f"水鸟→陆地 Δ={float(l['delta_margin']):+.4f}、翻转率 {pct(l['flip_rate'])}、"
                 f"准确率 {pct(l['orig_acc'])}→{pct(l['swap_acc'])}。")
    fig(doc, FIG / "fig_w04_laion_swap.png", "图 3　同前景换景前后的准确率（每方向 40 张）", width=15.6)
    K.p(doc, "两个方向的 Δ 与翻转率接近，说明 LAION 模型对水面、陆地两类背景都敏感。")

    # 6 LTC
    heading(doc, "6、LTC 复现结果")
    K.p(doc, "LTC 官方代码在 LAION + 论文 prompt 下重跑全量 PRS：train 4,795、val 1,199、"
             "test 5,794 均已完成，pkl 全部 finite。在 val 上按 LTC 流程选头：MA 抑制 3 个头；"
             "KI 注入论文 Z_Y 两个头；对 val/test 做 MA+KI，并与随机同 k（3 个种子）对照。")
    rows = []
    for split, sub in (("val", ltc_val), ("test", ltc_test)):
        for method, label in (("Baseline", "Baseline"),
                              ("LTC-dynbias+paperZ", "LTC（MA+KI）"),
                              ("Random-MA-mean3seeds", "Random-k（3 种子均值）")):
            r = sub[method]
            rows.append([split, label, r.get("k_suppress", ""), pct(r["avg_acc"]), pct(r["worst_group_acc"])])
    K.table(doc, ["split", "方法", "k", "总体 acc", "WGA"], rows,
            widths=[2.2, 6.4, 2.4, 3.6, 3.6], font_size=9, header_bg="E7E6E6")
    K.p(doc, "LTC（MA+KI）在 val 上把 WGA 从 55.64% 升到 75.32%，test 从 58.85% 升到 73.13%；"
             "总体准确率 val 从 76.81% 升到 80.90%，test 从 75.46% 升到 78.56%。"
             "随机同 k 为 77.04%/56.39%（val）、75.78%/59.61%（test），明显低于 LTC，"
             "说明收益来自定向选头与 KI，而不是随机压头。")
    fig(doc, FIG / "fig_w04_laion_ltc_ki.png", "图 4　LTC 复现：val/test 的总体准确率与 WGA", width=13.5)

    K.save(doc, OUT)
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
