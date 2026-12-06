# -*- coding: utf-8 -*-
"""gen_kaiti_v0.py —— 生成开题报告初稿（docx）。

结构按 docs/02 的开题报告七节：
    研究背景与意义 / 国内外研究现状 / 研究内容与目标 /
    技术路线与方案 / 可行性分析 / 进度安排 / 预期成果

数字从 code/results/csv 读取，图用 paper/ 下的正式图；不编造任何数字。
用法：
    F:\\python\\python.exe tools/gen_kaiti_v0.py
输出：
    paper/00_开题/开题报告_v0.docx
"""
import csv
import json
import statistics
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_kit as K

CSV = ROOT / "code" / "results" / "csv"
FIG = ROOT / "paper" / "03_图表"
KAITI = ROOT / "paper" / "00_开题"
OUT = KAITI / "开题报告_v0.docx"

GROUP_COLS = [
    ("waterbird_on_water", "水鸟·水面"),
    ("waterbird_on_land", "水鸟·陆地"),
    ("landbird_on_land", "陆鸟·陆地"),
    ("landbird_on_water", "陆鸟·水面"),
]


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x) * 100:.2f}"


def pm(vals):
    vals = list(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{mean * 100:.2f}±{sd * 100:.2f}"


def heads(raw):
    try:
        hs = json.loads(raw)
    except (TypeError, ValueError):
        return "—"
    return " / ".join(f"L{int(l)}H{int(h)}" for l, h in hs) if hs else "—"


def heads_b3(raw):
    """B3 CSV 的头集合是 'L11H6|L10H10|L4H2' 字符串，不是 JSON。"""
    if not raw or raw == "—":
        return "—"
    return " / ".join(raw.split("|"))


def fig(doc, path, caption, width):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(str(path), width=Cm(width))
    K.caption(doc, caption)


def main():
    base = {r["split"]: r for r in read_csv("w04_laion_baseline_summary.csv")}
    main = {}
    for split in ("val", "test"):
        rows = read_csv(f"shortcut_sets_{split}_laion_maki.csv")
        main[split] = {r["method"]: r for r in rows}
    b3 = read_csv("b3_independent_scenes_laion.csv")
    b3_by = {r["method"]: r for r in b3}

    doc = K.new_doc(header_text="深圳大学本科毕业设计（论文）开题报告")

    # ---------------- 封面 ----------------
    K.cover(
        doc,
        "深圳大学本科毕业设计（论文）开题报告",
        "Transformer 大模型图像分类中的\n背景依赖分析与抑制研究",
        "——基于冻结 CLIP 的水面/陆地背景捷径定位与并集抑制",
        [
            ("学　　院", "（待填）"),
            ("专　　业", "电子信息工程"),
            ("姓　　名", "（待填）"),
            ("学　　号", "（待填）"),
            ("指导教师", "（待填）"),
            ("日　　期", "2026 年 12 月"),
        ],
        footer_note="本稿为初稿，数据截至 2026-12-01；正式提交前请按学院模板补充封面信息、"
                    "参考文献格式与导师意见。",
    )

    # ---------------- 一、研究背景与意义 ----------------
    K.h1(doc, "一、研究背景与意义")

    K.h2(doc, "1.1 研究背景")
    K.p(doc, "近年来，Vision Transformer（ViT）把图像切成 patch 序列，用 Transformer 编码器"
             "建模全局关系，成为视觉大模型的主流骨架[1][6]。CLIP 在此基础上用大规模图文"
             "对比学习，把图像和文本映射到同一语义空间，从而支持零样本分类：给定类别文本，"
             "取图像向量与文本向量余弦相似度最大的类别[2]。这类模型不针对下游数据训练，"
             "部署成本低，但它的判别依据并不一定来自目标物体，也可能来自与类别虚假相关的"
             "背景线索。")
    K.p(doc, "Waterbirds 是研究该问题的经典数据集：水鸟多出现在水面，陆鸟多出现在陆地，"
             "鸟的类别与背景高度相关[3]。把四组（水鸟·水面、水鸟·陆地、陆鸟·陆地、"
             "陆鸟·水面）分开统计，总体准确率可能很高，但最差组准确率（Worst-Group "
             "Accuracy，WGA）会暴露模型对少数组的失败。任务书要求在本数据上分析背景依赖，"
             "并对背景相关注意力头进行定位与抑制，因此本课题不训练、不微调，只在冻结的"
             "CLIP 上做前向推理与头部干预。")

    K.h2(doc, "1.2 问题提出")
    K.p(doc, "现有工作常把“背景”当作一个整体，直接抑制一组“背景头”。但 Waterbirds 实际上"
             "存在两条方向相反的捷径：水面捷径是“陆鸟出现在水面→被误判为水鸟”，陆地捷径是"
             "“水鸟出现在陆地→被误判为陆鸟”。两条捷径对应的注意力头是否相同、重合多少、"
             "并集抑制是否比 LTC 原方案更好，目前缺少在同一权重、同一 k、同一操作下的对照。")
    K.p(doc, "此外，抑制背景头会不会损伤模型对“通用背景”的识别，也需要分开回答："
             "B1 原图、B2 去前景背景图都来自 Waterbirds，背景分布相同；B3 独立场景则用"
             "完全不在 Waterbirds/CUB 里的水面/陆地场景图，检验抑制后的外部效度。"
             "如果只看 B1/B2，无法区分“真的损伤通用背景识别”还是“只在 Waterbirds 口径下掉分”。")

    K.h2(doc, "1.3 研究意义")
    K.p(doc, "本课题的意义有三点。第一，方法上把“背景捷径”拆成水面/陆地两条，分别定位"
             "头集合并分析重合，再取并集联合抑制，比笼统的“背景头”更细，也能解释两条捷径"
             "是否共享同一批头。第二，评测上坚持同 k、同操作、只换选头集合，并把换景分数、"
             "B1/B2/B3 背景识别作为“代价”口径，避免只报总体准确率。第三，工程上全程冻结、"
             "不训练，8 GB 显存即可完成，实验链、CSV、日志和脚本可复现，符合本科毕业设计"
             "“可信、可追溯”的定位，而不是追求 SOTA。")

    # ---------------- 二、国内外研究现状 ----------------
    K.h1(doc, "二、国内外研究现状")

    K.h2(doc, "2.1 视觉大模型与零样本分类")
    K.p(doc, "ViT 将图像表示为 patch token 序列，用多头自注意力建模 token 间关系，"
             "在足够数据上可超过 CNN[1]；Transformer 的自注意力与多头机制见[6]。"
             "CLIP 用图像塔和文本塔的对比学习，把分类转化为图文相似度匹配，"
             "无需下游训练即可零样本分类[2]。ResNet 的残差连接为深层视觉网络提供了稳定的"
             "优化基础[7]，也是理解 ViT 残差流的前置知识。本课题的主干就是冻结的 CLIP "
             "ViT-B/16：图像经 12 层、12 头编码得到 CLS 向量，再与类别文本向量做余弦相似度。")

    K.h2(doc, "2.2 虚假相关与组鲁棒性")
    K.p(doc, "GroupDRO 等工作指出，当训练分布中类别与背景、属性虚假相关时，模型在少数组上"
             "会显著退化；Waterbirds 用四组和最差组准确率量化这一现象[3]。传统做法多依赖"
             "组标签重训练或分布鲁棒优化，需要改动模型参数。本课题反其道而行：模型完全冻结，"
             "只在推理期定位并抑制背景相关头，研究“不改权重能改善多少”。")

    K.h2(doc, "2.3 CLIP 可解释性与注意力头干预")
    K.p(doc, "TextSpan 把 CLIP 的图像 CLS 表示精确分解为“初始残差 + 各层注意力头贡献 + "
             "各层 MLP 贡献”，为头级归因提供了可计算的基础[4]。Locate then Correct（LTC）"
             "进一步用投影残差流（PRS）定位虚假关联头，并通过 mean ablation（MA）抑制、"
             "knowledge injection（KI）增强目标类方向[5]。本课题复用 LTC 官方代码的 PRS 与"
             "MA+KI 实现，但把“虚假头”拆成水面/陆地两套，再做并集与同 k 对照。")

    K.h2(doc, "2.4 现有工作的不足")
    K.p(doc, "综合来看，现有工作存在四点不足：①背景捷径多作为单一因素处理，未分别定位"
             "水面/陆地两套头；②缺少“同 k、同操作、只换选头集合”的并集 vs LTC 对照，"
             "不同 k 的比较无法回答“并集是否更好”；③背景识别代价多用 Waterbirds 内部口径，"
             "缺少独立场景 B3；④多数方法需要训练或组标签，冻结模型推理期干预的系统评测较少。"
             "本课题围绕这四点展开。")

    # ---------------- 三、研究内容与目标 ----------------
    K.h1(doc, "三、研究内容与目标")

    K.h2(doc, "3.1 研究对象与边界")
    K.p(doc, "研究对象是冻结的 CLIP ViT-B/16。主线权重采用 LAION laion2b_s34b_b88k"
             "（官方代码默认、基线 WGA 更高），OpenAI ViT-B/16 只作骨干敏感性参照。"
             "数据为 Waterbirds 11,788 张（train/val/test = 4,795/1,199/5,794）。"
             "全程不训练、不微调，只做前向推理和头部干预；只声称头级归因与抑制，"
             "不声称发现完整机制回路。")

    K.h2(doc, "3.2 研究内容")
    K.bullet(doc, "（1）基线与评测体系：零样本分类、四组准确率、WGA、同前景换景分数、"
                  "背景识别 B1 原图 / B2 去前景 / B3 独立场景。", marker="①")
    K.bullet(doc, "（2）两条捷径头定位：用 TextSpan 式头级评分，把 144 个头的贡献投影到"
                  "背景/前景文本方向，分别按水面负组（landbird_on_water）和陆地负组"
                  "（waterbird_on_land）选 top-k，并分析两方向重合与 Spearman 相关。", marker="②")
    K.bullet(doc, "（3）并集联合抑制与同 k 对比：两方向头集去重后截到 k，作为并集；"
                  "与水面单独、陆地单独、LTC-3heads、随机抑制在相同 k、相同操作下比较；"
                  "随机对照至少 3 个种子报均值±标准差。", marker="③")
    K.bullet(doc, "（4）代价分析：用换景分数、B1/B2/B3 背景识别复评抑制后的收益与代价，"
                  "把“背景识别下降”解释为代价而不是方法失败。", marker="④")
    K.bullet(doc, "（5）可复现代码与实验账本：所有数字可追溯到 CSV 的一行、一条命令和一个"
                  "run_id；提供一键复现入口与日志。", marker="⑤")

    K.h2(doc, "3.3 研究目标")
    K.p(doc, "目标是回答三个问题：RQ1，能否在冻结 CLIP 中分别、稳定地定位水面捷径与陆地"
             "捷径的注意力头？RQ2，在相同 k、相同 MA+KI 操作下，并集抑制能否优于 LTC 原方案"
             "与随机抑制？RQ3，抑制背景头对通用背景识别的代价有多大、是否具有方向性？"
             "最终形成主结果表、主图、可复现代码和论文初稿。")

    K.h2(doc, "3.4 拟解决的关键问题")
    K.p(doc, "关键问题包括：①两条捷径的头集合是否重合，重合比例如何度量；②并集去重后"
             "不足 k 时如何降 k 并重跑所有组；③MA 与 KI 必须在所有对比臂上统一，否则会变成"
             "“MA vs MA+KI”两个变量同变；④test 只评一次，选头/选 k 全部在 val 完成；"
             "⑤B3 数据与许可、场景级标签的局限需要在论文中如实说明。")

    # ---------------- 四、技术路线与方案 ----------------
    K.h1(doc, "四、技术路线与方案")

    K.h2(doc, "4.1 总体路线")
    K.p(doc, "技术路线分 9 个环节：冻结模型与数据 → 零样本基线 → 前景掩码与同前景换景 → "
             "两类捷径诊断 → TextSpan 式头级评分 → 水面捷径头定位 → 陆地捷径头定位 → "
             "重合分析与并集联合抑制 → 同 k 对比评测。路线见图 1，各环节的输入/输出见表 1。")
    fig(doc, KAITI / "图_技术路线.png", "图 1　技术路线：9 个环节（2026-11-30 绘制）", width=15.2)
    K.hint(doc, "注：图 1 为 2026-11-30 版本，其中 ④ 的“B3 待补”已于 2026-12-01 补完，"
                "结果见表 4；正式提交前会把图中文字同步为“B3 已补”。")

    K.caption(doc, "表 1　技术路线各环节与产出", above=True)
    K.table(doc, ["环节", "主要工作", "产出"], [
        ["① 冻结模型与数据", "加载 LAION CLIP ViT-B/16；Waterbirds 11,788；全程冻结", "基线环境、数据清单"],
        ["② 零样本基线", "固定 prompt，val/test 评测四组与 WGA", "基线 CSV、四组准确率"],
        ["③ 掩码 + 换景", "CUB 掩码去鸟；LaMa 修补 donor；前景像素不变", "换景样本、QC 报告"],
        ["④ 两类捷径诊断", "B2 误差分析；B1/B2/B3 背景识别", "误差表、B3 独立场景对比"],
        ["⑤ 头级评分", "CLS 分解到 144 头，投影到背景/前景方向", "头分数 CSV、热图"],
        ["⑥ 水面头定位", "landbird_on_water 负组对比，top-k", "水面头集合、稳定性"],
        ["⑦ 陆地头定位", "waterbird_on_land 负组对比，top-k", "陆地头集合、重合分析"],
        ["⑧ 并集 + MA/KI", "去重截 k；PRS 口径 MA+KI；全组统一", "union 抑制结果"],
        ["⑨ 同 k 对比", "union vs 单独 vs LTC-3heads vs random（≥3 seeds）", "主表、主图、结论"],
    ], widths=[3.0, 9.4, 3.8], font_size=8.5, header_bg="E7E6E6", first_col_bold=True)

    K.h2(doc, "4.2 关键方法")
    K.p(doc, "（1）头级分解。按 TextSpan 的思路，CLIP 图像 CLS 可写成初始残差、各层注意力头"
             "贡献与各层 MLP 贡献之和：CLS = z0 + Σ_l Σ_h Attn(l,h) + Σ_l MLP(l)。每个头的"
             "贡献投影到“背景 vs 前景”文本方向，得到头级分数；再按负组对/错样本的分数差"
             "选头，避免只按总体平均。")
    K.p(doc, "（2）并集构造。水面、陆地各取 top-k，按分数去重后截到 k；若并集小于 k，"
             "则在验证集把 k 降到并集大小并重跑所有组。本文主线 k=3，并集头集合为"
             "L11H6 / L0H10 / L10H10。")
    K.p(doc, "（3）抑制操作。主表采用 LTC 官方 PRS 口径的 mean ablation（MA）：把选中头的"
             "512 维贡献替换为训练集均值；KI 用官方 rs_ortho，目标头固定 Z_Y=[(11,5),(10,2)]、"
             "accept_no=2。所有对比臂统一加 KI，避免“只给 LTC 加 KI”造成两个变量同变。")
    K.p(doc, "（4）同 k 对比。union、水面单独、陆地单独、LTC-3heads、随机抑制均用 k=3、"
             "同一 MA+KI 操作、只换抑制头集合；随机对照 3 个种子，报均值±标准差；"
             "test 只评一次，选头/选 k 只在 val 完成。")

    K.h2(doc, "4.3 实验设置")
    K.caption(doc, "表 2　主要实验设置", above=True)
    K.table(doc, ["项", "设置"], [
        ["模型", "LAION laion2b_s34b_b88k（OpenCLIP ViT-B/16），冻结、fp32"],
        ["数据", "Waterbirds 11,788：train 4,795 / val 1,199 / test 5,794"],
        ["文本提示", "A photo of a {class}（任务书/论文口径；无句号）"],
        ["干预", "PRS 口径 MA（ablate→均值）+ KI（rs_ortho, accept_no=2）"],
        ["k / 种子", "k=3；主种子 42；随机对照 seeds 0/1/2"],
        ["test 纪律", "test 只评一次；选头、选 k、调参全部在 val"],
        ["硬件", "RTX 4060 Laptop 8 GB；推理为主，无需训练"],
    ], widths=[3.0, 13.2], font_size=9, header_bg="E7E6E6", first_col_bold=True)

    K.h2(doc, "4.4 预实验结果")
    K.p(doc, "截至 2026-12-01，LAION 主线的基线、W7–W12 全流程、方案B（全组统一 MA+KI）"
             "val/test、换景/背景复评和 B3 独立场景均已完成。主表见表 3（单位 %）。")
    K.caption(doc, "表 3　LAION 主表：union vs LTC（同 k=3，MA+KI）", above=True)
    rows = []
    for split in ("val", "test"):
        by = main[split]
        b = by["baseline"]
        rows.append([f"baseline·{split}", "—", pct(b["overall"]), pct(b["wga"])]
                    + [pct(b[c]) for c, _ in GROUP_COLS])
        for method, label in (("MA+KI-water", "水面 top-3 + KI"),
                              ("MA+KI-land", "陆地 top-3 + KI"),
                              ("MA+KI-union", "union + KI（主方法）"),
                              ("MA+KI-ltc", "LTC-3heads + KI（对照）")):
            r = by[method]
            rows.append([f"{label}·{split}", heads(r["bias_heads"]), pct(r["overall"]),
                         pct(r["wga"])] + [pct(r[c]) for c, _ in GROUP_COLS])
        rands = [by[f"MA+KI-random_seed{i}"] for i in range(3)]
        rows.append([f"随机 top-3 + KI·{split}（3 seeds）", "—",
                     pm([float(r["overall"]) for r in rands]),
                     pm([float(r["wga"]) for r in rands])] + ["—"] * 4)
    K.table(doc, ["设置", "抑制头", "总体", "WGA", "水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"],
            rows, widths=[3.2, 3.0, 1.8, 1.8, 1.5, 1.5, 1.5, 1.5],
            font_size=8, header_bg="E7E6E6", first_col_bold=True)

    b1 = base["val"]
    K.p(doc, f"基线：val 总体 {pct(b1['overall_acc'])}%、WGA {pct(b1['wga'])}%；"
             f"test 总体 {pct(base['test']['overall_acc'])}%、WGA {pct(base['test']['wga'])}%。"
             "按 WGA，test 为 LTC 73.13 > union 71.71 ≈ water 71.49 > random 66.92；"
             "union 的总体略高于 LTC（78.70 vs 78.56），但 WGA 低 1.42 个百分点。"
             "结论必须如实写成负结果：在本数据、本 k 下，并集抑制未胜 LTC；"
             "主表方法仍按任务书用 union，LTC 只作对照，不能因 LTC 指标更高就换主线。")

    K.page_break(doc)
    K.p(doc, "背景识别的代价用 B3 独立场景补充。数据为 Intel Image Classification 的 "
             "seg_test（510 张 sea 作水面、510 张 forest/glacier/mountain 作陆地），"
             "与 Waterbirds/CUB 完全独立；该数据只用于评测，不参与选头/选 k。结果见表 4。")
    K.caption(doc, "表 4　B3 独立场景背景识别：抑制前后", above=True)
    rows = []
    for method, label in (("baseline", "baseline"),
                          ("water", "水面 top-3"), ("land", "陆地 top-3"),
                          ("union", "并集 union"), ("ltc", "LTC-3heads")):
        r = b3_by[method]
        rows.append([label, heads_b3(r["heads"]), pct(r["bg_acc"]), pct(r["acc_water_bg"]),
                     pct(r["acc_land_bg"]), pct(r["pred_water_rate"]),
                     f"{float(r['delta_bg_acc']) * 100:+.2f}"])
    rands = [b3_by[f"random_seed{i}"] for i in range(3)]
    rows.append(["随机（3 seeds）", "—", pm([float(r["bg_acc"]) for r in rands]),
                 pm([float(r["acc_water_bg"]) for r in rands]),
                 pm([float(r["acc_land_bg"]) for r in rands]),
                 pm([float(r["pred_water_rate"]) for r in rands]),
                 f"{statistics.mean(float(r['delta_bg_acc']) for r in rands) * 100:+.2f}"])
    K.table(doc, ["方法", "抑制头", "整体", "水面", "陆地", "预测水面", "Δ"],
            rows, widths=[3.0, 3.4, 1.8, 1.8, 1.8, 1.8, 1.3],
            font_size=8, header_bg="E7E6E6", first_col_bold=True)
    fig(doc, FIG / "fig_b3_independent_scenes.png",
        "图 2　B3 独立场景：抑制背景头前后的背景识别", width=15.0)
    K.p(doc, "B3 结论：baseline 整体 88.73%，水面 91.57%、陆地 85.88%；水面/陆地/并集抑制后"
             "整体降到 85.59/85.78/85.69（约 −3pp），LTC 降到 83.63（−5.10pp），随机组 88.53"
             "（−0.20pp）。下降主要集中在陆地背景（−7.6~−9.6pp），水面背景不降反升，"
             "预测为水面的比例从 52.84% 升到 57.35~59.51%。这说明抑制背景头确实损伤通用背景"
             "识别，但代价是方向性的；随机抑制几乎不掉，排除了“任意削 3 个头”的解释。")

    # ---------------- 五、可行性分析 ----------------
    K.h1(doc, "五、可行性分析")

    K.h2(doc, "5.1 数据与算力")
    K.p(doc, "Waterbirds 11,788 张与 CUB 前景掩码 11,788 个已就位；LAION/OpenAI 权重均已缓存；"
             "B3 使用 Intel Image Classification seg_test 的 1,020 张场景图（本地评测，图片不进 git）。"
             "实验以推理为主，RTX 4060 Laptop 8 GB 足够；无需 CUDA Toolkit，也无需训练。")

    K.h2(doc, "5.2 代码与复现")
    K.p(doc, "项目已有按编号组织的脚本（最大到 48）、run_all.py 一键入口、单元测试与实验账本审计；"
             "LTC 官方仓库已在 third_party/CLIP_LTC，PRS 与 MA+KI 已按论文主线跑通。"
             "所有关键指标写入 code/results/csv/，日志写入 code/results/logs/，"
             "论文数字可以追溯到 CSV、命令和 run_id。")

    K.h2(doc, "5.3 理论基础")
    K.p(doc, "已完成 ViT、CLIP、GroupDRO/Waterbirds、Attention 的阅读与笔记；TextSpan、LTC "
             "已读中英对照稿，精读笔记与手推待补。已掌握多头注意力、残差/LayerNorm、"
             "CLS 分解与 MA/KI 的基本推导，能够解释“抑制头=替换 out_proj 前的头输出”"
             "而不是改残差流维度。")

    K.h2(doc, "5.4 风险与对策")
    K.caption(doc, "表 5　主要风险与对策", above=True)
    K.table(doc, ["风险", "表现", "对策"], [
        ["LAION 基线偏置较弱", "WGA 起点 55.64%，可提升空间小；union 增益有限",
         "如实报告负结果；用 WGA/四组/换景/B3 多口径，不只报总体"],
        ["选头稳定性偏低", "5 折重采样 ρ≈0.19/0.10，top-5 仅 1/5",
         "多次重采样、随机对照、谨慎表述；不把单次排名当结论"],
        ["B3 场景级标签", "部分陆地含冰川融水、水面含海岸；许可为 copyright-authors",
         "论文写明场景级与许可；数据不进 git；必要时再用分割数据复验"],
        ["test 纪律", "重复评 test 会使结果作废",
         "选头/选 k 只在 val；test 预登记、只评一次；已评次数写入文档"],
        ["开题时间与模板", "12-15 与 12-30 冲突；学院模板未到",
         "12-15 内部初稿、12-20 v1.0、12-28 定稿；模板到位后套格式"],
    ], widths=[3.2, 7.0, 6.0], font_size=8.5, header_bg="E7E6E6", first_col_bold=True)

    # ---------------- 六、进度安排 ----------------
    K.h1(doc, "六、进度安排")
    K.p(doc, "按 27 周计划（W1=2026-11-23 所在周，2027-05-30 结束），六个里程碑如下。"
             "当前为第 2 周，实验进度提前：M2、M3 已完成，M4 的主要结果已冻结，"
             "只剩重复实验与主图补齐。")
    cap6 = K.caption(doc, "表 6　27 周进度与里程碑", above=True)
    cap6.paragraph_format.keep_with_next = True
    K.table(doc, ["阶段", "周次", "时间", "主要工作", "里程碑"], [
        ["一、环境/文献/开题", "W1–W3", "2026-11-23~12-13", "环境、数据、CLIP 跑通、文献、开题报告", "M1 开题"],
        ["二、基线/换景冻结", "W4–W6", "2026-12-14~2027-01-03", "基线、掩码、换景、B1/B2/B3、诊断报告", "M2"],
        ["三、干预打通", "W7–W10", "2027-01-04~01-31", "两条捷径选头、重合、并集、MA+KI、选 k", "M3"],
        ["四、主结果冻结", "W11–W14", "2027-02-01~02-28", "test 六组、同 k、换景/背景复评、重复实验", "M4"],
        ["五、论文初稿", "W15–W18", "2027-03-01~03-28", "补充消融、错配组、局限、论文初稿", "M5"],
        ["六、定稿/答辩", "W19–W27", "2027-03-29~05-30", "修改、查重、送审、答辩、归档", "M6"],
    ], widths=[3.6, 2.0, 4.2, 4.6, 1.8], font_size=8.5, header_bg="E7E6E6", first_col_bold=True)
    K.p(doc, "近期安排：2026-12-15 前完成开题报告内部初稿；12-20 前形成 v1.0；12-28 前定稿；"
             "12-30 前提交（以导师确认的截止日期为准）。同期回填进度追踪表、完成 TextSpan/"
             "Wang/LTC 精读，并为英文翻译选文做准备。")

    # ---------------- 七、预期成果 ----------------
    K.h1(doc, "七、预期成果")
    K.bullet(doc, "（1）毕业论文一篇：约 2 万字，含绪论、相关工作、方法、实验、讨论与结论；"
                  "主表、主图、换景与 B1/B2/B3 代价分析齐全。", marker="①")
    K.bullet(doc, "（2）开题报告、英文文献翻译稿、答辩 PPT 与演示脚本各一份。", marker="②")
    K.bullet(doc, "（3）可复现代码与实验材料：编号脚本、run_all.py、CSV 账本、日志、"
                  "数据/权重说明；换机按 README 可重建。", marker="③")
    K.bullet(doc, "（4）预期结论：两条捷径头可分别定位且存在重合；同 k 下 union 未胜 LTC，"
                  "如实作为负结果；背景识别代价主要是陆地背景，随机对照几乎不掉。", marker="④")
    K.bullet(doc, "（5）形成“定位—重合—并集—同 k—代价”的完整证据链，为后续更大模型/更多"
                  "场景的验证提供可复用的实验框架。", marker="⑤")

    # ---------------- 参考文献 ----------------
    K.h1(doc, "参考文献（初稿，待补齐）")
    K.p(doc, "说明：以下引用名严格对应 paper/05_文献/00_原文PDF/ 下的实际 PDF 文件名"
             "（去掉 .pdf）。任务书 19 篇完整清单见 docs/03 与 paper/05_文献/文献笔记汇总.md；"
             "尚未收到 PDF 的条目按补充清单标【AI 检索补充】/【待补】，初稿不编造 DOI、页码。")
    refs = [
        "Transformers for Image Recognition at Scale",
        "CLIP",
        "Distributionally Robust Neural Networks for Group Shifts",
        "Interpreting CLIP's Image Representation via Text-Based Decomposition",
        "3-Locate then Correct Debiasing Attention Heads in CLIP",
        "Attention Is All You Need",
        "ResNet",
    ]
    for i, r in enumerate(refs, 1):
        K.p(doc, f"[{i}] {r}. 本地 PDF：paper/05_文献/00_原文PDF/{r}.pdf", indent=False, size=10.5)

    K.save(doc, OUT)
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
