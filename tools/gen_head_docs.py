# -*- coding: utf-8 -*-
"""gen_head_docs.py —— 生成两份选头说明文档

    paper/00_开题/选头指标说明_2026-12-06.docx
        给导师解释：PRS 是什么、选头指标是什么、以 L11H6 为例的完整流程
    paper/00_开题/选头结果与对比_2026-12-06.docx
        选头结果（水面/陆地/并集）、LTC 官方头、重合与对比、单头 197×64 形态

数字从 code/results/csv/head_metric_detail_laion.csv 读取，不手抄。
图：paper/03_图表/fig_head_selection_flow.png、
    fig_head_metric_detail_laion.png（在 code/results/figures/w7/）、
    fig_head_sets_overlap.png、fig_head_L11H6_197x64.png

用法：
    F:\\python\\python.exe tools/gen_head_docs.py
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
OUT_A = ROOT / "paper" / "00_开题" / "选头指标说明_2026-12-06.docx"
OUT_B = ROOT / "paper" / "00_开题" / "选头结果与对比_2026-12-06.docx"

WATER = ["L11H6", "L10H10", "L4H2"]
LAND = ["L0H10", "L11H6", "L0H2"]
UNION = ["L11H6", "L0H10", "L10H10"]
LTC = ["L10H10", "L11H3", "L11H6"]
HEADS = ["L11H6", "L10H10", "L4H2", "L0H10", "L0H2", "L11H3"]


def title(doc, text, size=22):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)


def subtitle(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    p.paragraph_format.space_after = Pt(14)


def heading(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(17)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)


def subheading(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(13.5)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)


def fig(doc, path, caption, width):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.add_run().add_picture(str(path), width=Cm(width))
    K.caption(doc, caption)


def read_detail():
    with open(CSV / "head_metric_detail_laion.csv", "r",
              encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    d = {}
    for r in rows:
        d[(r["head"], r["metric"], r["direction"])] = r
    return d


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b), len(a | b), len(a & b) / len(a | b)


# ---------------------------------------------------------------- 文档 A
def doc_a(detail):
    doc = K.new_doc(header_text="毕业设计 · 选头指标说明 · 2026-12-06")
    title(doc, "注意力头选择指标说明")
    subtitle(doc, "——以 LAION ViT-B/16 的水面捷径头 L11H6 为例")

    heading(doc, "1、先给结论")
    K.p(doc, "本课题的选头流程分两层：**PRS 是“逐头表征分解”，不是一个标量分数**；"
             "在分解得到的每个头的 512 维贡献上，再用**背景方向分**选出水面/陆地/并集"
             "抑制头集合。LTC 对照臂的 3 个头是论文/官方代码的固定头，不是本项目重新"
             "选出来的。")
    K.p(doc, "因此，答辩时若被问“你们用什么指标选头”，准确的回答是：**先用 PRS 把 CLIP "
             "的图像向量精确拆到 144 个头，再用“头对背景概念方向的净投影”排序取 top-3**；"
             "另外用 LTC 的负组对比分做捷径定位与诊断。")

    heading(doc, "2、PRS 分解是什么")
    K.p(doc, "CLIP ViT-B/16 的视觉塔有 12 个 block，每个 block 是“多头注意力 + MLP”的"
             "残差结构。把 CLS 的更新逐层、逐头拆开，可以得到精确的线性分解：")
    K.code_block(doc,
                 "z_12[CLS] = z_0[CLS] + sum_l a_l[CLS] + sum_l m_l[CLS]\n"
                 "a_l[CLS]  = sum_h sum_j o_{l,h,j}\n\n"
                 "c_{l,h} = Proj( (sum_j o'_{l,h,j} - mu/((2L+1)*197*12)) * gamma/sigma ) / ||f||\n\n"
                 "闭合关系：sum_{l,h} c_{l,h} + sum_l c_mlp,l + c_z0 = f / ||f||")
    K.p(doc, "其中 `o_{l,h,j}` 是第 l 层第 h 头对第 j 个 token 的加权 value，"
             "`c_{l,h}` 是该头映射到最终 512 维对比空间后的贡献。"
             "本项目实测闭合误差 **3.87e-07**，说明分解在数值上是精确的。")
    K.table(doc, ["对象", "形状", "含义"], [
        ["attns", "(N, 12, 12, 512)", "每张图、每层、每头一个 512 维贡献 c_{l,h}"],
        ["mlps", "(N, 13, 512)", "12 层 MLP 贡献 + 初始 CLS 贡献"],
        ["闭合检查", "标量", "max |sum(attn)+sum(mlp) - f/||f||| = 3.87e-07"],
    ], widths=[3.0, 4.6, 8.4], font_size=9, header_bg="E7E6E6")
    K.p(doc, "LTC 官方代码 `compute_prs.py` / `prs_hook.py` 做的是同一件事；"
             "区别只是官方改模型源码挂 hook，本项目用 open_clip 标准模块的 forward hook "
             "实现，数学口径一致。", space_after=6)

    heading(doc, "3、从 PRS 到选头指标")
    subheading(doc, "3.1 指标 A：背景方向分（本项目选头依据）")
    K.p(doc, "对负组内每个样本 i、每个头 (l,h)，计算它对“背景概念方向”减去“前景概念方向”"
             "的内积，再在负组上取平均：")
    K.code_block(doc,
                 "s_dir(i,l,h) = < c_{i,l,h}, u_dir - u_fg >\n"
                 "score_dir(l,h) = mean_{i in G_dir} s_dir(i,l,h)\n"
                 "               = mean<c,u_dir> - mean<c,u_fg>")
    K.p(doc, "方向由文本嵌入构造：`u_water` = water / water surface / lake / ocean；"
             "`u_land` = land / grass / ground；`u_fg` = bird / waterbird / landbird / "
             "feather / wing。负组：水面捷径看 landbird_on_water（组 3，train 184 张），"
             "陆地捷径看 waterbird_on_land（组 1，train 56 张）。")
    K.p(doc, "选头规则：每个方向按 `score_dir` 取 top-3；并集按“水面第 1、陆地第 1、"
             "水面第 2、陆地第 2……”轮流取并去重，截到 k=3，保证与 LTC、随机组同 k。")

    subheading(doc, "3.2 指标 B：负组对比分（LTC 口径，用于定位/诊断）")
    K.p(doc, "对每个样本、每个头，先算头对“预测类”相对“other 类”的 logit 贡献差：")
    K.code_block(doc,
                 "diff_{i,l,h} = <c_{i,l,h}, u_pred> - <c_{i,l,h}, u_other>\n"
                 "other = 真实类（判错时）；第二高类（判对时）\n\n"
                 "连续版：score_cont = mean(diff | 判错) - mean(diff | 判对)\n"
                 "LTC 官方 rank 版：score_ltc = w_share - c_share, 阈值 gamma = 1/非零头数")
    K.p(doc, "`w_share` / `c_share` 是该头在判错/判对子集中“144 头里排第 1”的占比。"
             "对应 LTC 论文 Eq. 5–7、10 的 one-hot 与 V_S = sigma(V_NW - V_NC)。"
             "这套分数更适合回答“哪些头在负组里最支持错误预测”，但会混入类别识别头；"
             "背景方向分更适合回答“哪些头对背景概念的净贡献最大”。")

    heading(doc, "4、以 L11H6 为例的完整选择流程")
    K.p(doc, "下面用最终被选入水面 top-3、并集和 LTC 的 **L11H6**（第 11 层第 6 头）"
             "走一遍流程。所有数字来自 train 上的组均值，test 不参与选头。")
    K.bullet(doc, "**第 1 步（输入）**：取水面捷径负组 landbird_on_water（组 3）的 184 张"
                  "训练图；每张图经过 ViT，得到 197 个 token（CLS + 196 patch）。", size=11)
    K.bullet(doc, "**第 2 步（PRS 分解）**：把 CLS 的 512 维表示拆到 144 个头，"
                  "L11H6 得到 184 个 512 维向量 c_{i,11,6}。", size=11)
    K.bullet(doc, "**第 3 步（两个投影）**：在这 184 张图上取平均，"
                  "得到 mean<c,u_water> = **+0.006551**，mean<c,u_fg> = **−0.001436**。", size=11)
    K.bullet(doc, "**第 4 步（相减）**：score = 0.006551 − (−0.001436) = **+0.007987**。", size=11)
    K.bullet(doc, "**第 5 步（排序）**：在全部 144 个头中排第 **1**，因此进入水面 top-3；"
                  "陆地方向它排第 2（+0.001726），所以也进入陆地 top-3；并集按轮流规则"
                  "取到它，最终并集为 L11H6 / L0H10 / L10H10。", size=11)
    K.bullet(doc, "**第 6 步（交叉检查）**：LTC 官方 3 头也包含 L11H6；它在负组对比分下"
                  "水面排第 3（σ=+0.008591），说明两套指标都认可它。", size=11)
    fig(doc, FIG / "fig_head_selection_flow.png",
        "图 1　背景方向分的选头流程（以 L11H6 为例）", width=16.0)
    K.p(doc, "把 6 个用到的头放在一起看，可以更直观地看到两套指标的区别：")
    rows = []
    for h in HEADS:
        w = detail[(h, "bg_direction", "water")]
        l = detail[(h, "bg_direction", "land")]
        rows.append([h, f"{float(w['score']):+.6f}", w["rank"],
                     f"{float(l['score']):+.6f}", l["rank"]])
    K.table(doc, ["头", "水面背景分", "水面排名", "陆地背景分", "陆地排名"],
            rows, widths=[3.2, 3.6, 2.8, 3.6, 2.8], font_size=9, header_bg="E7E6E6")
    K.p(doc, "一个对照例子：**L11H3** 的 mean<c,u_water> 很高（+0.009005），但 "
             "mean<c,u_fg> 更高（+0.011248），相减为 **−0.002243**（水面 rank 137），"
             "所以不会被“纯背景方向”选中；它在水面负组的 LTC rank 对比里却排第 1。"
             "这说明两套指标问的不是同一个问题：一个问“对背景概念的净贡献”，"
             "一个问“在判错负组里是否最支持预测类”。")
    fig(doc, ROOT / "code" / "results" / "figures" / "w7" / "head_metric_detail_laion.png",
        "图 2　6 个被选头的背景方向分与负组对比分逐头明细", width=13.2)

    heading(doc, "5、口径与边界")
    K.bullet(doc, "只在 **train** 上选头，test 不参与；k 在验证集上确定；"
                  "并集、LTC、随机组始终同 k=3、同操作。", size=11)
    K.bullet(doc, "当前 CSV 未做“类别方向正交化”（`--orthogonalize` 关闭）；"
                  "若打开，会从背景方向中再剔除 waterbird−landbird 的类别分量。", size=11)
    K.bullet(doc, "背景方向分是“头对文本概念方向的投影”，不是因果证明；LTC 对照臂的 3 个头"
                  "为官方固定头 [(10,10),(11,3),(11,6)]，不是本项目重选。本课题只声称头级"
                  "归因与抑制，不声称完整回路；对比口径为同 k、只换选头集合。", size=11)

    K.bullet(doc, "**复现**：逐头明细 `code/results/csv/head_metric_detail_laion.csv`；"
                  "脚本 `code/scripts/49_head_metric_detail.py`（clipbg 环境，只读 CSV "
                  "重画图）；上游 `22_shortcut_heads.py` / `24_background_heads.py`。", size=11)

    K.save(doc, OUT_A)
    print("OK ->", OUT_A)


# ---------------------------------------------------------------- 文档 B
def doc_b(detail):
    doc = K.new_doc(header_text="毕业设计 · 选头结果与对比 · 2026-12-06")
    title(doc, "选头结果、重合与单头形态")
    subtitle(doc, "LAION ViT-B/16 · train 选头 · k=3")

    heading(doc, "1、按背景方向分选出的头")
    K.p(doc, "水面与陆地各自取背景方向分 top-3；并集按“水面 1 → 陆地 1 → 水面 2 → "
             "陆地 2……”轮流取并去重，截到 k=3。三个集合如下：")
    rows = []
    for label, heads in (("水面", WATER), ("陆地", LAND), ("并集", UNION)):
        for i, h in enumerate(heads):
            direction = "water" if label in ("水面", "并集") and h != "L0H10" else "land"
            # 并集成员按各自最相关的方向展示分数
            if label == "并集":
                direction = "water" if h in WATER else "land"
            r = detail[(h, "bg_direction", direction)]
            note = ""
            if label == "并集":
                note = "水面分" if h in WATER else "陆地分"
            rows.append([label if i == 0 else "", h, f"{float(r['score']):+.6f}",
                         r["rank"], note])
    K.table(doc, ["集合", "头", "该方向 score", "144 头排名", "说明"], rows,
            widths=[2.2, 3.2, 3.8, 3.0, 4.0], font_size=9, header_bg="E7E6E6")
    K.p(doc, "水面 top-3：L11H6（+0.007987，rank 1）、L10H10（+0.006107，rank 2）、"
             "L4H2（+0.001685，rank 3）。陆地 top-3：L0H10（+0.001778，rank 1）、"
             "L11H6（+0.001726，rank 2）、L0H2（+0.001607，rank 3）。"
             "并集截到 k=3 后为 L11H6、L0H10、L10H10。")

    heading(doc, "2、LTC 官方选出的头")
    K.p(doc, "LTC 对照臂使用官方固定头 [(10,10),(11,3),(11,6)]，"
             "不是本项目用背景方向分重新选出的。它们在两套指标下的位置如下：")
    rows = []
    for h in LTC:
        bw = detail[(h, "bg_direction", "water")]
        bl = detail[(h, "bg_direction", "land")]
        nw = detail[(h, "neg_contrast", "water")]
        nl = detail[(h, "neg_contrast", "land")]
        rows.append([
            h,
            f"{float(bw['score']):+.6f} ({bw['rank']})",
            f"{float(bl['score']):+.6f} ({bl['rank']})",
            f"{float(nw['score']):+.6f} ({nw['rank']})",
            f"{float(nl['score']):+.6f} ({nl['rank']})",
        ])
    K.table(doc, ["头", "水面背景分（排名）", "陆地背景分（排名）",
                  "负组 σ 水面（排名）", "负组 σ 陆地（排名）"], rows,
            widths=[2.4, 4.0, 4.0, 3.4, 3.4], font_size=9, header_bg="E7E6E6")
    K.p(doc, "可以看到：LTC 的 L11H3 在水面背景分下 rank 137、陆地 rank 142，"
             "在负组 σ 下水面 rank 1；L10H10 在水面方向与负组对比分下都靠前（陆地背景分 rank 132）；L11H6 在背景方向分下"
             "水面 rank 1、陆地 rank 2。两套指标的重合是部分的，不是一一对应。")
    fig(doc, FIG / "fig_head_sets_overlap.png",
        "图 1　水面/陆地/并集/LTC 四个头集合的成员关系与两两 Jaccard", width=16.0)

    heading(doc, "3、重合与对比")
    pairs = [
        ("水面 – 陆地", WATER, LAND),
        ("水面 – LTC", WATER, LTC),
        ("陆地 – LTC", LAND, LTC),
        ("并集 – LTC", UNION, LTC),
        ("并集 – 水面", UNION, WATER),
        ("并集 – 陆地", UNION, LAND),
    ]
    rows = []
    for label, a, b in pairs:
        inter, uni, jac = jaccard(a, b)
        rows.append([label, "、".join(sorted(set(a) & set(b))) or "—",
                     f"{inter}/{uni}", f"{jac:.2f}"])
    K.table(doc, ["对比", "交集", "交集/并集", "Jaccard"], rows,
            widths=[4.2, 6.4, 3.0, 2.6], font_size=9, header_bg="E7E6E6")
    K.p(doc, "**水面 vs 陆地**：top-3 只共享 L11H6 一个头（Jaccard 0.20），"
             "说明两条捷径基本由两套不同的头承担。若把范围放宽到 top-10"
             "（负组对比分），交集也只有 1 个（L10H10），并集 19 个，"
             "Jaccard 0.053，两方向分数的 Spearman 相关为 **−0.8407**，"
             "进一步支持“两条捷径应分开定位、再求并集”。")
    K.p(doc, "**水面 vs LTC**：3 个头中共享 L11H6、L10H10 两个（Jaccard 0.50）。"
             "LTC 的 L11H3 在水面背景分下 rank 137，被“纯背景方向”排除；"
             "本项目的第 3 个头 L4H2 不在 LTC 集合里。")
    K.p(doc, "**陆地 vs LTC**：只共享 L11H6 一个（Jaccard 0.20）。"
             "L10H10 的陆地背景分 rank 132、L11H3 rank 142，说明 LTC 的 3 个头"
             "并不是陆地捷径头；陆地 top-3 的 L0H10、L0H2 也不在 LTC 中。")
    K.p(doc, "**并集 vs LTC**：共享 L11H6、L10H10 两个（Jaccard 0.50）。"
             "并集额外包含 L0H10（陆地 rank 1），但没有 L11H3。"
             "这正是主表“同 k=3、只换选头集合”对比的基础：并集覆盖了 LTC 的 2/3 个头，"
             "同时补入一个陆地捷径头。")

    heading(doc, "4、单个头的具体形态：L11H6 的 197×64")
    K.p(doc, "为了说明“一个头到底长什么样”，取一张 train 的陆鸟·水面图"
             "（img_id 238，组 3），加载 LAION ViT-B/16，提取 L11H6 的逐 token 输出。"
             "ViT-B/16 把 224×224 图像切成 14×14=196 个 patch，加 1 个 CLS 共 **197 个 "
             "token**；每个头 64 维，所以该头的输出是一个 **197×64** 的矩阵。")
    fig(doc, FIG / "fig_head_L11H6_197x64.png",
        "图 2　L11H6 在单张图上的 197×64 头输出、逐 token 模长与原图", width=16.0)
    K.p(doc, "这张图的读法：行是 197 个 query token（第 0 行 CLS，第 1–196 行是 patch），"
             "列是 64 个头维度；颜色是每个 token 经过该头后的 64 维输出值。"
             "该样本上矩阵的统计量为 mean −0.04271、std 0.62623、"
             "min −2.07690、max +1.93829。")
    K.p(doc, "**注意区分两个矩阵**：注意力权重 A 是 197×197（每个 query token 对 197 个 "
             "key token 的权重）；头输出 o = A·V 才是 197×64。选头分数不是直接对这个 "
             "197×64 取平均，而是先取 CLS 行（197 个 key 的加权和）得到 64 维，再经过 out_proj 的对应列块、"
             "LN_post 与 Proj，得到 512 维贡献 c，最后投影到背景方向。")
    K.table(doc, ["阶段", "形状", "说明"], [
        ["block 输入（LN_1 后）", "197 × 768", "CLS + 196 patch，每个 768 维"],
        ["该头 q / k / v", "197 × 64", "12 头并行，每头 64 维"],
        ["注意力权重 A", "197 × 197", "softmax 后的 query-key 权重"],
        ["头输出 o = A·V", "197 × 64", "每个 token 的 64 维输出（图 2 的热力图）"],
        ["取 CLS 行（197 个 key 加权和）", "64", "该头对 CLS 的贡献（未过 out_proj）"],
        ["out_proj + LN_post + Proj", "512", "PRS 贡献 c_{l,h}"],
    ], widths=[5.2, 3.4, 7.4], font_size=9, header_bg="E7E6E6")
    K.p(doc, "补充：这张图上 CLS 对 196 个 patch 的注意力最大值为 0.0322（patch 103），"
             "均值为 0.00455；逐 token 输出模长最大的 token 序号为 25、10、35、36、14。"
             "这些只用于说明该头在单图上的响应形态，不参与选头分数的计算。")

    heading(doc, "5、复现与文件")
    K.p(doc, "选头结果与逐头中间量：`code/results/csv/head_metric_detail_laion.csv`；"
             "197×64 原始矩阵：`code/results/csv/head_L11H6_tokens_x_channels.csv`；"
             "图：`paper/03_图表/fig_head_sets_overlap.png`、"
             "`fig_head_L11H6_197x64.png`。")
    K.p(doc, "复现命令：`F:\\anaconda\\envs\\clipbg\\python.exe code\\scripts\\49_head_metric_detail.py`"
             "（读 CSV 重画指标图）；"
             "`F:\\anaconda\\envs\\clipbg\\python.exe code\\scripts\\50_head_visual_example.py`"
             "（重新前向一张图，生成 197×64）。")

    K.save(doc, OUT_B)
    print("OK ->", OUT_B)


def main():
    detail = read_detail()
    doc_a(detail)
    doc_b(detail)


if __name__ == "__main__":
    main()
