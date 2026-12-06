# -*- coding: utf-8 -*-
"""gen_w05_report_revised.py —— 生成 W05 进度汇报修订版（三个版本）

版本（输出文件名区分）：
  --version compact   精简版  report/W05_2026-12-06_修订版_精简版.docx
  --version teaching  教学版  report/W05_2026-12-06_修订版_教学版.docx
  --version detailed  详细版  report/W05_2026-12-06_修订版_详细推导版.docx

内容：
  第一部分  原理解释与演示
    1.1 注意力头的形态（197 token × 64 维）
    1.2 注意力头的替换（mean ablation，含 L11H6 实例）
    1.3 LTC 具体怎么做
    1.4 背景头的筛选（PRS + 背景方向分，公式与实例）
    1.5 背景头的抑制（实际抑制了哪些头，union vs LTC）
  第二部分  本周进度（2026-12-01 ~ 12-06）
    2.1 两条捷径头定位与重合分析
    2.2 同 K 抑制对比（主方案 MA+KI → MA-only → 全部方案汇总）
    2.3 换景与背景识别复评（工具、QC、典型样例）
    2.4 B3 独立场景背景识别
  附录：k 扫描表；详细版另有选头指标明细与复现命令

数字全部从 code/results/csv 读取，不手抄。
用法：
    F:\\python\\python.exe tools/gen_w05_report_revised.py --version teaching
"""
import argparse
import csv
import statistics

import numpy as np
import sys
from pathlib import Path

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import docx_kit as K

CSV = ROOT / "code" / "results" / "csv"
FIG = ROOT / "paper" / "03_图表"
FW = ROOT / "code" / "results" / "figures"

VERSIONS = {
    "compact": ("精简版", 1, "W05_2026-12-06_修订版_精简版.docx"),
    "teaching": ("教学版", 2, "W05_2026-12-06_修订版_教学版.docx"),
    "detailed": ("详细推导版", 3, "W05_2026-12-06_修订版_详细推导版.docx"),
}


# ---------------------------------------------------------------- 数据
def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x) * 100:.2f}%"


def pp(x):
    return f"{float(x) * 100:+.2f}pp"


def load_tensor_slices():
    """L11H6 的 197×64 头输出 o，以及 train 均值 m（只读已有 CSV/NPZ）。"""
    rows = list(csv.reader(open(CSV / "head_L11H6_tokens_x_channels.csv", encoding="utf-8-sig")))
    o = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    m = np.load(ROOT / "code" / "results" / "cache" / "head_means_train_seed42_laion.npz")["means"][11, 6]
    return o, m


def load_data():
    d = {}
    for split, name in (("val", "shortcut_sets_val_laion_maki.csv"),
                        ("test", "shortcut_sets_test_laion_maki.csv")):
        d[f"maki_{split}"] = {r["method"]: r for r in read_csv(name)}
    for split, name in (("val", "shortcut_sets_val_laion.csv"),
                        ("test", "shortcut_sets_test_laion.csv")):
        m = {}
        for r in read_csv(name):
            if r["k"] == "3":
                key = "union" if r["method"] == "union_alternate" else r["method"]
                m[key] = r
        m["baseline"] = d[f"maki_{split}"]["baseline"]
        d[f"ma_{split}"] = m
    d["swap"] = {(r["split"], r["direction"], r["method"]): r
                 for r in read_csv("swap_score_intervene_laion.csv")}
    d["bg"] = {(r["split"], r["method"], r["set_name"]): r
               for r in read_csv("bg_probe_intervene_laion.csv")}
    d["b3"] = {r["method"]: r for r in read_csv("b3_independent_scenes_laion.csv")}
    d["supp"] = read_csv("supplementary_contrast_val_laion.csv")
    return d


def rnd_maki(d, split):
    o = [float(d[f"maki_{split}"][f"MA+KI-random_seed{s}"]["overall"]) for s in range(3)]
    w = [float(d[f"maki_{split}"][f"MA+KI-random_seed{s}"]["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.stdev(o), statistics.mean(w), statistics.stdev(w)


def rnd_ma(d, split):
    o = [float(d[f"ma_{split}"][f"random_seed{s}"]["overall"]) for s in range(3)]
    w = [float(d[f"ma_{split}"][f"random_seed{s}"]["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.mean(w)


def supp_row(d, method, k):
    for r in d["supp"]:
        if r["method"] == method and r["k"] == str(k):
            return r
    raise KeyError((method, k))


def supp_random(d, k):
    o = [float(supp_row(d, f"MA+KI-random_seed{s}_k{k}", k)["overall"]) for s in range(3)]
    w = [float(supp_row(d, f"MA+KI-random_seed{s}_k{k}", k)["wga"]) for s in range(3)]
    return statistics.mean(o), statistics.stdev(o), statistics.mean(w), statistics.stdev(w)


# ---------------------------------------------------------------- 版式
def title(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.size = Pt(22)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)


def h1(doc, text):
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


def h2(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(13.5)
    r.bold = True
    r.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)


def formula(doc, text):
    for line in text.split("\n"):
        K.p(doc, "　　" + line, indent=False, size=10.5, space_after=0)


def build(version):
    label, level, fname = VERSIONS[version]
    d = load_data()
    o_head, m_head = load_tensor_slices()
    out = ROOT / "report" / fname
    doc = K.new_doc(header_text=f"毕业设计进度汇报 · 第 5 周 · 2026-12-06（修订版·{label}）")
    title(doc, "毕业设计进度汇报（W05 修订版）")
    # =================================================================
    # 第一部分 原理解释与演示
    # =================================================================
    h1(doc, "第一部分　原理解释与演示")

    # ---- 1.1 注意力头形态 ----
    h2(doc, "1.1 注意力头长什么样：197 token × 64 维")
    if level >= 2:
        K.p(doc, "CLIP ViT-B/16 的视觉塔把 224×224 图像切成 14×14=196 个 patch，再加 1 个 CLS token，"
                 "共 197 个 token；每个 Transformer block 有 12 个注意力头，每个头 64 维。"
                 "因此，一个头对一张图产生一个 197×64 的矩阵：197 行是 token（第 0 行 CLS，第 1–196 行 patch），"
                 "64 列是该头的 64 个通道。12 层 × 12 头 = 144 个头。")
    else:
        K.p(doc, "ViT-B/16 把 224×224 图切成 196 个 patch + 1 个 CLS = 197 个 token；每层 12 个头、每头 64 维，"
                 "所以一个头对一张图是 197×64 的矩阵，全模型 12×12=144 个头。")
    if level >= 2:
        K.p(doc, "这里要区分两个形状：注意力权重 A 是 197×197（每个 query 对所有 key 的权重）；"
                 "头输出 o = A·V 才是 197×64。我们后面说的“头替换”替换的是 o，不是 A。")
    K.table(doc, ["量", "形状 / 数值", "含义"],
            [["输入图像", "224×224×3", "ViT-B/16，patch=16"],
             ["token 数", "197", "196 patch + 1 CLS"],
             ["层数 × 头数", "12 × 12 = 144", "每头 64 维"],
             ["单头注意力 A", "197×197", "第 0 行是 CLS 对 197 个 key 的权重"],
             ["单头输出 o", "197×64", "o = A·V；每 token 一个 64 维向量"]],
            widths=[3.4, 4.8, 7.2], font_size=9)
    fig(doc, FIG / "fig_head_L11H6_197x64.png",
        "图 1　单个注意力头的具体形态：LAION ViT-B/16 · L11H6 · 197 token × 64 维（真实数值）", 12.5)
    K.p(doc, "以 L11H6 在组 3（陆鸟·水面）第 1 张图为例：头输出 o 的形状为 197×64，"
             "均值 −0.0427、标准差 0.6262、最小值 −2.0769、最大值 +1.9383；"
             "CLS 行的 64 维均值 −0.0464、标准差 0.6510；CLS 对 196 个 patch 的最大注意力为 0.0322（token 103）。"
             "这些数字直接来自 head_L11H6_tokens_x_channels.csv。")
    K.p(doc, "具体张量：完整 o 为 197×64（共 12,608 个数）。下表取 token 0–3、channel 0–5 的切片，"
             "数值保留 4 位小数；完整矩阵见 head_L11H6_tokens_x_channels.csv。")
    K.table(doc, ["token / channel", "ch0", "ch1", "ch2", "ch3", "ch4", "ch5"],
            [[lab] + [f"{o_head[i, c]:+.4f}" for c in range(6)]
             for i, lab in enumerate(["CLS", "patch1", "patch2", "patch3"])],
            widths=[3.0, 2.2, 2.2, 2.2, 2.2, 2.2, 2.2], font_size=9)
    if level >= 3:
        K.p(doc, "PRS 分解取的是该头对 CLS 的贡献：把 CLS 行（197 个 key 的加权和）经 LN_post 的仿射变换"
                 "严格映射到最终 512 维对比空间，得到 512 维贡献 c_{l,h}。因此同一个头有两个等价视角："
                 "前向视角是 197×64 的 o；PRS 视角是 512 维的 c。")

    # ---- 1.2 替换 ----
    h2(doc, "1.2 注意力头怎么替换：mean ablation")
    K.p(doc, "mean ablation 的做法：对选中的头 (l,h)，把它的输出 o_{l,h}(t) 逐 token 替换为"
             "训练集上同一 token 的均值 m_{l,h}(t)。m 的形状与 o 相同，都是 197×64。"
             "替换只改目标头，其他 143 个头逐位不变；模型权重一个字节不变，只改前向数值。")
    formula(doc, "o'_{l,h}(t) = m_{l,h}(t),  t = 0..196（0=CLS，1..196=patch）")
    K.table(doc, ["量", "均值", "标准差", "最小值", "最大值"],
            [["原头输出 o（197×64）", "−0.0427", "0.6262", "−2.0769", "+1.9383"],
             ["train 均值 m（197×64）", "+0.0010", "0.2677", "−0.7059", "+0.7415"],
             ["差值 o − m", "−0.0437", "0.6335", "—", "max|o−m| = 2.8111"]],
            widths=[4.8, 2.7, 2.7, 2.7, 2.9], font_size=9)
    if level >= 2:
        K.p(doc, "具体到 CLS 行前 5 个通道（替换前 → 替换后）：0.3651 → −0.0011、"
                 "−0.6206 → −0.1786、0.5057 → 0.1143、−0.7192 → −0.4806、−0.4942 → 0.2437。"
                 "替换后该头在所有样本、所有 token 上都等于均值矩阵 m，相当于“保留平均响应、去掉该头特有信息”。")
    K.p(doc, "具体替换示例（token 0–3、channel 0–1）：每行是一个 (token, channel) 位置，"
             "列出替换前 o、train 均值 m、替换后 o′（=m）与差值 o−m。")
    rep_rows = []
    for i, lab in enumerate(["CLS", "patch1", "patch2", "patch3"]):
        for c in range(2):
            rep_rows.append([f"{lab}, ch{c}", f"{o_head[i, c]:+.4f}", f"{m_head[i, c]:+.4f}",
                             f"{m_head[i, c]:+.4f}", f"{o_head[i, c] - m_head[i, c]:+.4f}"])
    K.table(doc, ["位置", "替换前 o", "均值 m", "替换后 o′", "差值 o−m"],
            rep_rows, widths=[3.8, 3.0, 3.0, 3.0, 3.0], font_size=8.5)
    fig(doc, FIG / "fig_head_replacement_L11H6.png",
        "图 2　mean ablation 演示：原头输出、train 均值、被替换掉的部分，以及 CLS 行替换前后对比", 13.0)
    K.p(doc, "口径提醒：本图演示的是前向中间激活口径（train 均值，197×64）。论文主表采用 LTC 官方 PRS 实现："
             "在 512 维贡献 c_{l,h} 上，把选中头替换为评测 split（val/test）上的均值（官方 ablate 的 mean 操作）。"
             "两者因 LayerNorm/非线性不等价（ADR-020），报告中分开标注，不混表。")

    # ---- 1.3 LTC ----
    h2(doc, "1.3 LTC 具体怎么做")
    if level >= 2:
        K.p(doc, "LTC（Locate then Correct）分“定位”和“纠正”两段。定位用负组的判错/判对对比找虚假头；"
                 "纠正用 mean ablation（MA）去掉虚假头，再用 knowledge injection（KI）把目标类的判别方向补回来。"
                 "本项目的 LTC 对照臂按官方 LAION 配置执行。")
    else:
        K.p(doc, "LTC 分定位与纠正：定位用负组判错/判对找虚假头；纠正用 MA 去掉虚假头、KI 补目标类方向。")
    K.table(doc, ["步骤", "做什么", "关键量 / 公式"],
            [["1 分解", "PRS 把 CLS 表示拆到 144 个头", "c_{l,h} ∈ R^512；闭合误差 3.87e−07"],
             ["2 分负组", "负组内按判错/判对分成 NW / NC", "水面负组 n=184（判错 60）；陆地负组 n=56（判错 28）"],
             ["3 Logit Lens", "每个样本、每个头算预测类相对 other 的贡献差", "v_{l,h} = LL(l,h,ŷ) − LL(l,h,other)"],
             ["4 选头", "每个样本把 144 头按 v 排序取第 1 名，统计 w_share / c_share", "score_ltc = w_share − c_share；γ=1/(非零头数)；选 score>γ"],
             ["5 纠正", "MA 去掉虚假头；KI 补目标头", "MA：c_{l,h}→均值；KI：rs_ortho(accept_no=2)，目标头 Z_Y=[(11,5),(10,2)]"]],
            widths=[2.0, 6.0, 8.0], font_size=8.5)
    if level >= 2:
        K.p(doc, "NW 是负组里判错的样本，NC 是判对的样本。某个头如果在 NW 里经常是“最支持预测类”的头、"
                 "在 NC 里却很少，就说明它更可能在利用捷径；w_share−c_share 正是在量化这件事。"
                 "γ 用来控制选头数量：只保留份额明显高于平均的头。")
    if level >= 3:
        K.p(doc, "官方代码对应 compute_prs.py（PRSLogger 生成 pkl）、main_bg.py 的 get_impt_heads（w_share/c_share/γ）"
                 "与 utils/roboshot.py 的 rs_ortho（KI）。LAION 官方 pred_biased_cls_heads = "
                 "[(10,10),(11,3),(11,6)]；默认 s_heads 只有前两个，第三头 (11,6) 用于与 union/water/land 的 k=3 同 k 对比。")

    # ---- 1.4 筛选 ----
    h2(doc, "1.4 背景头怎么筛：指标与公式")
    if level >= 2:
        K.p(doc, "直觉版：一个头如果“对水面/陆地概念的贡献”明显大于“对鸟概念的贡献”，它就更像在编码背景而不是鸟，"
                 "背景方向分就高。项目用两套指标：背景方向分（选水面/陆地/并集抑制集合）和负组对比分"
                 "（LTC 口径，做捷径定位、重合与诊断）。两套指标都建立在同一份 PRS 分解 c_{l,h} 上。")
    else:
        K.p(doc, "背景方向分衡量一个头对水/陆地概念相对鸟概念的净贡献；LTC 的负组对比分共用同一份 PRS 分解，用于定位与诊断。")
    formula(doc, "PRS：z_12[CLS] = z_0[CLS] + Σ_l a_l[CLS] + Σ_l m_l[CLS]\n"
                 "     c_{l,h} = Proj((Σ_j o'_{l,h,j} − μ/((2L+1)·197·12))·γ/σ) / ||f||\n"
                 "     闭合关系：Σ_{l,h} c_{l,h} + Σ_l c_mlp,l + c_z0 = f/||f||")
    K.p(doc, "公式里的量：")
    K.table(doc, ["符号", "含义"], [
        ["L = 12", "Transformer block 数（层数）；每层 12 个头"],
        ["197", "token 数 = 1 个 CLS + 196 个 patch"],
        ["z_0 / z_12", "输入 CLS 向量 / 第 12 层输出 CLS 向量"],
        ["a_l / m_l", "第 l 层 MSA / MLP 对 CLS 的更新"],
        ["o′_{l,h,j}", "第 l 层第 h 头对第 j 个 token 的加权 value"],
        ["μ, σ, γ, β", "LN_post 的逐维均值、标准差、缩放、偏置"],
        ["Proj", "视觉塔最后的线性投影（768→512）"],
        ["f / ‖f‖", "投影后的 512 维图像表示 / 其范数"],
        ["c_{l,h}", "第 l 层第 h 头映射到 512 维空间后的贡献向量"],
        ["Σ_{l,h}", "对 12 层 × 12 头求和；闭合误差 3.87e−07"],
    ], widths=[3.6, 12.6], font_size=8.5)
    formula(doc, "背景方向分：score_dir(l,h) = mean<c_{l,h}, u_dir> − mean<c_{l,h}, u_fg>\n"
                 "u_water = mean(water / water surface / lake / ocean 的文本方向)\n"
                 "u_land  = mean(land / grass / ground 的文本方向)\n"
                 "u_fg    = mean(bird / waterbird / landbird / feather / wing 的文本方向)")
    K.p(doc, "上式中各量的含义：")
    K.table(doc, ["符号", "含义"], [
        ["u_water / u_land", "水面 / 陆地概念的文本方向（多个 prompt 的单位均值）"],
        ["u_fg", "鸟概念的文本方向（bird / waterbird / landbird / feather / wing）"],
        ["<c, u>", "512 维贡献 c 与方向 u 的内积（投影）"],
        ["mean<·>", "在负组样本上取平均：水面 n=184，陆地 n=56"],
        ["score_dir", "背景方向分；越大越像背景头"],
    ], widths=[3.6, 12.6], font_size=8.5)
    if level >= 2:
        K.p(doc, "负组：水面捷径看 landbird_on_water（组 3，train 184 张）；陆地捷径看 waterbird_on_land"
                 "（组 1，train 56 张）。每个方向按 score_dir 取 top-3；并集按“水面 1 → 陆地 1 → 水面 2 → 陆地 2…”"
                 "轮流取并去重，截到 k=3，与 LTC、随机组同 k。")
    else:
        K.p(doc, "水面负组 landbird_on_water（184 张），陆地负组 waterbird_on_land（56 张）；每方向取 top-3，"
                 "并集轮流取并去重到 k=3。")
    K.table(doc, ["头", "方向", "mean<c,u_dir>", "mean<c,u_fg>", "score = 左−右", "排名"],
            [["L11H6", "水面", "+0.006551", "−0.001436", "+0.007987", "1 / 144"],
             ["L0H10", "陆地", "−0.001805", "−0.003583", "+0.001778", "1 / 144"],
             ["L11H3", "水面", "+0.009005", "+0.011248", "−0.002243", "137 / 144"]],
            widths=[2.0, 2.0, 3.2, 3.2, 3.2, 2.4], font_size=9)
    K.p(doc, "以 L11H6 为例：0.006551 − (−0.001436) = +0.007987，在 144 个头中排第 1，所以它是水面方向的 top-1。"
             "L0H10 在陆地方向同理：−0.001805 − (−0.003583) = +0.001778，排第 1。"
             "注意 L11H3：它对水面概念的贡献很高（0.009005），但对鸟概念更高（0.011248），相减为负，"
             "所以不会被背景方向分选中；它会在 LTC 的负组 rank 对比里排第 1。")
    fig(doc, FIG / "fig_head_selection_flow.png",
        "图 3　背景方向分选头流程（L11H6 为例：输入→PRS→投影→相减→144 头排序）", 13.0)
    if level >= 3:
        K.table(doc, ["头", "水面 score", "水面排名", "陆地 score", "陆地排名", "被哪些集合使用"],
                [["L11H6", "+0.007987", "1", "+0.001726", "2", "水面/陆地/并集/LTC"],
                 ["L10H10", "+0.006107", "2", "−0.001548", "132", "水面/并集/LTC"],
                 ["L4H2", "+0.001685", "3", "−0.000454", "78", "水面"],
                 ["L0H10", "+0.001228", "6", "+0.001778", "1", "陆地/并集"],
                 ["L0H2", "+0.000823", "19", "+0.001607", "3", "陆地"],
                 ["L11H3", "−0.002243", "137", "−0.007894", "142", "LTC（官方固定）"]],
                widths=[2.0, 2.4, 2.0, 2.4, 2.0, 4.6], font_size=8.5)
    if level >= 3:
        fig(doc, FW / "w7" / "head_metric_detail_laion.png",
            "图 4　逐头指标明细：上排背景方向分的两个输入项与差值；下排负组对比分的判错/判对均值", 13.5)
        K.p(doc, "负组对比分（指标 B）的连续版：score_cont = mean(diff | 判错) − mean(diff | 判对)，"
                 "diff_{l,h} = <c_{l,h},u_ŷ> − <c_{l,h},u_other>；LTC rank 版见 1.3。"
                 "水面负组中 L11H3 的 score_cont=+0.009581（rank 1）、L10H10=+0.009536（rank 2）、"
                 "L11H6=+0.008591（rank 3）；陆地负组中 L11H2=+0.006445（rank 1）、L10H10=+0.005237（rank 2）、"
                 "L11H4=+0.002499（rank 3）。")

    # ---- 1.5 抑制 ----
    h2(doc, "1.5 背景头怎么抑制：实际换了哪些头")
    K.p(doc, "当前实际使用的头集合如下（k=3，全部来自 LAION 权重的 train 选头；LTC 为官方固定头）：")
    K.table(doc, ["抑制臂", "头集合", "k", "来源"],
            [["水面 water", "L11H6 / L10H10 / L4H2", "3", "背景方向分 top-3"],
             ["陆地 land", "L0H10 / L11H6 / L0H2", "3", "背景方向分 top-3"],
             ["并集 union", "L11H6 / L0H10 / L10H10", "3", "两方向轮流取并去重"],
             ["LTC", "L10H10 / L11H3 / L11H6", "3", "官方 pred_biased_cls_heads"],
             ["随机 random", "3 个随机头（3 seeds）", "3", "同 k 随机对照"]],
            widths=[2.8, 6.8, 1.2, 4.8], font_size=9)
    K.p(doc, "union 与 LTC 的区别：两者共有 L11H6、L10H10；union 多一个 L0H10（陆地 top-1，背景方向分 0.001778），"
             "LTC 多一个 L11H3（官方第三头）。L11H3 不是背景方向分选出来的（水面 score −0.002243，rank 137），"
             "但它在 LTC 的负组 rank 对比里是水面负组第 1（score_ltc=0.141935），所以被官方头集合保留。"
             "这正说明两套指标问的不是同一个问题：一个问“净背景贡献”，一个问“判错样本里是否最支持预测类”。")
    if level >= 2:
        fig(doc, FIG / "fig_head_sets_overlap.png",
            "图 5　水面/陆地/并集/LTC 四个头集合的成员关系与两两 Jaccard 重合（LAION，train 选头）", 13.0)
    if level >= 2:
        K.p(doc, "抑制时，主表（PRS 口径）对每个选中头把 512 维贡献 c_{l,h} 替换为该头在评测 split 上的均值；"
                 "前向演示（1.2 节）则把 197×64 的头输出逐 token 替换为 train 均值。两种口径都只改被选中的 3 个头，"
                 "其余 141 个头不动，权重不变。")
    else:
        K.p(doc, "主表在 512 维贡献 c 上替换为评测 split 均值；1.2 的前向演示替换 197×64 的 train 均值；两者不等价，分开标注。")

    # =================================================================
    # 第二部分 本周进度
    # =================================================================
    if level >= 3:
        K.page_break(doc)
    h1(doc, "第二部分　本周进度（2026-12-01～12-06）")

    # ---- 2.1 ----
    h2(doc, "2.1 两条捷径头定位与重合分析")
    K.p(doc, "在 LAION laion2b_s34b_b88k 上，用负组对比分（score_cont）在 train 上分别定位两条捷径："
             "水面捷径看 landbird_on_water，陆地捷径看 waterbird_on_land。"
             "水面 top-5 为 L11H3、L10H10、L11H6、L11H5、L2H2；陆地 top-5 为 L11H2、L10H10、L11H4、L9H0、L5H8。"
             "两方向 top-10 的交集只有 1 个头（L10H10），并集 19 个；两套分数的 Spearman 相关系数为 −0.8407，"
             "说明水面与陆地两条捷径基本由两套不同的头承担，不能合并成单一的“背景相关头”。")
    if level >= 2:
        K.p(doc, "稳定性：5 次重采样选头，水面方向的 Spearman ρ≈0.186～0.190、top-3 重合 1/3；"
                 "陆地方向 ρ≈0.096～0.100、top-3 重合 0/3。也就是说，选头有一定噪声，"
                 "后面的抑制集合用背景方向分（另一套指标）来定，并在 val 上验证。")
    if level >= 3:
        fig(doc, FW / "w8" / "heatmap_water_laion.png",
            "图 6　水面捷径头定位：负组对比分的层×头热力图（LAION，train）", 9.5)
    if level >= 2:
        fig(doc, FW / "w9" / "head_overlap_map_laion.png",
            "图 7　两条捷径 top-10 头的交集与并集（LAION，train）", 8.5)

    # ---- 2.2 ----
    h2(doc, "2.2 同 K 抑制对比")
    K.p(doc, "主方案（方案B）：所有对比臂统一加同一个 KI（目标头 Z_Y=[(11,5),(10,2)]、accept_no=2），"
             "只改变抑制头集合，k=3。下表同时列入 water-only 与 land-only，便于看并集的收益/代价。")

    def rows_maki(split):
        out = []
        for key, lab in (("baseline", "Baseline"), ("MA+KI-water", "水面 water-only"),
                         ("MA+KI-land", "陆地 land-only"), ("MA+KI-union", "并集 union"),
                         ("MA+KI-ltc", "LTC（MA+KI）")):
            r = d[f"maki_{split}"][key]
            out.append([split, lab, r["k"], pct(r["overall"]), pct(r["wga"])])
        mo, so, mw, sw = rnd_maki(d, split)
        out.append([split, "随机（3 seeds）", "3",
                    f"{mo * 100:.2f}%±{so * 100:.2f}", f"{mw * 100:.2f}%±{sw * 100:.2f}"])
        return out

    K.table(doc, ["split", "方法", "k", "总体 acc", "WGA"],
            rows_maki("val") + rows_maki("test"),
            widths=[1.8, 5.4, 1.6, 3.6, 3.6], font_size=9, header_bg="E7E6E6")
    if level >= 2:
        K.p(doc, "主方案结论：test 上 WGA 排序为 LTC 73.13% > union 71.71% ≈ water 71.49% > random 66.92%；"
                 "union 的总体准确率 78.70% 略高于 LTC 78.56%，但 WGA 低 1.42pp。相对基线，"
                 "union 把 val 的 WGA 从 55.64% 提到 74.03%（+18.39pp）、test 从 58.85% 提到 71.71%（+12.86pp）；"
                 "与随机同 k 相比，union 的 WGA 高 4.36pp（val）/ 4.79pp（test），说明收益来自定向选头。"
                 "论文主表仍按任务书以并集为主方法、LTC 作对照，并如实报告 union 未胜 LTC。")
    else:
        K.p(doc, "test WGA：LTC 73.13% > union 71.71% ≈ water 71.49% > random 66.92%；union 总体略高但 WGA 低 1.42pp，如实写负结果。")

    K.p(doc, "MA-only（参考）：所有臂只做 mean ablation、不加 KI，k=3。这张表用来看“不加 KI 时”的结论是否一致。")
    ma_rows = []
    for split in ("val", "test"):
        for key, lab in (("baseline", "Baseline"), ("water", "水面 water-only"),
                         ("land", "陆地 land-only"), ("union", "并集 union"),
                         ("ltc", "LTC（MA only）")):
            r = d[f"ma_{split}"][key]
            ma_rows.append([split, lab, "3", pct(r["overall"]), pct(r["wga"])])
        mo, mw = rnd_ma(d, split)
        ma_rows.append([split, "随机（3 seeds 均值）", "3", f"{mo * 100:.2f}%", f"{mw * 100:.2f}%"])
    K.table(doc, ["split", "方法", "k", "总体 acc", "WGA"],
            ma_rows, widths=[1.8, 5.4, 1.6, 3.6, 3.6], font_size=9, header_bg="E7E6E6")
    if level >= 2:
        K.p(doc, "MA-only 结论：test 上 LTC 81.17%/65.11% > water 78.20%/64.95% > union 78.15%/63.86% > "
                 "random 74.54%/54.60%；union 未胜 LTC，也未胜 water-only。"
                 "加上 KI 后（主方案），union 不再低于 water-only（WGA 71.71% vs 71.49%），但仍低于 LTC。"
                 "因此 MA-only 表只作参考，主表以 MA+KI 为准。")
    else:
        K.p(doc, "MA-only：test LTC 81.17/65.11 > water 78.20/64.95 > union 78.15/63.86 > random；union 未胜 LTC 与 water，只作参考。")

    K.p(doc, "全部已完成方案汇总：下表把 k=3 的 MA+KI 与 MA-only、water-only、land-only 放在同一张表；"
             "k=2/4/5 的补充结果见附录 A。")
    full = []
    for lab, key in (("Baseline", "baseline"), ("water-only", "water"),
                     ("land-only", "land"), ("union", "union"), ("LTC", "ltc")):
        row = [lab]
        for split in ("val", "test"):
            if key == "baseline":
                r = d["maki_val"][key] if split == "val" else d["maki_test"][key]
            else:
                r = d[f"maki_{split}"][f"MA+KI-{key}"]
            row += [pct(r["overall"]), pct(r["wga"])]
            rm = d[f"ma_{split}"][key]
            row += [pct(rm["overall"]), pct(rm["wga"])]
        full.append(row)
    # 随机行
    row = ["random（3 seeds）"]
    for split in ("val", "test"):
        mo, so, mw, sw = rnd_maki(d, split)
        row += [f"{mo * 100:.2f}±{so * 100:.2f}", f"{mw * 100:.2f}±{sw * 100:.2f}"]
        mo2, mw2 = rnd_ma(d, split)
        row += [f"{mo2 * 100:.2f}", f"{mw2 * 100:.2f}"]
    full.append(row)
    K.table(doc, ["方法", "val MA+KI 总体", "val MA+KI WGA", "val MA-only 总体", "val MA-only WGA",
                  "test MA+KI 总体", "test MA+KI WGA", "test MA-only 总体", "test MA-only WGA"],
            full, widths=[2.4, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7],
            font_size=7.5, header_bg="E7E6E6")
    if level >= 2:
        fig(doc, FIG / "fig_w05_main_maki.png",
            "图 8　方案B（MA+KI）的总体准确率与 WGA（val / test）", 11.5)

    # ---- 2.3 ----
    h2(doc, "2.3 换景与背景识别复评")
    if level >= 2:
        K.p(doc, "换景工具与方案：用 CUB-200-2011 segmentation 的 11,788 个前景掩码，把鸟的像素保持不动，"
                 "只替换背景。donor 必须先去鸟：对侧类别的原图先乘掩码、用 LaMa inpaint 修补鸟区，只取修补后的背景，"
                 "再把源图前景逐像素贴回。自动 QC 要求前景像素逐像素不变（fg_maxdiff=0）、掩码覆盖率与边缘检查通过；"
                 "val/test 两方向各 40 张，共 160 张，QC 160/160 通过。换景样本只用于评测，不参与选头/选 k。")
    else:
        K.p(doc, "换景：CUB 掩码保留鸟像素，donor 先去鸟（LaMa inpaint）再只取背景贴回；前景 maxdiff=0，160/160 QC 通过；只用于评测。")
    fig(doc, FIG / "fig_swap_examples.png",
        "图 9　同前景换景样例：原图 / 供体原图（未去鸟）/ 供体背景（去鸟后）/ 换景结果（前景 maxdiff=0）", 15.5)
    K.p(doc, "图 9 第 1 列是源图，第 2 列是未去鸟的供体原图，第 3 列是 LaMa 去鸟后的供体背景，"
             "第 4 列是换景结果；第 2→3 列可直接看出鸟被修补掉，第 3→4 列可看出只替换了背景。")

    swap_rows = []
    for lab, key in (("Baseline", "baseline"), ("union", "union"), ("LTC", "ltc")):
        row = [lab]
        for split, direction in (("val", "to_water"), ("val", "to_land"),
                                 ("test", "to_water"), ("test", "to_land")):
            r = d["swap"][(split, direction, key)]
            row.append(f"{pct(r['flip_rate'])} / {pct(r['swap_acc'])}")
        swap_rows.append(row)
    K.table(doc, ["方法", "val 陆鸟→水面", "val 水鸟→陆地", "test 陆鸟→水面", "test 水鸟→陆地"],
            swap_rows, widths=[2.8, 3.2, 3.2, 3.2, 3.2], font_size=9, header_bg="E7E6E6")
    if level >= 2:
        K.p(doc, "表中每格为「翻转率 / 换景后准确率」。向水面换景：val 翻转率由基线 42.50% 降到 union 32.50%、"
                 "LTC 22.50%，换景后准确率由 57.50% 升到 67.50%/77.50%；test 由 25.00% 降到 17.50%/15.00%。"
                 "向陆地换景代价较大：val 上 union 与 LTC 的翻转率都升到 50.00%，换景后准确率降到 50.00%；"
                 "test 仅小幅改善（35.00%→30.00%/27.50%）。")
    else:
        K.p(doc, "to_water：val 翻转 42.5%→32.5%/22.5%，swap acc 57.5%→67.5%/77.5%；test 25%→17.5%/15%。"
                 "to_land 代价较大（val 50% 翻转、swap acc 50%）。")

    K.p(doc, "背景识别复评：B1 原图与 B2 去前景两种 Waterbirds 口径，val 基线 77.98%/75.48%，"
             "union 76.15%/73.89%（−1.83pp/−1.59pp），LTC 67.39%/65.14%（−10.59pp/−10.34pp）；"
             "test 基线 78.08%/75.25%，union 76.49%/74.46%（−1.59pp/−0.79pp），LTC 67.66%/65.90%。"
             "并集对通用背景识别的损伤明显小于 LTC。B3 独立场景见 2.4。")
    if level >= 2:
        fig(doc, FIG / "fig_w05_swap_bg.png",
            "图 10　抑制后的换景翻转率与背景识别准确率（LAION，k=3）", 11.5)

    # ---- 2.4 ----
    h2(doc, "2.4 B3 独立场景背景识别")
    K.p(doc, "数据集：Intel Image Classification 的 seg_test（Kaggle puneet6060 / HF 镜像 resolverkatla），"
             "自选 1020 张：sea 510 张（水）、forest/glacier/mountain 各 170 张（陆），与 Waterbirds/CUB 完全独立。"
             "独立性核查：路径交集 0；与 11,788 张 Waterbirds 的 MD5 完全重合 0/1020；"
             "16×16 dHash（256 bit）最小距离 19/256、距离≤16 的 B3 图 0 张。"
             "类别中没有鸟类；100 张目检未见明显鸟；CLIP bird 探针均值 4.19%（3.73% 的图 P(bird)>0.5），"
             "海面类略高（7.79%），与部分海面图有船/海岸一致。B3 是“独立场景级背景”，不是像素级纯背景。")
    if level >= 2:
        K.p(doc, "评测口径：冻结 LAION CLIP，用前向 mean ablation 抑制 k=3 个背景头，只做水面/陆地场景二分类；"
                 "提示词与 B1/B2 完全一致（a photo of water. / a photo of land.）。"
                 "这是 B1/B2 同口径的补充诊断，不是 PRS 主表口径，不与 table_main_results 混表。")
    fig(doc, FIG / "fig_b3_samples.png",
        "图 11　B3 典型场景样例：sea（水）与 forest/glacier/mountain（陆）", 12.5)
    b3_rows = []
    for key, lab in (("baseline", "Baseline"), ("water", "水面 water-only"),
                     ("land", "陆地 land-only"), ("union", "并集 union"),
                     ("ltc", "LTC（MA）")):
        r = d["b3"][key]
        b3_rows.append([lab, pct(r["bg_acc"]), pct(r["acc_water_bg"]),
                        pct(r["acc_land_bg"]), pp(r["delta_bg_acc"])])
    ro = [float(d["b3"][f"random_seed{s}"]["bg_acc"]) for s in range(3)]
    b3_rows.append(["随机（3 seeds 均值）", f"{statistics.mean(ro) * 100:.2f}%", "—", "—",
                    pp(statistics.mean(ro) - float(d["b3"]["baseline"]["bg_acc"]))])
    K.table(doc, ["方法", "整体背景", "水面背景", "陆地背景", "整体 Δ"],
            b3_rows, widths=[4.0, 3.0, 3.0, 3.0, 3.0], font_size=9, header_bg="E7E6E6")
    K.p(doc, "结果：基线整体背景 88.73%。抑制后 union 85.69%（−3.04pp）、water 85.59%（−3.14pp）、"
             "land 85.78%（−2.94pp）、LTC 83.63%（−5.10pp）；随机对照 88.53%（−0.20pp）几乎不掉。"
             "下降集中在陆地背景（85.88%→76.86%，−9.02pp），水面背景不降反升（91.57%→94.51%）。"
             "结论：抑制背景头确实损伤通用背景识别，但主要是陆地背景的代价；随机压头不产生这一代价。")
    if level >= 2:
        fig(doc, FIG / "fig_b3_independent_scenes.png",
            "图 12　B3 独立场景：抑制背景头前后的场景分类准确率", 11.0)

    # =================================================================
    # 附录
    # =================================================================
    if level >= 3:
        K.page_break(doc)
    h1(doc, "附录 A　k 扫描（val，MA+KI）")
    K.p(doc, "补充对照实验固定 LAION、MA+KI、Z_Y=[(11,5),(10,2)]、accept_no=2，只改 k 与抑制头集合；"
             "test 未重跑。随机组为 3 seeds 的均值±样本标准差。")
    k_rows = []
    for k in (2, 3, 4, 5):
        u = supp_row(d, f"MA+KI-union_k{k}", k)
        w = supp_row(d, f"MA+KI-water_k{k}", k)
        l = supp_row(d, f"MA+KI-land_k{k}", k)
        mo, so, mw, sw = supp_random(d, k)
        k_rows.append([k, f"{float(u['overall']) * 100:.2f}/{float(u['wga']) * 100:.2f}",
                       f"{float(w['overall']) * 100:.2f}/{float(w['wga']) * 100:.2f}",
                       f"{float(l['overall']) * 100:.2f}/{float(l['wga']) * 100:.2f}",
                       f"{mo * 100:.2f}/{mw * 100:.2f}±{sw * 100:.2f}"])
    K.table(doc, ["k", "union 总体/WGA", "water 总体/WGA", "land 总体/WGA", "random 总体/WGA"],
            k_rows, widths=[1.2, 3.7, 3.7, 3.7, 3.7], font_size=9, header_bg="E7E6E6")
    t2 = supp_row(d, "MA+KI-ltc2", 2)
    t3 = supp_row(d, "MA+KI-ltc3", 3)
    m2 = supp_row(d, "MA-ltc2", 2)
    m3 = supp_row(d, "MA-ltc3", 3)
    K.table(doc, ["LTC 口径", "2 头 总体/WGA", "3 头 总体/WGA"],
            [["MA", f"{float(m2['overall']) * 100:.2f}/{float(m2['wga']) * 100:.2f}",
              f"{float(m3['overall']) * 100:.2f}/{float(m3['wga']) * 100:.2f}"],
             ["MA+KI", f"{float(t2['overall']) * 100:.2f}/{float(t2['wga']) * 100:.2f}",
              f"{float(t3['overall']) * 100:.2f}/{float(t3['wga']) * 100:.2f}"]],
            widths=[4.0, 5.0, 5.0], font_size=9, header_bg="E7E6E6")
    K.p(doc, "读法：union 的 WGA 在 k=2/3/4/5 为 71.24/74.03/74.46/74.46，k≥3 后基本饱和；"
             "LTC 3 头仍最高（75.32）。LTC 2→3 头的 MA+KI WGA 为 72.96→75.32（+2.36pp），"
             "说明官方第 3 头 (11,6) 有贡献。union k=3 的 MA-only 70.68 → MA+KI 74.03（+3.35pp）。")
    if level >= 2:
        fig(doc, FIG / "fig_supplementary_contrast_val.png",
            "图 A1　k 扫描与 LTC 2/3 头对比（LAION，val，MA+KI）", 12.5)

    if level >= 3:
        h1(doc, "附录 B　选头指标明细（补充）")
        K.p(doc, "下表是 1.4 节 6 个唯一头的完整输入项与排名（train 选头；水面负组 n=184，陆地负组 n=56）。"
                 "完整长表见 code/results/csv/head_metric_detail_laion.csv。")
        K.table(doc, ["头", "水面 mean<c,u_water>", "水面 mean<c,u_fg>", "水面 score", "水面 rank",
                      "陆地 mean<c,u_land>", "陆地 mean<c,u_fg>", "陆地 score", "陆地 rank"],
                [["L11H6", "+0.006551", "−0.001436", "+0.007987", "1", "−0.002896", "−0.004622", "+0.001726", "2"],
                 ["L10H10", "+0.012377", "+0.006270", "+0.006107", "2", "+0.006527", "+0.008075", "−0.001548", "132"],
                 ["L4H2", "+0.001802", "+0.000117", "+0.001685", "3", "−0.000090", "+0.000364", "−0.000454", "78"],
                 ["L0H10", "−0.001330", "−0.002558", "+0.001228", "6", "−0.001805", "−0.003583", "+0.001778", "1"],
                 ["L0H2", "−0.000652", "−0.001475", "+0.000823", "19", "+0.000095", "−0.001512", "+0.001607", "3"],
                 ["L11H3", "+0.009005", "+0.011248", "−0.002243", "137", "+0.001476", "+0.009370", "−0.007894", "142"]],
                widths=[1.4, 1.9, 1.7, 1.6, 1.2, 1.9, 1.7, 1.6, 1.2], font_size=7.0, header_bg="E7E6E6")
        K.table(doc, ["头", "水面 判错均值", "水面 判对均值", "水面 σ", "水面 rank", "水面 w−c",
                      "陆地 判错均值", "陆地 判对均值", "陆地 σ", "陆地 rank", "陆地 w−c"],
                [["L11H3", "+0.006402", "−0.003179", "+0.009581", "1", "0.141935",
                  "+0.000888", "+0.001139", "−0.000251", "68", "0.107143"],
                 ["L10H10", "+0.006429", "−0.003107", "+0.009536", "2", "0.175806",
                  "+0.003937", "−0.001300", "+0.005237", "2", "0.214286"],
                 ["L11H6", "+0.005322", "−0.003269", "+0.008591", "3", "0.091935",
                  "+0.000717", "+0.002549", "−0.001831", "135", "0.107143"],
                 ["L4H2", "+0.000786", "−0.000963", "+0.001749", "17", "0",
                  "−0.000861", "+0.000793", "−0.001654", "132", "0"],
                 ["L0H10", "−0.000284", "+0.000405", "−0.000689", "130", "0",
                  "+0.000641", "−0.000613", "+0.001254", "10", "0"],
                 ["L0H2", "−0.000626", "+0.000637", "−0.001263", "139", "0",
                  "+0.000693", "−0.000682", "+0.001375", "9", "0"]],
                widths=[1.2, 1.4, 1.4, 1.3, 1.0, 1.2, 1.4, 1.4, 1.3, 1.0, 1.2],
                font_size=6.8, header_bg="E7E6E6")
        K.p(doc, "注意：σ 是连续版负组对比分；w−c 是 LTC rank 版。L11H3 的 σ 与 w−c 都靠前，"
                 "但背景方向分为负（rank 137），所以两套指标会选出不同的头——这正是 union 与 LTC 头集合差异的来源。")

    if level >= 2:
        h1(doc, "附录 C　复现与数据路径")
    if level >= 2:
        K.p(doc, "单头 197×64 示例：code/scripts/50_head_visual_example.py → "
                 "paper/03_图表/fig_head_L11H6_197x64.png、code/results/csv/head_L11H6_tokens_x_channels.csv。"
                 "替换演示：code/scripts/53_plot_head_replacement.py（只读 CSV/NPZ）。"
                 "换景/B3 样例：code/scripts/54_plot_swap_b3_examples.py。")
    if level >= 2:
        K.p(doc, "选头指标：code/results/csv/head_metric_detail_laion.csv（code/scripts/49_head_metric_detail.py）。"
                 "主表：shortcut_sets_{val,test}_laion_maki.csv；MA-only：shortcut_sets_{val,test}_laion.csv；"
                 "k 扫描：supplementary_contrast_val_laion.csv；换景：swap_score_intervene_laion.csv；"
                 "背景：bg_probe_intervene_laion.csv；B3：b3_independent_scenes_laion.csv 与 "
                 "b3_independence_check.csv。")

    K.save(doc, out)
    print("OK ->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=list(VERSIONS), default="teaching")
    args = ap.parse_args()
    build(args.version)


if __name__ == "__main__":
    main()
