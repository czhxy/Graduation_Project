"""从任务书、进展表与归档实验生成开题报告 v1.0，保留 v0。"""

import csv
import re
from pathlib import Path
from statistics import mean, stdev
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import docx_kit as K

root = Path(__file__).resolve().parents[1]
out = root / "paper/00_开题"
fig = root / "paper/03_图表"


def load(name):
    with (root / "code/results/csv" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


task = Document(next((root / "docs").glob("任务书*docx")))
record = Document(next((root / "docs").glob("深圳*进展*docx")))


def field(d, key):
    return next(
        p.text.split("：", 1)[-1].strip()
        for p in d.paragraphs
        if p.text.replace(" ", "").startswith(key + "：")
        and p.text.split("：")[-1].strip()
    )


d = K.new_doc("深圳大学本科毕业设计（论文）开题报告")
d.sections[0].different_first_page_header_footer = True
d.core_properties.title = field(task, "题目")
d.core_properties.author = field(record, "学生姓名")
K.cover(
    d,
    "深圳大学本科毕业设计（论文）开题报告",
    "Transformer 大模型图像分类中的\n背景依赖分析与抑制研究",
    "基于冻结 CLIP 的双向捷径定位、干预与机制验证",
    [
        (k, v)
        for k, v in zip(
            ["学　　院", "专　　业", "姓　　名", "学　　号", "指导教师", "日　　期"],
            [
                field(task, "学院"),
                field(task, "专业"),
                field(record, "学生姓名"),
                field(record, "学号"),
                "________________",
                "2026 年 12 月",
            ],
        )
    ],
)


def h(t, level=1, page=False):
    p = (K.h1 if level == 1 else K.h2)(d, t)
    p.paragraph_format.page_break_before = page
    p.paragraph_format.space_before = Pt(0 if page else 7)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    e = OxmlElement("w:outlineLvl")
    e.set(qn("w:val"), str(level - 1))
    p._p.get_or_add_pPr().append(e)


def sub(t, page=False):
    h(t, 2, page)


def p(t):
    z = K.p(d, t)
    z.paragraph_format.line_spacing = Pt(20)
    z.paragraph_format.space_after = Pt(4)


def note(t):
    z = K.p(d, t, False, 10, color=K.C_GRAY)
    z.paragraph_format.line_spacing = Pt(15)


def tab(title, headers, rows, widths, align=None, size=10):
    if title:
        K.caption(d, title, True)
    t = K.table(
        d,
        headers,
        rows,
        widths,
        font_size=size,
        align=align or ["l"] + ["r"] * (len(headers) - 1),
        zebra=True,
    )
    d.paragraphs[-1].paragraph_format.line_spacing = Pt(3)
    for r in t.rows:
        for c in r.cells:
            K._tc_borders(c, color="C8D5DF")
            for para in c.paragraphs:
                para.paragraph_format.space_before = Pt(3)
                para.paragraph_format.space_after = Pt(3)
    return t


def image(name, title, w=15.7):
    z = d.add_paragraph()
    z.alignment = 1
    z.paragraph_format.line_spacing = 1
    z.paragraph_format.space_after = Pt(1)
    z.add_run().add_picture(str(fig / name), width=Cm(w))
    K.caption(d, title)


def fmt(x):
    return f"{float(x) * 100:.2f}"


h("一、研究背景与意义")
sub("1.1　同一只鸟换了背景，分类为何改变？")
p(
    "水鸟停在陆地上，模型可能把它判为陆鸟。反过来，陆鸟出现在水边，也可能被判为水鸟。若只看全部图像的平均准确率，两类错误容易被大量背景与鸟类相匹配的样本掩盖。对需要跨场景识别物种的应用，模型能否在环境改变后仍识别同一目标，直接影响结果的可靠性。"
)
p(
    "本课题研究冻结的视觉语言模型 CLIP。它把图像和类别描述映射到同一向量空间，依据余弦相似度完成零样本分类[1-2]。当水面是判断场景的有效证据时，模型应能识别水面。但在判断鸟类时，过度依赖这条线索就会造成误判。因此，本研究同时考察两种能力，即鸟类分类能否抵抗背景变化，以及模型能否继续辨认背景。"
)
sub("1.2　研究意义")
p(
    "把鸟类和背景分别作为预测目标，可以区分纠正分类错误与丢失场景信息两种后果。再通过同一鸟体的换景对照和模型内部干预，检验哪些注意力头参与了判断变化。这为选择干预对象、解释失效情形及衡量干预代价提供了可复核的依据。"
)
h("二、国内外研究现状")
sub("2.1　从分组鲁棒性到同前景对照")
p(
    "Sagawa 等以 Waterbirds 等数据研究组间分布偏移，指出应关注表现最差的群体[3]。Wang 等进一步讨论了 CLIP 对虚假特征的鲁棒性[4]。四组准确率能定位错误集中的场景，但不同组的鸟种、姿态和构图也有差异。本课题在分组评测之外，保持鸟体像素不变，仅替换背景，直接比较同一目标的分类分差。"
)
sub("2.2　从注意力头解释到干预检验")
p(
    "Gandelsman 等将 CLIP 的图像表示分解到层、注意力头和空间位置，并用文本方向解释各部分贡献[5]。Yeo 等提出 Locate then Correct（LTC），先定位相关注意力头，再用均值消融与知识注入调整输出[6]。这些工作为分析分类器使用的视觉证据提供了基础。"
)
p(
    "仍需区分三个问题。某个头是否随背景变化而响应？这种响应是否推动分类跨过决策边界？抑制该头后，模型还能辨认背景吗？本研究分别用方向评分、配对激活替换和同图双任务评测回答这三个问题。"
)

h("三、研究内容与目标", page=True)
sub("3.1　研究对象与数据划分")
p(
    "选用冻结的 CLIP ViT-B/16，主线权重为 LAION laion2b_s34b_b88k。视觉编码器包含 12 层，每层 12 个注意力头。层和头均从 0 编号，例如 L10H10 表示第 11 层的第 11 个头。全程不更新模型参数。"
)
p(
    "Waterbirds 共 11,788 张图像。训练集 4,795 张用于方向评分和估计前向干预均值，验证集 1,199 张用于确定头数、分析强度和机制，测试集 5,794 张用于报告已归档的分类对照。新增探索限于训练集与验证集，不根据测试结果重选头。"
)
sub("3.2　拟解决的关键问题")
p(
    "**问题一　两种背景捷径是否经过相同的头？** 分别在水面陆鸟、陆地水鸟中计算方向分，比较候选头交集、并集与排名稳定性，再检验固定头数后联合抑制能否同时改善两类错配。"
)
p(
    "**问题二　候选头是否参与背景引起的误判？** 在原图与换景图间双向移植激活，观察分差和预测能否恢复或反向翻转。进一步分开替换鸟体、背景和类别标记（CLS）的贡献，与等面积随机区域比较。"
)
p(
    "**问题三　减少背景依赖需要付出多少代价？** 在同一份图像特征上分别识别鸟类与背景，逐图记录纠错、新增错误和两项同时正确的数量，并用独立场景检验结果对数据来源的敏感性。"
)
sub("3.3　技术路线与检验标准")
K.p(
    d,
    "四组诊断　→　双向选头　→　限额联合　→　机制验证　→　代价评估",
    False,
    11,
    True,
    color=K.C_ACCENT,
    align="center",
)
tab(
    "表 1　研究步骤与判断依据",
    ["步骤", "主要对照", "判断依据"],
    [
        ["分组诊断", "匹配组与错配组、原图与换景图", "四组准确率、分差损失"],
        ["双向定位", "水面方向与陆地方向分别排序", "前三名重合率、词表敏感性"],
        ["同头数比较", "单方向、联合、LTC、随机三头", "两类错配能否同时改善"],
        ["机制验证", "双向替换、同层头与等面积对照", "恢复比例、纠正及诱发错误数"],
        ["代价评估", "前向消融、强度扫描与背景探针", "最差组和背景准确率的权衡"],
    ],
    [2.7, 7.1, 6.3],
    ["l"] * 3,
)
p(
    "联合方案的首要目标是让两个错配组均优于原模型。对 LTC 的比较则同时报告总体与最差组准确率。若两者排序不同，分别解释获益与受损的组，不以单项指标判定方法全面占优。"
)

h("四、技术路线与方案", page=True)
sub("4.1　双向评分与限额联合选头")
p(
    "在训练集中，分别取 184 张水面陆鸟和 56 张陆地水鸟。沿用 LTC 的投影残差流（PRS）分解，记头 h 在某错配组内的平均贡献向量为 c，该组对应的背景文本向量为 b，鸟类前景文本向量为 f。按两个投影之差排序。"
)
K.p(d, "S(h) = c · b − c · f = c · (b − f)", False, 13, True, align="center")
p(
    "水面词包括 water、lake 等，陆地词包括 land、grass 等，前景词包括 bird、wing 等。分数越高，头贡献相对越偏向该组背景语义。分数只能用于提出候选，是否影响决策还需通过干预验证。"
)
tab(
    "表 2　训练集方向排名与三头方案",
    ["方案", "第一个头", "第二个头", "第三个头"],
    [
        ["水面方向", "L11H6", "L10H10", "L4H2"],
        ["陆地方向", "L0H10", "L11H6", "L0H2"],
        ["限额联合", "L11H6", "L0H10", "L10H10"],
        ["LTC 对照", "L10H10", "L11H3", "L11H6"],
    ],
    [4.4, 3.9, 3.9, 3.9],
    ["l", "c", "c", "c"],
    11,
)
p(
    "两方向前三名仅重合 L11H6，完整并集有 5 个头，交并比为 1/5。为与 LTC 等头数比较，按水面优先、两方向交替、重复跳过的规则取满 3 个头。下文的“共有两头”指限额联合与 LTC 的交集 L10H10、L11H6，区别于两方向前三名的交集。"
)
sub("4.2　分别检验分类收益与干预代价")
p(
    "**主实验采用 PRS 贡献编辑。** 对选中头做均值消融（MA），以当前评测划分内的贡献均值替代样本贡献，再在 L11H5、L10H2 进行知识注入（KI），接收数设为 2。各干预组固定相同操作和三个消融头。该均值依赖评测集的特征分布，不能直接用于单张新图。"
)
p(
    "**补充实验在模型前向过程中干预。** 将目标头输出按给定强度向训练集逐位置均值插值，再计算后续各层。每张原图只编码一次，分别比较鸟类、水陆场景两组文本的相似度。该实验不加 KI，用于直接测量同一模型的两种能力。"
)
p(
    "**机制实验使用配对激活替换。** 用同一鸟体的原图激活替换换景图的目标头输出，反向操作则检验错误能否被诱发。替换发生在注意力输出投影前，所有后续层重新计算。"
)

sub("4.3　预实验结果一　限额联合能否同时缓解两类错配？", True)
p(
    "按鸟类与背景的组合划分四组，以四组准确率的最小值作为最差组准确率（WGA）。表 3 列出已归档的测试集主实验。随机组使用三个随机种子，每次选择三个头，采用与其余干预组相同的 MA+KI。"
)
data = load("shortcut_sets_test_laion_maki")
cols = [
    "overall",
    "wga",
    "landbird_on_water",
    "waterbird_on_land",
    "landbird_on_land",
    "waterbird_on_water",
]
rows = []
for key, label in [
    ("baseline", "原模型"),
    ("MA+KI-water", "水面单独"),
    ("MA+KI-land", "陆地单独"),
    ("MA+KI-union", "限额联合"),
    ("MA+KI-ltc", "LTC 三头"),
    ("MA+KI-random", "随机均值"),
]:
    group = [r for r in data if r["method"].startswith(key)]
    assert len(group) == (3 if "random" in key else 1)
    rows.append([label] + [fmt(mean(float(r[c]) for r in group)) for c in cols])
tab(
    "表 3　Waterbirds 测试集鸟类分类结果（%）",
    ["方案", "总体", "WGA", "陆鸟水面", "水鸟陆地", "陆鸟陆地", "水鸟水面"],
    rows,
    [2.7, 1.9, 1.9, 2.4, 2.4, 2.4, 2.4],
)
note(
    "列名按鸟类在前、背景在后排列。随机组总体与 WGA 的样本标准差分别为 "
    + "、".join(fmt(stdev(float(r[c]) for r in group)) for c in cols[:2])
    + " 个百分点。"
)
p(
    "限额联合使水面陆鸟准确率由 58.85% 升至 71.71%，陆地水鸟由 58.88% 升至 82.87%。代价集中在陆地陆鸟组，准确率由 92.90% 降至 81.86%。与水面单独抑制相比，联合方案在两个错配组分别高 0.22 和低 0.15 个百分点，未显示一致的额外收益。"
)
p(
    "与 LTC 相比，限额联合的总体准确率高 0.14 个百分点，WGA 低 1.42 个百分点。LTC 在两个错配组表现更好，限额联合在两个匹配组表现更好。这解释了为什么只按总体准确率排序会得到不同结论。"
)
sub("4.4　同前景换景能否验证这种改善？")
p(
    "利用 CUB 前景掩膜保留鸟体，用 LaMa 修补供体图像中的鸟体区域，再合成相反背景。逐对核验原始分辨率下掩膜内像素相同。定义分差 m 为真实类别与另一类别的余弦相似度之差，以原图 m 减去换景图 m 衡量分类证据的损失。"
)
swap = load("swap_score_intervene_laion")
tab(
    "表 4　既有测试换景对照，每方向 40 对，前向 MA",
    ["方案", "换水面分差损失", "换水面翻转率", "换陆地分差损失", "换陆地翻转率"],
    [
        [label]
        + [
            f"{float(r['delta_margin']):.4f}"
            if c == "delta_margin"
            else fmt(r[c]) + "%"
            for side in ("to_water", "to_land")
            for r in swap
            if r["split"] == "test" and r["method"] == key and r["direction"] == side
            for c in ("delta_margin", "flip_rate_orig_correct")
        ]
        for key, label in [
            ("baseline", "原模型"),
            ("union", "限额联合"),
            ("ltc", "LTC 三头"),
        ]
    ],
    [2.6, 3.6, 3.15, 3.6, 3.15],
)
p(
    "限额联合减小了两个方向的分差损失，但换陆地后的改善较小。表 4 的翻转率以各方案原图判对的样本为分母，统计其中换景后转错的比例。下一节使用验证集检验这些错误能否恢复。"
)

sub("4.5　预实验结果二　哪些注意力头参与了错误决策？", True)
p(
    "验证集换水面、换陆地各 40 对，其中原图正确、换景后错误的样本分别有 17 张和 16 张。将原图激活移入换景图，计算真实类别分差的增量。恢复比例取该方向平均增量除以平均换景损失，全部样本均纳入计算。"
)
tab(
    "表 5　激活替换的分差恢复比例和纠错数",
    ["替换目标", "换水面恢复", "换陆地恢复", "纠正翻转数", "反向诱错数"],
    [
        [
            label,
            *(f"{float(x['recover_pct']):.1f}%" for x in rs),
            str(sum(int(x["rescued"]) for x in rs)) + "/33",
            sum(int(x["induced"]) for x in rs),
        ]
        for k, label in [
            ("AB", "共有两头"),
            ("union", "限额联合"),
            ("dual", "双指标三头"),
            ("ltc", "LTC 三头"),
        ]
        for rs in [[r for r in load("patch_summary_val_laion") if r["arm"] == k]]
    ],
    [3.3, 3.15, 3.15, 3.25, 3.25],
)
p(
    "共有两头的平均恢复量在两个方向均超过排除目标头后枚举的 121 种同层配对。加入 L11H3 后，纠正数从 10 张增至 21 张。反向将换景激活移入原图，LTC 三头使 15 张原本正确的图片转错。这为相关头参与背景引起的判断变化提供了模型内部证据。"
)
sub("4.6　背景图块贡献与失败案例")
p(
    "把每个头的输出按来源位置分开，用鸟体覆盖率分摊混合图块。仅移植 LTC 三头的背景贡献可纠正 24/33 张，仅移植鸟体贡献纠正 0 张。与逐图打乱掩膜的等面积对照相比，背景区域的平均恢复量在两个方向分别高 3.62 和 2.84（分差放大 1,000 倍）。深层特征已融合上下文，不能据此断定这些头只编码背景。"
)
image(
    "fig_patch_region_val.png",
    "图 1　分来源激活替换。黑色短线表示十次等面积随机替换的均值。",
    13.4,
)
p(
    "例如，水鸟样本 287 换到陆地后，分差从 +22.95 降至 −17.48。恢复共有两头后升至 −4.65，仍被误判。增加 L11H3 后升至 +4.33，才恢复正确类别。配对原图与掩膜只用于验证机制，实际单图分类时无法直接取得这些信息。"
)

sub("4.7　预实验结果三　背景识别保留了多少？", True)
p(
    "为考察抑制的代价，在同一次前向中同时判断鸟类和原图背景（B1）。另用同一模型识别去除鸟体后的背景（B2）和 Intel 独立场景（B3）。B1、B2 共用验证集的 1,199 张图像。B3 有海面 510 张，森林、山地、冰川各 170 张。"
)
joint = load("joint_forward_summary_laion")
tab(
    "表 6　统一前向均值消融的分类与背景识别准确率（%）",
    ["方案", "鸟类总体", "鸟类 WGA", "B1", "B2", "B3", "同图均对"],
    [
        [
            label,
            fmt(a["overall"]),
            fmt(a["wga"]),
            *[fmt(z["bg_acc"]) for z in rs],
            fmt(a["both_correct"]),
        ]
        for key, label in [
            ("baseline", "原模型"),
            ("common", "共有两头"),
            ("union", "限额联合"),
            ("ltc", "LTC 三头"),
            ("dual", "双指标三头"),
        ]
        for rs in [[r for r in joint if r["method"] == key]]
        for a in [rs[0]]
    ],
    [2.95, 2.45, 2.6, 1.9, 1.9, 1.9, 2.4],
)
note(
    "同图均对表示原图的鸟类和背景同时判对。B2、B3 只评背景。本表均不加 KI，不能与表 3 拼成一组模型性能。"
)
p(
    "双指标法在另建的 80 对训练换景样本上，把正向分类分差变化与背景相对鸟体的单位面积响应优势分别截取正值后相乘。它选择共有两头和 L9H8。L11H3 的相对优势略为负，得分为零，但表 5 显示它能帮助纠正换景错误。仅凭区域强度筛选可能遗漏有用的头。"
)
p(
    "双指标相对原模型纠正 50 张鸟类错误，新增 16 张。纠正的样本中，原本能判对背景的有 34 张，干预后仍有 31 张判对背景。与共有两头相比，加入 L9H8 后鸟类总体不变，B1 净少判对 7 张，尚无稳定的额外收益。"
)
p(
    "对两个共有头分别从 0% 到 100% 每隔 10 个百分点扫描。121 组中，双头全抑制的 WGA 最高。若要求 B1 降幅不超过 1 个百分点，验证集选中 L10H10 抑制 30%、L11H6 抑制 100%，WGA 为 60.90%。重复五折复核仅 4/20 轮满足该约束，暂不据此固定最优强度。"
)
h("五、可行性分析")
p(
    "本地已完成模型推理、前景掩膜核查、配对换景和逐图评测。后续可直接复用预测记录，按四组或换景方向配对重抽，报告差值及不确定性。既有分类测试集有四轮评测记录，新增验证实验也多次使用同一批样本，论文将列明评测历史，并将探索性比较与既有主实验分开。"
)
p(
    "独立场景的类别定义会影响判断。双指标相对原模型在 B3 陆地类净少识别 30 张，其中 23 张来自冰川。正式结果保留冰川，另报排除冰川的敏感性分析。合成边缘和场景语义差异也将作为局限讨论。"
)

h("六、进度安排", page=True)
p("截至 2026 年 12 月 15 日，主要预实验已完成。后续重点为证据复核与论文撰写。")
tab(
    "表 7　后续研究计划与阶段成果",
    ["时间", "工作重点", "阶段成果"],
    [
        [
            "2026 年 12 月",
            "核查案例，12 月 30 日前提交开题报告",
            "开题报告与方法图",
        ],
        [
            "2027 年 1 月",
            "复核头贡献分解、选头与词表敏感性",
            "方法章节与消融表",
        ],
        [
            "2027 年 2 月",
            "复核随机对照、同图评测与激活替换",
            "结果章节与记录",
        ],
        [
            "2027 年 3 月",
            "复查统计区间，按导师安排落实翻译",
            "论文初稿、复现说明",
        ],
        [
            "2027 年 4—5 月",
            "依据评阅意见修订，准备答辩与归档",
            "定稿与答辩材料",
        ],
    ],
    [3.45, 8.55, 4.1],
    ["l"] * 3,
    10.5,
)
h("七、预期成果")
p(
    "完成毕业论文、英文文献翻译及答辩材料，提交可复现的代码、环境说明、选头清单、逐图预测和统计图表。论文拟按绪论、相关研究、双向定位与抑制方法、对照实验与机制分析、局限及结论组织。"
)
p(
    "预期贡献是用同一批配对样本区分注意力头对背景的响应和它对决策的作用，并量化纠正鸟类错误时的背景识别代价。结论限定在所用模型、数据及干预条件内。"
)
h("参考文献")
refs = task.tables[0].cell(3, 0).text.strip().splitlines()[1:]
for i, t in enumerate(
    [
        "DOSOVITSKIY A, BEYER L, KOLESNIKOV A, et al. An image is worth 16x16 words: Transformers for image recognition at scale[C]//International Conference on Learning Representations. 2021.",
        refs[0],
        refs[1],
        refs[4].split(" DOI:")[0],
        refs[3],
        refs[2],
    ],
    1,
):
    a = K.p(d, f"[{i}]  {t}", False, 10.5, space_after=2)
    a.paragraph_format.left_indent = Cm(0.62)
    a.paragraph_format.first_line_indent = Cm(-0.62)
    a.paragraph_format.line_spacing = Pt(14)
    a.paragraph_format.keep_together = True
d.save(out / "开题报告_v1.0.docx")
print(len(re.findall(r"[一-鿿]", "".join(p.text for p in d.paragraphs))))
