# -*- coding: utf-8 -*-
"""生成 06_进度追踪表.xlsx"""
import sys, os
from datetime import date
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plan_spec as S

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import CellIsRule, FormulaRule
from openpyxl.utils import get_column_letter

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "docs", "06_进度追踪表.xlsx")

# ------------------------------------------------------------------ 全局计数
TOTAL_TASKS = sum(len(w[3]) for w in S.WEEKS)   # 任务总数（从 WEEKS 现算，不硬编码）
LAST_TASK_ROW = TOTAL_TASKS + 1                 # 任务清单最后一行（第 1 行是表头）

# ------------------------------------------------------------------ 任务状态回填
# 结构：{任务 ID: (状态, 日期, 备注)}；未列出的任务默认「未开始」。
# 状态取值与 ② 任务清单 I 列下拉一致：未开始 / 进行中 / 已完成 / 受阻 / 已取消。
# 任务 ID 按 plan_spec.WEEKS 的**当前**顺序编号（W01 有 10 条、W02 有 5 条），
# 周计划一旦重排，ID 与内容的对应关系就会变；脚本末尾会打印实际写入的任务原文，
# 若 ID 对不上，请按「备注 → 任务内容」匹配后修改这里的 key，而不是手改 xlsx。
#
# 2026-12-06 周检：按 进度.md §2.5 / §2.6 / docs/11 的实际完成情况统一回填（含 12-01 收尾）。
STATUS = {
    # ---- W01 环境与数据（均已提前完成）----
    "W01-1": ("已完成", date(2026, 11, 24), "预修复盘：ML 概念"),
    "W01-2": ("已完成", date(2026, 11, 24), "预修复盘：numpy/matplotlib"),
    "W01-3": ("已完成", date(2026, 11, 24), "预修复盘：nn.Module/DataLoader/前向"),
    "W01-4": ("已完成", date(2026, 11, 24), "预修复盘：autograd/no_grad"),
    "W01-5": ("已完成", date(2026, 11, 15), "Anaconda 已有，conda 可用；.condarc 归入 W01-6"),
    "W01-6": ("已完成", date(2026, 11, 24), ".condarc 清华镜像；clipbg 环境 S07 PASS"),
    "W01-7": ("已完成", date(2026, 11, 25), "S21/S22 forward hook 抓层输出并拆 12 头"),
    "W01-8": ("已完成", date(2026, 11, 24), "CLIP ViT-B/16 权重 149.6M；单图零样本跑通"),
    "W01-9": ("已完成", date(2026, 11, 24), "Waterbirds 官方包已下载校验"),
    "W01-10": ("已完成", date(2026, 11, 24), "metadata 四组核对：val 133/133/467/466"),
    # ---- W02 原理精读与统计（提前完成；翻译选文待导师确认）----
    "W02-1": ("已完成", date(2026, 11, 24), "ViT 精读 + 张量流图 S25"),
    "W02-2": ("已完成", date(2026, 11, 29), "CLIP 精读 S26：全文 §1-§3.3 + 30 题自测"),
    "W02-3": ("已完成", date(2026, 11, 29), "S34 GroupDRO/Waterbirds + WGA"),
    "W02-4": ("已完成", date(2026, 11, 24), "四组统计：1057/56/3498/184 等"),
    "W02-5": ("已完成", date(2026, 12, 6), "导师 12-06：翻译暂无要求、先不做；TextSpan 候选已备"),
    # ---- W03 开题周（进行中）----
    "W03-2": ("进行中", None, "LAION 主线复现 + 方案B 完成；LTC 精读笔记/手推待补"),
    "W03-4": ("进行中", None, "开题 12-30 前提交（导师 12-06 确认）；v0 已生成"),
    "W03-5": ("进行中", None, "路线图完成；翻译暂不做；答辩日期未知"),
    # ---- W04 基线冻结（全部提前完成）----
    "W04-1": ("已完成", date(2026, 11, 29), "src/data/waterbirds.py；自检 6/6"),
    "W04-2": ("已完成", date(2026, 11, 29), "src/eval/zeroshot.py 零样本接口"),
    "W04-3": ("已完成", date(2026, 11, 29), "val 1199：79.32% / WGA 21.05%"),
    "W04-4": ("已完成", date(2026, 11, 29), "test 5794：79.43% / WGA 23.52%；独立复算一致"),
    # ---- W05 掩码与换景（B3 独立场景待数据）----
    "W05-1": ("已完成", date(2026, 11, 25), "CUB 掩码 11,788 个，缺失 0"),
    "W05-2": ("已完成", date(2026, 11, 29), "同前景换景两方向，val+test 各 40/方向（LaMa）"),
    "W05-3": ("已完成", date(2026, 11, 29), "自动 QC 160/160；前景 maxdiff=0"),
    "W05-4": ("已完成", date(2026, 11, 29), "换景分数：val Δ+0.0152/+0.0165；test +0.0148/+0.0116"),
    "W05-5": ("已完成", date(2026, 12, 1), "B1 66.89 / B2 65.22；B3 Intel seg_test：baseline 88.73%，抑制后 83.63~85.88%"),
    # ---- W06 诊断与 M2（误差分析、诊断报告已完成；导师汇报 12-06 完成）----
    "W06-1": ("已完成", date(2026, 11, 29), "陆地捷径错误 78.9% vs 水面 16.3%"),
    "W06-2": ("已完成", date(2026, 11, 29), "8 例捷径 + 12 例四组案例图"),
    "W06-4": ("已完成", date(2026, 11, 30), "M2 诊断报告 v1.0 已写"),
    "W06-5": ("已完成", date(2026, 12, 6), "导师汇报已完成，答复回填 进度.md §4/§6"),
    # ---- W07 LTC 评分复现（PRS/144 头表已完成；公式手推未写）----
    "W07-1": ("已完成", date(2026, 11, 30), "LTC 官方 PRS 全量复现 + B4 分解 demo"),
    "W07-3": ("已完成", date(2026, 11, 30), "负组对比 144 头评分表（score_cont/score_ltc）"),
    "W07-4": ("已完成", date(2026, 11, 30), "样本数/标签/prompt/γ 均记录在 CSV"),
    # ---- W08 水面捷径头定位（已完成；论文原始头对照待补）----
    "W08-1": ("已完成", date(2026, 11, 30), "负组按判对/判错分 NW/NC"),
    "W08-2": ("已完成", date(2026, 11, 30), "σ 对比评分 + γ/top-k，P_S^water 候选"),
    "W08-3": ("已完成", date(2026, 11, 30), "热力图 + Top-k 条形图 + Spearman 0.999"),
    "W08-4": ("已完成", date(2026, 11, 30), "改为对照 OpenAI 动态 LTC 3 头（L11H3/L11H9/L9H6）；LAION 论文头仅参考"),
    # ---- W09 陆地捷径头定位 + 重合（已完成；排序相关未算）----
    "W09-1": ("已完成", date(2026, 11, 30), "同流程得 P_S^land 候选"),
    "W09-2": ("已完成", date(2026, 12, 1), "LAION：交集/并集/Jaccard + Spearman(−0.8407) + 三类归属"),
    "W09-3": ("已完成", date(2026, 11, 30), "两方向重叠图 + 三类统计"),
    "W09-4": ("已完成", date(2026, 11, 30), "与 LTC 3 头对照表"),
    # ---- W10 抑制实现 + 验证集选方案（实现/扫 k 已完成）----
    "W10-1": ("已完成", date(2026, 11, 30), "mean/zero/scale + 三项一致性自检"),
    "W10-2": ("已完成", date(2026, 11, 30), "单独/并集/LTC/随机 四类抑制"),
    "W10-3": ("已完成", date(2026, 11, 30), "val 扫 k=1/2/3/5，定 k=2"),
    "W10-4": ("已完成", date(2026, 11, 30), "1/3/10 头体检；水面组 to_water Δ 下降，方向符合"),
    "W10-5": ("已完成", date(2026, 12, 6), "M3 六项全过；导师认可 k=3，补 k=4/5 对照"),
    # ---- W11 测试集主实验（已按一次冻结方案评测；缺哈希/耗时字段）----
    "W11-1": ("已完成", date(2026, 12, 1), "LAION 主线 k=3；test 按登记评测（共 3 次）"),
    "W11-2": ("已完成", date(2026, 11, 30), "6 组全跑（含随机 3 种子）"),
    "W11-3": ("已完成", date(2026, 11, 30), "总体/四组/WGA 记录；并集与 LTC 同 k"),
    "W11-4": ("进行中", None, "有 run_id/k/heads/seed；缺头集合哈希与耗时"),
    # ---- W12 换景/背景识别复评（B3 待数据）----
    "W12-1": ("已完成", date(2026, 11, 30), "6 组两方向换景复评（val+test）"),
    "W12-2": ("已完成", date(2026, 12, 1), "B1/B2/B3 三口径完成；B3 用 Intel seg_test"),
    "W12-3": ("已完成", date(2026, 11, 30), "收益/代价分析（换景+背景识别）"),
    "W12-4": ("已完成", date(2026, 11, 30), "分方向收益/代价表"),
    # ---- W13 随机对照重复实验（LAION 已完成）----
    "W13-1": ("已完成", date(2026, 12, 1), "LAION k=3 随机 3 seeds（42/43/44 等）"),
    "W13-2": ("已完成", date(2026, 12, 1), "均值±std 已报；定向增益 > 随机波动"),
    "W13-3": ("已完成", date(2026, 12, 1), "随机组内部波动已检查"),
    "W13-4": ("已完成", date(2026, 12, 1), "每个种子的头集合与结果路径已记录"),
    # ---- W14 主结果表与可视化（主表已完成；主图/阶段报告进行中）----
    "W14-1": ("已完成", date(2026, 12, 1), "LAION 主表 C/D/E 已生成（29_make_result_tables.py）"),
    "W14-2": ("进行中", None, "主表配套图已出；≥10 张主图待补"),
}

# ------------------------------------------------------------------ 样式常量
C_HEAD = "1F3B63"
C_HEAD2 = "DCE6F1"
C_BAND = "F7F9FC"
C_TODAY = "FFF2CC"
C_DONE = "C6EFCE"
C_WIP = "FFEB9C"
C_BLOCK = "FFC7CE"
C_TODO = "F2F2F2"

PHASE_COLORS = ["B4C7E7", "9DC3A7", "F4C7AB", "D9B3D3", "A9C4E8", "C9C9C9"]

THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

F_HEAD = Font(name="微软雅黑", size=10, bold=True, color="FFFFFF")
F_BODY = Font(name="微软雅黑", size=9.5)
F_BOLD = Font(name="微软雅黑", size=9.5, bold=True)
F_TITLE = Font(name="微软雅黑", size=16, bold=True, color=C_HEAD)
F_SUB = Font(name="微软雅黑", size=9, color="595959")

AL_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
AL_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
AL_LT = Alignment(horizontal="left", vertical="top", wrap_text=True)


def head_row(ws, row, headers, widths=None, height=30):
    for i, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=i, value=h)
        c.font = F_HEAD
        c.fill = PatternFill("solid", fgColor=C_HEAD)
        c.alignment = AL_C
        c.border = BORDER
    ws.row_dimensions[row].height = height
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w


def fill_row(ws, row, values, aligns=None, band=False, bold_first=False):
    for i, v in enumerate(values, 1):
        c = ws.cell(row=row, column=i, value=v)
        c.font = F_BOLD if (bold_first and i == 1) else F_BODY
        c.border = BORDER
        if aligns and i <= len(aligns):
            c.alignment = {"c": AL_C, "l": AL_L}[aligns[i - 1]]
        else:
            c.alignment = AL_L
        if band:
            c.fill = PatternFill("solid", fgColor=C_BAND)


wb = Workbook()

# ================================================================== 1. 看板
ws = wb.active
ws.title = "① 看板"
ws.sheet_properties.tabColor = C_HEAD
ws.column_dimensions["A"].width = 3
ws.column_dimensions["B"].width = 26
ws.column_dimensions["C"].width = 20
ws.column_dimensions["D"].width = 20
ws.column_dimensions["E"].width = 20
ws.column_dimensions["F"].width = 34

ws.merge_cells("B2:F2")
c = ws["B2"]
c.value = "毕业设计进度看板 · Transformer 大模型图像分类中的背景依赖分析与抑制研究"
c.font = F_TITLE
c.alignment = Alignment(horizontal="left", vertical="center")
ws.row_dimensions[2].height = 34

ws.merge_cells("B3:F3")
c = ws["B3"]
c.value = ("用法：只需在 C5 填起始日期（第 1 周的周一），其余全部自动计算。"
          "每周更新「② 任务清单」的 I 列状态即可。")
c.font = F_SUB
c.alignment = Alignment(horizontal="left", vertical="center")

ws["B5"] = "起始日期（第1周周一）"
ws["B5"].font = F_BOLD
ws["B5"].alignment = AL_L
ws["B5"].fill = PatternFill("solid", fgColor=C_HEAD2)
ws["B5"].border = BORDER
ws["C5"] = S.ANCHOR
ws["C5"].number_format = "yyyy-mm-dd"
ws["C5"].font = Font(name="微软雅黑", size=11, bold=True, color="C00000")
ws["C5"].alignment = AL_C
ws["C5"].border = BORDER
ws["C5"].fill = PatternFill("solid", fgColor=C_TODAY)
ws["D5"] = "← 只改这个单元格"
ws["D5"].font = F_SUB
ws["D5"].alignment = AL_L

ws["B6"] = f"结束日期（第{S.TOTAL_WEEKS}周周日）"
ws["B6"].font = F_BOLD
ws["B6"].alignment = AL_L
ws["B6"].border = BORDER
ws["C6"] = f"=C5+7*{S.TOTAL_WEEKS}-1"
ws["C6"].number_format = "yyyy-mm-dd"
ws["C6"].font = F_BODY
ws["C6"].alignment = AL_C
ws["C6"].border = BORDER

# KPI 行号集中定义：B 列放标签、C 列放数值。所有公式一律用这些常量拼字符串，
# 不再手写 "C12/C13" 这种魔数，增删一行也不会再出现「公式指到上一行」的错位。
# 注意：R_LEFT 是「距结束」这一行的行号，结束日期本身在 C6，别混用。
R_TODAY, R_WEEK, R_LEFT = 9, 10, 11
R_TOTAL, R_DONE, R_WIP, R_BLOCK = 12, 13, 14, 15
R_RATE, R_DUE, R_HEALTH = 16, 17, 18
END_DATE_CELL = "$C$6"        # B6 标签 / C6 公式：第 1 周周一 + 7*TOTAL_WEEKS - 1
assert (R_TODAY, R_WEEK, R_LEFT, R_TOTAL, R_DONE, R_WIP, R_BLOCK,
        R_RATE, R_DUE, R_HEALTH) == tuple(range(9, 19)), "KPI 行号必须连续且从第 9 行起"
assert R_WEEK < R_DUE < R_HEALTH and R_TOTAL < R_RATE and R_DONE < R_RATE

rows_kpi = [
    (R_TODAY, "今天", "=TODAY()", "yyyy-mm-dd"),
    (R_WEEK, "当前所处周次",
     f"=IF(TODAY()<C5,0,MIN({S.TOTAL_WEEKS},INT((TODAY()-C5)/7)+1))", "0"),
    (R_LEFT, "距结束还有（天）", f"=MAX(0,{END_DATE_CELL}-TODAY())", "0"),
    (R_TOTAL, "总任务数", f"=COUNTA('② 任务清单'!G2:G{LAST_TASK_ROW})", "0"),
    (R_DONE, "已完成任务数", '=COUNTIF(\'② 任务清单\'!I:I,"已完成")', "0"),
    (R_WIP, "进行中任务数", '=COUNTIF(\'② 任务清单\'!I:I,"进行中")', "0"),
    (R_BLOCK, "受阻任务数", '=COUNTIF(\'② 任务清单\'!I:I,"受阻")', "0"),
    (R_RATE, "总完成率", f"=IFERROR(C{R_DONE}/C{R_TOTAL},0)", "0.0%"),
    (R_DUE, "应完成（截至上周）", f'=COUNTIF(\'② 任务清单\'!B:B,"<"&C{R_WEEK})', "0"),
    (R_HEALTH, "进度健康度",
     f'=IF(C{R_DUE}=0,"—",IF(C{R_DONE}/C{R_DUE}>=0.9,"正常",'
     f'IF(C{R_DONE}/C{R_DUE}>=0.7,"略滞后","严重滞后")))', "@"),
]
for row, label, val, fmt in rows_kpi:
    ws.cell(row=row, column=2, value=label).font = F_BOLD
    ws.cell(row=row, column=2).alignment = AL_L
    ws.cell(row=row, column=2).border = BORDER
    cc = ws.cell(row=row, column=3, value=val)
    cc.number_format = fmt
    cc.font = F_BODY
    cc.alignment = AL_C
    cc.border = BORDER

wr = 21
ws.cell(row=wr, column=2, value="各阶段完成情况").font = Font(name="微软雅黑", size=12, bold=True, color=C_HEAD)
head_row(ws, wr + 1, ["", "阶段", "周次", "任务数", "已完成", "完成率"],
         widths=[3, 26, 20, 20, 20, 34], height=24)
# 左上角空表头去掉深色填充，避免出现一块孤立色块
ws.cell(row=wr + 1, column=1).fill = PatternFill(fill_type=None)
ws.cell(row=wr + 1, column=1).border = Border()
# 重新设置列宽（head_row 会覆盖，这里修正）
ws.column_dimensions["A"].width = 3
ws.column_dimensions["B"].width = 26
ws.column_dimensions["C"].width = 20
ws.column_dimensions["D"].width = 20
ws.column_dimensions["E"].width = 20
ws.column_dimensions["F"].width = 34

r = wr + 2
for ph in S.PHASES:
    w0, w1 = ph["weeks"]
    name = f'{ph["name"]} {ph["title"]}'
    ws.cell(row=r, column=2, value=name).font = F_BODY
    ws.cell(row=r, column=2).alignment = AL_L
    ws.cell(row=r, column=2).border = BORDER
    ws.cell(row=r, column=3, value=f"W{w0}–W{w1}").alignment = AL_C
    # 阶段任务数 / 已完成：按任务清单 B 列周次落在 [w0, w1] 内统计。
    # w0/w1 全部来自 S.PHASES，最后一个阶段自动是 W19–W27（9 周），不写死周数。
    ws.cell(row=r, column=4, value=(
        f'=COUNTIF(\'② 任务清单\'!B2:B{LAST_TASK_ROW},">="&{w0})'
        f'-COUNTIF(\'② 任务清单\'!B2:B{LAST_TASK_ROW},">"&{w1})'))
    ws.cell(row=r, column=5, value=(
        f'=COUNTIFS(\'② 任务清单\'!B2:B{LAST_TASK_ROW},">="&{w0},'
        f'\'② 任务清单\'!B2:B{LAST_TASK_ROW},"<="&{w1},'
        f'\'② 任务清单\'!I2:I{LAST_TASK_ROW},"已完成")'))
    ws.cell(row=r, column=6, value=f"=IFERROR(E{r}/D{r},0)")
    ws.cell(row=r, column=6).number_format = "0.0%"
    for cc in range(3, 7):
        ws.cell(row=r, column=cc).border = BORDER
        ws.cell(row=r, column=cc).alignment = AL_C
        ws.cell(row=r, column=cc).font = F_BODY
    ws.cell(row=r, column=2).fill = PatternFill("solid", fgColor=PHASE_COLORS[S.PHASES.index(ph)])
    r += 1

ws.cell(row=r + 1, column=2,
        value="提示：任务清单里每一行是一周里的一个具体动作，共 %d 条。" % TOTAL_TASKS).font = F_SUB

ws.sheet_view.showGridLines = False

# ================================================================== 2. 任务清单
ws2 = wb.create_sheet("② 任务清单")
ws2.sheet_properties.tabColor = "2E75B6"
headers2 = ["编号", "周次", "阶段", "开始日期", "截止日期", "本周主题",
            "具体任务", "本周交付 / 检查点", "状态", "完成日期", "备注"]
head_row(ws2, 1, headers2,
         widths=[9, 6, 8, 12, 12, 24, 46, 30, 10, 12, 24], height=30)

r = 2
applied_done = {}          # 实际写入的「已完成」任务：{任务ID: 任务原文}
for w, pid, theme, tasks, deliver in S.WEEKS:
    phase_name = next(p["name"] for p in S.PHASES if p["pid"] == pid)
    mon, sun = S.week_range(w)
    for ti, task in enumerate(tasks, 1):
        tid = f"W{w:02d}-{ti}"
        status, done_date, note = STATUS.get(tid, ("未开始", None, None))
        if tid in STATUS:
            applied_done[tid] = task
        vals = [tid, w, phase_name, mon, sun, theme, task, deliver, status, done_date, note]
        fill_row(ws2, r, vals, aligns="cclllllcccl", band=(r % 2 == 0))
        ws2.cell(row=r, column=4).number_format = "mm-dd"
        ws2.cell(row=r, column=5).number_format = "mm-dd"
        ws2.cell(row=r, column=10).number_format = "mm-dd"
        ws2.cell(row=r, column=2).font = F_BOLD
        ws2.row_dimensions[r].height = 34
        r += 1
last2 = r - 1

# 自查：STATUS 里的 ID 必须都能在新版 WEEKS 里找到；并打印实际写入的任务原文，
# 方便人工核对「备注 ↔ 任务内容」是否对得上（ID 重排后尤其要看的这一步）。
missing = sorted(set(STATUS) - set(applied_done))
if missing:
    raise SystemExit("STATUS 中这些任务 ID 在新版 plan_spec.WEEKS 里不存在：" + "、".join(missing))
print("任务总数：%d（任务清单第 2~%d 行）" % (TOTAL_TASKS, last2))
print("状态回填 %d 条（已完成 %d / 进行中 %d）：" % (
    len(applied_done),
    sum(1 for v in STATUS.values() if v[0] == "已完成"),
    sum(1 for v in STATUS.values() if v[0] == "进行中")))
for tid in sorted(applied_done):
    print("  %-6s %-4s %s | %s" % (tid, STATUS[tid][0], applied_done[tid], STATUS[tid][2]))

# 数据验证：状态下拉
dv = DataValidation(type="list",
                    formula1='"未开始,进行中,已完成,受阻,已取消"',
                    allow_blank=True, showDropDown=False)
dv.error = "请从下拉列表中选择"
dv.errorTitle = "输入无效"
ws2.add_data_validation(dv)
dv.add(f"I2:I{last2}")

# 条件格式：状态配色
for val, color in [("已完成", C_DONE), ("进行中", C_WIP), ("受阻", C_BLOCK),
                   ("未开始", C_TODO), ("已取消", "D9D9D9")]:
    ws2.conditional_formatting.add(
        f"I2:I{last2}",
        CellIsRule(operator="equal", formula=[f'"{val}"'],
                   fill=PatternFill("solid", fgColor=color)))

# 里程碑周高亮
ms_weeks = [m[2] for m in S.MILESTONES]
for wk in ms_weeks:
    ws2.conditional_formatting.add(
        f"A2:K{last2}",
        FormulaRule(formula=[f"$B2={wk}"],
                    fill=PatternFill("solid", fgColor="FDECE0")))

ws2.freeze_panes = "A2"
ws2.auto_filter.ref = f"A1:K{last2}"
ws2.sheet_view.zoomScale = 90

# ================================================================== 3. 周视图
ws3 = wb.create_sheet("③ 周视图")
ws3.sheet_properties.tabColor = "548235"
headers3 = ["周次", "开始", "截止", "阶段", "本周主题", "任务数", "已完成", "完成率", "本周交付 / 检查点"]
head_row(ws3, 1, headers3, widths=[6, 10, 10, 8, 28, 8, 8, 10, 40], height=30)
r = 2
for w, pid, theme, tasks, deliver in S.WEEKS:
    phase_name = next(p["name"] for p in S.PHASES if p["pid"] == pid)
    mon, sun = S.week_range(w)
    vals = [w, mon, sun, phase_name, theme, len(tasks),
            f'=COUNTIFS(\'② 任务清单\'!B:B,A{r},\'② 任务清单\'!I:I,"已完成")',
            f"=IFERROR(G{r}/F{r},0)", deliver]
    fill_row(ws3, r, vals, aligns="cccllcccl", band=(r % 2 == 0))
    ws3.cell(row=r, column=2).number_format = "mm-dd"
    ws3.cell(row=r, column=3).number_format = "mm-dd"
    ws3.cell(row=r, column=8).number_format = "0%"
    ws3.row_dimensions[r].height = 30
    r += 1

ws3.conditional_formatting.add(
    f"H2:H{r-1}",
    CellIsRule(operator="equal", formula=["1"],
               fill=PatternFill("solid", fgColor=C_DONE)))
ws3.freeze_panes = "A2"
ws3.sheet_view.zoomScale = 90

# ================================================================== 4. 甘特图
ws4 = wb.create_sheet("④ 甘特图")
ws4.sheet_properties.tabColor = "BF8F00"
ws4["A1"] = f"{S.TOTAL_WEEKS} 周甘特图（阶段色带 + 里程碑）"
ws4["A1"].font = Font(name="微软雅黑", size=14, bold=True, color=C_HEAD)
ws4.column_dimensions["A"].width = 4
ws4.column_dimensions["B"].width = 30
ws4.column_dimensions["C"].width = 10

START_COL = 4  # D 列 = W1
for i in range(S.TOTAL_WEEKS):
    col = START_COL + i
    ws4.column_dimensions[get_column_letter(col)].width = 3.6
    c = ws4.cell(row=3, column=col, value=f"W{i+1}")
    c.font = Font(name="微软雅黑", size=7.5, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor=C_HEAD)
    c.alignment = AL_C
    c.border = BORDER
    # 周起始日期（旋转）
    d = S.week_range(i + 1)[0]
    c2 = ws4.cell(row=2, column=col, value=d)
    c2.number_format = "m/d"
    c2.font = Font(name="微软雅黑", size=7, color="595959")
    c2.alignment = Alignment(horizontal="center", textRotation=90)
ws4["B3"] = "阶段"
ws4["B3"].font = F_HEAD
ws4["B3"].fill = PatternFill("solid", fgColor=C_HEAD)
ws4["B3"].alignment = AL_C
ws4["B3"].border = BORDER
ws4["C3"] = "周数"
ws4["C3"].font = F_HEAD
ws4["C3"].fill = PatternFill("solid", fgColor=C_HEAD)
ws4["C3"].alignment = AL_C
ws4["C3"].border = BORDER

r = 4
for idx, ph in enumerate(S.PHASES):
    w0, w1 = ph["weeks"]
    ws4.cell(row=r, column=2, value=f'{ph["name"]} {ph["title"]}').font = F_BOLD
    ws4.cell(row=r, column=2).alignment = AL_L
    ws4.cell(row=r, column=2).border = BORDER
    ws4.cell(row=r, column=3, value=f"{w1-w0+1}周").font = F_BODY
    ws4.cell(row=r, column=3).alignment = AL_C
    ws4.cell(row=r, column=3).border = BORDER
    for w in range(w0, w1 + 1):
        col = START_COL + w - 1
        c = ws4.cell(row=r, column=col)
        c.fill = PatternFill("solid", fgColor=PHASE_COLORS[idx])
        c.border = BORDER
    ws4.row_dimensions[r].height = 24
    r += 1

# 里程碑行
r_ms = r + 1
ws4.cell(row=r_ms, column=2, value="里程碑").font = F_BOLD
ws4.cell(row=r_ms, column=2).alignment = AL_L
ws4.cell(row=r_ms, column=2).border = BORDER
for m in S.MILESTONES:
    col = START_COL + m[2] - 1
    c = ws4.cell(row=r_ms, column=col, value=m[0])
    c.font = Font(name="微软雅黑", size=9, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="C00000")
    c.alignment = AL_C
    c.border = BORDER

# 里程碑说明
r = r_ms + 2
ws4.cell(row=r, column=2, value="里程碑说明").font = Font(name="微软雅黑", size=11, bold=True, color=C_HEAD)
r += 1
for m in S.MILESTONES:
    ws4.cell(row=r, column=2, value=f"{m[0]}（W{m[2]}）{m[1]}").font = F_BODY
    ws4.cell(row=r, column=2).alignment = AL_L
    ws4.merge_cells(start_row=r, start_column=2, end_row=r, end_column=9)
    ws4.cell(row=r, column=10, value=m[3]).font = F_BODY
    ws4.cell(row=r, column=10).alignment = AL_L
    ws4.merge_cells(start_row=r, start_column=10, end_row=r, end_column=22)
    r += 1

ws4.sheet_view.showGridLines = False
ws4.freeze_panes = "D4"

# ================================================================== 5. 里程碑
ws5 = wb.create_sheet("⑤ 里程碑")
ws5.sheet_properties.tabColor = "C00000"
head_row(ws5, 1, ["编号", "名称", "周次", "计划周起始", "达成标准", "状态", "实际完成日", "差距分析"],
         widths=[8, 16, 8, 14, 52, 10, 14, 26], height=30)
MILESTONE_STATUS = {
    "M1": ("进行中", None),      # 开题 12-30 前提交；答辩日期未知
    "M2": ("已达成", date(2026, 12, 1)),   # 基线/换景/背景/诊断完成（提前）
    "M3": ("已达成", date(2026, 12, 1)),   # 双向头 + 并集 + 验证集方案完成（提前）
    "M4": ("进行中", None),      # 主表已出；重复实验/主图/阶段报告待补
}
r = 2
for m in S.MILESTONES:
    mon, _ = S.week_range(m[2])
    m_status, m_done = MILESTONE_STATUS.get(m[0], ("未开始", None))
    fill_row(ws5, r, [m[0], m[1], f"W{m[2]}", mon, m[3], m_status, m_done, None],
             aligns="cclclcll", band=(r % 2 == 0))
    ws5.cell(row=r, column=4).number_format = "yyyy-mm-dd"
    ws5.cell(row=r, column=7).number_format = "yyyy-mm-dd"
    ws5.row_dimensions[r].height = 32
    r += 1
dv5 = DataValidation(type="list", formula1='"未开始,进行中,已达成,已延期"', allow_blank=True)
ws5.add_data_validation(dv5)
dv5.add(f"F2:F{r-1}")
for val, color in [("已达成", C_DONE), ("进行中", C_WIP), ("已延期", C_BLOCK)]:
    ws5.conditional_formatting.add(f"F2:F{r-1}",
                                   CellIsRule(operator="equal", formula=[f'"{val}"'],
                                              fill=PatternFill("solid", fgColor=color)))
ws5.freeze_panes = "A2"

# ================================================================== 6. 文献阅读
ws6 = wb.create_sheet("⑥ 文献阅读")
ws6.sheet_properties.tabColor = "7030A0"
head_row(ws6, 1, ["编号", "简称", "题目", "出处", "优先级", "计划周次", "状态", "笔记文件", "完成日期"],
         widths=[6, 18, 62, 22, 12, 10, 10, 24, 12], height=30)
# 文献阅读状态（按 short 匹配；2026-11-30 周检回填）
LIT_STATUS = {
    "ViT": ("已读完", date(2026, 11, 24)),
    "CLIP": ("已做笔记", date(2026, 11, 29)),
    "GroupDRO / Waterbirds": ("已做笔记", date(2026, 11, 29)),
    "LTC": ("精读中", None),
}
r = 2
for lit in S.LITERATURE:
    lit_status, lit_done = LIT_STATUS.get(lit["short"], ("未开始", None))
    fill_row(ws6, r, [lit["no"], lit["short"], lit["title"], lit["venue"], lit["prio"],
                      lit["when"], lit_status, None, lit_done],
             aligns="clcllcll", band=(r % 2 == 0))
    ws6.row_dimensions[r].height = 30
    if lit["kind"] == "core":
        for cc in range(1, 10):
            ws6.cell(row=r, column=cc).fill = PatternFill("solid", fgColor="FFF2CC")
    r += 1
dv6 = DataValidation(type="list", formula1='"未开始,精读中,已读完,已做笔记"', allow_blank=True)
ws6.add_data_validation(dv6)
dv6.add(f"G2:G{r-1}")
for val, color in [("已读完", C_DONE), ("精读中", C_WIP), ("已做笔记", "BDD7EE")]:
    ws6.conditional_formatting.add(f"G2:G{r-1}",
                                   CellIsRule(operator="equal", formula=[f'"{val}"'],
                                              fill=PatternFill("solid", fgColor=color)))
ws6.freeze_panes = "C2"
ws6.auto_filter.ref = f"A1:I{r-1}"

# ================================================================== 7. 实验记录
ws7 = wb.create_sheet("⑦ 实验记录")
ws7.sheet_properties.tabColor = "00B0F0"
ws7["A1"] = ("实验记录表：每跑一次实验填一行。原则——论文里每个数字都必须能在这张表里找到，"
             "并且能顺着“结果路径”找到原始日志。k 与头集合必须写清（并集 vs LTC 要同 k）；"
             "换景分数是 margin 变化、可正可负，不是准确率；背景识别 B1/B2/B3 三口径分开记。")
ws7["A1"].font = F_SUB
EXP_HEADERS = ["实验ID", "日期", "实验名称", "关键配置", "k", "头集合",
               "总体", "最差组", "换景分数(水)", "换景分数(陆)",
               "背景识别(B1)", "背景识别(B2)", "背景识别(B3)",
               "种子", "结果路径", "对应图表", "备注"]
EXP_WIDTHS = [12, 12, 26, 34, 6, 22, 9, 9, 12, 12, 12, 12, 12, 8, 30, 14, 24]
ws7.merge_cells("A1:Q1")
head_row(ws7, 2, EXP_HEADERS, widths=EXP_WIDTHS, height=32)
# 已完成的实验（2026-11-30 周检回填；数字均可在 code/results/csv/ 对应行溯源）
EXPERIMENTS = [
    ["B0-val", date(2026, 11, 29), "零样本基线(val)", "OpenAI ViT-B/16, fp32, bs32",
     "0", "—", "79.32%", "21.05%", "", "", "", "", "", 42,
     "csv/baseline_val.csv", "figures/b0/", "四组 55.64/21.05/98.29/83.69"],
    ["B0-test", date(2026, 11, 29), "零样本基线(test)", "同上",
     "0", "—", "79.43%", "23.52%", "", "", "", "", "", 42,
     "csv/baseline_test.csv", "—", "独立脚本复算一致（pred 不一致 0）"],
    ["B2", date(2026, 11, 29), "四组误差分析", "全量 val",
     "—", "—", "", "", "", "", "", "", "", 42,
     "csv/error_by_group.csv", "figures/b2/", "陆地捷径错误 78.9% vs 水面 16.3%"],
    ["B3", date(2026, 11, 29), "背景识别 B1/B2", "water/land 固定 prompt",
     "—", "—", "", "", "", "", "66.89%", "65.22%", "待补", 42,
     "csv/bg_probe.csv", "—", "水面侧 36.9/32.6；探针强 land 偏置；B3 待数据"],
    ["S50-val", date(2026, 11, 29), "换景分数(val)", "LaMa，40 张/方向",
     "—", "—", "", "", "+0.0152 (翻12.5%)", "+0.0165 (翻90.0%)", "", "", "", 42,
     "csv/swap_score.csv", "—", "Δ = 原图 margin − 换景 margin"],
    ["S50-test", date(2026, 11, 29), "换景分数(test)", "同上",
     "—", "—", "", "", "+0.0148 (翻10.0%)", "+0.0116 (翻80.0%)", "", "", "", 42,
     "csv/swap_score.csv", "—", "原图判对样本中 10.3% vs 66.7% 翻转"],
    ["LTC-val", date(2026, 11, 30), "LTC-MA 贡献编辑(val)", "OpenAI ViT-B/16；train 动态选头",
     "3", "L11H3, L11H9, L9H6", "80.98%", "25.56%", "", "", "", "", "", 42,
     "csv/ltc_repro.csv", "figures/ltc/", "随机同 k：79.29/21.30"],
    ["LTC-test", date(2026, 11, 30), "LTC-MA 贡献编辑(test)", "OpenAI train 动态选出的 3 头",
     "3", "L11H3, L11H9, L9H6", "81.50%", "28.82%", "", "", "", "", "", 42,
     "csv/ltc_repro.csv", "—", "随机同 k：79.41/22.90"],
    ["B4", date(2026, 11, 30), "TextSpan 式头评分 demo", "200 张 val 均衡；PRS 分解",
     "—", "—", "", "", "", "", "", "", "", 42,
     "csv/head_scores_demo.csv", "figures/b4/", "非最终 P_S；闭合误差 4e-7"],
    # ---- LAION 主线（2026-11-30 ~ 12-01 回填；数字均可在 code/results/csv/ 溯源）----
    ["LAION-B0-val", date(2026, 11, 30), "LAION 零样本基线(val)", "OpenCLIP laion2b_s34b_b88k",
     "0", "—", "76.81%", "55.64%", "", "", "", "", "", 42,
     "csv/w04_laion_baseline_summary.csv", "fig_w04_laion_*", "四组见 csv；论文主线基线"],
    ["LAION-B0-test", date(2026, 11, 30), "LAION 零样本基线(test)", "同上",
     "0", "—", "75.46%", "58.85%", "", "", "", "", "", 42,
     "csv/w04_laion_baseline_summary.csv", "—", "与 W04 一致"],
    ["LAION-LTC-KI-val", date(2026, 11, 30), "LTC+KI (LAION, val)",
     "MA+KI；Z_Y=[(11,5),(10,2)]；accept_no=2", "3", "L10H10,L11H3,L11H6",
     "80.90%", "75.32%", "", "", "", "", "", 42,
     "csv/laion_ltc_repro.csv", "fig_w04_laion_ltc", "官方固定头；对照基线"],
    ["LAION-LTC-KI-test", date(2026, 12, 1), "LTC+KI (LAION, test)", "同上",
     "3", "L10H10,L11H3,L11H6", "78.56%", "73.13%", "", "", "", "", "", 42,
     "csv/laion_ltc_repro.csv", "—", "round2；test 不再重跑"],
    ["LAION-B-union-val", date(2026, 12, 1), "方案B union+KI (val)", "全组统一 MA+KI",
     "3", "见 shortcut_sets_val_laion_maki.csv", "80.73%", "74.03%", "", "", "", "", "", 42,
     "csv/shortcut_sets_val_laion_maki.csv", "table_main_results", "主表方法"],
    ["LAION-B-union-test", date(2026, 12, 1), "方案B union+KI (test)", "同上",
     "3", "见 shortcut_sets_test_laion_maki.csv", "78.70%", "71.71%", "", "", "", "", "", 42,
     "csv/shortcut_sets_test_laion_maki.csv", "table_main_results", "test round3 一次"],
    ["LAION-B-LTC-val", date(2026, 12, 1), "方案B LTC+KI (val)", "全组统一 MA+KI",
     "3", "L10H10,L11H3,L11H6", "80.90%", "75.32%", "", "", "", "", "", 42,
     "csv/shortcut_sets_val_laion_maki.csv", "table_main_results", "对照臂"],
    ["LAION-B-LTC-test", date(2026, 12, 1), "方案B LTC+KI (test)", "同上",
     "3", "L10H10,L11H3,L11H6", "78.56%", "73.13%", "", "", "", "", "", 42,
     "csv/shortcut_sets_test_laion_maki.csv", "table_main_results", "对照臂"],
    ["LAION-B-water-val", date(2026, 12, 1), "方案B water-only+KI (val)", "全组统一 MA+KI",
     "3", "见 csv", "80.73%", "74.03%", "", "", "", "", "", 42,
     "csv/shortcut_sets_val_laion_maki.csv", "table_main_results", "单独抑制对照"],
    ["LAION-B-water-test", date(2026, 12, 1), "方案B water-only+KI (test)", "同上",
     "3", "见 csv", "78.65%", "71.49%", "", "", "", "", "", 42,
     "csv/shortcut_sets_test_laion_maki.csv", "table_main_results", "单独抑制对照"],
    ["LAION-B-random-val", date(2026, 12, 1), "方案B random+KI (val)", "全组统一 MA+KI；3 seeds",
     "3", "seeds 0/1/2", "79.46±0.13", "69.67±0.12", "", "", "", "", "", "0/1/2",
     "csv/shortcut_sets_val_laion_maki.csv", "table_main_results", "均值±std"],
    ["LAION-B-random-test", date(2026, 12, 1), "方案B random+KI (test)", "同上",
     "3", "seeds 0/1/2", "78.00±0.10", "66.92±0.12", "", "", "", "", "", "0/1/2",
     "csv/shortcut_sets_test_laion_maki.csv", "table_main_results", "均值±std"],
    ["B3-LAION", date(2026, 12, 1), "B3 独立场景(LAION)", "Intel seg_test 510 sea + 510 land",
     "—", "—", "", "", "", "", "", "", "88.73%", 42,
     "csv/b3_independent_scenes_laion.csv", "fig_b3_independent_scenes.png", "抑制后 83.63~85.88%"],
]

EXP_BLANK_ROWS = 50        # 空行数（至少 50）
r = 3
for exp in EXPERIMENTS:
    for cc, v in enumerate(exp, 1):
        cell = ws7.cell(row=r, column=cc, value=v)
        cell.border = BORDER
        cell.font = F_BODY
        cell.alignment = AL_L if cc in (3, 4, 6, 15, 17) else AL_C
    ws7.cell(row=r, column=2).number_format = "yyyy-mm-dd"
    ws7.row_dimensions[r].height = 30
    r += 1
for r in range(r, r + EXP_BLANK_ROWS):
    for cc in range(1, len(EXP_HEADERS) + 1):
        cell = ws7.cell(row=r, column=cc)
        cell.border = BORDER
        cell.font = F_BODY
        # 文字型列靠左，数值/日期/短标记列居中
        cell.alignment = AL_L if cc in (3, 4, 6, 15, 17) else AL_C
    ws7.cell(row=r, column=2).number_format = "yyyy-mm-dd"
    ws7.row_dimensions[r].height = 22
ws7.freeze_panes = "A3"

# ================================================================== 8. 周报
ws8 = wb.create_sheet("⑧ 周报")
ws8.sheet_properties.tabColor = "A9D08E"
ws8["A1"] = "每周复盘与导师汇报（每周日填，5 行以内发给导师）"
ws8["A1"].font = Font(name="微软雅黑", size=12, bold=True, color=C_HEAD)
head_row(ws8, 3, ["周次", "本周完成", "遇到的问题", "是否已求助", "下周计划", "导师反馈"],
         widths=[8, 40, 34, 12, 34, 30], height=28)
WEEKLY_NOTES = {
    1: ("环境/数据/冒烟（S07 PASS、Waterbirds 11,788、CLIP 权重）；S23–S26 注意力→CLIP 笔记；"
        "S34 GroupDRO+WGA；B0 val/test 基线；B2 误差分析；B1 Dataset；B3 背景识别 B1/B2；"
        "B5/S48–S50 换景（LaMa，val+test）；LTC-MA 动态选头复现（OpenAI，PRS 贡献编辑）；B4 头评分 demo；技术路线图",
        "LTC PRS 初版 OOM（已改预分配数组）；TELEA inpaint 灰块（S48 换 LaMa）；B3 数据未定",
        "否",
        "12-01 导师 4+2 问题并回写 §4/§6；TextSpan 精读；开题报告 v0；翻译（待确认）；周检归档"),
    2: ("LAION 主线 W7–W12 + 方案B MA+KI val/test；B3 独立场景补齐；开题报告 v0；"
        "W05 汇报 + 选头指标文档；导师汇报答复回填；补充对照实验启动",
        "union 未胜 LTC（负结果，如实写）；开题模板/答辩日期未定",
        "已问导师",
        "xlsx 周检；开题 v1.0（12-30 前）；补 k=4/5、MA-only、LTC 2/3 头对照；TextSpan/Wang/LTC 精读"),
}
r = 4
for w in range(1, S.TOTAL_WEEKS + 1):
    done_txt, prob_txt, ask, next_txt = WEEKLY_NOTES.get(w, (None, None, "否", None))
    fill_row(ws8, r, [f"W{w}", done_txt, prob_txt, ask, next_txt, None],
             aligns="clllll", band=(r % 2 == 0))
    ws8.row_dimensions[r].height = 60 if w in WEEKLY_NOTES else 30
    r += 1
dv8 = DataValidation(type="list", formula1='"否,已问导师,已问同门,已查资料"', allow_blank=True)
ws8.add_data_validation(dv8)
dv8.add(f"D4:D{r-1}")
ws8.freeze_panes = "B4"

# 打开时强制重算：openpyxl 只写公式不写值，Excel/WPS/LibreOffice 打开会自动算一遍
wb.calculation.fullCalcOnLoad = True


if __name__ == "__main__":
    wb.save(OUT)
    print("文献 %d 篇（core %d）、里程碑 %d 个、周报 %d 行、甘特 %d 周" % (
        len(S.LITERATURE), sum(1 for x in S.LITERATURE if x["kind"] == "core"),
        len(S.MILESTONES), S.TOTAL_WEEKS, S.TOTAL_WEEKS))
    print("OK ->", OUT)
