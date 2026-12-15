"""从逐图 CSV 生成本地案例页，图片按相对路径读取。"""

import csv
from statistics import mean, median
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "code/results/csv/explain_samples_val_laion.csv").open(
    encoding="utf8"
) as f:
    rows = list(csv.DictReader(f))
names = dict(
    landbird_on_water="陆鸟 · 水面",
    waterbird_on_land="水鸟 · 陆地",
    landbird_on_land="陆鸟 · 陆地",
    waterbird_on_water="水鸟 · 水面",
)


def score(row, key):
    return float(row[key]) * 1000


def correct(row, key):
    return (score(row, key) > 0) == int(row["y"])


def gallery(left, right, subset):
    result = "<section>"
    for r in subset:
        a, b = score(r, left), score(r, right)
        fixed = correct(r, right)
        assert fixed != correct(r, left)
        label = "纠正" if fixed else "新增错误"
        path = "../../data/raw/waterbirds/" + quote(r["img_filename"])
        result += f"""<article><a href="{path}"><img src="{path}" alt="样本 {r["img_id"]}"></a>
        <p><strong class="{"good" if fixed else "bad"}">{label}</strong>　{names[r["group"]]}　#{r["img_id"]}</p>
        <b>{a:+.3f} → {b:+.3f}</b>　变化 {b - a:+.3f}</article>"""
    return result + "</section>"


page = """<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>背景依赖与分类翻转</title><style>
body{max-width:1040px;margin:4% auto;padding:0 3%;font:16px/1.65 system-ui;color:#183548;background:#f4f6f5}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(286px,1fr));gap:16px}
article,table{background:white;border-radius:10px;padding:14px}img{width:100%;height:200px;object-fit:contain;background:#eef2f3}
.good{color:#007464}.bad{color:#b63f21}h2{margin-top:2em}table{width:100%;text-align:center;font-variant-numeric:tabular-nums}
td{padding:8px}span{display:block;height:6px}small{color:#436274}@media print{article,table{break-inside:avoid}}
</style><small>Waterbirds　/　LAION ViT-B/16　/　验证集 1,199 张</small>
<h1>哪些鸟跨过了分类边界？</h1>
<p>全页分差为（水鸟得分 − 陆鸟得分）× 1,000。正值判水鸟，负值判陆鸟。图片标注真实类别和背景，点击查看原图。</p>
<h2>01　从基线到联合三头 MA+KI</h2>
<p>每组分别展示纠正与新增错误。按分差变化绝对值取最接近该类中位数的一张，同距取较小编号。</p>"""
examples = []
for group in names:
    for fixed in (True, False):
        subset = [
            r
            for r in rows
            if r["group"] == group
            and correct(r, "baseline") != fixed
            and correct(r, "MA+KI_union") == fixed
        ]

        def change(r):
            return abs(score(r, "baseline") - score(r, "MA+KI_union"))

        mid = median(map(change, subset))
        examples.append(
            min(subset, key=lambda r: (abs(change(r) - mid), int(r["img_id"])))
        )
page += gallery("baseline", "MA+KI_union", examples)
page += """<h2>02　均值替换把分差推向哪一类？</h2>
<p>每列为单个头完全替换后的组内平均分差变化。蓝色向右偏水鸟，橙色向左偏陆鸟。前两列为共有头，后两列是两种备选第三头。此表不含 KI。</p>
<table><tr><th>真实组</th><th>L11H6</th><th>L10H10</th><th>L0H10</th><th>L11H3</th></tr>"""
for group, name in names.items():
    page += f"<tr><td>{name}</td>"
    for head in ["L11H6", "L10H10", "L0H10", "L11H3"]:
        v = mean(score(r, "d_" + head) for r in rows if r["group"] == group)
        page += f"""<td>{v:+.3f}<span style="margin-left:{50 + min(v, 0) * 10}%;width:{abs(v) * 10}%;background:{"#2475a6" if v > 0 else "#cf612e"}"></span></td>"""
    page += "</tr>"
page += """</table><h2>03　L11H3 从 75% 加到 100%</h2>
<p>固定共有两头和 KI。以下为全部翻转样本，其余 1,196 张预测类别不变。三个样本都从水鸟转为陆鸟。</p>"""
page += gallery(
    "MA+KI_75",
    "MA+KI_100",
    [r for r in rows if correct(r, "MA+KI_75") != correct(r, "MA+KI_100")],
)
page += "<p>分差来自 PRS 线性分类器，不能视为概率或像素定位证据。图片依赖本地 Waterbirds 数据目录。</p></html>"
(ROOT / "paper/00_开题/验证集分类翻转案例.html").write_text(page, encoding="utf8")
