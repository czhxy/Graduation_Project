"""重绘 W06 的结果、排名和自注意力示意图。只读已归档的实验数据。"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from src.diagrams import STYLE, plt
from src.results import CSV_DIR, read_csv

OUT = ROOT / "report/pic"
INK, GREY, SEA, LAND = "#163149", "#526980", "#007976", "#AB581D"


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(12, height))
    fig.text(.055, 1-.5/height, title, color=INK, fontsize=21, weight="bold")
    fig.text(.055, 1-.85/height, subtitle, color=GREY, fontsize=12)
    return fig


def save(fig, name):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / f"w06_{name}.png", dpi=160, facecolor="white")
    plt.close(fig)


def results():
    rows = {r["method"]: r for r in read_csv("shortcut_sets_test_laion_maki.csv")}
    fig = canvas("干预后，两类错配组改善，匹配组下降",
                 "Waterbirds 测试集   /   分类准确率（%）   /   联合组和 LTC 均采用 MA + KI，抑制 3 个头", 5.3)
    ax = fig.add_axes([.18, .17, .75, .55])
    for y, (field, label) in enumerate(zip(
            ["waterbird_on_land", "landbird_on_water", "waterbird_on_water", "landbird_on_land"],
            ["水鸟 · 陆地", "陆鸟 · 水面", "水鸟 · 水面", "陆鸟 · 陆地"])):
        ax.text(53, y, label, ha="right", va="center", color=INK, fontsize=14)
        a, b, c = [100 * float(rows[m][field]) for m in ("baseline", "MA+KI-union", "MA+KI-ltc")]
        ax.plot([a, b], [y, y], lw=4, color="#CAD9E0", zorder=2)
        for x, color, marker, offset, name in [(a, GREY, "o", 0, "基线"),
                                               (b, SEA, "o", 0, "联合组"),
                                               (c, LAND, "D", .31, "LTC")]:
            ax.scatter(x, y+offset, s=87, c=color, marker=marker, label=name if not y else None, zorder=3)
            ax.text(x+(1 if x >= (a+b)/2 else -1), y+offset, f"{x:.2f}", color=color,
                    va="center", ha="left" if x >= (a+b)/2 else "right", fontsize=12)
    ax.set(xlim=(54, 100), ylim=(3.65, -.35), yticks=[], xticks=range(60, 101, 10))
    ax.axhline(1.65, color="#D9E3E9")
    ax.grid(axis="x", color="#EAF0F3")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GREY)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=3, frameon=False, fontsize=12)
    fig.text(.055, .04, "连线连接基线与联合组。每种方法的四组准确率中，最低值为 WGA。", color=GREY, fontsize=11)
    save(fig, "results")


def ranks():
    with (CSV_DIR / "head_metric_detail_laion.csv").open(encoding="utf-8-sig") as f:
        data = {(r["head"], r["metric"], r["direction"]): int(r["rank"]) for r in csv.DictReader(f)}
    fig = canvas("同一个头，换一种指标会排第几？",
                 "训练集   /   共 144 个头，数值越小越靠前   /   深色标出各列前三名", 5.7)
    ax = fig.add_axes([.055, .08, .89, .73])
    ax.set(xlim=(-1.2, 3.5), ylim=(5.55, -1.5))
    ax.axis("off")
    for i, head in enumerate(dict.fromkeys(k[0] for k in data)):
        ax.text(-1.18, i, head, va="center", fontsize=14, color=INK, weight="bold")
        for j, title in enumerate(["水面方向分", "陆地方向分", "水面连续对比", "陆地连续对比"]):
            rank = data[head, "bg_direction" if j < 2 else "neg_contrast", "land" if j % 2 else "water"]
            color = LAND if j % 2 else SEA
            if not i:
                ax.text(j, -1, title, color=color, fontsize=14, ha="center", va="center")
            ax.barh(i, .97, left=j-.485, height=.91, color=color if rank <= 3 else "#F0F4F6")
            ax.text(j, i, str(rank), ha="center", va="center", fontsize=14, color="white" if rank <= 3 else INK)
    save(fig, "ranks")


def attention():
    fig = canvas("多头自注意力如何更新 CLS？",
                 "ViT-B/16   /   单张图像，省略批次维   /   197 个位置 = 1 个 CLS + 196 个图像块", 4.9)
    ax = fig.add_axes([.04, .05, .92, .7])
    ax.set(xlim=(0, 12), ylim=(0, 4))
    ax.axis("off")
    for i, (title, body, shape) in enumerate([
            ("同一序列", "层归一化后\n分别生成 Q、K、V", "197 × 768"),
            ("单头权重", "CLS 查询所有键\n按行做 softmax", "1 × 197"),
            ("加权求和", "按权重汇总\n197 个值向量", "1 × 64"),
            ("合并 12 个头", "拼接后做输出投影\n加回 CLS 残差", "1 × 768")]):
        x = 1.5 + i*3
        color = SEA if i in (1, 2) else INK
        ax.bar(x, 2.8, width=2.55, bottom=.9, color="#E4F4EF" if color == SEA else "#EDF2F7")
        for y, text, size in [(3.16, title, 15), (2.3, body, 12), (1.36, shape, 15)]:
            ax.text(x, y, text, fontsize=size, ha="center", va="center", color=color, weight="normal" if y == 2.3 else "bold")
        if i < 3:
            ax.annotate("", (x+1.75, 2.3), (x+1.25, 2.3), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.6))
    ax.text(.22, .32, "中间两步在 12 个头上并行计算。图中只跟踪 CLS 行，其余位置也各自发起查询。", fontsize=12, color=GREY)
    save(fig, "attention")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        results()
        ranks()
        attention()
