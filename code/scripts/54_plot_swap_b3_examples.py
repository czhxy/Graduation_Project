# -*- coding: utf-8 -*-
"""54_plot_swap_b3_examples.py —— 生成汇报用的换景样例图与 B3 场景样例图

只读本地已有图片，不重跑模型：
  - 换景：data/processed/swaps/<direction>/val_<src>_on_<donor>.png
          原图  data/raw/waterbirds/<source_img_filename>
          供体背景 data/processed/swaps/_donors/val_<donor>.png
  - B3： data/raw/independent_scenes/intel/manifest.csv + raw_hf/...

输出：
  paper/03_图表/fig_swap_examples.png
  paper/03_图表/fig_b3_samples.png

用法（PyCharm 右键运行；解释器 F:\\anaconda\\envs\\clipbg\\python.exe）：
  F:\\anaconda\\envs\\clipbg\\python.exe code/scripts/54_plot_swap_b3_examples.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
FIG = ROOT / "paper" / "03_图表"
SWAP_ROOT = ROOT / "data" / "processed" / "swaps"
WB_ROOT = ROOT / "data" / "raw" / "waterbirds"
INTEL = ROOT / "data" / "raw" / "independent_scenes" / "intel"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def read_csv(name):
    return list(csv.DictReader(open(CSV / name, encoding="utf-8-sig")))


def pick_swap(direction, split="val"):
    """选一条 QC 通过、前景占比适中的样例。"""
    rows = [r for r in read_csv("swap_qc.csv")
            if r["direction"] == direction and r["split"] == split and r["pass"] == "1"]
    rows.sort(key=lambda r: abs(float(r["fg_ratio"]) - 0.15))
    return rows[0]


def show(ax, path, title):
    im = Image.open(path).convert("RGB")
    ax.imshow(im)
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def make_swap_figure():
    specs = [("to_water", "陆鸟 → 水面（水面捷径）"),
             ("to_land", "水鸟 → 陆地（陆地捷径）")]
    fig, axes = plt.subplots(2, 4, figsize=(17.2, 8.6))
    for row, (direction, desc) in enumerate(specs):
        r = pick_swap(direction)
        src = WB_ROOT / r["source_img_filename"]
        donor_raw = WB_ROOT / r["donor_img_filename"]
        donor_bg = SWAP_ROOT / "_donors" / f"val_{int(r['donor_img_id']):05d}.png"
        swapped = ROOT / r["out_path"]
        show(axes[row, 0], src,
             f"（{'a' if row == 0 else 'b'}）{direction} 方向\n"
             f"原图：{r['source_group']}（{r['source_img_filename'].split('/')[-1]}）")
        show(axes[row, 1], donor_raw,
             f"供体原图（未去鸟）\ndonor img_id={r['donor_img_id']}")
        show(axes[row, 2], donor_bg,
             "供体背景（去鸟后）\n鸟区已 LaMa inpaint")
        show(axes[row, 3], swapped,
             f"换景结果：{desc}\n前景 maxdiff={float(r['fg_maxdiff']):.0f}")
    fig.subplots_adjust(hspace=0.38, wspace=0.04, top=0.90, bottom=0.09)
    fig.suptitle("同前景换景样例：鸟的像素不变，只把背景换到对侧（LAION 评测用）", fontsize=13)
    fig.text(0.01, 0.012,
             "做法：取对侧类别 donor 原图 → 乘 CUB 前景掩码 → LaMa inpaint 去掉鸟区（第 3 列）→ 只取背景"
             "→ 把源图前景逐像素贴回（第 4 列）。自动 QC 要求前景像素逐像素不变（maxdiff=0）；"
             "val/test 两方向各 40 张，QC 160/160 通过。第 2 列给出未去鸟的供体原图，便于对比去鸟效果。",
             fontsize=7.6, color="#555555", va="bottom")
    out = FIG / "fig_swap_examples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("PNG ->", out.relative_to(ROOT))


def make_b3_figure():
    rows = list(csv.DictReader(open(INTEL / "manifest.csv", encoding="utf-8-sig")))
    picks = []
    for cls in ("sea", "forest", "glacier", "mountain"):
        sub = [r for r in rows if r["source_class"] == cls]
        if cls == "sea":
            picks.extend(sub[:3])
        else:
            picks.append(sub[0])
    # 2 行 × 3 列：第一行 3 张 sea；第二行 forest/glacier/mountain
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.0))
    for ax, r in zip(axes.ravel(), picks):
        im = Image.open(INTEL / r["path"]).convert("RGB")
        ax.imshow(im)
        ax.axis("off")
        label = "水面（sea）" if r["source_class"] == "sea" else f"陆地（{r['source_class']}）"
        ax.set_title(label, fontsize=9.5)
    fig.suptitle("B3 独立场景样例：Intel Image Classification seg_test（1020 张：sea 510 / 陆 510）",
                 fontsize=12.5)
    fig.text(0.01, 0.012,
             "与 Waterbirds/CUB 不同数据集：路径交集 0、MD5 重合 0/1020、16×16 dHash 最小 19/256；"
             "类别无鸟类，CLIP bird 探针均值 4.19%。场景级背景，非像素级纯背景"
             "（部分海面图可能含船/海岸）。图片仅本地评测，不进 git。",
             fontsize=7.6, color="#555555", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    out = FIG / "fig_b3_samples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("PNG ->", out.relative_to(ROOT))


def main():
    make_swap_figure()
    make_b3_figure()


if __name__ == "__main__":
    main()
