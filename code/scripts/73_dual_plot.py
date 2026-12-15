"""展示训练集双指标选头依据。"""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
with (root / "code/results/csv/dual_train_scores.csv").open(encoding="utf8") as f:
    rows = list(csv.DictReader(f))
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, direction, title in zip(
    axes, ["to_water", "to_land"], ["陆鸟换水面", "水鸟换陆地"]
):
    ax.set_title(title, pad=12)
    ax.axhline(0, color="#a3b2c1", lw=0.8)
    ax.axvline(0, color="#a3b2c1", lw=0.8)
    for r in rows:
        if r["direction"] != direction or r["eligible"] != "1":
            continue
        name = r["head"]
        x, y = float(r["spatial"]), float(r["decision"])
        chosen = name in ["L10H10", "L11H6", "L9H8"]
        marked = chosen or name in ["L11H3", "L0H10"]
        color = ("#00796b" if chosen else "#c3581d") if marked else "#b1becc"
        ax.scatter(x, y, s=44 if marked else 14, color=color, zorder=3 if marked else 1)
        if marked:
            offset = {"L0H10": (2, 13), "L9H8": (-10, 10)}.get(name, (5, 5))
            ax.annotate(
                name,
                (x, y),
                xytext=offset,
                textcoords="offset points",
                color=color,
                weight="bold",
            )
    ax.set_xlim(-1, 1)
    ax.set_ylim(min(ax.get_ylim()[0], -1), 10)
    ax.set_xlabel("背景选择性")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("朝新背景对应类别的分差变化 × 1,000")
fig.suptitle("训练集换景实验  /  双指标为何选中 L9H8？", fontsize=16)
fig.text(
    0.5,
    0.025,
    "绿色为双指标联合三头，橙色为原并集和 LTC 的备选第三头。每个方向 40 对，排除两个 KI 目标头。",
    ha="center",
)
fig.tight_layout(rect=[0, 0.065, 1, 0.955])
fig.savefig(root / "paper/03_图表/fig_dual_train.png", dpi=180)
