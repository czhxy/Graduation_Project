"""核对统一前向结果，并在相同图片上配对统计两项任务。"""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code/results/csv"
METHODS = ["baseline", "common", "union", "ltc", "dual"]
LABELS = ["原模型", "共有两头", "原并集", "LTC", "双指标"]
GROUPS = [
    "waterbird_on_water",
    "waterbird_on_land",
    "landbird_on_land",
    "landbird_on_water",
]


def read(name):
    with (CSV / f"{name}_laion.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (CSV / f"joint_forward_{name}_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    data = read("joint_forward_predictions")
    old = read("dual_bg_predictions")
    summary = {(r["probe"], r["method"]): r for r in read("joint_forward_summary")}
    assert len(data) == len(old) == 3418 and len(summary) == 15
    for r, p in zip(data, old):
        assert all(r[k] == p[k] for k in ("img_id", "place", "probe", "filename"))
        for k in METHODS:
            assert r[k + "_bg"] == p[k]
            for task in ["bird", "bg"] if r["probe"] == "B1" else ["bg"]:
                assert int(r[k + "_" + task]) == int(
                    float(r[k + "_" + task + "_margin"]) > 0
                )
    b1 = [r for r in data if r["probe"] == "B1"]
    assert len(set(r["img_id"] for r in b1)) == 1199
    g = np.array([int(r["group"]) for r in b1])
    assert np.bincount(g).tolist() == [133, 133, 467, 466]
    for r in b1:
        assert int(r["group"]) == 2 * (1 - int(r["y"])) + int(r["y"] != r["place"])
    ok = np.array(
        [
            [[r[k + "_bird"] == r["y"], r[k + "_bg"] == r["place"]] for k in METHODS]
            for r in b1
        ]
    )
    ok = np.concatenate([ok, ok.all(2, keepdims=True)], axis=2)
    metrics = ["overall", "bg_acc", "both_correct", "wga", *GROUPS]
    actual = np.column_stack(
        [
            ok.mean(0),
            np.min([ok[g == j, :, 0].mean(0) for j in range(4)], axis=0),
            *[ok[g == j, :, 0].mean(0) for j in range(4)],
        ]
    )
    for i, k in enumerate(METHODS):
        np.testing.assert_allclose(
            actual[i], [float(summary["B1", k][m]) for m in metrics]
        )
    by_group = []
    for i, k in enumerate(METHODS):
        for j, label in enumerate(GROUPS):
            subset = ok[g == j, i, :]
            bird, bg, both = subset.sum(0)
            by_group.append(
                dict(
                    method=k,
                    group=label,
                    n=len(subset),
                    bird=bird,
                    bg=bg,
                    both=both,
                    bird_only=bird - both,
                    bg_only=bg - both,
                    neither=len(subset) - bird - bg + both,
                )
            )
    save("groups", by_group)
    for probe in ["B1", "B2", "B3"]:
        for k in METHODS:
            correct = sum(
                r[k + "_bg"] == r["place"] for r in data if r["probe"] == probe
            )
            assert correct == int(summary[probe, k]["correct"])
    rng = np.random.default_rng(20261215)
    # 每轮在四组内重抽相同的图片索引，双任务与全部方案使用同一组抽样权重。
    sums = np.zeros((10000, 5, 3))
    parts = []
    for j in range(4):
        x = ok[g == j]
        weights = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=10000)
        counts = (weights.astype(float) @ x.reshape(len(x), -1)).reshape(10000, 5, 3)
        sums += counts
        parts.append(counts[:, :, 0] / len(x))
    boot = np.concatenate(
        [sums / len(g), np.min(parts, axis=0)[:, :, None], np.stack(parts, axis=2)],
        axis=2,
    )
    intervals = []
    changes = []
    for i, k in enumerate(METHODS[:-1]):
        for t, m in enumerate(metrics):
            delta = (boot[:, -1, t] - boot[:, i, t]) * 100
            lo, hi = np.quantile(delta, [0.025, 0.975])
            intervals.append(
                dict(
                    reference=k,
                    metric=m,
                    delta_pp=(actual[-1, t] - actual[i, t]) * 100,
                    low=lo,
                    high=hi,
                )
            )
        for j, group in enumerate(GROUPS + ["all"]):
            mask = g == j if j < 4 else np.ones(len(g), bool)
            before = ok[mask, i, :]
            after = ok[mask, -1, :]
            fixed = ~before & after
            lost = before & ~after
            changes.append(
                dict(
                    reference=k,
                    group=group,
                    n=len(before),
                    bird_fixed=fixed[:, 0].sum(),
                    bird_lost=lost[:, 0].sum(),
                    bg_fixed=fixed[:, 1].sum(),
                    bg_lost=lost[:, 1].sum(),
                    both_fixed=fixed[:, 2].sum(),
                    both_lost=lost[:, 2].sum(),
                    bird_fixed_bg_lost=(fixed[:, 0] & lost[:, 1]).sum(),
                    bird_fixed_bg_retained=(
                        fixed[:, 0] & before[:, 1] & after[:, 1]
                    ).sum(),
                    dual_both=after[:, 2].sum(),
                )
            )
    save("intervals", intervals)
    save("changes", changes)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    colors = ["#758797", "#65719b", "#3085a5", "#ad6539", "#007568"]
    for ax, t, title in zip(
        axes, [3, 1, 2], ["鸟类最差组准确率", "原图背景准确率", "同图两项均正确"]
    ):
        values = actual[:, t] * 100
        ax.barh(range(5), values, color=colors, height=0.58)
        for j, v in enumerate(values):
            ax.text(v + 1, j, f"{v:.2f}", va="center", fontsize=10)
        ax.set_yticks(range(5), LABELS)
        ax.invert_yaxis()
        ax.set_xlim(0, 90)
        ax.set_title(title)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("同一份图像特征上的鸟类与背景识别（%）", fontsize=16)
    fig.text(
        0.5,
        0.035,
        "Waterbirds 验证集 1,199 张  /  LAION ViT-B/16  /  前向均值消融，未加入 KI",
        ha="center",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(ROOT / "paper/03_图表/fig_joint_forward.png", dpi=180)


if __name__ == "__main__":
    main()
