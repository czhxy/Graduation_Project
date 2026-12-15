"""验证集强度网格、双目标 Pareto 前沿与配对区间。"""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code/results/csv"


def read(name):
    with (CSV / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (CSV / f"strength_{name}_val_laion.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    ref = [r for r in read("joint_forward_predictions_laion.csv") if r["probe"] == "B1"]
    runs = read("strength_predictions_val_laion.csv")
    assert len(runs) == 121 and len(ref) == 1199
    groups = np.array([int(r["group"]) for r in ref])
    targets = np.array([[int(r["y"]), int(r["place"])] for r in ref])
    metrics = []
    hits = []
    for i, r in enumerate(runs):
        a, b = int(r["L10H10_pct"]), int(r["L11H6_pct"])
        assert (a, b) == (i // 11 * 10, i % 11 * 10)
        pred = np.array([list(r["bird_bits"]), list(r["bg_bits"])], int).T
        assert pred.shape == targets.shape and np.isin(pred, [0, 1]).all()
        if i in (0, 120):
            k = "baseline" if i == 0 else "common"
            np.testing.assert_array_equal(
                pred, [[int(x[k + "_bird"]), int(x[k + "_bg"])] for x in ref]
            )
        ok = pred == targets
        hits.append(np.column_stack([ok, ok.all(1)]))
        acc = [ok[groups == j, 0].mean() for j in range(4)]
        metrics.append(
            dict(
                L10H10_pct=a,
                L11H6_pct=b,
                wga=min(acc),
                bird=ok[:, 0].mean(),
                bg=ok[:, 1].mean(),
                both=ok.all(1).mean(),
                waterbird_on_water=acc[0],
                waterbird_on_land=acc[1],
                landbird_on_land=acc[2],
                landbird_on_water=acc[3],
                water_bg=ok[targets[:, 1] == 1, 1].mean(),
                land_bg=ok[targets[:, 1] == 0, 1].mean(),
            )
        )
    for r in metrics:
        r["pareto"] = int(
            not any(
                x["wga"] >= r["wga"]
                and x["bg"] >= r["bg"]
                and (x["wga"] > r["wga"] or x["bg"] > r["bg"])
                for x in metrics
            )
        )

    def best(ids):
        return max(
            ids,
            key=lambda i: (metrics[i]["wga"], metrics[i]["bg"], -sum(divmod(i, 11))),
        )

    picks = {
        "baseline": 0,
        "H10_full": 110,
        "H6_full": 10,
        "both_full": 120,
        "H10_best": best(range(0, 121, 11)),
        "H6_best": best(range(11)),
        "equal_best": best(range(0, 121, 12)),
        "budget": best(
            i for i, r in enumerate(metrics) if r["bg"] >= metrics[0]["bg"] - 0.01
        ),
        "peak": best(range(121)),
    }
    save("grid", metrics)
    front = sorted([r for r in metrics if r["pareto"]], key=lambda r: r["bg"])
    save("pareto", front)
    save("selected", [dict(case=k, **metrics[i]) for k, i in picks.items()])
    # 固定所列配置后做分组配对重抽，不把验证集筛选收益解释成泛化收益。
    rng = np.random.default_rng(20261215)
    idx = list(picks.values())
    sums = np.zeros((10000, len(idx), 3))
    by_group = []
    for j in range(4):
        x = np.stack(hits, axis=1)[groups == j][:, idx]
        n = len(x)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        counts = (weights.astype(float) @ x.reshape(n, -1)).reshape(10000, len(idx), 3)
        sums += counts
        by_group.append(counts[:, :, 0] / n)
    boot = np.concatenate(
        [sums / len(ref), np.min(by_group, axis=0)[:, :, None]], axis=2
    )
    intervals = []
    for j, k in enumerate(picks):
        for t, m in enumerate(["bird", "bg", "both", "wga"]):
            for base in ["baseline", "both_full"]:
                ref_idx = list(picks).index(base)
                lo, hi = np.quantile(
                    (boot[:, j, t] - boot[:, ref_idx, t]) * 100, [0.025, 0.975]
                )
                intervals.append(
                    dict(
                        case=k,
                        reference=base,
                        metric=m,
                        delta_pp=(metrics[idx[j]][m] - metrics[idx[ref_idx]][m]) * 100,
                        low=lo,
                        high=hi,
                    )
                )
    save("intervals", intervals)
    plot(metrics, front, picks)
    cross_check(np.stack(hits), groups)


def cross_check(hits, groups):
    # 分类器和均值固定，仅强度选择在每个训练折内重做。按整轮合并留出预测后计算 WGA。
    rng = np.random.default_rng(20261215)
    choices, results = [], []
    for repeat in range(20):
        folds = np.empty(len(groups), dtype=int)
        for g in range(4):
            ids = rng.permutation(np.flatnonzero(groups == g))
            folds[ids] = np.arange(len(ids)) % 5
        held = {k: np.zeros((len(groups), 3), bool) for k in ["budget", "peak"]}
        for fold in range(5):
            test = folds == fold
            train = ~test
            bg = hits[:, train, 1].mean(1)
            wga = np.min(
                [hits[:, train & (groups == g), 0].mean(1) for g in range(4)], axis=0
            )
            for k, out in held.items():
                allowed = (
                    np.flatnonzero(bg >= bg[0] - 0.01)
                    if k == "budget"
                    else range(len(bg))
                )
                i = max(allowed, key=lambda j: (wga[j], bg[j], -sum(divmod(j, 11))))
                out[test] = hits[i, test]
                choices.append(
                    dict(
                        repeat=repeat,
                        fold=fold,
                        rule=k,
                        L10H10_pct=i // 11 * 10,
                        L11H6_pct=i % 11 * 10,
                    )
                )
        for k, out in held.items():
            results.append(
                dict(
                    repeat=repeat,
                    rule=k,
                    wga=min(out[groups == g, 0].mean() for g in range(4)),
                    bg=out[:, 1].mean(),
                    bird=out[:, 0].mean(),
                    both=out[:, 2].mean(),
                )
            )
    save("fold_choices", choices)
    save("heldout", results)


def plot(rows, front, picks):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
    for ax, key, title in zip(
        axes[:2], ["wga", "bg"], ["鸟类最差组准确率（%）", "原图背景准确率（%）"]
    ):
        grid = np.array([r[key] for r in rows]).reshape(11, 11).T * 100
        im = ax.imshow(grid, origin="lower", cmap="viridis", interpolation="nearest")
        ax.set_xticks(range(0, 11, 2), range(0, 101, 20))
        ax.set_yticks(range(0, 11, 2), range(0, 101, 20))
        ax.set_xlabel("L10H10 抑制强度（%）")
        ax.set_ylabel("L11H6 抑制强度（%）")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.76, pad=0.03)
    ax = axes[2]
    ax.scatter(
        [r["bg"] * 100 for r in rows],
        [r["wga"] * 100 for r in rows],
        s=20,
        color="#9aaabb",
    )
    ax.plot(
        [r["bg"] * 100 for r in front],
        [r["wga"] * 100 for r in front],
        "o-",
        color="#008777",
        ms=4,
        label="Pareto 前沿",
    )
    for k, label, c, marker in [
        ("baseline", "原模型", "#171d28", "s"),
        ("both_full", "双头 100%", "#894699", "D"),
        ("budget", "背景降幅 ≤ 1 个百分点时最优", "#db6316", "*"),
    ]:
        r = rows[picks[k]]
        ax.scatter(
            r["bg"] * 100,
            r["wga"] * 100,
            s=85,
            color=c,
            marker=marker,
            label=label,
            zorder=5,
        )
    ax.set_xlabel("原图背景准确率（%）")
    ax.set_ylabel("鸟类最差组准确率（%）")
    ax.set_title("同一前向模型的双目标权衡")
    ax.legend(loc="best", frameon=True, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("共有两头独立强度扫描  /  Waterbirds 验证集 1,199 张", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(ROOT / "paper/03_图表/fig_strength_val.png", dpi=180)


if __name__ == "__main__":
    main()
