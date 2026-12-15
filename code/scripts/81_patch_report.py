"""配对统计激活替换，所有分差以真实类别为正，单位为余弦差乘一千。"""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code/results/csv"
DIRECTIONS = ["to_water", "to_land"]
LABELS = ["换水面", "换陆地"]


def save(name, rows):
    with (CSV / f"patch_{name}_val_laion.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)


def load(name):
    with (CSV / f"patch_{name}_val_laion.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarize(source):
    rows = load(source)
    result = []
    rng = np.random.default_rng(20261215)
    for d in DIRECTIONS:
        data = {}
        for r in rows:
            if r["direction"] == d:
                arm = data.setdefault(r["arm"], {})
                assert r["img_id"] not in arm
                arm[r["img_id"]] = [
                    float(r[k]) for k in ["original", "swap", "restored", "reverse"]
                ]
        ids = sorted(data["base"])
        assert len(ids) == 40
        arrays = {k: np.array([v[i] for i in ids]).T for k, v in data.items()}
        o, s = arrays["base"][:2]
        assert np.isfinite(list(arrays.values())).all() and np.all(
            np.array(list(arrays.values())) != 0
        )
        assert all(np.array_equal(x[:2], arrays["base"][:2]) for x in arrays.values())
        gap = (o - s).mean()
        flip = (o > 0) & (s < 0)
        boot = rng.integers(40, size=(10000, 40))
        for k, (orig, swap, p, q) in arrays.items():
            if "_ref" in k or k == "base":
                continue
            refs = np.array([v for a, v in arrays.items() if a.startswith(k + "_ref")])
            row = dict(
                direction=d,
                arm=k,
                n=len(ids),
                orig_ok=int((o > 0).sum()),
                swap_ok=int((s > 0).sum()),
                gap=gap,
                flipped=int(flip.sum()),
                rescued=int((flip & (p > 0)).sum()),
                corrected=int(((s < 0) & (p > 0)).sum()),
                broken=int(((s > 0) & (p < 0)).sum()),
                restored_ok=int((p > 0).sum()),
                induced=int(((o > 0) & (q < 0)).sum()),
                reverse_ok=int((q > 0).sum()),
                controls=len(refs),
            )
            for name, values, j in [("recover", p - s, 2), ("reverse", o - q, 3)]:
                row[name] = values.mean()
                row[name + "_pct"] = 100 * values.mean() / gap
                lo, hi = np.quantile(values[boot].mean(1), [0.025, 0.975])
                row[name + "_lo"], row[name + "_hi"] = lo, hi
                if len(refs):
                    controls = refs[:, j] - s if j == 2 else o - refs[:, j]
                    row[name + "_ref"] = controls.mean()
                    row[name + "_ref_max"] = controls.mean(1).max()
                    row[name + "_ref_ge"] = int(
                        (controls.mean(1) >= values.mean()).sum()
                    )
                    paired = values - controls.mean(0)
                    row[name + "_diff_lo"], row[name + "_diff_hi"] = np.quantile(
                        paired[boot].mean(1), [0.025, 0.975]
                    )
            result.append(row)
    return result


def contrasts():
    rng = np.random.default_rng(20261215)
    values = {}
    for src in ["pairs", "region_pairs"]:
        for r in load(src):
            if "_ref" in r["arm"]:
                continue
            key = (r["direction"], r["arm"])
            values.setdefault(key, {})[r["img_id"]] = float(r["restored"]) - float(
                r["swap"]
            )
    result = []
    for d in DIRECTIONS:
        ids = sorted(values[d, "AB"])
        boot = rng.integers(len(ids), size=(10000, len(ids)))
        for left, right in [
            ("ltc", "AB"),
            ("dual", "AB"),
            ("union", "AB"),
            ("AB_bg", "AB_full"),
            ("ltc_bg", "ltc_full"),
            ("H3_bg", "H3_full"),
        ]:
            delta = np.array([values[d, left][i] - values[d, right][i] for i in ids])
            lo, hi = np.quantile(delta[boot].mean(1), [0.025, 0.975])
            result.append(
                dict(
                    direction=d,
                    left=left,
                    right=right,
                    delta=delta.mean(),
                    lo=lo,
                    hi=hi,
                )
            )
    save("contrasts", result)


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, d, label in zip(axes, DIRECTIONS, LABELS):
        subset = [r for r in rows if r["direction"] == d]
        for i, r in enumerate(subset):
            for key, shift, color, title in [
                ("recover", -0.14, "#03796e", "原图 → 换景图"),
                ("reverse", 0.14, "#bb622c", "换景图 → 原图"),
            ]:
                x = r[key]
                ax.errorbar(
                    x,
                    i + shift,
                    xerr=[[x - r[key + "_lo"]], [r[key + "_hi"] - x]],
                    fmt="o",
                    color=color,
                    capsize=3,
                    label=title if not i else None,
                )
                ax.scatter(
                    r[key + "_ref"],
                    i + shift,
                    color="#738699",
                    marker="x",
                    label="同层对照均值" if not i and key == "recover" else None,
                )
        ax.axvline(0, lw=0.7, color="grey")
        ax.set_title(label)
        ax.set_yticks(
            range(6), ["L10H10", "L11H6", "共有两头", "原并集", "LTC 三头", "双指标"]
        )
        ax.set_xlabel("恢复量或反向损失量（分差 × 1,000）")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle(
        "固定鸟体的双向激活替换  /  每方向 40 对，误差线为 95% 配对区间", fontsize=14
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(ROOT / "paper/03_图表/fig_patch_val.png", dpi=180)


def region_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, d, label in zip(axes, DIRECTIONS, LABELS):
        selected = {r["arm"]: r for r in rows if r["direction"] == d}
        for j, (region, title, color) in enumerate(
            [
                ("fg", "鸟体", "#8971a8"),
                ("bg", "背景", "#16877e"),
                ("cls", "CLS", "#cb7938"),
                ("full", "整头", "#374a65"),
            ]
        ):
            entries = [selected[k + "_" + region] for k in ["AB", "H3", "ltc"]]
            loc = np.arange(3) + (j - 1.5) * 0.18
            ax.bar(
                loc,
                [r["recover"] for r in entries],
                width=0.165,
                label=title,
                color=color,
            )
            if region in ("fg", "bg"):
                ax.scatter(
                    loc,
                    [r["recover_ref"] for r in entries],
                    marker="_",
                    color="black",
                    s=110,
                    label="等面积随机均值" if region == "fg" else None,
                    zorder=5,
                )
        ax.axhline(0, lw=0.7, color="grey")
        ax.set_xticks(range(3), ["共有两头", "L11H3", "LTC 三头"])
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("真实类别分差恢复量 × 1,000")
    fig.suptitle("分来源替换  /  将原图的注意力贡献移入换景图", fontsize=15)
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    fig.savefig(ROOT / "paper/03_图表/fig_patch_region_val.png", dpi=180)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    rows = summarize("pairs")
    save("summary", rows)
    plot(rows)
    region = summarize("region_pairs")
    save("region_summary", region)
    region_plot(region)
    contrasts()
