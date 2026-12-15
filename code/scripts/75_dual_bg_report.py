"""按背景类别分层重抽，配对比较同一图片上的背景识别结果。"""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code/results/csv"
LABELS = {
    "baseline": "原模型",
    "common": "共有两头",
    "union": "原并集",
    "ltc": "LTC",
    "dual": "双指标",
}


def read(name):
    with (CSV / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    summary = read("dual_bg_summary_laion.csv")
    predictions = read("dual_bg_predictions_laion.csv")
    ref = {
        (r["set_name"][:2], r["method"]): r
        for r in read("bg_probe_intervene_laion.csv")
        if r["split"] == "val" and r["run_id"].startswith("20261208")
    }
    ref.update(
        {
            ("B3", r["method"]): r
            for r in read("b3_independent_scenes_laion.csv")
            if r["run_id"].startswith("20261208")
        }
    )
    rng = np.random.default_rng(20261215)
    paired = []
    for probe in ["B1", "B2", "B3"]:
        data = [r for r in predictions if r["probe"] == probe]
        assert len(set(r["img_id"] for r in data)) == len(data)
        water = np.array([r["place"] == "1" for r in data])
        ok = {k: np.array([r[k] == r["place"] for r in data]) for k in LABELS}
        masks = {"water": water, "land": ~water, "all": np.ones(len(data), dtype=bool)}
        for k in LABELS:
            row = next(r for r in summary if r["method"] == k and r["probe"] == probe)
            for mask, field in zip(
                masks.values(), ["acc_water_bg", "acc_land_bg", "bg_acc"]
            ):
                assert abs(ok[k][mask].mean() - float(row[field])) < 1e-7
            if k in ("baseline", "union", "ltc"):
                old = ref[probe, k]
                print(
                    probe,
                    k,
                    "归档正确数差",
                    int(row["correct"]) - round(float(old["bg_acc"]) * len(data)),
                )
        for k in ["baseline", "common", "union", "ltc"]:
            delta = ok["dual"].astype(int) - ok[k]
            boot = {}
            for part, mask in masks.items():
                x = delta[mask]
                # 三种配对变化（-1、0、1）的多项分布等价于在组内重抽图片。
                if part != "all":
                    counts = rng.multinomial(
                        len(x), np.bincount(x + 1, minlength=3) / len(x), size=10000
                    )
                    boot[part] = counts[:, 2] - counts[:, 0]
                else:
                    boot[part] = boot["water"] + boot["land"]
                lo, hi = np.quantile(boot[part] * 100 / len(x), [0.025, 0.975])
                paired.append(
                    dict(
                        probe=probe,
                        reference=k,
                        part=part,
                        n=len(x),
                        fixed=int((x == 1).sum()),
                        broken=int((x == -1).sum()),
                        net=x.sum(),
                        delta_pp=x.mean() * 100,
                        lo_pp=lo,
                        hi_pp=hi,
                    )
                )
    with (CSV / "dual_bg_paired_laion.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=paired[0])
        w.writeheader()
        w.writerows(paired)
    manifest = ROOT / "data/raw/independent_scenes/intel/manifest.csv"
    with manifest.open(encoding="utf-8-sig") as f:
        scenes = {r["path"]: r["source_class"] for r in csv.DictReader(f)}
    by_scene = []
    for scene in sorted(set(scenes.values())):
        items = [
            r
            for r in predictions
            if r["probe"] == "B3" and scenes[r["filename"]] == scene
        ]
        by_scene.append(
            dict(
                scene=scene,
                n=len(items),
                **{k: sum(r[k] == r["place"] for r in items) for k in LABELS},
            )
        )
    assert sum(r["n"] for r in by_scene) == 1020
    with (CSV / "dual_bg_scene_counts_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=by_scene[0])
        w.writeheader()
        w.writerows(by_scene)
    # 去除冰川后海陆数量失衡，等权平均两个类别的准确率。
    subset = [
        r
        for r in predictions
        if r["probe"] == "B3" and scenes[r["filename"]] != "glacier"
    ]
    sensitivity = []
    for k in LABELS:
        water_acc, land_acc = [
            np.mean([r[k] == r["place"] for r in subset if r["place"] == label])
            for label in ("1", "0")
        ]
        sensitivity.append(
            dict(
                method=k,
                n=len(subset),
                water=water_acc,
                land=land_acc,
                balanced=(water_acc + land_acc) / 2,
            )
        )
    with (CSV / "dual_bg_no_glacier_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=sensitivity[0])
        w.writeheader()
        w.writerows(sensitivity)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    for ax, title in zip(axes, ["B1  原图", "B2  去前景", "B3  独立场景"]):
        for y, k in enumerate(reversed(LABELS)):
            row = next(
                r for r in summary if r["method"] == k and r["probe"] == title[:2]
            )
            for field, dy, color, label in [
                ("acc_water_bg", 0.13, "#1675ab", "水面"),
                ("acc_land_bg", -0.13, "#a06629", "陆地"),
            ]:
                v = float(row[field]) * 100
                ax.barh(
                    y + dy, v, height=0.20, color=color, label=label if y == 0 else None
                )
                ax.text(v + 1, y + dy, f"{v:.1f}", va="center", fontsize=9)
        ax.set_yticks(range(5), list(reversed(LABELS.values())))
        ax.set_xlim(0, 114)
        ax.set_title(title)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("准确率（%）")
    fig.suptitle("同一组注意力头对水面和陆地识别的影响", fontsize=16)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(ROOT / "paper/03_图表/fig_dual_bg.png", dpi=180)


if __name__ == "__main__":
    main()
