"""比较配对换景前后的头贡献，输出区域统计和空间图。"""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code/results/csv"
HEADS = [(11, 6), (10, 10), (0, 10), (11, 3)]
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})


def save(name, rows):
    with (CSV / f"spatial_{name}_val_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def crop(path):
    img = Image.open(path).convert("RGB")
    size = tuple(int(v * 224 / min(img.size)) for v in img.size)
    x, y = [round((v - 224) / 2) for v in size]
    return img.resize(size, Image.Resampling.BICUBIC).crop((x, y, x + 224, y + 224))


def plot(examples):
    fig, axes = plt.subplots(4, 6, figsize=(14, 10))
    limit = np.quantile(np.abs([e[3] for e in examples]), 0.99)
    norm = TwoSlopeNorm(0, -limit, limit)
    for j, (r, mask, label, patches) in enumerate(examples):
        ax = axes[j]
        ax[0].imshow(crop(ROOT / "data/raw/waterbirds" / r["source_img_filename"]))
        ax[1].imshow(crop(ROOT / r["out_path"]))
        ax[0].set_ylabel(label + "\n#" + r["source_img_id"], fontsize=11)
        for a, p in zip(ax[2:], patches):
            im = a.imshow(
                p.reshape(14, 14),
                norm=norm,
                cmap="RdBu_r",
                extent=(0, 224, 224, 0),
                interpolation="nearest",
            )
            a.contour(
                mask,
                levels=[0.5],
                colors="#102c27",
                linewidths=0.85,
                origin="upper",
                extent=(0, 224, 0, 224),
            )
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
            for spine in a.spines.values():
                spine.set_visible(False)
    for a, t in zip(axes[0], ["原图", "换景图", *[f"L{i}H{h}" for i, h in HEADS]]):
        a.set_title(t, fontsize=14)
    fig.subplots_adjust(
        top=0.88, bottom=0.14, left=0.09, right=0.98, wspace=0.05, hspace=0.08
    )
    fig.suptitle("固定鸟体后，哪些图块推动分类偏向新背景？", fontsize=19, y=0.98)
    fig.text(
        0.535,
        0.925,
        "黑线为鸟体轮廓    /    红色推动预测偏向新背景对应鸟类，蓝色抵消该变化",
        ha="center",
        fontsize=12,
    )
    fig.colorbar(
        im,
        cax=fig.add_axes([0.29, 0.082, 0.49, 0.016]),
        orientation="horizontal",
        extend="both",
    )
    fig.text(
        0.535,
        0.018,
        "图块分差变化 × 1,000  ·  全图共用色标，按绝对值第 99 百分位截色  ·  不含 CLS 项",
        ha="center",
    )
    fig.savefig(ROOT / "paper/03_图表/fig_spatial_swap_val.png", dpi=180)
    plt.close(fig)


def main():
    z = np.load(ROOT / "data/cache/spatial_val_laion.npz")
    with (CSV / "swap_qc.csv").open(encoding="utf-8-sig") as f:
        qc = {
            r["source_img_id"]: r
            for r in csv.DictReader(f)
            if r["split"] == "val" and r["pass"] == "1"
        }
    rows = [qc[i] for i in z["ids"]]
    masks = z["masks"]
    weights = masks.reshape(80, 14, 16, 14, 16).mean((2, 4)).reshape(80, -1)
    rng = np.random.default_rng(20261215)
    samples, summary, examples = [], [], []
    ranks = []
    for direction, sign, title in [
        ("to_water", 1, "换水面"),
        ("to_land", -1, "换陆地"),
    ]:
        idx = np.array([i for i, r in enumerate(rows) if r["direction"] == direction])
        assert len(idx) == 40
        boot = rng.integers(40, size=(10000, 40))
        w = weights[idx]
        d = np.diff(z["maps"][idx].astype(float), axis=1)[:, 0] * 1000 * sign
        total = d.sum(2)
        means = total.mean(0)
        for layer, h in np.ndindex(means.shape):
            ranks.append(
                dict(
                    direction=direction,
                    head=f"L{layer}H{h}",
                    rank=1 + int((means > means[layer, h]).sum()),
                    shift=means[layer, h],
                )
            )
        margins = z["margins"][idx] * sign * 1000
        shift = margins[:, 1] - margins[:, 0]
        for layer, h in HEADS:
            t = total[:, layer, h]
            cls = d[:, layer, 0, h]
            patch = d[:, layer, 1:, h]
            fg = (patch * w).sum(1)
            bg = (patch * (1 - w)).sum(1)
            np.testing.assert_allclose(t, fg + bg + cls)

            def density(weight):
                assert (weight.sum(1) > 0).all()
                return (abs(patch) * weight).sum(1) / weight.sum(1)

            bd, fd = density(1 - w), density(w)
            diff = bd - fd
            pure = density(w == 0) - density(w == 1)
            name = f"L{layer}H{h}"
            stats = dict(
                direction=direction,
                head=name,
                rank=1 + int((means > t.mean() + 1e-12).sum()),
                positive=int((t > 0).sum()),
                bg_larger=int((diff > 0).sum()),
                model=shift.mean(),
                bg=bg.mean(),
                fg=fg.mean(),
                cls=cls.mean(),
                bg_density=bd.mean(),
                fg_density=fd.mean(),
            )
            for k, a in [("shift", t), ("density_gap", diff), ("pure_gap", pure)]:
                lo, hi = np.quantile(a[boot].mean(1), [0.025, 0.975])
                stats.update({k: a.mean(), k + "_lo": lo, k + "_hi": hi})
            summary.append(stats)
            for j, i in enumerate(idx):
                samples.append(
                    dict(
                        direction=direction,
                        source=z["ids"][i],
                        donor=rows[i]["donor_img_id"],
                        head=name,
                        model=shift[j],
                        shift=t[j],
                        fg=fg[j],
                        bg=bg[j],
                        cls=cls[j],
                        fg_area=w[j].mean(),
                        bg_density=bd[j],
                        fg_density=fd[j],
                        pure_gap=pure[j],
                    )
                )
        for hit, label in [(True, "翻转"), (False, "保持正确")]:
            candidates = np.flatnonzero(
                (margins[:, 0] < 0) & ((margins[:, 1] > 0) == hit)
            )
            j = min(
                candidates, key=lambda j: abs(shift[j] - np.median(shift[candidates]))
            )
            i = idx[j]
            print(title, label, z["ids"][i], margins[j])
            examples.append(
                (
                    rows[i],
                    masks[i],
                    title + " · " + label,
                    [d[j, layer, 1:, h] for layer, h in HEADS],
                )
            )
    save("ranks", ranks)
    save("pairs", samples)
    save("summary", summary)
    plot(examples)


if __name__ == "__main__":
    main()
