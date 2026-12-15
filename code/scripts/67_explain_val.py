"""验证集逐图分解。正分差表示更倾向水鸟，零分差按官方 argmax 判陆鸟。"""

import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import maki

DATA = maki.ROOT / "data/raw/waterbirds"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (maki.CSV / f"explain_{name}_val_laion.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    att, mlp, clf, y, g, _, places = maki.load_split(
        maki.LTC_DIR / "output_dir_laion", "val"
    )
    from dataset.cub_classes import place_classes

    meta = [r for r in read(DATA / "metadata.csv") if r["split"] == "1"]
    assert len(meta) == len(y) == 1199
    rows = []
    for i, r in enumerate(meta):
        assert int(r["y"]) == y[i] and 2 * int(r["y"]) + int(r["place"]) == g[i]
        assert place_classes[int(places[i])] == r["place_filename"].split("/")[2]
        assert (DATA / r["img_filename"]).is_file()
        rows.append(
            dict(
                img_id=r["img_id"],
                img_filename=r["img_filename"],
                group=maki.GROUP_NAMES[g[i]],
                y=int(y[i]),
            )
        )
    ref = {
        (r["mode"], r["arm"]): r for r in read(maki.CSV / "vocab_partial_val_laion.csv")
    }
    base = maki.act_baseline(att, mlp)
    cache = maki.build_ki_cache(att, "laion2b_s34b_b88k")
    common = maki.act_ma(base, att, [(11, 6), (10, 10)])
    full = maki.act_ma(common, att, [(11, 3)])

    def margin(x):
        logits = (x @ clf).float()
        assert logits.shape == (len(y), 2) and torch.isfinite(logits).all()
        return logits[:, 1] - logits[:, 0]

    scores = {"baseline": margin(base)}
    for a in [0, 25, 50, 75, 100, "union"]:
        if a == "union":
            act = maki.act_ma(base, att, maki.direction_arms(3)["union"])
            arm = "base"
        else:
            act = torch.lerp(common, full, a / 100)
            arm = f"L11H3_{a / 100:g}"
        for mode, x in zip(maki.MODES, [act, maki.apply_ki(act, att, cache)]):
            m = margin(x)
            scores[f"{mode}_{a}"] = m
            correct = ((m > 0) == y).float()
            acc = [correct[g == j].mean().item() for j in range(4)]
            for key, v in zip(
                [*maki.GROUP_NAMES, "overall", "wga"],
                [*acc, correct.mean().item(), min(acc)],
            ):
                assert abs(v - float(ref[mode, arm][key])) < 1e-6, (mode, arm, key)
    # 分别投影替换前后的贡献，核对分差能否相加还原。
    effects = {}
    for layer, h in [(11, 6), (10, 10), (11, 3), (0, 10), *maki.KI_TARGET]:
        old = att[:, layer, h]
        new = cache.get((layer, h), old.mean(0, keepdim=True))
        effects[f"d_L{layer}H{h}"] = margin(new - old)
    start = scores["baseline"] + effects["d_L11H6"] + effects["d_L10H10"]
    ki = effects["d_L11H5"] + effects["d_L10H2"]
    for key, m in list(scores.items())[1:]:
        mode, a = key.split("_")
        est = start + (
            effects["d_L0H10"] if a == "union" else effects["d_L11H3"] * (int(a) / 100)
        )
        if mode == "MA+KI":
            est = est + ki
        print(key, (est - m).abs().max().item())
        torch.testing.assert_close(est, m, atol=1e-5, rtol=1e-5)
    for k, t in {**scores, **effects}.items():
        for row, v in zip(rows, t.tolist()):
            row[k] = v
    pairs = []
    for mode in maki.MODES:
        pairs.extend(
            [
                ("baseline", mode + "_union"),
                (mode + "_0", mode + "_union"),
                (mode + "_union", mode + "_100"),
            ]
        )
        pairs.extend(
            (f"{mode}_{a}", f"{mode}_{b}")
            for a, b in [(0, 100), (0, 25), (25, 50), (50, 75), (75, 100)]
        )
    pairs.extend((f"MA_{a}", f"MA+KI_{a}") for a in [0, 25, 50, 75, 100, "union"])
    summary = []
    for left, right in pairs:
        for j, name in enumerate(maki.GROUP_NAMES):
            mask = g == j
            u = ((scores[left] > 0) == y)[mask]
            v = ((scores[right] > 0) == y)[mask]
            summary.append(
                dict(
                    before=left,
                    after=right,
                    group=name,
                    n=len(u),
                    fixed=int((~u & v).sum()),
                    broken=int((u & ~v).sum()),
                    both_right=int((u & v).sum()),
                    both_wrong=int((~u & ~v).sum()),
                    net=int(v.sum() - u.sum()),
                )
            )
    save("samples", rows)
    save("pairs", summary)


if __name__ == "__main__":
    main()
