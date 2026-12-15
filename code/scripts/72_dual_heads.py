"""先锁定训练集排名，再独立加载验证集评估固定三头。"""

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.eval import maki  # noqa: E402

N = 2000
METHODS = ("decision", "spatial", "dual")


def read(name):
    with (maki.CSV / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (maki.CSV / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def select():
    data = np.load(ROOT / "data/cache/spatial_train_laion.npz")
    rows = read("dual_train_qc.csv")
    assert list(data["ids"]) == [r["source_img_id"] for r in rows]
    assert len({r[k] for r in rows for k in ("source_img_id", "donor_img_id")}) == 160
    assert all(r["split"] == "train" for r in rows)
    rng = np.random.default_rng(20261215)
    ranks = []
    sides = []
    maps = data["maps"]
    for direction, sign in [("to_water", 1), ("to_land", -1)]:
        idx = [i for i, r in enumerate(rows) if r["direction"] == direction]
        assert len(idx) == 40
        w = (
            data["masks"][idx]
            .reshape(40, 14, 16, 14, 16)
            .mean((2, 4))
            .reshape(40, 196, 1)
        )
        diff = (maps[idx, 1].astype(float) - maps[idx, 0]) * sign * 1000
        diff = diff.transpose(0, 2, 1, 3).reshape(40, 197, 144)

        def density(area):
            return (abs(diff[:, 1:]) * area).sum(1) / area.sum(1)

        # 首行为原样本，其余每行对应一次按图像对有放回抽样。
        weights = (
            np.vstack([np.ones(40), rng.multinomial(40, np.full(40, 1 / 40), size=N)])
            / 40
        )
        bg = weights @ density(1 - w)
        fg = weights @ density(w)
        decision = weights @ diff.sum(1)
        spatial = (bg - fg) / (bg + fg + 1e-12)
        dual = decision.clip(min=0) * spatial.clip(min=0)
        scores = dict(decision=decision, spatial=spatial, dual=dual)
        eligible = np.ones(144, dtype=bool)
        for layer, h in maki.KI_TARGET:
            eligible[layer * 12 + h] = False
        sides.append(
            {
                k: np.argsort(-np.where(eligible, v, -np.inf), axis=1, kind="stable")[
                    :, :3
                ]
                for k, v in scores.items()
            }
        )
        for i in range(144):
            ranks.append(
                dict(
                    direction=direction,
                    head=f"L{i // 12}H{i % 12}",
                    eligible=int(eligible[i]),
                    bg=bg[0, i],
                    fg=fg[0, i],
                    **{k: v[0, i] for k, v in scores.items()},
                )
            )
    selected = []
    for method in METHODS:
        lists = []
        for a, b in zip(sides[0][method], sides[1][method]):
            lists.append(
                maki.build_union(
                    [divmod(int(x), 12) for x in a],
                    [divmod(int(x), 12) for x in b],
                    3,
                    "alternate",
                    {},
                    {},
                )
            )
        heads = lists[0]
        assert len(heads) == 3
        selected.append(
            dict(
                method=method,
                heads=json.dumps(heads),
                exact_set=sum(set(x) == set(heads) for x in lists[1:]) / N,
                inclusion=json.dumps(
                    [sum(h in x for x in lists[1:]) / N for h in heads]
                ),
            )
        )
    save("dual_train_scores.csv", ranks)
    save("dual_train_selected.csv", selected)
    print(selected)


@torch.no_grad()
def evaluate():
    arms = {
        r["method"]: list(map(tuple, json.loads(r["heads"])))
        for r in read("dual_train_selected.csv")
    }
    assert tuple(arms) == METHODS
    arms.update(union=maki.direction_arms(3)["union"], ltc=[(11, 6), (10, 10), (11, 3)])
    att, mlp, clf, y, g, counts, _ = maki.load_split(
        maki.LTC_DIR / "output_dir_laion", "val"
    )
    assert len(y) == 1199
    base = maki.act_baseline(att, mlp)
    cache = maki.build_ki_cache(att, "laion2b_s34b_b88k")
    ref = {r["method"]: r for r in read("fixed_pair_val_laion.csv")}
    rows = []
    preds = {}
    for name, heads in arms.items():
        assert len(set(heads)) == 3 and not set(heads).intersection(cache)
        ma = maki.act_ma(base, att, heads)
        for mode, x in zip(maki.MODES, [ma, maki.apply_ki(ma, att, cache)]):
            wga, avg, acc = maki.evaluate(x, clf, y, g, counts, "maki")
            row = dict(
                split="val",
                method=name,
                mode=mode,
                heads=json.dumps(heads),
                overall=avg,
                wga=wga,
                **acc,
            )
            if name in ("union", "ltc"):
                for key in ("overall", "wga", *acc):
                    assert abs(row[key] - float(ref[f"{mode}-{name}"][key])) < 1e-6
            preds[mode, name] = ((x @ clf).float().argmax(1).cpu() == y).numpy()
            rows.append(row)
    save("dual_val_laion.csv", rows)
    compare(preds, g.numpy())


def compare(preds, groups):
    # 每个组内重抽同一批索引，逐次重算两种方法的最差组。
    rng = np.random.default_rng(20261215)
    paired = []
    intervals = []
    for mode in maki.MODES:
        assert np.array_equal(preds[mode, "ltc"], preds[mode, "decision"])
        for other in ["union", "ltc", "spatial"]:
            a, b = preds[mode, other], preds[mode, "dual"]
            scores = []
            for j, group in enumerate(maki.GROUP_NAMES):
                u, v = a[groups == j], b[groups == j]
                fixed = int((~u & v).sum())
                broken = int((u & ~v).sum())
                paired.append(
                    dict(
                        mode=mode,
                        reference=other,
                        group=group,
                        n=len(u),
                        fixed=fixed,
                        broken=broken,
                        net=fixed - broken,
                    )
                )
                ids = rng.integers(len(u), size=(10000, len(u)), dtype=np.int32)
                scores.append(np.stack([u[ids].mean(1), v[ids].mean(1)]))
            delta = np.diff(np.min(scores, axis=0), axis=0)[0] * 100
            lo, hi = np.quantile(delta, [0.025, 0.975])
            intervals.append(dict(mode=mode, reference=other, low_pp=lo, high_pp=hi))
    save("dual_val_paired.csv", paired)
    save("dual_val_intervals.csv", intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "evaluate"])
    if parser.parse_args().stage == "select":
        select()
    else:
        evaluate()
