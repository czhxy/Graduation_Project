"""仅使用验证集 PRS 缓存，复核词表与部分均值消融的分类表现。"""
import csv
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import maki


def main():
    torch.set_grad_enabled(False)
    att, mlp, clf, labels, groups, counts, _ = maki.load_split(maki.LTC_DIR / "output_dir_laion", "val")
    assert len(labels) == 1199
    base = maki.act_baseline(att, mlp)
    ki = maki.build_ki_cache(att, "laion2b_s34b_b88k")
    rows = []


    def record(name, arm, heads, alpha, act):
        assert not set(heads).intersection(maki.KI_TARGET)
        for mode, x in [("MA", act), ("MA+KI", maki.apply_ki(act, att, ki))]:
            wga, avg, scores = maki.evaluate(x, clf, labels, groups, counts, "maki")
            rows.append(dict(split="val", experiment=name, arm=arm, heads=json.dumps(heads),
                             alpha=alpha, mode=mode, overall=avg, wga=wga, **scores))
            print(arm, mode, round(wga, 6))


    common = [(11, 6), (10, 10)]
    c = maki.act_ma(base, att, common)
    full = maki.act_ma(c, att, [(11, 3)])
    for alpha in [0, .25, .5, .75, 1]:
        act = torch.lerp(c, full, alpha)
        record("partial", f"L11H3_{alpha}", common + [(11, 3)], alpha, act)
    with (maki.CSV / "vocab_train_laion.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            heads = list(map(tuple, json.loads(row["union"])))
            record("vocab", row["case"], heads, 1, maki.act_ma(base, att, heads))
    with (maki.CSV / "fixed_pair_val_laion.csv").open(encoding="utf-8-sig") as f:
        ref = {r["method"]: r for r in csv.DictReader(f)}
    for r in rows:
        tag = {"base": "union", "L11H3_0": "common", "L11H3_1": "ltc"}.get(r["arm"])
        if tag:
            for key in ["overall", "wga", *maki.GROUP_NAMES]:
                assert abs(r[key] - float(ref[r["mode"]+"-"+tag][key])) < 1e-6
    assert len(rows) == 46
    with (maki.CSV / "vocab_partial_val_laion.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)



if __name__ == "__main__":
    main()
