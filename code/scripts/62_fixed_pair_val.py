"""只读 LAION 验证集。固定两个共有头，枚举所有可用第三头作为对照。"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import maki
from src.results import upsert_csv


def main():
    args = SimpleNamespace(split="val", pretrained="laion2b_s34b_b88k",
                           pkl_dir=str(maki.LTC_DIR / "output_dir_laion"))
    common = [(11, 6), (10, 10)]
    candidates = {"ltc": (11, 3), "union": (0, 10), "water": (4, 2), "land_extra": (0, 2)}
    arms = {"common": common}
    arms.update({key: common + [head] for key, head in candidates.items()})
    arms["union4"] = arms["union"] + [(4, 2)]
    arms["full5"] = arms["union4"] + [(0, 2)]
    excluded = set(common + list(candidates.values()) + maki.KI_TARGET)
    for layer in range(12):
        for h in range(12):
            if (layer, h) not in excluded:
                arms[f"control_L{layer}H{h}"] = common + [(layer, h)]
    run = "20261214_fixed_pair_val_accept2"
    maki.LOG.mkdir(exist_ok=True, parents=True)
    with (maki.LOG / f"{run}.txt").open("w", encoding="utf8") as f:
        rows = maki.evaluate_arms(args, run, arms, lambda msg: print(msg, file=f, flush=True))
    assert len(rows) == 287 and all(r["split"] == "val" for r in rows)
    upsert_csv(maki.CSV / "fixed_pair_val_laion.csv", rows)
    print(run, len(rows))


if __name__ == "__main__":
    main()
