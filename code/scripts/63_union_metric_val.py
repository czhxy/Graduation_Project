"""固定验证集，比较两种指标的交替三头和双向前三名完整并集。"""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import maki
from src.results import upsert_csv


def main():
    arms = {}
    for metric, prefix, rank in [("ltc", "", "rank_ltc"), ("dir", "bg_", "rank")]:
        sides = []
        for side in ("water", "land"):
            path = maki.CSV / f"head_scores_{prefix}{side}_laion.csv"
            with path.open(encoding="utf-8-sig") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: int(r[rank]))
            assert len(rows) == 144 and all(r["split"] == "train" for r in rows)
            sides.append([(int(r["layer"]), int(r["head"])) for r in rows[:3]])
        arms[metric + "_three"] = maki.build_union(*sides, 3, "alternate", {}, {})
        arms[metric + "_full"] = list(dict.fromkeys(sides[0] + sides[1]))
    # 陆地方向第三名同分，另测另一种取法。
    assert arms["ltc_full"][-1] == (11, 2)
    arms["ltc_tie"] = arms["ltc_full"][:-1] + [(11, 10)]
    args = SimpleNamespace(split="val", pretrained="laion2b_s34b_b88k",
                           pkl_dir=str(maki.LTC_DIR / "output_dir_laion"))
    run = "20261214_union_metric_val_accept2"
    print(arms, flush=True)
    rows = maki.evaluate_arms(args, run, arms, print)
    assert len(rows) == 11 and all(r["split"] == "val" for r in rows)
    upsert_csv(maki.CSV / "union_metric_val_laion.csv", rows)


if __name__ == "__main__":
    main()
