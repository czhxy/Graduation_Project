# -*- coding: utf-8 -*-
"""55_cont_arm_eval.py —— 选头指标对照：负组对比分（cont）vs 背景方向分（dir）

在 PyCharm 里：右键本文件 → Run '55_cont_arm_eval'。
解释器：F:\\anaconda\\envs\\ltc\\python.exe（依赖 einops；当前 clipbg 未装 einops，
        所以沿用 47/51 的 ltc 环境。若以后给 clipbg 装了 einops，可切回 clipbg）。

【做什么】
    在 LAION 权重、PRS 口径、val split 上，比较两套选头指标：
        dir  : 背景方向分 score_dir（现有 water/land/union 主集合）
        cont : 负组对比分 score_cont（新增对照臂）
    所有臂统一：同 k=3、同 mean ablation、同 MA+KI（Z_Y=[(11,5),(10,2)]、
    accept_no=2）；只换“选头指标/选头集合”。

    臂：
        baseline
        dir-water / dir-land / dir-union      （方向分，现有）
        cont-water / cont-land / cont-union   （负组对比分，新增）
        ltc                                   （官方固定 3 头）
        random_seed0/1/2                      （同 k 随机对照）

【纪律】
    - 默认只跑 val，test 仅限已登记的确认性评测。
    - 选头全部来自 train 的 CSV，不在 val 上重选。
    - 输出单独 CSV/日志，不覆盖 47/51 的已有结果。

【输出】
    code/results/csv/cont_arm_val_laion.csv
    code/results/logs/20261207_cont_arm_val_k3_accept2.txt

【读法】
    - 若 cont 臂接近 dir 臂：选头指标不是关键；
    - 若 cont 臂明显差：方向分选头更好；
    - 若 cont 臂接近 LTC：LTC 优势主要来自负组对比选头 + KI。
"""

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from src.eval import maki
from src.eval.maki import CSV, LOG
from src.intervene.select_heads import ALL_HEADS
from src.ltc_heads import LTC_LAION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="显式允许 test；本次是预注册的第 4 次 LAION test 评测")
    ap.add_argument("--k", type=int, choices=range(1, len(LTC_LAION) + 1), default=3)
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k", choices=["laion2b_s34b_b88k"])
    ap.add_argument("--pkl-dir", default=str(maki.LTC_DIR / "output_dir_laion"))
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 评测需显式 --allow-test；配置已冻结，只评一次")

    LOG.mkdir(parents=True, exist_ok=True)
    run_id = f"20261207_cont_arm_{args.split}_k{args.k}_accept{maki.ACCEPT_NO}"
    logf = open(LOG / f"{run_id}.txt", "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== 选头指标对照（{args.split}，LAION，k={args.k}）===")
    log(f"run_id={run_id} | KI target={maki.KI_TARGET} | accept_no={maki.ACCEPT_NO}")
    if args.split == "test":
        log("!! 预注册确认性评测：本次是 LAION test 第 4 次评测；配置已冻结，"
            "不重选头、不改 k、不换 KI；结果无论好坏如实报告。")
    log("口径：dir=背景方向分 score_dir；cont=负组对比分 score_cont；"
        "两套都来自 train，评测 split 只评测不重选。")

    arms = {}
    for prefix in ("dir", "cont"):
        selected = maki.direction_arms(args.k, contrast=prefix == "cont")
        arms.update({f"{prefix}-{name}": heads for name, heads in selected.items()})
    arms["ltc"] = LTC_LAION[:args.k]
    # 指标对照的随机池排除两种指标选出的头和 LTC 头。
    excluded = {head for heads in arms.values() for head in heads}
    pool = [h for h in ALL_HEADS if h not in excluded]
    for seed in args.random_seeds:
        arms[f"random_seed{seed}"] = random.Random(seed).sample(pool, args.k)
    rows = maki.evaluate_arms(args, run_id, arms, log)

    # ---- 写 CSV ----
    out_csv = CSV / f"cont_arm_{args.split}_laion.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"\nCSV -> {out_csv}")
    logf.close()


if __name__ == "__main__":
    main()
