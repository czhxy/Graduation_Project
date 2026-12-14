# -*- coding: utf-8 -*-
"""
47_eval_ma_ki_sets.py —— 方案B：全组统一 MA+KI 的六组评测（LAION，PRS 口径）

背景：
  - 之前的六组（23_eval_shortcut_sets.py）只有 MA，没有 KI；
  - 方案B 要求 union/water/land/LTC/random 全部统一加 KI；
  - 本脚本使用官方 CLIP_LTC 的 PRS 分解：
      MA = ablate(选中头 -> 数据集均值)
      KI = rs_ortho(目标头 -> 类别判别文本方向, accept_no=2)
  - 目标头固定为论文 Z_Y = [(11,5),(10,2)]，所有臂共用；
  - 默认只跑 val。主表 test 已完成，复核时读取归档。

用法：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/47_eval_ma_ki_sets.py --split val
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/47_eval_ma_ki_sets.py --split test --allow-test
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.results import upsert_csv

from src.eval import maki
from src.eval.maki import CSV, LOG
from src.intervene.select_heads import ALL_HEADS
from src.ltc_heads import LTC_LAION


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--k", type=int, choices=range(1, len(LTC_LAION) + 1), default=3)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k", choices=["laion2b_s34b_b88k"])
    ap.add_argument("--pkl-dir", default=str(maki.LTC_DIR / "output_dir_laion"))
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("方案B test 已归档，额外评测需显式指定 --allow-test")

    LOG.mkdir(parents=True, exist_ok=True)
    run_id = f"20261201_maki_sets_{args.split}_k{args.k}_accept{maki.ACCEPT_NO}"
    logf = open(LOG / f"{run_id}.txt", "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== 方案B MA+KI 六组（{args.split}）===")
    log(f"run_id={run_id} | k={args.k} | KI target={maki.KI_TARGET} | accept_no={maki.ACCEPT_NO}")

    arms = maki.direction_arms(args.k)
    excluded = set(arms["water"] + arms["land"])
    arms["ltc"] = LTC_LAION[:args.k]
    pool = [h for h in ALL_HEADS if h not in excluded]
    for seed in args.random_seeds:
        arms[f"random_seed{seed}"] = random.Random(seed).sample(pool, args.k)

    rows = maki.evaluate_arms(args, run_id, arms, log)
    out = CSV / f"shortcut_sets_{args.split}_laion_maki.csv"
    total = upsert_csv(out, rows, encoding="utf-8-sig")
    log(f"csv -> {out} ({len(rows)} rows, total {total})")
    logf.close()


if __name__ == "__main__":
    main()
