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
  - 先只跑 val；test 需第三次登记后加 --allow-test。

用法：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/47_eval_ma_ki_sets.py --split val
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/47_eval_ma_ki_sets.py --split test --allow-test
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LTC_DIR = ROOT / "third_party" / "CLIP_LTC"
sys.path.insert(0, str(LTC_DIR))

from utils.factory import create_model_and_transforms, get_tokenizer  # noqa: E402
from utils.roboshot import rs_ortho  # noqa: E402
from main_bg import load_bg_ds, get_group_perf  # noqa: E402

CSV = ROOT / "code" / "results" / "csv"
LOG = ROOT / "code" / "results" / "logs"
GROUP_NAMES = {
    0: "landbird_on_land", 1: "landbird_on_water",
    2: "waterbird_on_land", 3: "waterbird_on_water",
}
PROJECT_ORDER = [3, 2, 0, 1]
KI_TARGET = [(11, 5), (10, 2)]      # 论文 Z_Y
ACCEPT_NO = 2


def read_csv(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def top_heads(name, k):
    rows = read_csv(name)
    rows.sort(key=lambda r: float(r["score"]), reverse=True)
    return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]


def act_baseline(attns, mlps):
    return attns.sum(dim=(1, 2)) + mlps.sum(dim=1)


def act_ma(attns, mlps, heads):
    act = act_baseline(attns, mlps).clone()
    for l, h in heads:
        head = attns[:, l, h]
        act = act - head + head.mean(0, keepdim=True)
    return act


def act_ma_ki(attns, mlps, bias_heads, model, tokenizer, dataset):
    act = act_baseline(attns, mlps).clone()
    for l, h in bias_heads:
        head = attns[:, l, h]
        act = act - head + head.mean(0, keepdim=True)
    for l, h in KI_TARGET:
        head = attns[:, l, h]
        new_head = rs_ortho(head.numpy(), model, tokenizer, dataset,
                            mode="accept", accept_no=ACCEPT_NO)
        act = act - head + torch.as_tensor(new_head, dtype=act.dtype)
    return act


def evaluate(act, classifier, labels, grp_labels, grp_counts):
    gp = get_group_perf(act, None, classifier, labels, grp_labels, grp_counts,
                        type_="maki", print_grp=False, print_=False)
    groups = {GROUP_NAMES[g]: float(gp.get(g, 0.0)) for g in range(4)}
    return min(groups.values()), float(gp["avg"]), groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--pkl-dir", default=str(LTC_DIR / "output_dir_laion"))
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("方案B test 需第三次登记；确认后加 --allow-test")

    LOG.mkdir(parents=True, exist_ok=True)
    run_id = f"20261201_maki_sets_{args.split}_k{args.k}_accept{ACCEPT_NO}"
    logf = open(LOG / f"{run_id}.txt", "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== 方案B MA+KI 六组（{args.split}）===")
    log(f"run_id={run_id} | k={args.k} | KI target={KI_TARGET} | accept_no={ACCEPT_NO}")

    model, _, _ = create_model_and_transforms("ViT-B-16", pretrained=args.pretrained)
    model.to("cuda")
    model.eval()
    tokenizer = get_tokenizer("ViT-B-16")

    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = load_bg_ds(
        "binary_waterbirds", "ViT-B-16", args.pkl_dir,
        test=(args.split == "test"), val=(args.split == "val"))
    log(f"eval n={len(labels)}")

    w = top_heads("head_scores_bg_water_laion.csv", args.k)
    l = top_heads("head_scores_bg_land_laion.csv", args.k)
    union = []
    for i in range(args.k):
        for x in (w, l):
            if i < len(x) and x[i] not in union:
                union.append(x[i])
    union = union[:args.k]

    arms = {
        "baseline": [],
        "water": w,
        "land": l,
        "union": union,
        "ltc": [(10, 10), (11, 3), (11, 6)],
    }
    pool = [(a, b) for a in range(12) for b in range(12)
            if (a, b) not in set(w + l)]
    for s in args.random_seeds:
        arms[f"random_seed{s}"] = random.Random(s).sample(pool, args.k)

    rows = []
    m = evaluate(act_baseline(attns, mlps), classifier, labels, grp_labels, grp_counts)
    rows.append({"run_id": run_id, "split": args.split, "method": "baseline",
                 "k": 0, "bias_heads": "[]", "target_heads": "[]",
                 "accept_no": "", "overall": round(m[1], 6), "wga": round(m[0], 6),
                 **{g: round(m[2][g], 6) for g in GROUP_NAMES.values()}})
    log(f"baseline overall={m[1]:.4f} wga={m[0]:.4f}")

    for name, heads in arms.items():
        if not heads:
            continue
        for mode in ("MA", "MA+KI"):
            if mode == "MA":
                act = act_ma(attns, mlps, heads)
            else:
                act = act_ma_ki(attns, mlps, heads, model, tokenizer, "binary_waterbirds")
            wg, avg, groups = evaluate(act, classifier, labels, grp_labels, grp_counts)
            rows.append({
                "run_id": run_id, "split": args.split, "method": f"{mode}-{name}",
                "k": len(heads), "bias_heads": json.dumps(heads),
                "target_heads": json.dumps(KI_TARGET) if mode == "MA+KI" else "[]",
                "accept_no": ACCEPT_NO if mode == "MA+KI" else "",
                "overall": round(avg, 6), "wga": round(wg, 6),
                **{g: round(groups[g], 6) for g in GROUP_NAMES.values()},
            })
            log(f"{mode:5s} {name:14s} heads={heads} overall={avg:.4f} wga={wg:.4f}")

    out = CSV / f"shortcut_sets_{args.split}_laion_maki.csv"
    old = []
    if out.exists():
        with open(out, "r", encoding="utf-8-sig", newline="") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        fields = list(rows[0].keys())
        wtr = csv.DictWriter(f, fieldnames=fields)
        wtr.writeheader()
        for r in old:
            wtr.writerow({k: r.get(k, "") for k in fields})
        wtr.writerows(rows)
    log(f"csv -> {out} ({len(rows)} rows, total {len(old)+len(rows)})")
    logf.close()


if __name__ == "__main__":
    main()
