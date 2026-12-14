# -*- coding: utf-8 -*-
"""LTC-MA 方法在 OpenAI 权重上的动态选头 + PRS 表征贡献编辑评估。

在 ltc 环境运行（第三方代码依赖 torch 2.4 / transformers 4.44）：
    F:\\anaconda\\envs\\ltc\\python.exe code/scripts/18_ltc_repro_eval.py --classifier-npy _classifier_task_prompt.npy

前置：已经用官方 compute_prs.py 生成（**OpenAI 权重**）
    third_party/CLIP_LTC/output_dir/binary_waterbirds/ViT-B-16.pkl      (train)
    .../ViT-B-16_val.pkl                                                (val)
    .../ViT-B-16_test.pkl                                               (test)
并传入历史项目 prompt（`"a photo of a {class}."`）的文本分类器 `--classifier-npy _classifier_task_prompt.npy`（与 B0 同口径）。
注意：train/test pkl 自带分类器是官方默认的无冠词 prompt，不传 npy 会得到错误基线。

本脚本直接调用 LTC 官方函数（load_bg_ds / get_correct_wrong / get_counts / get_impt_heads /
ablate），在 train 上按 LTC 流程**动态选头**，然后对 val/test 评估：
    Baseline      不干预
    LTC-mean      选中头做 PRS **表征贡献编辑**（pkl 线性重算；不是前向中间激活 MA）
    Random-k      随机抽同数量头做同样的贡献编辑（3 个种子）

口径边界：
    - 头集合是 OpenAI 权重、本数据 train 上重新选的，**不是 LTC 论文固定头**；
    - 本脚本不是论文数值复现，只用于 OpenAI 骨干上的方法预实验；
    - 真正的 mean ablation 见 21/23 号脚本（前向替换头激活为数据集均值）。
输出 code/results/csv/ltc_repro.csv。
"""
import argparse
import csv
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LTC = ROOT / "third_party" / "CLIP_LTC"
sys.path.insert(0, str(LTC))
os.chdir(LTC)                                   # 官方函数使用相对路径 ./output_dir

from main_bg import load_bg_ds, get_biased_pos, wb_biased_grps  # noqa: E402
from utils.eval_utils import get_correct_wrong, get_counts, get_impt_heads  # noqa: E402
from utils.misc import ablate  # noqa: E402

DATASET = "binary_waterbirds"
MODEL = "ViT-B-16"
INPUT_DIR = str(LTC / "output_dir")
OUT_CSV = ROOT / "code" / "results" / "csv" / "ltc_repro.csv"


def evaluate(attns, mlps, classifier, labels, grp_labels, heads=None):
    """返回 (acc, wga, 各组准确率)。heads=None 表示不干预。"""
    a = attns if heads is None else ablate(attns, heads, type="mean")
    logits = ((a.sum(dim=(1, 2)) + mlps.sum(dim=1)) @ classifier).float()
    pred = logits.argmax(dim=-1)
    correct = (pred == labels)
    acc = float(correct.float().mean())
    group_acc = {}
    for g in torch.unique(grp_labels):
        m = grp_labels == g
        group_acc[int(g)] = float(correct[m].float().mean())
    wga = min(group_acc.values())
    return acc, wga, group_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-pkl", default="ViT-B-16.pkl")
    ap.add_argument("--val-pkl", default="ViT-B-16_val.pkl")
    ap.add_argument("--test-pkl", default="ViT-B-16_test.pkl")
    ap.add_argument("--splits", nargs="+", default=["val"],
                    choices=["val", "test"], help="要评估的 split（缺 test pkl 时只跑 val）")
    ap.add_argument("--select-split", default="train", choices=["train", "val"],
                    help="选头用的 pkl；train pkl 缺失时可退回 val（仅诊断）")
    ap.add_argument("--classifier-npy", default="",
                    help="历史项目 prompt（a photo of a {class}.）的文本分类器（512×2）；传入则覆盖 pkl 内 classifier")
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    print(f"[1] 读取 {args.select_split} pkl 并复现 LTC 选头")
    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = load_bg_ds(
        DATASET, MODEL, INPUT_DIR, val=(args.select_split == "val"))
    if args.classifier_npy:
        classifier = torch.from_numpy(np.load(args.classifier_npy).astype(np.float32))
    correct_pos, wrong_pos, baseline_pred, other_labels = get_correct_wrong(
        attns, mlps, classifier, labels)
    biased_correct, biased_wrong = get_biased_pos(
        wb_biased_grps, grp_labels, correct_pos, wrong_pos)
    gn_correct = get_counts(attns, mlps, baseline_pred, classifier, biased_correct, other_labels)
    gn_wrong = get_counts(attns, mlps, baseline_pred, classifier, biased_wrong, other_labels)
    bias_heads = get_impt_heads(gn_correct, gn_wrong)
    print(f"    选中 {len(bias_heads)} 个头：{bias_heads}")

    # 随机对照候选：与官方 main_bg 一致，从最后 4 层选
    all_heads = [(l, h) for l in range(attns.shape[1] - 4, attns.shape[1])
                 for h in range(attns.shape[2])]

    rows = []
    pkl_map = {"val": args.val_pkl, "test": args.test_pkl}
    for split in args.splits:
        pkl = pkl_map[split]
        print(f"[2] 评估 {split}：{pkl}")
        a, m, clf, y, g, _, _ = load_bg_ds(DATASET, MODEL, INPUT_DIR,
                                           test=(split == "test"), val=(split == "val"))
        if args.classifier_npy:
            clf = torch.from_numpy(np.load(args.classifier_npy).astype(np.float32))
        acc, wga, groups = evaluate(a, m, clf, y, g)
        print(f"    Baseline acc={acc:.4f} WGA={wga:.4f} groups={groups}")
        rows.append({"split": split, "method": "baseline", "seed": "",
                     "n": len(y), "k": 0, "acc": f"{acc:.6f}", "wga": f"{wga:.6f}",
                     "groups": str({k: round(v, 4) for k, v in groups.items()})})

        acc, wga, groups = evaluate(a, m, clf, y, g, heads=bias_heads)
        print(f"    LTC-mean acc={acc:.4f} WGA={wga:.4f} groups={groups}")
        rows.append({"split": split, "method": "ltc_mean", "seed": "",
                     "n": len(y), "k": len(bias_heads), "acc": f"{acc:.6f}", "wga": f"{wga:.6f}",
                     "groups": str({k: round(v, 4) for k, v in groups.items()})})

        for seed in args.random_seeds:
            rng = random.Random(seed)
            heads = rng.sample([h for h in all_heads if h not in bias_heads], len(bias_heads))
            acc, wga, groups = evaluate(a, m, clf, y, g, heads=heads)
            print(f"    Random-k seed={seed} acc={acc:.4f} WGA={wga:.4f}")
            rows.append({"split": split, "method": "random_k", "seed": seed,
                         "n": len(y), "k": len(heads), "acc": f"{acc:.6f}", "wga": f"{wga:.6f}",
                         "groups": str({k: round(v, 4) for k, v in groups.items()})})

    # 单独复算 val 时保留已登记的 test 记录，反之亦然。
    if OUT_CSV.exists():
        with OUT_CSV.open(encoding="utf-8-sig", newline="") as f:
            rows.extend(r for r in csv.DictReader(f) if r["split"] not in args.splits)
        rows.sort(key=lambda r: r["split"] == "test")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[3] 写入 {OUT_CSV}")


if __name__ == "__main__":
    main()
