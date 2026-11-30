# -*- coding: utf-8 -*-
"""
42_w04_laion_baseline_from_pkl.py —— 用 LAION PRS pkl 复算 W04 第 4 节的基线/四组/误差分析

为什么这样做：
  pkl 里已经存了每张图、每层、每个头对最终 CLS 的贡献；把它们求和再乘分类器，
  与“重新跑一遍 CLIP 前向”在数学上等价（且更快、不占显存）。

输出：
  code/results/csv/w04_laion_baseline_{val,test}.csv      总体/四组/WGA
  code/results/csv/w04_laion_predictions_{val,test}.csv   逐样本预测（可做误差分析）
  code/results/csv/w04_laion_error_by_group.csv           四组错误率/错误方向/平均 margin
  code/results/logs/w04_laion_baseline_from_pkl.txt

用法：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/42_w04_laion_baseline_from_pkl.py
"""

import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
PKL_DIR = ROOT / "third_party" / "CLIP_LTC" / "output_dir_laion" / "binary_waterbirds"
CSV_DIR = ROOT / "code" / "results" / "csv"
LOG_DIR = ROOT / "code" / "results" / "logs"

# 官方 group id：0=landbird_land, 1=landbird_water, 2=waterbird_land, 3=waterbird_water
GROUP_NAMES = {
    0: "landbird_on_land",
    1: "landbird_on_water",
    2: "waterbird_on_land",
    3: "waterbird_on_water",
}
PROJECT_ORDER = [3, 2, 0, 1]   # W04 报告顺序


def load_pkl(split):
    suffix = {"train": "", "val": "_val", "test": "_test"}[split]
    path = PKL_DIR / f"ViT-B-16{suffix}.pkl"
    with open(path, "rb") as f:
        d = pickle.load(f)
    attns = torch.from_numpy(d["attn"])
    mlps = torch.from_numpy(d["mlp"])
    labels = torch.from_numpy(d["labels"])      # [y, group, place]
    classifier = torch.from_numpy(d["classifier"])  # (512,2)
    return attns, mlps, labels, classifier


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "w04_laion_baseline_from_pkl.txt"
    logf = open(log_path, "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log("=== W04 LAION baseline from pkl ===")
    summary_rows, error_rows = [], []

    for split in ("val", "test"):
        attns, mlps, labels, classifier = load_pkl(split)
        y = labels[:, 0]
        group = labels[:, 1]
        place = labels[:, 2]

        act = attns.sum(dim=(1, 2)) + mlps.sum(dim=1)       # (N,512)
        logits = (act @ classifier).float()                 # (N,2)
        prob = torch.softmax(logits, dim=1)
        pred = torch.argmax(logits, dim=1)
        s_land, s_water = logits[:, 0], logits[:, 1]
        margin = s_water - s_land
        correct = (pred == y)

        # 逐样本预测
        pred_path = CSV_DIR / f"w04_laion_predictions_{split}.csv"
        with open(pred_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "y", "place", "group", "pred", "s_land", "s_water", "margin", "correct"])
            for i in range(len(y)):
                w.writerow([i, int(y[i]), int(place[i]), int(group[i]), int(pred[i]),
                            float(s_land[i]), float(s_water[i]), float(margin[i]), int(correct[i])])

        # 总体/四组/WGA
        overall = float(correct.float().mean())
        group_acc = {}
        for g in range(4):
            idx = (group == g)
            group_acc[g] = float(correct[idx].float().mean()) if idx.any() else 0.0
        wga = min(group_acc.values())
        row = {
            "split": split, "n": len(y), "overall_acc": round(overall, 4),
            "wga": round(wga, 4), "gap": round(overall - wga, 4),
        }
        for g in PROJECT_ORDER:
            row[GROUP_NAMES[g]] = round(group_acc[g], 4)
        summary_rows.append(row)
        log(f"[{split}] n={len(y)} overall={overall:.4f} WGA={wga:.4f} "
            f"groups=" + " ".join(f"{GROUP_NAMES[g]}={group_acc[g]:.4f}" for g in PROJECT_ORDER))

        # 误差分析：四组的错误率、错误方向、平均 margin
        for g in PROJECT_ORDER:
            idx = (group == g)
            n_g = int(idx.sum())
            err = int((~correct[idx]).sum())
            # 错误方向：真实类别 → 预测类别
            err_idx = idx & (~correct)
            dirs = {}
            if err_idx.any():
                for t, p in zip(y[err_idx].tolist(), pred[err_idx].tolist()):
                    key = f"{'waterbird' if t == 1 else 'landbird'}->{'waterbird' if p == 1 else 'landbird'}"
                    dirs[key] = dirs.get(key, 0) + 1
            error_rows.append({
                "split": split, "group": GROUP_NAMES[g], "n": n_g,
                "n_error": err, "error_rate": round(err / n_g, 4) if n_g else "",
                "avg_margin": round(float(margin[idx].mean()), 4) if n_g else "",
                "error_dirs": " | ".join(f"{k}:{v}" for k, v in dirs.items()),
            })

    # 写汇总
    with open(CSV_DIR / "w04_laion_baseline_summary.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    with open(CSV_DIR / "w04_laion_error_by_group.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(error_rows[0].keys()))
        w.writeheader(); w.writerows(error_rows)

    log(f"summary -> {CSV_DIR / 'w04_laion_baseline_summary.csv'}")
    log(f"errors  -> {CSV_DIR / 'w04_laion_error_by_group.csv'}")
    logf.close()


if __name__ == "__main__":
    main()
