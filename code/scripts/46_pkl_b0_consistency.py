# -*- coding: utf-8 -*-
"""46_pkl_b0_consistency.py —— 核对 pkl 重算的零样本预测与 B0 逐样本预测是否一致。

目的
----
OpenAI pkl（`output_dir`）是官方 `compute_prs.py` 在 OpenAI 权重上现算的。
如果它和 B0（`04_eval_baseline.py` 直接用 open_clip 前向）的逐样本预测不一致，
说明 pkl 的表征/分类器/prompt 或样本顺序有问题，相关结论需要打折扣。

本脚本只读 pkl 与 CSV，不加载模型，几秒内完成：
    val  pkl × {pkl 内分类器, 任务书 prompt npy} → 对比 predictions_val.csv
    test pkl × {pkl 内分类器, 任务书 prompt npy} → 对比 predictions_test.csv

运行：
    F:\\anaconda\\envs\\ltc\\python.exe code/scripts/46_pkl_b0_consistency.py

输出：code/results/csv/pkl_b0_consistency.csv
"""
import csv
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LTC = ROOT / "third_party" / "CLIP_LTC"
PKL = {
    "val": LTC / "output_dir" / "binary_waterbirds" / "ViT-B-16_val.pkl",
    "test": LTC / "output_dir" / "binary_waterbirds" / "ViT-B-16_test.pkl",
}
CLF_NPY = LTC / "_classifier_task_prompt.npy"
PRED = {
    "val": ROOT / "code" / "results" / "csv" / "predictions_val.csv",
    "test": ROOT / "code" / "results" / "csv" / "predictions_test.csv",
}
OUT_CSV = ROOT / "code" / "results" / "csv" / "pkl_b0_consistency.csv"

PROJECT_GROUP_NAME = ["waterbird_on_water", "waterbird_on_land",
                      "landbird_on_land", "landbird_on_water"]


def read_b0(split):
    """读 B0 逐样本预测，返回 y/place/pred/group 数组（顺序 = metadata 顺序）。"""
    ys, places, preds, groups = [], [], [], []
    with open(PRED[split], newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ys.append(int(r["y"]))
            places.append(int(r["place"]))
            preds.append(int(r["pred"]))
            groups.append(int(r["group"]))
    return (np.array(ys), np.array(places), np.array(preds), np.array(groups))


def metrics(pred, y, project_group):
    correct = pred == y
    acc = float(correct.mean())
    gacc = {PROJECT_GROUP_NAME[g]: float(correct[project_group == g].mean())
            for g in sorted(set(project_group.tolist()))}
    return acc, min(gacc.values()), gacc


def check(split, clf_map):
    print(f"\n[{split}] 读取 {PKL[split].name}")
    with open(PKL[split], "rb") as f:
        d = pickle.load(f)
    attn, mlp, labels = d["attn"], d["mlp"], d["labels"]
    rep = (attn.sum(axis=(1, 2)) + mlp.sum(axis=1)).astype(np.float32)
    del attn, mlp, d

    y = labels[:, 0].astype(np.int64)
    grp_ltc = labels[:, 1].astype(np.int64)             # LTC: y*2+place
    place = (grp_ltc - 2 * y).astype(np.int64)

    y_b0, place_b0, pred_b0, group_b0 = read_b0(split)
    same_len = len(y) == len(y_b0)
    same_y = bool(np.array_equal(y, y_b0))
    same_place = bool(np.array_equal(place, place_b0))
    print(f"  长度={len(y)}/{len(y_b0)} y一致={same_y} place一致={same_place}")

    rows = []
    for name, clf in clf_map.items():
        pred = (rep @ clf).argmax(axis=1)
        mism = int((pred != pred_b0).sum())
        acc, wga, gacc = metrics(pred, y, group_b0)
        rows.append({
            "split": split, "classifier": name, "n": len(y),
            "same_length": same_len, "same_y": same_y, "same_place": same_place,
            "mismatch_vs_b0": mism, "acc": f"{acc:.6f}", "wga": f"{wga:.6f}",
            "groups": str({k: round(v, 4) for k, v in gacc.items()}),
        })
        print(f"  {name}: mismatch={mism} acc={acc*100:.2f}% WGA={wga*100:.2f}%")
    return rows


def main():
    clf_map = {"pkl内分类器(pkl 原样)": None}
    if CLF_NPY.exists():
        clf_map["任务书prompt分类器(npy)"] = np.load(CLF_NPY).astype(np.float32)

    all_rows = []
    for split in ["val", "test"]:
        with open(PKL[split], "rb") as f:
            clf_stored = pickle.load(f)["classifier"]
        cm = {k: (clf_stored if v is None else v) for k, v in clf_map.items()}
        all_rows += check(split, cm)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n[out] {OUT_CSV}")


if __name__ == "__main__":
    main()
