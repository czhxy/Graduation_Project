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
    - 只跑 val；test 不跑（避免测试集调参）。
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
import importlib.util
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent          # code/scripts
ROOT = HERE.parents[1]                          # 项目根
sys.path.insert(0, str(ROOT / "code"))

# 复用 47 号脚本的模型加载、PRS 数据读取、评估函数（不修改它）
SPEC = importlib.util.spec_from_file_location("m47", HERE / "47_eval_ma_ki_sets.py")
m47 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m47)

CSV = ROOT / "code" / "results" / "csv"
LOG = ROOT / "code" / "results" / "logs"

# 选头 CSV（train split）
DIR_WATER = "head_scores_bg_water_laion.csv"   # 列名 score
DIR_LAND = "head_scores_bg_land_laion.csv"
CONT_WATER = "head_scores_water_laion.csv"     # 列名 score_cont
CONT_LAND = "head_scores_land_laion.csv"
LTC_HEADS = [(10, 10), (11, 3), (11, 6)]
ALL_HEADS = [(l, h) for l in range(12) for h in range(12)]


def top_heads(name, field, k):
    """按指定列降序取前 k 个头。"""
    rows = m47.read_csv(name)
    rows.sort(key=lambda r: float(r[field]), reverse=True)
    return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]


def union_heads(water, land, k):
    """两方向 top-k 交替取、去重、截到 k（与 47/51 一致）。"""
    u = []
    for i in range(k):
        for x in (water, land):
            if i < len(x) and x[i] not in u:
                u.append(x[i])
    return u[:k]


def build_ki_cache(attns, model, tokenizer, dataset):
    """KI 目标头的替换向量只算一次，所有臂复用（与 51 的 fast 版一致）。"""
    cache = {}
    for l, h in m47.KI_TARGET:
        head = attns[:, l, h]
        new_head = m47.rs_ortho(
            head.numpy(), model, tokenizer, dataset,
            mode="accept", accept_no=m47.ACCEPT_NO,
        )
        cache[(l, h)] = torch.as_tensor(new_head, dtype=attns.dtype)
    return cache


def act_ma_ki_fast(attns, mlps, heads, ki_cache):
    """MA + KI：先对选中头做均值替换，再用缓存的目标头向量做 KI。"""
    act = m47.act_baseline(attns, mlps).clone()
    for l, h in heads:
        head = attns[:, l, h]
        act = act - head + head.mean(0, keepdim=True)
    for (l, h), new_head in ki_cache.items():
        head = attns[:, l, h]
        act = act - head + new_head.to(act.device)
    return act


def add_row(rows, run_id, split, method, heads, mode, metrics):
    wga, avg, groups = metrics
    rows.append({
        "run_id": run_id, "split": split, "method": f"{mode}-{method}",
        "k": len(heads) if heads else 0,
        "bias_heads": json.dumps(heads),
        "target_heads": json.dumps(list(m47.KI_TARGET)) if mode == "MA+KI" else "[]",
        "accept_no": m47.ACCEPT_NO if mode == "MA+KI" else "",
        "overall": round(avg, 6), "wga": round(wga, 6),
        **{m47.GROUP_NAMES[g]: round(groups[m47.GROUP_NAMES[g]], 6) for g in range(4)},
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="显式允许 test；本次是预注册的第 4 次 LAION test 评测")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--pkl-dir", default=str(m47.LTC_DIR / "output_dir_laion"))
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("test 评测需显式 --allow-test；配置已冻结，只评一次")

    LOG.mkdir(parents=True, exist_ok=True)
    run_id = f"20261207_cont_arm_{args.split}_k{args.k}_accept{m47.ACCEPT_NO}"
    logf = open(LOG / f"{run_id}.txt", "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== 选头指标对照（{args.split}，LAION，k={args.k}）===")
    log(f"run_id={run_id} | KI target={m47.KI_TARGET} | accept_no={m47.ACCEPT_NO}")
    if args.split == "test":
        log("!! 预注册确认性评测：本次是 LAION test 第 4 次评测；配置已冻结，"
            "不重选头、不改 k、不换 KI；结果无论好坏如实报告。")
    log("口径：dir=背景方向分 score_dir；cont=负组对比分 score_cont；"
        "两套都来自 train，评测 split 只评测不重选。")

    # ---- 选头（train CSV）----
    dir_w = top_heads(DIR_WATER, "score", args.k)
    dir_l = top_heads(DIR_LAND, "score", args.k)
    dir_u = union_heads(dir_w, dir_l, args.k)
    cont_w = top_heads(CONT_WATER, "score_cont", args.k)
    cont_l = top_heads(CONT_LAND, "score_cont", args.k)
    cont_u = union_heads(cont_w, cont_l, args.k)

    log(f"dir-water  = {dir_w}")
    log(f"dir-land   = {dir_l}")
    log(f"dir-union  = {dir_u}")
    log(f"cont-water = {cont_w}")
    log(f"cont-land  = {cont_l}")
    log(f"cont-union = {cont_u}")
    log(f"ltc        = {LTC_HEADS}")

    # 随机池：排除所有定向选头，避免“随机抽到定向头”混淆归因
    exclude = set(dir_w + dir_l + cont_w + cont_l + LTC_HEADS)
    pool = [h for h in ALL_HEADS if h not in exclude]
    arms = {
        "dir-water": dir_w,
        "dir-land": dir_l,
        "dir-union": dir_u,
        "cont-water": cont_w,
        "cont-land": cont_l,
        "cont-union": cont_u,
        "ltc": LTC_HEADS,
    }
    for s in args.random_seeds:
        arms[f"random_seed{s}"] = random.Random(s).sample(pool, args.k)

    # ---- 模型与 pkl ----
    model, _, _ = m47.create_model_and_transforms("ViT-B-16", pretrained=args.pretrained)
    model.to("cuda")
    model.eval()
    tokenizer = m47.get_tokenizer("ViT-B-16")

    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = m47.load_bg_ds(
        "binary_waterbirds", "ViT-B-16", args.pkl_dir,
        test=(args.split == "test"), val=(args.split == "val"),
    )
    log(f"eval n={len(labels)} | attns shape={tuple(attns.shape)} | "
        f"mlps shape={tuple(mlps.shape)}")

    # ---- baseline ----
    rows = []
    base = m47.evaluate(m47.act_baseline(attns, mlps),
                        classifier, labels, grp_labels, grp_counts)
    rows.append({
        "run_id": run_id, "split": args.split, "method": "baseline",
        "k": 0, "bias_heads": "[]", "target_heads": "[]", "accept_no": "",
        "overall": round(base[1], 6), "wga": round(base[0], 6),
        **{m47.GROUP_NAMES[g]: round(base[2][m47.GROUP_NAMES[g]], 6) for g in range(4)},
    })
    log(f"baseline overall={base[1]:.4f} wga={base[0]:.4f}")

    # ---- KI 缓存（所有 MA+KI 臂共用）----
    ki_cache = build_ki_cache(attns, model, tokenizer, "binary_waterbirds")

    # ---- 逐臂评测 ----
    for name, heads in arms.items():
        for mode in ("MA", "MA+KI"):
            if mode == "MA":
                act = m47.act_ma(attns, mlps, heads)
            else:
                act = act_ma_ki_fast(attns, mlps, heads, ki_cache)
            m = m47.evaluate(act, classifier, labels, grp_labels, grp_counts)
            add_row(rows, run_id, args.split, name, heads, mode, m)
            log(f"{mode:5s} {name:12s} k={len(heads)} "
                f"overall={m[1]:.4f} wga={m[0]:.4f} heads={heads}")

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
