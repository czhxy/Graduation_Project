# -*- coding: utf-8 -*-
"""
41_ki_val_sweep.py —— 在 val 上扫描 KI 的目标头集合与 accept_no

目的：
  第 1 步：判断官方 rs_ortho(accept) 的 KI 能否在 val 上稳定超过 MA 基线。
  只动 val，不碰 test。

扫描维度：
  - bias 头集合（MA 的抑制对象）：
      paper  = [(10,10),(11,3)]                  # 官方硬编码 Z_SY
      dynval = val 选出的 dynamic bias 头
  - target 头集合（KI 的注入对象）：
      paper_top1 = [(11,5)]
      paper_top2 = [(11,5),(10,2)]
      dynval_top1/2/3
      dyntrain_top1/2
  - accept_no = 0..N-1（官方 z_accept['binary_waterbirds'] 只有 3 组）

输出：
  code/results/csv/laion_ki_sweep_val.csv
  code/results/logs/laion_ki_sweep_val.txt

判断“稳定超过 MA”：
  同一 (bias, target) 下，3 个 accept_no 的 LTC-WG 全部 > MA-WG（min_delta > 0）。

用法：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/41_ki_val_sweep.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
LTC_DIR = ROOT / "third_party" / "CLIP_LTC"
sys.path.insert(0, str(LTC_DIR))

from utils.factory import create_model_and_transforms, get_tokenizer  # noqa: E402
from utils.roboshot import rs_ortho, z_accept  # noqa: E402
from main_bg import load_bg_ds, get_group_perf  # noqa: E402

GROUP_NAMES = {
    0: "landbird_on_land",
    1: "landbird_on_water",
    2: "waterbird_on_land",
    3: "waterbird_on_water",
}
PROJECT_ORDER = [3, 2, 0, 1]


def act_baseline(attns, mlps):
    return attns.sum(dim=(1, 2)) + mlps.sum(dim=1)


def act_ma(attns, mlps, heads):
    """等价官方 ablate(...,'mean') 后求和，但只对选中头做增量替换。"""
    act = act_baseline(attns, mlps).clone()
    for l, h in heads:
        head = attns[:, l, h]
        act = act - head + head.mean(0, keepdim=True)
    return act


def act_ltc_from_ma(ma_act, attns, target_heads, model, tokenizer, dataset, accept_no):
    """在已做 MA 的总量上，继续对 target 头做 KI。"""
    act = ma_act.clone()
    for l, h in target_heads:
        head = attns[:, l, h]
        new_head = rs_ortho(
            head.numpy(), model, tokenizer, dataset,
            mode="accept", accept_no=accept_no,
        )
        act = act - head + torch.as_tensor(new_head, dtype=act.dtype)
    return act


def evaluate(act, classifier, labels, grp_labels, grp_counts):
    gp = get_group_perf(
        act, None, classifier, labels, grp_labels, grp_counts,
        type_="sweep", print_grp=False, print_=False,
    )
    groups = {GROUP_NAMES[g]: float(gp.get(g, 0.0)) for g in range(4)}
    return min(groups.values()), float(gp["avg"]), groups


def load_heads(path, key):
    """从 40 脚本保存的 json 里读 dynamic 头；失败则返回空。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return [tuple(x) for x in d["dynamic"][key]]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl_dir", default=str(LTC_DIR / "output_dir_laion"))
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--dataset", default="binary_waterbirds")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--out_csv", default=str(ROOT / "code" / "results" / "csv" / "laion_ki_sweep_val.csv"))
    ap.add_argument("--log", default=str(ROOT / "code" / "results" / "logs" / "laion_ki_sweep_val.txt"))
    args = ap.parse_args()

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log("=== KI val sweep ===")
    log(f"pretrained={args.pretrained}, dataset={args.dataset}")

    # 模型（KI 需要文本塔）
    model, _, _ = create_model_and_transforms(args.model, pretrained=args.pretrained)
    model.to("cuda")
    model.eval()
    tokenizer = get_tokenizer(args.model)

    # 数据：只用 val
    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = load_bg_ds(
        args.dataset, args.model, args.pkl_dir, test=False, val=True
    )
    log(f"val n={len(labels)}, groups={ {k:int(v) for k,v in grp_counts.items()} }")

    # 目标头候选
    heads_val = load_heads(ROOT / "code" / "results" / "csv" / "laion_heads_select-val.json", "target")
    heads_train = load_heads(ROOT / "code" / "results" / "csv" / "laion_heads_select-train.json", "target")
    bias_val = load_heads(ROOT / "code" / "results" / "csv" / "laion_heads_select-val.json", "bias")
    bias_train = load_heads(ROOT / "code" / "results" / "csv" / "laion_heads_select-train.json", "bias")

    paper_bias = [(10, 10), (11, 3)]
    paper_targets = {
        "paper_top1": [(11, 5)],
        "paper_top2": [(11, 5), (10, 2)],
    }
    dyn_targets = {}
    for name, hs in [("dynval", heads_val), ("dyntrain", heads_train)]:
        for k in (1, 2, 3):
            if len(hs) >= k:
                dyn_targets[f"{name}_top{k}"] = hs[:k]

    bias_sets = {"paper": paper_bias}
    if bias_val:
        bias_sets["dynval"] = bias_val
    if bias_train:
        bias_sets["dyntrain"] = bias_train

    n_accept = len(z_accept.get(args.dataset, []))
    log(f"bias_sets={ {k:v for k,v in bias_sets.items()} }")
    log(f"target_sets={ {**paper_targets, **dyn_targets} }")
    log(f"accept_no = 0..{n_accept-1}")

    # 先算每个 bias set 的 MA 基线
    ma_metrics = {}
    ma_acts = {}
    for bname, bheads in bias_sets.items():
        ma_act = act_ma(attns, mlps, bheads)
        ma_acts[bname] = ma_act
        wg, avg, groups = evaluate(ma_act, classifier, labels, grp_labels, grp_counts)
        ma_metrics[bname] = (wg, avg, groups)
        log(f"[MA:{bname}] heads={bheads} WG={wg:.4f} Avg={avg:.4f}")

    rows = []
    all_targets = {**paper_targets, **dyn_targets}
    for bname, bheads in bias_sets.items():
        ma_wg, ma_avg, _ = ma_metrics[bname]
        for tname, theads in all_targets.items():
            deltas = []
            for acc in range(n_accept):
                act = act_ltc_from_ma(
                    ma_acts[bname], attns, theads, model, tokenizer, args.dataset, acc
                )
                wg, avg, groups = evaluate(act, classifier, labels, grp_labels, grp_counts)
                delta_wg = wg - ma_wg
                deltas.append(delta_wg)
                row = {
                    "bias_set": bname, "target_set": tname,
                    "bias_heads": json.dumps(bheads), "target_heads": json.dumps(theads),
                    "accept_no": acc, "ma_wg": round(ma_wg, 4), "ma_avg": round(ma_avg, 4),
                    "ltc_wg": round(wg, 4), "ltc_avg": round(avg, 4),
                    "delta_wg": round(delta_wg, 4), "delta_avg": round(avg - ma_avg, 4),
                }
                for g in PROJECT_ORDER:
                    row[GROUP_NAMES[g]] = round(groups[GROUP_NAMES[g]], 4)
                rows.append(row)
                log(f"[{bname}/{tname}/acc{acc}] LTC WG={wg:.4f} Avg={avg:.4f} "
                    f"ΔWG={delta_wg:+.4f}")
            log(f"  -> {bname}/{tname}: minΔ={min(deltas):+.4f} meanΔ={np.mean(deltas):+.4f} "
                f"positive={sum(d > 0 for d in deltas)}/{len(deltas)}")

    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"csv -> {args.out_csv} ({len(rows)} rows)")

    # 汇总：稳定超过 MA 的组合
    log("\n=== 汇总：按 minΔWG 排序 ===")
    summary = {}
    for r in rows:
        key = (r["bias_set"], r["target_set"])
        summary.setdefault(key, []).append(r["delta_wg"])
    for (b, t), ds in sorted(summary.items(), key=lambda x: min(x[1]), reverse=True):
        log(f"{b:8s} {t:14s} minΔ={min(ds):+.4f} meanΔ={np.mean(ds):+.4f} "
            f"positive={sum(d > 0 for d in ds)}/{len(ds)}")

    stable = [(b, t) for (b, t), ds in summary.items() if min(ds) > 0]
    log(f"\n稳定超过 MA 的组合数：{len(stable)}")
    for b, t in stable:
        log(f"  STABLE: {b} / {t}")
    logf.close()


if __name__ == "__main__":
    main()
