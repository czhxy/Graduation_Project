# -*- coding: utf-8 -*-
"""
40_ltc_laion_repro.py —— 在 LAION ViT-B/16 + 论文 prompt 的 PRS pkl 上复刻 LTC

做什么：
  1) 从 select split（train 或 val）的 pkl 里，用官方 get_correct_wrong/get_counts/get_impt_heads
     选出生效头（动态口径）；也可直接用官方硬编码的论文头（paper 口径）。
  2) 在 eval split（val 或 test）上，用官方公式计算：
       Baseline / MA（只抑制虚假头）/ LTC（MA + KI）/ KI-only / Random-MA
  3) 输出 WG（=四组最小准确率）、Avg、四组准确率，落 CSV + 日志。

为什么不用官方 main_bg.py 直接跑：
  - main_bg 固定 train 选头、test 评估，且会 clone 整份 PRS（1.7 GB）导致本机 2 GB 空闲内存 OOM；
  - 本脚本用线性等价的增量计算，避免整份 clone，便于在 4060 8 GB / 16 GB 内存上跑。
  - 选头、MA、KI、指标全部调用官方函数，口径与官方一致。

用法（在项目根目录）：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/40_ltc_laion_repro.py \
      --select_split val --eval_split val --head_source both
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/40_ltc_laion_repro.py \
      --select_split val --eval_split test --head_source both   # test 只跑一次

注意：
  - test 只评一次；不要反复用不同 k/头集合刷 test。
  - 需要 pkl：third_party/CLIP_LTC/output_dir_laion/binary_waterbirds/ViT-B-16{,_val,_test}.pkl
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# 项目根与官方代码目录（不写死盘符，换机可跑）
ROOT = Path(__file__).resolve().parents[2]
LTC_DIR = ROOT / "third_party" / "CLIP_LTC"
sys.path.insert(0, str(LTC_DIR))

from utils.factory import create_model_and_transforms, get_tokenizer  # noqa: E402
from utils.roboshot import rs_ortho  # noqa: E402
from utils.eval_utils import get_correct_wrong, get_counts, get_impt_heads  # noqa: E402
from main_bg import (  # noqa: E402
    load_bg_ds,
    get_group_perf,
    get_biased_pos,
    wb_biased_grps,
    biased_cls_heads,
    unbiased_cls_heads,
)

# 官方 group id：0=landbird_land, 1=landbird_water, 2=waterbird_land, 3=waterbird_water
GROUP_NAMES = {
    0: "landbird_on_land",
    1: "landbird_on_water",
    2: "waterbird_on_land",
    3: "waterbird_on_water",
}
# 项目报告顺序：水面捷径负组、陆地捷径负组、两个多数组
PROJECT_ORDER = [3, 2, 0, 1]


class Tee:
    """同时打印到屏幕与日志文件。"""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def load_split(dataset, model, pkl_dir, split):
    """按 split 读取官方 pkl。train 对应无后缀，val=_val，test=_test。"""
    return load_bg_ds(dataset, model, str(pkl_dir), test=(split == "test"), val=(split == "val"))


def select_dynamic(dataset, model, pkl_dir, split, log):
    """官方动态选头：在 select split 的 G_N 内比较判对/判错，取两侧最重要的头。"""
    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = load_split(dataset, model, pkl_dir, split)
    correct_pos, wrong_pos, pred, other_labels = get_correct_wrong(
        attns, mlps, classifier, labels, print_name=f"{split} baseline", logger=None
    )
    biased_correct, biased_wrong = get_biased_pos(wb_biased_grps, grp_labels, correct_pos, wrong_pos)
    gn_correct = get_counts(attns, mlps, pred, classifier, biased_correct, other_labels)
    gn_wrong = get_counts(attns, mlps, pred, classifier, biased_wrong, other_labels)
    bias_heads = get_impt_heads(gn_correct, gn_wrong)
    target_heads = get_impt_heads(gn_wrong, gn_correct)
    log(f"[select:{split}] bias_heads={bias_heads}")
    log(f"[select:{split}] target_heads={target_heads}")
    return bias_heads, target_heads


def paper_heads(model):
    """官方硬编码的论文头（ViT-B/16：Z_SY=[(10,10),(11,3)]，Z_Y=[(11,5),(10,2)]）。"""
    return list(biased_cls_heads[model]), list(unbiased_cls_heads[model])


def act_baseline(attns, mlps):
    """CLS 表征 = 所有头贡献 + 所有 MLP 贡献。"""
    return attns.sum(dim=(1, 2)) + mlps.sum(dim=1)


def act_ma(attns, mlps, heads):
    """等价于官方 ablate(...,'mean') 后求和，但只对选中头做增量替换，避免 clone 整份张量。"""
    act = act_baseline(attns, mlps).clone()
    for l, h in heads:
        head = attns[:, l, h]                       # (N, 512)，高级索引会复制这一片
        act = act - head + head.mean(0, keepdim=True)
    return act


def act_ki(attns, mlps, heads, model, tokenizer, dataset, accept_no=0):
    """只做 KI：把目标头状态投影到类别判别文本方向，再替换回总量。"""
    act = act_baseline(attns, mlps).clone()
    for l, h in heads:
        head = attns[:, l, h]
        new_head = rs_ortho(head.numpy(), model, tokenizer, dataset,
                            mode="accept", accept_no=accept_no)
        act = act - head + torch.as_tensor(new_head, dtype=act.dtype)
    return act


def act_ltc(attns, mlps, bias_heads, target_heads, model, tokenizer, dataset, accept_no=0):
    """完整 LTC：先 MA 抑制虚假头，再对目标头做 KI。"""
    act = act_baseline(attns, mlps).clone()
    for l, h in bias_heads:
        head = attns[:, l, h]
        act = act - head + head.mean(0, keepdim=True)
    for l, h in target_heads:
        head = attns[:, l, h]
        new_head = rs_ortho(head.numpy(), model, tokenizer, dataset,
                            mode="accept", accept_no=accept_no)
        act = act - head + torch.as_tensor(new_head, dtype=act.dtype)
    return act


def evaluate(act, classifier, labels, grp_labels, grp_counts, tag):
    """调用官方 get_group_perf，返回 WG / Avg / 四组。"""
    gp = get_group_perf(
        act, None, classifier, labels, grp_labels, grp_counts,
        type_=tag, print_grp=False, print_=False,
    )
    groups = {GROUP_NAMES[g]: float(gp.get(g, 0.0)) for g in range(4)}
    wg = min(groups.values())
    return {"wg": wg, "avg": float(gp["avg"]), **groups}


def main():
    ap = argparse.ArgumentParser(description="LAION LTC reproduction on official PRS pkl")
    ap.add_argument("--pkl_dir", default=str(LTC_DIR / "output_dir_laion"), help="pkl 所在目录")
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--dataset", default="binary_waterbirds")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--select_split", choices=["train", "val"], default="val")
    ap.add_argument("--eval_split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--head_source", choices=["dynamic", "paper", "both"], default="both")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--random_seeds", default="42,43,44", help="随机对照种子，逗号分隔；W04 用 3 个")
    ap.add_argument("--accept_no", type=int, default=0, help="KI 的 accept 概念组编号（0..N-1）")
    ap.add_argument("--run_suffix", default="", help="run_id 后缀，用于区分 test 轮次/预注册实验")
    ap.add_argument("--out_csv", default=str(ROOT / "code" / "results" / "csv" / "laion_ltc_repro.csv"))
    ap.add_argument("--out_heads", default=None, help="选头结果 json；默认按 split/来源自动命名")
    ap.add_argument("--log", default=None, help="日志路径；默认自动命名")
    args = ap.parse_args()

    run_id = (f"20261130_laion_ltc_select-{args.select_split}_eval-{args.eval_split}"
              f"_accept{args.accept_no}_seed{args.seed}")
    if args.run_suffix:
        run_id += f"_{args.run_suffix}"
    log_path = args.log or str(ROOT / "code" / "results" / "logs" / f"{run_id}.txt")
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    log = Tee(log_path)
    log(f"=== {run_id} ===")
    log(f"pkl_dir={args.pkl_dir}")
    log(f"pretrained={args.pretrained}, head_source={args.head_source}")

    # 固定种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # rs_ortho 需要文本塔；只加载一次
    log("loading model for KI ...")
    model, _, _ = create_model_and_transforms(args.model, pretrained=args.pretrained)
    model.to("cuda")
    model.eval()
    tokenizer = get_tokenizer(args.model)

    # 选头
    dyn_bias = dyn_target = None
    if args.head_source in ("dynamic", "both"):
        dyn_bias, dyn_target = select_dynamic(args.dataset, args.model, args.pkl_dir, args.select_split, log)
    pap_bias = pap_target = None
    if args.head_source in ("paper", "both"):
        pap_bias, pap_target = paper_heads(args.model)
        log(f"[paper] bias_heads={pap_bias}")
        log(f"[paper] target_heads={pap_target}")

    # 保存选头结果
    heads_path = args.out_heads or str(
        ROOT / "code" / "results" / "csv" / f"laion_heads_select-{args.select_split}.json"
    )
    Path(heads_path).parent.mkdir(parents=True, exist_ok=True)
    with open(heads_path, "w", encoding="utf-8") as f:
        json.dump(
            {"dynamic": {"bias": dyn_bias, "target": dyn_target},
             "paper": {"bias": pap_bias, "target": pap_target}},
            f, ensure_ascii=False, indent=2,
        )
    log(f"heads saved -> {heads_path}")

    # 评估数据只加载一次（test 只评一次）
    log(f"loading eval split: {args.eval_split}")
    attns, mlps, classifier, labels, grp_labels, grp_counts, _ = load_split(
        args.dataset, args.model, args.pkl_dir, args.eval_split
    )
    log(f"eval n={len(labels)}, groups={ {k: int(v) for k, v in grp_counts.items()} }")

    rows = []

    def add(method, act=None, k_suppress=0, bias_heads=None, target_heads=None, m_override=None):
        bias_heads = bias_heads or []
        target_heads = target_heads or []
        m = m_override if m_override is not None else evaluate(
            act, classifier, labels, grp_labels, grp_counts, method
        )
        row = {
            "run_id": run_id, "weight": args.pretrained, "prompt": "A photo of a {class}",
            "select_split": args.select_split, "eval_split": args.eval_split,
            "method": method, "k_suppress": k_suppress,
            "bias_heads": json.dumps(bias_heads, ensure_ascii=False),
            "target_heads": json.dumps(target_heads, ensure_ascii=False),
            "worst_group_acc": round(m["wg"], 4), "avg_acc": round(m["avg"], 4),
            "gap": round(m["avg"] - m["wg"], 4),
        }
        for g in PROJECT_ORDER:
            row[GROUP_NAMES[g]] = round(m[GROUP_NAMES[g]], 4)
        rows.append(row)
        log(f"{method:22s} WG={m['wg']:.4f} Avg={m['avg']:.4f} "
            f"Gap={m['avg']-m['wg']:.4f} | " +
            " ".join(f"{GROUP_NAMES[g]}={m[GROUP_NAMES[g]]:.4f}" for g in PROJECT_ORDER))
        return row

    # Baseline
    add("Baseline", act_baseline(attns, mlps), 0, [], [])

    # 动态选头
    if dyn_bias is not None:
        k = len(dyn_bias)
        add("MA-dynamic", act_ma(attns, mlps, dyn_bias), k, dyn_bias, [])
        add("LTC-dynamic", act_ltc(attns, mlps, dyn_bias, dyn_target, model, tokenizer,
                                   args.dataset, accept_no=args.accept_no),
            k, dyn_bias, dyn_target)
        add("KI-only-dynamic", act_ki(attns, mlps, dyn_target, model, tokenizer,
                                      args.dataset, accept_no=args.accept_no),
            0, [], dyn_target)
        # 随机对照：同 k、同操作，只换随机种子（≥3 seeds，W04 口径）
        all_heads = [(l, h) for l in range(attns.shape[1]) for h in range(attns.shape[2])]
        pool = [x for x in all_heads if x not in set(dyn_bias)]
        rand_rows = []
        for rs in [int(s) for s in args.random_seeds.split(",") if s.strip()]:
            rand_heads = random.Random(rs).sample(pool, k)
            rand_rows.append(add(f"Random-MA-seed{rs}", act_ma(attns, mlps, rand_heads), k, rand_heads, []))
        mean_m = {
            "wg": float(np.mean([r["worst_group_acc"] for r in rand_rows])),
            "avg": float(np.mean([r["avg_acc"] for r in rand_rows])),
        }
        for g in GROUP_NAMES.values():
            mean_m[g] = float(np.mean([r[g] for r in rand_rows]))
        add(f"Random-MA-mean{len(rand_rows)}seeds", k_suppress=k, m_override=mean_m)

    # 论文硬编码头
    if pap_bias is not None:
        add("MA-paper", act_ma(attns, mlps, pap_bias), len(pap_bias), pap_bias, [])
        add("LTC-paper", act_ltc(attns, mlps, pap_bias, pap_target, model, tokenizer,
                                 args.dataset, accept_no=args.accept_no),
            len(pap_bias), pap_bias, pap_target)
        # 第 1 步 KI 扫描选出的推荐配置：val 选出的 P_S + 论文 Z_Y
        if dyn_bias is not None:
            add("LTC-dynbias+paperZ",
                act_ltc(attns, mlps, dyn_bias, pap_target, model, tokenizer,
                        args.dataset, accept_no=args.accept_no),
                len(dyn_bias), dyn_bias, pap_target)

    # 落 CSV（追加；已有相同 run_id 行则覆盖）
    csv_path = Path(args.out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in old:
            w.writerow({k: r.get(k, "") for k in fieldnames})
        for r in rows:
            w.writerow(r)
    log(f"csv -> {csv_path} ({len(rows)} rows)")
    log.close()


if __name__ == "__main__":
    main()
