# -*- coding: utf-8 -*-
"""W10 诊断：水面 / 陆地 / 并集 / LTC / 随机 六组同 k 对比（val）。

在 PyCharm 里：右键本文件 → Run '23_eval_shortcut_sets'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【前置】
    1) `22_shortcut_heads.py` 已生成 head_scores_water.csv / head_scores_land.csv（train 选头）
    2) `21_ablation_smoke.py` 已生成 code/results/cache/head_means_train_seed42.npz
    3) 测试集纪律：本脚本只评 val，不碰 test（S46 之后才允许 test）。

【做什么】
    对每个请求的 k，构造六组头集合，用**同一操作**（前向 mean ablation）在 val 上评测：
        baseline : 不干预
        water    : 水面捷径 top-k（score_cont 排名）
        land     : 陆地捷径 top-k
        union    : 水面 ∪ 陆地 去重；若 |U| < k，则 k 降到 |U| 并重跑所有组
        ltc      : OpenAI 动态 LTC 3 头按原顺序取前 k'（同 k 对比；非论文固定头）
        random   : 从 144 头中排除 union 后随机抽 k'（≥3 种子，报均值±sd）
    这样回答「并集是否优于 LTC」「定向选头是否超过随机波动」。

【输出】
    code/results/csv/shortcut_sets_val.csv
    code/results/logs/shortcut_sets_val_<run_id>.txt

常用命令：
    python code/scripts/23_eval_shortcut_sets.py                 # 默认 k=3,5
    python code/scripts/23_eval_shortcut_sets.py --ks 3 5 10     # 多扫几个 k
"""
import argparse
import csv
import random
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch

from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.eval.zeroshot import (                     # noqa: E402
    build_text_embeddings, compute_metrics, format_metrics, predict_dataset,
)
from src.intervene import HeadAblator               # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
LTC_HEADS = [(11, 3), (11, 9), (9, 6)]              # OpenAI 动态选头（2026-11-30；非论文固定头）
ALL_HEADS = [(l, h) for l in range(12) for h in range(12)]

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def read_config(path):
    text = Path(path).read_text(encoding="utf-8")

    def find(pattern, default=None):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else default

    base = Path(path).resolve().parent
    cfg = {
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "a photo of a {class}."),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    return cfg


def load_scores(csv_path, field="score_cont"):
    """读取 {head: score}；field 可为 score_cont / score_ltc。"""
    if not csv_path.exists():
        raise SystemExit(f"缺少 {csv_path}，先跑 22_shortcut_heads.py")
    scores = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            scores[(int(r["layer"]), int(r["head"]))] = float(r[field])
    return scores


def top_k(scores, k):
    return [h for h, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]


def build_union(water_set, land_set, k, mode, water_scores, land_scores):
    """按指定规则构造恰好 k 头的并集（候选不足时调用方已降 k）。

    mode:
        alternate  两组交替取头（w1, l1, w2, l2, …）——保证两条捷径都参与
        raw        按「在任一组中的原始分数」取最大
        rank_norm  先把每组分数换成组内排名归一化值，再取最大——消除两组尺度差异
    """
    candidates = list(dict.fromkeys(water_set + land_set))
    if mode == "alternate":
        union = []
        for i in range(k):
            for lst in (water_set, land_set):
                if i < len(lst) and lst[i] not in union:
                    union.append(lst[i])
                    if len(union) == k:
                        return union
        return union
    if mode == "raw":
        def score(h):
            return max(water_scores.get(h, -1e9), land_scores.get(h, -1e9))
    elif mode == "rank_norm":
        def norm(d):
            ranked = sorted(d.items(), key=lambda kv: -kv[1])
            n = len(ranked)
            return {h: 1.0 - i / n for i, (h, _) in enumerate(ranked)}
        wn, ln = norm(water_scores), norm(land_scores)

        def score(h):
            return max(wn.get(h, -1.0), ln.get(h, -1.0))
    else:
        raise ValueError(f"未知 union mode: {mode}")
    return sorted(candidates, key=score, reverse=True)[:k]


def evaluate(model, ds, text_embed, device, batch_size):
    rows = predict_dataset(model, ds, text_embed, device=device, batch_size=batch_size)
    return compute_metrics(rows)


def summarize(m):
    return (f"overall {m['overall_acc']:.4f} | WGA {m['wga']:.4f} | "
            + " / ".join(f"{a:.4f}" for a in m["group_acc"]))


def main():
    ap = argparse.ArgumentParser(description="六组同 k 对比（val 诊断）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="允许在 test 上评测；测试集必须只评一次（W11），默认拒绝")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--score-field", default="score_cont",
                    choices=["score_cont", "score_ltc"],
                    help="negroups 来源下的选头分数")
    ap.add_argument("--source", default="negroups", choices=["negroups", "bg", "bgo"],
                    help="negroups=负组对比；bg=TextSpan 背景方向；bgo=背景方向正交化")
    ap.add_argument("--union-modes", nargs="+", default=["alternate"],
                    choices=["alternate", "raw", "rank_norm"],
                    help="并集构造规则，可一次跑多个")
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--prompt-template", default=None,
                    help="覆盖 base.yaml 的 prompt_template，如 'A photo of a {class}'")
    ap.add_argument("--tag", default="", help="输入/输出后缀，如 laion")
    ap.add_argument("--head-means", default=None,
                    help="LAION 头均值缓存路径；默认 head_means_train_seed{seed}.npz")
    ap.add_argument("--ltc-heads", default="11,3;11,9;9,6",
                    help="LTC 对照头，格式 'l,h;l,h'; LAION 可用 '10,10;11,3;11,6'")
    ap.add_argument("--run-suffix", default="", help="run_id 后缀，用于区分 test 轮次")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit(
            "拒绝在 test 上评测：任务书要求测试集只评一次（W11）。\n"
            "确认 k 与并集规则已在 val 上冻结后，再加 --allow-test 运行。")

    t_all = time.time()
    cfg = read_config(args.config)
    if args.prompt_template:
        cfg["prompt_template"] = args.prompt_template
    suffix = f"_{args.tag}" if args.tag else ""
    batch_size = args.batch_size or cfg["batch_size"]
    score_field = "score_cont" if args.source == "negroups" else "score"
    prefix = {"negroups": "head_scores", "bg": "head_scores_bg",
              "bgo": "head_scores_bgo"}[args.source]
    run_id = (f"{datetime.now():%Y%m%d}_shortcut_sets_{args.split}"
              f"_{args.source}_{score_field}_seed{cfg['seed']}{suffix}")
    if args.run_suffix:
        run_id += f"_{args.run_suffix}"
    ltc_heads = [tuple(int(x) for x in s.split(","))
                 for s in args.ltc_heads.split(";") if s.strip()]

    log("=" * 80)
    log(f"W10 诊断：六组同 k 对比（前向 mean ablation，{args.split}）")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | ks={args.ks} | random seeds={args.random_seeds}")

    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    log(f"[1] 设备：{device}")

    if args.pretrained == "openai":
        model = open_clip.load_openai_model(
            cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
            device=str(device), precision="fp32")
    else:
        model, _, _ = open_clip.create_model_and_transforms(
            cfg["model_name"], pretrained=args.pretrained,
            device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pre = image_transform(cfg["image_size"], is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    tokenizer = open_clip.get_tokenizer(cfg["model_name"])
    text_embed, _ = build_text_embeddings(
        model, tokenizer, class_names=cfg["class_names"],
        template=cfg["prompt_template"], device=device)

    # 均值（train 统计，21 已生成）
    cache = Path(args.head_means).resolve() if args.head_means else (
        cfg["results_dir"] / "cache" / f"head_means_train_seed{cfg['seed']}{suffix}.npz")
    if not cache.exists():
        raise SystemExit(f"缺少均值缓存 {cache}，先跑 21_ablation_smoke.py")
    means = torch.from_numpy(np.load(cache)["means"])
    log(f"[2] 均值：{cache.relative_to(ROOT)} | shape={tuple(means.shape)}")

    ds = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=pre)
    log(f"[3] 评测：{len(ds)} 张（{args.split}；不碰 test）")

    ablator = HeadAblator(model.visual)
    ablator.patch()

    # 基线
    ablator.clear_ablation()
    m_base = evaluate(model, ds, text_embed, device, batch_size)
    log(f"\n[4] baseline  {summarize(m_base)}")

    water_scores = load_scores(cfg["results_dir"] / "csv" / f"{prefix}_water{suffix}.csv",
                               score_field)
    land_scores = load_scores(cfg["results_dir"] / "csv" / f"{prefix}_land{suffix}.csv",
                              score_field)
    log(f"[3b] 选头来源：{args.source} | 分数：{score_field}")

    rows_out = []
    for k_req in args.ks:
        water_set = top_k(water_scores, k_req)
        land_set = top_k(land_scores, k_req)
        candidates = list(dict.fromkeys(water_set + land_set))     # 去重保序
        k_eff = min(k_req, len(candidates))
        if k_eff < k_req:
            log(f"\n[k={k_req}] |水面∪陆地|={len(candidates)} < k，按任务书把 k 降到 {k_eff} 并重跑所有组")
            water_set = top_k(water_scores, k_eff)
            land_set = top_k(land_scores, k_eff)
            candidates = list(dict.fromkeys(water_set + land_set))

        has_ltc = len(ltc_heads) >= k_eff
        ltc_set = ltc_heads[:k_eff] if has_ltc else []

        log(f"\n[k={k_req} → k_eff={k_eff}]")
        log(f"    water={water_set}")
        log(f"    land ={land_set}")
        log(f"    ltc  ={ltc_set}" + ("" if has_ltc else "（LTC 只选出 3 头，k>3 无法同 k，跳过）"))

        groups = {
            "water": (water_set, None),
            "land": (land_set, None),
        }
        if has_ltc:
            groups["ltc"] = (ltc_set, None)
        # 随机对照：排除「水面 ∪ 陆地」候选后抽 k_eff
        pool = [h for h in ALL_HEADS if h not in set(candidates)]
        for seed in args.random_seeds:
            rng = random.Random(seed)
            groups[f"random_seed{seed}"] = (rng.sample(pool, k_eff), seed)

        def record(name, heads, seed):
            ablator.set_ablation(heads, means, op="mean")
            m = evaluate(model, ds, text_embed, device, batch_size)
            log(f"    {name:<16} k={len(heads)} | {summarize(m)}")
            rows_out.append({
                "run_id": run_id, "split": args.split,
                "k_requested": k_req, "k_eff": k_eff, "method": name,
                "heads": "|".join(f"L{l}H{h}" for l, h in heads),
                "k": len(heads), "n": m["n_total"],
                "overall": f"{m['overall_acc']:.6f}", "wga": f"{m['wga']:.6f}",
                "g0": f"{m['group_acc'][0]:.6f}", "g1": f"{m['group_acc'][1]:.6f}",
                "g2": f"{m['group_acc'][2]:.6f}", "g3": f"{m['group_acc'][3]:.6f}",
                "seed": seed if seed is not None else "",
                "note": "val 诊断；k 的最终选择与 test 评测在 W10–W11",
            })
            ablator.clear_ablation()

        for name, (heads, seed) in groups.items():
            record(name, heads, seed)
        for mode in args.union_modes:
            union = build_union(water_set, land_set, k_eff, mode,
                                water_scores, land_scores)
            log(f"    union[{mode}]={union}")
            record(f"union_{mode}", union, None)

    ablator.unpatch()

    # 随机对照均值±sd
    log("\n[5] 随机对照（同 k_eff，种子间均值±sd）")
    for k_req in args.ks:
        vals = [r for r in rows_out if r["k_requested"] == k_req
                and r["method"].startswith("random")]
        if not vals:
            continue
        accs = [float(v["overall"]) for v in vals]
        wgas = [float(v["wga"]) for v in vals]
        log(f"    k={k_req}: overall {statistics.mean(accs):.4f}±"
            f"{statistics.pstdev(accs):.4f} | WGA {statistics.mean(wgas):.4f}±"
            f"{statistics.pstdev(wgas):.4f}")

    # 落盘
    csv_path = cfg["results_dir"] / "csv" / f"shortcut_sets_{args.split}{suffix}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    old.extend(rows_out)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(old)

    log_path = cfg["logs_dir"] / f"shortcut_sets_{args.split}_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n[6] CSV → {csv_path.relative_to(ROOT)}（{len(rows_out)} 行）")
    log(f"总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 结论
    log(f"\n[7] 结论（split={args.split}；test 仅按冻结方案评一次）")
    for k_req in args.ks:
        sub = {r["method"]: r for r in rows_out if r["k_requested"] == k_req}
        if "ltc" not in sub:
            continue
        for mode in args.union_modes:
            key = f"union_{mode}"
            if key in sub:
                du = float(sub[key]["wga"]) - float(sub["ltc"]["wga"])
                do = float(sub[key]["overall"]) - float(sub["ltc"]["overall"])
                log(f"    k={k_req} union[{mode}] − LTC：WGA {du:+.4f}，overall {do:+.4f}")
    log("    注意：这里只用 val；正式对比需验证集定 k、测试集只评一次（W10–W11）。")


if __name__ == "__main__":
    main()
