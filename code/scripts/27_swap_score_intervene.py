# -*- coding: utf-8 -*-
"""W12：换景分数复评（对 6 组干预分别重算 Δ_margin 与翻转率）。

在 PyCharm 里：右键本文件 → Run '27_swap_score_intervene'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【复评依据】
    原评分（`16_swap_score.py` / `swap_score.csv`）只评**未干预**模型：
        Δ_d      = mean[margin_y(原图) − margin_y(换景图)]
        翻转率    = 换景后被判成「背景一致类别」的比例
        margin_y = s_y − s_¬y（y = 源图真实类别）
    它回答“模型有多依赖背景”；但不能回答“抑制捷径头后，背景依赖是否下降”。
    W12 要求对 6 组干预重算同一指标——只换“是否干预”，其余
    （换景图、prompt、预处理、公式）完全不变。

【评分过程】
    1. 冻结 CLIP ViT-B/16，加载 train 均值（21 已缓存）；
    2. 对每组头集合用 HeadAblator 做前向 mean ablation；
    3. 对同一批原图 / 换景图分别打两类分数；
    4. 按上面公式逐样本算 margin、Δ、翻转率，汇总到方向级。

【对照与验证】
    - baseline 行必须与 `swap_score.csv` 的 val 行一致（复评链路正确性检查）；
    - 组集合：water / land / union / LTC / random（k=2，与已冻结方案一致）；
    - 注意 k=2 时 union 与 LTC 是同一集合 {L11H3, L11H9}，结果会相同。

【输出】
    code/results/csv/swap_score_intervene.csv
    code/results/figures/w12/swap_score_intervene.png
    code/results/logs/swap_score_intervene_<run_id>.txt

【纪律】换景样本只用于评测；只评 val；test 需 --allow-test 且只评一次。
"""
import argparse
import csv
import random
import re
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

from src.eval.zeroshot import build_text_embeddings, score_image_paths  # noqa: E402
from src.intervene import HeadAblator                                    # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
QC_CSV = ROOT / "code" / "results" / "csv" / "swap_qc.csv"
CSV_DIR = ROOT / "code" / "results" / "csv"
BG_CLASS = {"to_water": 1, "to_land": 0}       # 背景一致类别
LTC_HEADS_BY_WEIGHT = {
    "laion": [(10, 10), (11, 3), (11, 6)],   # 论文主线：官方 pred_biased_cls_heads
    "openai": [(11, 3), (11, 9), (9, 6)],   # 参照：OpenAI 动态选头
}
ALL_HEADS = [(l, h) for l in range(12) for h in range(12)]


def resolve_ltc_heads(pretrained, override):
    if override:
        return [tuple(int(x) for x in s.split(","))
                for s in override.split(";") if s.strip()]
    return LTC_HEADS_BY_WEIGHT["laion" if "laion" in (pretrained or "").lower() else "openai"]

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
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "figures_dir": (base / find(r"^\s*figures_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "a photo of a {class}."),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    return cfg


def load_qc(split):
    with open(QC_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == split and r["pass"] == "1"]
    if not rows:
        raise SystemExit(f"swap_qc.csv 里没有 split={split} 且 pass=1 的记录")
    return rows


def load_top(csv_path, k=2):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    rows.sort(key=lambda r: int(r["rank"]))
    return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]


def score_direction(rows, orig_paths, swap_paths, model, text_embed, transform, device, bs):
    s_orig = score_image_paths(model, orig_paths, text_embed, transform, device, bs)
    s_swap = score_image_paths(model, swap_paths, text_embed, transform, device, bs)
    direction = rows[0]["direction"]
    bg_cls = BG_CLASS[direction]

    deltas, flips, m_orig, m_swap, orig_ok, swap_ok = [], [], [], [], 0, 0
    n_orig_correct = n_flip_correct = 0
    for r, (sl_o, sw_o), (sl_s, sw_s) in zip(rows, s_orig, s_swap):
        y = 1 if r["source_group"].startswith("waterbird") else 0
        mo = (sw_o - sl_o) if y == 1 else (sl_o - sw_o)
        ms = (sw_s - sl_s) if y == 1 else (sl_s - sw_s)
        deltas.append(mo - ms)
        m_orig.append(mo)
        m_swap.append(ms)
        pred_o = int(sw_o > sl_o)
        pred_s = int(sw_s > sl_s)
        flips.append(int(pred_s == bg_cls))
        orig_ok += int(pred_o == y)
        swap_ok += int(pred_s == y)
        if pred_o == y:
            n_orig_correct += 1
            n_flip_correct += int(pred_s == bg_cls)
    n = len(rows)
    return {
        "direction": direction, "n": n,
        "delta_margin": sum(deltas) / n,
        "flip_rate": sum(flips) / n,
        "orig_acc": orig_ok / n, "swap_acc": swap_ok / n,
        "mean_margin_original": sum(m_orig) / n,
        "mean_margin_swap": sum(m_swap) / n,
        "flip_rate_orig_correct": (n_flip_correct / n_orig_correct
                                   if n_orig_correct else float("nan")),
        "n_orig_correct": n_orig_correct,
    }


def plot(rows, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    colors = {"baseline": "#9ca3af", "water": "#e07b39", "land": "#7b5ea7",
              "union": "#c0392b", "ltc": "#2f5597",
              "random_seed0": "#6b7280", "random_seed1": "#6b7280",
              "random_seed2": "#6b7280"}
    labels = {"baseline": "baseline", "water": "水面", "land": "陆地",
              "union": "并集", "ltc": "LTC", "random_seed0": "随机0",
              "random_seed1": "随机1", "random_seed2": "随机2"}
    dirs = ["to_water", "to_land"]
    metrics = [("delta_margin", "Δ_margin（越大=换景掉分越多）"),
               ("flip_rate", "翻转率（判成背景一致类别）")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for ri, direction in enumerate(dirs):
        for ci, (metric, title) in enumerate(metrics):
            ax = axes[ri, ci]
            vals = []
            for m in methods:
                hit = [r for r in rows if r["method"] == m and r["direction"] == direction]
                vals.append(float(hit[0][metric]) if hit else 0.0)
            xs = np.arange(len(methods))
            ax.bar(xs, vals, width=0.72,
                   color=[colors.get(m, "#6b7280") for m in methods])
            ax.set_xticks(xs)
            ax.set_xticklabels([labels.get(m, m) for m in methods],
                               rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{direction} · {title}", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            if metric == "delta_margin":
                ax.set_ylabel("Δ_margin", fontsize=9)
            else:
                ax.set_ylabel("翻转率", fontsize=9)
            ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
    fig.suptitle("W12：6 组干预的换景分数复评（val，k=2）", fontsize=13)
    fig.text(0.01, 0.01,
             "k=2 时 union 与 LTC 为同一集合 {L11H3,L11H9}；随机组为 3 个种子。"
             "来源：swap_score_intervene.csv",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="W12 换景分数复评（6 组干预）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--prompt-template", default=None,
                    help="覆盖 base.yaml 的 prompt_template")
    ap.add_argument("--tag", default="", help="输入/输出后缀，如 laion")
    ap.add_argument("--head-means", default=None, help="LAION 头均值缓存路径")
    ap.add_argument("--ltc-heads", default="",
                    help="LTC 头，格式 '10,10;11,3;11,6'；默认按 --pretrained 自动选")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("测试集换景只评一次（W12）；确认后加 --allow-test")

    t_all = time.time()
    cfg = read_config(args.config)
    if args.prompt_template:
        cfg["prompt_template"] = args.prompt_template
    suffix = f"_{args.tag}" if args.tag else ""
    ltc_heads = resolve_ltc_heads(args.pretrained, args.ltc_heads)
    run_id = (f"{datetime.now():%Y%m%d}_swap_intervene_{args.split}"
              f"_k{args.k}_seed{cfg['seed']}{suffix}")

    log("=" * 80)
    log("W12：换景分数复评（对 6 组干预重算 Δ_margin 与翻转率）")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | split={args.split} | k={args.k}")
    log("    公式：Δ = mean[margin_y(原图) − margin_y(换景图)]；"
        "翻转率 = 换景后判成背景一致类别的比例")

    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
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

    tokenizer = open_clip.get_tokenizer(cfg["model_name"])
    text_embed, prompts = build_text_embeddings(
        model, tokenizer, class_names=cfg["class_names"],
        template=cfg["prompt_template"], device=device)
    transform = image_transform(224, is_train=False,
                                mean=open_clip.OPENAI_DATASET_MEAN,
                                std=open_clip.OPENAI_DATASET_STD)
    log(f"[1] 模型 {cfg['model_name']} | 提示：{prompts} | 设备 {device}")

    cache = Path(args.head_means).resolve() if args.head_means else (
        cfg["results_dir"] / "cache" / f"head_means_train_seed{cfg['seed']}{suffix}.npz")
    if not cache.exists():
        raise SystemExit(f"缺少均值缓存 {cache}，先跑 21_ablation_smoke.py")
    means = torch.from_numpy(np.load(cache)["means"])
    log(f"[2] 均值：{cache.relative_to(ROOT)} | shape={tuple(means.shape)}")

    qc = load_qc(args.split)
    log(f"[3] 换景样本：{len(qc)} 条（pass=1）")

    water = load_top(CSV_DIR / f"head_scores_bg_water{suffix}.csv", args.k)
    land = load_top(CSV_DIR / f"head_scores_bg_land{suffix}.csv", args.k)
    union = []
    for i in range(args.k):
        for lst in (water, land):
            if i < len(lst) and lst[i] not in union:
                union.append(lst[i])
    union = union[:args.k]
    ltc = ltc_heads[:args.k]

    groups = {
        "baseline": [],
        "water": water,
        "land": land,
        "union": union,
        "ltc": ltc,
    }
    pool = [h for h in ALL_HEADS if h not in set(water + land)]
    for seed in args.random_seeds:
        rng = random.Random(seed)
        groups[f"random_seed{seed}"] = rng.sample(pool, args.k)

    log("[4] 头集合：")
    for name, heads in groups.items():
        log(f"    {name:<14} {heads if heads else '—'}")

    ablator = HeadAblator(model.visual)
    ablator.patch()

    rows_out = []
    for name, heads in groups.items():
        if heads:
            ablator.set_ablation(heads, means, op="mean")
        else:
            ablator.clear_ablation()
        for direction in ("to_water", "to_land"):
            sub = [r for r in qc if r["direction"] == direction]
            orig_paths = [ROOT / "data" / "raw" / "waterbirds" / r["source_img_filename"]
                          for r in sub]
            swap_paths = [ROOT / r["out_path"] for r in sub]
            res = score_direction(sub, orig_paths, swap_paths, model, text_embed,
                                  transform, device, cfg["batch_size"])
            log(f"\n[{name}] {direction}  n={res['n']}")
            log(f"    Δ_margin={res['delta_margin']:+.4f} | 翻转率={res['flip_rate']:.4f} "
                f"| 原图 acc={res['orig_acc']:.4f} → 换景 acc={res['swap_acc']:.4f} "
                f"| 原图判对中翻转={res['flip_rate_orig_correct']:.4f}")
            rows_out.append({
                "run_id": run_id, "split": args.split, "method": name,
                "heads": "|".join(f"L{l}H{h}" for l, h in heads) if heads else "—",
                "k": len(heads), "direction": direction, "n": res["n"],
                "delta_margin": f"{res['delta_margin']:.6f}",
                "flip_rate": f"{res['flip_rate']:.6f}",
                "orig_acc": f"{res['orig_acc']:.6f}",
                "swap_acc": f"{res['swap_acc']:.6f}",
                "flip_rate_orig_correct": f"{res['flip_rate_orig_correct']:.6f}",
                "mean_margin_original": f"{res['mean_margin_original']:.6f}",
                "mean_margin_swap": f"{res['mean_margin_swap']:.6f}",
                "note": "W12 复评；换景只评测；与 swap_score.csv 原评分同公式",
            })
        ablator.clear_ablation()
    ablator.unpatch()

    # ---------- 与原评分对照 ----------
    log(f"\n[5] 与原评分（swap_score{suffix}.csv，无干预）对照")
    orig_path = CSV_DIR / f"swap_score{suffix}.csv"
    orig = {}
    if orig_path.exists():
        with open(orig_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == args.split:
                    orig[r["direction"]] = r
    for r in rows_out:
        if r["method"] != "baseline":
            continue
        o = orig.get(r["direction"])
        if o:
            log(f"    {r['direction']}: 复评 Δ={r['delta_margin']} / 翻转={r['flip_rate']} | "
                f"原评分 Δ={float(o['delta_margin']):.6f} / 翻转={float(o['flip_rate']):.4f} "
                f"| Δ差={float(r['delta_margin']) - float(o['delta_margin']):+.2e}")

    csv_path = CSV_DIR / f"swap_score_intervene{suffix}.csv"
    old = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    old.extend(rows_out)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(old)
    log(f"\n[6] CSV → {csv_path.relative_to(ROOT)}（{len(rows_out)} 行）")

    png = cfg["figures_dir"] / "w12" / "swap_score_intervene.png"
    plot(rows_out, png)
    log(f"    图   → {png.relative_to(ROOT)}")

    log_path = cfg["logs_dir"] / f"swap_score_intervene_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 结论 ----------
    log("\n[7] 结论（复评）")
    for direction in ("to_water", "to_land"):
        base = next(r for r in rows_out if r["method"] == "baseline"
                    and r["direction"] == direction)
        log(f"    {direction}: baseline Δ={float(base['delta_margin']):+.4f}、"
            f"翻转={float(base['flip_rate']):.3f}")
        for r in rows_out:
            if r["direction"] != direction or r["method"] == "baseline":
                continue
            log(f"      {r['method']:<14} Δ={float(r['delta_margin']):+.4f} "
                f"（{float(r['delta_margin']) - float(base['delta_margin']):+.4f}） "
                f"翻转={float(r['flip_rate']):.3f} "
                f"（{float(r['flip_rate']) - float(base['flip_rate']):+.3f}）")
    log("    解读：Δ 与翻转率下降 = 抑制后对背景的依赖减弱；"
        "若原图/换景准确率同时下降，说明是“代价”，需与 WGA 收益一起报。")


if __name__ == "__main__":
    main()
