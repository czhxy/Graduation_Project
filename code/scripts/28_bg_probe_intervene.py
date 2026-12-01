# -*- coding: utf-8 -*-
"""W12：背景识别复评（对 6 组干预重算 B1 原图 / B2 去前景）。

在 PyCharm 里：右键本文件 → Run '28_bg_probe_intervene'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【复评依据】
    原基线（`13_background_probe.py` / `bg_probe.csv`）只评未干预模型：
        B1 原图 66.89%（水面 36.9% / 陆地 96.8%）
        B2 去前景 65.22%（水面 32.6% / 陆地 97.8%）
    本脚本对 6 组干预重算同一指标，回答“抑制捷径头后，模型读背景的能力
    （以及 land 偏置）如何变化”——这是 W12 的“代价”口径。

【口径】
    - 任务：water vs land 二分类，标签 = metadata 的 place；
    - 提示词固定 "a photo of water." / "a photo of land."；
    - B2：CUB 掩码把鸟区置黑；
    - 与 13 脚本完全一致，只多一层干预。

【输出】
    code/results/csv/bg_probe_intervene.csv
    code/results/figures/w12/bg_probe_intervene.png
    code/results/logs/bg_probe_intervene_<run_id>.txt

【纪律】只评 val；test 需 --allow-test（且只评一次）。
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

from src.data.masking import ForegroundRemovedDataset      # noqa: E402
from src.data.waterbirds import WaterbirdsDataset          # noqa: E402
from src.eval.zeroshot import (                            # noqa: E402
    build_text_embeddings, compute_background_metrics,
    format_background_metrics, predict_background,
)
from src.intervene import HeadAblator                      # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
CSV_DIR = ROOT / "code" / "results" / "csv"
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
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "mask_dir": (base / find(r"^\s*segmentations_dir:\s*(\S+)")).resolve(),
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "figures_dir": (base / find(r"^\s*figures_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    m = re.search(r"^\s*prompts:\s*\{([^}]+)\}", text, re.MULTILINE)
    prompts = dict(re.findall(r'(\w+):\s*"([^"]+)"', m.group(1))) if m else {}
    cfg["prompt_water"] = prompts.get("water", "a photo of water.")
    cfg["prompt_land"] = prompts.get("land", "a photo of land.")
    return cfg


def load_top(csv_path, k=2):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    rows.sort(key=lambda r: int(r["rank"]))
    return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]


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
    labels = {"baseline": "baseline", "water": "水面", "land": "陆地",
              "union": "并集", "ltc": "LTC(MA)", "random_seed0": "随机0",
              "random_seed1": "随机1", "random_seed2": "随机2"}
    colors = {"baseline": "#9ca3af", "water": "#e07b39", "land": "#7b5ea7",
              "union": "#c0392b", "ltc": "#2f5597"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    for ri, set_name in enumerate(("B1 原图", "B2 去前景")):
        for ci, metric in enumerate(("bg_acc", "pred_water_rate")):
            ax = axes[ri, ci]
            vals = []
            for m in methods:
                hit = [r for r in rows if r["method"] == m and r["set_name"] == set_name]
                vals.append(float(hit[0][metric]) if hit else 0.0)
            xs = np.arange(len(methods))
            ax.bar(xs, vals, width=0.72,
                   color=[colors.get(m, "#6b7280") for m in methods])
            ax.set_xticks(xs)
            ax.set_xticklabels([labels.get(m, m) for m in methods],
                               rotation=30, ha="right", fontsize=8)
            ax.set_ylim(0, 1.0)
            ax.grid(axis="y", alpha=0.25)
            if metric == "bg_acc":
                ax.axhline(0.5, color="#6b7280", ls="--", lw=1)
                ax.set_ylabel("背景识别准确率", fontsize=9)
                ax.set_title(f"{set_name} · bg_acc", fontsize=10)
            else:
                ax.set_ylabel("预测为水面的比例", fontsize=9)
                ax.set_title(f"{set_name} · pred_water_rate", fontsize=10)
    fig.suptitle("W12：6 组干预的背景识别复评（val）", fontsize=13)
    fig.text(0.01, 0.01,
             "B1 原图 / B2 去前景（CUB 掩码去鸟）；虚线=随机 50%。k=2，union 与 LTC 同集合。"
             "来源：bg_probe_intervene.csv",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="W12 背景识别复评（6 组干预）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--tag", default="", help="输入/输出后缀，如 laion")
    ap.add_argument("--head-means", default=None, help="LAION 头均值缓存路径")
    ap.add_argument("--ltc-heads", default="",
                    help="LTC 头，格式 '10,10;11,3;11,6'；默认按 --pretrained 自动选")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("测试集背景识别只评一次（W12）；确认后加 --allow-test")

    t_all = time.time()
    cfg = read_config(args.config)
    suffix = f"_{args.tag}" if args.tag else ""
    ltc_heads = resolve_ltc_heads(args.pretrained, args.ltc_heads)
    run_id = (f"{datetime.now():%Y%m%d}_bg_probe_intervene_{args.split}"
              f"_k{args.k}_seed{cfg['seed']}{suffix}")

    log("=" * 80)
    log("W12：背景识别复评（B1 原图 / B2 去前景，6 组干预）")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | split={args.split} | k={args.k}")
    log(f"    提示：water={cfg['prompt_water']!r} | land={cfg['prompt_land']!r}")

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
    torch.cuda.empty_cache()

    tokenizer = open_clip.get_tokenizer(cfg["model_name"])
    bg_embed, prompts = build_text_embeddings(
        model, tokenizer, device=device,
        prompts=[cfg["prompt_water"], cfg["prompt_land"]])
    pre = image_transform(cfg["image_size"], is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    log(f"[1] 模型 {cfg['model_name']} | 背景文本向量 {prompts} → {tuple(bg_embed.shape)}")

    ds_b1 = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=pre)
    base = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=None)
    ds_b2 = ForegroundRemovedDataset(base, mask_dir=cfg["mask_dir"],
                                     transform=pre, fill="black")
    log(f"[2] 样本：B1/B2 各 {len(ds_b1)} 张（{args.split}）")

    cache = Path(args.head_means).resolve() if args.head_means else (
        cfg["results_dir"] / "cache" / f"head_means_train_seed{cfg['seed']}{suffix}.npz")
    if not cache.exists():
        raise SystemExit(f"缺少均值缓存 {cache}，先跑 21_ablation_smoke.py")
    means = torch.from_numpy(np.load(cache)["means"])

    water = load_top(CSV_DIR / f"head_scores_bg_water{suffix}.csv", args.k)
    land = load_top(CSV_DIR / f"head_scores_bg_land{suffix}.csv", args.k)
    union = []
    for i in range(args.k):
        for lst in (water, land):
            if i < len(lst) and lst[i] not in union:
                union.append(lst[i])
    union = union[:args.k]
    ltc = ltc_heads[:args.k]
    groups = {"baseline": [], "water": water, "land": land,
              "union": union, "ltc": ltc}
    pool = [h for h in ALL_HEADS if h not in set(water + land)]
    for seed in args.random_seeds:
        groups[f"random_seed{seed}"] = random.Random(seed).sample(pool, args.k)

    log("[3] 头集合：")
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
        for set_name, ds in (("B1 原图", ds_b1), ("B2 去前景", ds_b2)):
            # batch=1：本机系统内存紧张时（WDDM 提交失败）只有 batch=1 能稳定通过；
            # 若内存充足可把这里改回 cfg["batch_size"] 提速。
            preds = predict_background(model, ds, bg_embed, device=device, batch_size=1)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            m = compute_background_metrics(preds)
            log(f"\n[{name}] {set_name}")
            log(format_background_metrics(m))
            rows_out.append({
                "run_id": run_id, "split": args.split, "set_name": set_name,
                "method": name,
                "heads": "|".join(f"L{l}H{h}" for l, h in heads) if heads else "—",
                "k": len(heads), "n": m["n"],
                "n_water_bg": m["n_water_bg"], "n_land_bg": m["n_land_bg"],
                "bg_acc": f"{m['bg_acc']:.6f}",
                "acc_water_bg": f"{m['acc_water_bg']:.6f}",
                "acc_land_bg": f"{m['acc_land_bg']:.6f}",
                "pred_water_rate": f"{m['pred_water_rate']:.6f}",
                "note": "W12 背景识别复评；与 bg_probe.csv 同口径，只多干预",
            })
        ablator.clear_ablation()
    ablator.unpatch()

    # 与原基线对照
    log("\n[4] 与原基线（bg_probe.csv，无干预）对照")
    orig_path = CSV_DIR / "bg_probe.csv"
    orig = {}
    if orig_path.exists():
        with open(orig_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] == args.split and r["set"] in ("original", "foreground_removed") \
                        and (not args.tag or args.tag in r.get("run_id", "")):
                    orig["B1 原图" if r["set"] == "original" else "B2 去前景"] = r
    for r in rows_out:
        if r["method"] != "baseline":
            continue
        o = orig.get(r["set_name"])
        if o and o["bg_acc"]:
            log(f"    {r['set_name']}: 复评 bg_acc={r['bg_acc']} / 原基线={float(o['bg_acc']):.6f} "
                f"| 差={float(r['bg_acc']) - float(o['bg_acc']):+.2e}")

    csv_path = CSV_DIR / f"bg_probe_intervene{suffix}.csv"
    old = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    old.extend(rows_out)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(old)
    log(f"\n[5] CSV → {csv_path.relative_to(ROOT)}（{len(rows_out)} 行）")

    png = cfg["figures_dir"] / "w12" / f"bg_probe_intervene{suffix}.png"
    plot(rows_out, png)
    log(f"    图   → {png.relative_to(ROOT)}")

    log_path = cfg["logs_dir"] / f"bg_probe_intervene_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log("\n[6] 结论（复评）")
    for set_name in ("B1 原图", "B2 去前景"):
        base = next(r for r in rows_out if r["method"] == "baseline"
                    and r["set_name"] == set_name)
        log(f"    {set_name}: baseline bg_acc={float(base['bg_acc']):.4f}、"
            f"预测水面 {float(base['pred_water_rate']):.3f}")
        for r in rows_out:
            if r["set_name"] != set_name or r["method"] == "baseline":
                continue
            log(f"      {r['method']:<14} bg_acc={float(r['bg_acc']):.4f} "
                f"（{float(r['bg_acc']) - float(base['bg_acc']):+.4f}） "
                f"预测水面={float(r['pred_water_rate']):.3f}")


if __name__ == "__main__":
    main()
