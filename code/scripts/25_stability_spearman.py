# -*- coding: utf-8 -*-
"""W8-3：选头排序的稳定性（换样本重算，Spearman）。

在 PyCharm 里：右键本文件 → Run '25_stability_spearman'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【做什么】
    头排序如果换个样本集就大变，说明“选头靠运气”。本脚本在 train 上做 R 次
    分层重采样（每折按四组比例抽 frac），重新计算水面/陆地的背景方向分数，
    与全量排序比较：
        rho_vs_full : 144 头分数排名的 Spearman 相关
        top-k 重合  : 重采样 top-k 与全量 top-k 的交集大小（k=3/5/10）

【前置】
    `24_background_heads.py` 已生成 head_scores_bg_{water,land}.csv（train 全量），
    本脚本用它的分数作为“全量基准排序”。

【输出】
    code/results/csv/stability_spearman.csv
    code/results/logs/stability_<run_id>.txt

常用命令：
    python code/scripts/25_stability_spearman.py                 # 默认 R=5, frac=0.8
    python code/scripts/25_stability_spearman.py --repeats 10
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

from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.scoring.background import accumulate_bg_scores, unit_mean  # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
WATER_CONCEPTS = {"water", "water surface", "lake", "ocean"}
LAND_CONCEPTS = {"land", "grass", "ground"}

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
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    m = re.search(r"^\s*background:\s*\[([^\]]+)\]", text, re.MULTILINE)
    cfg["concepts_bg"] = [s.strip() for s in m.group(1).split(",")] if m else []
    m = re.search(r"^\s*foreground:\s*\[([^\]]+)\]", text, re.MULTILINE)
    cfg["concepts_fg"] = [s.strip() for s in m.group(1).split(",")] if m else []
    return cfg


def embed(model, tokenizer, concepts, device):
    with torch.no_grad():
        e = model.encode_text(tokenizer([f"a photo of {c}." for c in concepts]).to(device))
        return e / e.norm(dim=-1, keepdim=True)


def load_full_scores(path):
    """读 24 输出的 (L,H) 分数矩阵。"""
    if not path.exists():
        raise SystemExit(f"缺少 {path}，先跑 24_background_heads.py")
    scores = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            scores[(int(r["layer"]), int(r["head"]))] = float(r["score"])
    L = max(l for l, _ in scores) + 1
    H = max(h for _, h in scores) + 1
    mat = torch.zeros(L, H)
    for (l, h), v in scores.items():
        mat[l, h] = v
    return mat


def average_rank(x):
    """平均秩（处理并列）。x: 1D numpy。"""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = average_rank(a), average_rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def topk_overlap(full, sample, k):
    H = full.shape[1]
    a = set(divmod(int(i), H) for i in torch.argsort(full.flatten(), descending=True)[:k].tolist())
    b = set(divmod(int(i), H) for i in torch.argsort(sample.flatten(), descending=True)[:k].tolist())
    return len(a & b)


def stratified_subsample(ds, frac, rng):
    """按四组比例抽 frac。ds 是底层 WaterbirdsDataset。"""
    by_group = {g: [] for g in range(4)}
    for i, r in enumerate(ds.rows):
        by_group[r["group"]].append(i)
    idx = []
    for g, xs in by_group.items():
        n = max(1, int(round(len(xs) * frac)))
        pick = rng.sample(xs, min(n, len(xs)))
        idx.extend(pick)
    return sorted(idx)


def main():
    ap = argparse.ArgumentParser(description="选头排序稳定性（Spearman）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--source", default="bg", choices=["bg", "bgo"])
    ap.add_argument("--select-split", default="train", choices=["train", "val"])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--tag", default="", help="输出后缀，如 laion")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    suffix = f"_{args.tag}" if args.tag else ""
    run_id = (f"{datetime.now():%Y%m%d}_stability_{args.source}_{args.select_split}"
              f"_R{args.repeats}_f{args.frac:g}_seed{cfg['seed']}{suffix}")

    log("=" * 80)
    log("W8-3：选头排序稳定性（重采样 + Spearman）")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | source={args.source} | split={args.select_split}")
    log(f"    重采样 {args.repeats} 次 × {args.frac:.0%}（按四组比例分层）")

    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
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

    u_water = unit_mean(embed(model, tokenizer,
                              [c for c in cfg["concepts_bg"] if c.lower() in WATER_CONCEPTS], device))
    u_land = unit_mean(embed(model, tokenizer,
                             [c for c in cfg["concepts_bg"] if c.lower() in LAND_CONCEPTS], device))
    u_fg = unit_mean(embed(model, tokenizer, cfg["concepts_fg"], device))
    u_class = None
    if args.source == "bgo":
        e_w = embed(model, tokenizer, ["waterbird"], device)[0]
        e_l = embed(model, tokenizer, ["landbird"], device)[0]
        u_class = e_w - e_l

    prefix = "head_scores_bgo" if args.source == "bgo" else "head_scores_bg"
    full = {
        "water": load_full_scores(cfg["results_dir"] / "csv" / f"{prefix}_water.csv"),
        "land": load_full_scores(cfg["results_dir"] / "csv" / f"{prefix}_land.csv"),
    }
    log(f"[2] 全量基准：{prefix}_*.csv（train 全量）")

    ds = WaterbirdsDataset(data_root=cfg["data_root"], split=args.select_split, transform=pre)
    ds_plain = WaterbirdsDataset(data_root=cfg["data_root"], split=args.select_split, transform=None)
    log(f"[3] 数据：{len(ds)} 张（{args.select_split}）")

    rows = []
    rng_master = np.random.RandomState(cfg["seed"])
    for rep in range(args.repeats):
        rng = random.Random(int(rng_master.randint(0, 2**31 - 1)))
        idx = stratified_subsample(ds_plain, args.frac, rng)
        subset = torch.utils.data.Subset(ds, idx)
        res = accumulate_bg_scores(model, subset, u_water, u_land, u_fg,
                                   device=device, batch_size=args.batch_size,
                                   u_class=u_class)
        log(f"\n[4] repeat {rep + 1}/{args.repeats}：n={len(idx)} | "
            f"闭合误差 {res['max_close_err']:.1e}")
        for name in ("water", "land"):
            s = res[name]["score"]
            rho = spearman(full[name].flatten().numpy(), s.flatten().numpy())
            ov = {k: topk_overlap(full[name], s, k) for k in (3, 5, 10)}
            log(f"    {name:<5} rho_vs_full={rho:+.3f} | top3={ov[3]}/3 "
                f"top5={ov[5]}/5 top10={ov[10]}/10")
            rows.append({
                "run_id": run_id, "source": args.source, "split": args.select_split,
                "direction": name, "repeat": rep + 1, "n_samples": len(idx),
                "spearman_vs_full": f"{rho:.4f}",
                "top3_overlap": ov[3], "top5_overlap": ov[5], "top10_overlap": ov[10],
                "note": "重采样选头；rho 越接近 1 越稳定",
            })

    # 汇总
    log("\n[5] 汇总（mean ± sd）")
    for name in ("water", "land"):
        vals = [float(r["spearman_vs_full"]) for r in rows if r["direction"] == name]
        t5 = [r["top5_overlap"] for r in rows if r["direction"] == name]
        log(f"    {name:<5} rho={np.mean(vals):+.3f}±{np.std(vals):.3f} | "
            f"top5 重合={np.mean(t5):.1f}/5")

    csv_path = cfg["results_dir"] / "csv" / f"stability_spearman{suffix}.csv"
    old = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("run_id") != run_id]
    old.extend(rows)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(old)

    log_path = cfg["logs_dir"] / f"stability_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n[6] CSV → {csv_path.relative_to(ROOT)}（{len(rows)} 行）")
    log(f"总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log("\n[7] 结论")
    for name in ("water", "land"):
        vals = [float(r["spearman_vs_full"]) for r in rows if r["direction"] == name]
        log(f"    {name}: 重采样排序 Spearman = {np.mean(vals):+.3f}"
            + ("（稳定，可用于选头）" if np.mean(vals) >= 0.7 else
               "（偏不稳定，需更多样本或更强的评分）"))


if __name__ == "__main__":
    main()
