# -*- coding: utf-8 -*-
"""W7–W9（TextSpan 路线）：按背景文本方向定位两条捷径的头。

在 PyCharm 里：右键本文件 → Run '24_background_heads'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【与 22_shortcut_heads.py 的区别】
    22 用类别 logit 的「判错 vs 判对」对比（LTC 口径），会混入类别识别头；
    本脚本用 TextSpan 的文本方向投影，只看头对「水面 / 陆地」背景概念的贡献，
    并减去前景概念方向，目标是更「纯背景」的头集合。

【输入】
    - 选头 split：train（默认，与 22 一致）
    - 背景概念：base.yaml 的 scoring.text_concepts
        water 方向 = water / water surface / lake / ocean
        land  方向 = land / grass / ground
        前景方向  = bird / waterbird / landbird / feather / wing
    - 负组：水面=landbird_on_water(3) / 陆地=waterbird_on_land(1)

【输出】
    code/results/csv/head_scores_bg_water.csv
    code/results/csv/head_scores_bg_land.csv
    code/results/figures/w7/head_scores_bg_{water,land}.png
    code/results/logs/background_heads_<run_id>.txt

【纪律】只在 train/val 选头；不碰 test；k 在验证集定（W10）。
"""
import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch

from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.scoring.background import accumulate_bg_scores, unit_mean  # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
WATER_CONCEPTS = {"water", "water surface", "lake", "ocean"}
LAND_CONCEPTS = {"land", "grass", "ground"}
DIRECTION_CN = {"water": "水面捷径（负组 landbird_on_water）",
                "land": "陆地捷径（负组 waterbird_on_land）"}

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
        "figures_dir": (base / find(r"^\s*figures_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    m = re.search(r"^\s*background:\s*\[([^\]]+)\]", text, re.MULTILINE)
    if not m:
        raise ValueError("base.yaml 找不到 scoring.text_concepts.background")
    cfg["concepts_bg"] = [s.strip() for s in m.group(1).split(",") if s.strip()]
    m = re.search(r"^\s*foreground:\s*\[([^\]]+)\]", text, re.MULTILINE)
    if not m:
        raise ValueError("base.yaml 找不到 scoring.text_concepts.foreground")
    cfg["concepts_fg"] = [s.strip() for s in m.group(1).split(",") if s.strip()]
    return cfg


def embed(model, tokenizer, concepts, device, template="a photo of {}."):
    prompts = [template.format(c) for c in concepts]
    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)
        e = model.encode_text(tokens)
        e = e / e.norm(dim=-1, keepdim=True)
    return e


def plot(score, title, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    s = score.numpy()
    v = float(np.percentile(np.abs(s), 98)) or 1e-6
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    im = ax.imshow(s, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(s.shape[1]))
    ax.set_xticklabels([f"H{h}" for h in range(s.shape[1])], fontsize=8)
    ax.set_yticks(range(s.shape[0]))
    ax.set_yticklabels([f"L{i}" for i in range(s.shape[0])], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9)
    ax.set_ylabel("Transformer 层", fontsize=9)
    ax.set_title(title, fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("score = <头贡献, 背景方向 − 前景方向>", fontsize=8)
    flat = np.dstack(np.unravel_index(np.argsort(s.ravel())[::-1][:5], s.shape))[0]
    for (i, h) in flat:
        ax.text(h, i, "★", ha="center", va="center", fontsize=7, color="black")
        ax.add_patch(plt.Rectangle((h - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.2))
    fig.text(0.01, 0.01,
             "说明：TextSpan 式背景方向评分（PRS 逐头分解）；★=top-5；色标 98 分位。\n"
             "本图只给排序，最终 k 在验证集上选（W10）；不碰 test。",
             fontsize=7.2, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, score, score_only, n, run_id, split, note):
    L, H = score.shape
    flat = score.flatten()
    order = torch.argsort(flat, descending=True).tolist()
    rank = {k: i for i, k in enumerate(order, 1)}
    rows = []
    for l in range(L):
        for h in range(H):
            k = l * H + h
            rows.append({
                "run_id": run_id, "split": split, "layer": l, "head": h,
                "score": f"{score[l, h]:.6f}",
                "score_dir_only": f"{score_only[l, h]:.6f}",
                "rank": rank[k], "n": n, "note": note,
            })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="TextSpan 式背景方向头定位（W7–W9）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--select-split", default="train", choices=["train", "val"])
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张（冒烟，不写 CSV）")
    ap.add_argument("--orthogonalize", action="store_true",
                    help="把背景方向投影到与类别方向正交的子空间（剔除类别分量）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--tag", default="", help="输出后缀，如 laion")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    tag = "orth" if args.orthogonalize else "plain"
    suffix = f"_{args.tag}" if args.tag else ""
    run_id = (f"{datetime.now():%Y%m%d}_background_heads_{args.select_split}"
              f"_{tag}_seed{cfg['seed']}{suffix}")

    log("=" * 80)
    log("TextSpan 式背景方向头定位（W7–W9）")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | split={args.select_split}"
        + (f"（前 {args.limit} 张）" if args.limit else "（全量）"))
    log(f"    背景概念：{cfg['concepts_bg']}")
    log(f"    前景概念：{cfg['concepts_fg']}")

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

    water_concepts = [c for c in cfg["concepts_bg"] if c.lower() in WATER_CONCEPTS]
    land_concepts = [c for c in cfg["concepts_bg"] if c.lower() in LAND_CONCEPTS]
    u_water = unit_mean(embed(model, tokenizer, water_concepts, device))
    u_land = unit_mean(embed(model, tokenizer, land_concepts, device))
    u_fg = unit_mean(embed(model, tokenizer, cfg["concepts_fg"], device))
    u_class = None
    if args.orthogonalize:
        e_w = embed(model, tokenizer, ["waterbird"], device)[0]
        e_l = embed(model, tokenizer, ["landbird"], device)[0]
        u_class = e_w - e_l
        log("[2b] 类别方向：normalize(waterbird − landbird)，背景方向将对其正交化")
    log(f"[2] 方向：water={water_concepts} | land={land_concepts} | 前景 {len(cfg['concepts_fg'])} 条")

    ds = WaterbirdsDataset(data_root=cfg["data_root"],
                           split=args.select_split, transform=pre)
    if args.limit:
        ds = torch.utils.data.Subset(ds, list(range(min(args.limit, len(ds)))))
    log(f"[3] 数据：{len(ds)} 张")

    t0 = time.time()
    res = accumulate_bg_scores(model, ds, u_water, u_land, u_fg,
                               device=device, batch_size=args.batch_size,
                               log_every=10, u_class=u_class)
    log(f"[4] 完成：{res['n_done']} 张 | {time.time() - t0:.1f}s | "
        f"闭合误差 {res['max_close_err']:.2e}")
    if res["max_close_err"] >= 1e-4:
        raise SystemExit("闭合误差过大，停止")

    for name in ("water", "land"):
        score = res[name]["score"]
        order = torch.argsort(score.flatten(), descending=True)
        log(f"\n[5] {DIRECTION_CN[name]} | 负组样本 {res[name]['n']}")
        log(f"    {'排名':>4} {'层':>4} {'头':>4} {'背景方向分':>12} {'仅背景方向':>12}")
        for rank, k in enumerate(order[:15].tolist(), 1):
            l, h = divmod(k, score.shape[1])
            log(f"    {rank:>4} {l:>4} {h:>4} {score[l, h]:>12.5f} "
                f"{res[name]['score_dir_only'][l, h]:>12.5f}")

    # 两方向重合
    log("\n[6] 两方向 Top-k 重合（探索）")
    for k in (5, 10):
        sets = {}
        for name in ("water", "land"):
            s = res[name]["score"].flatten()
            H = res[name]["score"].shape[1]
            sets[name] = {divmod(x, H) for x in torch.argsort(s, descending=True)[:k].tolist()}
        inter, union = sets["water"] & sets["land"], sets["water"] | sets["land"]
        log(f"    k={k:>2}: 交集 {len(inter)} / 并集 {len(union)} / "
            f"Jaccard {len(inter) / len(union):.3f}" + (f" | 共有 {sorted(inter)}" if inter else ""))

    if args.limit:
        log("\n[7] 冒烟（--limit）：不写 CSV/图")
    else:
        csv_dir = cfg["results_dir"] / "csv"
        fig_dir = cfg["figures_dir"] / "w7"
        prefix = "head_scores_bgo" if args.orthogonalize else "head_scores_bg"
        title_suffix = "（类别正交化）" if args.orthogonalize else ""
        for name in ("water", "land"):
            path = csv_dir / f"{prefix}_{name}{suffix}.csv"
            write_csv(path, res[name]["score"], res[name]["score_dir_only"],
                      res[name]["n"], run_id, args.select_split,
                      f"TextSpan 背景方向评分{title_suffix}；k 在验证集定")
            log(f"\n[7] CSV → {path.relative_to(ROOT)}")
            png = fig_dir / f"{prefix}_{name}{suffix}.png"
            plot(res[name]["score"],
                 f"{DIRECTION_CN[name]}：TextSpan 背景方向分数{title_suffix}", png)
            log(f"    图   → {png.relative_to(ROOT)}")

    log_path = cfg["logs_dir"] / f"background_heads_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    log("\n[8] 结论")
    for name in ("water", "land"):
        s = res[name]["score"].flatten()
        k = int(torch.argmax(s))
        l, h = divmod(k, res[name]["score"].shape[1])
        log(f"    {DIRECTION_CN[name]}：背景方向分最高的头是 L{l}H{h}（{s[k]:.5f}）。")
    log("    下一步：用 23_eval_shortcut_sets.py --source bg 做同 k 对比。")


if __name__ == "__main__":
    main()
