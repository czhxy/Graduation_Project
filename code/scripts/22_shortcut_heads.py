# -*- coding: utf-8 -*-
"""W7–W9：两条捷径的负组头定位（水面 / 陆地分别选头）。

在 PyCharm 里：右键本文件 → Run '22_shortcut_heads'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【做什么】
    在选头 split（默认 train，与 LTC 一致）上，用 PRS 分解（src/eval/prs.py）
    把每个样本的 CLS 表示拆到 144 个头，再对两个负组分别做「对/错子集」对比：

        水面捷径负组  landbird_on_water（组 3，spurious=waterbird）
        陆地捷径负组  waterbird_on_land（组 1，spurious=landbird）

    每个头两个分数（详见 src/scoring/negroups.py）：
        score_cont = mean(diff | 判错) − mean(diff | 判对)     ← 主分数（任务书 σ）
        score_ltc  = rank-first 占比差 (w − c)                ← LTC 官方口径对照
    其中 diff = 头对「预测类」与「other 类」的 logit 贡献差；
    判错样本 other=真实类，判对样本 other=第二高类（LTC 的 get_other_label 口径）。

【输出】
    code/results/csv/head_scores_water.csv   水面捷径 144 头评分
    code/results/csv/head_scores_land.csv    陆地捷径 144 头评分
    code/results/figures/w7/head_scores_{water,land}.png   层×头热力图
    code/results/logs/shortcut_heads_<run_id>.txt

【纪律】
    - 只在 train/val 上选头；不碰 test。
    - 本脚本只输出「排序与候选集合」，k 的最终确定在验证集上做（W10）。
    - 与**同一权重**的 LTC-MA 3 头对照，仅作 sanity check：
      LAION 主线 = 官方 [(10,10),(11,3),(11,6)]；OpenAI 参照 = 本数据动态选头
      [(11,3),(11,9),(9,6)]。跨权重头编号不可比。

常用命令：
    python code/scripts/22_shortcut_heads.py --limit 256    # 冒烟
    python code/scripts/22_shortcut_heads.py               # 正式（train 全量）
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
from src.eval.zeroshot import build_text_embeddings  # noqa: E402
from src.scoring.negroups import DIRECTIONS, accumulate_scores  # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
# 每个权重的 LTC-MA 头集合；只在同一权重内对照。
LTC_HEADS_BY_WEIGHT = {
    "laion": [(10, 10), (11, 3), (11, 6)],   # 官方 pred_biased_cls_heads（主线）
    "openai": [(11, 3), (11, 9), (9, 6)],   # 本数据 OpenAI train 动态选头（参照）
}
WEIGHT_LABEL = {"laion": "LAION（主线）", "openai": "OpenAI（参照）"}
DIRECTION_CN = {"water": "水面捷径（陆鸟·水面）", "land": "陆地捷径（水鸟·陆地）"}


def resolve_weight(pretrained):
    return "laion" if "laion" in (pretrained or "").lower() else "openai"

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
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "a photo of a {class}."),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    return cfg


def plot_scores(result, out_png):
    """12×12 层×头热力图（score_cont）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    s = result["score_cont"].numpy()
    v = float(np.percentile(np.abs(s), 98)) or 1e-6
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    im = ax.imshow(s, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(result["score_cont"].shape[1]))
    ax.set_xticklabels([f"H{h}" for h in range(result["score_cont"].shape[1])], fontsize=8)
    ax.set_yticks(range(result["score_cont"].shape[0]))
    ax.set_yticklabels([f"L{i}" for i in range(result["score_cont"].shape[0])], fontsize=8)
    ax.set_xlabel("注意力头", fontsize=9)
    ax.set_ylabel("Transformer 层", fontsize=9)
    ax.set_title(f"{DIRECTION_CN[result['name']]}：逐头 spurious 对比分数\n"
                 f"NW={result['n_wrong']} / NC={result['n_correct']}",
                 fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("score = mean(diff|判错) − mean(diff|判对)", fontsize=8)

    flat = np.dstack(np.unravel_index(np.argsort(s.ravel())[::-1][:5], s.shape))[0]
    for (i, h) in flat:
        ax.text(h, i, "★", ha="center", va="center", fontsize=7, color="black")
        ax.add_patch(plt.Rectangle((h - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.2))
    fig.text(0.01, 0.01,
             "说明：PRS 逐头分解 + 负组对/错子集对比；★=top-5；色标 98 分位。\n"
             "本图只给排序，最终 k 在验证集上选（W10）；不碰 test。",
             fontsize=7.2, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, result, run_id, split, note):
    rows = []
    sc = result["score_cont"]
    sl = result["score_ltc"]
    L, H = sc.shape
    order_cont = torch.argsort(sc.flatten(), descending=True).tolist()
    order_ltc = torch.argsort(sl.flatten(), descending=True).tolist()
    rank_cont = {k: r for r, k in enumerate(order_cont, 1)}
    rank_ltc = {k: r for r, k in enumerate(order_ltc, 1)}
    for l in range(L):
        for h in range(H):
            k = l * H + h
            rows.append({
                "run_id": run_id, "split": split, "direction": result["name"],
                "group": result["group"], "spurious_class": result["spurious_class"],
                "layer": l, "head": h,
                "score_cont": f"{sc[l, h]:.6f}",
                "score_ltc": f"{sl[l, h]:.6f}",
                "mean_diff_wrong": f"{result['mean_diff_wrong'][l, h]:.6f}",
                "mean_diff_correct": f"{result['mean_diff_correct'][l, h]:.6f}",
                "count_wrong": f"{result['count_wrong'][l, h]:.6f}",
                "count_correct": f"{result['count_correct'][l, h]:.6f}",
                "rank_cont": rank_cont[k], "rank_ltc": rank_ltc[k],
                "selected_gamma": int(bool(result["selected"][l, h])),
                "gamma": f"{result['gamma']:.6f}",
                "n_wrong": result["n_wrong"], "n_correct": result["n_correct"],
                "note": note,
            })
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="两条捷径负组头定位（W7–W9）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--select-split", default="train", choices=["train", "val"],
                    help="选头 split（默认 train，与 LTC 一致）")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 张（冒烟，不写正式 CSV）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--tag", default="", help="输出后缀，如 laion")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    suffix = f"_{args.tag}" if args.tag else ""
    weight = resolve_weight(args.pretrained)
    ltc_heads = LTC_HEADS_BY_WEIGHT[weight]
    run_id = f"{datetime.now():%Y%m%d}_shortcut_heads_{args.select_split}_seed{cfg['seed']}{suffix}"

    log("=" * 80)
    log("W7–W9：两条捷径负组头定位")
    log("=" * 80)
    log(f"[0] run_id = {run_id}")
    log(f"    选头 split={args.select_split}"
        + (f"（前 {args.limit} 张）" if args.limit else "（全量）"))
    log("    负组：水面=landbird_on_water(3) / 陆地=waterbird_on_land(1)")
    log("    分数：score_cont = mean(diff|判错) − mean(diff|判对)；score_ltc = LTC 口径")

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
    text_embed, prompts = build_text_embeddings(
        model, tokenizer, class_names=cfg["class_names"],
        template=cfg["prompt_template"], device=device)
    log(f"[2] 文本提示：{prompts}（固定，与 B0 同口径）")

    ds = WaterbirdsDataset(data_root=cfg["data_root"],
                           split=args.select_split, transform=pre)
    if args.limit:
        ds = torch.utils.data.Subset(ds, list(range(min(args.limit, len(ds)))))
    log(f"[3] 数据：{len(ds)} 张（{args.select_split}）")

    t0 = time.time()
    results, meta = accumulate_scores(
        model, ds, text_embed, device=device,
        batch_size=args.batch_size, log_every=10)
    log(f"[4] 分解+评分完成：{meta['n_done']} 张 | {time.time() - t0:.1f}s | "
        f"最大闭合误差 {meta['max_close_err']:.2e}")
    if meta["max_close_err"] >= 1e-4:
        raise SystemExit("闭合误差过大，停止")

    # ---------- 5. 结果 ----------
    for name, r in results.items():
        log(f"\n[5] {DIRECTION_CN[name]}：NW={r['n_wrong']} / NC={r['n_correct']} | "
            f"γ={r['gamma']:.4f} | LTC 阈值选中 {r['n_selected']} 头")

        sc = r["score_cont"].flatten()
        order = torch.argsort(sc, descending=True)
        log(f"    连续分数 Top-15（主分数）")
        log(f"    {'排名':>4} {'层':>4} {'头':>4} {'score_cont':>11} {'score_ltc':>10}")
        for rank, k in enumerate(order[:15].tolist(), 1):
            l, h = divmod(k, r["score_cont"].shape[1])
            log(f"    {rank:>4} {l:>4} {h:>4} {r['score_cont'][l, h]:>11.5f} "
                f"{r['score_ltc'][l, h]:>10.5f}")

        log(f"    与 {WEIGHT_LABEL[weight]} LTC-MA 3 头对照（同权重 sanity check）：")
        rank_cont = {k: i for i, k in enumerate(order.tolist(), 1)}
        for (l, h) in ltc_heads:
            k = l * r["score_cont"].shape[1] + h
            log(f"      L{l}H{h}: score_cont={r['score_cont'][l, h]:.5f} "
                f"（rank {rank_cont[k]}/144，LTC 口径分数 {r['score_ltc'][l, h]:.5f}）")

    # ---------- 6. 两方向重合（k=5/10 的探索性）----------
    log("\n[6] 两方向 Top-k 重合（仅探索，k 最终在验证集定）")
    for k in (5, 10, 20):
        sets = {}
        for name, r in results.items():
            order = torch.argsort(r["score_cont"].flatten(), descending=True)[:k].tolist()
            H = r["score_cont"].shape[1]
            sets[name] = {divmod(x, H) for x in order}
        inter = sets["water"] & sets["land"]
        union = sets["water"] | sets["land"]
        jac = len(inter) / len(union) if union else 0
        log(f"    k={k:>2}: 交集 {len(inter)} / 并集 {len(union)} / Jaccard {jac:.3f}"
            + (f" | 共有 {sorted(inter)}" if inter else ""))

    if args.limit:
        log("\n[7] 冒烟运行（--limit）：不写正式 CSV/图")
    else:
        csv_dir = cfg["results_dir"] / "csv"
        csv_dir.mkdir(parents=True, exist_ok=True)
        for name, r in results.items():
            path = csv_dir / f"head_scores_{name}{suffix}.csv"
            write_csv(path, r, run_id, args.select_split,
                      "负组对/错子集对比；score_cont 为主分数；k 在验证集定")
            log(f"\n[7] CSV → {path.relative_to(ROOT)}")

        fig_dir = cfg["figures_dir"] / "w7"
        for name, r in results.items():
            png = fig_dir / f"head_scores_{name}{suffix}.png"
            plot_scores(r, png)
            log(f"    图   → {png.relative_to(ROOT)}")

    log_path = cfg["logs_dir"] / f"shortcut_heads_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 8. 一句话结论 ----------
    log("\n[8] 结论")
    for name, r in results.items():
        sc = r["score_cont"].flatten()
        k = int(torch.argmax(sc))
        l, h = divmod(k, r["score_cont"].shape[1])
        log(f"    {DIRECTION_CN[name]}：spurious 分数最高的头是 L{l}H{h}"
            f"（{sc[k]:.5f}）；LTC 阈值选中 {r['n_selected']} 头。")
    log("    下一步（W10）：在 val 上扫 k，水面/陆地/并集/LTC/随机 用同一 k、"
        "同一 mean ablation 对比；测试集仍只评一次。")


if __name__ == "__main__":
    main()
