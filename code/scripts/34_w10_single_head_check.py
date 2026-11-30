# -*- coding: utf-8 -*-
"""W10 / S62：单头 / 小组体检（1、3、10 个头）。

在 PyCharm 里：右键本文件 → Run '34_w10_single_head_check'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【要做什么】
    对水面 / 陆地各取 top-1、top-3、top-10，另加 LTC top-3，做 mean ablation，
    在 val 上记录：
        - 总体 / 四组 / WGA；
        - margin 的平均绝对变化（相对 baseline，反映 logits 变化量）；
        - 换景两方向的 Δ_margin 与翻转率变化。
    重点核对“方向对不对”：抑制水面组后，`landbird_on_water`（to_water）方向的
    换景 Δ 应变小（捷径被削弱），而不是随机波动。

【输出】code/results/logs/single_head_check.txt

【内存】本机系统内存紧张时用 batch=8；若 OOM 改 --batch-size 1。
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

import numpy as np
import torch

from src.data.waterbirds import WaterbirdsDataset              # noqa: E402
from src.eval.zeroshot import (                                # noqa: E402
    build_text_embeddings, compute_metrics, format_metrics,
    predict_dataset, score_image_paths,
)
from src.intervene import HeadAblator                          # noqa: E402
from src.intervene.select_heads import top_k                   # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
CSV_DIR = ROOT / "code" / "results" / "csv"
QC_CSV = CSV_DIR / "swap_qc.csv"
BG_CLASS = {"to_water": 1, "to_land": 0}

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def read_config(path):
    text = Path(path).read_text(encoding="utf-8")

    def find(p, d=None):
        m = re.search(p, text, re.MULTILINE)
        return m.group(1).strip() if m else d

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
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "a photo of a {class}."),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    return cfg


def load_scores(path):
    with open(CSV_DIR / path, newline="", encoding="utf-8") as f:
        return {(int(r["layer"]), int(r["head"])): float(r["score"])
                for r in csv.DictReader(f)}


def margin_of(rows):
    return np.array([float(r["margin"]) for r in rows])


def swap_metrics(rows, model, text_embed, transform, device, bs):
    """对一组换景记录算两方向 Δ 与翻转率。"""
    out = {}
    for direction in ("to_water", "to_land"):
        sub = [r for r in rows if r["direction"] == direction]
        if not sub:
            continue
        orig_paths = [ROOT / "data" / "raw" / "waterbirds" / r["source_img_filename"]
                      for r in sub]
        swap_paths = [ROOT / r["out_path"] for r in sub]
        so = score_image_paths(model, orig_paths, text_embed, transform, device, bs)
        ss = score_image_paths(model, swap_paths, text_embed, transform, device, bs)
        deltas, flips = [], []
        for r, (sl_o, sw_o), (sl_s, sw_s) in zip(sub, so, ss):
            y = 1 if r["source_group"].startswith("waterbird") else 0
            mo = (sw_o - sl_o) if y == 1 else (sl_o - sw_o)
            ms = (sw_s - sl_s) if y == 1 else (sl_s - sw_s)
            deltas.append(mo - ms)
            pred_s = int(sw_s > sl_s)
            flips.append(int(pred_s == BG_CLASS[direction]))
        out[direction] = (sum(deltas) / len(deltas), sum(flips) / len(flips))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    run_id = f"{datetime.now():%Y%m%d}_single_head_check_seed{cfg['seed']}"

    log("=" * 78)
    log("W10 / S62：单头 / 小组体检")
    log("=" * 78)
    log(f"[0] run_id = {run_id} | batch={args.batch_size}")

    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    model = open_clip.load_openai_model(
        cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
        device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tokenizer = open_clip.get_tokenizer(cfg["model_name"])
    text_embed, prompts = build_text_embeddings(
        model, tokenizer, class_names=cfg["class_names"],
        template=cfg["prompt_template"], device=device)
    transform = image_transform(cfg["image_size"], is_train=False,
                                mean=open_clip.OPENAI_DATASET_MEAN,
                                std=open_clip.OPENAI_DATASET_STD)
    log(f"[1] 模型 {cfg['model_name']} | 提示 {prompts}")

    cache = cfg["results_dir"] / "cache" / f"head_means_train_seed{cfg['seed']}.npz"
    means = torch.from_numpy(np.load(cache)["means"])
    ds = WaterbirdsDataset(data_root=cfg["data_root"], split="val", transform=transform)
    qc = [r for r in csv.DictReader(open(QC_CSV, encoding="utf-8"))
          if r["split"] == "val" and r["pass"] == "1"]
    log(f"[2] val {len(ds)} 张；换景 {len(qc)} 条")

    water = load_scores("head_scores_bg_water.csv")
    land = load_scores("head_scores_bg_land.csv")
    ltc_heads = [(11, 3), (11, 9), (9, 6)]

    groups = [("baseline", [])]
    for k in (1, 3, 10):
        groups.append((f"water_top{k}", top_k(water, k)))
        groups.append((f"land_top{k}", top_k(land, k)))
    groups.append(("ltc_top3", ltc_heads[:3]))

    ablator = HeadAblator(model.visual)
    ablator.patch()
    base_rows = None
    base_margin = None
    for name, heads in groups:
        if heads:
            ablator.set_ablation(heads, means, op="mean")
        else:
            ablator.clear_ablation()
        rows = predict_dataset(model, ds, text_embed, device=device,
                               batch_size=args.batch_size)
        m = compute_metrics(rows)
        sw = swap_metrics(qc, model, text_embed, transform, device, args.batch_size)
        if name == "baseline":
            base_rows, base_margin = rows, margin_of(rows)
            log(f"\n[{name}] {format_metrics(m)}")
        else:
            dm = float(np.abs(margin_of(rows) - base_margin).mean())
            log(f"\n[{name}] 头={heads}")
            log(f"    overall {m['overall_acc']:.4f} | WGA {m['wga']:.4f} | "
                f"mean|Δmargin|={dm:.5f}")
            log("    换景：" + " | ".join(
                f"{d} Δ={v[0]:+.4f} 翻转={v[1]:.3f}" for d, v in sw.items()))
        ablator.clear_ablation()
    ablator.unpatch()

    # 方向核对
    log("\n[3] 方向核对（抑制水面组 → to_water 的 Δ 应变小）")
    base_sw = swap_metrics(qc, model, text_embed, transform, device, args.batch_size)
    log("    baseline 换景：" + " | ".join(
        f"{d} Δ={v[0]:+.4f} 翻转={v[1]:.3f}" for d, v in base_sw.items()))
    log("    见上表：若 water_top* 的 to_water Δ 明显小于 baseline，方向符合预期。")

    out = cfg["logs_dir"] / f"single_head_check_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 -> {out}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
