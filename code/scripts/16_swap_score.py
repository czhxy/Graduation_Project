# -*- coding: utf-8 -*-
"""S50 换景分数：两方向的 Δ_margin 与翻转率（val；test 待 S46 基线冻结）。

在 PyCharm 里：右键本文件 → Run '16_swap_score'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【公式】（执行手册 S50）
    margin_y(I) = s_y(I) − s_¬y(I)，y = 源图真实类别
    Δ_d        = mean[margin_y(原图) − margin_y(换景图)]
    翻转率      = 换景后被判成"背景一致类别"的比例
                  to_water（换成水面背景）→ 背景一致类别 = waterbird
                  to_land （换成陆地背景）→ 背景一致类别 = landbird
    Δ > 0 表示换背景后正确类别更没优势，即该方向捷径更强。

【输入】code/results/csv/swap_qc.csv 中 pass=1 的换景记录（由 15_make_swaps.py 生成）。
【输出】
    code/results/csv/swap_score.csv         方向级汇总（论文表来源）
    code/results/csv/swap_score_detail.csv  逐样本 margin 与预测（可溯源）
    code/results/logs/swap_score_<run_id>.txt

【纪律】换景样本只用于评测，不参与选头、选 k、调 prompt；test 在 S46 前不评。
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

from src.eval.zeroshot import (  # noqa: E402
    DEFAULT_CLASS_NAMES, build_text_embeddings, score_image_paths,
)

CONFIG = ROOT / "code" / "configs" / "base.yaml"
QC_CSV = ROOT / "code" / "results" / "csv" / "swap_qc.csv"
CSV_DIR = ROOT / "code" / "results" / "csv"

# 方向 → 背景一致类别（0=landbird，1=waterbird）
BG_CLASS = {"to_water": 1, "to_land": 0}
GROUP_Y = {0: 1, 1: 1, 2: 0, 3: 0}          # 组编号 → 真实类别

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
    return {
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "a photo of a {class}."),
        "class_names": [s.strip() for s in
                        find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird").split(",")],
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }


def load_qc(split):
    if not QC_CSV.exists():
        raise SystemExit(f"找不到 {QC_CSV}，请先运行 code/scripts/15_make_swaps.py")
    with open(QC_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and r["pass"] == "1"]
    if not rows:
        raise SystemExit(f"swap_qc.csv 里没有 split={split} 且 pass=1 的记录")
    return rows


def main():
    ap = argparse.ArgumentParser(description="S50 换景分数")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--prompt-template", default=None,
                    help="覆盖 base.yaml 的 prompt_template，如 'A photo of a {class}'")
    ap.add_argument("--run-tag", default="", help="run_id 后缀，如 laion")
    args = ap.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("按项目纪律，S46 基线冻结前不做 test 换景评分；确需请加 --allow-test")

    t_all = time.time()
    cfg = read_config(args.config)
    if args.prompt_template:
        cfg["prompt_template"] = args.prompt_template
    run_id = f"{datetime.now():%Y%m%d}_swap_score_{args.split}_seed{cfg['seed']}"
    if args.run_tag:
        run_id += f"_{args.run_tag}"
    qc_rows = load_qc(args.split)
    log("=" * 78)
    log(f"S50 换景分数 · split={args.split} · n={len(qc_rows)}")
    log("=" * 78)
    log(f"[0] run_id = {run_id}")

    import torch
    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if (torch.cuda.is_available() and cfg["device"] in ("auto", "cuda"))
                          else "cpu")
    if args.pretrained == "openai":
        model = open_clip.load_openai_model(
            cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
            device=str(device), precision="fp32")
    else:
        # LAION 权重走 HuggingFace 默认缓存，避免重新联网下载到 data/weights。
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
    log(f"[1] 模型 {cfg['model_name']} | pretrained={args.pretrained} | 提示：{prompts} | 设备 {device}")

    summary_rows, detail_rows = [], []
    for direction in ("to_water", "to_land"):
        rows = [r for r in qc_rows if r["direction"] == direction]
        if not rows:
            continue
        orig_paths = [ROOT / "data" / "raw" / "waterbirds" / r["source_img_filename"] for r in rows]
        swap_paths = [ROOT / r["out_path"] for r in rows]

        s_orig = score_image_paths(model, orig_paths, text_embed, transform, device,
                                   cfg["batch_size"])
        s_swap = score_image_paths(model, swap_paths, text_embed, transform, device,
                                   cfg["batch_size"])

        deltas, flips, orig_ok, swap_ok = [], [], 0, 0
        m_orig_list, m_swap_list = [], []
        orig_correct_n, flip_correct_n = 0, 0
        for r, (sl_o, sw_o), (sl_s, sw_s) in zip(rows, s_orig, s_swap):
            # 源组名 → 真实类别：waterbird_* → 1，landbird_* → 0
            y = 1 if r["source_group"].startswith("waterbird") else 0
            m_orig = (sw_o - sl_o) if y == 1 else (sl_o - sw_o)
            m_swap = (sw_s - sl_s) if y == 1 else (sl_s - sw_s)
            delta = m_orig - m_swap
            pred_o = int(sw_o > sl_o)
            pred_s = int(sw_s > sl_s)
            bg_cls = BG_CLASS[direction]
            deltas.append(delta)
            flips.append(int(pred_s == bg_cls))
            orig_ok += int(pred_o == y)
            swap_ok += int(pred_s == y)
            if pred_o == y:                       # 补充指标：只看原图本来判对的样本
                orig_correct_n += 1
                flip_correct_n += int(pred_s == bg_cls)
            m_orig_list.append(m_orig)
            m_swap_list.append(m_swap)
            detail_rows.append({
                "split": args.split, "direction": direction,
                "source_img_id": r["source_img_id"], "donor_img_id": r["donor_img_id"],
                "y": y, "margin_original": f"{m_orig:.6f}", "margin_swap": f"{m_swap:.6f}",
                "delta_margin": f"{delta:.6f}",
                "pred_original": pred_o, "pred_swap": pred_s,
                "flip_to_bg_class": int(pred_s == bg_cls),
                "s_land_original": f"{sl_o:.6f}", "s_water_original": f"{sw_o:.6f}",
                "s_land_swap": f"{sl_s:.6f}", "s_water_swap": f"{sw_s:.6f}",
            })

        n = len(rows)
        summary_rows.append({
            "direction": direction, "split": args.split, "n": n,
            "delta_margin": f"{sum(deltas) / n:.6f}",
            "flip_rate": f"{sum(flips) / n:.6f}",
            "orig_acc": f"{orig_ok / n:.6f}",
            "swap_acc": f"{swap_ok / n:.6f}",
            "n_orig_correct": orig_correct_n,
            "flip_rate_orig_correct": (f"{flip_correct_n / orig_correct_n:.6f}"
                                       if orig_correct_n else ""),
            "mean_margin_original": f"{sum(m_orig_list) / n:.6f}",
            "mean_margin_swap": f"{sum(m_swap_list) / n:.6f}",
            "model": cfg["model_name"],
            "prompt": " | ".join(prompts),
            "note": "Δ=原图 margin − 换景 margin；翻转率=换景后判成背景一致类别的比例",
        })
        log(f"\n[{direction}] n={n}")
        log(f"    Δ_margin = {sum(deltas) / n:+.4f}（原图 {sum(m_orig_list) / n:+.4f} → "
            f"换景 {sum(m_swap_list) / n:+.4f}）")
        log(f"    翻转率（判成背景一致类别）= {sum(flips) / n:.4f}")
        if orig_correct_n:
            log(f"    其中原图本来判对的 {orig_correct_n} 张里，换景后翻成背景类 {flip_correct_n} 张"
                f"（{flip_correct_n / orig_correct_n:.4f}）")
        log(f"    准确率：原图 {orig_ok / n:.4f} → 换景 {swap_ok / n:.4f}")

    # ---------- 落盘（按 split 合并，保留另一 split 的旧行） ----------
    # 有 --run-tag 时写 swap_score_<tag>.csv / swap_score_detail_<tag>.csv，
    # 避免 LAION 结果覆盖 OpenAI 的 swap_score.csv。
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    score_path = CSV_DIR / f"swap_score{suffix}.csv"
    detail_path = CSV_DIR / f"swap_score_detail{suffix}.csv"

    old_summary = []
    if score_path.exists():
        with open(score_path, newline="", encoding="utf-8") as f:
            old_summary = [r for r in csv.DictReader(f) if r.get("split") != args.split]
    with open(score_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(old_summary + summary_rows)

    old_detail = []
    if detail_path.exists():
        with open(detail_path, newline="", encoding="utf-8") as f:
            old_detail = [r for r in csv.DictReader(f) if r.get("split") != args.split]
    with open(detail_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader(); w.writerows(old_detail + detail_rows)
    log(f"\n[2] 已写入 {score_path.name}（{len(old_summary) + len(summary_rows)} 行）与 "
        f"{detail_path.name}（{len(old_detail) + len(detail_rows)} 行）")

    if len(summary_rows) == 2:
        a, b = summary_rows
        log("\n[3] 解读")
        log(f"    {a['direction']} Δ={a['delta_margin']}，{b['direction']} Δ={b['delta_margin']}："
            "Δ 越大说明换背景后正确类别优势掉得越多，该方向捷径越强。")
        stronger = "to_land（陆地）" if float(b["delta_margin"]) > float(a["delta_margin"]) else "to_water（水面）"
        log(f"    本次 Δ 更大的是 {stronger} 方向；是否“不对称”要看两者差值与翻转率，"
            "不要直接套用 OpenAI 版的旧结论。")

    log_path = cfg["logs_dir"] / f"swap_score_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
