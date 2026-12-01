# -*- coding: utf-8 -*-
"""W10 前置：前向 mean ablation 体检（自检 + OpenAI 动态 LTC 3 头对照）。

在 PyCharm 里：右键本文件 → Run '21_ablation_smoke'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【这一步做什么】
    真正实现项目主实验要求的「前向中间激活消融」：在 out_proj 之前，把选中头
    在每一层的输出替换为**数据集均值**（逐个 token 位置求均值），模型权重不变。
    然后做三组自检 + 一个对照：

    A. 包装器无干预 == 原模型（8 张图特征 maxdiff < 1e-5）；
    B. 干预只改目标头（非目标头 bitwise 不变）；
    C. 撤销干预后，预测与基线逐样本一致；
    D. 用 OpenAI 动态选出的 LTC 3 头 [(11,3),(11,9),(9,6)] 做 mean ablation，
       看 val 是否接近 PRS 线性重算的 80.98%/25.56%（两者口径不同，允许差异，
       但差很多说明实现有问题）。

【为什么要单独做】
    `18_ltc_repro_eval.py` 是在 PRS pkl 上做线性重算（表征贡献编辑），
    与「中间激活消融」不等价（LayerNorm / 非线性）。本项目主实验用后者。

【输入 / 输出】
    均值统计：默认 train（4795 张；--stats-limit 可冒烟），缓存到
              code/results/cache/head_means_train_seed42.npz
    评测：val 1199 张；不碰 test（S46 后才允许）
    输出：code/results/csv/ablation_smoke.csv
          code/results/logs/ablation_smoke_<run_id>.txt

常用命令：
    python code/scripts/21_ablation_smoke.py --stats-limit 512   # 冒烟
    python code/scripts/21_ablation_smoke.py                     # 正式（train 全量统计）
    python code/scripts/21_ablation_smoke.py --fresh-stats       # 重新统计均值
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
from torch.utils.data import DataLoader

from src.data.waterbirds import WaterbirdsDataset, GROUP_NAMES  # noqa: E402
from src.eval.zeroshot import (                               # noqa: E402
    build_text_embeddings, collate_batch, compute_metrics,
    format_metrics, predict_dataset,
)
from src.intervene import HeadAblator                         # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
LTC_REF_HEADS = [(11, 3), (11, 9), (9, 6)]                    # OpenAI 动态选头（2026-11-30；非论文固定头）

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


def evaluate(model, ds, text_embed, device, batch_size):
    rows = predict_dataset(model, ds, text_embed, device=device, batch_size=batch_size)
    return rows, compute_metrics(rows)


def rows_equal(a, b):
    """逐样本比较预测与两个分数（用于自检 C）。"""
    if len(a) != len(b):
        return False, f"行数不同 {len(a)} vs {len(b)}"
    for ra, rb in zip(a, b):
        if (ra["img_id"], ra["pred"], ra["s_land"], ra["s_water"]) != \
           (rb["img_id"], rb["pred"], rb["s_land"], rb["s_water"]):
            return False, f"img_id={ra['img_id']} 不一致"
    return True, "逐样本预测与分数完全一致"


def upsert_csv(path, rows):
    old = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f)
                   if (r.get("run_id"), r.get("method"))
                   not in {(n["run_id"], n["method"]) for n in rows}]
    old.extend(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(old)


def main():
    ap = argparse.ArgumentParser(description="前向 mean ablation 体检")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val"], help="评测 split；不碰 test")
    ap.add_argument("--stats-split", default="train", choices=["train", "val"],
                    help="统计均值的 split（默认 train）")
    ap.add_argument("--stats-limit", type=int, default=0, help="统计用前 N 张（冒烟）")
    ap.add_argument("--fresh-stats", action="store_true", help="忽略缓存重新统计")
    ap.add_argument("--batch-size", type=int, default=0, help="覆盖 base.yaml")
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--tag", default="", help="缓存/输出后缀，如 laion")
    ap.add_argument("--heads", default="",
                    help="干预头，格式 '11,3;11,9;9,6'；默认 OpenAI 动态 LTC 3 头")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    batch_size = args.batch_size or cfg["batch_size"]
    run_id = f"{datetime.now():%Y%m%d}_ablation_smoke_{args.split}_seed{cfg['seed']}"
    heads = LTC_REF_HEADS
    if args.heads:
        heads = [tuple(int(x) for x in p.split(",")) for p in args.heads.split(";") if p]

    log("=" * 80)
    log("W10 前置：前向 mean ablation 体检")
    log("=" * 80)
    log(f"[0] run_id = {run_id}")
    log(f"    均值统计 split={args.stats_split}"
        + (f"（前 {args.stats_limit} 张）" if args.stats_limit else "（全量）"))
    log(f"    评测 split={args.split} | 干预头={heads}")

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
    prompts = [cfg["prompt_template"].format(**{"class": c}) for c in cfg["class_names"]]
    text_embed, _ = build_text_embeddings(
        model, tokenizer, class_names=cfg["class_names"],
        template=cfg["prompt_template"], device=device)
    log(f"[2] 文本提示：{prompts} → {tuple(text_embed.shape)}（固定，与 B0 同口径）")

    # ---------- 3. 自检 A：包装器无干预 == 原模型 ----------
    ds_eval = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=pre)
    probe_idx = [0, 1, 2, 3, 4, 5, 6, 7]
    x_probe = torch.stack([ds_eval[i]["image"] for i in probe_idx]).to(device)
    with torch.no_grad():
        feat_orig = model.encode_image(x_probe)

    ablator = HeadAblator(model.visual)
    ablator.patch()
    with torch.no_grad():
        feat_wrapped = model.encode_image(x_probe)
    diff_a = float((feat_orig - feat_wrapped).abs().max())
    log(f"[3] 自检 A：包装器无干预 vs 原模型，特征 maxdiff = {diff_a:.2e}"
        + ("  ✅" if diff_a < 1e-5 else "  ❌"))

    # ---------- 4. 均值统计 ----------
    suffix = f"_{args.tag}" if args.tag else ""
    cache = cfg["results_dir"] / "cache" / f"head_means_{args.stats_split}_seed{cfg['seed']}{suffix}.npz"
    if cache.exists() and not args.fresh_stats and not args.stats_limit:
        data = np.load(cache)
        means = torch.from_numpy(data["means"])
        log(f"[4] 均值缓存命中：{cache.relative_to(ROOT)} | n={int(data['n'])} "
            f"| shape={tuple(means.shape)}")
    else:
        ds_stats = WaterbirdsDataset(data_root=cfg["data_root"],
                                     split=args.stats_split, transform=pre)
        if args.stats_limit:
            ds_stats = torch.utils.data.Subset(
                ds_stats, list(range(min(args.stats_limit, len(ds_stats)))))
        loader = DataLoader(ds_stats, batch_size=batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_batch)
        t0 = time.time()
        log(f"[4] 统计均值：{len(ds_stats)} 张（{args.stats_split}）…")
        means = ablator.collect_means(model, loader, device, log_every=10)
        log(f"    完成 {time.time() - t0:.1f}s | shape={tuple(means.shape)} "
            f"| 均值形状 (L,H,token,Dh)")
        if not args.stats_limit:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, means=means.numpy(), split=args.stats_split,
                     n=len(ds_stats), model=cfg["model_name"], seed=cfg["seed"])
            log(f"    缓存 → {cache.relative_to(ROOT)}")

    # ---------- 5. 基线（无干预）----------
    ablator.clear_ablation()
    ablator.debug_clean = False
    rows_base, m_base = evaluate(model, ds_eval, text_embed, device, batch_size)
    log("\n[5] 基线（无干预）")
    log(format_metrics(m_base))
    if args.split == "val" and abs(m_base["overall_acc"] - 0.7932) > 0.01:
        log(f"    ⚠ 与 B0 的 79.32% 相差 {m_base['overall_acc'] - 0.7932:+.2%}，检查口径")

    # ---------- 6. 干预 OpenAI 动态 LTC 3 头 ----------
    ablator.set_ablation(heads, means, op="mean")
    ablator.debug_clean = True
    ablator.debug_nonhead_unchanged = []
    log(f"\n[6] mean ablation：{len(heads)} 头 {heads}（均值来自 {args.stats_split}）")
    rows_abl, m_abl = evaluate(model, ds_eval, text_embed, device, batch_size)
    log(format_metrics(m_abl))
    log(f"    相对基线：overall {m_abl['overall_acc'] - m_base['overall_acc']:+.2%}，"
        f"WGA {m_abl['wga'] - m_base['wga']:+.2%}")
    log(f"    与 18 号脚本 PRS 线性重算（OpenAI 动态选头，val 80.98/25.56）对照："
        f"{m_abl['overall_acc']:.2%}/{m_abl['wga']:.2%} —— 口径不同，允许差异")

    # ---------- 7. 自检 B：非目标头不变 ----------
    checks = ablator.debug_nonhead_unchanged
    ok_b = bool(checks) and all(checks)
    log(f"[7] 自检 B：非目标头输出不变（{len(checks)} 个 batch 检查）"
        + ("  ✅" if ok_b else "  ❌"))

    # ---------- 8. 自检 C：撤销干预 == 基线 ----------
    ablator.clear_ablation()
    ablator.debug_clean = False
    rows_back, m_back = evaluate(model, ds_eval, text_embed, device, batch_size)
    same, why = rows_equal(rows_base, rows_back)
    log(f"[8] 自检 C：撤销干预后与基线比较 —— {why}" + ("  ✅" if same else "  ❌"))
    ablator.unpatch()

    # ---------- 9. 输出 ----------
    csv_dir = cfg["results_dir"] / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    def row(method, m, head_list, note):
        return {
            "run_id": run_id, "split": args.split, "method": method,
            "heads": "|".join(f"L{l}H{h}" for l, h in head_list) if head_list else "—",
            "k": len(head_list), "n": m["n_total"],
            "overall": f"{m['overall_acc']:.6f}", "wga": f"{m['wga']:.6f}",
            "g0": f"{m['group_acc'][0]:.6f}", "g1": f"{m['group_acc'][1]:.6f}",
            "g2": f"{m['group_acc'][2]:.6f}", "g3": f"{m['group_acc'][3]:.6f}",
            "check_a": f"{diff_a:.2e}", "check_b": int(ok_b), "check_c": int(same),
            "stats_split": args.stats_split,
            "note": note,
        }

    new_rows = [
        row("baseline", m_base, [], "前向无干预；应与 B0 一致"),
        row("ltc3_mean", m_abl, heads, "前向 mean ablation；均值=train 数据集均值"),
        row("restore", m_back, [], "撤销干预后复测（自检 C）"),
    ]
    out_csv = csv_dir / "ablation_smoke.csv"
    upsert_csv(out_csv, new_rows)
    log(f"\n[9] CSV → {out_csv.relative_to(ROOT)}（3 行）")

    log_path = cfg["logs_dir"] / f"ablation_smoke_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 10. 结论 ----------
    log("\n[10] 结论")
    all_ok = diff_a < 1e-5 and ok_b and same
    log("    三项自检：" + ("全部通过 ✅" if all_ok else "有失败 ❌（先修实现再往下走）"))
    log(f"    OpenAI 动态 LTC 3 头前向 mean ablation：overall {m_base['overall_acc']:.2%} → "
        f"{m_abl['overall_acc']:.2%}，WGA {m_base['wga']:.2%} → {m_abl['wga']:.2%}。")
    log("    下一步：W7–W10 用本模块做水面/陆地/并集/LTC/随机 6 组同 k 对比（测试集仍只评一次）。")


if __name__ == "__main__":
    main()
