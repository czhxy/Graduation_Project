# -*- coding: utf-8 -*-
"""B0：冻结 CLIP ViT-B/16 的零样本基线评测（默认 val 全量 1199 张）。

在 PyCharm 里：右键本文件 → Run '04_eval_baseline'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（已注册的 clipbg 环境）。

【重要】本课题不训练（ADR-002：全程冻结参数、只做前向推理）。
所以这里没有"训练时间"，只有"评测时间"：
    - 1199 张 val，fp32、batch=32，RTX 4060 上约 1–3 分钟（脚本会打印实测速度与 ETA）；
    - 断点续传不是为了训练，而是为了评测本身可中断：
      每处理完一个 batch 就把结果追加到 predictions_val.part.csv（flush + fsync），
      中断后重新运行会自动跳过已完成的 img_id，从断点继续，不从头再算。

输出（全部落在 code/results/，路径从 base.yaml 推导，不写死）：
    csv/predictions_val.csv   逐样本：y/place/group/pred/s_land/s_water/margin/correct
    csv/baseline_val.csv      汇总：overall_acc + 四组 acc + WGA（按 run_id 追加一行）
    logs/eval_baseline_val_<run_id>.txt  本次运行的完整控制台日志

评测流程：
    1. 从 configs/base.yaml 读路径、类别顺序、文本模板、batch_size、device；
    2. 读 metadata.csv，取指定 split（默认 val）的全部样本，按 (y, place) 映射到四组；
    3. 加载本地权重（绝不重新下载），eval() + 全部参数 requires_grad=False + torch.no_grad()；
    4. 文本侧：历史 OpenAI baseline 用 prompt "a photo of a {class}."（当前 LAION 主实验用 "A photo of a {class}"）→ 两类文本向量并归一化；
    5. 图像侧：逐 batch 编码 → 归一化 → 与文本向量点积 = 余弦相似度；
    6. 指标：overall 准确率、四组准确率、WGA（四组最小值）、逐样本 margin；
    7. 与之前记录的 79.3% 对照（差太多说明 prompt/类别顺序/预处理被改动过）。

常用命令：
    python code/scripts/04_eval_baseline.py                  # 正常跑 val 全量
    python code/scripts/04_eval_baseline.py --limit 64       # 只跑前 64 张（冒烟，不写 baseline 汇总表）
    python code/scripts/04_eval_baseline.py --fresh          # 丢弃断点，从头重跑
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

# Windows 控制台默认 GBK，输出带中文/符号时统一改 UTF-8，避免乱码和 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]            # 项目根目录（code/scripts/ 往上两级）
DEFAULT_CONFIG = ROOT / "code" / "configs" / "base.yaml"

# ★ 四组顺序固定，与 base.yaml eval.groups 完全一致；顺序一变所有表格对不上
GROUP_NAMES = [
    "waterbird_on_water",   # 0：水鸟-水面（多数组）
    "waterbird_on_land",    # 1：水鸟-陆地（少数组，陆地捷径负组）
    "landbird_on_land",     # 2：陆鸟-陆地（多数组）
    "landbird_on_water",    # 3：陆鸟-水面（少数组，水面捷径负组）
]
# (y, place) → 组别编号；y=1 是水鸟，place=1 是水面
GROUP_OF = {(1, 1): 0, (1, 0): 1, (0, 0): 2, (0, 1): 3}

# 之前实测记录：全 val 1199 张零样本准确率 79.3%（见 进度.md §2.1、smoke_clip 日志）
EXPECTED_OVERALL = 0.793
# 之前实测的四组样本数（val），用于核对 metadata 有没有被改动
EXPECTED_VAL_COUNTS = [133, 133, 467, 466]

lines = []      # 日志缓冲：结束时整体写入 txt


def log(msg=""):
    """同时打印到控制台并记入日志缓冲。"""
    print(msg)
    lines.append(str(msg))


def pad(s, width):
    """按显示宽度左对齐（中文占 2 列），让表格不歪。"""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)
    return s + " " * max(0, width - w)


# =============================================================================
# 配置读取：只取本脚本需要的字段（沿用 03_smoke_clip.py 的正则方式，不引 pyyaml）
# =============================================================================
def read_config(path):
    text = Path(path).read_text(encoding="utf-8")

    def find(pattern, default=None):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else default

    base = Path(path).resolve().parent          # yaml 里相对路径以 configs/ 为基准
    cfg = {
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "prompt_template": find(r'^\s*prompt_template:\s*"([^"]+)"', "A photo of a {class}"),
        "class_names": find(r"^\s*class_names:\s*\[([^\]]+)\]", "landbird, waterbird"),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    cfg["class_names"] = [s.strip() for s in cfg["class_names"].split(",") if s.strip()]
    return cfg


def build_fingerprint(cfg, split, limit):
    """运行指纹：断点文件只有在指纹完全一致时才允许续跑，防止"续错实验"。"""
    weight = cfg["weights_dir"] / "ViT-B-16.pt"
    return {
        "model": cfg["model_name"],
        "weights_size": weight.stat().st_size if weight.exists() else None,
        "image_size": cfg["image_size"],
        "prompt_template": cfg["prompt_template"],
        "class_names": cfg["class_names"],
        "split": split,
        "limit": limit,
        "seed": cfg["seed"],
    }


# =============================================================================
# 断点续传：逐批落盘 + 已完成 img_id 跳过
# =============================================================================
PRED_COLUMNS = [
    "img_id", "img_filename", "y", "place", "split", "group",
    "pred", "s_land", "s_water", "margin", "correct",
]


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_checkpoint(part_path, meta_path, fingerprint):
    """读断点。返回 (run_id, done_rows: dict[img_id] -> row)。

    没有断点 → 返回 (None, {})；
    指纹不一致 → 直接报错，提示用 --fresh，绝不混用两份实验的预测。
    """
    if not part_path.exists() or part_path.stat().st_size == 0:
        return None, {}
    if not meta_path.exists():
        raise SystemExit(f"发现断点 {part_path.name} 但没有元数据 {meta_path.name}，"
                         "请加 --fresh 从头重跑")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["fingerprint"] != fingerprint:
        raise SystemExit(
            "断点与当前配置不一致（模型/权重/尺寸/提示词/split/limit/种子有变化）。\n"
            f"  断点指纹：{meta['fingerprint']}\n  当前指纹：{fingerprint}\n"
            "确认要放弃断点请加 --fresh 重跑。"
        )
    done = {}
    with open(part_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[int(row["img_id"])] = row
    return meta["run_id"], done


def append_rows(part_path, rows, need_header):
    """追加一批结果并立刻落盘（flush + fsync）：进程被杀也只丢当前未写完的 batch。"""
    mode = "w" if need_header else "a"
    with open(part_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
        if need_header:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


# =============================================================================
# 指标计算
# =============================================================================
def compute_metrics(rows):
    """overall 准确率 + 四组准确率 + WGA（四组最小值）。rows 为逐样本 dict 列表。"""
    group_total = [0] * 4
    group_correct = [0] * 4
    total = correct = 0
    for r in rows:
        g = int(r["group"])
        group_total[g] += 1
        ok = int(r["correct"])
        group_correct[g] += ok
        total += 1
        correct += ok
    group_acc = [c / t if t else float("nan") for c, t in zip(group_correct, group_total)]
    present = [a for a, t in zip(group_acc, group_total) if t > 0]
    return {
        "n_total": total,
        "n_correct": correct,
        "overall_acc": correct / total if total else float("nan"),
        "group_total": group_total,
        "group_acc": group_acc,
        "wga": min(present) if present else float("nan"),
    }


def upsert_summary(summary_path, row):
    """baseline_val.csv 按 run_id 去重：同一 run_id 重跑时替换旧行，其余行保留。"""
    rows = []
    if summary_path.exists():
        with open(summary_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("run_id") != row["run_id"]]
    rows.append(row)
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# 主流程
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="B0：冻结 CLIP 零样本基线评测（可断点续传）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="配置文件路径")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"],
                        help="评测 split（默认 val；⚠ S46 之前不要碰 test）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只跑前 N 张（冒烟用；>0 时不写 baseline_val.csv 汇总表）")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖 base.yaml 的 batch_size")
    parser.add_argument("--fresh", action="store_true", help="丢弃断点，从头重跑")
    args = parser.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    split_id = {"train": "0", "val": "1", "test": "2"}[args.split]
    batch_size = args.batch_size or cfg["batch_size"]
    limit = args.limit

    csv_dir = cfg["results_dir"] / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)

    # --limit 是冒烟运行，不留断点状态（避免污染正式全量运行的续跑文件）
    part_path = None if limit else csv_dir / f"predictions_{args.split}.part.csv"
    meta_path = None if limit else csv_dir / f"predictions_{args.split}.part.meta.json"
    pred_path = csv_dir / f"predictions_{args.split}.csv"
    summary_path = csv_dir / f"baseline_{args.split}.csv"

    log("=" * 78)
    log("B0：冻结 CLIP ViT-B/16 零样本基线评测"
        + ("（断点续传）" if (part_path and part_path.exists()) else ""))
    log("=" * 78)
    log(f"[0] 配置：{Path(args.config)}")
    log(f"    类别顺序：{cfg['class_names']}（固定）")
    log(f"    文本模板：{cfg['prompt_template']!r}（固定）")
    log(f"    图像尺寸：{cfg['image_size']} | batch={batch_size} | split={args.split}"
        + (f" | limit={limit}" if limit else ""))

    # ---------- 1. 设备与随机种子 ----------
    import torch
    import open_clip
    from open_clip.transform import image_transform

    torch.manual_seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.backends.cudnn.deterministic = True     # 推理可复现：同一张图两次分数一致
    torch.backends.cudnn.benchmark = False
    log(f"[1] 设备：{device} | torch {torch.__version__} | open_clip {open_clip.__version__}")

    # ---------- 2. 读 metadata 并固定评测样本 ----------
    meta_csv = cfg["data_root"] / "metadata.csv"
    with open(meta_csv, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    samples = [r for r in all_rows if r["split"] == split_id]
    if limit:
        samples = samples[:limit]
    if not samples:
        raise SystemExit(f"split={args.split} 没有样本，检查 metadata.csv 的 split 列")

    # 组别映射 + 计数核对（B1 验收的一条前置检查）
    counts = [0] * 4
    for r in samples:
        g = GROUP_OF[(int(r["y"]), int(r["place"]))]
        counts[g] += 1
    log(f"[2] metadata：{meta_csv.relative_to(ROOT)} | split={args.split}（split 列={split_id}）")
    log("    四组计数：" + " | ".join(pad(n, 22) + f"{c:>4d}" for n, c in zip(GROUP_NAMES, counts)))
    if args.split == "val" and not limit and counts != EXPECTED_VAL_COUNTS:
        log(f"    ⚠ 四组计数与之前实测 {EXPECTED_VAL_COUNTS} 不一致，先查 metadata 是否被改动")
    if not limit:
        log(f"    样本总数：{len(samples)}" + ("  ✅ = 1199" if args.split == "val"
                                          and len(samples) == 1199 else ""))
    else:
        log("    ⚠ --limit 按 metadata 顺序截取，组别不均衡，指标不代表全量，仅用于冒烟")

    # ---------- 3. 加载权重并冻结 ----------
    weight_file = cfg["weights_dir"] / "ViT-B-16.pt"
    log(f"[3] 权重：{weight_file}（{weight_file.stat().st_size:,} bytes，本地命中不重下）")
    t0 = time.time()
    model = open_clip.load_openai_model(
        cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
        device=str(device), precision="fp32",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert sum(p.requires_grad for p in model.parameters()) == 0, "冻结失败"
    log(f"    加载 {time.time() - t0:.2f}s | 参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M | 可训练参数 0 ✅")

    preprocess = image_transform(
        cfg["image_size"], is_train=False,
        mean=open_clip.OPENAI_DATASET_MEAN, std=open_clip.OPENAI_DATASET_STD,
    )
    tokenizer = open_clip.get_tokenizer(cfg["model_name"])

    # ---------- 4. 文本向量（两类 prompt） ----------
    prompts = [cfg["prompt_template"].format(**{"class": c}) for c in cfg["class_names"]]
    with torch.no_grad():
        text_embed = model.encode_text(tokenizer(prompts).to(device))
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)   # (2, 512)
    log(f"[4] 文本向量：{prompts} → {tuple(text_embed.shape)}（已归一化）")

    # ---------- 5. 断点检查 ----------
    fingerprint = build_fingerprint(cfg, args.split, limit)
    if args.fresh and part_path is not None and part_path.exists():
        log("[5] --fresh：删除旧断点")
        part_path.unlink()
        meta_path.unlink(missing_ok=True)
    run_id, done = load_checkpoint(part_path, meta_path, fingerprint)

    if run_id is None:
        run_id = f"{datetime.now():%Y%m%d}_b0_zeroshot_{args.split}_seed{cfg['seed']}"
        if limit:
            run_id += f"_limit{limit}"
        if part_path is not None:                       # 冒烟运行不写元数据/断点
            write_json(meta_path, {
                "run_id": run_id,
                "fingerprint": fingerprint,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            })
        log(f"[5] 新运行 run_id = {run_id}" + ("（冒烟，不留断点）" if limit else ""))
    else:
        log(f"[5] 从断点续跑 run_id = {run_id}：已完成 {len(done)}/{len(samples)} 张")

    log_path = cfg["logs_dir"] / f"eval_baseline_{args.split}_{run_id}.txt"

    # ---------- 6. 逐 batch 推理 ----------
    from PIL import Image

    todo = [r for r in samples if int(r["img_id"]) not in done]
    log(f"[6] 本段需要推理 {len(todo)} 张（跳过已完成 {len(done)} 张）")

    n_batches = (len(todo) + batch_size - 1) // batch_size
    t_run = time.time()
    processed = 0
    need_header = part_path is not None and (
        not part_path.exists() or part_path.stat().st_size == 0)
    mem_rows = []                                        # --limit 冒烟时只存内存

    with torch.no_grad():
        for bi in range(n_batches):
            chunk = todo[bi * batch_size:(bi + 1) * batch_size]
            xb = torch.stack([preprocess(Image.open(cfg["data_root"] / r["img_filename"]).convert("RGB"))
                              for r in chunk]).to(device)          # (B,3,224,224)
            fb = model.encode_image(xb)
            fb = fb / fb.norm(dim=-1, keepdim=True)                # (B,512)
            sims = (fb @ text_embed.T).cpu()                       # (B,2) 余弦相似度

            batch_rows = []
            for r, sim in zip(chunk, sims):
                y = int(r["y"]); place = int(r["place"])
                s_land, s_water = float(sim[0]), float(sim[1])
                pred = int(s_water > s_land)                       # 类别顺序 [landbird, waterbird]
                batch_rows.append({
                    "img_id": int(r["img_id"]),
                    "img_filename": r["img_filename"],
                    "y": y, "place": place, "split": int(r["split"]),
                    "group": GROUP_OF[(y, place)],
                    "pred": pred,
                    "s_land": f"{s_land:.6f}",
                    "s_water": f"{s_water:.6f}",
                    "margin": f"{s_water - s_land:.6f}",           # >0 倾向 waterbird
                    "correct": int(pred == y),
                })
            if part_path is not None:
                append_rows(part_path, batch_rows, need_header)    # ★ 每批落盘 = 断点
                need_header = False
            else:
                mem_rows.extend(batch_rows)                        # 冒烟：不落盘
            processed += len(chunk)

            if (bi + 1) % 5 == 0 or bi == n_batches - 1:
                speed = processed / (time.time() - t_run)
                eta = (len(todo) - processed) / speed if speed > 0 else 0
                log(f"    batch {bi + 1:>3d}/{n_batches} | 已处理 {processed:>4d}/{len(todo)} | "
                    f"{speed:5.1f} 张/s | ETA {eta:5.1f}s")

    # ---------- 7. 汇总：整体 + 四组 + WGA ----------
    if part_path is not None:
        with open(part_path, newline="", encoding="utf-8") as f:
            pred_rows = [{k: v for k, v in r.items()} for r in csv.DictReader(f)]
    else:
        pred_rows = mem_rows
    pred_rows.sort(key=lambda r: int(r["img_id"]))                 # 输出按 img_id 排序，便于人工核对

    m = compute_metrics(pred_rows)
    elapsed = time.time() - t_all

    log("")
    log("[7] 评测结果（本 split）")
    log(f"    overall_acc = {m['n_correct']}/{m['n_total']} = {m['overall_acc']:.4f}")
    log("    " + pad("组别", 24) + f"{'样本数':>6s}{'正确':>6s}{'准确率':>10s}")
    log("    " + "-" * 48)
    for name, t, a in zip(GROUP_NAMES, m["group_total"], m["group_acc"]):
        if t == 0:                                   # 该 split 没有这一组（例如 --limit 截断）时显示占位
            log("    " + pad(name, 24) + f"{t:>6d}{'-':>6s}{'—':>10s}")
        else:
            log("    " + pad(name, 24) + f"{t:>6d}{int(round(a * t)):>6d}{a:>10.4f}")
    log(f"    WGA（四组最小值）= {m['wga']:.4f}")
    log(f"    与之前记录的 {EXPECTED_OVERALL:.1%} 对照："
        + ("✅ 一致（差 ≤1pp）" if abs(m["overall_acc"] - EXPECTED_OVERALL) <= 0.01
           else f"⚠ 相差 {m['overall_acc'] - EXPECTED_OVERALL:+.1%}，先查 prompt/类别顺序/预处理"))

    # ---------- 8. 落盘 ----------
    if not limit:                                                  # 冒烟运行不写正式汇总表
        with open(pred_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
            writer.writeheader()
            writer.writerows(pred_rows)
        upsert_summary(summary_path, {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "split": args.split,
            "n_total": m["n_total"],
            "overall_acc": f"{m['overall_acc']:.6f}",
            "acc_waterbird_on_water": f"{m['group_acc'][0]:.6f}",
            "acc_waterbird_on_land": f"{m['group_acc'][1]:.6f}",
            "acc_landbird_on_land": f"{m['group_acc'][2]:.6f}",
            "acc_landbird_on_water": f"{m['group_acc'][3]:.6f}",
            "wga": f"{m['wga']:.6f}",
            "model": cfg["model_name"],
            "image_size": cfg["image_size"],
            "prompt_template": cfg["prompt_template"],
            "batch_size": batch_size,
            "elapsed_s": f"{elapsed:.1f}",
        })
        log(f"[8] 逐样本预测 → {pred_path.relative_to(ROOT)}")
        log(f"    汇总指标   → {summary_path.relative_to(ROOT)}（run_id={run_id}）")
        part_path.unlink(missing_ok=True)         # 完整跑完才删除断点
        meta_path.unlink(missing_ok=True)
    else:
        log("[8] 冒烟运行（--limit）：保留断点，不写 predictions/baseline 正式表")

    log(f"    总耗时 {elapsed:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
