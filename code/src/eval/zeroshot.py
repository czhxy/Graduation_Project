# -*- coding: utf-8 -*-
"""B1：零样本评测模块（可被换景、背景探针、头评分等后续脚本复用）。

提供三件事：
    1. build_text_embeddings —— 按固定提示生成归一化文本向量；
    2. predict_dataset       —— 冻结模型逐 batch 推理，返回逐样本预测（与
                                code/results/csv/predictions_*.csv 的列一致）；
    3. compute_metrics       —— overall / 四组准确率 / WGA / 混淆矩阵 / 召回率。

口径（与 04_eval_baseline.py 完全一致，勿改）：
    类别顺序 [landbird, waterbird]；pred = 1 当且仅当 s_water > s_land
    margin = s_water − s_land（>0 判为 waterbird）
    WGA    = 四组准确率的最小值

用法示例：
    import sys; sys.path.insert(0, "code")        # 或 PyCharm 把 code 标记为 Sources Root
    from src.eval.zeroshot import build_text_embeddings, predict_dataset, compute_metrics

    text_embed, prompts = build_text_embeddings(model, tokenizer, device=device)
    rows = predict_dataset(model, dataset, text_embed, device=device, batch_size=32)
    metrics = compute_metrics(rows)
    print(metrics["overall_acc"], metrics["wga"])

本模块不做：模型加载（见 scripts/04_eval_baseline.py）、结果落盘（调用方可自行写 CSV）。
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader

try:                                   # 正常情况下 code/ 在 sys.path 中
    from src.data.waterbirds import GROUP_NAMES
except ImportError:                    # 兼容把 code/src 直接放进 sys.path 的写法
    from data.waterbirds import GROUP_NAMES

DEFAULT_CLASS_NAMES = ("landbird", "waterbird")     # ★ 顺序固定
# ★ 当前主实验（LAION 复刻）用 LTC 论文原句：大写 A、无句号
#   早先 OpenAI 权重 baseline 用 "a photo of a {class}."（小写、带句号），属历史口径
DEFAULT_PROMPT_TEMPLATE = "A photo of a {class}"


def collate_batch(batch):
    """把 Dataset 返回的 dict 列表拼成 batch（字符串字段保持 list）。"""
    out = {
        "image": torch.stack([b["image"] for b in batch]),
        "img_filename": [b["img_filename"] for b in batch],
    }
    for key in ("label", "place", "group", "split", "img_id"):
        out[key] = torch.tensor([b[key] for b in batch], dtype=torch.long)
    return out


@torch.no_grad()
def build_text_embeddings(model, tokenizer, class_names=DEFAULT_CLASS_NAMES,
                          template=DEFAULT_PROMPT_TEMPLATE, device="cuda", prompts=None):
    """按固定模板生成两类文本向量，并做 L2 归一化（之后点积 = 余弦相似度）。

    prompts 不为 None 时直接使用给定的提示词列表（背景探针用固定 water/land 提示），
    否则按 template.format(class=...) 生成。

    返回 (text_embed, prompts)：
        text_embed : (2, 512) 的浮点张量，行顺序 = class_names / prompts
        prompts    : 实际使用的两条提示词，写日志时逐字核对
    """
    if prompts is None:
        prompts = [template.format(**{"class": c}) for c in class_names]
    tokens = tokenizer(prompts).to(device)
    text_embed = model.encode_text(tokens)
    text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)
    return text_embed, prompts


@torch.no_grad()
def predict_dataset(model, dataset, text_embed, device="cuda",
                    batch_size=32, num_workers=0, log_every=0):
    """对 dataset 全量推理，返回逐样本预测列表。

    每一行与 predictions_*.csv 一致：
        img_id, img_filename, y, place, split, group,
        pred, s_land, s_water, margin, correct
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,   # 评测不打乱，保证可复现
        num_workers=num_workers, collate_fn=collate_batch,
        pin_memory=(str(device).startswith("cuda")),
    )

    rows = []
    total = len(dataset)
    for bi, batch in enumerate(loader, start=1):
        x = batch["image"].to(device, non_blocking=True)
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        sims = (feat @ text_embed.T).float().cpu()        # (B, 2)

        y = batch["label"].tolist()
        place = batch["place"].tolist()
        groups = batch["group"].tolist()
        splits = batch["split"].tolist()
        img_ids = batch["img_id"].tolist()
        names = batch["img_filename"]

        for i in range(len(y)):
            s_land, s_water = float(sims[i, 0]), float(sims[i, 1])
            pred = int(s_water > s_land)
            rows.append({
                "img_id": img_ids[i],
                "img_filename": names[i],
                "y": y[i],
                "place": place[i],
                "split": splits[i],
                "group": groups[i],
                "pred": pred,
                "s_land": f"{s_land:.6f}",
                "s_water": f"{s_water:.6f}",
                "margin": f"{s_water - s_land:.6f}",
                "correct": int(pred == y[i]),
            })

        if log_every and (bi % log_every == 0 or bi * batch_size >= total):
            done = min(bi * batch_size, total)
            print(f"    batch {bi} | 已处理 {done}/{total}")

    return rows


def compute_metrics(rows):
    """从逐样本预测计算指标。

    返回 dict：
        n_total, n_correct, overall_acc
        group_n      : 四组样本数
        group_correct: 四组正确数
        group_acc    : 四组准确率
        wga          : 四组准确率最小值
        conf         : 2×2 混淆矩阵（行=真实，列=预测；顺序 [landbird, waterbird]）
        recall       : {0: 陆鸟召回, 1: 水鸟召回}
    """
    group_n = [0, 0, 0, 0]
    group_ok = [0, 0, 0, 0]
    conf = [[0, 0], [0, 0]]
    total = correct = 0
    for r in rows:
        g = int(r["group"])
        group_n[g] += 1
        group_ok[g] += int(r["correct"])
        conf[int(r["y"])][int(r["pred"])] += 1
        total += 1
        correct += int(r["correct"])

    group_acc = [ok / n if n else float("nan") for ok, n in zip(group_ok, group_n)]
    present = [a for a, n in zip(group_acc, group_n) if n > 0]
    recall = {1: conf[1][1] / sum(conf[1]) if sum(conf[1]) else float("nan"),
              0: conf[0][0] / sum(conf[0]) if sum(conf[0]) else float("nan")}
    return {
        "n_total": total,
        "n_correct": correct,
        "overall_acc": correct / total if total else float("nan"),
        "group_n": group_n,
        "group_correct": group_ok,
        "group_acc": group_acc,
        "wga": min(present) if present else float("nan"),
        "conf": conf,
        "recall": recall,
    }


@torch.no_grad()
def predict_background(model, dataset, text_embed, device="cuda",
                       batch_size=32, num_workers=0):
    """背景识别探针：用 [water, land] 两条文本向量判背景。

    text_embed 的行顺序必须是 [water, land]（由调用方保证）。
    返回逐样本 dict：
        img_id, img_filename, place, group, pred, s_water, s_land, correct
    其中 pred=1 表示判为水面背景，correct 为 pred 与 place 是否一致。
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_batch,
        pin_memory=(str(device).startswith("cuda")),
    )

    rows = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        feat = model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        sims = (feat @ text_embed.T).float().cpu()        # (B, 2) = [water, land]

        place = batch["place"].tolist()
        groups = batch["group"].tolist()
        img_ids = batch["img_id"].tolist()
        names = batch["img_filename"]
        for i in range(len(place)):
            s_water, s_land = float(sims[i, 0]), float(sims[i, 1])
            pred = int(s_water > s_land)
            rows.append({
                "img_id": img_ids[i],
                "img_filename": names[i],
                "place": place[i],
                "group": groups[i],
                "pred": pred,
                "s_water": f"{s_water:.6f}",
                "s_land": f"{s_land:.6f}",
                "correct": int(pred == place[i]),
            })
    return rows


@torch.no_grad()
def score_image_paths(model, paths, text_embed, transform, device="cuda", batch_size=32):
    """给一组图片路径打分，返回 [(s_land, s_water), ...]（顺序与 paths 一致）。

    用于换景分数（S50）等“不在 WaterbirdsDataset 里的图片”场景；
    transform 必须是 CLIP 的预处理（open_clip.image_transform）。
    """
    from PIL import Image

    scores = []
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        xb = torch.stack([transform(Image.open(p).convert("RGB")) for p in batch]).to(device)
        feat = model.encode_image(xb)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        sims = (feat @ text_embed.T).float().cpu()
        scores.extend((float(s[0]), float(s[1])) for s in sims)
    return scores


def compute_background_metrics(rows):
    """背景识别指标：整体准确率 + 水面/陆地背景各自准确率 + 四组准确率。"""
    n = len(rows)
    correct = sum(int(r["correct"]) for r in rows)
    water = [r for r in rows if int(r["place"]) == 1]
    land = [r for r in rows if int(r["place"]) == 0]
    n_pred_water = sum(1 for r in rows if int(r["pred"]) == 1)
    group_n = [0, 0, 0, 0]
    group_ok = [0, 0, 0, 0]
    for r in rows:
        g = int(r["group"])
        group_n[g] += 1
        group_ok[g] += int(r["correct"])
    return {
        "n": n,
        "correct": correct,
        "bg_acc": correct / n if n else float("nan"),
        "n_water_bg": len(water),
        "n_land_bg": len(land),
        "acc_water_bg": (sum(int(r["correct"]) for r in water) / len(water)
                         if water else float("nan")),
        "acc_land_bg": (sum(int(r["correct"]) for r in land) / len(land)
                        if land else float("nan")),
        "n_pred_water": n_pred_water,
        "pred_water_rate": n_pred_water / n if n else float("nan"),
        "group_n": group_n,
        "group_acc": [ok / g if g else float("nan") for ok, g in zip(group_ok, group_n)],
    }


def format_background_metrics(metrics):
    """背景识别指标的可打印文本。"""
    return (
        f"bg_acc = {metrics['correct']}/{metrics['n']} = {metrics['bg_acc']:.4f}\n"
        f"  水面背景样本 {metrics['n_water_bg']}，准确率 {metrics['acc_water_bg']:.4f}\n"
        f"  陆地背景样本 {metrics['n_land_bg']}，准确率 {metrics['acc_land_bg']:.4f}\n"
        f"  预测为水面的比例 {metrics['pred_water_rate']:.4f}"
        f"（{metrics['n_pred_water']}/{metrics['n']}，真实水面比例 "
        f"{metrics['n_water_bg'] / metrics['n']:.4f}）\n"
        "  四组（水鸟·水面 / 水鸟·陆地 / 陆鸟·陆地 / 陆鸟·水面）："
        + " / ".join(f"{a:.4f}" for a in metrics["group_acc"])
    )


def format_metrics(metrics):
    """把指标格式化成便于打印/写日志的纯文本表格。"""
    lines = [
        f"overall_acc = {metrics['n_correct']}/{metrics['n_total']} = "
        f"{metrics['overall_acc']:.4f}",
        f"WGA = {metrics['wga']:.4f}",
        f"{'组别':<24}{'样本数':>6}{'正确':>6}{'准确率':>10}",
    ]
    for name, n, ok, acc in zip(GROUP_NAMES, metrics["group_n"],
                                metrics["group_correct"], metrics["group_acc"]):
        if n == 0:
            lines.append(f"{name:<24}{0:>6}{'-':>6}{'—':>10}")
        else:
            lines.append(f"{name:<24}{n:>6}{ok:>6}{acc:>10.4f}")
    lines.append(f"水鸟召回 = {metrics['recall'][1]:.4f} | 陆鸟召回 = {metrics['recall'][0]:.4f}")
    return "\n".join(lines)
