"""LAION 主表和补充实验共用的 PRS 评测。仅在实际评测时加载官方代码。"""
import json
import sys
from pathlib import Path

import torch

from src.intervene.select_heads import build_union, load_scores, top_k

ROOT = Path(__file__).resolve().parents[3]
LTC_DIR = ROOT / "third_party" / "CLIP_LTC"
CSV = ROOT / "code" / "results" / "csv"
LOG = ROOT / "code" / "results" / "logs"
GROUP_NAMES = ("landbird_on_land", "landbird_on_water", "waterbird_on_land", "waterbird_on_water")
KI_TARGET = [(11, 5), (10, 2)]
ACCEPT_NO = 2
DATASET = "binary_waterbirds"
MODEL = "ViT-B-16"
MODES = ("MA", "MA+KI")


def direction_arms(k, *, contrast=False):
    """从训练集评分构建单独组和交替去重并集。"""
    prefix, field = ("", "score_cont") if contrast else ("bg_", "score")
    arms = {}
    for side in ("water", "land"):
        scores = load_scores(CSV / f"head_scores_{prefix}{side}_laion.csv", field)
        if not 0 < k <= len(scores):
            raise ValueError(f"{side} 无法选出 {k} 个头")
        arms[side] = top_k(scores, k)
    arms["union"] = build_union(arms["water"], arms["land"], k, "alternate", {}, {})
    return arms


def load_split(pkl_dir, split):
    if split not in ("train", "val", "test"):
        raise ValueError(f"未知数据划分 {split}")
    if str(LTC_DIR) not in sys.path:
        sys.path.insert(0, str(LTC_DIR))
    from main_bg import load_bg_ds
    return load_bg_ds(DATASET, MODEL, str(pkl_dir), test=split == "test", val=split == "val")


def act_baseline(attns, mlps):
    return attns.sum(dim=(1, 2)) + mlps.sum(dim=1)


def evaluate(act, classifier, labels, groups, counts, tag="sweep"):
    """官方分组编号顺序与项目展示顺序不同，在这里统一映射。"""
    from main_bg import get_group_perf

    perf = get_group_perf(act, None, classifier, labels, groups, counts,
                          type_=tag, print_grp=False, print_=False)
    scores = {name: float(perf.get(i, 0.0)) for i, name in enumerate(GROUP_NAMES)}
    return min(scores.values()), float(perf["avg"]), scores


def act_ma(baseline, attns, heads):
    """按固定顺序替换头贡献，保留基线张量供其他组复用。"""
    act = baseline
    for layer, head in heads:
        old = attns[:, layer, head]
        act = act - old + old.mean(0, keepdim=True)
    return act


def apply_ki(ma, attns, cache):
    act = ma
    for (layer, head), new in cache.items():
        act = act - attns[:, layer, head] + new
    return act


def build_ki_cache(attns, pretrained):
    from utils.factory import create_model_and_transforms, get_tokenizer

    model, _, _ = create_model_and_transforms(MODEL, pretrained=pretrained)
    model.to("cuda").eval()
    tokenizer = get_tokenizer(MODEL)
    return ki_replacements(attns, KI_TARGET, model, tokenizer, DATASET, ACCEPT_NO)


def ki_replacements(attns, targets, model, tokenizer, dataset, accept_no):
    from utils.roboshot import rs_ortho

    cache = {}
    for layer, head in targets:
        old = attns[:, layer, head].detach().cpu().numpy()
        new = rs_ortho(old, model, tokenizer, dataset, mode="accept", accept_no=accept_no)
        cache[layer, head] = torch.as_tensor(new, dtype=attns.dtype, device=attns.device)
    return cache


def evaluate_arms(args, run_id, arms, log, baseline_name="baseline"):
    """每次评测只重建一次基线、计算一次 KI。输出保留各实验原始列名和顺序。"""
    attns, mlps, classifier, labels, groups, counts, _ = load_split(args.pkl_dir, args.split)

    log(f"评测样本数 {len(labels)}，注意力张量 {tuple(attns.shape)}")
    baseline = act_baseline(attns, mlps)
    cache = build_ki_cache(attns, args.pretrained)
    rows = []

    def record(method, heads, act, use_ki=False):
        wga, avg, scores = evaluate(act, classifier, labels, groups, counts, "maki")
        rows.append({
            "run_id": run_id, "split": args.split, "method": method,
            "k": len(heads), "bias_heads": json.dumps(heads),
            "target_heads": json.dumps(KI_TARGET if use_ki else []),
            "accept_no": ACCEPT_NO if use_ki else "",
            "overall": round(avg, 6), "wga": round(wga, 6),
            **{name: round(score, 6) for name, score in scores.items()},
        })
        log(f"{method} heads={heads} overall={avg:.4f} wga={wga:.4f}")

    record(baseline_name, [], baseline)
    for name, heads in arms.items():
        ma = act_ma(baseline, attns, heads)
        record(f"MA-{name}", heads, ma)
        record(f"MA+KI-{name}", heads, apply_ki(ma, attns, cache), use_ki=True)
    return rows
