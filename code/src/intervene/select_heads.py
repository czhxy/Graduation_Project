# -*- coding: utf-8 -*-
"""W10 / S61：选头集合构造（单独 / 并集 / LTC / 随机）+ 头集合哈希 + 落盘。

口径（执行手册 S61 + ADR-016）
------------------------------
- 单独：水面 top-k、陆地 top-k（按 score_cont 排名）。
- 并集：`U = P_S^water ∪ P_S^land` **先去重**，按规则截到 k：
    alternate  两组交替取头（w1,l1,w2,l2…），保证两条捷径都参与；
    raw        按「任一组最高原始分」；
    rank_norm  组内排名归一化后取最高。
  若 |U| < k，按任务书把 k 降到 |U| 并在调用方重跑所有组。
- LTC：P_S^LTC 按原顺序取前 k（本数据 train 选头，仅 MA）。
- 随机：排除并集候选后抽 k，≥3 seeds。
- 每个集合记录 `k / heads / n_heads / sha1 哈希`，保证「同 k、只换选头集合」可核验。

用法
----
    from src.intervene.select_heads import build_sets, heads_hash
    sets = build_sets(k=2, water_scores=..., land_scores=..., ltc_heads=[...])
"""
from __future__ import annotations

import csv
import hashlib
import math
import random


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ltc_heads import LTC_HEADS_BY_WEIGHT, LTC_OPENAI, resolve_weight

ALL_HEADS = [(layer, head) for layer in range(12) for head in range(12)]


def load_scores(path, field="score"):
    """仅从训练集读选头依据。历史探针按 rank 排序，主表按 score 排序。"""
    scores = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            head = int(row["layer"]), int(row["head"])
            value = float(row[field])
            if (row["split"] != "train" or head in scores or head not in ALL_HEADS
                    or not math.isfinite(value)):
                raise ValueError(f"{path} 训练集头评分异常：{head}")
            scores[head] = -value if field == "rank" else value
    return scores


def probe_groups(csv_dir, suffix, pretrained, override, k, seeds):
    """换景、B1/B2、B3 共用相同的头集合和随机池。"""
    ltc = LTC_HEADS_BY_WEIGHT[resolve_weight(pretrained)]
    if override:
        ltc = [tuple(map(int, pair.split(","))) for pair in override.split(";") if pair.strip()]
    scores = [load_scores(csv_dir / f"head_scores_bg_{side}{suffix}.csv", "rank")
              for side in ("water", "land")]
    result = build_sets(k, *scores, ltc, random_seeds=seeds)
    if result["k_eff"] != k:
        raise ValueError(f"候选不足，请统一调整 k 至 {result['k_eff']} 并重跑各组")
    return {"baseline": [], **{name: arm["heads"] for name, arm in result["sets"].items()}}


def heads_hash(heads) -> str:
    """头集合的确定性哈希（排序后取 sha1 前 12 位）。"""
    s = "|".join(f"L{l}H{h}" for l, h in sorted(set(heads)))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def top_k(scores: dict, k: int):
    return [h for h, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]


def build_union(water_set, land_set, k, mode, water_scores, land_scores):
    """恰好 k 头的并集（候选不足时由调用方先降 k）。"""
    candidates = list(dict.fromkeys(water_set + land_set))
    if mode == "alternate":
        out = []
        for i in range(k):
            for lst in (water_set, land_set):
                if i < len(lst) and lst[i] not in out:
                    out.append(lst[i])
                    if len(out) == k:
                        return out
        return out
    if mode == "raw":
        def score(h):
            return max(water_scores.get(h, -1e9), land_scores.get(h, -1e9))
    elif mode == "rank_norm":
        def norm(d):
            ranked = sorted(d.items(), key=lambda kv: -kv[1])
            n = len(ranked)
            return {h: 1.0 - i / n for i, (h, _) in enumerate(ranked)}
        wn, ln = norm(water_scores), norm(land_scores)

        def score(h):
            return max(wn.get(h, -1.0), ln.get(h, -1.0))
    else:
        raise ValueError(f"未知 union mode: {mode}")
    return sorted(candidates, key=score, reverse=True)[:k]


def build_sets(k, water_scores, land_scores, ltc_heads, union_mode="alternate",
               random_seeds=(0, 1, 2), all_heads=None):
    """返回 dict：k_requested / k_eff / sets / note。

    sets 每项：{heads, hash, n_heads, role}
    """
    if not water_scores or not land_scores:
        raise ValueError("水面与陆地均需提供候选头")
    if k <= 0 or not ltc_heads or len(set(ltc_heads[:k])) != len(ltc_heads[:k]):
        raise ValueError(f"LTC 需要 {k} 个互异的候选头，请检查 k 和头列表")
    water_set = top_k(water_scores, k)
    land_set = top_k(land_scores, k)
    candidates = list(dict.fromkeys(water_set + land_set))
    k_eff = min(k, len(water_set), len(land_set), len(ltc_heads))
    note = ""
    if k_eff < k:
        note = f"单组候选不足 k={k}，各组统一降至 {k_eff}"
        water_set = top_k(water_scores, k_eff)
        land_set = top_k(land_scores, k_eff)
        candidates = list(dict.fromkeys(water_set + land_set))

    union = build_union(water_set, land_set, k_eff, union_mode,
                        water_scores, land_scores)
    ltc = list(ltc_heads[:k_eff])
    excluded = set(candidates)
    pool = [h for h in (ALL_HEADS if all_heads is None else all_heads) if h not in excluded]

    sets = {
        "water": dict(heads=water_set, role="单独臂（水面负组）"),
        "land": dict(heads=land_set, role="单独臂（陆地负组）"),
        "union": dict(heads=union, role=f"并集（{union_mode}）"),
        "ltc": dict(heads=ltc, role="LTC 对照"),
    }
    for seed in random_seeds:
        sets[f"random_seed{seed}"] = dict(
            heads=random.Random(seed).sample(pool, k_eff), role=f"随机（seed={seed}）")
    for name, s in sets.items():
        s["hash"] = heads_hash(s["heads"])
        s["n_heads"] = len(s["heads"])
        s["k_requested"] = k
        s["k_eff"] = k_eff
        s["note"] = note
    return dict(k_requested=k, k_eff=k_eff, sets=sets, note=note)


if __name__ == "__main__":
    # 生成 pilot_heads.csv（手册 S61 产出）

    ROOT = Path(__file__).resolve().parents[3]
    CSV_DIR = ROOT / "code" / "results" / "csv"

    water = load_scores(CSV_DIR / "head_scores_bg_water.csv")
    land = load_scores(CSV_DIR / "head_scores_bg_land.csv")

    rows = []
    for k in (1, 2, 3, 5):
        for mode in ("alternate", "rank_norm", "raw"):
            res = build_sets(k, water, land, LTC_OPENAI, union_mode=mode)
            for name, s in res["sets"].items():
                if name.startswith("random") and mode != "alternate":
                    continue            # 随机与并集规则无关，只记一次
                rows.append({
                    "k_requested": k, "k_eff": res["k_eff"], "set": name,
                    "union_mode": mode if name == "union" else "",
                    "heads": "|".join(f"L{l}H{h}" for l, h in s["heads"]),
                    "n_heads": s["n_heads"], "hash": s["hash"], "role": s["role"],
                    "note": res["note"],
                })
    out = CSV_DIR / "pilot_heads.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"OK -> {out}（{len(rows)} 行）")
