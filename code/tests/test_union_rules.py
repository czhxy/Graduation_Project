# -*- coding: utf-8 -*-
"""单元测试：并集构造规则（23_eval_shortcut_sets.py::build_union）。

在 PyCharm 里：右键本文件 → Run 'test_union_rules'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（纯 CPU，无模型）。

覆盖：
    1. 三种规则（alternate / raw / rank_norm）都返回恰好 k 头且去重；
    2. 候选不足时返回 min(k, |候选|)；
    3. alternate 保证两条捷径都有代表；
    4. raw 按原始分数取「任一组最高」；
    5. rank_norm 用组内排名归一化，避免尺度偏差。
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "eval23", ROOT / "code" / "scripts" / "23_eval_shortcut_sets.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
build_union = mod.build_union

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


water_scores = {(11, 3): 0.50, (11, 6): 0.40, (9, 7): 0.30, (11, 7): 0.20}
land_scores = {(11, 9): 0.45, (11, 3): 0.20, (11, 1): 0.30, (9, 7): 0.25}
water_set = [(11, 3), (11, 6), (9, 7)]
land_set = [(11, 9), (11, 3), (11, 1)]

for mode in ("alternate", "raw", "rank_norm"):
    for k in (1, 2, 3):
        u = build_union(water_set, land_set, k, mode, water_scores, land_scores)
        check(f"{mode} k={k}: 恰好 k 头", len(u) == k, f"{u}")
        check(f"{mode} k={k}: 去重", len(set(u)) == len(u), f"{u}")

# alternate：w1, l1, w2, l2 …（去重后截 k）
u = build_union(water_set, land_set, 3, "alternate", water_scores, land_scores)
check("alternate k=3 同时含两组头",
      any(h in water_set for h in u) and any(h in land_set for h in u), f"{u}")

# raw：按任一组最高原始分取
u = build_union(water_set, land_set, 2, "raw", water_scores, land_scores)
expect = sorted(u, key=lambda h: -max(water_scores.get(h, -1e9),
                                     land_scores.get(h, -1e9)))
check("raw k=2 按原始分数排序", u == expect, f"{u}")

# rank_norm：两组分数尺度不同时应混合，而不是全取一组
water_big = {(11, 3): 100.0, (11, 6): 90.0, (9, 7): 80.0}
land_small = {(11, 9): 0.9, (11, 3): 0.8, (11, 1): 0.7}
u = build_union([(11, 3), (11, 6), (9, 7)], [(11, 9), (11, 3), (11, 1)],
                2, "rank_norm", water_big, land_small)
check("rank_norm 消除尺度偏差（含两组头）",
      any(h in land_small for h in u) and any(h in water_big for h in u), f"{u}")

# 候选不足：两组完全相同 → 返回 1 头
same = [(0, 0)]
u = build_union(same, same, 3, "alternate", {(0, 0): 1.0}, {(0, 0): 1.0})
check("候选不足时返回 min(k, |候选|)", u == [(0, 0)], f"{u}")

print(f"\n结果：{'全部通过' if not fails else '失败 ' + str(fails)}")
sys.exit(1 if fails else 0)
