# -*- coding: utf-8 -*-
"""早期 OpenAI 实验账本审计：检查 results/csv 的数字是否可溯源、口径是否一致。

在 PyCharm 里：右键本文件 → Run '30_audit_results'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe（纯 CPU，不加载模型）。

【检查项】
    1. 必备 CSV 是否存在；
    2. baseline 与 B0 记录一致（val 79.32%、test 79.43%）；
    3. 同 k 规则：shortcut_sets 中 water/land/ltc/union 的头数都等于 k，且头集合去重；
    4. test 只评一次：shortcut_sets_test 与换景/背景识别 test 行的 run_id 唯一；
    5. 复评 baseline 与原评分逐位一致（换景 / 背景识别）；
    6. 同一 CSV 内 (run_id, method) 无重复；
    7. 指标范围 [0,1]。

【输出】
    code/results/audit_report.md
    退出码：有 FAIL 时为 1，否则 0。

【假设】（若相关字段缺失，按以下假设处理并在报告中注明）
    - baseline 不在 shortcut_sets_*.csv 中（23 只评未落行），改从 baseline_*.csv 读取；
    - 换景/背景识别的复评 baseline 与原始 CSV 的对应行按 (split, direction/set) 匹配。
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "code" / "results" / "csv"
OUT = ROOT / "code" / "results" / "audit_report.md"

results = []           # (level, name, detail)


def check(name, ok, detail="", warn_only=False):
    level = "PASS" if ok else ("WARN" if warn_only else "FAIL")
    results.append((level, name, detail))
    print(f"[{level}] {name} {detail}")


def read(name):
    p = CSV_DIR / name
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_heads(s):
    if not s or s == "—":
        return set()
    out = set()
    for h in s.split("|"):
        if h and h.startswith("L") and "H" in h:
            layer = int(h[1:].split("H")[0])
            head = int(h.split("H")[1])
            out.add((layer, head))
    return out


def heads_ok(rows, split):
    k = 2
    run_ids = {r["run_id"] for r in rows}
    check(f"{split}: 只保留 bg 选头 run", len(run_ids) == 1,
          f"run_ids={run_ids}")
    for method in ("water", "land", "ltc", "union_alternate"):
        hit = [r for r in rows if r["method"] == method]
        if not hit:
            check(f"{split}/{method}: 行存在", False)
            continue
        heads = parse_heads(hit[0]["heads"])
        check(f"{split}/{method}: 头数 == k({k}) 且去重", len(heads) == k,
              f"heads={sorted(heads)}")
    union = [r for r in rows if r["method"] == "union_alternate"]
    ltc = [r for r in rows if r["method"] == "ltc"]
    if union and ltc:
        same = parse_heads(union[0]["heads"]) == parse_heads(ltc[0]["heads"])
        check(f"{split}: 并集与 LTC 同集合（k=2）", same,
              "k=2 时两捷径共有头导致重合，注释已说明", warn_only=not same)


def main():
    # 1. 必备文件
    required = [
        "baseline_val.csv", "baseline_test.csv", "group_stats.csv",
        "swap_score.csv", "swap_score_intervene.csv",
        "bg_probe.csv", "bg_probe_intervene.csv",
        "head_scores_bg_water.csv", "head_scores_bg_land.csv",
        "stability_spearman.csv",
        "shortcut_sets_val.csv", "shortcut_sets_test.csv",
    ]
    missing = [f for f in required if not (CSV_DIR / f).exists()]
    check("必备 CSV 齐全", not missing, f"缺失={missing}")

    # 2. baseline 与 B0 一致
    for split, fname, exp_acc, exp_n in (
            ("val", "baseline_val.csv", 0.793161, 1199),
            ("test", "baseline_test.csv", 0.794270, 5794)):
        rows = read(fname)
        if not rows:
            check(f"baseline_{split}: 可读", False)
            continue
        r = rows[0]
        check(f"baseline_{split}: overall {exp_acc:.4f}",
              abs(float(r["overall_acc"]) - exp_acc) < 1e-6,
              f"实际 {float(r['overall_acc']):.6f}")
        check(f"baseline_{split}: n={exp_n}", int(r["n_total"]) == exp_n,
              f"实际 {r['n_total']}")

    # 3. shortcut_sets 同 k
    for split, fname in (("val", "shortcut_sets_val.csv"), ("test", "shortcut_sets_test.csv")):
        rows = read(fname)
        if not rows:
            check(f"{fname}: 可读", False)
            continue
        rows = [r for r in rows if "_bg_score_" in r["run_id"]
                and r["k_requested"] == "2"]
        heads_ok(rows, split)

    # 4. test 只评一次（run_id 唯一）
    for fname, tag in (("shortcut_sets_test.csv", "test 主评测"),
                       ("swap_score_intervene.csv", "换景复评"),
                       ("bg_probe_intervene.csv", "背景识别复评")):
        rows = read(fname)
        if not rows:
            check(f"{tag}: 可读", False)
            continue
        test_rows = [r for r in rows if r.get("split") == "test"]
        if not test_rows:
            check(f"{tag}: 有 test 行", False, warn_only=True)
            continue
        run_ids = {r["run_id"] for r in test_rows}
        check(f"{tag}: test run_id 唯一（只评一次）", len(run_ids) == 1,
              f"run_ids={run_ids}")

    # 5. 复评 baseline 与原评分一致
    swap_orig = read("swap_score.csv") or []
    swap_re = read("swap_score_intervene.csv") or []
    for direction in ("to_water", "to_land"):
        o = [r for r in swap_orig if r["split"] == "test" and r["direction"] == direction]
        b = [r for r in swap_re if r["split"] == "test" and r["direction"] == direction
             and r["method"] == "baseline"]
        if o and b:
            ok = (abs(float(o[0]["delta_margin"]) - float(b[0]["delta_margin"])) < 1e-9
                  and abs(float(o[0]["flip_rate"]) - float(b[0]["flip_rate"])) < 1e-9)
            check(f"换景 test/{direction}: baseline 与原评分一致", ok,
                  f"原 {o[0]['delta_margin']}/{o[0]['flip_rate']} vs 复评 "
                  f"{b[0]['delta_margin']}/{b[0]['flip_rate']}")

    bg_orig = read("bg_probe.csv") or []
    bg_re = read("bg_probe_intervene.csv") or []
    for set_name, orig_name in (("B1 原图", "original"), ("B2 去前景", "foreground_removed")):
        o = [r for r in bg_orig if r["split"] == "val" and r["set"] == orig_name]
        b = [r for r in bg_re if r["split"] == "val" and r["set_name"] == set_name
             and r["method"] == "baseline"]
        if o and b and o[0]["bg_acc"]:
            ok = abs(float(o[0]["bg_acc"]) - float(b[0]["bg_acc"])) < 1e-9
            check(f"背景识别 val/{set_name}: baseline 与原基线一致", ok,
                  f"原 {o[0]['bg_acc']} vs 复评 {b[0]['bg_acc']}")

    # 6. 主键无重复（按 CSV 类型选主键）；7. 比例类指标范围 [0,1]
    RATIO_COLS = {"overall", "overall_acc", "wga", "flip_rate", "bg_acc",
                  "acc_water_bg", "acc_land_bg", "pred_water_rate",
                  "flip_to_bg_class", "error_rate", "flip_rate_orig_correct"}

    def primary_keys(rows):
        """按 CSV 类型选主键；返回 None 表示不做唯一性检查。"""
        if not rows:
            return None
        r0 = rows[0]
        if "img_id" in r0:
            return [(r.get("run_id", ""), r["img_id"]) for r in rows]
        if "layer" in r0 and "head" in r0:
            return [(r.get("run_id", ""), r["layer"], r["head"]) for r in rows]
        if "repeat" in r0:
            return [(r.get("run_id", ""), r["direction"], r["repeat"]) for r in rows]
        if "set_name" in r0:
            return [(r.get("run_id", ""), r["method"], r["split"], r["set_name"])
                    for r in rows]
        if "direction" in r0 and "method" in r0:
            return [(r.get("run_id", ""), r["method"], r["split"], r["direction"])
                    for r in rows]
        if "method" in r0:
            return [(r.get("run_id", ""), r["method"], r.get("split", ""),
                     r.get("k_requested", ""), r.get("seed", "")) for r in rows]
        return None

    for fname in sorted(p.name for p in CSV_DIR.glob("*.csv")):
        rows = read(fname)
        if not rows:
            continue
        keys = primary_keys(rows)
        if keys is not None:
            dup = len(keys) - len(set(keys))
            check(f"{fname}: 主键无重复", dup == 0, f"重复 {dup} 条")
        vals = []
        for col in RATIO_COLS:
            for r in rows:
                if col in r and r[col] not in ("", None):
                    try:
                        vals.append(float(r[col]))
                    except ValueError:
                        pass
        bad = [v for v in vals if not (-1e-6 <= v <= 1.0 + 1e-6)]
        check(f"{fname}: 比例类指标范围 [0,1]", not bad, f"越界 {len(bad)} 个")

    # 汇总
    n_pass = sum(1 for lv, _, _ in results if lv == "PASS")
    n_warn = sum(1 for lv, _, _ in results if lv == "WARN")
    n_fail = sum(1 for lv, _, _ in results if lv == "FAIL")
    lines = [
        "# 实验账本审计报告",
        "",
        f"- PASS: {n_pass}",
        f"- WARN: {n_warn}",
        f"- FAIL: {n_fail}",
        "",
        "| 级别 | 检查项 | 细节 |",
        "|---|---|---|",
    ]
    for lv, name, detail in results:
        lines.append(f"| {lv} | {name} | {detail} |")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n审计完成：PASS {n_pass} / WARN {n_warn} / FAIL {n_fail} → {OUT}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
