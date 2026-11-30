# -*- coding: utf-8 -*-
"""W10 / S63：验证集选 k（规则写进脚本，不手挑）。

规则（执行手册 S63）
--------------------
在验证集上扫 k，取「**最差组提升 ≥ 2pp 且总体下降 ≤ 1pp**」的**最小** k；
约束 `k ≤ min(|P_S^water|, |P_S^land|, |P_S^LTC|)`（本数据 LTC 只有 3 头 → k≤3）。
并集按分数/交替规则取 top-k；若 |U| < k，降 k 后重跑所有组。

若所有 k 都不满足：按手册**降低门槛**并记录，**不许**改成“挑最好的那个 k”。

用法
----
    python code/src/eval/select_k.py   # 读 shortcut_sets_val.csv，写 k_scan_val.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[3]
CSV_DIR = ROOT / "code" / "results" / "csv"


def select_k(rows, baseline_overall, baseline_wga, min_wga_gain=0.02,
             max_overall_drop=0.01, max_k=None):
    """rows: [(k, overall, wga)]；返回 (k, 诊断列表, 是否降门槛)。"""
    diag = []
    for k, overall, wga in sorted(rows):
        gain = wga - baseline_wga
        drop = baseline_overall - overall          # >0 表示总体下降
        ok = (gain >= min_wga_gain - 1e-12) and (drop <= max_overall_drop + 1e-12)
        if max_k is not None and k > max_k:
            ok = False
        diag.append(dict(k=k, overall=overall, wga=wga,
                         wga_gain=gain, overall_delta=-drop,
                         satisfies=ok, max_k=max_k))
    passing = [d for d in diag if d["satisfies"]]
    if passing:
        return passing[0]["k"], diag, False
    # 手册：所有 k 都不满足 → 降低门槛（先降 WGA 门槛到 1pp，再 0.5pp），记录
    for lower in (0.01, 0.005):
        passing = [d for d in diag
                   if d["wga_gain"] >= lower - 1e-12
                   and d["overall_delta"] >= -max_overall_drop - 1e-12
                   and (max_k is None or d["k"] <= max_k)]
        if passing:
            return passing[0]["k"], diag, True
    return None, diag, True


def main():
    with open(CSV_DIR / "shortcut_sets_val.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if "_bg_score_" in r["run_id"] and r["method"] == "union_alternate"]
    base = list(csv.DictReader(open(CSV_DIR / "baseline_val.csv",
                                    encoding="utf-8")))[0]
    b_overall, b_wga = float(base["overall_acc"]), float(base["wga"])

    curve = [(int(r["k_requested"]), float(r["overall"]), float(r["wga"]))
             for r in rows]
    # 约束：k ≤ |P_S^LTC| = 3
    k, diag, relaxed = select_k(curve, b_overall, b_wga, max_k=3)

    out_rows = []
    for d in diag:
        out_rows.append({
            "k": d["k"], "set": "union_alternate",
            "overall": f"{d['overall']:.6f}", "wga": f"{d['wga']:.6f}",
            "wga_gain_pp": f"{d['wga_gain'] * 100:+.2f}",
            "overall_delta_pp": f"{d['overall_delta'] * 100:+.2f}",
            "satisfies": int(d["satisfies"]),
            "max_k": d["max_k"],
            "note": ("满足规则" if d["satisfies"] else
                     "不满足（WGA<+2pp 或 总体下降>1pp 或 k>3）"),
        })
    with open(CSV_DIR / "k_scan_val.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"baseline：overall {b_overall:.4f} / WGA {b_wga:.4f}（val，k≤3）")
    for d in diag:
        print(f"  k={d['k']}: overall {d['overall']:.4f}"
              f"（{d['overall_delta'] * 100:+.2f}pp） WGA {d['wga']:.4f}"
              f"（{d['wga_gain'] * 100:+.2f}pp）"
              + ("  ✅" if d["satisfies"] else ""))
    if k is None:
        print("所有 k 均不满足规则；已按手册降低门槛仍无解。")
    else:
        print(f"\nS63 规则解：k = {k}" + ("（已按手册降低门槛）" if relaxed else "（原始门槛）"))
        if k == 1:
            print("注意：k=1 时 water/land/union/LTC 都是同一头 L11H3，六组退化；"
                  "k=2 同样满足规则但并集与 LTC 同集合；k=3 的并集 WGA 提升不足 2pp。"
                  "该取舍需与导师确认（见 W10 报告）。")


if __name__ == "__main__":
    main()
