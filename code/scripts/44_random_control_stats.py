# -*- coding: utf-8 -*-
"""
44_random_control_stats.py —— 主线 k=2 并集抑制的随机头对照统计

口径：
  - 主线：k=2、前向 mean ablation、union[alternate] 头集合 L11H3|L11H9（OpenAI 版）；
  - 随机对照：同 k、同操作，只把选中的 2 个头换成随机头；
  - test：沿用 W11 预注册的 seeds 0/1/2（不重跑 test）；
  - val：2026-12-01 新跑 seeds 42/43/44（`random_control_val_seeds42-44.csv`）。
  - 均值±标准差用样本标准差（ddof=1）。

输出：
  code/results/csv/random_control.csv         汇总（union / random mean±std / delta）
  code/results/csv/random_control_detail.csv  逐种子明细
  code/results/logs/random_control_stats.txt
"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
LOG = ROOT / "code" / "results" / "logs" / "random_control_stats.txt"

GROUPS = ["g0", "g1", "g2", "g3"]
GROUP_NAMES = {
    "g0": "landbird_on_land",
    "g1": "landbird_on_water",
    "g2": "waterbird_on_land",
    "g3": "waterbird_on_water",
}


def read(name):
    with open(CSV / name, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{x * 100:.2f}%"


def main():
    logf = open(LOG, "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    val_rows = read("random_control_val_seeds42-44.csv")
    test_rows = read("shortcut_sets_test.csv")

    def pick(rows, method, k="2"):
        return [r for r in rows
                if r.get("method") == method and r.get("k_requested", r.get("k", "")) == k]

    # 主线 union + 随机 seeds
    data = {}
    val_union = pick(val_rows, "union_alternate")[0]
    val_rand = [r for r in val_rows if r["method"].startswith("random_seed")]
    test_union = pick(test_rows, "union_alternate")[0]
    test_rand = [r for r in test_rows if r["method"].startswith("random_seed")]

    for split, union, rand in [("val", val_union, val_rand), ("test", test_union, test_rand)]:
        data[split] = {"union": union, "rand": sorted(rand, key=lambda r: int(r["seed"]))}

    summary, detail = [], []
    log("=== 主线 k=2 并集 vs 随机头对照 ===")
    log("口径：k=2、mean ablation；val seeds 42/43/44，test seeds 0/1/2（test 不重跑）")

    for split in ("val", "test"):
        union = data[split]["union"]
        rand = data[split]["rand"]
        log(f"\n[{split}] union heads={union['heads']} | random seeds={[r['seed'] for r in rand]}")

        for r in [union] + rand:
            detail.append({
                "split": split, "method": r["method"], "seed": r.get("seed", ""),
                "heads": r["heads"], "k": r.get("k_eff", r.get("k", "")),
                "overall": r["overall"], "wga": r["wga"],
                **{g: r[g] for g in GROUPS},
            })

        def stats(rows, col):
            vals = [float(r[col]) for r in rows]
            return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)

        row = {"split": split, "k": 2, "n_seeds": len(rand),
               "union_heads": union["heads"],
               "random_seeds": ",".join(r["seed"] for r in rand)}
        for col in ["overall", "wga"] + GROUPS:
            um, us = stats([union], col)
            rm, rs = stats(rand, col)
            row[f"{col}_union"] = round(um, 4)
            row[f"{col}_union_std"] = round(us, 4)
            row[f"{col}_random_mean"] = round(rm, 4)
            row[f"{col}_random_std"] = round(rs, 4)
            row[f"{col}_delta"] = round(um - rm, 4)
        summary.append(row)

        log(f"  union     overall {pct(row['overall_union'])} | WGA {pct(row['wga_union'])}")
        log(f"  random    overall {pct(row['overall_random_mean'])}±{row['overall_random_std']*100:.2f}pp | "
            f"WGA {pct(row['wga_random_mean'])}±{row['wga_random_std']*100:.2f}pp")
        log(f"  delta     overall {row['overall_delta']*100:+.2f}pp | WGA {row['wga_delta']*100:+.2f}pp")
        for g in GROUPS:
            log(f"    {GROUP_NAMES[g]:20s} union {pct(row[g+'_union'])} | "
                f"random {pct(row[g+'_random_mean'])}±{row[g+'_random_std']*100:.2f}pp | "
                f"delta {row[g+'_delta']*100:+.2f}pp")

    with open(CSV / "random_control.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    with open(CSV / "random_control_detail.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)

    log(f"\ncsv -> {CSV / 'random_control.csv'}")
    log(f"csv -> {CSV / 'random_control_detail.csv'}")
    log(f"log -> {LOG}")
    logf.close()


if __name__ == "__main__":
    main()
