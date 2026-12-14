# -*- coding: utf-8 -*-
"""
51_supplementary_contrast.py —— 导师要求的补充对照实验（LAION，仅 val）

覆盖三组对照（统一 LAION 权重 + PRS 分解 + 同操作）：
  1) k = 2/3/4/5：water / land / union / random(3 seeds)，各跑 MA 与 MA+KI；
  2) LTC 2 头 [(10,10),(11,3)] vs 3 头 [(10,10),(11,3),(11,6)]，各跑 MA 与 MA+KI；
  3) baseline。

纪律：
  - 只跑 val，不重跑 test。
  - 不改动 47_eval_ma_ki_sets.py 的已有结果；本脚本单独输出 CSV/日志/图。
  - KI 目标头固定 Z_Y=[(11,5),(10,2)]、accept_no=2，与方案B一致。

用法（在项目根目录或任意目录均可）：
  F:\\anaconda\\envs\\ltc\\python.exe code/scripts/51_supplementary_contrast.py

产物：
  code/results/csv/supplementary_contrast_val_laion.csv
  code/results/logs/20261206_supplementary_val_k2to5_accept2.txt
  code/results/figures/w13/supplementary_contrast_val.png
  paper/00_开题/补充对照实验_2026-12-06.md（自动汇总）
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from src.eval import maki
from src.eval.maki import CSV, LOG, MODES
from src.intervene.select_heads import ALL_HEADS
from src.ltc_heads import LTC_LAION

FIG = ROOT / "code" / "results" / "figures" / "w13"
PAPER = ROOT / "paper" / "00_开题"
PAPER_FIG = ROOT / "paper" / "03_图表"

KS = [2, 3, 4, 5]


def random_heads(k, seed, pool, ki_target):
    """同 k 随机头；避开 KI 目标头，避免「先消融再注入」的语义重叠。"""
    rng = random.Random(seed)
    for _ in range(200):
        heads = rng.sample(pool, k)
        if not any(h in ki_target for h in heads):
            return heads
    raise ValueError("无法抽到与 KI 目标头互斥的随机组")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k", choices=["laion2b_s34b_b88k"])
    ap.add_argument("--pkl-dir", default=str(maki.LTC_DIR / "output_dir_laion"))
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    run_id = f"20261206_supplementary_{args.split}_k2to5_accept{maki.ACCEPT_NO}"
    LOG.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    logf = open(LOG / f"{run_id}.txt", "w", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    log(f"=== 补充对照实验（{args.split}，LAION）===")
    log(f"run_id={run_id} | k={KS} | KI target={maki.KI_TARGET} | accept_no={maki.ACCEPT_NO}")
    log(f"LTC 头：2 头={LTC_LAION[:2]}，3 头={LTC_LAION}")

    arms = {}
    for k in KS:
        selected = maki.direction_arms(k)
        excluded = set(selected["water"] + selected["land"])
        pool = [h for h in ALL_HEADS if h not in excluded]
        for seed in args.random_seeds:
            selected[f"random_seed{seed}"] = random_heads(k, seed, pool, set(maki.KI_TARGET))
        arms.update({f"{name}_k{k}": heads for name, heads in selected.items()})
    arms.update(ltc2=LTC_LAION[:2], ltc3=LTC_LAION)
    rows = maki.evaluate_arms(args, run_id, arms, log, baseline_name="MA-baseline")

    # ---- 写 CSV ----
    out = CSV / "supplementary_contrast_val_laion.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    log(f"csv -> {out} ({len(rows)} rows)")

    # ---- 汇总：k 曲线 + LTC 2/3 对比 ----
    def get(method, mode, k=None):
        for r in rows:
            if r["method"] == f"{mode}-{method}" and (k is None or r["k"] == k):
                return r
        return None

    summary = ["# 补充对照实验（LAION，val，2026-12-06）", "",
               f"- run_id：`{run_id}`",
               f"- 权重：`{args.pretrained}`；PRS 分解；KI 目标头 `{maki.KI_TARGET}`、accept_no={maki.ACCEPT_NO}",
               "- 仅 val；test 未重跑。", "",
               "## 1. 不同 k 的主结果（MA+KI）", "",
               "| k | union 总体/WGA | water 总体/WGA | land 总体/WGA | random 总体/WGA |",
               "|---|---|---|---|---|"]
    for k in KS:
        u = get(f"union_k{k}", "MA+KI")
        w = get(f"water_k{k}", "MA+KI")
        l = get(f"land_k{k}", "MA+KI")
        rr = [get(f"random_seed{s}_k{k}", "MA+KI") for s in args.random_seeds]
        rr = [x for x in rr if x]
        r_avg = np.mean([x["overall"] for x in rr]) if rr else float("nan")
        r_wga = np.mean([x["wga"] for x in rr]) if rr else float("nan")
        r_sd = np.std([x["wga"] for x in rr]) if rr else float("nan")
        summary.append(
            f"| {k} | {u['overall']*100:.2f}/{u['wga']*100:.2f} | "
            f"{w['overall']*100:.2f}/{w['wga']*100:.2f} | "
            f"{l['overall']*100:.2f}/{l['wga']*100:.2f} | "
            f"{r_avg*100:.2f}/{r_wga*100:.2f}±{r_sd*100:.2f} |")
    summary += ["", "## 2. LTC 2 头 vs 3 头", "",
                "| 模式 | 2 头 总体/WGA | 3 头 总体/WGA |", "|---|---|---|"]
    for mode in MODES:
        a, b = get("ltc2", mode), get("ltc3", mode)
        summary.append(f"| {mode} | {a['overall']*100:.2f}/{a['wga']*100:.2f} | "
                       f"{b['overall']*100:.2f}/{b['wga']*100:.2f} |")
    summary += ["", "## 3. MA-only vs MA+KI（union，k=3）", ""]
    a = get("union_k3", "MA")
    b = get("union_k3", "MA+KI")
    summary.append(f"- MA-only：{a['overall']*100:.2f}/{a['wga']*100:.2f}")
    summary.append(f"- MA+KI：{b['overall']*100:.2f}/{b['wga']*100:.2f}")
    (PAPER / "补充对照实验_2026-12-06.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    log(f"summary -> {PAPER / '补充对照实验_2026-12-06.md'}")

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        colors = {"union": "#1f77b4", "water": "#2ca02c", "land": "#ff7f0e"}
        for ax, metric, title in [(axes[0], "wga", "Worst-group accuracy"),
                                  (axes[1], "overall", "Overall accuracy")]:
            for arm in ["union", "water", "land"]:
                xs, ys = [], []
                for k in KS:
                    r = get(f"{arm}_k{k}", "MA+KI")
                    if r:
                        xs.append(k)
                        ys.append(r[metric] * 100)
                ax.plot(xs, ys, marker="o", label=arm, color=colors[arm])
            # random 均值 ± std（WGA 才画误差条）
            xs, ys, es = [], [], []
            for k in KS:
                vals = [get(f"random_seed{s}_k{k}", "MA+KI") for s in args.random_seeds]
                vals = [v[metric] for v in vals if v]
                if vals:
                    xs.append(k)
                    ys.append(np.mean(vals) * 100)
                    es.append(np.std(vals) * 100)
            ax.errorbar(xs, ys, yerr=es, marker="s", capsize=3,
                        label="random (mean±sd)", color="gray", alpha=0.8)
            ltc = get("ltc3", "MA+KI")
            if ltc:
                ax.axhline(ltc[metric] * 100, ls="--", color="crimson", lw=1.2,
                           label="LTC 3 heads (k=3)")
            ax.set_xlabel("k (number of ablated heads)")
            ax.set_ylabel(f"{title} (%)")
            ax.set_title(f"LAION val · {title} · MA+KI")
            ax.set_xticks(KS)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

        # LTC 2 vs 3（WGA）
        ax = axes[2]
        width = 0.35
        x = np.arange(2)
        for i, mode in enumerate(MODES):
            vals = [get("ltc2", mode)["wga"] * 100, get("ltc3", mode)["wga"] * 100]
            ax.bar(x + (i - 0.5) * width, vals, width, label=mode)
            for xi, v in zip(x + (i - 0.5) * width, vals):
                ax.text(xi, v + 0.2, f"{v:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["2 heads", "3 heads"])
        ax.set_ylabel("Worst-group accuracy (%)")
        ax.set_title("LTC: 2 vs 3 heads (LAION val)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        figpath = FIG / "supplementary_contrast_val.png"
        fig.savefig(figpath, dpi=200)
        # 按项目约定，交付用图另存到 paper/03_图表/（code/results/figures 被 gitignore）
        PAPER_FIG.mkdir(parents=True, exist_ok=True)
        paper_figpath = PAPER_FIG / "fig_supplementary_contrast_val.png"
        fig.savefig(paper_figpath, dpi=200)
        log(f"figure -> {figpath}")
        log(f"figure -> {paper_figpath}")
    except Exception as e:  # 画图失败不影响实验数据
        log(f"[WARN] 画图跳过：{e}")

    logf.close()


if __name__ == "__main__":
    main()
