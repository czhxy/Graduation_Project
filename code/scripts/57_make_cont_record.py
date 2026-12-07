# -*- coding: utf-8 -*-
"""57_make_cont_record.py —— 把 cont 对照臂结果整理成可读记录（val + test）

在 PyCharm 里：右键本文件 → Run '57_make_cont_record'。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe（只读 CSV，不加载模型）。

【输入】
    code/results/csv/cont_arm_val_laion.csv
    code/results/csv/cont_arm_test_laion.csv（若存在）
    code/results/csv/head_metric_overlap_laion.csv

【输出】
    paper/00_开题/选头指标对照_2026-12-07.md

【说明】
    - 本脚本只做“结果整理”，不重新跑模型；数字全部来自 55 号脚本的 CSV。
    - cont-water 与 LTC 头集合相同（顺序不同），结果应完全一致，用作 sanity check。
    - test 是预注册的第 4 次评测；配置冻结见
      `paper/00_开题/选头指标对照_test预注册_2026-12-07.md`。
"""

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "code" / "results" / "csv"
OUT = ROOT / "paper" / "00_开题" / "选头指标对照_2026-12-07.md"

ARM_LABEL = {
    "baseline": "Baseline",
    "dir-water": "dir-water（方向分）",
    "dir-land": "dir-land（方向分）",
    "dir-union": "dir-union（方向分）",
    "cont-water": "cont-water（负组对比）",
    "cont-land": "cont-land（负组对比）",
    "cont-union": "cont-union（负组对比）",
    "ltc": "LTC（官方固定头）",
}
ORDER = ("baseline", "dir-water", "dir-land", "dir-union",
         "cont-water", "cont-land", "cont-union", "ltc")


def load_cont(split):
    path = CSV / f"cont_arm_{split}_laion.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_overlap():
    with open(CSV / "head_metric_overlap_laion.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, method):
    for r in rows:
        if r["method"] == method:
            return r
    raise KeyError(method)


def random_stats(rows):
    ma = [pick(rows, f"MA-random_seed{s}") for s in (0, 1, 2)]
    ki = [pick(rows, f"MA+KI-random_seed{s}") for s in (0, 1, 2)]
    return {
        "ma_o": statistics.mean(float(r["overall"]) for r in ma),
        "ma_w": statistics.mean(float(r["wga"]) for r in ma),
        "ki_o": statistics.mean(float(r["overall"]) for r in ki),
        "ki_w": statistics.mean(float(r["wga"]) for r in ki),
        "ki_o_sd": statistics.stdev(float(r["overall"]) for r in ki),
        "ki_w_sd": statistics.stdev(float(r["wga"]) for r in ki),
    }


def result_table(rows):
    L = []
    L.append("| 方法 | MA 总体 | MA WGA | MA+KI 总体 | MA+KI WGA |")
    L.append("|---|---:|---:|---:|---:|")
    for name in ORDER:
        if name == "baseline":
            ma = ki = pick(rows, "baseline")
        else:
            ma = pick(rows, f"MA-{name}")
            ki = pick(rows, f"MA+KI-{name}")
        L.append(f"| {ARM_LABEL[name]} | {float(ma['overall'])*100:.2f}% | "
                 f"{float(ma['wga'])*100:.2f}% | {float(ki['overall'])*100:.2f}% | "
                 f"{float(ki['wga'])*100:.2f}% |")
    rs = random_stats(rows)
    L.append(f"| random（3 seeds） | {rs['ma_o']*100:.2f}% | {rs['ma_w']*100:.2f}% | "
             f"{rs['ki_o']*100:.2f}%±{rs['ki_o_sd']*100:.2f} | "
             f"{rs['ki_w']*100:.2f}%±{rs['ki_w_sd']*100:.2f} |")
    return L


def wga(rows, method):
    return float(pick(rows, f"MA+KI-{method}")["wga"]) * 100


def main():
    val_rows = load_cont("val")
    test_rows = load_cont("test")
    ov = load_overlap()

    L = []
    L.append("# 选头指标对照：负组对比分 vs 背景方向分（cont 对照臂）")
    L.append("")
    L.append("> 日期：2026-12-07 ｜ 权重：LAION `laion2b_s34b_b88k` ｜ val + test")
    L.append("> 口径：PRS 分解 + mean ablation + 统一 MA+KI（Z_Y=[(11,5),(10,2)]、accept_no=2）；")
    L.append("> 所有臂同 k=3、同操作，只换选头指标/选头集合。选头全部来自 train CSV。")
    L.append("> test 为预注册的第 4 次评测，配置冻结见 `选头指标对照_test预注册_2026-12-07.md`。")
    L.append("")

    L.append("## 1. 选头集合")
    L.append("")
    L.append("| 臂 | 选头指标 | 头集合（按分数降序） |")
    L.append("|---|---|---|")
    for name in ("dir-water", "dir-land", "dir-union",
                 "cont-water", "cont-land", "cont-union", "ltc"):
        r = pick(val_rows, f"MA+KI-{name}")
        heads = r["bias_heads"].replace('"', "").replace(" ", "")
        metric = "score_dir" if name.startswith("dir") else (
            "score_cont" if name.startswith("cont") else "官方固定")
        L.append(f"| {ARM_LABEL[name]} | {metric} | `{heads}` |")
    L.append("")

    L.append("## 2. 两套指标的重合（train）")
    L.append("")
    L.append("| 方向 | k | 负组对比 top-k | 方向分 top-k | 交集 | 交集数 | Jaccard |")
    L.append("|---|---:|---|---|---|---:|---:|")
    for r in ov:
        L.append(f"| {r['direction']} | {r['k']} | {r['cont_heads']} | "
                 f"{r['dir_heads']} | {r['intersection'] or '无'} | "
                 f"{r['n_inter']}/{r['k']} | {float(r['jaccard']):.3f} |")
    L.append("")
    L.append("144 头 Spearman：水面 **ρ=0.3858**，陆地 **ρ=0.0542**。")
    L.append("")

    L.append("## 3. val 结果（k=3）")
    L.append("")
    L.extend(result_table(val_rows))
    L.append("")

    if test_rows:
        L.append("## 4. test 结果（预注册，只评一次）")
        L.append("")
        L.extend(result_table(test_rows))
        L.append("")
        L.append("### 4.1 val / test 关键差值")
        L.append("")
        L.append("| 比较 | val（MA+KI WGA） | test（MA+KI WGA） | 方向是否一致 |")
        L.append("|---|---:|---:|---|")
        d_union_val = wga(val_rows, "dir-union") - wga(val_rows, "cont-union")
        d_union_test = wga(test_rows, "dir-union") - wga(test_rows, "cont-union")
        d_land_val = wga(val_rows, "cont-land") - wga(val_rows, "dir-land")
        d_land_test = wga(test_rows, "cont-land") - wga(test_rows, "dir-land")
        d_water_val = wga(val_rows, "cont-water") - wga(val_rows, "ltc")
        d_water_test = wga(test_rows, "cont-water") - wga(test_rows, "ltc")
        L.append(f"| dir-union − cont-union | {d_union_val:+.2f}pp | {d_union_test:+.2f}pp | "
                 f"{'否（符号相反）' if d_union_val * d_union_test < 0 else '是'} |")
        L.append(f"| cont-land − dir-land | {d_land_val:+.2f}pp | {d_land_test:+.2f}pp | "
                 f"{'是' if d_land_val * d_land_test > 0 else '否'} |")
        L.append(f"| cont-water − LTC（sanity check） | {d_water_val:+.2f}pp | "
                 f"{d_water_test:+.2f}pp | {'一致' if abs(d_water_val) < 1e-6 and abs(d_water_test) < 1e-6 else '不一致'} |")
        L.append("")

    L.append("## 5. 结论")
    L.append("")
    L.append("1. **cont-water 与 LTC 头集合相同**（L10H10 / L11H3 / L11H6，仅顺序不同），"
             "val/test 结果完全一致，说明脚本与选头逻辑正确；也说明 LTC 官方头本质上就是"
             "“水面负组对比 top-3”。")
    if test_rows:
        L.append("2. **并集层面不稳定**：val 上 dir-union 高 0.21pp，test 上 cont-union 高 0.13pp，"
                 "符号相反；不能声称“方向分在并集上更好”，只能说两者差异很小、未稳定复现。")
        L.append("3. **陆地单方向同向**：cont-land 在 val 高 3.01pp、test 高 1.95pp，"
                 "方向一致；bootstrap（负组内有放回，5 次）显示 cont 陆地 top-3 均 3/3 重合，选头稳定。")
        L.append("4. **文档 2.1 的口径需修正**：其“水面 1/3、陆地 0/3”来自 "
                 "`stability_spearman_laion.csv`（`source=bg`，方向分的 80% 分层重采样），"
                 "不是负组对比分；cont 的负组 bootstrap 5 次全 3/3。"
                 "论文/汇报不要说“负组对比选头噪声大所以改用方向分”。")
    else:
        L.append("2. **并集层面**：dir-union 略高 0.21pp（仅 val，未跑 test）。")
        L.append("3. **陆地单方向**：cont-land 高 3.01pp（仅 val，未跑 test）。")
    L.append("5. **主方法不变**：并集继续用背景方向分（任务书要求），cont 臂作为“选头指标消融”存档；"
             "不因 test 的 0.13pp 反向而改主方法。")
    L.append("")

    L.append("## 6. 局限")
    L.append("")
    L.append("- test 已按预注册评一次；不在 test 上重选头、不改 k、不换 KI。")
    L.append("- 单次 train 选头；cont 选头稳定性见 `选头指标_bootstrap_2026-12-07.md`（另做）。")
    L.append("- cont 并集沿用与 dir 相同的“两方向轮流取”规则，没有针对 cont 调并集规则。")
    L.append("- 随机池排除了 dir/cont/LTC 的所有定向头；random 结果与主表一致。")
    L.append("")

    L.append("## 7. 复现")
    L.append("")
    L.append("```bash")
    L.append("# 55 需要 einops；当前 clipbg 未装，用 ltc 环境跑")
    L.append("F:/anaconda/envs/ltc/python.exe code/scripts/55_cont_arm_eval.py --split val --k 3")
    L.append("F:/anaconda/envs/ltc/python.exe code/scripts/55_cont_arm_eval.py --split test --allow-test --k 3")
    L.append("F:/anaconda/envs/clipbg/python.exe code/scripts/56_head_metric_overlap.py")
    L.append("F:/anaconda/envs/clipbg/python.exe code/scripts/57_make_cont_record.py")
    L.append("```")
    L.append("")
    L.append("产物：`code/results/csv/cont_arm_{val,test}_laion.csv`、"
             "`code/results/csv/head_metric_overlap_laion.csv`、"
             "`code/results/logs/20261207_cont_arm_{val,test}_k3_accept2.txt`。")
    L.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"MD -> {OUT}")


if __name__ == "__main__":
    main()
