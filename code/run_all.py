# -*- coding: utf-8 -*-
"""一键复现入口：按顺序调用各编号脚本（W17 交付要求）。

在 PyCharm 里：右键本文件 → Run 'run_all'（默认只打印命令，不执行）。
解释器：F:\\anaconda\\envs\\clipbg\\python.exe。

用法：
    python code/run_all.py --list                 # 列出所有步骤
    python code/run_all.py                        # 默认 dry-run：只打印命令
    python code/run_all.py --run env,stats,baseline_val
    python code/run_all.py --run all              # 不含 test 步骤
    python code/run_all.py --run all --include-test  # 含 test（只应跑一次）
    python code/run_all.py --check                # 检查关键产物是否存在

约定：
    - 默认不执行、不碰 test；test 步骤需 --include-test 且标注“只评一次”；
    - LTC 相关步骤使用 ltc 环境，其他步骤使用 clipbg；
    - 所有命令带 CUDA_MODULE_LOADING=LAZY（本机系统内存紧张时防 WDDM OOM）。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_CLIPBG = os.getenv("CLIPBG_PYTHON", r"F:\anaconda\envs\clipbg\python.exe")
PY_LTC = os.getenv("LTC_PYTHON", r"F:\anaconda\envs\ltc\python.exe")

STEPS = [
    dict(id="env", name="环境自检", interp="clipbg", script="00_check_env.py"),
    dict(id="stats", name="四组统计", interp="clipbg", script="01_stats_groups.py"),
    dict(id="baseline_val", name="B0 基线(val)", interp="clipbg",
         script="04_eval_baseline.py", args=["--split", "val"]),
    dict(id="baseline_test", name="B0 基线(test)", interp="clipbg",
         script="04_eval_baseline.py", args=["--split", "test"], test=True),
    dict(id="masks", name="前景掩码", interp="clipbg", script="02_make_masks.py"),
    dict(id="swaps", name="生成换景样本", interp="clipbg", script="15_make_swaps.py"),
    dict(id="swap_score_val", name="换景分数(val)", interp="clipbg",
         script="16_swap_score.py", args=["--split", "val"]),
    dict(id="swap_score_test", name="换景分数(test)", interp="clipbg",
         script="16_swap_score.py", args=["--split", "test", "--allow-test"], test=True),
    dict(id="s46", name="test 基线复算", interp="clipbg", script="17_s46_recheck.py",
         test=True),
    dict(id="ltc", name="LTC-MA 动态选头（PRS 贡献编辑，OpenAI）", interp="ltc", script="18_ltc_repro_eval.py",
         args=["--splits", "val", "--classifier-npy", "_classifier_task_prompt.npy"]),
    dict(id="ltc_test", name="OpenAI LTC-MA (test)", interp="ltc", script="18_ltc_repro_eval.py",
         args=["--splits", "test", "--classifier-npy", "_classifier_task_prompt.npy"], test=True),
    dict(id="b4", name="B4 头评分 demo", interp="clipbg", script="20_head_scores_demo.py"),
    dict(id="ablation", name="消融体检", interp="clipbg", script="21_ablation_smoke.py"),
    dict(id="heads_neg", name="负组对比选头", interp="clipbg", script="22_shortcut_heads.py"),
    dict(id="heads_bg", name="背景方向选头", interp="clipbg", script="24_background_heads.py"),
    dict(id="stability", name="排序稳定性", interp="clipbg",
         script="25_stability_spearman.py"),
    dict(id="sets_val", name="六组对比(val)", interp="clipbg",
         script="23_eval_shortcut_sets.py",
         args=["--source", "bg", "--ks", "2", "--union-modes", "alternate"]),
    dict(id="sets_test", name="六组对比(test)", interp="clipbg",
         script="23_eval_shortcut_sets.py",
         args=["--source", "bg", "--ks", "2", "--union-modes", "alternate",
               "--split", "test", "--allow-test"], test=True),
    dict(id="plots", name="结果图", interp="clipbg", script="26_plot_shortcut_results.py"),
    dict(id="swap_intervene_val", name="换景复评(val)", interp="clipbg",
         script="27_swap_score_intervene.py", args=["--split", "val"]),
    dict(id="swap_intervene_test", name="换景复评(test)", interp="clipbg",
         script="27_swap_score_intervene.py", args=["--split", "test", "--allow-test"],
         test=True),
    dict(id="bg_intervene", name="背景识别复评", interp="clipbg",
         script="28_bg_probe_intervene.py"),
    dict(id="maki_val", name="LAION 主表验证集评测", interp="ltc",
         script="47_eval_ma_ki_sets.py", args=["--split", "val"]),
    dict(id="tables_laion", name="LAION 主表(k=3, MA+KI)", interp="clipbg",
         script="29_make_result_tables.py", args=["--tag", "laion"]),
    # OpenAI 对照表：保留作骨干敏感性对比，不是 LAION 主表
    dict(id="tables_openai_ref", name="OpenAI 对照表(k=2)", interp="clipbg",
         script="29_make_result_tables.py", args=["--tag", "openai"]),
    dict(id="audit", name="早期 OpenAI 实验账本审计", interp="clipbg", script="30_audit_results.py"),
]

ARTIFACTS = [
    "code/results/csv/shortcut_sets_val_laion_maki.csv",
    "code/results/csv/shortcut_sets_test_laion_maki.csv",
    "code/results/csv/swap_score_intervene_laion.csv",
    "code/results/csv/bg_probe_intervene_laion.csv",
    "code/results/csv/b3_independent_scenes_laion.csv",
    "paper/03_图表/tables/table_bg_probe.md",
    "code/results/csv/baseline_val.csv",
    "code/results/csv/baseline_test.csv",
    "code/results/csv/swap_score.csv",
    "code/results/csv/shortcut_sets_val.csv",
    "code/results/csv/shortcut_sets_test.csv",
    "code/results/csv/swap_score_intervene.csv",
    "code/results/csv/bg_probe_intervene.csv",
    "code/results/csv/stability_spearman.csv",
    "code/results/csv/head_scores_bg_water.csv",
    "code/results/figures/w7/k_curve.png",
    "paper/03_图表/tables/table_main_results.md",
    "paper/00_开题/图_技术路线.png",
]


def python_of(interp):
    return PY_LTC if interp == "ltc" else PY_CLIPBG


def command(step):
    script = ROOT / "code" / "scripts" / step["script"]
    return [python_of(step["interp"]), str(script), *step.get("args", [])]


def print_list():
    print(f"{'ID':<22}{'名称':<18}{'解释器':<8}测试")
    print("-" * 60)
    for s in STEPS:
        print(f"{s['id']:<22}{s['name']:<18}{s['interp']:<8}"
              + ("是" if s.get("test") else ""))


def check_artifacts():
    ok = True
    for rel in ARTIFACTS:
        p = ROOT / rel
        exists = p.exists()
        ok = ok and exists
        print(f"[{'OK' if exists else 'MISSING'}] {rel}")
    return ok


def run_steps(ids, include_test):
    env = dict(os.environ, CUDA_MODULE_LOADING="LAZY")
    selected = []
    if "all" in ids:
        selected = [s for s in STEPS if include_test or not s.get("test")]
    else:
        want = set(ids)
        selected = [s for s in STEPS if s["id"] in want]
        missing = want - {s["id"] for s in selected}
        if missing:
            raise SystemExit(f"未知步骤：{sorted(missing)}；--list 查看")
    for s in selected:
        if s.get("test") and not include_test:
            print(f"跳过 test 步骤 {s['id']}（需要 --include-test）")
            continue
        cmd = command(s)
        print(f"\n>>> [{s['id']}] {s['name']}\n    {' '.join(cmd)}")
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if r.returncode != 0:
            raise SystemExit(f"步骤 {s['id']} 失败（returncode={r.returncode}）")
    print("\n全部步骤完成。")


def main():
    ap = argparse.ArgumentParser(description="一键复现入口")
    ap.add_argument("--list", action="store_true", help="列出步骤")
    ap.add_argument("--run", default="", help="要执行的步骤 id（逗号分隔）或 all")
    ap.add_argument("--include-test", action="store_true", help="包含 test 步骤（只评一次）")
    ap.add_argument("--check", action="store_true", help="检查关键产物")
    args = ap.parse_args()

    if args.list:
        print_list()
        return
    if args.check:
        sys.exit(0 if check_artifacts() else 1)
    if not args.run:
        print("dry-run（默认）：以下为全部非 test 步骤的命令；加 --run all 执行。")
        for s in STEPS:
            if s.get("test"):
                print(f"[skip-test] {s['id']}")
                continue
            cmd = command(s)
            print("  " + " ".join(cmd))
        return
    run_steps([x.strip() for x in args.run.split(",") if x.strip()], args.include_test)


if __name__ == "__main__":
    main()
