# -*- coding: utf-8 -*-
"""S46：test 基线独立复算（两套结果必须完全一致）。

在 PyCharm 里：右键本文件 → Run '17_s46_recheck'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【为什么要有这一步】
04_eval_baseline.py 产出 test 基线后，S46 要求用**另一份独立脚本**复算：
    ① 手算复算：直接数 predictions_test.csv 的正确数/总数，与 baseline_test.csv 比；
    ② 独立推理：用 src/ 模块另跑一遍全 test（不同代码路径、不同 batch 组成），
       逐样本比 pred 与 s_land/s_water，必须完全一致。
任何一项不一致 → 数据顺序、eval 模式、预处理、漏 batch 四选一排查，不能跳过。

【输入】
    code/results/csv/predictions_test.csv   （04 脚本产出）
    code/results/csv/baseline_test.csv      （04 脚本产出）
    code/results/csv/group_stats.csv        （四组样本数）
【输出】
    code/results/logs/baseline_recheck.txt  （PASS/FAIL 与全部记录字段）
    code/results/csv/baseline_recheck.csv   （复算结果一行，便于论文溯源）

记录字段：split 样本数、prompt、权重版本（大小 + sha256）、随机种子、torch/open_clip 版本。
"""
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.waterbirds import GROUP_NAMES, WaterbirdsDataset  # noqa: E402
from src.eval.zeroshot import (  # noqa: E402
    build_text_embeddings, compute_metrics, predict_dataset,
)

CSV_DIR = ROOT / "code" / "results" / "csv"
LOG_PATH = ROOT / "code" / "results" / "logs" / "baseline_recheck.txt"
PRED = CSV_DIR / "predictions_test.csv"
SUMMARY = CSV_DIR / "baseline_test.csv"
GROUP_STATS = CSV_DIR / "group_stats.csv"
WEIGHTS = ROOT / "data" / "weights" / "ViT-B-16.pt"
EXPECTED_COUNTS = [642, 642, 2255, 2255]

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t_all = time.time()
    log("=" * 78)
    log("S46 test 基线独立复算")
    log("=" * 78)

    for p in (PRED, SUMMARY, GROUP_STATS, WEIGHTS):
        if not p.exists():
            raise SystemExit(f"缺少文件：{p}")

    # ---------- 0. 记录实验设置 ----------
    import torch
    import open_clip

    weights_sha = sha256(WEIGHTS)
    log(f"[0] 时间：{datetime.now().isoformat(timespec='seconds')}")
    log(f"    权重：{WEIGHTS.name}，{WEIGHTS.stat().st_size:,} bytes")
    log(f"    sha256：{weights_sha}")
    log(f"    torch {torch.__version__} | open_clip {open_clip.__version__} | "
        f"CUDA {torch.cuda.is_available()}")

    # ---------- 1. 手算复算：数 CSV ----------
    with open(PRED, newline="", encoding="utf-8") as f:
        preds = list(csv.DictReader(f))
    n = len(preds)
    correct = sum(int(r["correct"]) for r in preds)
    hand_acc = correct / n
    group_n = [0, 0, 0, 0]
    group_ok = [0, 0, 0, 0]
    for r in preds:
        g = int(r["group"])
        group_n[g] += 1
        group_ok[g] += int(r["correct"])
    group_acc = [ok / cnt if cnt else float("nan") for ok, cnt in zip(group_ok, group_n)]
    wga = min(group_acc)
    log(f"\n[1] 手算复算（predictions_test.csv）：{correct}/{n} = {hand_acc:.6f}")
    log("    四组：" + " | ".join(f"{name} {acc:.6f}" for name, acc in zip(GROUP_NAMES, group_acc)))
    log(f"    WGA = {wga:.6f}")
    assert n == 5794, f"test 样本数应为 5794，实际 {n}"
    assert group_n == EXPECTED_COUNTS, f"四组样本数 {group_n} ≠ {EXPECTED_COUNTS}"

    # 与 04 的汇总表对照
    with open(SUMMARY, newline="", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))[-1]
    diffs = {
        "overall_acc": abs(float(summary["overall_acc"]) - hand_acc),
        "wga": abs(float(summary["wga"]) - wga),
    }
    for name, acc in zip(GROUP_NAMES, group_acc):
        diffs[f"acc_{name}"] = abs(float(summary[f"acc_{name}"]) - acc)
    worst = max(diffs.values())
    log(f"[2] 与 baseline_test.csv 对照：最大差 {worst:.2e}"
        + (" ✅ 完全一致" if worst <= 1e-6 else " ❌ 不一致"))

    # ---------- 2. 独立推理：用 src 模块另跑一遍 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = open_clip.load_openai_model(
        "ViT-B-16", cache_dir=str(WEIGHTS.parent), device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    text_embed, prompts = build_text_embeddings(model, tokenizer, device=device)
    from open_clip.transform import image_transform
    pre = image_transform(224, is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)

    ds = WaterbirdsDataset(split="test", transform=pre)
    log(f"\n[3] 独立推理开始：{len(ds)} 张（数据集模块路径，batch=32）")
    t0 = time.time()
    rows2 = predict_dataset(model, ds, text_embed, device=device, batch_size=32)
    m2 = compute_metrics(rows2)
    log(f"    完成 {time.time() - t0:.1f}s：{m2['n_correct']}/{m2['n_total']} = "
        f"{m2['overall_acc']:.6f}")

    # 逐样本对照
    by_id = {int(r["img_id"]): r for r in preds}
    assert len(rows2) == len(preds)
    pred_mismatch = score_mismatch = 0
    max_score_diff = 0.0
    for r in rows2:
        o = by_id[int(r["img_id"])]
        if int(o["pred"]) != int(r["pred"]):
            pred_mismatch += 1
        d = max(abs(float(o["s_land"]) - float(r["s_land"])),
                abs(float(o["s_water"]) - float(r["s_water"])))
        max_score_diff = max(max_score_diff, d)
        if d > 2e-6:
            score_mismatch += 1
    log(f"[4] 逐样本对照：pred 不一致 {pred_mismatch}，分数差 >2e-6 的样本 {score_mismatch}，"
        f"最大分数差 {max_score_diff:.2e}")

    # 独立推理的手算 vs 04 汇总
    indep_acc = m2["overall_acc"]
    diff_indep = abs(indep_acc - float(summary["overall_acc"]))
    log(f"[5] 独立推理 overall 与 baseline_test.csv 差：{diff_indep:.2e}")

    # ---------- 3. 判定 ----------
    ok = (worst <= 1e-6 and pred_mismatch == 0 and score_mismatch == 0 and diff_indep <= 1e-6)
    log("\n" + "-" * 78)
    log(f"S46 复算结论：{'PASS ✅ 两套结果完全一致' if ok else 'FAIL ❌ 需要排查'}")
    log(f"    prompt：{prompts}")
    log(f"    权重：{WEIGHTS.name}，{WEIGHTS.stat().st_size} bytes，sha256 {weights_sha[:16]}…")
    log(f"    随机种子：42（configs/base.yaml）")

    # ---------- 4. 落盘 ----------
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_path_final = LOG_PATH
    log_path_final.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(CSV_DIR / "baseline_recheck.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "split", "n", "overall_acc_csv", "overall_acc_independent",
            "wga_csv", "max_group_diff", "pred_mismatch", "score_mismatch",
            "weights_sha256", "prompt", "seed", "result"])
        w.writeheader()
        w.writerow({
            "split": "test", "n": n,
            "overall_acc_csv": f"{hand_acc:.6f}",
            "overall_acc_independent": f"{indep_acc:.6f}",
            "wga_csv": f"{wga:.6f}",
            "max_group_diff": f"{worst:.2e}",
            "pred_mismatch": pred_mismatch,
            "score_mismatch": score_mismatch,
            "weights_sha256": weights_sha,
            "prompt": " | ".join(prompts),
            "seed": 42,
            "result": "PASS" if ok else "FAIL",
        })
    print(f"\n日志 → {LOG_PATH.relative_to(ROOT)} | CSV → code/results/csv/baseline_recheck.csv")
    print(f"总耗时 {time.time() - t_all:.1f}s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
