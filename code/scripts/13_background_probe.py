# -*- coding: utf-8 -*-
"""背景识别探针基线（P2-5）：B1 原图 vs B2 去前景，B3 独立场景由脚本 48 评测。

在 PyCharm 里：右键本文件 → Run '13_background_probe'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【实验设置】
    数据划分：Waterbirds val（split=1，n=1199），不碰 test（S46 之前只用 val）。
    任务定义：water vs land 二分类，与 bird 类别无关；标签 = metadata 的 place。
    基线方法：冻结 CLIP ViT-B/16，固定文本提示（base.yaml 的 background_probe.prompts）：
                water → "A photo of water"
                land  → "A photo of land"
              图像向量与两条文本向量的余弦相似度取大者；随机基线 = 50%。
    三个口径：
        B1 原图            —— 直接输入原图；
        B2 去前景背景图     —— 用 CUB 掩码把鸟区（255）置黑，只留背景；
        B3 独立场景图       —— 由 48_b3_independent_scenes.py 写入独立记录。
    补充对照（仅控制台，不写入正式 CSV）：去前景时用“背景均值填充”替代置黑，
              用于判断 B2 的变化是否由黑色块伪影造成。

【指标】
    bg_acc         = 背景判对样本数 / 总样本数
    acc_water_bg   = place=1（水面背景）样本上的准确率
    acc_land_bg    = place=0（陆地背景）样本上的准确率
    另打印四组背景准确率（按 bird 类别 × 背景分组），观察少数背景是否更难读。

【输出】
    code/results/csv/bg_probe.csv            B1/B2 基线（按 run_id + set 追加/覆盖）
    code/results/logs/bg_probe_<run_id>.txt  完整日志
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))          # 让 `import src...` 可用
from src.results import upsert_csv
from src.runtime import RunLog, read_config
from src.eval.clip_model import load_frozen_clip

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.data.masking import ForegroundRemovedDataset             # noqa: E402
from src.eval.zeroshot import (                                   # noqa: E402
    build_text_embeddings, compute_background_metrics,
    format_background_metrics, predict_background,
)

CONFIG = ROOT / "code" / "configs" / "base.yaml"

log = RunLog()


def main():
    ap = argparse.ArgumentParser(description="背景识别探针基线（B1/B2）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["train", "val", "test"],
                    help="默认 val；S46 之前不要用 test")
    ap.add_argument("--pretrained", default="openai",
                    help="openai 或 open_clip 预训练标签，如 laion2b_s34b_b88k")
    ap.add_argument("--run-tag", default="", help="run_id 后缀，如 laion")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    run_id = f"{datetime.now():%Y%m%d}_bg_probe_{args.split}_seed{cfg['seed']}"
    if args.run_tag:
        run_id += f"_{args.run_tag}"

    log("=" * 78)
    log("背景识别探针基线（B1 原图 / B2 去前景）")
    log("=" * 78)
    log(f"[0] run_id = {run_id}")
    log(f"    数据：{cfg['data_root']} | split={args.split}")
    log(f"    提示词：water={cfg['prompt_water']!r} | land={cfg['prompt_land']!r}")
    log(f"    模型：{cfg['model_name']}（pretrained={args.pretrained}，冻结，fp32）")

    # ---------- 1. 设备与模型 ----------
    import torch

    torch.manual_seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    log(f"[1] 设备：{device}")

    weight_file = cfg["weights_dir"] / "ViT-B-16.pt"
    model, pre, tokenizer = load_frozen_clip(cfg, args.pretrained, device)
    weight_desc = (f"{weight_file.name}（{weight_file.stat().st_size:,} bytes）"
                   if args.pretrained == "openai" else f"pretrained={args.pretrained}")
    assert sum(p.requires_grad for p in model.parameters()) == 0
    log(f"[2] 权重：{weight_desc}，可训练参数 0 ✅")

    # 行顺序固定 [water, land]：predict_background 按这个顺序解释相似度
    bg_embed, prompts = build_text_embeddings(
        model, tokenizer, device=device,
        prompts=[cfg["prompt_water"], cfg["prompt_land"]])
    log(f"[3] 背景文本向量：{prompts} → {tuple(bg_embed.shape)}")

    # ---------- 2. 三个口径 ----------
    ds_orig = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=pre)
    base = WaterbirdsDataset(data_root=cfg["data_root"], split=args.split, transform=None)
    ds_black = ForegroundRemovedDataset(base, mask_dir=cfg["mask_dir"],
                                        transform=pre, fill="black")
    ds_mean = ForegroundRemovedDataset(base, mask_dir=cfg["mask_dir"],
                                       transform=pre, fill="mean")
    log(f"[4] 样本：B1/B2 各 {len(ds_orig)} 张（{args.split}）| 掩码目录：{cfg['mask_dir']}")

    # 鸟区占比抽查，确认掩码确实作用于图像
    ratios = [ds_black[i]["fg_ratio"] for i in range(0, len(ds_black), max(1, len(ds_black) // 10))][:10]
    log(f"    鸟区占比抽查：均值 {sum(ratios) / len(ratios):.3f}（范围 {min(ratios):.3f}~{max(ratios):.3f}）")

    # ---------- 3. 推理 ----------
    t0 = time.time()
    rows_b1 = predict_background(model, ds_orig, bg_embed, device=device,
                                 batch_size=cfg["batch_size"])
    m_b1 = compute_background_metrics(rows_b1)
    log(f"\n[5] B1 原图              （{time.time() - t0:.1f}s）")
    log(format_background_metrics(m_b1))

    t0 = time.time()
    rows_b2 = predict_background(model, ds_black, bg_embed, device=device,
                                 batch_size=cfg["batch_size"])
    m_b2 = compute_background_metrics(rows_b2)
    log(f"\n[6] B2 去前景（置黑）     （{time.time() - t0:.1f}s）")
    log(format_background_metrics(m_b2))

    t0 = time.time()
    rows_mean = predict_background(model, ds_mean, bg_embed, device=device,
                                   batch_size=cfg["batch_size"])
    m_mean = compute_background_metrics(rows_mean)
    log("\n[7] 补充对照：去前景（背景均值填充，不写入正式 CSV）")
    log(format_background_metrics(m_mean))

    # ---------- 4. 断言式检查（手册 S51）----------
    log("\n[8] 合理性检查")
    log(f"    B1 是否明显高于随机 50%：{m_b1['bg_acc']:.4f}"
        + (" ✅" if m_b1["bg_acc"] >= 0.55 else " ⚠ 接近随机，检查提示词/预处理"))
    if m_b1["acc_water_bg"] < 0.5:
        log(f"    ⚠ 水面背景准确率 {m_b1['acc_water_bg']:.4f} < 50%：探针强烈偏向 land，"
            "报告时必须同时给水面/陆地两侧，不能只报 overall")
    log(f"    B2(置黑) 相对 B1 变化：{m_b2['bg_acc'] - m_b1['bg_acc']:+.4f}"
        + ("（掉太多先查掩码是否把背景也盖住）" if m_b2["bg_acc"] < m_b1["bg_acc"] - 0.25 else ""))
    log(f"    填充方式敏感性：置黑 {m_b2['bg_acc']:.4f} vs 背景均值 {m_mean['bg_acc']:.4f}")

    # ---------- 5. 写 bg_probe.csv ----------
    csv_dir = cfg["results_dir"] / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "run_id": run_id,
        "split": args.split,
        "model": cfg["model_name"],
        "prompt_water": cfg["prompt_water"],
        "prompt_land": cfg["prompt_land"],
    }

    def csv_row(name, m, note):
        return {
            **common, "set": name,
            "n": m["n"],
            "n_water_bg": m["n_water_bg"],
            "n_land_bg": m["n_land_bg"],
            "bg_acc": f"{m['bg_acc']:.6f}",
            "acc_water_bg": f"{m['acc_water_bg']:.6f}",
            "acc_land_bg": f"{m['acc_land_bg']:.6f}",
            "pred_water_rate": f"{m['pred_water_rate']:.6f}",
            "note": note,
        }

    new_rows = [
        csv_row("original", m_b1, "B1 原图；water vs land 零样本二分类"),
        csv_row("foreground_removed", m_b2, "B2 用 CUB 掩码把鸟区置黑，只留背景"),
    ]
    bg_path = csv_dir / "bg_probe.csv"
    upsert_csv(bg_path, new_rows, keys=("run_id", "set"))
    log(f"\n[9] 已写入 {bg_path.relative_to(ROOT)}（2 行，B1 和 B2）")

    # ---------- 6. 简版结论 ----------
    log("\n[10] 结论")
    log(f"    B1 原图背景识别 {m_b1['bg_acc']:.4f}（水面 {m_b1['acc_water_bg']:.4f} / 陆地 "
        f"{m_b1['acc_land_bg']:.4f}；预测为水面 {m_b1['pred_water_rate']:.1%}）")
    log(f"    B2 去前景后 {m_b2['bg_acc']:.4f}（水面 {m_b2['acc_water_bg']:.4f} / 陆地 "
        f"{m_b2['acc_land_bg']:.4f}；预测为水面 {m_b2['pred_water_rate']:.1%}）"
        f"相对 B1 变化 {m_b2['bg_acc'] - m_b1['bg_acc']:+.4f}")
    log("    B3 独立场景由脚本 48 单独评测。")

    log_path = cfg["logs_dir"] / f"bg_probe_{args.split}_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(log.lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
