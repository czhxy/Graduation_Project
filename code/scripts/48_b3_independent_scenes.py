# -*- coding: utf-8 -*-
"""B3 独立场景背景识别：准备数据 + 抑制前后对比（P2-5 / 进度.md 问题 #7）。

在 PyCharm 里：右键本文件 → Run '48_b3_independent_scenes'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【B3 是什么】
    B1 原图 / B2 去前景都来自 Waterbirds，背景分布相同；B3 用**不在 Waterbirds/CUB 里**
    的独立场景图（纯水面 / 陆地），检验“抑制背景注意力头”是否真的损伤通用背景识别。

【数据】
    Intel Image Classification（HF: resolverkatla/Intel-Image-Classification）
      water = seg_test/seg_test/sea
      land  = seg_test/seg_test/{forest, glacier, mountain}
    与 Waterbirds/CUB 完全独立；150×150；默认取 510 水面 + 510 陆地（170/类）。
    下载后用 `--prepare` 生成 manifest.csv 与抽样拼图；图片本身在 data/raw/，不进 git。

【评测】
    - 任务：water vs land 零样本二分类，提示词与 B1/B2 完全一致：
        "a photo of water." / "a photo of land."
    - 干预：前向 mean ablation（HeadAblator），与 28_bg_probe_intervene.py 同口径；
      这不是 PRS 主表口径，只用于和 B1/B2 的背景识别代价对照。
    - 臂：baseline / water / land / union（主方法）/ LTC-3heads / random×3 seeds。
    - 指标：整体背景准确率、水面准确率、陆地准确率、预测为水面的比例、相对 baseline 的 Δ。

【输出】
    data/raw/independent_scenes/intel/manifest.csv        （--prepare）
    code/results/csv/b3_independent_scenes_laion.csv     逐臂结果
    code/results/csv/bg_probe.csv                        追加 B3 行（基线）
    code/results/figures/b3/b3_independent_scenes.png    结果图
    code/results/logs/b3_independent_scenes_<run_id>.txt 日志

【用法】
    python code/scripts/48_b3_independent_scenes.py --prepare
    python code/scripts/48_b3_independent_scenes.py
"""
import argparse
import csv
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CONFIG = ROOT / "code" / "configs" / "base.yaml"
CSV_DIR = ROOT / "code" / "results" / "csv"
HF_REPO = "resolverkatla/Intel-Image-Classification"
CLASSES = ("sea", "forest", "glacier", "mountain")   # sea=水；其余=陆
IMG_EXTS = {".jpg", ".jpeg", ".png"}
LTC_HEADS_BY_WEIGHT = {
    "laion": [(10, 10), (11, 3), (11, 6)],
    "openai": [(11, 3), (11, 9), (9, 6)],
}
ALL_HEADS = [(l, h) for l in range(12) for h in range(12)]

lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def read_config(path):
    text = Path(path).read_text(encoding="utf-8")

    def find(pattern, default=None):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else default

    base = Path(path).resolve().parent
    cfg = {
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "weights_dir": (base / find(r"^\s*weights_dir:\s*(\S+)")).resolve(),
        "results_dir": (base / find(r"^\s*results_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "figures_dir": (base / find(r"^\s*figures_dir:\s*(\S+)")).resolve(),
        "model_name": find(r"^\s*name:\s*(\S+)", "ViT-B-16"),
        "image_size": int(find(r"^\s*image_size:\s*(\d+)", "224")),
        "batch_size": int(find(r"^\s*batch_size:\s*(\d+)", "32")),
        "device": find(r"^\s*device:\s*(\S+)", "auto"),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }
    m = re.search(r"^\s*prompts:\s*\{([^}]+)\}", text, re.MULTILINE)
    prompts = dict(re.findall(r'(\w+):\s*"([^"]+)"', m.group(1))) if m else {}
    cfg["prompt_water"] = prompts.get("water", "a photo of water.")
    cfg["prompt_land"] = prompts.get("land", "a photo of land.")
    m = re.search(r"^\s*independent_scene_dir:\s*(\S+)", text, re.MULTILINE)
    cfg["independent_scene_dir"] = ((base / m.group(1)).resolve()
                                    if m else (ROOT / "data" / "raw" / "independent_scenes"))
    return cfg


# ---------------------------------------------------------------- prepare
def prepare(args):
    """下载 Intel 场景子集并生成 manifest.csv + 抽样拼图。"""
    from huggingface_hub import snapshot_download

    if args.insecure:
        # 本机代理使用自签名证书时，Python 的 certifi 不认；仅本次数据下载关闭校验。
        import requests
        from huggingface_hub import configure_http_backend

        def _factory():
            s = requests.Session()
            s.verify = False
            return s

        configure_http_backend(_factory)
        log("[prepare] ⚠ 已关闭 SSL 校验（本地代理自签名证书；仅数据下载用）")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = data_dir / "raw_hf"
    patterns = [f"seg_test/seg_test/{c}/*" for c in CLASSES]
    log(f"[prepare] 下载 {HF_REPO} 的 seg_test 子集 → {raw}")
    snapshot_download(repo_id=HF_REPO, repo_type="dataset", local_dir=str(raw),
                      allow_patterns=patterns,
                      local_files_only=args.local_files_only,
                      max_workers=args.max_workers)
    root = raw / "seg_test" / "seg_test"

    def imgs(cls):
        return sorted(p for p in (root / cls).iterdir() if p.suffix.lower() in IMG_EXTS)

    rng = random.Random(args.seed)
    water_pool = imgs("sea")
    water = rng.sample(water_pool, min(args.max_per_class, len(water_pool)))

    # 陆地三类分层抽样；不足时从剩余池补齐
    per = max(1, args.max_per_class // 3)
    land, land_pool_rest = [], []
    for cls in CLASSES[1:]:
        pool = imgs(cls)
        take = rng.sample(pool, min(per, len(pool)))
        land.extend(take)
        land_pool_rest.extend([p for p in pool if p not in set(take)])
    if len(land) < args.max_per_class and land_pool_rest:
        need = args.max_per_class - len(land)
        land.extend(rng.sample(land_pool_rest, min(need, len(land_pool_rest))))

    rows = []
    for p in water:
        rows.append({"path": str(p.relative_to(data_dir)).replace("\\", "/"),
                     "label": 1, "source_class": "sea"})
    for p in land:
        rows.append({"path": str(p.relative_to(data_dir)).replace("\\", "/"),
                     "label": 0, "source_class": p.parent.name})

    manifest = data_dir / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source_class"])
        w.writeheader()
        w.writerows(rows)
    log(f"[prepare] manifest → {manifest}（water {len(water)} / land {len(land)}）")

    make_contact_sheet(rows, data_dir, n=50)
    return manifest


def make_contact_sheet(rows, data_dir, n=50):
    """抽 n 张水面 + n 张陆地拼成 10 列网格，便于目检有无鸟/异常。"""
    from PIL import Image, ImageDraw

    rng = random.Random(42)
    water = [r for r in rows if r["label"] == 1]
    land = [r for r in rows if r["label"] == 0]
    picks = (rng.sample(water, min(n, len(water))) +
             rng.sample(land, min(n, len(land))))
    cols, thumb = 10, 96
    rows_n = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows_n * thumb), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(picks):
        try:
            im = Image.open(data_dir / r["path"]).convert("RGB").resize((thumb, thumb))
        except OSError:
            continue
        x, y = (i % cols) * thumb, (i // cols) * thumb
        sheet.paste(im, (x, y))
        draw.rectangle([x, y, x + 18, y + 12], fill="black")
        draw.text((x + 2, y + 1), "W" if r["label"] == 1 else "L", fill="white")
    out = ROOT / "code" / "results" / "figures" / "b3" / "b3_contact_sheet.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    log(f"[prepare] 抽样拼图 → {out.relative_to(ROOT)}（前 {n} 水面 + {n} 陆地）")


# ---------------------------------------------------------------- eval
def load_top(csv_path, k):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    rows.sort(key=lambda r: int(r["rank"]))
    return [(int(r["layer"]), int(r["head"])) for r in rows[:k]]


def resolve_ltc_heads(pretrained, override):
    if override:
        return [tuple(int(x) for x in s.split(","))
                for s in override.split(";") if s.strip()]
    return LTC_HEADS_BY_WEIGHT["laion" if "laion" in (pretrained or "").lower() else "openai"]


def predict_with_fallback(model, ds, emb, device, batch_size):
    """系统内存紧张时逐级降 batch，避免 WDDM OOM 直接崩。"""
    import torch
    from src.eval.zeroshot import predict_background

    for bs in (batch_size, max(1, batch_size // 2), 1):
        try:
            return predict_background(model, ds, emb, device=device, batch_size=bs)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            log(f"    ⚠ batch={bs} OOM，降 batch 重试")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise RuntimeError("batch=1 仍 OOM")


def plot(rows, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    labels = {"baseline": "baseline", "water": "水面", "land": "陆地",
              "union": "并集", "ltc": "LTC(MA)", "random_seed0": "随机0",
              "random_seed1": "随机1", "random_seed2": "随机2"}
    colors = {"baseline": "#9ca3af", "water": "#e07b39", "land": "#7b5ea7",
              "union": "#c0392b", "ltc": "#2f5597"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    panels = [("bg_acc", "整体背景准确率"), ("acc_water_bg", "水面背景准确率"),
              ("acc_land_bg", "陆地背景准确率"), ("delta_bg_acc", "相对 baseline 的 Δ")]
    for ax, (metric, name) in zip(axes.ravel(), panels):
        vals = [float(r[metric]) if r[metric] not in ("", None) else 0.0 for r in rows]
        xs = np.arange(len(methods))
        ax.bar(xs, vals, width=0.72, color=[colors.get(m, "#6b7280") for m in methods])
        ax.set_xticks(xs)
        ax.set_xticklabels([labels.get(m, m) for m in methods], rotation=30,
                           ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(name, fontsize=10)
        if metric != "delta_bg_acc":
            ax.set_ylim(0, 1.0)
            ax.axhline(0.5, color="#6b7280", ls="--", lw=1)
        else:
            ax.axhline(0, color="#6b7280", ls="--", lw=1)
    fig.suptitle(title, fontsize=13)
    fig.text(0.01, 0.01,
             "B3 独立场景：Intel Image Classification seg_test（sea vs forest/glacier/mountain）；"
             "前向 mean ablation，k=3；来源 b3_independent_scenes_laion.csv",
             fontsize=7, color="0.35", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def upsert_bg_row(csv_path, new_row):
    """把 baseline B3 行写入 bg_probe.csv；同 (run_id,set) 覆盖，其余保留。"""
    fieldnames = list(new_row.keys())
    rows = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or fieldnames
            rows = [r for r in reader
                    if (r.get("run_id"), r.get("set")) != (new_row["run_id"], new_row["set"])]
    rows.append(new_row)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def evaluate(args):
    import numpy as np
    import torch
    import open_clip
    from open_clip.transform import image_transform

    from src.data.independent import ManifestSceneDataset
    from src.eval.zeroshot import (build_text_embeddings, compute_background_metrics,
                                   format_background_metrics)
    from src.intervene import HeadAblator

    t_all = time.time()
    cfg = read_config(args.config)
    suffix = f"_{args.tag}" if args.tag else ""
    data_dir = Path(args.data_dir).resolve()
    manifest = Path(args.manifest).resolve() if args.manifest else data_dir / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"缺少 manifest：{manifest}\n先运行：python {Path(__file__).name} --prepare")

    ltc_heads = resolve_ltc_heads(args.pretrained, args.ltc_heads)
    run_id = (f"{datetime.now():%Y%m%d}_b3_independent_{args.tag or 'base'}"
              f"_k{args.k}_seed{cfg['seed']}")

    log("=" * 80)
    log("B3 独立场景背景识别：抑制背景头前后对比")
    log("=" * 80)
    log(f"[0] run_id = {run_id} | k={args.k} | data={data_dir}")
    log(f"    提示：water={cfg['prompt_water']!r} | land={cfg['prompt_land']!r}")

    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    use_cuda = torch.cuda.is_available() and cfg["device"] in ("auto", "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    if args.pretrained == "openai":
        model = open_clip.load_openai_model(
            cfg["model_name"], cache_dir=str(cfg["weights_dir"]),
            device=str(device), precision="fp32")
    else:
        model, _, _ = open_clip.create_model_and_transforms(
            cfg["model_name"], pretrained=args.pretrained,
            device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()

    tokenizer = open_clip.get_tokenizer(cfg["model_name"])
    bg_embed, prompts = build_text_embeddings(
        model, tokenizer, device=device,
        prompts=[cfg["prompt_water"], cfg["prompt_land"]])
    pre = image_transform(cfg["image_size"], is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    ds = ManifestSceneDataset(manifest, transform=pre)
    n_land, n_water = ds.class_counts()
    log(f"[1] 模型 {cfg['model_name']} | 样本 {len(ds)}（水面 {n_water} / 陆地 {n_land}）")
    log(f"    背景文本向量 {prompts} → {tuple(bg_embed.shape)}")

    cache = Path(args.head_means).resolve() if args.head_means else (
        cfg["results_dir"] / "cache" / f"head_means_train_seed{cfg['seed']}{suffix}.npz")
    if not cache.exists():
        raise SystemExit(f"缺少均值缓存 {cache}，先跑 21_ablation_smoke.py")
    means = torch.from_numpy(np.load(cache)["means"])

    water = load_top(CSV_DIR / f"head_scores_bg_water{suffix}.csv", args.k)
    land = load_top(CSV_DIR / f"head_scores_bg_land{suffix}.csv", args.k)
    union = []
    for i in range(args.k):
        for lst in (water, land):
            if i < len(lst) and lst[i] not in union:
                union.append(lst[i])
    union = union[:args.k]
    ltc = ltc_heads[:args.k]
    groups = {"baseline": [], "water": water, "land": land,
              "union": union, "ltc": ltc}
    pool = [h for h in ALL_HEADS if h not in set(water + land)]
    for seed in args.random_seeds:
        groups[f"random_seed{seed}"] = random.Random(seed).sample(pool, args.k)

    log("[2] 头集合：")
    for name, heads in groups.items():
        log(f"    {name:<14} {heads if heads else '—'}")

    ablator = HeadAblator(model.visual)
    ablator.patch()

    rows_out = []
    for name, heads in groups.items():
        if heads:
            ablator.set_ablation(heads, means, op="mean")
        else:
            ablator.clear_ablation()
        preds = predict_with_fallback(model, ds, bg_embed, device, args.batch_size)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        m = compute_background_metrics(preds)
        delta = m["bg_acc"] - rows_out[0]["bg_acc"] if rows_out else 0.0
        log(f"\n[{name}]")
        log(format_background_metrics(m))
        log(f"    Δ bg_acc vs baseline = {delta:+.4f}")
        rows_out.append({
            "run_id": run_id, "dataset": "intel_image_classification/seg_test",
            "split": "b3", "method": name,
            "heads": "|".join(f"L{l}H{h}" for l, h in heads) if heads else "—",
            "k": len(heads), "n": m["n"],
            "n_water": m["n_water_bg"], "n_land": m["n_land_bg"],
            "bg_acc": float(m["bg_acc"]),
            "acc_water_bg": float(m["acc_water_bg"]),
            "acc_land_bg": float(m["acc_land_bg"]),
            "pred_water_rate": float(m["pred_water_rate"]),
            "delta_bg_acc": float(delta),
            "note": "B3 独立场景；前向 mean ablation，k=%d；非 PRS 主表口径" % args.k,
        })
        ablator.clear_ablation()
    ablator.unpatch()

    csv_path = CSV_DIR / f"b3_independent_scenes{suffix}.csv"
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    log(f"\n[3] CSV → {csv_path.relative_to(ROOT)}（{len(rows_out)} 行）")

    # 把 baseline B3 写进 bg_probe.csv（补齐原“待补”行）
    base = rows_out[0]
    upsert_bg_row(CSV_DIR / "bg_probe.csv", {
        "run_id": run_id, "split": "b3", "model": cfg["model_name"],
        "prompt_water": cfg["prompt_water"], "prompt_land": cfg["prompt_land"],
        "set": "independent_scene", "n": base["n"], "n_water_bg": base["n_water"],
        "n_land_bg": base["n_land"], "bg_acc": f"{base['bg_acc']:.6f}",
        "acc_water_bg": f"{base['acc_water_bg']:.6f}",
        "acc_land_bg": f"{base['acc_land_bg']:.6f}",
        "pred_water_rate": f"{base['pred_water_rate']:.6f}",
        "note": "B3 独立场景：Intel Image Classification seg_test（sea vs forest/glacier/mountain）；"
                "与 B1/B2 同提示词、同前向 MA 干预",
    })

    png = cfg["figures_dir"] / "b3" / f"b3_independent_scenes{suffix}.png"
    plot(rows_out, png, "B3 独立场景：抑制背景头前后的背景识别")
    log(f"    图   → {png.relative_to(ROOT)}")

    # 与 B1/B2 同权重基线对照
    log("\n[4] 与同权重 B1/B2 基线对照（bg_probe.csv）")
    b1 = b2 = None
    with open(CSV_DIR / "bg_probe.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if args.tag and args.tag not in r.get("run_id", ""):
                continue
            if r["split"] != args.split:
                continue
            if r["set"] == "original" and r["bg_acc"]:
                b1 = float(r["bg_acc"])
            if r["set"] == "foreground_removed" and r["bg_acc"]:
                b2 = float(r["bg_acc"])
    if b1 is not None:
        log(f"    B1 原图 {b1:.4f} | B2 去前景 {b2:.4f} | B3 独立场景 {base['bg_acc']:.4f}")
        log("    B3 与 B1/B2 的差不是同一批图，不能直接相减；只用于看“外部场景是否同样可读”。")

    log("\n[5] 结论")
    log(f"    baseline B3 bg_acc = {base['bg_acc']:.4f}"
        f"（水面 {base['acc_water_bg']:.4f} / 陆地 {base['acc_land_bg']:.4f}）")
    for r in rows_out[1:]:
        log(f"    {r['method']:<14} bg_acc={r['bg_acc']:.4f} "
            f"（{r['delta_bg_acc']:+.4f}） "
            f"水面={r['acc_water_bg']:.4f} 陆地={r['acc_land_bg']:.4f}")

    log_path = cfg["logs_dir"] / f"b3_independent_scenes_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"\n总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="B3 独立场景背景识别（准备 + 抑制前后评测）")
    ap.add_argument("--prepare", action="store_true", help="下载数据并生成 manifest/拼图")
    ap.add_argument("--insecure", action="store_true",
                    help="下载时关闭 SSL 校验（仅本机自签名代理需要）")
    ap.add_argument("--local-files-only", action="store_true",
                    help="只复用已下载文件，不访问网络（断网/已下完时用）")
    ap.add_argument("--max-workers", type=int, default=4,
                    help="HF 并发下载数；网络不稳时降到 2~4")
    ap.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--data-dir", default=None,
                    help="默认 data/raw/independent_scenes/intel")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--max-per-class", type=int, default=510)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument("--tag", default="laion")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--random-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--head-means", default=None)
    ap.add_argument("--ltc-heads", default="")
    ap.add_argument("--split", default="val", help="只用于从 bg_probe.csv 找 B1/B2 基线")
    args = ap.parse_args()

    cfg = read_config(args.config)
    if args.data_dir is None:
        args.data_dir = str(cfg["independent_scene_dir"] / "intel")
    if args.prepare:
        prepare(args)
        return
    evaluate(args)


if __name__ == "__main__":
    main()
