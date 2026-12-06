# -*- coding: utf-8 -*-
"""
52_b3_independence_check.py —— B3 独立场景的独立性核查（给导师汇报用）

回答导师的四个问题：
  1) B3 是否与 Waterbirds/CUB 独立？  → 来源目录、文件 MD5、感知哈希近重复
  2) 是否“纯背景”（没有鸟）？        → 类别定义 + 目检拼图 + CLIP bird 探针
  3) 能否做抑制前后对比？            → 引用 b3_independent_scenes_laion.csv 的 baseline/抑制结果
  4) 结论是否可靠？                  → 随机头对照（3 seeds）几乎不掉

用法（PyCharm 右键运行；解释器选 F:\\anaconda\\envs\\clipbg\\python.exe）：
  F:\\anaconda\\envs\\clipbg\\python.exe code/scripts/52_b3_independence_check.py

产物：
  code/results/csv/b3_independence_check.csv   核查汇总（check,value,detail）
  code/results/csv/b3_bird_probe.csv           逐图 bird 探针分数
  code/results/logs/b3_independence_check_<date>.txt
"""

import argparse
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
INTEL_DIR = ROOT / "data" / "raw" / "independent_scenes" / "intel"
WB_DIR = ROOT / "data" / "raw" / "waterbirds"
CSV_DIR = ROOT / "code" / "results" / "csv"
LOG_DIR = ROOT / "code" / "results" / "logs"
IMG_EXTS = {".jpg", ".jpeg", ".png"}
HF_REPO = "resolverkatla/Intel-Image-Classification"
CLASSES = ("sea", "forest", "glacier", "mountain")

# 8-bit 汉明重量查表（用于 dHash 近重复检测）
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def log(msg=""):
    print(msg)


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def dhash(path, size=16):
    """16×16 差分哈希（256 bit），返回 4 个 uint64 字；比 8×8 更能区分低纹理图。"""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return [(v >> (64 * i)) & 0xFFFFFFFFFFFFFFFF for i in range(3, -1, -1)]


def hamming_matrix(a_words, b_words):
    """a_words: uint64 [m,4]，b_words: uint64 [n,4] -> uint8 [m,n] 汉明距离。"""
    m, n = a_words.shape[0], b_words.shape[0]
    total = np.zeros((m, n), dtype=np.uint16)
    for t in range(4):
        x = np.bitwise_xor(a_words[:, t, None], b_words[None, :, t])
        total += POPCOUNT[x.view(np.uint8)].reshape(m, n, 8).sum(axis=2)
    return total


def load_manifest():
    path = INTEL_DIR / "manifest.csv"
    if not path.exists():
        raise SystemExit(f"缺少 {path}，先运行 48_b3_independent_scenes.py --prepare")
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    for r in rows:
        r["_abs"] = INTEL_DIR / r["path"]
    return rows


def list_waterbirds():
    return sorted(p for p in WB_DIR.rglob("*.jpg") if p.is_file())


def run_stats(rows):
    classes = {}
    sizes = {}
    nbytes = []
    for r in rows:
        classes[r["source_class"]] = classes.get(r["source_class"], 0) + 1
        try:
            with Image.open(r["_abs"]) as im:
                sizes[im.size] = sizes.get(im.size, 0) + 1
        except OSError:
            sizes["unreadable"] = sizes.get("unreadable", 0) + 1
        nbytes.append(r["_abs"].stat().st_size)
    return classes, sizes, (min(nbytes), max(nbytes), float(np.mean(nbytes)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird-probe", dest="bird_probe", action="store_true", default=True)
    ap.add_argument("--no-bird-probe", dest="bird_probe", action="store_false")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    args = ap.parse_args()

    t0 = time.time()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_manifest()
    checks = []

    def add(check, value, detail=""):
        checks.append({"check": check, "value": value, "detail": detail})
        log(f"{check:<38} = {value}    {detail}")

    log("=" * 78)
    log("B3 独立性核查（Intel seg_test vs Waterbirds/CUB）")
    log("=" * 78)

    # ---------- 1. 构成 ----------
    classes, sizes, (bmin, bmax, bmean) = run_stats(rows)
    add("b3_dataset", "Intel Image Classification seg_test", HF_REPO)
    add("b3_n_images", len(rows), "manifest.csv 行数")
    add("b3_class_counts", ", ".join(f"{k}:{v}" for k, v in classes.items()),
        "sea=水；forest/glacier/mountain=陆")
    add("b3_image_sizes", ", ".join(f"{w}x{h}:{n}" for (w, h), n in sizes.items()),
        "全部为场景缩略图")
    add("b3_file_bytes_min_mean_max", f"{bmin}/{bmean:.0f}/{bmax}", "字节")

    # ---------- 2. 来源与路径独立 ----------
    intel_abs = [str(r["_abs"].resolve()) for r in rows]
    wb_abs = [str(p.resolve()) for p in list_waterbirds()]
    overlap_paths = set(intel_abs) & set(wb_abs)
    add("waterbirds_n_images", len(wb_abs), "Waterbirds 合成图（class 目录下 jpg）")
    add("path_overlap", len(overlap_paths), "B3 与 Waterbirds 的绝对路径交集")
    add("b3_under_intel_dir", all(p.startswith(str(INTEL_DIR.resolve())) for p in intel_abs),
        "全部位于 data/raw/independent_scenes/intel/")
    add("waterbirds_under_wb_dir", all(p.startswith(str(WB_DIR.resolve())) for p in wb_abs),
        "全部位于 data/raw/waterbirds/")
    add("source_overlap", "0（不同数据集）",
        "Intel 场景挑战 vs CUB-200/Waterbirds 鸟类合成图")

    # ---------- 3. 文件级 MD5 完全重合 ----------
    log("\n[3] 计算 MD5（B3 1020 + Waterbirds 11788，约 1 分钟）...")
    b3_md5 = {}
    for i, r in enumerate(rows):
        b3_md5.setdefault(md5_file(r["_abs"]), []).append(r["path"])
        if (i + 1) % 300 == 0:
            log(f"    B3 {i+1}/{len(rows)}")
    wb_md5 = {}
    wb_paths = list_waterbirds()
    for i, p in enumerate(wb_paths):
        wb_md5.setdefault(md5_file(p), []).append(str(p.relative_to(ROOT)))
        if (i + 1) % 3000 == 0:
            log(f"    Waterbirds {i+1}/{len(wb_paths)}")
    md5_common = set(b3_md5) & set(wb_md5)
    add("md5_exact_overlap", len(md5_common), "文件内容完全相同的图片数（0 = 无复制/无重复使用）")

    # ---------- 4. 感知哈希近重复 ----------
    log("\n[4] 计算 16×16 dHash（256 bit）并做近重复检测（B3 × Waterbirds）...")
    b3_hash = np.array([dhash(r["_abs"]) for r in rows], dtype=np.uint64)
    wb_hash = np.array([dhash(p) for p in wb_paths], dtype=np.uint64)
    min_d, le16, le32 = 256, 0, 0
    worst = None
    for start in range(0, len(rows), 16):
        dm = hamming_matrix(b3_hash[start:start + 16], wb_hash)
        local_min = int(dm.min())
        if local_min < min_d:
            min_d = local_min
            ii, jj = np.unravel_index(np.argmin(dm), dm.shape)
            worst = (rows[start + ii]["path"], str(wb_paths[jj].relative_to(ROOT)))
        le16 += int((dm <= 16).any(axis=1).sum())
        le32 += int((dm <= 32).any(axis=1).sum())
    add("dhash_min_hamming", min_d, f"最近一对：{worst}" if worst else "")
    add("dhash_b3_with_wb_le16", le16, "有任一 Waterbirds 图距离≤16/256 的 B3 图数")
    add("dhash_b3_with_wb_le32", le32, "有任一 Waterbirds 图距离≤32/256 的 B3 图数")

    # ---------- 5. CLIP bird 探针 ----------
    if args.bird_probe:
        log("\n[5] CLIP bird 探针（bird vs landscape/background）...")
        try:
            import open_clip
            import torch
            from open_clip.transform import image_transform

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, _ = open_clip.create_model_and_transforms(
                "ViT-B-16", pretrained=args.pretrained,
                device=device, precision="fp32")
            model.eval()
            tokenizer = open_clip.get_tokenizer("ViT-B-16")
            prompts = ["a photo of a bird.", "a photo of a landscape or background scene."]
            txt = tokenizer(prompts).to(device)
            with torch.no_grad():
                tfeat = model.encode_text(txt)
                tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
            scale = model.logit_scale.exp().clamp(max=100.0)
            pre = image_transform(224, is_train=False,
                                  mean=open_clip.OPENAI_DATASET_MEAN,
                                  std=open_clip.OPENAI_DATASET_STD)
            probs = []
            bs = 32
            for start in range(0, len(rows), bs):
                ims = []
                for r in rows[start:start + bs]:
                    with Image.open(r["_abs"]) as im:
                        ims.append(pre(im.convert("RGB")))
                batch = torch.stack(ims).to(device)
                with torch.no_grad():
                    f = model.encode_image(batch)
                    f = f / f.norm(dim=-1, keepdim=True)
                    p = torch.softmax(scale * f @ tfeat.T, dim=-1)[:, 0]
                probs.extend(p.cpu().tolist())
            probs = np.array(probs)
            add("bird_probe_mean_p", f"{probs.mean():.4f}", "P(bird) 均值（2 类 softmax）")
            add("bird_probe_median_p", f"{np.median(probs):.4f}", "")
            add("bird_probe_frac_gt_0.5", f"{(probs > 0.5).mean():.4f}",
                "判为 bird 的图片比例")
            for cls in CLASSES:
                idx = [i for i, r in enumerate(rows) if r["source_class"] == cls]
                if idx:
                    add(f"bird_probe_{cls}_mean_p", f"{probs[idx].mean():.4f}", f"n={len(idx)}")
            with open(CSV_DIR / "b3_bird_probe.csv", "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["path", "label", "source_class", "p_bird", "p_scene"])
                for r, p in zip(rows, probs):
                    w.writerow([r["path"], r["label"], r["source_class"],
                                f"{p:.6f}", f"{1-p:.6f}"])
            log("    -> code/results/csv/b3_bird_probe.csv")
        except Exception as e:  # 模型/显存问题不应中断核查
            add("bird_probe", "SKIPPED", f"{type(e).__name__}: {e}")
    else:
        add("bird_probe", "SKIPPED", "--no-bird-probe")

    # ---------- 6. 抑制前后对比（引用已有结果） ----------
    res_csv = CSV_DIR / "b3_independent_scenes_laion.csv"
    if res_csv.exists():
        res = list(csv.DictReader(open(res_csv, encoding="utf-8-sig")))
        base = next(r for r in res if r["method"] == "baseline")
        add("suppression_baseline_bg_acc", base["bg_acc"], "b3_independent_scenes_laion.csv")
        for m in ("water", "land", "union", "ltc"):
            r = next((x for x in res if x["method"] == m), None)
            if r:
                add(f"suppression_{m}_delta", r["delta_bg_acc"],
                    f"bg_acc={r['bg_acc']}（{r['heads']}）")
        rr = [x for x in res if x["method"].startswith("random_seed")]
        if rr:
            add("suppression_random_delta_mean",
                f"{np.mean([float(x['delta_bg_acc']) for x in rr]):+.4f}",
                f"{len(rr)} seeds")
    else:
        add("suppression_check", "MISSING", str(res_csv))

    # ---------- 写汇总 ----------
    out = CSV_DIR / "b3_independence_check.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check", "value", "detail"])
        w.writeheader()
        w.writerows(checks)
    log(f"\n汇总 -> {out}")
    log(f"总耗时 {time.time() - t0:.1f}s")
    log_path = LOG_DIR / f"b3_independence_check_{datetime.now():%Y%m%d}.txt"
    log_path.write_text("\n".join(f"{c['check']}\t{c['value']}\t{c['detail']}" for c in checks) + "\n",
                        encoding="utf-8")
    log(f"日志 -> {log_path}")


if __name__ == "__main__":
    main()
