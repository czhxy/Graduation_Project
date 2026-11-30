# -*- coding: utf-8 -*-
"""S48 正式换景：每方向 ≥30 张，LaMa 去鸟 inpaint，逐张 QC + 人工目检图。

在 PyCharm 里：右键本文件 → Run '15_make_swaps'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【区别 pilot（14_swap_pilot.py）】
    1. 数量：默认每方向 40 张（S48 要求 ≥30）；
    2. 修补：默认用 LaMa（simple-lama-inpainting），比 TELEA 干净；--inpaint telea 可回落；
    3. 输出：data/processed/swaps/<direction>/<split>_<src>_on_<donor>.png（val/test 不覆盖）；
    4. 目检：除 3 例细看外，另出整批 contact sheet，供人工逐张目检（S49）。

【方向】（执行手册 S48）
    to_water：陆鸟（陆地背景）→ 水面背景
    to_land ：水鸟（水面背景）→ 陆地背景

【纪律】
    - 源图默认只取 val；test 在 S46 基线冻结前不碰（--allow-test 显式放行才生成）；
    - donor 只取 train 的背景像素，不参与评测；
    - 换景样本只用于评测，不参与选头/选 k/调 prompt。

【输出】
    data/processed/swaps/{to_water,to_land}/            换景图（无损 PNG）
    data/processed/swaps/_donors/                       donor 去鸟背景（目检）
    code/results/csv/swap_qc.csv                        QC 明细（含 split、inpaint、pass）
    code/results/figures/swap_qc_grid.png               3 例/方向细看
    code/results/figures/swaps_contact_{direction}.png  整批缩略图（人工目检用）
    code/results/logs/swaps_<run_id>.txt
"""
import argparse
import csv
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.waterbirds import GROUP_CN, GROUP_NAMES, read_metadata  # noqa: E402
from src.data.swap import (  # noqa: E402
    composite_swap, dilate_mask, inpaint_background, inpaint_lama,
    load_mask, resize_background,
)

CONFIG = ROOT / "code" / "configs" / "base.yaml"
OUT_ROOT = ROOT / "data" / "processed" / "swaps"
CSV_DIR = ROOT / "code" / "results" / "csv"
FIG_DIR = ROOT / "code" / "results" / "figures"

DIRECTIONS = [
    {"name": "to_water", "shortcut": "water_shortcut", "src_group": 2, "donor_place": 1,
     "cn": "陆鸟（陆地背景）→ 水面背景"},
    {"name": "to_land", "shortcut": "land_shortcut", "src_group": 0, "donor_place": 0,
     "cn": "水鸟（水面背景）→ 陆地背景"},
]
DONOR_MAX_RATIO = 0.12
DONOR_MAX_LAB_DIST = 12.0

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
    return {
        "data_root": (base / find(r"^\s*data_root:\s*(\S+)")).resolve(),
        "mask_dir": (base / find(r"^\s*segmentations_dir:\s*(\S+)")).resolve(),
        "logs_dir": (base / find(r"^\s*logs_dir:\s*(\S+)")).resolve(),
        "blend_px": int(find(r"^\s*blend_px:\s*(\d+)", "2")),
        "min_mask_ratio": float(find(r"^\s*min_mask_ratio:\s*([\d.]+)", "0.05")),
        "max_mask_ratio": float(find(r"^\s*max_mask_ratio:\s*([\d.]+)", "0.60")),
        "seed": int(find(r"^\s*seed:\s*(\d+)", "42")),
    }


def ratio_of(mask_dir, img_filename):
    return float(load_mask(mask_dir, img_filename).mean())


def pick_sources(meta, cfg, split_id, src_group, n, rng):
    cand = [r for r in meta if r["split"] == split_id and r["group"] == src_group]
    rng.shuffle(cand)
    picked = []
    for r in cand:
        ratio = ratio_of(cfg["mask_dir"], r["img_filename"])
        if cfg["min_mask_ratio"] <= ratio <= cfg["max_mask_ratio"]:
            picked.append({**r, "mask_ratio": ratio})
            if len(picked) == n:
                break
    return picked


def pick_donors(meta, cfg, donor_place, n, rng):
    cand = [r for r in meta if r["split"] == 0 and r["place"] == donor_place]
    rng.shuffle(cand)
    picked = []
    for r in cand:
        ratio = ratio_of(cfg["mask_dir"], r["img_filename"])
        if cfg["min_mask_ratio"] <= ratio <= DONOR_MAX_RATIO:
            picked.append({**r, "mask_ratio": ratio})
            if len(picked) == n:
                break
    return picked


def build_one(cfg, src, donor, inpaint_mode, lama):
    src_img = np.asarray(Image.open(cfg["data_root"] / src["img_filename"]).convert("RGB"))
    fg = load_mask(cfg["mask_dir"], src["img_filename"],
                   target_size=(src_img.shape[1], src_img.shape[0]))

    donor_img = np.asarray(Image.open(cfg["data_root"] / donor["img_filename"]).convert("RGB"))
    donor_mask = load_mask(cfg["mask_dir"], donor["img_filename"],
                           target_size=(donor_img.shape[1], donor_img.shape[0]))
    if inpaint_mode == "lama":
        donor_bg = inpaint_lama(lama, donor_img, donor_mask, dilate_px=8)
    else:
        donor_bg = inpaint_background(donor_img, donor_mask)

    fill = dilate_mask(donor_mask, 8)
    ring = dilate_mask(donor_mask, 28) & ~fill
    lab = cv2.cvtColor(donor_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    donor_lab_dist = (float(np.linalg.norm(lab[fill].mean(0) - lab[ring].mean(0)))
                      if fill.any() and ring.any() else 0.0)
    donor_bg = resize_background(donor_bg, src_img.shape[:2])

    swap = composite_swap(src_img, donor_bg, fg, feather_px=max(cfg["blend_px"], 3))

    fg_px = fg.astype(bool)
    fg_maxdiff = (float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[fg_px].max())
                  if fg_px.any() else 0.0)
    bg_mae = (float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[~fg_px].mean())
              if (~fg_px).any() else 0.0)
    qc = {"fg_maxdiff": fg_maxdiff, "bg_mae": bg_mae, "fg_ratio": float(fg_px.mean()),
          "fg_px": int(fg_px.sum()), "donor_ratio": float(donor["mask_ratio"]),
          "donor_lab_dist": donor_lab_dist}
    return swap, src_img, donor_bg, qc


def contact_sheet(items, name, title, cols=8, thumb=260):
    """整批缩略图：人工目检用，标题=源图 id，边框=真实类别。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
    })
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.75, rows * 1.75 + 0.8))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.55 / (rows * 1.75 + 0.8),
                        bottom=0.01, hspace=0.18, wspace=0.05)
    fig.text(0.01, 0.995, title, fontsize=13, fontweight="bold", ha="left", va="top")
    for idx, ax in enumerate(axes.ravel()):
        ax.set_axis_off()
        if idx >= len(items):
            continue
        img, cap, border = items[idx]
        canvas = Image.new("RGB", (thumb, thumb), "#fcfcfb")
        im = Image.fromarray(img)
        im.thumbnail((thumb, thumb), Image.LANCZOS)
        canvas.paste(im, ((thumb - im.width) // 2, (thumb - im.height) // 2))
        ax.imshow(canvas)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(border); sp.set_linewidth(1.2)
        ax.set_title(cap, fontsize=6.3, loc="center", pad=1.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    log(f"    整批目检图 → code/results/figures/{name}.png")


def detail_grid(items, name, title):
    """3 例/方向细看（原图 vs 换景）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
    })
    n = len(items)
    fig, axes = plt.subplots(n, 2, figsize=(10.5, 3.4 * n))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.03, hspace=0.18, wspace=0.03)
    fig.text(0.03, 0.985, title, fontsize=13, fontweight="bold", ha="left", va="top")
    for i, (src_img, swap, cap) in enumerate(items):
        for j, (img, lab) in enumerate([(src_img, "原图"), (swap, "换景")]):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#c3c2b7"); sp.set_linewidth(0.8)
            ax.set_title(f"{cap} · {lab}", fontsize=8, loc="left", pad=3)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    log(f"    细看目检图 → code/results/figures/{name}.png")


def main():
    ap = argparse.ArgumentParser(description="S48 正式换景（LaMa inpaint）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="S46 基线冻结前禁止生成 test 换景；确需生成时显式加此项")
    ap.add_argument("--n", type=int, default=40, help="每方向张数（S48 要求 ≥30）")
    ap.add_argument("--inpaint", default="lama", choices=["lama", "telea"])
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("按项目纪律，S46 基线冻结前不碰 test；确需生成请加 --allow-test")

    t_all = time.time()
    cfg = read_config(args.config)
    split_id = {"val": 1, "test": 2}[args.split]
    run_id = f"{datetime.now():%Y%m%d}_swaps_{args.split}_n{args.n}_seed{cfg['seed']}"
    rng = random.Random(cfg["seed"])

    log("=" * 78)
    log(f"S48 正式换景 · split={args.split} · 每方向 {args.n} 张 · inpaint={args.inpaint}")
    log("=" * 78)
    log(f"[0] run_id = {run_id}")

    lama = None
    if args.inpaint == "lama":
        from simple_lama_inpainting import SimpleLama
        t0 = time.time()
        lama = SimpleLama()
        log(f"    LaMa 已加载（{time.time() - t0:.1f}s），首次运行会自动下载 big-lama.pt")

    meta = read_metadata(cfg["data_root"])
    all_rows = []
    detail_items = {"to_water": [], "to_land": []}
    contact_items = {"to_water": [], "to_land": []}

    for d in DIRECTIONS:
        log("\n" + "-" * 78)
        log(f"[{d['name']}] {d['cn']}")
        out_dir = OUT_ROOT / d["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        donor_dir = OUT_ROOT / "_donors"
        donor_dir.mkdir(parents=True, exist_ok=True)

        # 只清理本 split 的旧 PNG，避免误删另一 split 的产物
        for p in out_dir.glob(f"{args.split}_*.png"):
            p.unlink()

        sources = pick_sources(meta, cfg, split_id, d["src_group"], args.n, rng)
        donors = pick_donors(meta, cfg, d["donor_place"], max(8 * len(sources), 120), rng)
        log(f"    源图 {len(sources)} 张（{GROUP_NAMES[d['src_group']]}）| donor 候选 {len(donors)}")

        used = set()
        pool_idx = 0
        pairs = 0
        for src in sources:
            chosen = None
            while pool_idx < len(donors):
                donor = donors[pool_idx]; pool_idx += 1
                if (donor["img_id"] in used or donor["img_id"] == src["img_id"]
                        or donor["place_filename"] == src["place_filename"]):
                    continue
                swap, src_img, donor_bg, qc = build_one(cfg, src, donor, args.inpaint, lama)
                if qc["donor_lab_dist"] > DONOR_MAX_LAB_DIST and pool_idx < len(donors):
                    continue
                chosen = (donor, swap, src_img, donor_bg, qc)
                break
            if chosen is None:
                log(f"    ⚠ 源 #{src['img_id']} 找不到合适 donor，跳过")
                continue
            donor, swap, src_img, donor_bg, qc = chosen
            used.add(donor["img_id"])

            out_path = out_dir / f"{args.split}_{src['img_id']:05d}_on_{donor['img_id']:05d}.png"
            Image.fromarray(swap).save(out_path)
            Image.fromarray(donor_bg).save(donor_dir / f"{args.split}_{donor['img_id']:05d}.png")

            saved = np.asarray(Image.open(out_path).convert("RGB"))
            src_saved = np.asarray(Image.open(cfg["data_root"] / src["img_filename"]).convert("RGB"))
            fg = load_mask(cfg["mask_dir"], src["img_filename"],
                           target_size=(saved.shape[1], saved.shape[0]))
            fg_maxdiff_saved = float(
                np.abs(saved.astype(np.int16) - src_saved.astype(np.int16))[fg].max())

            ok = (qc["fg_maxdiff"] == 0 and fg_maxdiff_saved == 0
                  and cfg["min_mask_ratio"] <= qc["fg_ratio"] <= cfg["max_mask_ratio"]
                  and qc["bg_mae"] >= 8.0
                  and qc["donor_lab_dist"] <= DONOR_MAX_LAB_DIST)
            all_rows.append({
                "split": args.split, "direction": d["name"], "shortcut": d["shortcut"],
                "source_img_id": src["img_id"], "source_img_filename": src["img_filename"],
                "source_group": GROUP_NAMES[src["group"]],
                "donor_img_id": donor["img_id"], "donor_img_filename": donor["img_filename"],
                "donor_place": donor["place"], "donor_ratio": f"{qc['donor_ratio']:.6f}",
                "donor_lab_dist": f"{qc['donor_lab_dist']:.3f}",
                "out_path": str(out_path.relative_to(ROOT)),
                "fg_px": qc["fg_px"], "fg_ratio": f"{qc['fg_ratio']:.6f}",
                "fg_maxdiff": f"{qc['fg_maxdiff']:.6f}",
                "fg_maxdiff_saved": f"{fg_maxdiff_saved:.6f}",
                "bg_mae": f"{qc['bg_mae']:.3f}", "inpaint": args.inpaint,
                "pass": int(ok),
                "note": "" if ok else "未通过自动 QC，需人工复核",
            })
            pairs += 1
            if len(detail_items[d["name"]]) < 3:
                detail_items[d["name"]].append((src_img, swap,
                                                f"#{src['img_id']} → donor #{donor['img_id']}"))
            contact_items[d["name"]].append(
                (swap, f"#{src['img_id']}", "#eb6834" if src["y"] == 1 else "#2a78d6"))

        log(f"    生成 {pairs} 张，自动 QC 通过 {sum(int(r['pass']) for r in all_rows if r['direction'] == d['name'])}/{pairs}")

    # ---------- 落盘（按 split 合并，保留另一 split 的旧行） ----------
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    qc_path = CSV_DIR / "swap_qc.csv"
    cols = list(all_rows[0].keys())
    old_rows = []
    if qc_path.exists():
        with open(qc_path, newline="", encoding="utf-8") as f:
            old_rows = [r for r in csv.DictReader(f) if r.get("split") != args.split]
    with open(qc_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(old_rows + all_rows)
    log(f"\n[1] QC 明细 → {qc_path.relative_to(ROOT)}（本 split {len(all_rows)} 行，"
        f"文件合计 {len(old_rows) + len(all_rows)} 行）")

    for d in DIRECTIONS:
        detail_grid(detail_items[d["name"]], f"swap_qc_detail_{args.split}_{d['name']}",
                    f"换景细看 · {args.split} · {d['cn']}")
        contact_sheet(contact_items[d["name"]], f"swaps_contact_{args.split}_{d['name']}",
                      f"整批目检 · {args.split} · {d['cn']}（{len(contact_items[d['name']])} 张，边框=真实类别）")

    # S49 要求的单张 QC 网格：两方向各 3 例
    combined = []
    for d in DIRECTIONS:
        for it in detail_items[d["name"]][:3]:
            combined.append((it[0], it[1], f"{d['name']} · {it[2]}"))
    detail_grid(combined, f"swap_qc_grid_{args.split}",
                f"换景 QC（{args.split}）：两方向各 3 例（左=原图，右=换景）")

    n_pass = sum(int(r["pass"]) for r in all_rows)
    log(f"\n[2] 汇总：{n_pass}/{len(all_rows)} 自动 QC 通过"
        + (" ✅" if n_pass == len(all_rows) else f"；排除率 {(len(all_rows) - n_pass) / len(all_rows):.1%}"))
    log("    下一步：人工目检 code/results/figures/swaps_contact_*.png；不达标样本记入排除清单后再算 S50。")

    log_path = cfg["logs_dir"] / f"swaps_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"    总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
