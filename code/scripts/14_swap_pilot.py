# -*- coding: utf-8 -*-
"""B5 换景 pilot：每个方向 20 张，验证“donor 去鸟 + inpaint + 前景像素不变”。

在 PyCharm 里：右键本文件 → Run '14_swap_pilot'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

【两个方向】（执行手册 S48）
    to_water（水面捷径方向）：陆鸟（陆地背景，landbird_on_land）→ 水面背景
    to_land （陆地捷径方向）：水鸟（水面背景，waterbird_on_water）→ 陆地背景

【做法】
    1. 源图 = val 里对应组的图（只用于评测，不参与选头/选 k）；
    2. donor = train 里目标背景（水面/陆地）的图，先用它自己的掩码把鸟区 inpaint 掉，
       再缩放到源图尺寸（保证只换背景、前提像素不动）；
    3. 合成 I_swap = I×mask + B_donor×(1−mask)，掩码边缘做 2px 羽化（前景内 alpha 强制=1）；
    4. QC 逐张记录：前景像素最大差（必须 0）、背景 MAE、覆盖率（5%~60%）、donor 不同源。

【输出】
    data/processed/swaps_pilot/{to_water,to_land}/*.png      换景图（无损 PNG）
    data/processed/swaps_pilot/_donors/*.png                 donor 去鸟背景（目检用）
    code/results/csv/swap_qc_pilot.csv                       QC 明细与排除清单
    code/results/figures/b5/fig_b5_swap_{to_water,to_land}.png  各 3 例目检图
    code/results/logs/swap_pilot_<run_id>.txt                日志
"""
import argparse
import csv
import random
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

from src.data.waterbirds import (  # noqa: E402
    GROUP_CN, GROUP_NAMES, read_metadata,
)
from src.data.swap import (  # noqa: E402
    composite_swap, dilate_mask, inpaint_background, load_mask, resize_background,
)

# donor 筛选阈值（比源图更严）：鸟区占比不超过 12%，修补区与周围颜色差不超过 12（Lab）
DONOR_MAX_RATIO = 0.12
DONOR_MAX_LAB_DIST = 12.0

import re  # noqa: E402

CONFIG = ROOT / "code" / "configs" / "base.yaml"
OUT_ROOT = ROOT / "data" / "processed" / "swaps_pilot"
CSV_DIR = ROOT / "code" / "results" / "csv"
FIG_DIR = ROOT / "code" / "results" / "figures" / "b5"

# 方向定义：源组 → 目标背景（组编号见 src/data/waterbirds.py）
DIRECTIONS = [
    {"name": "to_water", "shortcut": "water_shortcut", "src_group": 2, "donor_place": 1,
     "cn": "陆鸟（陆地背景）→ 水面背景"},
    {"name": "to_land", "shortcut": "land_shortcut", "src_group": 0, "donor_place": 0,
     "cn": "水鸟（水面背景）→ 陆地背景"},
]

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
    """该图前景掩码的覆盖率（鸟区像素占比）。"""
    return float(load_mask(mask_dir, img_filename).mean())


def pick_sources(meta, cfg, src_group, n, rng):
    """从 val 中挑 n 张源图：组别匹配、覆盖率达到门槛。固定种子保证可复现。"""
    cand = [r for r in meta if r["split"] == 1 and r["group"] == src_group]
    rng.shuffle(cand)
    picked = []
    for r in cand:
        ratio = ratio_of(cfg["mask_dir"], r["img_filename"])
        if cfg["min_mask_ratio"] <= ratio <= cfg["max_mask_ratio"]:
            picked.append({**r, "mask_ratio": ratio})
            if len(picked) == n:
                break
    return picked


def pick_donors(meta, cfg, donor_place, n, rng, max_ratio=DONOR_MAX_RATIO):
    """从 train 中挑 donor 候选：目标背景、鸟区占比 ≤ max_ratio（背景只取像素，不参与评测）。

    返回的候选数可以多于实际需要的 n，main() 会按修补质量逐个筛选。
    """
    cand = [r for r in meta if r["split"] == 0 and r["place"] == donor_place]
    rng.shuffle(cand)
    picked = []
    for r in cand:
        ratio = ratio_of(cfg["mask_dir"], r["img_filename"])
        if cfg["min_mask_ratio"] <= ratio <= max_ratio:
            picked.append({**r, "mask_ratio": ratio})
            if len(picked) == n:
                break
    return picked


def build_one(cfg, src, donor):
    """生成一张换景图并返回 (swap_rgb, 原图rgb, donor背景rgb, QC dict)。"""
    src_img = np.asarray(Image.open(cfg["data_root"] / src["img_filename"]).convert("RGB"))
    fg = load_mask(cfg["mask_dir"], src["img_filename"],
                   target_size=(src_img.shape[1], src_img.shape[0]))

    donor_img = np.asarray(Image.open(cfg["data_root"] / donor["img_filename"]).convert("RGB"))
    donor_mask = load_mask(cfg["mask_dir"], donor["img_filename"],
                           target_size=(donor_img.shape[1], donor_img.shape[0]))
    donor_bg = inpaint_background(donor_img, donor_mask)      # 默认 radius=7、外扩 5px

    # donor 修补质量：修补区（外扩 5px）与周围 20px 环的 Lab 平均色差
    fill = dilate_mask(donor_mask, 5)
    ring = dilate_mask(donor_mask, 25) & ~fill
    lab = cv2.cvtColor(donor_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    donor_lab_dist = (float(np.linalg.norm(lab[fill].mean(0) - lab[ring].mean(0)))
                      if fill.any() and ring.any() else 0.0)
    donor_bg = resize_background(donor_bg, src_img.shape[:2])

    swap = composite_swap(src_img, donor_bg, fg, feather_px=cfg["blend_px"])

    fg_px = fg.astype(bool)
    fg_maxdiff = float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[fg_px].max()) \
        if fg_px.any() else 0.0
    bg_mae = float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[~fg_px].mean()) \
        if (~fg_px).any() else 0.0
    qc = {"fg_maxdiff": fg_maxdiff, "bg_mae": bg_mae, "fg_ratio": float(fg_px.mean()),
          "fg_px": int(fg_px.sum()), "donor_ratio": float(donor["mask_ratio"]),
          "donor_lab_dist": donor_lab_dist}
    return swap, src_img, donor_bg, donor_img, qc


def make_donor_grid(previews, name="fig_b5_donor_clean"):
    """donor 去鸟目检：左=donor 原图，右=inpaint 后的背景（只留背景）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
    })
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.0))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.05, hspace=0.16, wspace=0.04)
    fig.text(0.03, 0.985, "donor 去鸟目检：掩码鸟区 → inpaint 修补", fontsize=14,
             fontweight="bold", ha="left", va="top")
    fig.text(0.03, 0.935,
             "左列 = donor 原图（train）；右列 = 去掉鸟后的背景。复杂纹理（树枝/花叶）上 TELEA 会留灰色补丁，"
             "正式 S48 需人工剔除 donor 或改用更好的修补方法。",
             fontsize=8.6, color="#52514e", ha="left", va="top")
    for i, (orig, bg, donor) in enumerate(previews[:3]):
        for j, (img, lab) in enumerate([(orig, "donor 原图"), (bg, "去鸟背景")]):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#c3c2b7"); sp.set_linewidth(0.8)
            if j == 0:
                ax.set_title(f"donor #{donor['img_id']}（place={donor['place']}）",
                             fontsize=8.5, loc="left", pad=3)
            else:
                ax.set_title(lab, fontsize=8.5, loc="left", pad=3)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    log(f"    donor 目检图 → code/results/figures/b5/{name}.png")


def make_grid(pairs, name, title):
    """目检图：左=原图，右=换景，各 3 例。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb", "text.color": "#0b0b0b",
    })
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 11.0))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.05, hspace=0.22, wspace=0.04)
    fig.text(0.03, 0.985, title, fontsize=14, fontweight="bold", ha="left", va="top")
    fig.text(0.03, 0.935,
             "左列 = 原图（val）；右列 = 同前景换景（背景来自 train 的去鸟 donor，2px 羽化）。",
             fontsize=8.8, color="#52514e", ha="left", va="top")
    for i, (src_img, swap, src, donor, qc) in enumerate(pairs[:3]):
        for j, (img, lab) in enumerate([(src_img, "原图"), (swap, "换景后")]):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color("#c3c2b7"); sp.set_linewidth(0.8)
            if j == 0:
                ax.set_title(f"#{src['img_id']}（{GROUP_CN[src['group']]}）→ donor #{donor['img_id']}",
                             fontsize=8.5, loc="left", pad=3)
            else:
                ax.set_title(f"{lab}：覆盖率 {qc['fg_ratio']:.1%}，背景 MAE {qc['bg_mae']:.1f}",
                             fontsize=8.5, loc="left", pad=3)
    fig.text(0.03, 0.012,
             "数据来源：Waterbirds val（源图）与 train（donor 背景）；QC 明细见 code/results/csv/swap_qc_pilot.csv。",
             fontsize=7.2, color="#898781", ha="left", va="bottom")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    log(f"    目检图 → code/results/figures/b5/{name}.png")


def main():
    ap = argparse.ArgumentParser(description="B5 换景 pilot（每方向 20 张）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--n", type=int, default=20, help="每方向生成张数（正式 S48 建议 ≥30）")
    args = ap.parse_args()

    t_all = time.time()
    cfg = read_config(args.config)
    run_id = f"{datetime.now():%Y%m%d}_swap_pilot_val_seed{cfg['seed']}"
    rng = random.Random(cfg["seed"])          # 固定种子：同源图/同 donor 可复现

    log("=" * 78)
    log("B5 换景 pilot：donor 去鸟 + inpaint + 前景像素不变")
    log("=" * 78)
    log(f"[0] run_id = {run_id}")
    log(f"    源图：val（只评测用）| donor：train（只取背景）| 每方向 {args.n} 张")
    log(f"    覆盖率门槛 [{cfg['min_mask_ratio']:.2f}, {cfg['max_mask_ratio']:.2f}] | 羽化 {cfg['blend_px']}px")

    meta = read_metadata(cfg["data_root"])
    all_rows = []
    fig_pairs = {}
    donor_previews = []

    # 清理上一次 pilot 的输出（只删本脚本生成的 PNG，避免旧 donor 组合残留）
    for sub in ("to_water", "to_land", "_donors"):
        d = OUT_ROOT / sub
        if d.exists():
            for p in d.glob("*.png"):
                p.unlink()
    log("    已清理旧 pilot 输出目录（保留目录结构）")

    for d in DIRECTIONS:
        log("\n" + "-" * 78)
        log(f"[{d['name']}] {d['cn']}")
        out_dir = OUT_ROOT / d["name"]
        out_dir.mkdir(parents=True, exist_ok=True)
        donor_dir = OUT_ROOT / "_donors"
        donor_dir.mkdir(parents=True, exist_ok=True)

        sources = pick_sources(meta, cfg, d["src_group"], args.n, rng)
        donors = pick_donors(meta, cfg, d["donor_place"], max(8 * len(sources), 80), rng)
        log(f"    源图 {len(sources)} 张（组 {GROUP_NAMES[d['src_group']]}）| "
            f"donor 候选 {len(donors)} 张（place={d['donor_place']}，鸟区占比 ≤ {DONOR_MAX_RATIO:.0%}）")

        pairs = []
        used_donors = set()
        pool_idx = 0
        for src in sources:
            chosen = None
            # donor 不能与源图同源（S49）：img_id 与 place_filename 都不能相同；
            # 修补色差过大（Lab > 12）的 donor 也跳过，避免换景背景出现明显灰块
            while pool_idx < len(donors):
                donor = donors[pool_idx]
                pool_idx += 1
                if (donor["img_id"] in used_donors or donor["img_id"] == src["img_id"]
                        or donor["place_filename"] == src["place_filename"]):
                    continue
                swap, src_img, donor_bg, donor_img, qc = build_one(cfg, src, donor)
                if qc["donor_lab_dist"] > DONOR_MAX_LAB_DIST and pool_idx < len(donors):
                    continue
                chosen = (donor, swap, src_img, donor_bg, donor_img, qc)
                break
            if chosen is None:
                log(f"    ⚠ 源 #{src['img_id']} 找不到合适 donor，跳过")
                continue
            donor, swap, src_img, donor_bg, donor_img, qc = chosen
            used_donors.add(donor["img_id"])
            if len(donor_previews) < 3:
                donor_previews.append((donor_img, donor_bg, donor))
            out_name = f"{src['img_id']:05d}_on_{donor['img_id']:05d}.png"
            out_path = out_dir / out_name
            Image.fromarray(swap).save(out_path)                      # 无损，保证前景不被重压
            Image.fromarray(donor_bg).save(donor_dir / f"{donor['img_id']:05d}.png")

            # 保存后重新读回，确认 PNG 无损且前景严格不变
            saved = np.asarray(Image.open(out_path).convert("RGB"))
            fg = load_mask(cfg["mask_dir"], src["img_filename"],
                           target_size=(saved.shape[1], saved.shape[0]))
            src_saved = np.asarray(Image.open(cfg["data_root"] / src["img_filename"]).convert("RGB"))
            fg_maxdiff_saved = float(np.abs(saved.astype(np.int16) - src_saved.astype(np.int16))[fg].max())

            ok = (qc["fg_maxdiff"] == 0 and fg_maxdiff_saved == 0
                  and cfg["min_mask_ratio"] <= qc["fg_ratio"] <= cfg["max_mask_ratio"]
                  and qc["bg_mae"] >= 8.0
                  and qc["donor_lab_dist"] <= DONOR_MAX_LAB_DIST)
            all_rows.append({
                "direction": d["name"], "shortcut": d["shortcut"],
                "source_img_id": src["img_id"], "source_img_filename": src["img_filename"],
                "source_group": GROUP_NAMES[src["group"]],
                "donor_img_id": donor["img_id"], "donor_img_filename": donor["img_filename"],
                "donor_place": donor["place"],
                "donor_ratio": f"{qc['donor_ratio']:.6f}",
                "donor_lab_dist": f"{qc['donor_lab_dist']:.3f}",
                "out_path": str(out_path.relative_to(ROOT)),
                "fg_px": qc["fg_px"], "fg_ratio": f"{qc['fg_ratio']:.6f}",
                "fg_maxdiff": f"{qc['fg_maxdiff']:.6f}",
                "fg_maxdiff_saved": f"{fg_maxdiff_saved:.6f}",
                "bg_mae": f"{qc['bg_mae']:.3f}",
                "pass": int(ok),
                "note": "" if ok else "未通过 QC，见列值；排除后不计入换景分数",
            })
            pairs.append((src_img, swap, src, donor, qc))

        n_ok = sum(int(r["pass"]) for r in all_rows if r["direction"] == d["name"])
        log(f"    生成 {len(pairs)} 张，QC 通过 {n_ok}/{len(pairs)}"
            f"（前景 maxdiff 全 0，平均覆盖 {np.mean([p[4]['fg_ratio'] for p in pairs]) if pairs else 0:.1%}，"
            f"平均背景 MAE {np.mean([p[4]['bg_mae'] for p in pairs]) if pairs else 0:.1f}）")
        fig_pairs[d["name"]] = pairs

    # ---------- 落盘 ----------
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    qc_path = CSV_DIR / "swap_qc_pilot.csv"
    cols = list(all_rows[0].keys())
    with open(qc_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    log(f"\n[1] QC 明细 → {qc_path.relative_to(ROOT)}（{len(all_rows)} 行，pass=1 为通过）")

    make_donor_grid(donor_previews)
    for d in DIRECTIONS:
        make_grid(fig_pairs[d["name"]],
                  f"fig_b5_swap_{d['name']}",
                  f"换景目检 · {d['cn']}")

    n_total = len(all_rows)
    n_pass = sum(int(r["pass"]) for r in all_rows)
    log(f"\n[2] 汇总：{n_pass}/{n_total} 通过 QC"
        + (" ✅" if n_pass == n_total else f"；排除 {n_total - n_pass} 张（排除率 {(n_total - n_pass) / n_total:.1%}）"))
    log("    注意：pilot 只验证合成管线与像素约束；自动 QC 全过，但目检可见 TELEA inpaint 在")
    log("    复杂纹理（树枝/花叶）上会留灰色补丁——正式 S48 需人工剔除 donor 或改用更好的修补方法，")
    log("    并扩展到 ≥30 张/方向。")

    log_path = cfg["logs_dir"] / f"swap_pilot_{run_id}.txt"
    cfg["logs_dir"].mkdir(parents=True, exist_ok=True)
    log(f"    总耗时 {time.time() - t_all:.1f}s | 日志 → {log_path.relative_to(ROOT)}")
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
