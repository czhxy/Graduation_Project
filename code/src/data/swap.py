# -*- coding: utf-8 -*-
"""B5 换景：同前景换景的合成工具（S48 正式版与 pilot 共用）。

公式（执行手册 S48）：
    I_swap = I × mask + B_donor × (1 − mask)
    - mask = 1 处取原图 I 的像素（前景，必须逐像素不变）
    - mask = 0 处取 donor 背景 B_donor 的像素
    - donor 必须先去鸟：用 donor 自己的掩码把鸟区置换成 inpaint 修补后的背景，
      否则会把“第二只鸟”贴进换景图，换景分数作废。

预实验和正式实验共用候选采样、合成与质检。两个入口各自控制样本数量和输出。

约定：
    - 图像均为 RGB uint8（H, W, 3）
    - 掩码为 bool（True = 鸟/前景），由 CUB segmentations 的 255 得到
    - 边缘羽化只发生在掩码外（alpha 在 fg 内强制 = 1），保证前景像素严格不变
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_mask(mask_dir, img_filename, target_size=None):
    """读取某张图对应的前景掩码，返回 bool 数组（True=鸟）。

    mask_dir : segmentations 目录
    img_filename : metadata 里的相对路径（.jpg），自动换成 .png
    target_size : (W, H)；与掩码尺寸不一致时按最近邻缩放
    """
    path = Path(mask_dir) / Path(img_filename).with_suffix(".png")
    if not path.exists():
        raise FileNotFoundError(f"掩码不存在：{path}")
    mask_img = Image.open(path).convert("L")
    if target_size is not None and mask_img.size != tuple(target_size):
        mask_img = mask_img.resize(tuple(target_size), Image.NEAREST)
    return np.asarray(mask_img) > 127


def dilate_mask(mask, px):
    """把掩码向外扩 px 像素（donor 去鸟时用，确保鸟边缘也被修掉）。"""
    if px <= 0:
        return mask.copy()
    kernel = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def inpaint_background(image_rgb, bird_mask, radius=7, dilate_px=5):
    """把 donor 图里的鸟区 inpaint 修补掉，返回“只留背景”的图；原图不改。

    image_rgb : np.uint8 (H,W,3)
    bird_mask : bool (H,W)，True=鸟
    radius    : cv2.inpaint 的邻域半径（像素）；7 比 3 更平滑
    dilate_px : inpaint 前把掩码外扩的像素数，覆盖鸟边缘残留

    注意：TELEA inpaint 在复杂纹理（天空、树枝）上仍可能留灰色补丁，
    正式 S48 建议对 donor 做人工目检或换更好的修补方法。
    """
    if not bird_mask.any():
        return image_rgb.copy()
    m = dilate_mask(bird_mask, dilate_px).astype(np.uint8) * 255
    return cv2.inpaint(image_rgb, m, radius, cv2.INPAINT_TELEA)


def composite_swap(source_rgb, donor_bg_rgb, fg_mask, feather_px=2):
    """按公式合成换景图；返回 uint8 RGB。

    source_rgb  : 原图（前景来源）
    donor_bg_rgb: 已去鸟的 donor 背景，尺寸必须与 source 相同
    fg_mask     : 原图前景掩码（True=鸟）
    feather_px  : 边缘羽化宽度；0 表示硬边。羽化只在掩码外，前景像素仍严格等于原图。
    """
    assert source_rgb.shape == donor_bg_rgb.shape, \
        f"源图 {source_rgb.shape} 与 donor 背景 {donor_bg_rgb.shape} 尺寸不一致"
    if feather_px > 0:
        alpha = cv2.GaussianBlur(fg_mask.astype(np.float32), (0, 0), sigmaX=feather_px)
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha[fg_mask] = 1.0                     # ★ 前景像素必须 100% 来自原图
    else:
        alpha = fg_mask.astype(np.float32)
    out = alpha[..., None] * source_rgb.astype(np.float32) \
        + (1.0 - alpha[..., None]) * donor_bg_rgb.astype(np.float32)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def inpaint_lama(lama_model, image_rgb, bird_mask, dilate_px=8):
    """用 LaMa 模型修补鸟区（比 TELEA 干净，正式 S48 推荐）。

    lama_model : simple_lama_inpainting.SimpleLama 实例（只建一次，别每张重建）
    image_rgb  : np.uint8 (H,W,3)
    bird_mask  : bool (H,W)，True=鸟
    dilate_px  : 掩码外扩像素

    返回与输入同尺寸的 uint8 RGB；LaMa 内部会 pad 到 8 的倍数，这里裁回原尺寸。
    """
    if not bird_mask.any():
        return image_rgb.copy()
    m = dilate_mask(bird_mask, dilate_px).astype(np.uint8) * 255
    out = np.asarray(lama_model(Image.fromarray(image_rgb), Image.fromarray(m)))
    h, w = image_rgb.shape[:2]
    return out[:h, :w].copy()


def resize_background(donor_bg_rgb, size_hw):
    """把 donor 背景缩放到源图尺寸（只动背景，不动前景）。size_hw=(H,W)。"""
    h, w = size_hw
    img = Image.fromarray(donor_bg_rgb).resize((w, h), Image.LANCZOS)
    return np.asarray(img)


DIRECTIONS = [
    {"name": "to_water", "shortcut": "water_shortcut", "src_group": 2, "donor_place": 1,
     "cn": "陆鸟（陆地背景）→ 水面背景"},
    {"name": "to_land", "shortcut": "land_shortcut", "src_group": 0, "donor_place": 0,
     "cn": "水鸟（水面背景）→ 陆地背景"},
]
DONOR_MAX_RATIO = 0.12
DONOR_MAX_LAB_DIST = 12.0


def _pick(candidates, cfg, n, rng, upper):
    """先打乱再按掩码覆盖率筛选，保留历史随机数消费顺序。"""
    rng.shuffle(candidates)
    picked = []
    for row in candidates:
        ratio = float(load_mask(cfg["mask_dir"], row["img_filename"]).mean())
        if cfg["min_mask_ratio"] <= ratio <= upper:
            picked.append({**row, "mask_ratio": ratio})
            if len(picked) == n:
                break
    return picked


def pick_sources(meta, cfg, split_id, src_group, n, rng):
    candidates = [r for r in meta if r["split"] == split_id and r["group"] == src_group]
    return _pick(candidates, cfg, n, rng, cfg["max_mask_ratio"])


def pick_donors(meta, cfg, donor_place, n, rng):
    candidates = [r for r in meta if r["split"] == 0 and r["place"] == donor_place]
    return _pick(candidates, cfg, n, rng, DONOR_MAX_RATIO)


def build_swap(cfg, src, donor, inpaint_mode, lama=None, *, pilot=False):
    """预实验按 5 像素计算质检边界，正式版两种修补算法均按 8 像素计算。"""
    src_img = np.asarray(Image.open(cfg["data_root"] / src["img_filename"]).convert("RGB"))
    fg = load_mask(cfg["mask_dir"], src["img_filename"],
                   target_size=(src_img.shape[1], src_img.shape[0]))

    donor_img = np.asarray(Image.open(cfg["data_root"] / donor["img_filename"]).convert("RGB"))
    donor_mask = load_mask(cfg["mask_dir"], donor["img_filename"],
                           target_size=(donor_img.shape[1], donor_img.shape[0]))
    if inpaint_mode == "lama":
        donor_bg = inpaint_lama(lama, donor_img, donor_mask, dilate_px=8)
    elif inpaint_mode == "telea":
        donor_bg = inpaint_background(donor_img, donor_mask)
    else:
        raise ValueError(f"未知背景修补方法 {inpaint_mode}")

    edge = 5 if pilot else 8
    fill = dilate_mask(donor_mask, edge)
    ring = dilate_mask(donor_mask, edge + 20) & ~fill
    lab = cv2.cvtColor(donor_bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    donor_lab_dist = (float(np.linalg.norm(lab[fill].mean(0) - lab[ring].mean(0)))
                      if fill.any() and ring.any() else 0.0)
    donor_bg = resize_background(donor_bg, src_img.shape[:2])

    feather = cfg["blend_px"] if pilot else max(cfg["blend_px"], 3)
    swap = composite_swap(src_img, donor_bg, fg, feather_px=feather)

    fg_px = fg.astype(bool)
    fg_maxdiff = (float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[fg_px].max())
                  if fg_px.any() else 0.0)
    bg_mae = (float(np.abs(swap.astype(np.int16) - src_img.astype(np.int16))[~fg_px].mean())
              if (~fg_px).any() else 0.0)
    qc = {"fg_maxdiff": fg_maxdiff, "bg_mae": bg_mae, "fg_ratio": float(fg_px.mean()),
          "fg_px": int(fg_px.sum()), "donor_ratio": float(donor["mask_ratio"]),
          "donor_lab_dist": donor_lab_dist}
    return swap, src_img, donor_bg, donor_img, qc
