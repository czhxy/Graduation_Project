# -*- coding: utf-8 -*-
"""B3 背景识别 / B5 换景共用：按 CUB 前景掩码处理图片。

提供 `ForegroundRemovedDataset`：包住 WaterbirdsDataset（transform=None 的版本），
在 __getitem__ 里把鸟区（掩码=255）置黑或填充为背景均值，再交给 transform。

掩码来源：data/raw/waterbirds/segmentations/<img_filename 的 .png 版本>，
鸟 = 255、背景 = 0（由 scripts/02_make_masks.py 生成，与图片同尺寸）。

用法：
    base = WaterbirdsDataset(split="val", transform=None)
    ds = ForegroundRemovedDataset(base, mask_dir=..., transform=pre, fill="black")
    sample = ds[0]        # image 已去过前景；额外带 fg_ratio（鸟区面积占比）
"""
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class ForegroundRemovedDataset(Dataset):
    """把鸟区去掉、只留背景的包装数据集。

    参数
    ----
    base_dataset : WaterbirdsDataset（必须 transform=None，图片以 PIL 返回）
    mask_dir     : 掩码目录，默认 data/raw/waterbirds/segmentations
    transform    : 去前景之后再施加的预处理（CLIP 的 resize/crop/normalize）
    fill         : "black" 置黑（S51 允许的做法）| "mean" 用该图背景像素均值填充
    """

    def __init__(self, base_dataset, mask_dir, transform=None, fill="black"):
        if base_dataset.transform is not None:
            raise ValueError("base_dataset 必须 transform=None：掩码要在 transform 之前施加")
        if fill not in ("black", "mean"):
            raise ValueError(f"fill 只能是 black / mean，收到 {fill!r}")
        self.base = base_dataset
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.fill = fill

    def __len__(self):
        return len(self.base)

    def _mask_path(self, img_filename):
        # 图片 .jpg → 掩码 .png，目录层级保持不变
        return self.mask_dir / Path(img_filename).with_suffix(".png")

    def __getitem__(self, index):
        sample = self.base[index]                 # dict，image 是 PIL
        img = np.asarray(sample["image"].convert("RGB"))
        mask_path = self._mask_path(sample["img_filename"])
        if not mask_path.exists():
            raise FileNotFoundError(f"掩码不存在：{mask_path}（img_id={sample['img_id']}）")

        mask = np.asarray(Image.open(mask_path).convert("L"))
        if mask.shape != img.shape[:2]:           # 理论上同尺寸；不同则最近邻缩放
            mask = np.asarray(Image.fromarray(mask).resize(
                (img.shape[1], img.shape[0]), Image.NEAREST))
        fg = mask > 127                           # True = 鸟（前景）

        arr = img.copy()
        if fg.any():
            if self.fill == "black":
                arr[fg] = 0
            else:                                 # 用该图背景像素均值填充，保留整体色调
                bg_mean = arr[~fg].mean(axis=0)
                arr[fg] = np.round(bg_mean).astype(np.uint8)

        out = dict(sample)
        out["image"] = (self.transform(Image.fromarray(arr))
                        if self.transform is not None else Image.fromarray(arr))
        out["fg_ratio"] = float(fg.mean())        # 鸟区占比，QC 用
        return out
