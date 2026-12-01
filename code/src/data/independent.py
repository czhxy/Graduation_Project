# -*- coding: utf-8 -*-
"""B3 独立场景数据集：读取 manifest.csv（path,label,source_class）。

用途
----
B1/B2 都来自 Waterbirds，背景分布和合成方式相同；B3 用**不在 Waterbirds/CUB 里**
的独立场景图（纯水面 / 陆地），检验模型对“通用背景”的识别是否被抑制破坏。

manifest 约定
-------------
    path         相对 manifest.csv 所在目录的图片路径
    label        1=水面背景，0=陆地背景（与 Waterbirds 的 place 一致）
    source_class 原始类别名（如 sea / forest / glacier / mountain），便于溯源

本模块只做数据读取；下载与 manifest 生成见 `scripts/48_b3_independent_scenes.py --prepare`。
"""
from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class ManifestSceneDataset(Dataset):
    """按 manifest.csv 读取独立场景图，返回与 predict_background 兼容的 dict。"""

    def __init__(self, manifest_path, transform=None, root=None):
        self.manifest_path = Path(manifest_path)
        self.root = Path(root) if root is not None else self.manifest_path.parent
        with open(self.manifest_path, newline="", encoding="utf-8-sig") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"manifest 为空：{self.manifest_path}")
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        path = self.root / r["path"]
        if not path.exists():
            raise FileNotFoundError(f"图片不存在：{path}（manifest 第 {index} 行）")
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        place = int(r["label"])
        return {
            "image": img,
            "label": 0,          # B3 不涉及鸟类别；占位，collate_batch 需要
            "place": place,      # 1=水面，0=陆地
            "group": 0,          # B3 没有四组，统一 0，避免 group_acc 越界
            "split": 0,
            "img_id": index,
            "img_filename": r["path"],
        }

    def class_counts(self):
        """返回 [陆地数, 水面数]。"""
        n_land = sum(1 for r in self.rows if int(r["label"]) == 0)
        n_water = sum(1 for r in self.rows if int(r["label"]) == 1)
        return [n_land, n_water]
