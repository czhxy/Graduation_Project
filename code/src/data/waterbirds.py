# -*- coding: utf-8 -*-
"""B1：Waterbirds 数据集模块（后续换景、背景探针、头评分统一复用）。

用途
----
把 Waterbirds 的 metadata.csv 包装成标准的 `torch.utils.data.Dataset`，
固定「类别顺序 / 四组编号 / split 编号」三条口径，避免每个脚本各写一套。

固定口径（与 configs/base.yaml 一致，不要改）
---------------------------------------------
    类别顺序      [landbird, waterbird]，y=1 表示水鸟
    背景          place=1 水面，place=0 陆地
    四组编号      (y, place) → group
                    (1,1) → 0  waterbird_on_water   水鸟·水面（多数组）
                    (1,0) → 1  waterbird_on_land    水鸟·陆地（陆地捷径负组）
                    (0,0) → 2  landbird_on_land     陆鸟·陆地（多数组）
                    (0,1) → 3  landbird_on_water    陆鸟·水面（水面捷径负组）
    split         0=train，1=val，2=test（字符串形式同样支持）

用法（在 PyCharm 里）：
    from src.data.waterbirds import WaterbirdsDataset
    ds = WaterbirdsDataset(split="val", transform=preprocess)
    sample = ds[0]          # dict：image / label / place / group / img_id / img_filename
    print(len(ds))          # 1199（val）

注意：本模块只负责“数据在哪、是什么组”，不加载模型、不做推理。
"""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

# 项目根目录：本文件在 code/src/data/ 下，往上三级
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "waterbirds"

# ★ split 字符串 → metadata.csv 里的数字编号
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}

# ★ 四组顺序固定，与 configs/base.yaml 的 eval.groups 完全一致
GROUP_NAMES = [
    "waterbird_on_water",
    "waterbird_on_land",
    "landbird_on_land",
    "landbird_on_water",
]
GROUP_CN = ["水鸟·水面", "水鸟·陆地", "陆鸟·陆地", "陆鸟·水面"]
# ★ (y, place) → 组别编号；顺序一变，所有表格都对不上
GROUP_OF = {(1, 1): 0, (1, 0): 1, (0, 0): 2, (0, 1): 3}

REQUIRED_COLUMNS = ["img_id", "img_filename", "y", "split", "place"]


def read_metadata(data_root=DEFAULT_DATA_ROOT):
    """读取 metadata.csv，把 y / split / place / img_id 转成 int。

    返回 list[dict]，每个 dict 至少含：
        img_id, img_filename, y, split, place, place_filename, group
    """
    path = Path(data_root) / "metadata.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 metadata.csv：{path}")

    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:   # utf-8-sig 兼容 BOM
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"metadata.csv 缺少列：{missing}，实际列：{reader.fieldnames}")
        rows = []
        for r in reader:
            y, place = int(r["y"]), int(r["place"])
            if (y, place) not in GROUP_OF:
                raise ValueError(f"img_id={r['img_id']} 的 (y,place)=({y},{place}) 不在四组定义内")
            rows.append({
                "img_id": int(r["img_id"]),
                "img_filename": r["img_filename"],
                "y": y,
                "split": int(r["split"]),
                "place": place,
                "place_filename": r["place_filename"],
                "group": GROUP_OF[(y, place)],
            })
    return rows


class WaterbirdsDataset(Dataset):
    """Waterbirds 的 Dataset 封装。

    参数
    ----
    data_root : 数据根目录（默认 data/raw/waterbirds，含 metadata.csv 与图片）
    split     : "train" / "val" / "test"（也接受 0/1/2 的字符串或整数）
    transform : 图像预处理（必填才能配合 DataLoader；传 None 时返回 PIL.Image）

    __getitem__ 返回 dict：
        image        : transform 后的张量，或 PIL.Image
        label        : y（1=水鸟，0=陆鸟）
        place        : 1=水面背景，0=陆地背景
        group        : 四组编号 0..3
        split        : split 编号 0/1/2
        img_id       : metadata 里的全局编号（换景/溯源都用它）
        img_filename : 相对 data_root 的图片路径
    """

    def __init__(self, data_root=DEFAULT_DATA_ROOT, split="val", transform=None):
        self.data_root = Path(data_root)
        self.split_name, self.split_id = self._parse_split(split)
        self.transform = transform

        all_rows = read_metadata(self.data_root)
        self.rows = [r for r in all_rows if r["split"] == self.split_id]
        if not self.rows:
            raise ValueError(f"split={self.split_name}（编号 {self.split_id}）没有任何样本")
        # 组别覆盖检查：某一组为空在 train/val/test 都可能出现（如 test 的少数组很少），
        # 这里只做编号合法性检查，不强制四组都存在
        for r in self.rows:
            if r["group"] not in range(4):
                raise ValueError(f"img_id={r['img_id']} 组别非法：{r['group']}")

    @staticmethod
    def _parse_split(split):
        """接受 'val' / '1' / 1 三种写法，统一成 (名称, 编号)。"""
        if isinstance(split, int) or (isinstance(split, str) and split.isdigit()):
            sid = int(split)
            name = {v: k for k, v in SPLIT_IDS.items()}.get(sid)
            if name is None:
                raise ValueError(f"split 编号只能是 0/1/2，收到 {split}")
            return name, sid
        if split not in SPLIT_IDS:
            raise ValueError(f"split 只能是 {list(SPLIT_IDS)} 或 0/1/2，收到 {split!r}")
        return split, SPLIT_IDS[split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        path = self.data_root / r["img_filename"]
        if not path.exists():
            raise FileNotFoundError(f"图片不存在：{path}（img_id={r['img_id']}）")
        img = Image.open(path).convert("RGB")      # 统一 RGB，防止灰度图报错
        if self.transform is not None:
            img = self.transform(img)
        return {
            "image": img,
            "label": r["y"],
            "place": r["place"],
            "group": r["group"],
            "split": r["split"],
            "img_id": r["img_id"],
            "img_filename": r["img_filename"],
        }

    # ---------------- 便捷统计（供自检/报告使用） ----------------
    def group_counts(self):
        """返回四组样本数列表，顺序与 GROUP_NAMES 一致。"""
        counts = [0, 0, 0, 0]
        for r in self.rows:
            counts[r["group"]] += 1
        return counts

    def class_counts(self):
        """返回 [陆鸟数, 水鸟数]。"""
        counts = [0, 0]
        for r in self.rows:
            counts[r["y"]] += 1
        return counts


def split_dataset(data_root=DEFAULT_DATA_ROOT, split="val", transform=None):
    """一行创建数据集（等价于 WaterbirdsDataset(...) 的简写）。"""
    return WaterbirdsDataset(data_root=data_root, split=split, transform=transform)
