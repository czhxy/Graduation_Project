# -*- coding: utf-8 -*-
"""B1 自检：Dataset 与评测模块的验收检查（P2-2）。

在 PyCharm 里：右键本文件 → Run 'test_b1_dataset'。
解释器选 F:\\anaconda\\envs\\clipbg\\python.exe。

验收四条（对应 docs/11 P2-2）：
    1. len(dataset) 与 group_stats.csv 一致（每个 split 的每组、总数）；
    2. 随机抽 20 条，y / place / group / 文件名与 metadata.csv 对得上；
    3. 组别映射固定：(1,1)→0、(1,0)→1、(0,0)→2、(0,1)→3；split 0/1/2；
    4. split 不混：train/val/test 的 img_id 两两不交，并集 = metadata 全量。

附加检查：
    5. DataLoader 能正常拼 batch（图像 (8,3,224,224)、标签长度 8）；
    6. 接上 CLIP 跑 64 张 val 的链路自检（只验证模块能复用，数字不作正式结果；
       正式基线仍以 04_eval_baseline.py 的 1199 张结果为准）。
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]        # 项目根目录
sys.path.insert(0, str(ROOT / "code"))            # 让 `import src...` 可用（PyCharm 也可标记 code 为 Sources Root）

# Windows 控制台默认 GBK，输出 ✓/✗ 会炸，统一改 UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.waterbirds import (                  # noqa: E402
    DEFAULT_DATA_ROOT, GROUP_NAMES, GROUP_OF, SPLIT_IDS,
    WaterbirdsDataset, read_metadata,
)
from src.eval.zeroshot import (                    # noqa: E402
    build_text_embeddings, collate_batch, compute_metrics,
    format_metrics, predict_dataset,
)

STATS_CSV = ROOT / "code" / "results" / "csv" / "group_stats.csv"
META_CSV = DEFAULT_DATA_ROOT / "metadata.csv"
WEIGHTS_DIR = ROOT / "data" / "weights"

results = []          # (是否通过, 名称, 说明)


def check(name, fn):
    """执行一个检查函数；异常或返回 False 记为失败，但不中断后续检查。"""
    try:
        detail = fn()
        results.append((True, name, detail or ""))
        print(f"✅ {name}" + (f" — {detail}" if detail else ""))
    except Exception as e:                        # noqa: BLE001 —— 自检脚本要尽量跑完全部检查
        results.append((False, name, str(e)))
        print(f"❌ {name} — {e}")


# ---------------------------------------------------------------------------
# 1. 样本数与 group_stats.csv 一致
# ---------------------------------------------------------------------------
def load_group_stats():
    with open(STATS_CSV, newline="", encoding="utf-8-sig") as f:
        out = {}
        for r in csv.DictReader(f):
            out[r["split"]] = {
                "groups": [int(r[g]) for g in GROUP_NAMES],
                "total": int(r["total"]),
            }
    return out


def check_sizes():
    stats = load_group_stats()
    lines = []
    for split in ("train", "val", "test"):
        ds = WaterbirdsDataset(split=split)
        exp = stats[split]
        assert len(ds) == exp["total"], \
            f"{split}: len={len(ds)} 与 group_stats 总数 {exp['total']} 不一致"
        assert ds.group_counts() == exp["groups"], \
            f"{split}: 四组计数 {ds.group_counts()} 与 {exp['groups']} 不一致"
        assert sum(ds.group_counts()) == len(ds)
        lines.append(f"{split}={len(ds)}")
    return "，".join(lines)


# ---------------------------------------------------------------------------
# 2. 随机抽 20 条与 metadata.csv 对齐
# ---------------------------------------------------------------------------
def check_random_20():
    ds = WaterbirdsDataset(split="val", transform=None)     # transform=None 时返回 PIL 图
    with open(META_CSV, newline="", encoding="utf-8-sig") as f:
        raw = {int(r["img_id"]): r for r in csv.DictReader(f)}

    rng = random.Random(42)                                  # 固定种子，结果可复现
    idxs = rng.sample(range(len(ds)), 20)
    for i in idxs:
        s = ds[i]
        r = raw[s["img_id"]]
        assert s["img_filename"] == r["img_filename"], f"img_id={s['img_id']} 文件名不一致"
        assert s["label"] == int(r["y"]), f"img_id={s['img_id']} y 不一致"
        assert s["place"] == int(r["place"]), f"img_id={s['img_id']} place 不一致"
        assert s["split"] == int(r["split"]), f"img_id={s['img_id']} split 不一致"
        assert s["group"] == GROUP_OF[(int(r["y"]), int(r["place"]))], \
            f"img_id={s['img_id']} 组别映射错误"
    return f"抽样 20 条全部对齐（种子 42，索引 {idxs[:5]}…）"


# ---------------------------------------------------------------------------
# 3. 固定映射与 split 编号
# ---------------------------------------------------------------------------
def check_mapping():
    assert GROUP_NAMES == ["waterbird_on_water", "waterbird_on_land",
                           "landbird_on_land", "landbird_on_water"], "四组顺序被改动"
    assert GROUP_OF == {(1, 1): 0, (1, 0): 1, (0, 0): 2, (0, 1): 3}, "组别映射被改动"
    assert SPLIT_IDS == {"train": 0, "val": 1, "test": 2}, "split 编号被改动"
    # 字符串/数字两种写法必须等价
    for name, sid in SPLIT_IDS.items():
        assert WaterbirdsDataset(split=sid).split_name == name
    return "四组顺序、映射、split 0/1/2 均未变"


# ---------------------------------------------------------------------------
# 4. split 不混
# ---------------------------------------------------------------------------
def check_split_isolation():
    ids = {s: {r["img_id"] for r in WaterbirdsDataset(split=s).rows}
           for s in ("train", "val", "test")}
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for a, b in pairs:
        assert not (ids[a] & ids[b]), f"{a} 与 {b} 有重叠 img_id：{list(ids[a] & ids[b])[:5]}"
    all_ids = {r["img_id"] for r in read_metadata()}
    union = ids["train"] | ids["val"] | ids["test"]
    assert union == all_ids, "三个 split 并集不等于 metadata 全量"
    assert len(all_ids) == 11788, f"metadata 全量应为 11788，实际 {len(all_ids)}"
    return f"train/val/test = {len(ids['train'])}/{len(ids['val'])}/{len(ids['test'])}，两两不交"


# ---------------------------------------------------------------------------
# 5. DataLoader 批处理
# ---------------------------------------------------------------------------
def check_dataloader():
    import torch
    import open_clip
    from open_clip.transform import image_transform
    from torch.utils.data import DataLoader

    pre = image_transform(224, is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    ds = WaterbirdsDataset(split="val", transform=pre)
    assert tuple(ds[0]["image"].shape) == (3, 224, 224), f"单张形状异常：{ds[0]['image'].shape}"

    batch = next(iter(DataLoader(ds, batch_size=8, collate_fn=collate_batch)))
    assert tuple(batch["image"].shape) == (8, 3, 224, 224), f"batch 形状异常：{batch['image'].shape}"
    assert batch["label"].shape == (8,)
    assert len(batch["img_filename"]) == 8
    assert batch["image"].dtype == torch.float32
    return "单张 (3,224,224)，batch (8,3,224,224)"


# ---------------------------------------------------------------------------
# 6. CLIP 链路自检（64 张，等间隔覆盖四组）
# ---------------------------------------------------------------------------
def check_clip_link():
    import torch
    import open_clip
    from open_clip.transform import image_transform
    from torch.utils.data import Subset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pre = image_transform(224, is_train=False,
                          mean=open_clip.OPENAI_DATASET_MEAN,
                          std=open_clip.OPENAI_DATASET_STD)
    ds = WaterbirdsDataset(split="val", transform=pre)

    model = open_clip.load_openai_model(
        "ViT-B-16", cache_dir=str(WEIGHTS_DIR), device=str(device), precision="fp32")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")

    text_embed, prompts = build_text_embeddings(model, tokenizer, device=device)
    assert tuple(text_embed.shape) == (2, 512), f"文本向量形状异常：{text_embed.shape}"

    # 分层抽样：每组各取 16 张（组内等间隔），保证四组都覆盖；只验证链路，不写正式结果
    idx = []
    for g in range(4):
        cand = [i for i, r in enumerate(ds.rows) if r["group"] == g]
        step = max(1, len(cand) // 16)
        idx += cand[::step][:16]
    rows = predict_dataset(model, Subset(ds, idx), text_embed, device=device, batch_size=32)
    assert len(rows) == 64
    m = compute_metrics(rows)

    # 同输入跑两次，逐样本分数必须完全一致（可复现性）
    rows2 = predict_dataset(model, Subset(ds, idx), text_embed, device=device, batch_size=32)
    assert rows == rows2, "同一批图片两次预测结果不一致"

    print("\n---- 64 张链路自检指标（每组 16 张，样本太少，不作正式结果）----")
    print(format_metrics(m))
    print("---- 提示词：" + " | ".join(prompts) + " ----\n")
    return f"64 张总体准确率 {m['overall_acc']:.4f}，两次预测完全一致"


def main():
    print("=" * 78)
    print("B1 自检：WaterbirdsDataset + zeroshot 评测模块")
    print("=" * 78)
    check("样本数与 group_stats.csv 一致", check_sizes)
    check("随机 20 条与 metadata.csv 对齐", check_random_20)
    check("四组映射与 split 编号固定", check_mapping)
    check("train/val/test 不混", check_split_isolation)
    check("DataLoader 批处理形状", check_dataloader)
    check("CLIP 评测链路（64 张）", check_clip_link)

    n_fail = sum(1 for ok, _, _ in results if not ok)
    print("-" * 78)
    if n_fail == 0:
        print(f"B1 SELF-CHECK PASS（{len(results)}/{len(results)} 通过）")
    else:
        print(f"B1 SELF-CHECK FAIL：{n_fail}/{len(results)} 项未通过")
        for ok, name, detail in results:
            if not ok:
                print(f"  - {name}: {detail}")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
