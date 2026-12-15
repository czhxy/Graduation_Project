"""提取训练或验证集换景对的空间 PRS，保存沿水鸟减陆鸟方向的投影。"""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.eval import maki  # noqa: E402

DATA = ROOT / "data/raw/waterbirds"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val"], default="val")
    split = parser.parse_args().split
    out = ROOT / f"data/cache/spatial_{split}_laion.npz"
    manifest = "dual_train_qc.csv" if split == "train" else "swap_qc.csv"
    att, mlp, clf, *_ = maki.load_split(maki.LTC_DIR / "output_dir_laion", split)
    from prs_hook import hook_prs_logger
    from utils.factory import create_model_and_transforms

    model, _, pre = create_model_and_transforms(
        maki.MODEL, pretrained="laion2b_s34b_b88k"
    )
    model.cuda().eval()
    print(pre)
    prs = hook_prs_logger(model, "cuda")
    axis = (clf[:, 1] - clf[:, 0]).float()
    cached = (att @ axis).numpy()
    expected = (maki.act_baseline(att, mlp) @ axis).numpy()
    del att, mlp
    axis = axis.cuda()
    meta = {
        r["img_filename"]: i
        for i, r in enumerate(
            r
            for r in read(DATA / "metadata.csv")
            if r["split"] == ("0" if split == "train" else "1")
        )
    }
    pairs = [
        r for r in read(maki.CSV / manifest) if r["split"] == split and r["pass"] == "1"
    ]
    assert len(pairs) == len(set(r["source_img_id"] for r in pairs)) == 80
    resize, crop = pre.transforms[:2]
    assert isinstance(resize, T.Resize) and isinstance(crop, T.CenterCrop)
    mask_pre = T.Compose(
        [T.Resize(resize.size, interpolation=T.InterpolationMode.NEAREST), crop]
    )
    maps, masks, margins, errors = [], [], [], []
    for r in pairs:
        name = r["source_img_filename"]
        i = meta[name]
        orig = Image.open(DATA / name).convert("RGB")
        swap = Image.open(ROOT / r["out_path"]).convert("RGB")
        mask = (
            Image.open((DATA / "segmentations" / name).with_suffix(".png"))
            .convert("L")
            .resize(orig.size, Image.NEAREST)
        )
        fg = np.asarray(mask) > 127
        assert fg.sum() == int(r["fg_px"]) and np.array_equal(
            np.asarray(orig)[fg], np.asarray(swap)[fg]
        )
        masks.append(np.asarray(mask_pre(mask)) > 127)
        for im in (orig, swap):
            prs.reinit()
            rep = model.encode_image(
                pre(im)[None].cuda(), attn_method="head", normalize=False
            )
            a, m = prs.finalize(rep)
            patch = (a[0] @ axis).cpu().numpy()
            del a
            margin = float(patch.sum() + (m[0] @ axis).sum().item())
            if im is orig:
                errors.append(
                    [
                        np.max(abs(patch.sum(axis=1) - cached[i])),
                        abs(margin - expected[i]),
                    ]
                )
            maps.append(patch)
            margins.append(margin)
        if len(errors) % 10 == 0 or len(errors) == 1:
            print(len(errors), np.max(errors, axis=0), flush=True)
    assert np.max(errors) < 1e-5
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        out,
        ids=[r["source_img_id"] for r in pairs],
        maps=np.stack(maps).reshape(80, 2, 12, 197, 12),
        masks=masks,
        margins=np.reshape(margins, (80, 2)),
        errors=errors,
    )


if __name__ == "__main__":
    main()
