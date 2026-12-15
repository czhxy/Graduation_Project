"""验证集去前景背景识别，部分均值消融。"""
import sys
from pathlib import Path
import csv
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config
from src.eval.clip_model import load_frozen_clip
from src.data.waterbirds import WaterbirdsDataset


def main():
    cfg = read_config(str(ROOT / "code/configs/base.yaml"))
    torch.manual_seed(42)
    model, pre, tokenizer = load_frozen_clip(cfg, "laion2b_s34b_b88k", torch.device("cuda"))
    out = ROOT / "code/results/csv"

    import numpy as np
    from src.data.masking import ForegroundRemovedDataset
    from src.eval.zeroshot import build_text_embeddings, predict_background, compute_background_metrics
    from src.intervene import HeadAblator

    base = WaterbirdsDataset(data_root=cfg["data_root"], split="val", transform=None)
    ds = ForegroundRemovedDataset(base, mask_dir=cfg["mask_dir"], transform=pre, fill="black")
    assert len(ds) == 1199
    emb, _ = build_text_embeddings(model, tokenizer, device="cuda", prompts=[cfg["prompt_water"], cfg["prompt_land"]])
    means = torch.from_numpy(np.load(cfg["results_dir"] / "cache/head_means_train_seed42_laion.npz")["means"]).cuda()
    ab = HeadAblator(model.visual)
    ab.patch()
    common = [(11, 6), (10, 10)]
    rows = []
    check = "--check-union" in sys.argv
    plans = [("common", None, 0), ("union", (0, 10), 1)] + [
            ("L11H3", (11, 3), x) for x in (1, .25, .5, .75)]
    for name, head, alpha in (plans[1:2] if check else plans):
        ab.set_ablation(common + ([head] if head else []), means, strengths={head: alpha} if head else {})
        m = compute_background_metrics(predict_background(model, ds, emb, device="cuda", batch_size=1 if check else 16))
        row = dict(split="val", arm=name, alpha=alpha, **m)
        print(row)
        rows.append(row)
    ab.unpatch()
    filename = "partial_b2_check_val_laion.csv" if check else "partial_b2_val_laion.csv"
    with (out / filename).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)



if __name__ == "__main__":
    main()
