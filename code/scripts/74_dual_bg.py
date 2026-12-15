"""固定双指标三头，复核三套背景识别探针，仅使用前向均值消融。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config  # noqa: E402
from src.data.independent import ManifestSceneDataset  # noqa: E402
from src.data.masking import ForegroundRemovedDataset  # noqa: E402
from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.eval.clip_model import load_frozen_clip  # noqa: E402
from src.eval.zeroshot import (  # noqa: E402
    build_text_embeddings,
    predict_background,
    compute_background_metrics,
)
from src.intervene import HeadAblator  # noqa: E402

CSV = ROOT / "code/results/csv"


def save(name, rows):
    with (CSV / f"dual_bg_{name}_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    cfg = read_config(ROOT / "code/configs/base.yaml")
    with (CSV / "dual_val_laion.csv").open(encoding="utf8") as f:
        arms = {
            r["method"]: list(map(tuple, json.loads(r["heads"])))
            for r in csv.DictReader(f)
            if r["mode"] == "MA" and r["method"] in ("union", "ltc", "dual")
        }
    with (CSV / "dual_train_selected.csv").open(encoding="utf8") as f:
        locked = next(r for r in csv.DictReader(f) if r["method"] == "dual")
    assert (
        arms["dual"]
        == [(10, 10), (11, 6), (9, 8)]
        == list(map(tuple, json.loads(locked["heads"])))
    )
    plans = {
        "baseline": [],
        "common": [(10, 10), (11, 6)],
        "union": arms["union"],
        "ltc": arms["ltc"],
        "dual": arms["dual"],
    }
    torch.manual_seed(42)
    model, pre, tok = load_frozen_clip(cfg, "laion2b_s34b_b88k", torch.device("cuda"))
    emb, _ = build_text_embeddings(
        model, tok, device="cuda", prompts=[cfg["prompt_water"], cfg["prompt_land"]]
    )
    means = torch.from_numpy(
        np.load(cfg["results_dir"] / "cache/head_means_train_seed42_laion.npz")["means"]
    ).cuda()
    base = WaterbirdsDataset(data_root=cfg["data_root"], split="val", transform=None)
    datasets = {
        "B1": WaterbirdsDataset(data_root=cfg["data_root"], split="val", transform=pre),
        "B2": ForegroundRemovedDataset(
            base, mask_dir=cfg["mask_dir"], transform=pre, fill="black"
        ),
        "B3": ManifestSceneDataset(
            cfg["independent_scene_dir"] / "intel/manifest.csv", transform=pre
        ),
    }
    ab = HeadAblator(model.visual)
    ab.patch()
    summary, detail = [], []
    try:
        for probe, ds in datasets.items():
            items = [ds[i] for i in range(len(ds))]
            assert len(items) == (1020 if probe == "B3" else 1199)
            records = [
                dict(
                    probe=probe,
                    img_id=x["img_id"],
                    place=x["place"],
                    filename=x["img_filename"],
                )
                for x in items
            ]
            for name, heads in plans.items():
                ab.set_ablation(heads, means)
                preds = predict_background(
                    model, items, emb, device="cuda", batch_size=16
                )
                assert len(preds) == len(items)
                m = compute_background_metrics(preds)
                assert m["n_water_bg"] == (510 if probe == "B3" else 599)
                print(
                    probe,
                    name,
                    m["correct"],
                    m["bg_acc"],
                    m["acc_water_bg"],
                    m["acc_land_bg"],
                    flush=True,
                )
                summary.append(
                    dict(
                        probe=probe,
                        method=name,
                        heads=json.dumps(heads),
                        batch_size=16,
                        **{k: v for k, v in m.items() if not k.startswith("group")},
                    )
                )
                for rec, p in zip(records, preds):
                    assert p["img_id"] == rec["img_id"] and p["place"] == rec["place"]
                    rec[name] = p["pred"]
            detail.extend(records)
            del items
    finally:
        ab.unpatch()
    save("summary", summary)
    save("predictions", detail)


if __name__ == "__main__":
    main()
