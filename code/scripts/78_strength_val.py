"""同一前向中独立扫描 L10H10 与 L11H6 的强度，仅用验证集。"""

import csv
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config  # noqa: E402
from src.data.waterbirds import WaterbirdsDataset  # noqa: E402
from src.eval.clip_model import load_frozen_clip  # noqa: E402
from src.eval.zeroshot import build_text_embeddings  # noqa: E402
from src.intervene import HeadAblator  # noqa: E402

CSV = ROOT / "code/results/csv"
A, B = (10, 10), (11, 6)
LEVELS = range(0, 101, 10)


@torch.no_grad()
def main():
    cfg = read_config(ROOT / "code/configs/base.yaml")
    torch.manual_seed(42)
    model, pre, tok = load_frozen_clip(cfg, "laion2b_s34b_b88k", torch.device("cuda"))
    visual = model.visual
    blocks = visual.transformer.resblocks
    assert (
        visual.transformer.batch_first
        and len(blocks) == 12
        and visual.pool_type == "tok"
        and visual.attn_pool is None
    )
    bg, _ = build_text_embeddings(
        model, tok, prompts=[cfg["prompt_water"], cfg["prompt_land"]]
    )
    bird, _ = build_text_embeddings(
        model, tok, class_names=cfg["class_names"], template=cfg["prompt_template"]
    )
    means = torch.from_numpy(
        np.load(cfg["results_dir"] / "cache/head_means_train_seed42_laion.npz")["means"]
    ).cuda()
    ds = WaterbirdsDataset(data_root=cfg["data_root"], split="val", transform=pre)
    with (CSV / "joint_forward_predictions_laion.csv").open(encoding="utf8") as f:
        ref = [r for r in csv.DictReader(f) if r["probe"] == "B1"]
    assert len(ds) == len(ref) == 1199
    ab = HeadAblator(visual)
    ab.patch()

    def margins(feat):
        z = feat / feat.norm(dim=-1, keepdim=True)
        y = z @ bird.T
        p = z @ bg.T
        return torch.stack([y[:, 1] - y[:, 0], p[:, 0] - p[:, 1]], dim=1)

    def finish(x):
        if visual.final_ln_after_pool:
            z = visual.ln_post(x[:, 0])
        else:
            z = visual.ln_post(x)[:, 0]
        return margins(z @ visual.proj)

    runs = []
    try:
        for start in range(0, len(ds), 16):
            batch = [ds[i] for i in range(start, min(len(ds), start + 16))]
            assert all(
                str(t["img_id"]) == ref[start + j]["img_id"]
                for j, t in enumerate(batch)
            )
            images = torch.stack([r["image"] for r in batch]).cuda()
            # 仅复用未受干预的前缀。无干预时走原始注意力实现。
            ab.clear_ablation()
            clean = margins(model.encode_image(images))
            saved = []
            handle = blocks[9].register_forward_hook(
                lambda module, args, out: saved.append(out)
            )
            try:
                ab.set_ablation([A, B], means)
                full = margins(model.encode_image(images))
            finally:
                handle.remove()
            scores = []
            for a in LEVELS:
                ab.set_ablation([A, B], means, strengths={A: a / 100, B: 0})
                x = blocks[10](saved[0])
                for b in LEVELS:
                    ab.strengths[B] = b / 100
                    s = clean if a == b == 0 else finish(blocks[11](x))
                    if a == b == 100:
                        torch.testing.assert_close(s, full, atol=1e-7, rtol=0)
                    if start == 0 and (a, b) in [
                        (0, 100),
                        (100, 0),
                        (30, 70),
                        (50, 50),
                    ]:
                        torch.testing.assert_close(
                            s, margins(model.encode_image(images)), atol=1e-7, rtol=0
                        )
                    scores.append(s)
            runs.append(torch.stack(scores).cpu().numpy())
            if start % 160 == 0:
                print(start + len(batch), flush=True)
    finally:
        ab.unpatch()
    result = np.concatenate(runs, axis=1)
    assert result.shape == (121, 1199, 2) and np.isfinite(result).all()
    for i, k in [(0, "baseline"), (-1, "common")]:
        expected = np.array([[int(r[k + "_bird"]), int(r[k + "_bg"])] for r in ref])
        np.testing.assert_array_equal(result[i] > 0, expected)
    with (CSV / "strength_predictions_val_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["L10H10_pct", "L11H6_pct", "bird_bits", "bg_bits"])
        for i, x in enumerate(result):
            w.writerow(
                [
                    10 * (i // 11),
                    10 * (i % 11),
                    *["".join("1" if v > 0 else "0" for v in t) for t in x.T],
                ]
            )
    np.savez_compressed(
        ROOT / "data/cache/strength_val_laion.npz",
        margins=result,
        ids=[r["img_id"] for r in ref],
    )


if __name__ == "__main__":
    main()
