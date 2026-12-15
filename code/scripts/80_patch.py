"""同前景换景的双向激活替换，原图与换景图在同一批中互为供体。"""

import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from src.runtime import read_config  # noqa: E402
from src.eval.clip_model import load_frozen_clip  # noqa: E402
from src.eval.zeroshot import build_text_embeddings  # noqa: E402
from src.intervene import HeadAblator  # noqa: E402

CSV = ROOT / "code/results/csv"
A, B = (10, 10), (11, 6)
TARGETS = {
    "A": [A],
    "B": [B],
    "AB": [A, B],
    "union": [(0, 10), A, B],
    "ltc": [A, B, (11, 3)],
    "dual": [(9, 8), A, B],
}


def read(name):
    with (CSV / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (CSV / f"patch_{name}_val_laion.csv").open(
        "w", newline="", encoding="utf8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def plans():
    rng = random.Random(20261215)
    result = dict(TARGETS)
    for name, heads in TARGETS.items():
        pools = [
            [(layer, h) for h in range(12) if (layer, h) not in heads]
            for layer, _ in heads
        ]
        import itertools

        candidates = sorted(
            {
                tuple(sorted(c))
                for c in itertools.product(*pools)
                if len(set(c)) == len(c)
            }
        )
        if len(heads) == 3:
            candidates = rng.sample(candidates, 20)
        for j, c in enumerate(candidates):
            result[f"{name}_ref{j}"] = list(c)
    return result


def images(cfg, pre, rows):
    orig, swap = [], []
    for r in rows:
        name = r["source_img_filename"]
        x = Image.open(cfg["data_root"] / name).convert("RGB")
        y = Image.open(ROOT / r["out_path"]).convert("RGB")
        mask = (
            Image.open((cfg["mask_dir"] / name).with_suffix(".png"))
            .convert("L")
            .resize(x.size, Image.Resampling.NEAREST)
        )
        fg = np.asarray(mask) > 127
        assert fg.sum() == int(r["fg_px"]) and np.array_equal(
            np.asarray(x)[fg], np.asarray(y)[fg]
        )
        orig.append(pre(x))
        swap.append(pre(y))
    return torch.stack(orig + swap).cuda()


def records(rows, scores):
    out = []
    for name, m in scores.items():
        for i, r in enumerate(rows):
            sign = 1 if r["direction"] == "to_land" else -1
            n = len(rows)
            o, s = scores["base"][i] * sign, scores["base"][i + n] * sign
            out.append(
                dict(
                    direction=r["direction"],
                    img_id=r["source_img_id"],
                    arm=name,
                    original=o,
                    swap=s,
                    restored=m[i + n] * sign,
                    reverse=m[i] * sign,
                )
            )
    return out


def setup():
    cfg = read_config(ROOT / "code/configs/base.yaml")
    torch.manual_seed(42)
    model, pre, tok = load_frozen_clip(cfg, "laion2b_s34b_b88k", torch.device("cuda"))
    bird, _ = build_text_embeddings(
        model, tok, class_names=cfg["class_names"], template=cfg["prompt_template"]
    )

    def margin(z):
        z = z / z.norm(dim=-1, keepdim=True)
        sims = z @ bird.T
        return (sims[:, 1] - sims[:, 0]) * 1000

    rows = [r for r in read("swap_qc.csv") if r["split"] == "val" and r["pass"] == "1"]
    assert len(set(r["source_img_id"] for r in rows)) == len(rows) == 80
    assert sum(r["direction"] == "to_land" for r in rows) == 40
    return cfg, model, pre, margin, rows


@torch.no_grad()
def main():
    cfg, model, pre, margin, rows = setup()
    ref = {
        r["img_id"]: r
        for r in read("joint_forward_predictions_laion.csv")
        if r["probe"] == "B1"
    }
    vis = model.visual
    blocks = vis.transformer.resblocks
    assert (
        vis.pool_type == "tok" and vis.transformer.batch_first and vis.attn_pool is None
    )
    ab = HeadAblator(vis)
    arms = plans()
    raw = []
    ab.patch()
    try:
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            x = images(cfg, pre, batch)
            ab.clear_ablation()
            original = margin(model.encode_image(x))
            ab.enabled = True
            ab.debug_clean = True
            prefix = {}

            def remember(layer):
                def hook(module, args):
                    prefix[layer] = args[0]

                return hook

            handles = [
                blocks[i].register_forward_pre_hook(remember(i)) for i in [0, 9, 10, 11]
            ]
            try:
                clean = margin(model.encode_image(x))
            finally:
                for h in handles:
                    h.remove()
            ab.debug_clean = False
            assert torch.equal(original > 0, clean > 0)
            assert all(
                int(ref[r["source_img_id"]]["baseline_bird"]) == int(clean[i] > 0)
                for i, r in enumerate(batch)
            )
            fixed = {
                layer: ab._debug_clean[layer]
                .permute(2, 0, 1, 3)
                .roll(len(batch), dims=1)
                for layer in prefix
            }
            ab._debug_clean.clear()
            results = {"base": clean}
            for name, heads in arms.items():
                ab.set_ablation(heads, fixed)
                first = min(layer for layer, _ in heads)
                z = prefix[first]
                for layer in range(first, 12):
                    z = blocks[layer](z)
                pooled = (
                    vis.ln_post(z[:, 0])
                    if vis.final_ln_after_pool
                    else vis.ln_post(z)[:, 0]
                )
                results[name] = margin(pooled @ vis.proj)
                if name in TARGETS and start == 0:
                    torch.testing.assert_close(
                        results[name], margin(model.encode_image(x)), atol=1e-4, rtol=0
                    )
            # 同图自身替换必须精确复原预测。
            ab.set_ablation(
                [A, B], {k: v.roll(len(batch), dims=1) for k, v in fixed.items()}
            )
            torch.testing.assert_close(
                margin(model.encode_image(x)), clean, atol=1e-4, rtol=0
            )
            values = torch.stack(list(results.values())).cpu().tolist()
            raw.extend(records(batch, dict(zip(results, values))))
            print(start + len(batch), float((original - clean).abs().max()), flush=True)
    finally:
        ab.unpatch()
    save(
        "arms",
        [
            dict(arm=k, heads="|".join(f"L{layer}H{h}" for layer, h in v))
            for k, v in arms.items()
        ],
    )
    save("pairs", raw)


if __name__ == "__main__":
    main()
