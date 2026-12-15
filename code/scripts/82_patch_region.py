"""按来源图块替换注意力贡献，保留其余来源在当前前向中的贡献。"""

import importlib
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

patch = importlib.import_module("80_patch")
SETS = {"AB": patch.TARGETS["AB"], "H3": [(11, 3)], "ltc": patch.TARGETS["ltc"]}


def weights(cfg, pre, batch, rng):
    resize, crop = pre.transforms[:2]
    assert isinstance(resize, T.Resize) and isinstance(crop, T.CenterCrop)
    transform = T.Compose(
        [
            T.Resize(resize.size, interpolation=T.InterpolationMode.NEAREST),
            crop,
            T.PILToTensor(),
        ]
    )
    masks = []
    for r in batch:
        name = r["source_img_filename"]
        mask = Image.open((cfg["mask_dir"] / name).with_suffix(".png")).convert("L")
        with Image.open(cfg["data_root"] / name) as img:
            mask = mask.resize(img.size, Image.Resampling.NEAREST)
        masks.append((transform(mask) > 127).float())
    fg = F.avg_pool2d(torch.stack(masks), 16, 16).flatten(1)
    cls = torch.zeros(len(batch), 197)
    cls[:, 0] = 1
    result = {
        "full": torch.ones_like(cls),
        "cls": cls,
        "fg": F.pad(fg, (1, 0)),
        "bg": F.pad(1 - fg, (1, 0)),
    }
    assert torch.equal(result["cls"] + result["fg"] + result["bg"], result["full"])
    for j in range(10):
        shuffled = torch.stack([w[torch.randperm(196, generator=rng)] for w in fg])
        assert torch.equal(fg.sum(1), shuffled.sum(1))
        result[f"fg_ref{j}"] = F.pad(shuffled, (1, 0))
        result[f"bg_ref{j}"] = F.pad(1 - shuffled, (1, 0))
    return {k: v.repeat(2, 1).cuda() for k, v in result.items()}


def av(module, x, heads):
    n, t, d = x.shape
    q, k, v = [
        a.reshape(n, t, 12, d // 12).transpose(1, 2)[:, heads]
        for a in F.linear(x, module.in_proj_weight, module.in_proj_bias).chunk(
            3, dim=-1
        )
    ]
    return ((q @ k.transpose(-1, -2)) * (v.shape[-1] ** -0.5)).softmax(-1), v


@torch.no_grad()
def main():
    cfg, model, pre, margin, rows = patch.setup()
    ref = {(r["arm"], r["img_id"]): r for r in patch.read("patch_pairs_val_laion.csv")}
    rng = torch.Generator().manual_seed(20261215)
    vis = model.visual
    blocks = vis.transformer.resblocks
    ab = patch.HeadAblator(vis)
    ab.patch()
    ab.enabled = True
    raw = []
    for start in range(0, len(rows), 8):
        batch = rows[start : start + 8]
        x = patch.images(cfg, pre, batch)
        masks = weights(cfg, pre, batch, rng)
        cached = {}

        def remember(module, args):
            cached[module.layer] = args[0]

        handles = [blocks[j].attn.register_forward_pre_hook(remember) for j in (10, 11)]
        prefix = []
        handles.append(
            blocks[10].register_forward_pre_hook(lambda m, args: prefix.append(args[0]))
        )
        ab.active = {}
        results = {"base": margin(model.encode_image(x))}
        for h in handles:
            h.remove()

        def replace(module, args):
            layer = module.layer
            if layer not in donors:
                return
            heads, source_a, source_v = donors[layer]
            current_a, current_v = av(module, args[0], heads)
            # 来源权重只作用于键位置；为全部查询保留未替换部分。
            value = source_a @ (source_v * weight) + current_a @ (
                current_v * (1 - weight)
            )
            ab.active[layer] = (
                tuple(heads),
                {h: value[:, i] for i, h in enumerate(heads)},
                "mean",
            )

        handles = [blocks[j].attn.register_forward_pre_hook(replace) for j in (10, 11)]
        try:
            for name, targets in SETS.items():
                donors = {}
                for layer in sorted(set(t[0] for t in targets)):
                    hs = [h for l0, h in targets if l0 == layer]
                    a, v = av(blocks[layer].attn, cached[layer], hs)
                    donors[layer] = (hs, a.roll(len(batch), 0), v.roll(len(batch), 0))
                for region, mask in masks.items():
                    weight = mask[:, None, :, None]
                    ab.active = {}
                    z = blocks[11](blocks[10](prefix[0]))
                    pooled = (
                        vis.ln_post(z[:, 0])
                        if vis.final_ln_after_pool
                        else vis.ln_post(z)[:, 0]
                    )
                    results[name + "_" + region] = margin(pooled @ vis.proj)
        finally:
            for h in handles:
                h.remove()
        values = torch.stack(list(results.values())).cpu().tolist()
        part = patch.records(batch, dict(zip(results, values)))
        for r in part:
            if r["arm"] in ("AB_full", "ltc_full", "base"):
                expected = ref[r["arm"].split("_")[0], r["img_id"]]
                for key in ["restored", "reverse"]:
                    assert abs(r[key] - float(expected[key])) < 0.001
        raw.extend(part)
        print(start + len(batch), flush=True)
    ab.unpatch()
    patch.save("region_pairs", raw)


if __name__ == "__main__":
    main()
