# -*- coding: utf-8 -*-
"""TextSpan 式背景方向头评分：每个头在负组内对「背景概念方向」的贡献。

与 negroups.py 的区别
----------------------
- negroups：用类别 logit 的对/错子集对比（LTC 口径），会混入「类别识别头」；
- background：用文本概念方向投影（TextSpan 口径），只看头对
  「water / land」等背景概念的贡献，并减去前景概念方向，更像「纯背景头」。

分数
----
    对负组内每个样本 i、每个头 (l,h)：
        s_water(i,l,h) = <c_{i,l,h}, u_water − u_fg>
        s_land(i,l,h)  = <c_{i,l,h}, u_land  − u_fg>
    c 是 PRS 分解的逐头贡献（已除 ‖f‖），u_* 是归一化文本概念的均值方向。
    在负组样本上取均值 → (L,H)。分数越高 = 该头越偏向该背景方向。

方向定义
--------
    水面捷径负组 landbird_on_water（组 3）→ water 方向
    陆地捷径负组 waterbird_on_land（组 1）→ land 方向
    u_water 由 water / water surface / lake / ocean 构成；
    u_land 由 land / grass / ground 构成；
    u_fg 由 bird / waterbird / landbird / feather / wing 构成。
"""
from __future__ import annotations

import torch

from src.eval.prs import PRSDecomposer

DIRECTION_GROUP = {"water": 3, "land": 1}


def unit_mean(vectors):
    """(K,D) 归一化向量 → 单位均值方向。"""
    m = vectors.mean(dim=0)
    return m / m.norm().clamp_min(1e-8)


def orthogonalize(direction, u_class):
    """把方向向量投影到与类别方向正交的子空间（剔除类别分量）。

    对每个头有 <c, d_perp> = <c, d> − <c, û_class><û_class, d>，
    等价于先把 d 正交化再点积，计算量不变。
    """
    u = u_class / u_class.norm().clamp_min(1e-8)
    return direction - (direction @ u) * u


@torch.no_grad()
def accumulate_bg_scores(model, dataset, u_water, u_land, u_fg, device="cuda",
                         batch_size=16, log_every=0, u_class=None):
    """在 dataset 上逐 batch 前向 + PRS，累积负组内的背景方向分数。

    返回 dict：
        {"water": {"score": (L,H), "score_dir_only": (L,H), "n": int},
         "land":  {...}, "n_done": int, "max_close_err": float}
    """
    from torch.utils.data import DataLoader

    from src.eval.zeroshot import collate_batch

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_batch)
    visual = model.visual
    n_layers = len(visual.transformer.resblocks)
    n_heads = visual.transformer.resblocks[0].attn.num_heads
    n_tokens = visual.grid_size[0] * visual.grid_size[1] + 1

    u_water = u_water.detach().float().cpu()
    u_land = u_land.detach().float().cpu()
    u_fg = u_fg.detach().float().cpu()
    d_water = u_water - u_fg
    d_land = u_land - u_fg
    if u_class is not None:
        # 正交化：剔除「类别识别」方向，只保留背景方向中与类别无关的分量
        u_class = u_class.detach().float().cpu()
        d_water = orthogonalize(d_water, u_class)
        d_land = orthogonalize(d_land, u_class)

    sums = {
        "water": {"diff": torch.zeros(n_layers, n_heads, dtype=torch.float64),
                  "only": torch.zeros(n_layers, n_heads, dtype=torch.float64), "n": 0},
        "land": {"diff": torch.zeros(n_layers, n_heads, dtype=torch.float64),
                 "only": torch.zeros(n_layers, n_heads, dtype=torch.float64), "n": 0},
    }

    dec = PRSDecomposer(visual, n_tokens=n_tokens, n_heads=n_heads)
    max_err = 0.0
    n_done = 0
    try:
        for bi, batch in enumerate(loader, start=1):
            x = batch["image"].to(device)
            model.encode_image(x)
            out = dec.finalize()
            max_err = max(max_err, out["close_err"])

            heads = out["heads"].float().cpu()          # (N,L,H,512)
            groups = batch["group"]
            for name, gid in DIRECTION_GROUP.items():
                mask = groups == gid
                if not mask.any():
                    continue
                h = heads[mask]
                d = d_water if name == "water" else d_land
                u = u_water if name == "water" else u_land
                sums[name]["diff"] += torch.einsum("nlhd,d->nlh", h, d).double().sum(0)
                sums[name]["only"] += torch.einsum("nlhd,d->nlh", h, u).double().sum(0)
                sums[name]["n"] += int(mask.sum())
            n_done += heads.shape[0]
            if log_every and bi % log_every == 0:
                print(f"    背景评分 batch {bi} | 已处理 {n_done} 张 | 闭合误差 {max_err:.1e}")
    finally:
        dec.close()

    result = {}
    for name, s in sums.items():
        if s["n"] == 0:
            raise RuntimeError(f"{name} 方向负组为空，无法评分")
        result[name] = {
            "score": (s["diff"] / s["n"]).float(),
            "score_dir_only": (s["only"] / s["n"]).float(),
            "n": s["n"],
        }
    result["n_done"] = n_done
    result["max_close_err"] = max_err
    return result
