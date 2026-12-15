# -*- coding: utf-8 -*-
"""前向中间激活消融（mean / zero / scale）：项目主实验的干预实现。

为什么要单独实现
----------------
`18_ltc_repro_eval.py` 是在 LTC 的 PRS pkl 上做**线性重算**（把每个头的 512 维贡献
替换为数据集均值再重算 logits）——这属于「表征贡献编辑」，与「中间激活消融」不等价
（LayerNorm / 非线性使二者有差异，见 CLAUDE.md 坑 #15）。
项目主实验（`configs/base.yaml: intervene.method = mean_ablation`）要求在前向过程里，
把选中头在 out_proj 之前的中间激活替换为数据集均值。本模块实现后者。

干预位置
--------
第 i 层第 h 头的输出 o_{i,h} (N, L, 64)，在 `out_proj` 之前被替换为
数据集均值 mean_{i,h} (L, 64)（逐 token 位置分别求均值）。之后照常过 out_proj、
残差与后续层——模型权重一个字节不变，只是前向数值被改写。

实现方式
--------
PyTorch 的 `nn.MultiheadAttention` 在内部用函数式 `F.multi_head_attention_forward`
调用 out_proj，无法用 forward hook 在「头输出之后、out_proj 之前」插入干预。
因此把每个 `ResidualAttentionBlock.attn` 替换成一个轻量包装器 `_AblatedMHA`：
它按与 nn.MultiheadAttention 相同的公式重算注意力，在 out_proj 前替换目标头，
再调用原模块的 out_proj。权重仍挂在 `wrapper.mha` 下，`model.parameters()` 照常可见。

自检（由 scripts/21_ablation_smoke.py 调用）
--------------------------------------------
    1) 无干预时，包装器输出与原模块逐元素一致（< 1e-5）；
    2) 干预只改目标头：非目标头输出 bitwise 不变；
    3) 撤销干预后，预测与基线逐样本一致。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class _AblatedMHA(torch.nn.Module):
    """包装 nn.MultiheadAttention：可对指定头在 out_proj 前做消融。"""

    def __init__(self, mha: torch.nn.MultiheadAttention, ablator: "HeadAblator", layer: int):
        super().__init__()
        self.mha = mha
        self.ablator = ablator
        self.layer = layer

    # ---- 代理属性：让 prs.py 等按原模块访问权重 ----
    @property
    def in_proj_weight(self):
        return self.mha.in_proj_weight

    @property
    def in_proj_bias(self):
        return self.mha.in_proj_bias

    @property
    def out_proj(self):
        return self.mha.out_proj

    @property
    def num_heads(self):
        return self.mha.num_heads

    @torch.no_grad()
    def forward(self, query, key=None, value=None, need_weights=False, attn_mask=None):
        mha = self.mha
        # 开关关闭时直接调用原模块，保证与不挂 hook 的 logits 逐位一致（S60-4）
        if not getattr(self.ablator, "enabled", True) and not getattr(self.ablator, "collect_mode", False):
            if key is None:
                key = value = query
            return mha(query, key, value, need_weights=need_weights, attn_mask=attn_mask)
        assert mha.batch_first, "本项目只支持 batch_first=True 的 CLIP 视觉塔"
        x = query                                     # (N, L, E)；CLIP 无 cross，k/v=None
        if key is None:
            key = value = x
        N, L, E = x.shape
        H = mha.num_heads
        Dh = E // H

        qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
        q, k, v = [t.view(N, L, H, Dh).transpose(1, 2) for t in qkv]   # (N,H,L,Dh)
        attn = (q @ k.transpose(-1, -2)) * (Dh ** -0.5)                # (N,H,L,L)
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        o = (attn @ v).transpose(1, 2).contiguous()                    # (N,L,H,Dh)

        # 记录干净输出（统计均值 / 自检用）
        if self.ablator.collect_mode:
            self.ablator._accumulate(self.layer, o)
        if self.ablator.debug_clean:
            self.ablator._debug_clean[self.layer] = o.detach().clone()

        # 消融：把目标头替换为预先准备的均值 / 0 / 缩放
        spec = self.ablator.active.get(self.layer)
        if spec is not None:
            heads, values, op = spec
            clean = o.detach().clone()
            for h in heads:
                if op == "mean":
                    target = values[h].to(device=o.device, dtype=o.dtype)
                    alpha = self.ablator.strengths.get((self.layer, h), 1.0)
                    if alpha == 1:
                        o[:, :, h, :] = target
                    elif alpha != 0:
                        o[:, :, h, :].lerp_(target, alpha)
                elif op == "zero":
                    o[:, :, h, :] = 0.0
                elif op == "scale":
                    o[:, :, h, :] = o[:, :, h, :] * values
                else:
                    raise ValueError(f"未知消融方式 {op}")
            # 自检：非目标头必须与 clean 完全一致
            if self.ablator.debug_clean:
                mask = torch.ones(H, dtype=torch.bool)
                mask[list(heads)] = False
                if mask.any():
                    same = torch.equal(o[:, :, mask, :], clean[:, :, mask, :])
                    self.ablator.debug_nonhead_unchanged.append(same)

        out = F.linear(o.reshape(N, L, E), mha.out_proj.weight, mha.out_proj.bias)
        return out, None


class HeadAblator:
    """给 CLIP 视觉塔挂载/撤销头级消融，并能统计数据集均值。

    参数
    ----
    visual : `model.visual`（open_clip VisionTransformer）

    用法
    ----
        ablator = HeadAblator(model.visual)
        ablator.patch()                                   # 替换注意力模块
        means = ablator.collect_means(model, loader, device)   # (L,H,tokens,Dh)
        ablator.set_ablation([(11, 3), (11, 9)], means, op="mean")
        feats = model.encode_image(x)                     # 干预生效
        ablator.clear_ablation()
        ablator.unpatch()
    """

    def __init__(self, visual):
        self.visual = visual
        self.blocks = visual.transformer.resblocks
        self.n_layers = len(self.blocks)
        self.n_heads = self.blocks[0].attn.num_heads
        self.head_dim = visual.conv1.out_channels // self.n_heads

        self._wrapped = False
        self._orig = {}
        self.active = {}                 # layer -> (heads_tuple, values, op)
        self.strengths = {}
        self.enabled = False             # 仅 set_ablation 后启用；关闭时直接走原模块
        self.collect_mode = False
        self._sum = None                 # (L,H,tokens,Dh) running sum
        self._count = 0
        self.debug_clean = False
        self._debug_clean = {}
        self.debug_nonhead_unchanged = []

    # ------------------------------------------------------------ 挂载
    def patch(self):
        """把每层 attn 替换为可消融包装器（重复调用安全）。"""
        if self._wrapped:
            return
        for i, blk in enumerate(self.blocks):
            mha = blk.attn
            self._orig[i] = mha
            blk.attn = _AblatedMHA(mha, self, i)
        self._wrapped = True

    def unpatch(self):
        """恢复原注意力模块（重复调用安全）。"""
        if not self._wrapped:
            return
        for i, blk in enumerate(self.blocks):
            blk.attn = self._orig[i]
        self._orig = {}
        self.active = {}
        self.enabled = False
        self._wrapped = False

    # ------------------------------------------------------------ 均值统计
    def _accumulate(self, layer, o):
        """累加一层每头每 token 的输出（o: N,L,H,Dh）。"""
        s = o.sum(dim=0).detach().float().cpu()          # (L,H,Dh)
        if self._sum is None:
            self._sum = torch.zeros(self.n_layers, self.n_heads,
                                    o.shape[1], self.head_dim, dtype=torch.float32)
        self._sum[layer] += s.transpose(0, 1)            # (H,L,Dh)
        if layer == 0:                                   # 样本数只统计一次，避免 12 层重复累加
            self._count += o.shape[0]

    @torch.no_grad()
    def collect_means(self, model, loader, device, log_every=0):
        """在给定 DataLoader 上统计每层每头输出均值，返回 (L,H,tokens,Dh)。"""
        assert self._wrapped, "先调用 patch()"
        self.collect_mode = True
        self._sum = None
        self._count = 0
        try:
            for bi, batch in enumerate(loader, start=1):
                x = batch["image"].to(device)
                model.encode_image(x)
                if log_every and bi % log_every == 0:
                    print(f"    统计 batch {bi} | 已处理 {self._count} 张")
        finally:
            self.collect_mode = False
        if self._count == 0:
            raise RuntimeError("统计集为空")
        return self._sum / self._count                   # (L,H,L_tokens,Dh)

    # ------------------------------------------------------------ 设置干预
    def set_ablation(self, heads, means, op="mean", *, strengths=None):
        """heads: [(layer, head), ...]；means: (L,H,tokens,Dh) 或 {layer: (H,tokens,Dh)}。

        op: mean / zero / scale（scale 时 means 为标量系数，传入 float）。
        """
        self.strengths = dict(strengths or {})
        if self.strengths and (op != "mean" or any(
                h not in heads or not 0 <= v <= 1 for h, v in self.strengths.items())):
            raise ValueError("仅可给均值消融目标头指定 0 到 1 的强度")
        self.active = {}
        self.enabled = bool(heads)
        if op == "scale":
            coeff = float(means)
            for (l, h) in heads:
                self.active.setdefault(l, ([], None, "scale"))
                self.active[l][0].append(h)
                self.active[l] = (self.active[l][0], coeff, "scale")
            return

        if isinstance(means, dict):
            per_layer = means
        else:
            per_layer = {l: means[l] for l in range(self.n_layers)}   # (H,tokens,Dh)

        by_layer = {}
        for (l, h) in heads:
            by_layer.setdefault(l, []).append(h)
        for l, hs in by_layer.items():
            vals = {h: per_layer[l][h].float() for h in hs}           # (tokens,Dh)
            self.active[l] = (tuple(hs), vals, op)

    def clear_ablation(self):
        self.active = {}
        self.enabled = False

    def n_active_heads(self):
        return sum(len(v[0]) for v in self.active.values())
